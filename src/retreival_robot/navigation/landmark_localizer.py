#!/usr/bin/env python3
"""Known-map cylinder EKF localization with delayed-detection motion compensation.

The front and rear detectors publish cylinder MarkerArray positions in base_link at
sensor acquisition time. This node maintains a timestamped odometry history and
moves those observations into the latest odometry base_link frame before EKF
association/correction. Measured marker RGB is used with geometric gating.

Requires an approximately correct initial map pose; not global localization.
"""

import json
import math
from collections import deque

import numpy as np
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import TransformStamped, PoseWithCovarianceStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Imu, MagneticField
from visualization_msgs.msg import Marker, MarkerArray
from std_msgs.msg import Bool, Float64, Int32
from tf2_ros import TransformBroadcaster


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def yaw(q):
    return math.atan2(2 * (q.w*q.z + q.x*q.y),
                      1 - 2*(q.y*q.y + q.z*q.z))


def rotation(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s], [s, c]])


def msg_time(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


class LandmarkLocalizer(Node):
    def __init__(self):
        super().__init__('landmark_localizer')
        defaults = {
            'color_gate': 0.20, 'color_weight': 0.5, 'landmarks_json': '',
            'front_detections_topic': '/viz/detections',
            'rear_detections_topic': '/viz/detections_rear',
            'cross_camera_dedup_s': 0.10, 'initial_x': 0.0, 'initial_y': 0.0,
            'initial_yaw': 0.0, 'initial_std_xy': 0.25,
            'initial_std_yaw': 0.25, 'measurement_std_m': 0.12,
            'process_std_xy_per_m': 0.08, 'process_std_yaw_per_rad': 0.10,
            'association_gate_m': 0.75, 'mahalanobis_gate': 9.21,
            'max_measurement_age_s': 0.5,
            'odom_history_s': 3.0,
            'diagnostic_logs': True,
            'use_gyro_heading': True, 'use_magnetometer_heading': False,
            'gyro_max_age_s': 0.25, 'gyro_history_s': 3.0,
            'gyro_rate_std_rad_s': 0.03,
            'compass_heading_std_rad': 0.06,
            'compass_max_age_s': 0.25, 'compass_gate_rad': 1.0,
            # Independent geometric position estimate (not fused back into the EKF).
            'geometric_min_landmarks': 3,
            'geometric_match_gate_m': 0.35,
            'geometric_max_rms_m': 0.20,
            'geometric_ambiguity_margin_m': 0.08,
            'geometric_separation_m': 0.75,
            'geometric_observation_window_s': 0.30,
            'geometric_max_pose_age_s': 0.50,
            'geometric_max_magnetometer_age_s': 0.30,
            'geometric_min_landmark_spread_m': 0.80,
            'reset_max_age_s': 0.50,
            'reset_max_geometric_difference_m': 0.15,
            'reset_max_heading_difference_rad': 0.12,
            'reset_max_position_std_m': 0.45,
        }
        for key, value in defaults.items():
            self.declare_parameter(key, value)

        def param(n):
            return self.get_parameter(n).value

        with open(str(param('landmarks_json')), encoding='utf8') as f:
            self.landmarks = json.load(f)['landmarks']

        self.X = np.array([param('initial_x'), param('initial_y'),
                           param('initial_yaw')], dtype=float)
        self.P = np.diag([param('initial_std_xy')**2,
                          param('initial_std_xy')**2,
                          param('initial_std_yaw')**2]).astype(float)

        self.last_odom = None             # (timestamp, [x, y, yaw])
        self.current_odom = None          # latest [x, y, yaw]
        self.odom_history = deque()       # chronological (timestamp, pose) tuples
        self.gyro_history = deque()       # (simulation stamp seconds, yaw rate)
        self.last_mag_stamp = None
        self.gyro_intervals = 0
        self.gyro_fallbacks = 0
        self.compass_updates = 0
        self.compass_rejections = 0
        self.last_landmark_fusion = {}  # landmark index -> (timestamp, camera)
        self.raw_observations = {'front': [], 'rear': []}
        self.last_geometric_stamp = None
        self.last_geometric_log = None
        self.mag_reference = None  # (stamp, yaw), independent of EKF correction

        self.broadcaster = TransformBroadcaster(self)
        self.pose_pub = self.create_publisher(
            PoseWithCovarianceStamped, '/localization/pose', 10)
        self.landmark_pose_pub = self.create_publisher(
            PoseWithCovarianceStamped, '/localization/landmark_pose', 10)
        self.landmark_valid_pub = self.create_publisher(
            Bool, '/localization/landmark_pose_valid', 10)
        self.landmark_residual_pub = self.create_publisher(
            Float64, '/localization/landmark_pose_rms', 10)
        self.landmark_matches_pub = self.create_publisher(
            Int32, '/localization/landmark_pose_matches', 10)
        self.geometric_last_valid_time = None
        self.last_valid_geometric_pose = None
        self.recent_geometric_poses = deque(maxlen=12)
        self.last_reset_request_stamp = None
        self.reset_ack_pub = self.create_publisher(
            PoseWithCovarianceStamped, '/localization/reset_pose_applied', 10)
        self.reset_request_sub = self.create_subscription(
            PoseWithCovarianceStamped, '/localization/reset_pose_request',
            self.on_reset_request, 10)
        self.odom_sub = self.create_subscription(
            Odometry, '/odom', self.on_odom, 30)
        self.imu_sub = self.create_subscription(
            Imu, '/imu/data', self.on_imu, 100)
        self.mag_sub = self.create_subscription(
            MagneticField, '/magnetometer', self.on_magnetometer, 30)
        self.mark_sub = self.create_subscription(
            MarkerArray, str(param('front_detections_topic')),
            lambda msg: self.on_detections(msg, 'front'), 10)
        self.rear_mark_sub = self.create_subscription(
            MarkerArray, str(param('rear_detections_topic')),
            lambda msg: self.on_detections(msg, 'rear'), 10)
        self.timer = self.create_timer(0.05, self.publish_estimate)
        self.validity_timer = self.create_timer(0.1, self.publish_geometric_validity)
        self.get_logger().info(
            'EKF localizer started: odom translation, IMU gyro yaw prediction, '
            'magnetometer yaw correction, dual-camera delayed-cylinder compensation.')

    def on_imu(self, msg):
        """Buffer timestamped gyro Z; don't integrate in the callback (prevents double counting)."""
        t = msg_time(msg.header.stamp)
        rate = float(msg.angular_velocity.z)
        if t <= 0 or not math.isfinite(rate):
            return
        if self.gyro_history and t < self.gyro_history[-1][0]:
            self.gyro_history.clear()  # simulation time reset
        if self.gyro_history and t == self.gyro_history[-1][0]:
            self.gyro_history[-1] = (t, rate)
        else:
            self.gyro_history.append((t, rate))
        keep = max(1., float(self.get_parameter('gyro_history_s').value))
        while len(self.gyro_history) > 2 and self.gyro_history[1][0] < t - keep:
            self.gyro_history.popleft()

    def gyro_delta(self, t0, t1):
        """Trapezoidal integration of interpolated gyro readings over an odom interval.

        Return None unless gyro samples bracket both interval endpoints and are fresh.
        In particular, never reuse a stale angular velocity indefinitely.
        """
        if not bool(self.get_parameter('use_gyro_heading').value) or t1 <= t0:
            return None
        data = list(self.gyro_history)
        if len(data) < 2:
            return None
        freshness = float(self.get_parameter('gyro_max_age_s').value)
        # Allow a small extrapolation at boundaries (ROS/Gazebo transport ordering).
        if t0 < data[0][0] - freshness or t1 > data[-1][0] + freshness:
            return None
        def rate_at(t):
            if t <= data[0][0]:
                return data[0][1]
            if t >= data[-1][0]:
                return data[-1][1]
            for i in range(1, len(data)):
                if data[i][0] >= t:
                    a, w0 = data[i - 1]
                    b, w1 = data[i]
                    u = (t - a) / (b - a) if b > a else 0.0
                    return w0 + u * (w1 - w0)
            return None
        knots = [t0] + [t for t, _ in data if t0 < t < t1] + [t1]
        value = 0.0
        for a, b in zip(knots, knots[1:]):
            wa, wb = rate_at(a), rate_at(b)
            if wa is None or wb is None:
                return None
            value += 0.5 * (wa + wb) * (b - a)
        return value

    def on_magnetometer(self, msg):
        """Correct absolute map yaw using synthetic world +X magnetic field.

        For a level sensor aligned with base_link, world field +X appears as
        Bx=|B|cos(yaw), By=-|B|sin(yaw).
        Thus yaw = atan2(-By, Bx). This is simulation-specific, not an
        Earth-referenced compass calibration.
        """
        t = msg_time(msg.header.stamp)
        bx, by, bz = (float(msg.magnetic_field.x),
                      float(msg.magnetic_field.y), float(msg.magnetic_field.z))
        if t <= 0 or not all(math.isfinite(v) for v in (bx, by, bz)):
            return
        if math.hypot(bx, by) < 1e-7:
            return
        heading = wrap(math.atan2(-by, bx))
        # Always retain an independent magnetic heading for geometric localization,
        # even when magnetometer EKF fusion has been disabled in launch parameters.
        if self.mag_reference is None or t > self.mag_reference[0]:
            self.mag_reference = (t, heading)
        if not bool(self.get_parameter('use_magnetometer_heading').value):
            return
        if self.last_odom is None:
            return
        odom_t = self.last_odom[0]
        if t <= 0 or (self.last_mag_stamp is not None and t <= self.last_mag_stamp):
            return
        max_age = float(self.get_parameter('compass_max_age_s').value)
        # Avoid a stale magnetic reading correcting the *present* EKF state.
        if abs(odom_t - t) > max_age:
            return
        bx, by, bz = (float(msg.magnetic_field.x),
                      float(msg.magnetic_field.y), float(msg.magnetic_field.z))
        if not all(math.isfinite(v) for v in (bx, by, bz)):
            return
        horizontal = math.hypot(bx, by)
        if horizontal < 1e-7:  # no usable horizontal field
            return
        self.last_mag_stamp = t
        heading = wrap(math.atan2(-by, bx))
        innovation = wrap(heading - self.X[2])
        if abs(innovation) > float(self.get_parameter('compass_gate_rad').value):
            self.compass_rejections += 1
            self.get_logger().warn(
                f'Compass heading rejected: innovation={math.degrees(innovation):.1f} deg',
                throttle_duration_sec=3.0)
            return
        H = np.array([[0., 0., 1.]])
        sigma = float(self.get_parameter('compass_heading_std_rad').value)
        R = np.array([[max(sigma, 1e-4)**2]])
        S = H @ self.P @ H.T + R
        K = (self.P @ H.T) / float(S[0, 0])
        self.X += K[:, 0] * innovation
        self.X[2] = wrap(self.X[2])
        A = np.eye(3) - K @ H
        self.P = A @ self.P @ A.T + K @ R @ K.T  # Joseph covariance update
        self.P = 0.5 * (self.P + self.P.T)
        self.compass_updates += 1
        self.get_logger().info(
            f'Compass corrected: yaw={math.degrees(self.X[2]):.1f} deg, '
            f'innovation={math.degrees(innovation):+.1f} deg, '
            f'updates={self.compass_updates}',
            throttle_duration_sec=3.0)

    def on_odom(self, msg):
        if msg.header.frame_id != 'odom' or msg.child_frame_id != 'base_link':
            return
        t = msg_time(msg.header.stamp)
        cur = np.array([msg.pose.pose.position.x,
                        msg.pose.pose.position.y,
                        yaw(msg.pose.pose.orientation)], dtype=float)

        if self.last_odom is None or t < self.last_odom[0]:
            if self.last_odom is not None:
                self.get_logger().warn(
                    'Simulation clock moved backwards: resetting odometry history/baseline')
            self.odom_history.clear()
            self.raw_observations = {'front': [], 'rear': []}
            self.mag_reference = None
            self.geometric_last_valid_time = None
            self.last_valid_geometric_pose = None
            self.recent_geometric_poses.clear()
            self.last_mag_stamp = None
            self.last_landmark_fusion.clear()
            self.gyro_history.clear()
            self.odom_history.append((t, cur.copy()))
            self.last_odom = (t, cur.copy())
            self.current_odom = cur.copy()
            return

        if t == self.last_odom[0]:
            # Same timestamp: update the sample without integrating twice.
            self.odom_history[-1] = (t, cur.copy())
            self.last_odom = (t, cur.copy())
            self.current_odom = cur.copy()
            return

        old = self.last_odom[1]
        # Integrate the odometry increment in the EKF's current map heading.
        dxy_body = rotation(-old[2]) @ (cur[:2] - old[:2])
        odom_dtheta = wrap(cur[2] - old[2])
        gyro_dtheta = self.gyro_delta(self.last_odom[0], t)
        if gyro_dtheta is not None:
            dtheta = gyro_dtheta
            self.gyro_intervals += 1
        else:
            dtheta = odom_dtheta  # startup / transport dropout fallback
            self.gyro_fallbacks += 1
        old_yaw = self.X[2]
        global_delta = rotation(old_yaw) @ dxy_body
        self.X[:2] += global_delta
        self.X[2] = wrap(old_yaw + dtheta)

        F = np.eye(3)
        F[0, 2] = -global_delta[1]
        F[1, 2] = global_delta[0]
        travel = float(np.linalg.norm(dxy_body))
        sigma_xy = 0.003 + float(
            self.get_parameter('process_std_xy_per_m').value) * travel
        sigma_theta = 0.002 + float(
            self.get_parameter('process_std_yaw_per_rad').value) * abs(dtheta)
        if gyro_dtheta is not None:
            gyro_std = float(self.get_parameter('gyro_rate_std_rad_s').value)
            sigma_theta = math.hypot(sigma_theta, gyro_std * (t - self.last_odom[0]))
        Q = np.diag([sigma_xy**2, sigma_xy**2, sigma_theta**2])
        self.P = F @ self.P @ F.T + Q
        self.P = 0.5 * (self.P + self.P.T)

        self.last_odom = (t, cur.copy())
        self.current_odom = cur.copy()
        self.odom_history.append((t, cur.copy()))
        history_s = max(1.0, float(self.get_parameter('odom_history_s').value))
        # Keep one sample before the history cutoff for interpolation.
        while (len(self.odom_history) > 2 and
               self.odom_history[1][0] < t - history_s):
            self.odom_history.popleft()

    def odom_at(self, t):
        """Interpolate the measured odom->base pose at a sensor timestamp."""
        samples = self.odom_history
        if not samples or t < samples[0][0] or t > samples[-1][0]:
            return None
        if t == samples[-1][0]:
            return samples[-1][1].copy()
        for i in range(len(samples) - 1):
            t0, p0 = samples[i]
            t1, p1 = samples[i + 1]
            if t0 <= t <= t1:
                if t1 <= t0:
                    return p1.copy()
                a = (t - t0) / (t1 - t0)
                xy = (1 - a) * p0[:2] + a * p1[:2]
                th = wrap(p0[2] + a * wrap(p1[2] - p0[2]))
                return np.array([xy[0], xy[1], th], dtype=float)
        return None

    def on_detections(self, msg, camera='front'):
        if self.current_odom is None or self.last_odom is None:
            return

        valid_marks = [m for m in msg.markers
                       if m.action == Marker.ADD and m.type == Marker.CYLINDER
                       and m.header.frame_id == 'base_link']
        if not valid_marks:
            return

        now = self.get_clock().now().nanoseconds * 1e-9
        odom_t = self.last_odom[0]
        max_age = float(self.get_parameter('max_measurement_age_s').value)
        observations = []
        raw_sensor_pts = []
        sensor_times = []
        colors = []
        delays = []
        skipped = 0

        # Bring each historical base_link observation forward into the latest
        # base_link using odometry. This corrects detection/odom timing mismatch.
        for mark in valid_marks:
            sensor_t = msg_time(mark.header.stamp)
            if sensor_t <= 0 or sensor_t > now + 0.1 or now - sensor_t > max_age:
                skipped += 1
                continue
            old_odom = self.odom_at(sensor_t)
            if old_odom is None:
                skipped += 1
                continue
            obs_old = np.array([mark.pose.position.x,
                                mark.pose.position.y], dtype=float)
            point_odom = old_odom[:2] + rotation(old_odom[2]) @ obs_old
            obs_now = rotation(-self.current_odom[2]) @ (
                point_odom - self.current_odom[:2])
            observations.append(obs_now)
            raw_sensor_pts.append(obs_old)
            sensor_times.append(sensor_t)
            colors.append(np.array([mark.color.r, mark.color.g, mark.color.b]))
            delays.append(odom_t - sensor_t)

        if bool(self.get_parameter('diagnostic_logs').value):
            if delays:
                self.get_logger().info(
                    f'{camera} detection->odom delay: {max(delays):.3f} s | '
                    f'compensated: {len(observations)} | skipped: {skipped}',
                    throttle_duration_sec=2.0)
            elif skipped:
                self.get_logger().warn(
                    f'Skipped {skipped} {camera} cylinder detections: timestamps outside '
                    'available odometry history or measurement age limit',
                    throttle_duration_sec=2.0)

        if not observations:
            return

        # Capture uncompromised cylinder observations BEFORE EKF corrections.
        # The geometric solver does not use self.X or the EKF data-association gate.
        self.raw_observations[camera] = [
            (sensor_times[i], raw_sensor_pts[i].copy(), colors[i].copy())
            for i in range(len(observations))
        ]
        self.calculate_geometric_pose()

        Rnoise = np.eye(2) * float(
            self.get_parameter('measurement_std_m').value)**2
        gate = float(self.get_parameter('association_gate_m').value)
        chi2_gate = float(self.get_parameter('mahalanobis_gate').value)

        candidates = []
        for i, obs in enumerate(observations):
            for j, lm in enumerate(self.landmarks):
                delta = np.array([lm['x'] - self.X[0],
                                  lm['y'] - self.X[1]])
                expected = rotation(-self.X[2]) @ delta
                residual = obs - expected
                dist = float(np.linalg.norm(residual))
                rgb = np.asarray(lm['color_rgb'], dtype=float)
                measured = colors[i]
                # Chromaticity reduces sensitivity to uniform brightness changes.
                if measured.sum() < 1e-6 or rgb.sum() < 1e-6:
                    continue
                dc = float(np.linalg.norm(measured / measured.sum() - rgb / rgb.sum()))
                cg = float(self.get_parameter('color_gate').value)
                if dist <= gate and dc <= cg:
                    cost = (dist / gate)**2 + float(self.get_parameter('color_weight').value) * (dc / cg)**2
                    candidates.append((cost, i, j))
        candidates.sort()

        used_obs, used_land = set(), set()
        matches = []
        for _, i, j in candidates:
            if i in used_obs or j in used_land:
                continue
            used_obs.add(i)
            used_land.add(j)
            matches.append((i, j))

        matched = 0
        dedup_s = max(0.0, float(self.get_parameter('cross_camera_dedup_s').value))
        for i, j in matches:
            # Two cameras can see the same landmark at nearly the same time.
            # Avoid double-counting a correlated measurement as independent.
            previous = self.last_landmark_fusion.get(j)
            if (previous is not None and previous[1] != camera and
                    abs(sensor_times[i] - previous[0]) <= dedup_s):
                continue
            landmark = self.landmarks[j]
            dx, dy = landmark['x'] - self.X[0], landmark['y'] - self.X[1]
            c, s = math.cos(self.X[2]), math.sin(self.X[2])
            expected = np.array([c*dx + s*dy, -s*dx + c*dy])
            H = np.array([[-c, -s, expected[1]],
                          [s, -c, -expected[0]]])
            residual = observations[i] - expected
            S = H @ self.P @ H.T + Rnoise
            try:
                mahal = float(residual.T @ np.linalg.solve(S, residual))
                if mahal > chi2_gate:
                    continue
                K = np.linalg.solve(S, H @ self.P).T
            except np.linalg.LinAlgError:
                continue
            self.X = self.X + K @ residual
            self.X[2] = wrap(self.X[2])
            I_KH = np.eye(3) - K @ H
            self.P = I_KH @ self.P @ I_KH.T + K @ Rnoise @ K.T
            matched += 1
            self.last_landmark_fusion[j] = (sensor_times[i], camera)

        if matched:
            self.get_logger().info(
                f'EKF corrected using {matched} {camera} cylinders',
                throttle_duration_sec=3.0)


    def publish_geometric_validity(self):
        """Valid only while a *recent* accepted geometric fix is available.

        Pose topic is not repeated while measurements are absent: consumers must
        check the timestamp and this validity topic, not use a stale fix.
        """
        now = self.get_clock().now().nanoseconds * 1e-9
        age_limit = float(self.get_parameter('geometric_max_pose_age_s').value)
        ok = (self.geometric_last_valid_time is not None and
              0 <= now - self.geometric_last_valid_time <= age_limit)
        self.landmark_valid_pub.publish(Bool(data=bool(ok)))

    @staticmethod
    def normalized_color(v):
        v = np.maximum(np.asarray(v, dtype=float), 0.)
        total = float(v.sum())
        return v / total if total > 1e-6 else None

    def magnetic_heading_at_current_odom(self):
        """Magnetic heading of current base_link, compensated from mag timestamp."""
        if self.mag_reference is None or self.last_odom is None:
            return None
        t, heading = self.mag_reference
        age = self.last_odom[0] - t
        if abs(age) > float(self.get_parameter('geometric_max_magnetometer_age_s').value):
            return None
        old = self.odom_at(t)
        if old is None:
            # Current yaw cannot be inferred accurately without odom history.
            if abs(age) > 0.03:
                return None
            return heading
        return wrap(heading + wrap(self.current_odom[2] - old[2]))

    def calculate_geometric_pose(self):
        """Independent global translation voting with known magnetic yaw.

        Every (observed cylinder, same-color mapped cylinder) pair votes for a
        possible robot position. Score these hypotheses using other observed
        cylinders and require a unique, multi-landmark consensus. No EKF pose
        or EKF association is used to produce the geometric estimate.
        """
        if self.current_odom is None or self.last_odom is None:
            return
        theta = self.magnetic_heading_at_current_odom()
        if theta is None:
            return
        now_t = self.last_odom[0]
        window = float(self.get_parameter('geometric_observation_window_s').value)
        color_gate = float(self.get_parameter('color_gate').value)
        gate = float(self.get_parameter('geometric_match_gate_m').value)
        min_count = int(self.get_parameter('geometric_min_landmarks').value)
        max_rms = float(self.get_parameter('geometric_max_rms_m').value)
        Rtheta = rotation(theta)
        obs = []
        for camera in ('front', 'rear'):
            for stamp, point, color in self.raw_observations[camera]:
                if abs(now_t - stamp) > window:
                    continue
                chroma = self.normalized_color(color)
                if chroma is None:
                    continue
                old_odom = self.odom_at(stamp)
                if old_odom is None:
                    continue
                point_odom = old_odom[:2] + rotation(old_odom[2]) @ point
                point_now = rotation(-self.current_odom[2]) @ (
                    point_odom - self.current_odom[:2])
                obs.append((point_now, chroma, camera))
        if len(obs) < min_count:
            return

        mapped_xy = np.asarray([[lm['x'], lm['y']] for lm in self.landmarks], dtype=float)
        mapped_colors = [self.normalized_color(lm['color_rgb']) for lm in self.landmarks]
        rotated = [Rtheta @ item[0] for item in obs]
        allowed = [[j for j, c in enumerate(mapped_colors)
                    if c is not None and np.linalg.norm(color - c) <= color_gate]
                   for _, color, _ in obs]

        def consensus(position):
            pairs = []
            for i, transformed in enumerate(rotated):
                expected_landmark = position + transformed
                for j in allowed[i]:
                    error = float(np.linalg.norm(mapped_xy[j] - expected_landmark))
                    if error <= gate:
                        pairs.append((error, i, j))
            pairs.sort()
            chosen, taken_obs, taken_map = [], set(), set()
            for error, i, j in pairs:
                if i not in taken_obs and j not in taken_map:
                    taken_obs.add(i)
                    taken_map.add(j)
                    chosen.append((i, j))
            if len(chosen) < min_count:
                return None
            # Re-estimate translation from matched pairs without EKF state.
            xy = np.mean([mapped_xy[j] - rotated[i] for i, j in chosen], axis=0)
            residuals = [float(np.linalg.norm(mapped_xy[j] - xy - rotated[i]))
                         for i, j in chosen]
            rms = math.sqrt(sum(d*d for d in residuals) / len(residuals))
            return xy, chosen, rms

        hypotheses = []
        for i, trans in enumerate(rotated):
            for j in allowed[i]:
                hypothesis = mapped_xy[j] - trans
                result = consensus(hypothesis)
                if result is not None:
                    xy, matches, rms = result
                    hypotheses.append((len(matches), rms, xy, matches))
        if not hypotheses:
            return
        hypotheses.sort(key=lambda h: (-h[0], h[1]))
        count, rms, xy, matches = hypotheses[0]
        if rms > max_rms:
            return

        # Require landmark observations to be spatially informative.
        spread = max(float(np.linalg.norm(rotated[i] - rotated[j]))
                     for i, _ in matches for j, _ in matches)
        if spread < float(self.get_parameter('geometric_min_landmark_spread_m').value):
            return

        # Equal-strength spatially distinct solutions indicate aliasing.
        # Do not choose one arbitrarily in a repetitive landmark field.
        margin = float(self.get_parameter('geometric_ambiguity_margin_m').value)
        separation = float(self.get_parameter('geometric_separation_m').value)
        for count2, rms2, xy2, _ in hypotheses[1:]:
            if count2 < count:
                break
            if np.linalg.norm(xy2 - xy) > separation and rms2 <= rms + margin:
                self.get_logger().warn('Geometric localization ambiguous; no pose published',
                                       throttle_duration_sec=3.0)
                return

        now = self.get_clock().now()
        pose = PoseWithCovarianceStamped()
        pose.header.frame_id = 'map'
        pose.header.stamp = now.to_msg()
        pose.pose.pose.position.x = float(xy[0])
        pose.pose.pose.position.y = float(xy[1])
        pose.pose.pose.orientation.z = math.sin(theta / 2)
        pose.pose.pose.orientation.w = math.cos(theta / 2)
        # Conservative estimate: center measurement noise + magnetic yaw error.
        dist = max(np.linalg.norm(rotated[i]) for i, _ in matches)
        mag_std = float(self.get_parameter('compass_heading_std_rad').value)
        meas_std = float(self.get_parameter('measurement_std_m').value)
        sigma_xy = max(0.05, rms, meas_std/math.sqrt(count), dist*mag_std)
        pose.pose.covariance[0] = sigma_xy**2
        pose.pose.covariance[7] = sigma_xy**2
        pose.pose.covariance[35] = mag_std**2
        for k in (2, 3, 4):
            pose.pose.covariance[k*6+k] = 1000.0
        self.last_valid_geometric_pose = pose
        self.recent_geometric_poses.append(pose)
        self.landmark_pose_pub.publish(pose)
        self.landmark_residual_pub.publish(Float64(data=float(rms)))
        self.landmark_matches_pub.publish(Int32(data=int(count)))
        self.geometric_last_valid_time = now.nanoseconds * 1e-9
        self.get_logger().info(
            f'Geometric pose: x={xy[0]:.2f}, y={xy[1]:.2f}, '
            f'yaw={math.degrees(theta):.1f} deg, matched={count}, rms={rms:.3f}m',
            throttle_duration_sec=2.0)

    def on_reset_request(self, msg):
        """Apply only a recent, independently validated cylinder+mag pose.

        This node is sole owner of EKF X/P and map->odom. A request must match
        the latest accepted geometric pose, so arbitrary external pose messages
        do not reset localization. This is a ROS topic, not an authenticated API:
        use only in a trusted simulation ROS graph.
        """
        if msg.header.frame_id != 'map' or self.current_odom is None:
            return
        if self.last_valid_geometric_pose is None or self.geometric_last_valid_time is None:
            return
        now = self.get_clock().now().nanoseconds * 1e-9
        if not (0 <= now - self.geometric_last_valid_time <= float(self.get_parameter('reset_max_age_s').value)):
            return
        request_t = msg_time(msg.header.stamp)
        if not (0 <= now - request_t <= float(self.get_parameter('reset_max_age_s').value)):
            return
        refs = [p for p in self.recent_geometric_poses
                if abs(msg_time(p.header.stamp) - request_t) <= 1e-5]
        if not refs:
            return
        if self.last_reset_request_stamp is not None and request_t == self.last_reset_request_stamp:
            return
        ref = refs[-1]
        x = float(ref.pose.pose.position.x)
        y = float(ref.pose.pose.position.y)
        th = yaw(ref.pose.pose.orientation)
        rx = float(msg.pose.pose.position.x)
        ry = float(msg.pose.pose.position.y)
        rth = yaw(msg.pose.pose.orientation)
        if not all(math.isfinite(v) for v in (x, y, th, rx, ry, rth)):
            return
        if math.hypot(x-rx,y-ry) > float(self.get_parameter('reset_max_geometric_difference_m').value):
            return
        if abs(wrap(th-rth)) > float(self.get_parameter('reset_max_heading_difference_rad').value):
            return
        c = ref.pose.covariance
        sx = math.sqrt(max(0.,float(c[0])))
        sy = math.sqrt(max(0.,float(c[7])))
        if max(sx,sy) > float(self.get_parameter('reset_max_position_std_m').value):
            return
        # Reset EKF estimate and covariance. The geometric pose already includes
        # magnetometer heading. Odometry baseline is unchanged so future deltas
        # propagate from the corrected map pose without integrating twice.
        self.X = np.array([x, y, th],dtype=float)
        self.P = np.diag([max(float(c[0]), 0.05**2),
                          max(float(c[7]), 0.05**2),
                          max(float(c[35]), 0.06**2)])
        self.last_reset_request_stamp = request_t
        self.last_landmark_fusion.clear()
        self.publish_estimate()
        ack = PoseWithCovarianceStamped()
        ack.header.frame_id = 'map'
        ack.header.stamp = self.get_clock().now().to_msg()
        ack.pose.pose.position.x = x
        ack.pose.pose.position.y = y
        ack.pose.pose.orientation.z = math.sin(th/2)
        ack.pose.pose.orientation.w = math.cos(th/2)
        ack.pose.covariance = ref.pose.covariance
        self.reset_ack_pub.publish(ack)
        self.get_logger().warn(
            f'Applied validated geometric EKF reset: ({x:.2f}, {y:.2f}, {th:.3f} rad)')

    def publish_estimate(self):
        if self.current_odom is None:
            return
        stamp = self.get_clock().now().to_msg()
        map_odom_yaw = wrap(self.X[2] - self.current_odom[2])
        map_odom_xy = (self.X[:2] -
                       rotation(map_odom_yaw) @ self.current_odom[:2])

        tf = TransformStamped()
        tf.header.frame_id = 'map'
        tf.header.stamp = stamp
        tf.child_frame_id = 'odom'
        tf.transform.translation.x = float(map_odom_xy[0])
        tf.transform.translation.y = float(map_odom_xy[1])
        tf.transform.rotation.z = math.sin(map_odom_yaw / 2)
        tf.transform.rotation.w = math.cos(map_odom_yaw / 2)
        self.broadcaster.sendTransform(tf)

        pose = PoseWithCovarianceStamped()
        pose.header.frame_id = 'map'
        pose.header.stamp = stamp
        pose.pose.pose.position.x = float(self.X[0])
        pose.pose.pose.position.y = float(self.X[1])
        pose.pose.pose.orientation.z = math.sin(self.X[2] / 2)
        pose.pose.pose.orientation.w = math.cos(self.X[2] / 2)
        for i, index in enumerate((0, 1, 5)):
            for j, jndex in enumerate((0, 1, 5)):
                pose.pose.covariance[index * 6 + jndex] = float(self.P[i, j])
        self.pose_pub.publish(pose)


def main():
    rclpy.init()
    node = LandmarkLocalizer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
