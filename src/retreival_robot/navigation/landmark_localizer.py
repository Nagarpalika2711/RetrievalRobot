#!/usr/bin/env python3
"""Known-map cylinder EKF localization with delayed-detection motion compensation.

The front and rear detectors publish cylinder MarkerArray positions expressed in
base_link at sensor acquisition time. This node maintains a timestamped odometry history and
moves those observations into the latest odometry base_link frame before EKF
association/correction. Landmark IDs and marker colors are not used for matching.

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
            'landmarks_json': '', 'initial_x': 0.0, 'initial_y': 0.0,
            'initial_yaw': 0.0, 'initial_std_xy': 0.25,
            'initial_std_yaw': 0.25, 'measurement_std_m': 0.12,
            'process_std_xy_per_m': 0.08, 'process_std_yaw_per_rad': 0.10,
            'association_gate_m': 0.75, 'mahalanobis_gate': 9.21,
            'max_measurement_age_s': 0.0,  # 0 disables arrival-age rejection; motion history still required
            'odom_history_s': 60.0,
            'diagnostic_logs': True,
            'use_gyro_heading': True, 'use_magnetometer_heading': True,
            'gyro_max_age_s': 0.25, 'gyro_history_s': 60.0,
            'gyro_rate_std_rad_s': 0.03,
            'compass_heading_std_rad': 0.06,
            'compass_max_age_s': 0.5, 'compass_gate_rad': 1.0,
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

        self.broadcaster = TransformBroadcaster(self)
        self.pose_pub = self.create_publisher(
            PoseWithCovarianceStamped, '/localization/pose', 10)
        self.odom_sub = self.create_subscription(
            Odometry, '/odom', self.on_odom, 30)
        self.imu_sub = self.create_subscription(
            Imu, '/imu/data', self.on_imu, 100)
        self.mag_sub = self.create_subscription(
            MagneticField, '/magnetometer', self.on_magnetometer, 30)
        self.mark_sub = self.create_subscription(
            MarkerArray, '/viz/detections', self.on_detections, 10)
        self.rear_mark_sub = self.create_subscription(
            MarkerArray, '/viz/detections_rear', self.on_detections, 10)
        self.timer = self.create_timer(0.05, self.publish_estimate)
        self.get_logger().info(
            'EKF localizer started: odom translation, IMU gyro yaw prediction, '
            'magnetometer yaw correction ON, dual-camera delayed-cylinder compensation; no age-only drop.')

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
        if not bool(self.get_parameter('use_magnetometer_heading').value):
            return
        if self.last_odom is None:
            return
        t = msg_time(msg.header.stamp)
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
            self.last_mag_stamp = None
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

    def on_detections(self, msg):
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
        delays = []
        skipped = 0
        missing_history = 0
        future_stamp = 0
        invalid_stamp = 0
        stale_age = 0

        # Bring each historical base_link observation forward into the latest
        # base_link using odometry. This corrects detection/odom timing mismatch.
        for mark in valid_marks:
            sensor_t = msg_time(mark.header.stamp)
            if sensor_t <= 0 or not math.isfinite(sensor_t):
                skipped += 1
                invalid_stamp += 1
                continue
            if sensor_t > now + 0.1:
                skipped += 1
                future_stamp += 1
                continue
            # A zero maximum age explicitly disables arrival-age rejection.
            # Historical odometry is still needed to move the observed point
            # into the current base_link. Never treat an old point as current.
            if max_age > 0.0 and now - sensor_t > max_age:
                skipped += 1
                stale_age += 1
                continue
            # Handle small bridge/scheduling skew when odometry trails camera.
            if odom_t < sensor_t <= odom_t + 0.15:
                sensor_t = odom_t
            old_odom = self.odom_at(sensor_t)
            if old_odom is None:
                skipped += 1
                missing_history += 1
                continue
            obs_old = np.array([mark.pose.position.x,
                                mark.pose.position.y], dtype=float)
            point_odom = old_odom[:2] + rotation(old_odom[2]) @ obs_old
            obs_now = rotation(-self.current_odom[2]) @ (
                point_odom - self.current_odom[:2])
            observations.append(obs_now)
            delays.append(odom_t - sensor_t)

        if bool(self.get_parameter('diagnostic_logs').value):
            if delays:
                self.get_logger().info(
                    f'Detection->odom delay: {max(delays):.3f} s | '
                    f'compensated: {len(observations)} | skipped: {skipped} '
                    f'(history={missing_history}, future={future_stamp}, '
                    f'invalid={invalid_stamp}, age={stale_age})',
                    throttle_duration_sec=2.0)
            elif skipped:
                self.get_logger().warn(
                    f'Skipped {skipped} cylinders: history_missing={missing_history}, '
                    f'future_stamp={future_stamp}, invalid_stamp={invalid_stamp}, '
                    f'age_limit={stale_age}; odom history must cover acquisition time',
                    throttle_duration_sec=2.0)

        if not observations:
            return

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
                if dist <= gate:
                    candidates.append((dist, i, j))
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
        for i, j in matches:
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

        if matched:
            self.get_logger().info(
                f'EKF corrected using {matched} cylinders',
                throttle_duration_sec=3.0)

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
