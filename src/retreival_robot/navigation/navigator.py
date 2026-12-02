#!/usr/bin/env python3
"""Turn-go-turn navigator with validated automatic localization recovery.

Normal control follows the EKF map pose. A fresh multi-landmark geometric fix and
magnetic heading supervise it. Persistent disagreement triggers STOP -> RESET ->
ACK -> VERIFY -> REPLAN the retained goal; only the localizer owns map->odom.
No trusted geometric fix means no reset; prolonged absence can stop navigation.
Use with landmark_localizer_auto_reset.py, not the older geometric localizer.
"""
import math

import rclpy
from rclpy.node import Node
from rclpy.time import Time
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from nav_msgs.msg import Path, Odometry
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
from sensor_msgs.msg import MagneticField, Imu
from std_msgs.msg import Float64MultiArray, Bool, Float64, String, Int32
from tf2_ros import Buffer, TransformListener, TransformException


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def yaw(q):
    return math.atan2(2.0*(q.w*q.z + q.x*q.y), 1.0 - 2.0*(q.y*q.y + q.z*q.z))


def rotate_vector(q, v):
    """Apply quaternion q to 3-vector v without an additional dependency."""
    x, y, z, w = q.x, q.y, q.z, q.w
    n = math.sqrt(x*x + y*y + z*z + w*w)
    if n < 1e-12:
        return None
    x, y, z, w = x/n, y/n, z/n, w/n
    # v' = v + 2w(q_xyz cross v) + 2(q_xyz cross (q_xyz cross v))
    cx = y*v[2]-z*v[1]
    cy = z*v[0]-x*v[2]
    cz = x*v[1]-y*v[0]
    dx = y*cz-z*cy
    dy = z*cx-x*cz
    dz = x*cy-y*cx
    return (v[0]+2*(w*cx+dx), v[1]+2*(w*cy+dy), v[2]+2*(w*cz+dz))


class Navigator(Node):
    def __init__(self):
        super().__init__('navigator')
        defaults = {
            'wheel_radius': 0.1132,
            'wheel_separation': 0.76,
            'linear_speed': 1.132,
            'max_angular_speed': 10.0,
            'heading_gain': 1.8,
            'distance_tolerance': 0.16,
            'heading_tolerance': 0.15,
            'max_wheel_rad_s': 10.0,
            # New final-orientation verification settings.
            'final_heading_tolerance': 0.09,
            'final_turn_gain': 0.9,
            'final_max_omega_rad_s': 0.22,
            'settle_time_s': 0.7,
            'still_gyro_rad_s': 0.035,
            'mag_max_age_s': 0.35,
            'imu_max_age_s': 0.35,
            'final_timeout_s': 20.0,
            'min_magnetic_xy_tesla': 1.0e-7,
            'magnetic_heading_offset_rad': 0.0,
            'max_heading_disagreement_rad': 0.6,
            # Safety watchdog: require a fresh supervisor verdict before motion.
            'supervisor_timeout_s': 1.5,
            # Dual-source checks; reset is applied by the companion localizer.
            'require_external_supervisor': False,
            'position_error_tolerance_m': 0.50,
            'heading_error_tolerance_rad': 0.20,
            'consecutive_fault_cycles': 5,
            'ekf_pose_max_age_s': 0.60,
            'geometric_pose_max_age_s': 0.65,
            'supervision_mag_max_age_s': 0.50,
            'max_geometric_position_std_m': 0.45,
            'geometric_lock_required': False,
            'geometric_loss_timeout_s': 8.0,
            'recovery_settle_s': 0.8,
            'recovery_stationary_gyro_rad_s': 0.05,
            'recovery_stationary_linear_m_s': 0.05,
            'recovery_min_stationary_fixes': 2,
            'recovery_fix_consistency_m': 0.25,
            'recovery_fix_heading_consistency_rad': 0.12,
            'recovery_wait_for_fix_s': 6.0,
            'reset_ack_timeout_s': 2.5,
            'recovery_verify_timeout_s': 3.5,
            'recovery_position_tolerance_m': 0.35,
            'recovery_heading_tolerance_rad': 0.15,
            'max_auto_recoveries_per_goal': 3,
            'max_reset_position_jump_m': 8.0,
            'min_geometric_matches_for_reset': 3,
            'max_geometric_rms_for_reset_m': 0.20,
            'recovery_max_geo_mag_heading_error_rad': 0.15,
            'reset_request_repeat_s': 0.5,
            'replan_timeout_s': 8.0,

        }
        for key, value in defaults.items():
            self.declare_parameter(key, value)

        self.path = []
        self.index = 0
        self.active = False
        self.final_yaw = None
        self.requested_yaw = None
        self.state = 'IDLE'  # IDLE, FOLLOW, SETTLE, VERIFY, CORRECT, COMPLETE, FAILED
        self.state_since = None
        self.final_since = None
        self.mag_heading = None
        self.mag_stamp = None
        self.gyro_rate = None
        self.gyro_stamp = None
        self.odom_linear_speed = None
        self.odom_motion_stamp = None
        self.last_mag_frame = None
        self.mag_frame_warned = False
        self.ekf_pose = None
        self.ekf_stamp = None
        self.geometric_pose = None
        self.geometric_stamp = None
        self.geometric_valid = False
        self.last_valid_geometric_receipt = None
        self.ever_geometric = False
        self.integrity_bad_cycles = 0
        self.latest_position_error = None
        self.latest_heading_error = None
        self.goal = None
        self.recovery_count = 0
        self.recovery_started = None
        self.reset_requested_at = None
        self.reset_ack = None
        self.recovery_fixes = []
        self.recovery_stationary_since = None
        self.recovery_reference = None
        self.last_accepted_geo_time = None
        self.geo_matches = None
        self.geo_rms = None
        self.geo_matches_received = None
        self.geo_rms_received = None
        self.pending_replan_at = None
        self.geo_lock_last_seen = None
        self.last_valid_geo_stamp = None

        self.fault_latched = False
        self.supervisor_unreliable = None
        self.supervisor_received_at = None

        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self)
        self.pub = self.create_publisher(Float64MultiArray, '/wheel_velocity_controller/commands', 10)
        path_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                              durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.path_sub = self.create_subscription(Path, '/planned_path', self.on_path, path_qos)
        self.task_sub = self.create_subscription(PoseStamped, '/get_task', self.on_new_task, 10)
        self.mag_sub = self.create_subscription(MagneticField, '/magnetometer', self.on_mag, 20)
        self.imu_sub = self.create_subscription(Imu, '/imu/data', self.on_imu, 30)
        self.odom_motion_sub = self.create_subscription(Odometry, '/odom', self.on_odom_motion, 30)
        self.ekf_pose_sub = self.create_subscription(
            PoseWithCovarianceStamped, '/localization/pose', self.on_ekf_pose, 10)
        self.geometric_pose_sub = self.create_subscription(
            PoseWithCovarianceStamped, '/localization/landmark_pose', self.on_geometric_pose, 10)
        self.geometric_valid_sub = self.create_subscription(
            Bool, '/localization/landmark_pose_valid', self.on_geometric_valid, 10)
        self.geo_matches_sub = self.create_subscription(
            Int32, '/localization/landmark_pose_matches', self.on_geo_matches, 10)
        self.geo_rms_sub = self.create_subscription(
            Float64, '/localization/landmark_pose_rms', self.on_geo_rms, 10)
        self.reset_request_pub = self.create_publisher(
            PoseWithCovarianceStamped, '/localization/reset_pose_request', 10)
        self.reset_ack_sub = self.create_subscription(
            PoseWithCovarianceStamped, '/localization/reset_pose_applied', self.on_reset_ack, 10)
        self.goal_pub = self.create_publisher(PoseStamped, '/get_task', 10)
        self.position_error_pub = self.create_publisher(
            Float64, '/navigation/position_disagreement', 10)
        self.heading_error_pub = self.create_publisher(
            Float64, '/navigation/heading_disagreement', 10)
        self.integrity_pub = self.create_publisher(
            String, '/navigation/integrity_status', 10)
        self.fault_sub = self.create_subscription(
            Bool, '/localization/unreliable', self.on_localization_fault, 10)
        self.reset_sub = self.create_subscription(
            Bool, '/navigation/reset_localization_fault', self.on_fault_reset, 10)
        self.timer = self.create_timer(0.1, self.step)
        self.get_logger().info(
            'Navigator: path following + stationary magnetometer final-heading verification; '
            'dual-source position + magnetic-heading integrity checks; automatic validated reset/replan.')

    def p(self, name):
        return self.get_parameter(name).value

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    @staticmethod
    def stamp_to_s(stamp):
        return stamp.sec + stamp.nanosec * 1e-9

    def enter(self, state):
        if state != self.state:
            self.state = state
            self.state_since = self.now()
            self.get_logger().info(f'Navigator state: {state}')

    def speed(self, left, right):
        # Last line of defense: all nonzero wheel commands pass through here.
        if self.fault_latched or self.integrity_bad_cycles > 0 or self.state in ('RECOVERY_SETTLE','RECOVERY_REQUEST','RECOVERY_VERIFY','WAIT_REPLAN','LOCALIZATION_FAULT') or (bool(self.p('require_external_supervisor')) and not self.supervisor_healthy()):
            left = right = 0.0
        limit = float(self.p('max_wheel_rad_s'))
        msg = Float64MultiArray()
        msg.data = [max(-limit, min(limit, left)), max(-limit, min(limit, right))]
        self.pub.publish(msg)

    def stop(self):
        self.speed(0.0, 0.0)

    def turn(self, omega):
        radius, sep = float(self.p('wheel_radius')), float(self.p('wheel_separation'))
        self.speed((-omega*sep/2)/radius, (omega*sep/2)/radius)

    def supervisor_healthy(self):
        if self.supervisor_unreliable is not False:
            return False
        if self.supervisor_received_at is None:
            return False
        age = self.now() - self.supervisor_received_at
        return 0.0 <= age <= float(self.p('supervisor_timeout_s'))

    def latch_fault(self, reason):
        if not self.fault_latched:
            self.fault_latched = True
            self.active = False
            # Preserve goal for diagnostics, but do not auto-recover from invalid references.
            self.path = []
            self.index = 0
            self.final_since = None
            self.enter('LOCALIZATION_FAULT')
            self.get_logger().error(f'LOCALIZATION FAULT: {reason}. Wheels stopped; manual reset required.')
        self.stop()

    def on_localization_fault(self, msg):
        self.supervisor_unreliable = bool(msg.data)
        self.supervisor_received_at = self.now()
        if self.supervisor_unreliable and bool(self.p('require_external_supervisor')):
            self.latch_fault('external supervisor reports unreliable localization')

    def on_fault_reset(self, msg):
        if not msg.data or not self.fault_latched:
            return
        if bool(self.p('require_external_supervisor')) and not self.supervisor_healthy():
            self.get_logger().warn('Fault reset rejected: external supervisor is unhealthy or stale')
            self.stop()
            return
        good, reason = self.integrity_check()
        if not good or not self.geometric_ready():
            self.get_logger().warn(f'Fault reset rejected: {reason}; fresh valid geometric fix required')
            self.stop()
            return
        self.fault_latched = False
        self.integrity_bad_cycles = 0
        self.active = False
        self.path = []
        self.index = 0
        self.requested_yaw = None
        self.final_since = None
        self.enter('IDLE')
        self.stop()
        self.get_logger().info('Localization fault manually cleared. Send a NEW task to replan.')

    def on_ekf_pose(self, msg):
        if msg.header.frame_id != 'map':
            return
        stamp = self.stamp_to_s(msg.header.stamp)
        if stamp <= 0:
            return
        self.ekf_pose = msg
        self.ekf_stamp = stamp

    def on_geometric_pose(self, msg):
        if msg.header.frame_id != 'map':
            return
        stamp = self.stamp_to_s(msg.header.stamp)
        if stamp <= 0:
            return
        self.geometric_pose = msg
        self.geometric_stamp = stamp
        # After stopping, collect distinct geometric fixes computed at rest.
        # A previously cached pre-stop pose cannot be used to reset the EKF.
        if (self.state in ('RECOVERY_SETTLE', 'RECOVERY_REQUEST') and
                self.recovery_stationary_since is not None and
                stamp >= self.recovery_stationary_since and
                (not self.recovery_fixes or stamp > self.recovery_fixes[-1][0] + 1e-4)):
            p = msg.pose.pose
            self.recovery_fixes.append((stamp, p.position.x, p.position.y, yaw(p.orientation)))
            self.recovery_fixes = self.recovery_fixes[-12:]

    def on_geo_matches(self, msg):
        self.geo_matches = int(msg.data)
        self.geo_matches_received = self.now()

    def on_geo_rms(self, msg):
        self.geo_rms = float(msg.data)
        self.geo_rms_received = self.now()

    def on_reset_ack(self, msg):
        # Only accept an acknowledgment after our request; verify pose in a later callback.
        if self.state != 'RECOVERY_REQUEST' or self.reset_requested_at is None:
            return
        if msg.header.frame_id != 'map':
            return
        if not self.fresh(self.stamp_to_s(msg.header.stamp), 'ekf_pose_max_age_s'):
            return
        self.reset_ack = msg
        self.enter('RECOVERY_VERIFY')

    def on_geometric_valid(self, msg):
        self.geometric_valid = bool(msg.data)
        if self.geometric_valid and self.geometric_pose is not None:
            if self.fresh(self.geometric_stamp, 'geometric_pose_max_age_s'):
                self.ever_geometric = True
                self.last_valid_geometric_receipt = self.now()

    def geometric_ready(self):
        if not self.geometric_valid or self.geometric_pose is None:
            return False
        if not self.fresh(self.geometric_stamp, 'geometric_pose_max_age_s'):
            return False
        cov = self.geometric_pose.pose.covariance
        std = math.sqrt(max(0.0, float(cov[0]), float(cov[7])))
        return math.isfinite(std) and std <= float(self.p('max_geometric_position_std_m'))

    def geometric_recovery_ready(self):
        if not self.geometric_ready() or not self.fresh(self.mag_stamp, 'supervision_mag_max_age_s'):
            return False
        if self.geo_matches is None or self.geo_rms is None:
            return False
        now = self.now()
        if (self.geo_matches_received is None or self.geo_rms_received is None
                or now - self.geo_matches_received > 1.0
                or now - self.geo_rms_received > 1.0):
            return False
        if (self.geo_matches < int(self.p('min_geometric_matches_for_reset'))
                or not math.isfinite(self.geo_rms)
                or self.geo_rms > float(self.p('max_geometric_rms_for_reset_m'))):
            return False
        return abs(wrap(yaw(self.geometric_pose.pose.pose.orientation) - self.mag_heading)) <= float(
            self.p('recovery_max_geo_mag_heading_error_rad'))

    def recovery_fixes_consistent(self):
        """At least two new, stationary, mutually consistent geometry fixes."""
        if not self.geometric_recovery_ready() or self.recovery_stationary_since is None:
            return False
        n = max(2, int(self.p('recovery_min_stationary_fixes')))
        candidates = [f for f in self.recovery_fixes
                      if f[0] >= self.recovery_stationary_since]
        if len(candidates) < n:
            return False
        reference = candidates[-1]
        good = [f for f in candidates
                if math.hypot(f[1]-reference[1], f[2]-reference[2])
                <= float(self.p('recovery_fix_consistency_m')) and
                abs(wrap(f[3]-reference[3]))
                <= float(self.p('recovery_fix_heading_consistency_rad'))]
        if len(good) < n:
            return False
        # The *latest* published fix must match the stationary consensus.
        return (abs(self.geometric_stamp-reference[0]) < 1e-3 and
                self.fresh(self.geometric_stamp, 'geometric_pose_max_age_s'))

    def start_recovery(self, reason):
        if self.goal is None or self.recovery_count >= int(self.p('max_auto_recoveries_per_goal')):
            self.latch_fault('no retained goal or recovery attempt limit reached: ' + reason)
            return
        # Always stop first. A geometric fix may become usable *after* camera
        # motion settles; requiring it before stopping would deadlock recovery.
        self.recovery_count += 1
        self.recovery_started = self.now()
        self.recovery_stationary_since = None
        self.recovery_fixes = []
        self.recovery_reference = None
        self.reset_requested_at = None
        self.reset_ack = None
        self.active = False
        self.path = []
        self.index = 0
        self.final_since = None
        self.integrity_bad_cycles = 0
        self.enter('RECOVERY_SETTLE')
        self.stop()
        self.get_logger().warn(
            f'Stopped for localization recovery (attempt {self.recovery_count}): {reason}. '
            'Waiting for fresh stationary cylinder geometry and compass heading.')

    def recovery_step(self):
        self.stop()
        self.integrity_pub.publish(String(data='RECOVERING: ' + self.state))
        now = self.now()
        if self.state == 'RECOVERY_SETTLE':
            # Allow the robot and depth cameras to settle; gyroscope verifies
            # angular stillness. Never reuse old moving-camera observations.
            if now - self.recovery_started < float(self.p('recovery_settle_s')):
                return
            if (not self.fresh(self.gyro_stamp, 'imu_max_age_s') or
                    self.gyro_rate is None or
                    abs(self.gyro_rate) > float(self.p('recovery_stationary_gyro_rad_s')) or
                    not self.fresh(self.odom_motion_stamp, 'ekf_pose_max_age_s') or
                    self.odom_linear_speed is None or
                    self.odom_linear_speed > float(self.p('recovery_stationary_linear_m_s'))):
                self.recovery_stationary_since = None
                self.recovery_fixes.clear()
                if now - self.recovery_started > float(self.p('recovery_wait_for_fix_s')):
                    self.latch_fault('robot did not settle / IMU gyro unavailable for recovery')
                return
            if self.recovery_stationary_since is None:
                self.recovery_stationary_since = now
                self.recovery_fixes.clear()
                self.get_logger().info('Robot stationary; collecting NEW cylinder localization fixes')
                return
            if not self.recovery_fixes_consistent():
                if now - self.recovery_started > float(self.p('recovery_wait_for_fix_s')):
                    self.latch_fault('no consistent fresh cylinder pose after stopping')
                return
            if self.ekf_pose is None or not self.fresh(self.ekf_stamp, 'ekf_pose_max_age_s'):
                return
            geo = self.geometric_pose.pose.pose.position
            ekf = self.ekf_pose.pose.pose.position
            jump = math.hypot(geo.x-ekf.x, geo.y-ekf.y)
            if jump > float(self.p('max_reset_position_jump_m')):
                self.latch_fault(f'Geometric correction jump {jump:.2f} m exceeds configured safe bound')
                return
            self.recovery_reference = (self.geometric_stamp, geo.x, geo.y, self.mag_heading)
            self.enter('RECOVERY_REQUEST')
            self.reset_requested_at = None
            return
        if self.state == 'RECOVERY_REQUEST':
            if self.reset_requested_at is not None and now - self.reset_requested_at > float(self.p('reset_ack_timeout_s')):
                self.latch_fault('EKF localizer did not acknowledge the geometric pose reset')
                return
            if not self.recovery_fixes_consistent():
                if now - self.state_since > float(self.p('recovery_verify_timeout_s')):
                    self.latch_fault('stationary geometric fix expired before EKF reset')
                return
            if self.reset_requested_at is None or now - self.reset_requested_at >= float(self.p('reset_request_repeat_s')):
                # The localizer validates requested pose against its own accepted
                # geometric solution, applies XY+yaw, and publishes an ACK.
                self.reset_request_pub.publish(self.geometric_pose)
                if self.reset_requested_at is None:
                    self.reset_requested_at = now
                self.integrity_pub.publish(String(data='RECOVERING: requesting EKF XY/yaw reset'))
            return
        if self.state == 'RECOVERY_VERIFY':
            if now - self.state_since > float(self.p('recovery_verify_timeout_s')):
                self.latch_fault('corrected EKF pose did not pass verification')
                return
            if self.ekf_pose is None or self.reset_ack is None:
                return
            if self.ekf_stamp is None or self.ekf_stamp <= self.stamp_to_s(self.reset_ack.header.stamp):
                return
            # Verify against the ACK'ed reset state; a brief new camera dropout
            # should not invalidate a reset already confirmed by the localizer.
            ekf = self.ekf_pose.pose.pose
            ref = self.reset_ack.pose.pose
            dist = math.hypot(ekf.position.x-ref.position.x, ekf.position.y-ref.position.y)
            dh = abs(wrap(yaw(ekf.orientation)-yaw(ref.orientation)))
            if (dist > float(self.p('recovery_position_tolerance_m')) or
                    dh > float(self.p('recovery_heading_tolerance_rad'))):
                return
            self.enter('WAIT_REPLAN')
            self.pending_replan_at = now
            self.path = []
            self.index = 0
            self.goal_pub.publish(self.goal)
            self.get_logger().info('Geometric XY + magnetic yaw reset verified; replanning same goal')
            return
        if self.state == 'WAIT_REPLAN':
            self.integrity_pub.publish(String(data='RECOVERING: waiting for new planned path'))
            if now - self.pending_replan_at > float(self.p('replan_timeout_s')):
                self.latch_fault('planner did not publish a fresh path after recovery')
            return

    def integrity_check(self):
        """Return (healthy, reason). Run on each timer tick while driving.

        The geometric estimate is sparse, so we compare when fresh and allow a
        finite gap after the last validated fix. Missing data cannot grant a
        reset. Magnetic heading is always required while moving.
        """
        if self.ekf_pose is None or not self.fresh(self.ekf_stamp, 'ekf_pose_max_age_s'):
            return False, 'EKF pose unavailable or stale'
        if not self.fresh(self.mag_stamp, 'supervision_mag_max_age_s'):
            return False, 'Magnetometer heading unavailable or stale'
        pose = self.ekf_pose.pose.pose
        heading = yaw(pose.orientation)
        h_error = abs(wrap(heading - self.mag_heading))
        self.latest_heading_error = h_error
        self.heading_error_pub.publish(Float64(data=h_error))
        if h_error > float(self.p('heading_error_tolerance_rad')):
            return False, f'Heading disagreement {h_error:.3f} rad'
        if self.geometric_ready():
            geo = self.geometric_pose.pose.pose.position
            pos_error = math.hypot(pose.position.x - geo.x, pose.position.y - geo.y)
            self.latest_position_error = pos_error
            self.position_error_pub.publish(Float64(data=pos_error))
            self.ever_geometric = True
            self.last_valid_geometric_receipt = self.now()
            if pos_error > float(self.p('position_error_tolerance_m')):
                return False, f'Position disagreement {pos_error:.3f} m'
        elif bool(self.p('geometric_lock_required')):
            if not self.ever_geometric:
                return False, 'No validated geometric localization yet'
            age = self.now() - self.last_valid_geometric_receipt
            if age > float(self.p('geometric_loss_timeout_s')):
                return False, f'Geometric localization lost for {age:.2f} s'
        return True, 'Pose and heading consistent'

    def on_new_task(self, msg):
        # Replanning publishes our retained goal on /get_task. Ignore its echo
        # so the navigator does not accidentally discard a newly planned path.
        if self.state == 'WAIT_REPLAN' and self.goal is not None:
            self.get_logger().info('Keeping retained destination during recovery replan')
            return
        if self.state in ('RECOVERY_SETTLE', 'RECOVERY_REQUEST', 'RECOVERY_VERIFY'):
            self.get_logger().warn('New goal deferred: localization recovery in progress')
            return
        if self.fault_latched:
            self.stop()
            self.get_logger().warn('New task ignored while localization fault is latched')
            return
        if msg.header.frame_id == 'map':
            self.goal = msg
            self.recovery_count = 0 if self.state not in ('WAIT_REPLAN', 'RECOVERY_VERIFY') else self.recovery_count
        self.active = False
        self.path = []
        self.index = 0
        self.final_since = None
        self.requested_yaw = yaw(msg.pose.orientation) if msg.header.frame_id == 'map' else None
        if self.state != 'WAIT_REPLAN':
            self.enter('IDLE')
        self.stop()

    def on_path(self, msg):
        if self.fault_latched or self.state in ('RECOVERY_SETTLE','RECOVERY_REQUEST','RECOVERY_VERIFY'):
            self.stop()
            return
        if self.state == 'WAIT_REPLAN' and self.pending_replan_at is not None:
            # Ignore an earlier latched or delayed path generated before reset.
            path_stamp = self.stamp_to_s(msg.header.stamp)
            if path_stamp <= 0.0 or path_stamp < self.pending_replan_at - 0.15:
                self.get_logger().warn('Ignoring old/un-stamped path during recovery replan')
                return
        self.stop()
        self.active = False
        self.path = []
        self.index = 0
        self.final_since = None
        self.enter('IDLE')
        if msg.header.frame_id != 'map' or not msg.poses:
            self.get_logger().info('Path cleared; waiting for a valid new path.')
            return
        self.path = [(p.pose.position.x, p.pose.position.y) for p in msg.poses]
        self.final_yaw = self.requested_yaw if self.requested_yaw is not None else yaw(msg.poses[-1].pose.orientation)
        self.index = 1 if len(self.path) > 1 else 0
        self.active = True
        self.enter('FOLLOW')
        self.get_logger().info(f'Following {len(self.path)} waypoints; final map yaw {self.final_yaw:.3f} rad')

    def on_mag(self, msg):
        t = self.stamp_to_s(msg.header.stamp)
        if t <= 0.0:
            return
        b = msg.magnetic_field
        vec = (b.x, b.y, b.z)
        if not all(math.isfinite(v) for v in vec):
            return
        frame = msg.header.frame_id
        if not frame:
            return
        # The Xacro mounts magnetometer_sensor directly on base_link with no
        # sensor pose offset. Gazebo may publish a fully scoped sensor frame,
        # even though ROS TF does not contain a separate sensor frame.
        if frame == 'base_link' or frame.endswith('/base_link/magnetometer_sensor'):
            transformed = vec
        else:
            try:
                tr = self.tf.lookup_transform('base_link', frame, Time())
                transformed = rotate_vector(tr.transform.rotation, vec)
            except TransformException:
                if not self.mag_frame_warned:
                    self.get_logger().warn(f'No TF from magnetometer frame {frame} to base_link; verification blocked')
                    self.mag_frame_warned = True
                return
        if transformed is None:
            return
        bx, by, _ = transformed
        if math.hypot(bx, by) < float(self.p('min_magnetic_xy_tesla')):
            return
        # Calibrated for an artificial world magnetic field along map +X.
        self.mag_heading = wrap(math.atan2(-by, bx) + float(self.p('magnetic_heading_offset_rad')))
        self.mag_stamp = t
        self.last_mag_frame = frame

    def on_odom_motion(self, msg):
        t = self.stamp_to_s(msg.header.stamp)
        vx, vy = float(msg.twist.twist.linear.x), float(msg.twist.twist.linear.y)
        if t > 0 and math.isfinite(vx) and math.isfinite(vy):
            self.odom_linear_speed = math.hypot(vx, vy)
            self.odom_motion_stamp = t

    def on_imu(self, msg):
        t = self.stamp_to_s(msg.header.stamp)
        if t <= 0.0:
            return
        # Gyro-Z must be in base_link axes; avoid interpreting a differently aligned sensor.
        if msg.header.frame_id != 'base_link':
            try:
                tr = self.tf.lookup_transform('base_link', msg.header.frame_id, Time())
                value = rotate_vector(tr.transform.rotation,
                                      (msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z))
                if value is None:
                    return
                wz = value[2]
            except TransformException:
                return
        else:
            wz = msg.angular_velocity.z
        if math.isfinite(wz):
            self.gyro_rate, self.gyro_stamp = wz, t

    def fresh(self, stamp, limit):
        if stamp is None:
            return False
        delta = self.now() - stamp
        return -0.1 <= delta <= float(self.p(limit))

    def fail(self, message):
        self.stop()
        self.active = False
        self.enter('FAILED')
        self.get_logger().error(message)

    def step(self):
        if self.fault_latched:
            self.stop()
            return
        if self.state in ('RECOVERY_SETTLE','RECOVERY_REQUEST','RECOVERY_VERIFY','WAIT_REPLAN'):
            self.recovery_step()
            return
        # Optional compatibility with the older external supervisor.
        if bool(self.p('require_external_supervisor')) and not self.supervisor_healthy():
            self.latch_fault('external supervisor verdict missing, stale, or unreliable')
            return
        if self.active:
            good, reason = self.integrity_check()
            self.integrity_pub.publish(String(data=('OK' if good else 'CHECK: ') + reason))
            if not good:
                self.integrity_bad_cycles += 1
                self.stop()  # stop immediately, even during persistence window
                if self.integrity_bad_cycles >= int(self.p('consecutive_fault_cycles')):
                    self.start_recovery(reason)
                else:
                    self.get_logger().warn(reason, throttle_duration_sec=2.0)
                return
            self.integrity_bad_cycles = 0
        if not self.active:
            self.stop()
            return
        try:
            tr = self.tf.lookup_transform('map', 'base_link', Time())
        except TransformException:
            self.stop()
            return
        x, y = tr.transform.translation.x, tr.transform.translation.y
        heading = yaw(tr.transform.rotation)

        if self.state == 'FOLLOW':
            while self.index < len(self.path):
                gx, gy = self.path[self.index]
                dist = math.hypot(gx-x, gy-y)
                if dist >= float(self.p('distance_tolerance')):
                    break
                self.index += 1
            if self.index >= len(self.path):
                diff = wrap(self.final_yaw-heading)
                if abs(diff) < float(self.p('heading_tolerance')):
                    self.stop()
                    self.final_since = self.now()
                    self.enter('SETTLE')
                    return
                omega = max(-0.5, min(0.5, 1.8*diff))
                self.turn(omega)
                return
            gx, gy = self.path[self.index]
            diff = wrap(math.atan2(gy-y, gx-x)-heading)
            if abs(diff) > float(self.p('heading_tolerance')):
                v = 0.0
                omega = max(-0.5, min(0.5, float(self.p('heading_gain'))*diff))
            else:
                v = float(self.p('linear_speed'))
                omega = max(-0.2, min(0.2, float(self.p('heading_gain'))*diff))
            radius, sep = float(self.p('wheel_radius')), float(self.p('wheel_separation'))
            self.speed((v-omega*sep/2)/radius, (v+omega*sep/2)/radius)
            return

        # From here onward the robot rotates in place only; no translation commands.
        if self.final_since is not None and self.now() - self.final_since > float(self.p('final_timeout_s')):
            self.fail('Final heading verification timed out; robot stopped')
            return

        if self.state == 'SETTLE':
            self.stop()
            # Avoid approving the pose while wheels are still rotating.
            if not self.fresh(self.gyro_stamp, 'imu_max_age_s'):
                self.get_logger().warn('Waiting for fresh IMU to verify stopped rotation', throttle_duration_sec=3.0)
                self.state_since = self.now()
                return
            if abs(self.gyro_rate) > float(self.p('still_gyro_rad_s')):
                self.state_since = self.now()
                return
            if self.now() - self.state_since >= float(self.p('settle_time_s')):
                self.enter('VERIFY')
            return

        if self.state == 'VERIFY':
            self.stop()
            if not self.fresh(self.mag_stamp, 'mag_max_age_s'):
                self.get_logger().warn('Waiting for fresh magnetometer heading', throttle_duration_sec=3.0)
                return
            mag_error = wrap(self.final_yaw-self.mag_heading)
            # Cross-check prevents correcting toward a sensor convention that disagrees
            # substantially with the EKF's map-frame heading.
            disagreement = abs(wrap(self.mag_heading-heading))
            if disagreement > float(self.p('max_heading_disagreement_rad')):
                self.fail(f'Magnetometer disagrees with EKF by {disagreement:.3f} rad; check field/frame/calibration')
                return
            if abs(mag_error) <= float(self.p('final_heading_tolerance')):
                self.active = False
                self.enter('COMPLETE')
                self.get_logger().info(f'Goal complete: stationary compass error {mag_error:.3f} rad')
                return
            self.enter('CORRECT')
            return

        if self.state == 'CORRECT':
            if not self.fresh(self.mag_stamp, 'mag_max_age_s'):
                self.stop()
                self.get_logger().warn('Magnetometer stale; correction paused', throttle_duration_sec=3.0)
                return
            error = wrap(self.final_yaw-self.mag_heading)
            if abs(error) <= float(self.p('final_heading_tolerance')):
                self.stop()
                self.enter('SETTLE')
                return
            if abs(wrap(self.mag_heading-heading)) > float(self.p('max_heading_disagreement_rad')):
                self.fail('Magnetometer/EKF heading disagreement during correction')
                return
            omega = max(-float(self.p('final_max_omega_rad_s')),
                        min(float(self.p('final_max_omega_rad_s')),
                            float(self.p('final_turn_gain'))*error))
            self.turn(omega)
            return

        self.stop()

    def destroy_node(self):
        try:
            if rclpy.ok():
                self.stop()
        except Exception:
            pass
        return super().destroy_node()


def main():
    rclpy.init()
    node = Navigator()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
