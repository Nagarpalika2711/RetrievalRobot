#!/usr/bin/env python3

"""Monitor localization consistency.

Phase 1: diagnostics only.
Does not stop the robot or reset localization.
"""

import math

import rclpy
from rclpy.node import Node

from geometry_msgs.msg import PoseWithCovarianceStamped
from sensor_msgs.msg import MagneticField
from std_msgs.msg import Bool, Float64, String


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def quaternion_yaw(q):
    return math.atan2(
        2.0 * (q.w * q.z + q.x * q.y),
        1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    )


class LocalizationSupervisor(Node):

    def __init__(self):
        super().__init__('localization_supervisor')

        # ============================================
        # Parameters
        # ============================================

        self.declare_parameter('heading_tolerance_rad', 0.20)
        self.declare_parameter('max_position_std_m', 0.50)
        self.declare_parameter('max_yaw_std_rad', 0.30)
        self.declare_parameter('sensor_timeout_s', 1.0)
        self.declare_parameter('failure_count', 5)

        self.heading_tolerance = float(
            self.get_parameter('heading_tolerance_rad').value
        )
        self.max_position_std = float(
            self.get_parameter('max_position_std_m').value
        )
        self.max_yaw_std = float(
            self.get_parameter('max_yaw_std_rad').value
        )
        self.timeout = float(
            self.get_parameter('sensor_timeout_s').value
        )
        self.failure_limit = max(
            1, int(self.get_parameter('failure_count').value)
        )

        # ============================================
        # State
        # ============================================

        self.ekf_yaw = None
        self.mag_yaw = None
        self.position_std = None
        self.yaw_std = None

        self.last_pose_time = None
        self.last_mag_time = None

        self.failure_counter = 0
        self.unreliable = False

        # ============================================
        # Subscribers
        # ============================================

        self.create_subscription(
            PoseWithCovarianceStamped,
            '/localization/pose',
            self.pose_callback,
            10
        )

        self.create_subscription(
            MagneticField,
            '/magnetometer',
            self.magnetometer_callback,
            20
        )

        # ============================================
        # Diagnostic publishers
        # ============================================

        self.status_pub = self.create_publisher(
            String,
            '/localization/status',
            10
        )

        self.heading_error_pub = self.create_publisher(
            Float64,
            '/localization/heading_error',
            10
        )

        self.unreliable_pub = self.create_publisher(
            Bool,
            '/localization/unreliable',
            10
        )

        self.create_timer(0.1, self.check_localization)

        self.get_logger().info(
            'Localization supervisor started: MONITOR ONLY'
        )

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    # ================================================
    # EKF Pose Callback
    # ================================================

    def pose_callback(self, msg):

        q = msg.pose.pose.orientation
        cov = msg.pose.covariance

        self.ekf_yaw = quaternion_yaw(q)

        # ROS 6x6 pose covariance:
        # x = 0, y = 7, yaw = 35
        xy_var = max(0.0, cov[0], cov[7])
        yaw_var = max(0.0, cov[35])

        self.position_std = math.sqrt(xy_var)
        self.yaw_std = math.sqrt(yaw_var)

        self.last_pose_time = self.now()

    # ================================================
    # Magnetometer Callback
    # ================================================

    def magnetometer_callback(self, msg):

        bx = msg.magnetic_field.x
        by = msg.magnetic_field.y

        if not all(math.isfinite(v) for v in (bx, by)):
            return

        if math.hypot(bx, by) < 1e-7:
            return

        # Matches existing Gazebo simulation's
        # synthetic world +X magnetic field.
        # Assumes sensor axes align with base_link.
        self.mag_yaw = wrap(math.atan2(-by, bx))

        self.last_mag_time = self.now()

    # ================================================
    # Localization Monitoring
    # ================================================

    def check_localization(self):

        now = self.now()
        reasons = []

        pose_fresh = (
            self.last_pose_time is not None
            and 0 <= now - self.last_pose_time <= self.timeout
        )

        mag_fresh = (
            self.last_mag_time is not None
            and 0 <= now - self.last_mag_time <= self.timeout
        )

        heading_error = None

        if not pose_fresh:
            reasons.append('POSE_UNAVAILABLE_OR_STALE')

        if not mag_fresh:
            reasons.append('MAGNETOMETER_UNAVAILABLE_OR_STALE')

        if pose_fresh and mag_fresh:

            heading_error = wrap(
                self.ekf_yaw - self.mag_yaw
            )

            error_msg = Float64()
            error_msg.data = float(heading_error)
            self.heading_error_pub.publish(error_msg)

            if abs(heading_error) > self.heading_tolerance:
                reasons.append('HEADING_DISAGREEMENT')

            if self.position_std > self.max_position_std:
                reasons.append('POSITION_UNCERTAINTY')

            if self.yaw_std > self.max_yaw_std:
                reasons.append('HEADING_UNCERTAINTY')

        if reasons:
            self.failure_counter += 1
        else:
            self.failure_counter = 0

        # Require persistent failure rather than
        # reacting to a single noisy measurement.
        if self.failure_counter >= self.failure_limit:
            self.unreliable = True
        elif not reasons:
            self.unreliable = False

        status = (
            'UNRELIABLE: ' + ','.join(reasons)
            if self.unreliable
            else 'SUSPECT: ' + ','.join(reasons)
            if reasons
            else 'NORMAL'
        )

        status_msg = String()
        status_msg.data = status
        self.status_pub.publish(status_msg)

        unreliable_msg = Bool()
        unreliable_msg.data = self.unreliable
        self.unreliable_pub.publish(unreliable_msg)

        if self.unreliable:
            self.get_logger().warn(
                f'Localization warning: {status}',
                throttle_duration_sec=2.0
            )


def main(args=None):
    rclpy.init(args=args)

    node = LocalizationSupervisor()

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
