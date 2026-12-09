#!/usr/bin/env python3
"""Ball retrieval: acquire visually, approach using odometry, capture with cutoff sensors.

The CNN is required to ACQUIRE a ball, but its detections are not required
continuously after the target is latched in the odom frame. If detections
stop, use odometry to keep approaching for a bounded distance and time.

Fail-safe: hold if odometry or either cutoff sensor is stale; stop and enter
FAULT if the approach exceeds its distance/time limits without capture.
"""
import math

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool, Float64MultiArray, String


def clamp(value, lo, hi):
    return max(lo, min(hi, value))


def wrap_angle(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def quaternion_yaw(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                      1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class RetrievalNavigation(Node):
    def __init__(self):
        super().__init__('retrieval_navigation')
        defaults = dict(
            use_sim_time=True,
            start_on_launch=False,
            ball_topic='/ball_detection',
            odom_topic='/odom',
            wheel_topic='/wheel_velocity_controller/commands',
            gripper_topic='/gripper_position_controller/commands',
            cutoff_left='/capture/cutoff_1/scan',
            cutoff_right='/capture/cutoff_2/scan',
            wheel_radius=0.1132,
            wheel_separation=0.76,
            heading_tolerance_rad=0.10,
            turn_gain=1.1,
            approach_speed_mps=0.60,
            creep_speed_mps=0.165,
            slow_distance_m=0.80,
            cutoff_distance_m=0.27,
            cutoff_confirm_frames=3,
            ball_timeout_s=1.0,      # Initial acquisition only
            cutoff_timeout_s=1.5,
            odom_timeout_s=1.5,
            max_wheel_rad_s=12.0,
            gripper_open_wait_s=1.2,
            capture_settle_s=1.0,
            max_approach_distance_m=1.50,
            max_approach_time_s=30.0,
            target_update_gate_m=0.35,
            # Once the visible ball surface reaches the robot's origin,
            # creep straight ahead until the cutoff sensors activate.
            final_straight_distance_m=0.25,
        )
        for key, value in defaults.items():
            if not self.has_parameter(key):
                self.declare_parameter(key, value)
        p = lambda key: self.get_parameter(key).value

        self.wheel_pub = self.create_publisher(
            Float64MultiArray, str(p('wheel_topic')), 10)
        self.gripper_pub = self.create_publisher(
            Float64MultiArray, str(p('gripper_topic')), 10)
        self.status_pub = self.create_publisher(String, '/retrieval/status', 10)
        self.create_subscription(PoseStamped, str(p('ball_topic')), self.ball_cb, 10)
        self.create_subscription(Odometry, str(p('odom_topic')), self.odom_cb, qos_profile_sensor_data)
        self.create_subscription(LaserScan, str(p('cutoff_left')),
                                 lambda msg: self.scan_cb(msg, 0), qos_profile_sensor_data)
        self.create_subscription(LaserScan, str(p('cutoff_right')),
                                 lambda msg: self.scan_cb(msg, 1), qos_profile_sensor_data)
        self.create_subscription(Bool, '/retrieval/start', self.start_cb, 10)
        self.create_subscription(Bool, '/retrieval/stop', self.stop_cb, 10)

        self.state = 'IDLE'
        self.state_enter = self.now()
        self.ball = None
        self.ball_seen = None
        self.odom = None                  # (x, y, yaw) in odom coordinates
        self.odom_seen = None
        self.target_odom = None           # Latched (x, y) in odom coordinates
        self.cutoff = [False, False]
        self.cutoff_seen = [None, None]
        self.confirm = 0
        self.approach_started = None
        self.approach_distance = 0.0
        self.previous_approach_position = None
        self.create_timer(0.1, self.tick)
        if bool(p('start_on_launch')):
            self.start()
        self.get_logger().info(
            'Retrieval ready: initial CNN lock, odometry-guided approach, cutoff capture')

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def param(self, key):
        return self.get_parameter(key).value

    def status(self, new_state):
        if self.state != new_state:
            self.get_logger().info(f'{self.state} -> {new_state}')
            self.state = new_state
            self.state_enter = self.now()
        msg = String()
        msg.data = self.state
        self.status_pub.publish(msg)

    def wheels(self, left, right):
        limit = float(self.param('max_wheel_rad_s'))
        msg = Float64MultiArray()
        msg.data = [clamp(left, -limit, limit), clamp(right, -limit, limit)]
        self.wheel_pub.publish(msg)

    def velocity(self, linear, angular):
        radius = float(self.param('wheel_radius'))
        separation = float(self.param('wheel_separation'))
        self.wheels((linear - separation * angular / 2.0) / radius,
                    (linear + separation * angular / 2.0) / radius)

    def stop(self):
        self.wheels(0.0, 0.0)

    def grippers(self, open_it):
        # Controller order: RF, LF, RB, LB
        msg = Float64MultiArray()
        msg.data = [0.540, -0.540, -0.540, 0.540] if open_it else [0.0] * 4
        self.gripper_pub.publish(msg)

    def start(self):
        self.stop()
        self.grippers(True)
        self.ball = None
        self.ball_seen = None
        self.target_odom = None
        self.confirm = 0
        self.approach_started = None
        self.approach_distance = 0.0
        self.previous_approach_position = None
        self.status('OPENING')

    def start_cb(self, msg):
        if msg.data:
            self.start()

    def stop_cb(self, msg):
        if msg.data:
            self.stop()
            self.status('IDLE')

    def fresh(self, stamp, timeout):
        return stamp is not None and 0.0 <= self.now() - stamp < float(timeout)

    def odom_cb(self, msg):
        pose = msg.pose.pose
        self.odom = (float(pose.position.x), float(pose.position.y),
                     quaternion_yaw(pose.orientation))
        self.odom_seen = self.now()
        if self.approach_started is not None and self.state in ('APPROACH', 'CREEP'):
            location = self.odom[:2]
            if self.previous_approach_position is not None:
                self.approach_distance += math.hypot(
                    location[0] - self.previous_approach_position[0],
                    location[1] - self.previous_approach_position[1])
            self.previous_approach_position = location

    def base_to_odom(self, x, y):
        ox, oy, yaw = self.odom
        return (ox + math.cos(yaw) * x - math.sin(yaw) * y,
                oy + math.sin(yaw) * x + math.cos(yaw) * y)

    def ball_cb(self, msg):
        if msg.header.frame_id != 'base_link':
            self.get_logger().warn(
                f'Expected ball in base_link, got {msg.header.frame_id}',
                throttle_duration_sec=3.0)
            return
        if self.state not in ('SEARCH', 'ALIGN', 'APPROACH', 'CREEP'):
            return
        if not self.fresh(self.odom_seen, self.param('odom_timeout_s')):
            return
        x, y, z = (float(msg.pose.position.x), float(msg.pose.position.y),
                   float(msg.pose.position.z))
        if not all(math.isfinite(v) for v in (x, y, z)) or x <= 0.0:
            return
        candidate = self.base_to_odom(x, y)
        if self.target_odom is not None:
            gap = math.hypot(candidate[0] - self.target_odom[0],
                             candidate[1] - self.target_odom[1])
            if gap > float(self.param('target_update_gate_m')):
                self.get_logger().warn(
                    f'Ignored ball detection {gap:.2f} m from latched target',
                    throttle_duration_sec=2.0)
                return
        self.ball = (x, y, z)
        self.ball_seen = self.now()
        self.target_odom = candidate

    def scan_cb(self, msg, index):
        valid = [float(r) for r in msg.ranges
                 if math.isfinite(r) and r > msg.range_min + 0.001]
        threshold = min(float(self.param('cutoff_distance_m')), msg.range_max - 0.005)
        self.cutoff[index] = bool(valid) and min(valid) < threshold
        self.cutoff_seen[index] = self.now()

    def relative_target(self):
        ox, oy, yaw = self.odom
        dx = self.target_odom[0] - ox
        dy = self.target_odom[1] - oy
        return (math.cos(yaw) * dx + math.sin(yaw) * dy,
                -math.sin(yaw) * dx + math.cos(yaw) * dy)

    def fault(self, reason):
        self.stop()
        self.status('FAULT')
        self.get_logger().error(reason)

    def tick(self):
        now = self.now()
        if self.state in ('IDLE', 'CAPTURED'):
            return
        if self.state == 'FAULT':
            self.stop()
            return
        if self.state == 'OPENING':
            self.stop()
            self.grippers(True)
            if now - self.state_enter >= float(self.param('gripper_open_wait_s')):
                self.status('SEARCH')
            return
        if self.state == 'CLOSING':
            self.stop()
            self.grippers(False)
            if now - self.state_enter >= float(self.param('capture_settle_s')):
                self.status('CAPTURED')
            return

        # Cutoff sensors are the capture authority. Do not move on stale readings.
        cutoff_fresh = all(self.fresh(t, self.param('cutoff_timeout_s'))
                           for t in self.cutoff_seen)
        if cutoff_fresh and all(self.cutoff):
            self.confirm += 1
        else:
            self.confirm = 0
        if self.confirm >= int(self.param('cutoff_confirm_frames')):
            self.stop()
            self.grippers(False)
            self.status('CLOSING')
            return
        if not cutoff_fresh:
            self.stop()
            self.get_logger().warn('Cutoff sensors stale; holding position',
                                   throttle_duration_sec=2.0)
            return
        if not self.fresh(self.odom_seen, self.param('odom_timeout_s')):
            self.stop()
            self.get_logger().warn('Odometry stale; holding position',
                                   throttle_duration_sec=2.0)
            return

        if self.target_odom is None:
            self.stop()
            self.status('SEARCH')
            self.get_logger().warn('Waiting for initial CNN ball detection',
                                   throttle_duration_sec=2.0)
            return

        x, y = self.relative_target()
        rng = math.hypot(x, y)
        bearing = math.atan2(y, x)

        # A fresh detection is only required while acquiring and aligning.
        # Once we begin the approach, the latched odom-frame target persists.
        if self.approach_started is None:
            if not self.fresh(self.ball_seen, self.param('ball_timeout_s')):
                self.stop()
                self.target_odom = None
                self.status('SEARCH')
                return
            if x < 0.0 or abs(bearing) > float(self.param('heading_tolerance_rad')):
                self.status('ALIGN')
                self.velocity(0.0, clamp(float(self.param('turn_gain')) * bearing,
                                         -0.65, 0.65))
                return
            self.approach_started = now
            self.previous_approach_position = self.odom[:2]
            self.approach_distance = 0.0
            self.get_logger().info('Ball locked; proceeding until cutoff or safety limit')

        if now - self.approach_started > float(self.param('max_approach_time_s')):
            self.fault('Approach timed out without confirmed cutoff')
            return
        if self.approach_distance > float(self.param('max_approach_distance_m')):
            self.fault('Approach distance limit reached without confirmed cutoff')
            return

        # The last visible point can be on the near surface, not the ball center.
        # After reaching that point, creep straight for a short bounded distance.
        slow = rng < float(self.param('slow_distance_m')) or x <= 0.0
        speed = float(self.param('creep_speed_mps') if slow else
                      self.param('approach_speed_mps'))
        angular = (clamp(float(self.param('turn_gain')) * bearing, -0.2, 0.2)
                   if x > float(self.param('final_straight_distance_m')) else 0.0)
        self.status('CREEP' if slow else 'APPROACH')
        self.velocity(speed, angular)
        if not self.fresh(self.ball_seen, self.param('ball_timeout_s')):
            self.get_logger().info(
                f'CNN lost; continuing on latched odometry target ({rng:.2f} m away)',
                throttle_duration_sec=3.0)


def main():
    rclpy.init()
    node = RetrievalNavigation()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.stop()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
