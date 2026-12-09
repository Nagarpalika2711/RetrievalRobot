#!/usr/bin/env python3
"""Normal turn-go-turn navigator: no magnetometer or localization supervision.
Uses the map -> base_link TF produced by the EKF and follows /planned_path.
"""
import math

import rclpy
from rclpy.node import Node
from rclpy.time import Time
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from nav_msgs.msg import Path
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import Float64MultiArray, Bool
from tf2_ros import Buffer, TransformListener, TransformException


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def yaw(q):
    return math.atan2(2.0*(q.w*q.z + q.x*q.y), 1.0 - 2.0*(q.y*q.y + q.z*q.z))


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
        }
        for key, value in defaults.items():
            self.declare_parameter(key, value)

        self.path = []
        self.index = 0
        self.active = False
        self.final_yaw = None
        self.requested_yaw = None
        self.state = 'IDLE'
        self.state_since = None

        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self)
        self.pub = self.create_publisher(Float64MultiArray, '/wheel_velocity_controller/commands', 10)
        path_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                              durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.path_sub = self.create_subscription(Path, '/planned_path', self.on_path, path_qos)
        self.task_sub = self.create_subscription(PoseStamped, '/get_task', self.on_new_task, 10)
        self.retrieval_active = False
        gate_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                              durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(Bool, '/retrieval/control_active', self.on_retrieval_gate, gate_qos)
        self.timer = self.create_timer(0.1, self.step)
        self.get_logger().info('Normal navigator: turn-go-turn, no localization supervision or magnetometer')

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
        limit = float(self.p('max_wheel_rad_s'))
        msg = Float64MultiArray()
        msg.data = [max(-limit, min(limit, left)), max(-limit, min(limit, right))]
        self.pub.publish(msg)

    def stop(self):
        self.speed(0.0, 0.0)

    def turn(self, omega):
        radius, sep = float(self.p('wheel_radius')), float(self.p('wheel_separation'))
        self.speed((-omega*sep/2)/radius, (omega*sep/2)/radius)

    def on_retrieval_gate(self, msg):
        was_active = self.retrieval_active
        self.retrieval_active = bool(msg.data)
        if self.retrieval_active and not was_active:
            self.stop()  # One final zero, then relinquish wheel topic.
            self.active = False
            self.path = []
            self.enter("RETRIEVAL_HANDOFF")
        elif was_active and not self.retrieval_active:
            self.enter("IDLE")

    def on_new_task(self, msg):
        if self.retrieval_active:
            return
        self.active = False
        self.path = []
        self.index = 0
        self.requested_yaw = yaw(msg.pose.orientation) if msg.header.frame_id == 'map' else None
        self.enter('IDLE')
        self.stop()

    def on_path(self, msg):
        if self.retrieval_active:
            return
        self.stop()
        self.active = False
        self.path = []
        self.index = 0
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

    def fail(self, message):
        self.stop()
        self.active = False
        self.enter('FAILED')
        self.get_logger().error(message)

    def step(self):
        if self.retrieval_active:
            return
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
                    self.active = False
                    self.enter('COMPLETE')
                    self.get_logger().info('Goal complete (map-frame final yaw reached)')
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
