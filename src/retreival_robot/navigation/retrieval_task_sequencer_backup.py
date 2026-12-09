#!/usr/bin/env python3
"""Interactive goal -> spawn ball -> capture ROS2/Gazebo test sequencer.

Run with navigation_stack.launch.py sequenced_retrieval:=true. Do not start the
older task_sequencer simultaneously. The patched navigator must obey
/retrieval/control_active; otherwise two controllers can command the wheels.
"""
import math
import random
import sys
import threading
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
from nav_msgs.msg import Path
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, Float64MultiArray, String
from ros_gz_interfaces.srv import SpawnEntity, DeleteEntity

GOALS = [
    (5., 5.), (-5., -5.), (0., 10.), (15., 0.), (-10., 0.),
    (0., -10.), (-5., 15.), (10., 0.), (-5., -15.), (0., 20.),
    (-20., 0.), (5., -5.), (-5., 10.), (0., -5.), (-10., 5.),
    (5., 0.), (-5., -10.), (0., 5.), (-5., 5.), (0., 15.),
]


def yaw_of(q):
    return math.atan2(2 * (q.w*q.z + q.x*q.y), 1 - 2*(q.y*q.y + q.z*q.z))


def sphere_sdf(radius):
    # Orange, physically collidable 26-cm-diameter ball.
    return f'''<?xml version="1.0" ?>
<sdf version="1.9"><model name="retrieval_test_ball"><static>false</static>
<link name="ball_link"><inertial><mass>0.43</mass>
<inertia><ixx>0.002907</ixx><iyy>0.002907</iyy><izz>0.002907</izz>
<ixy>0</ixy><ixz>0</ixz><iyz>0</iyz></inertia></inertial>
<collision name="collision"><geometry><sphere><radius>{radius}</radius></sphere></geometry>
<surface><friction><ode><mu>1.0</mu><mu2>1.0</mu2></ode></friction></surface>
</collision><visual name="visual"><geometry><sphere><radius>{radius}</radius></sphere></geometry>
<material><ambient>1 0.31 0.01 1</ambient><diffuse>1 0.31 0.01 1</diffuse>
<specular>0.2 0.2 0.2 1</specular></material></visual>
</link></model></sdf>'''


class RetrievalTaskSequencer(Node):
    def __init__(self):
        super().__init__('retrieval_task_sequencer')
        defaults = dict(
            world_name='retrieval_landmarks', ball_radius_m=0.10,
            front_edge_offset_m=0.50, ball_surface_gap_m=0.10,
            goal_xy_tolerance_m=0.45, goal_timeout_s=150.0,
            path_timeout_s=15.0, capture_timeout_s=90.0,
            settle_s=1.0, actual_wheel_threshold_rad_s=0.12,
            max_rounds=0, shuffle_goals=True, require_wheel_feedback=True,
            require_ball_detection=True, detection_timeout_s=12.0,
            start_delay_s=1.0)
        for k, v in defaults.items():
            self.declare_parameter(k, v)
        self.rng = random.Random()
        self.goals = list(GOALS)
        self.round_num = 1
        if self.p('shuffle_goals'):
            self.rng.shuffle(self.goals)
        self.index = 0
        self.state = 'READY'
        self.entered_at = time.monotonic()
        self.pose = None
        self.joint = None
        self.latest_path = None
        self.capture_status = None
        self.capture_status_stamp = 0.0
        self.ball_seen_at = None
        self.last_capture_started = 0.0
        self.spawn_future = None
        self.delete_future = None
        self.ball_name = None
        self.ball_num = 0
        self.still_since = None
        self.accepted_path = False
        self.enter_requested = threading.Event()
        self.stdin_thread_started = False
        self.goal_pub = self.create_publisher(PoseStamped, '/get_task', 10)
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                         durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.handoff_pub = self.create_publisher(Bool, '/retrieval/control_active', qos)
        self.start_pub = self.create_publisher(Bool, '/retrieval/start', 10)
        self.stop_pub = self.create_publisher(Bool, '/retrieval/stop', 10)
        self.gripper_pub = self.create_publisher(Float64MultiArray,
                                                  '/gripper_position_controller/commands', 10)
        self.create_subscription(PoseWithCovarianceStamped, '/localization/pose', self.pose_cb, 10)
        self.create_subscription(JointState, '/joint_states', self.joint_cb, 10)
        self.create_subscription(Path, '/planned_path', self.path_cb, qos)
        self.create_subscription(String, '/retrieval/status', self.status_cb, 10)
        self.create_subscription(PoseStamped, '/ball_detection', self.detection_cb, 10)
        world = str(self.p('world_name'))
        self.create_client_spawn = self.create_client(SpawnEntity, f'/world/{world}/create')
        self.create_client_delete = self.create_client(DeleteEntity, f'/world/{world}/remove')
        self.set_handoff(False)
        self.create_timer(0.1, self.tick)
        self.get_logger().info('Sequencer ready: navigate, spawn ball, retrieve, press Enter.')
        self.get_logger().info('The first task starts automatically. Next tasks require Enter.')

    def p(self, name):
        return self.get_parameter(name).value

    def log_transition(self, state, note=''):
        if self.state != state:
            self.get_logger().info(f'{self.state} -> {state}' + (f': {note}' if note else ''))
        self.state = state
        self.entered_at = time.monotonic()

    def set_handoff(self, active):
        msg = Bool(); msg.data = bool(active)
        self.handoff_pub.publish(msg)

    def open_grippers(self):
        msg = Float64MultiArray()
        msg.data = [0.540, -0.540, -0.540, 0.540]
        self.gripper_pub.publish(msg)

    def pose_cb(self, msg):
        if msg.header.frame_id != 'map':
            return
        q = msg.pose.pose.orientation
        self.pose = (msg.pose.pose.position.x, msg.pose.pose.position.y,
                     yaw_of(q), time.monotonic())

    def joint_cb(self, msg):
        vel = dict(zip(msg.name, msg.velocity))
        if 'left_wheel_joint' in vel and 'right_wheel_joint' in vel:
            l, r = float(vel['left_wheel_joint']), float(vel['right_wheel_joint'])
            if math.isfinite(l) and math.isfinite(r):
                self.joint = (l, r, time.monotonic())

    def path_cb(self, msg):
        if self.state != 'WAIT_PATH' or not msg.poses or msg.header.frame_id != 'map':
            return
        gx, gy = self.goals[self.index]
        end = msg.poses[-1].pose.position
        if math.hypot(end.x-gx, end.y-gy) < 1.0:
            self.accepted_path = True
            self.log_transition('NAVIGATING', f'{len(msg.poses)} path waypoints')

    def status_cb(self, msg):
        self.capture_status = msg.data
        self.capture_status_stamp = time.monotonic()

    def detection_cb(self, msg):
        if msg.header.frame_id == 'base_link':
            self.ball_seen_at = time.monotonic()

    def wheels_still(self):
        if self.joint is None:
            return not self.p('require_wheel_feedback')
        l, r, stamp = self.joint
        return (time.monotonic()-stamp < 1.0 and
                max(abs(l), abs(r)) < float(self.p('actual_wheel_threshold_rad_s')))

    def pose_fresh(self):
        return self.pose is not None and time.monotonic() - self.pose[3] < 1.0

    def goal_distance(self):
        if not self.pose_fresh():
            return float('inf')
        gx, gy = self.goals[self.index]
        return math.hypot(self.pose[0]-gx, self.pose[1]-gy)

    def send_goal(self):
        self.set_handoff(False)
        self.open_grippers()
        msg = PoseStamped()
        msg.header.frame_id = 'map'
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.pose.position.x, msg.pose.position.y = self.goals[self.index]
        msg.pose.orientation.w = 1.0
        self.accepted_path = False
        self.goal_pub.publish(msg)
        self.log_transition('WAIT_PATH', f'round {self.round_num}, goal {self.index+1}/{len(self.goals)}: {self.goals[self.index]}')

    def spawn_ball(self):
        if not self.pose_fresh() or not self.wheels_still():
            self.fail('Cannot spawn: stale pose or robot moving')
            return
        if not self.create_client_spawn.service_is_ready():
            self.fail('Gazebo spawn service missing; check /world/<world>/create bridge')
            return
        x, y, yaw, _ = self.pose
        radius = float(self.p('ball_radius_m'))
        # 10 cm CLEARANCE between ball surface and approximate chassis front edge.
        distance = float(self.p('front_edge_offset_m')) + float(self.p('ball_surface_gap_m')) + radius
        bx = x + distance * math.cos(yaw)
        by = y + distance * math.sin(yaw)
        self.ball_num += 1
        self.ball_name = f'retrieval_test_ball_{self.ball_num}'
        req = SpawnEntity.Request()
        req.entity_factory.name = self.ball_name
        req.entity_factory.allow_renaming = False
        req.entity_factory.sdf = sphere_sdf(radius)
        req.entity_factory.relative_to = 'world'
        req.entity_factory.pose.position.x = bx
        req.entity_factory.pose.position.y = by
        req.entity_factory.pose.position.z = radius + 0.01
        req.entity_factory.pose.orientation.w = 1.0
        self.spawn_future = self.create_client_spawn.call_async(req)
        self.log_transition('SPAWNING', f'{self.ball_name} at ({bx:.2f}, {by:.2f}); surface gap {self.p("ball_surface_gap_m"):.2f}m')

    def begin_retrieval(self):
        self.set_handoff(True)
        # Navigation stops publishing wheel commands while retrieval owns wheels.
        msg = Bool(); msg.data = True
        self.start_pub.publish(msg)
        self.last_capture_started = time.monotonic()
        self.ball_seen_at = None
        self.capture_status = None
        self.log_transition('RETRIEVING', 'grippers open; waiting for CNN and cutoff sensors')

    def pause_for_enter(self):
        self.log_transition('WAIT_ENTER', 'capture completed; press Enter in this terminal for the next goal')
        print('\n=== CAPTURE COMPLETE: GRIPPERS CLOSED ===', flush=True)
        print('Press ENTER to start the next task (or Ctrl+C to exit): ', end='', flush=True)
        self.enter_requested.clear()
        def read_enter():
            try:
                line = sys.stdin.readline()
                if line != '':
                    self.enter_requested.set()
            except Exception:
                pass
        threading.Thread(target=read_enter, daemon=True).start()

    def cleanup_ball(self):
        if not self.ball_name:
            return
        if not self.create_client_delete.service_is_ready():
            self.fail('Gazebo remove service unavailable; remove previous ball manually')
            return
        from ros_gz_interfaces.msg import Entity
        req = DeleteEntity.Request()
        req.entity = Entity()
        req.entity.name = self.ball_name
        req.entity.type = Entity.MODEL
        self.delete_future = self.create_client_delete.call_async(req)
        self.log_transition('DELETING', f'remove previous ball {self.ball_name}')

    def next_goal(self):
        self.index += 1
        if self.index >= len(self.goals):
            self.round_num += 1
            if int(self.p('max_rounds')) and self.round_num > int(self.p('max_rounds')):
                self.log_transition('DONE', 'all requested rounds complete')
                return
            self.index = 0
            if self.p('shuffle_goals'):
                self.rng.shuffle(self.goals)
        self.set_handoff(False)
        self.open_grippers()
        self.log_transition('READY')

    def fail(self, reason):
        msg = Bool(); msg.data = True
        self.stop_pub.publish(msg)
        self.set_handoff(True)  # Navigator stays disabled on failure.
        self.log_transition('HALTED', reason)
        self.get_logger().error('TASK SEQUENCE HALTED: ' + reason)

    def tick(self):
        now = time.monotonic()
        if self.state in ('DONE', 'HALTED'):
            return
        if self.state == 'READY':
            if (self.pose_fresh() and
                self.goal_pub.get_subscription_count() > 0 and
                (not self.p('require_wheel_feedback') or self.joint is not None) and
                now-self.entered_at >= float(self.p('start_delay_s'))):
                self.send_goal()
            return
        if self.state == 'WAIT_PATH':
            if now-self.entered_at > float(self.p('path_timeout_s')):
                self.fail('No matching planned path')
            return
        if self.state == 'NAVIGATING':
            if now-self.entered_at > float(self.p('goal_timeout_s')):
                self.fail('Navigation timeout; no ball spawned')
                return
            if self.goal_distance() <= float(self.p('goal_xy_tolerance_m')) and self.wheels_still():
                if self.still_since is None:
                    self.still_since = now
                if now-self.still_since >= float(self.p('settle_s')):
                    self.log_transition('ARRIVED', f'goal distance {self.goal_distance():.2f}m')
            else:
                self.still_since = None
            return
        if self.state == 'ARRIVED':
            if now-self.entered_at >= 0.5 and self.wheels_still() and self.pose_fresh():
                self.spawn_ball()
            return
        if self.state == 'SPAWNING':
            if self.spawn_future and self.spawn_future.done():
                try:
                    result = self.spawn_future.result()
                    if not result.success:
                        self.fail('Gazebo rejected ball spawn')
                        return
                except Exception as exc:
                    self.fail(f'Ball spawn service failed: {exc}')
                    return
                self.log_transition('BALL_SPAWNED')
            elif now-self.entered_at > 10.0:
                self.fail('Timed out spawning ball')
            return
        if self.state == 'BALL_SPAWNED':
            self.begin_retrieval()
            return
        if self.state == 'RETRIEVING':
            if self.capture_status == 'CAPTURED' and self.capture_status_stamp >= self.last_capture_started:
                self.pause_for_enter()
                return
            if self.capture_status == 'FAULT':
                self.fail('Retrieval controller FAULT; capture incomplete')
                return
            if self.p('require_ball_detection') and (now-self.last_capture_started > float(self.p('detection_timeout_s')) and
                (self.ball_seen_at is None or self.ball_seen_at < self.last_capture_started)):
                self.fail('CNN did not publish /ball_detection; capture cannot proceed')
                return
            if now-self.last_capture_started > float(self.p('capture_timeout_s')):
                self.fail('Retrieval timeout before CAPTURED')
            return
        if self.state == 'WAIT_ENTER':
            if self.enter_requested.is_set():
                self.enter_requested.clear()
                msg = Bool(); msg.data = True
                self.stop_pub.publish(msg)
                self.cleanup_ball()
            return
        if self.state == 'DELETING':
            if self.delete_future and self.delete_future.done():
                try:
                    result = self.delete_future.result()
                    if not result.success:
                        self.fail('Gazebo rejected ball removal')
                        return
                except Exception as exc:
                    self.fail(f'Ball removal service failed: {exc}')
                    return
                self.ball_name = None
                self.next_goal()
            elif now-self.entered_at > 10.0:
                self.fail('Timed out removing captured ball')
            return


def main():
    rclpy.init()
    node = RetrievalTaskSequencer()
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
