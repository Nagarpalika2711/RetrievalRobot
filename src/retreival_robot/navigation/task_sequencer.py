#!/usr/bin/env python3
"""Sequential navigation goals for retreival_robot (ROS 2 Jazzy).

Standalone node; does not need to be added to setup.py/CMakeLists.txt.
Run after gazebo_navigation.launch.py. Uses the existing /get_task interface.

For each goal:
  1. Publish /get_task (PoseStamped in map).
  2. Wait for /planned_path (Path) whose final point matches that goal.
  3. Watch /localization/pose (PoseWithCovarianceStamped) and the navigator's
     /wheel_velocity_controller/commands (Float64MultiArray).
  4. Also verify physical wheel velocities from /joint_states, when present.
  5. Advance if within a generous Euclidean goal radius and stationary.
  6. Skip stalled goals if the robot remains physically stationary for 10 seconds.

Goals are shuffled each round. Unplannable goals are skipped after the robot
stops; a robot stalled for 10 continuous seconds is skipped as well.
Navigation timeouts still halt if the robot is moving. Ctrl+C ends the test.
"""
import json
import math
import random
import time
from pathlib import Path

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
from nav_msgs.msg import Path as NavPath
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray

# Previously supplied destinations in the 50x50 m landmark arena.
# These are destination candidates, not guaranteed traversable routes.
DEFAULT_GOALS = [
    (5.0, 5.0), (-5.0, -5.0), (0.0, 10.0), (15.0, 0.0),
    (-10.0, 0.0), (0.0, -10.0), (-5.0, 15.0), (10.0, 0.0),
    (-5.0, -15.0), (0.0, 20.0), (-20.0, 0.0), (5.0, -5.0),
    (-5.0, 10.0), (0.0, -5.0), (-10.0, 5.0), (5.0, 0.0),
    (-5.0, -10.0), (0.0, 5.0), (-5.0, 5.0), (0.0, 15.0),
]


def heading(quat):
    return math.atan2(2 * (quat.w * quat.z + quat.x * quat.y),
                      1 - 2 * (quat.y * quat.y + quat.z * quat.z))


def angle_error(a, b):
    return math.atan2(math.sin(a - b), math.cos(a - b))


class TaskSequencer(Node):
    def __init__(self):
        super().__init__('task_sequencer')
        self.declare_parameter('goals_file', '')
        self.declare_parameter('loop', True)
        self.declare_parameter('shuffle_goals', True)
        self.declare_parameter('seed', -1)  # -1 uses a random seed each run
        self.declare_parameter('invalid_path_grace_seconds', 5.0)
        self.declare_parameter('max_rounds', 0)  # 0 = unlimited
        self.declare_parameter('stop_wait_timeout_seconds', 15.0)
        self.declare_parameter('goal_xy_tolerance', 1.0)  # Euclidean distance in meters
        self.declare_parameter('goal_yaw_tolerance', 0.18)  # reported, not required for completion
        self.declare_parameter('path_endpoint_tolerance', 0.45)
        self.declare_parameter('wheel_command_tolerance', 0.08)  # rad/s
        self.declare_parameter('wheel_actual_tolerance', 0.10)   # rad/s
        self.declare_parameter('pose_motion_tolerance', 0.06)    # m/s estimated over timer interval
        self.declare_parameter('settle_seconds', 2.0)
        self.declare_parameter('stationary_skip_seconds', 10.0)
        self.declare_parameter('path_timeout_seconds', 25.0)
        self.declare_parameter('goal_timeout_seconds', 300.0)
        self.declare_parameter('pose_max_age_seconds', 2.0)
        self.declare_parameter('command_max_age_seconds', 2.0)
        self.declare_parameter('joint_max_age_seconds', 2.0)
        self.declare_parameter('require_joint_velocities', True)
        self.declare_parameter('require_goal_subscribers', 2)

        file_name = str(self.p('goals_file'))
        if file_name:
            data = json.loads(Path(file_name).expanduser().read_text())
            if isinstance(data, dict):
                data = data['goals']
            self.goals = [(float(g['x']), float(g['y']), float(g.get('yaw', 0.0)))
                          if isinstance(g, dict) else
                          (float(g[0]), float(g[1]), float(g[2]) if len(g) > 2 else 0.0)
                          for g in data]
        else:
            self.goals = [(x, y, 0.0) for x, y in DEFAULT_GOALS]
        if not self.goals:
            raise ValueError('No goals provided')

        self.rng = random.Random(None if int(self.p('seed')) < 0 else int(self.p('seed')))
        self.round_number = 1
        self.shuffle_round()
        self.index = 0
        self.stage = 'READY'
        self.stage_started = time.monotonic()
        self.goal_sent_at = None
        self.last_pose = None        # (x, y, yaw, receipt_monotonic)
        self.prev_pose = None
        self.last_command = None     # (left, right, receipt_monotonic)
        self.last_wheel_actual = None  # (left, right, receipt_monotonic)
        self.settling_since = None
        self.stationary_since = None
        self.path_received = False
        self.empty_path_seen = None
        self.last_log = 0.0

        path_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                              durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.path_sub = self.create_subscription(NavPath, '/planned_path', self.on_path, path_qos)
        self.pose_sub = self.create_subscription(
            PoseWithCovarianceStamped, '/localization/pose', self.on_pose, 10)
        self.command_sub = self.create_subscription(
            Float64MultiArray, '/wheel_velocity_controller/commands', self.on_command, 10)
        self.joint_sub = self.create_subscription(JointState, '/joint_states', self.on_joints, 10)
        self.goal_pub = self.create_publisher(PoseStamped, '/get_task', 10)
        self.timer = self.create_timer(0.2, self.tick)
        self.get_logger().info(
            f'Loaded {len(self.goals)} goals; round={self.round_number}, shuffle={self.p("shuffle_goals")}.  Waiting for planner, navigator, localization, '
            'and wheel state. No task will be sent until subscriptions are ready.')

    def shuffle_round(self):
        if bool(self.p('shuffle_goals')):
            self.rng.shuffle(self.goals)

    def p(self, key):
        return self.get_parameter(key).value

    def on_pose(self, msg):
        if msg.header.frame_id != 'map':
            self.get_logger().warn(
                f'Ignoring localization pose in frame {msg.header.frame_id!r} (need map)',
                throttle_duration_sec=5.0)
            return
        now = time.monotonic()
        pose = msg.pose.pose
        self.prev_pose = self.last_pose
        self.last_pose = (pose.position.x, pose.position.y, heading(pose.orientation), now)

    def on_command(self, msg):
        if len(msg.data) >= 2:
            self.last_command = (float(msg.data[0]), float(msg.data[1]), time.monotonic())

    def on_joints(self, msg):
        by_name = dict(zip(msg.name, msg.velocity))
        if 'left_wheel_joint' in by_name and 'right_wheel_joint' in by_name:
            left = float(by_name['left_wheel_joint'])
            right = float(by_name['right_wheel_joint'])
            if math.isfinite(left) and math.isfinite(right):
                self.last_wheel_actual = (left, right, time.monotonic())

    def on_path(self, msg):
        if self.stage != 'WAIT_PATH' or self.goal_sent_at is None:
            return
        # A new task clears the old path; do not treat an empty path as success.
        if not msg.poses:
            # Planner clears the previous plan immediately on goal reception.
            # A second empty path may indicate planning failure. In either case,
            # wait briefly for a valid plan before skipping.
            if self.empty_path_seen is None:
                self.empty_path_seen = time.monotonic()
            self.get_logger().info('Empty planned path; waiting briefly for a valid path')
            return
        if msg.header.frame_id != 'map':
            self.get_logger().warn('Path not in map frame; ignoring')
            return
        gx, gy, _ = self.goals[self.index]
        endpoint = msg.poses[-1].pose.position
        if math.hypot(endpoint.x - gx, endpoint.y - gy) > float(self.p('path_endpoint_tolerance')):
            self.get_logger().warn('Ignoring old/unrelated path (end does not match current goal)')
            return
        self.path_received = True
        self.empty_path_seen = None
        self.stage = 'NAVIGATING'
        self.stage_started = time.monotonic()
        self.settling_since = None
        self.stationary_since = None
        self.get_logger().info(
            f'Accepted path: {len(msg.poses)} waypoints for goal {self.index+1}/{len(self.goals)}')

    def fresh(self, item, threshold):
        return item is not None and time.monotonic() - item[-1] < float(self.p(threshold))

    def publish_goal(self):
        x, y, yaw = self.goals[self.index]
        msg = PoseStamped()
        msg.header.frame_id = 'map'
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.pose.position.x = x
        msg.pose.position.y = y
        msg.pose.orientation.z = math.sin(yaw / 2.0)
        msg.pose.orientation.w = math.cos(yaw / 2.0)
        self.goal_sent_at = time.monotonic()
        self.stage_started = self.goal_sent_at
        self.stage = 'WAIT_PATH'
        self.path_received = False
        self.empty_path_seen = None
        self.settling_since = None
        self.stationary_since = None
        self.goal_pub.publish(msg)
        self.get_logger().info(
            f'GOAL {self.index+1}/{len(self.goals)} -> ({x:.2f}, {y:.2f}), yaw={math.degrees(yaw):.1f} deg')

    def advance(self, outcome):
        x, y, _ = self.goals[self.index]
        self.get_logger().info(
            f'Round {self.round_number}: goal {self.index+1}/{len(self.goals)} '
            f'({x:.2f}, {y:.2f}) -> {outcome}')
        self.index += 1
        if self.index >= len(self.goals):
            if not bool(self.p('loop')) or (
                int(self.p('max_rounds')) > 0 and
                self.round_number >= int(self.p('max_rounds'))
            ):
                self.stage = 'DONE'
                self.get_logger().info('Navigation testing finished.')
                return
            self.round_number += 1
            self.index = 0
            self.shuffle_round()
            self.get_logger().info(f'--- Starting shuffled round {self.round_number} ---')
        self.stage = 'READY'
        self.stage_started = time.monotonic()
        self.settling_since = None
        self.stationary_since = None

    def safely_stationary(self):
        if not self.fresh(self.last_pose, 'pose_max_age_seconds'):
            return False
        if not self.fresh(self.last_command, 'command_max_age_seconds'):
            return False
        if max(abs(self.last_command[0]), abs(self.last_command[1])) > float(
                self.p('wheel_command_tolerance')):
            return False
        if bool(self.p('require_joint_velocities')):
            if not self.fresh(self.last_wheel_actual, 'joint_max_age_seconds'):
                return False
            if max(abs(self.last_wheel_actual[0]), abs(self.last_wheel_actual[1])) > float(
                    self.p('wheel_actual_tolerance')):
                return False
        return True

    def abort(self, reason):
        self.stage = 'HALTED'
        self.get_logger().error(f'Sequence HALTED: {reason}. No further goals will be sent.')
        # This node deliberately does not send zero wheel commands. Doing so
        # would race the actual navigator/controller; use the robot's stop command if needed.

    def tick(self):
        now = time.monotonic()
        if self.stage in ('HALTED', 'DONE'):
            return

        if self.stage == 'READY':
            if self.goal_pub.get_subscription_count() < int(self.p('require_goal_subscribers')):
                return
            if not self.fresh(self.last_pose, 'pose_max_age_seconds'):
                return
            if not self.fresh(self.last_command, 'command_max_age_seconds'):
                return
            if bool(self.p('require_joint_velocities')) and not self.fresh(
                    self.last_wheel_actual, 'joint_max_age_seconds'):
                return
            self.publish_goal()
            return

        if self.stage == 'WAIT_PATH':
            path_timeout = now - self.stage_started >= float(self.p('path_timeout_seconds'))
            empty_grace_done = (self.empty_path_seen is not None and
                now - self.empty_path_seen >= float(self.p('invalid_path_grace_seconds')))
            # Do not skip immediately on first empty path: navigator/planner clears
            # the previous path as part of normal replanning.
            if path_timeout or empty_grace_done:
                self.stage = 'WAIT_STATIONARY_SKIP'
                self.stage_started = now
                self.settling_since = None
                self.stationary_since = None
                self.get_logger().warn('No valid plan for goal; skip pending robot stop')
            return

        if self.stage == 'WAIT_STATIONARY_SKIP':
            if not self.safely_stationary():
                self.settling_since = None
                if now - self.stage_started > float(self.p('stop_wait_timeout_seconds')):
                    self.abort('no valid path, but wheel commands or motion are still active')
                return
            if self.settling_since is None:
                self.settling_since = now
                return
            if now - self.settling_since >= float(self.p('settle_seconds')):
                self.advance('SKIPPED (no valid planned path)')
            return

        # During navigation, act only on fresh pose + actual wheel feedback.
        # A stale/no wheel command is not proof of physical motion or stillness.
        if not self.fresh(self.last_pose, 'pose_max_age_seconds'):
            self.settling_since = None
            self.stationary_since = None
            return
        if bool(self.p('require_joint_velocities')) and not self.fresh(
                self.last_wheel_actual, 'joint_max_age_seconds'):
            self.settling_since = None
            self.stationary_since = None
            return

        x, y, yaw = self.goals[self.index]
        px, py, pyaw, _ = self.last_pose
        distance = math.hypot(px - x, py - y)
        yaw_err = abs(angle_error(yaw, pyaw))
        at_goal = distance <= float(self.p('goal_xy_tolerance'))

        command_fresh = self.fresh(self.last_command, 'command_max_age_seconds')
        cmd_still = (command_fresh and
                     max(abs(self.last_command[0]), abs(self.last_command[1])) <=
                     float(self.p('wheel_command_tolerance')))
        actual_still = False
        if self.fresh(self.last_wheel_actual, 'joint_max_age_seconds'):
            actual_still = max(abs(self.last_wheel_actual[0]),
                               abs(self.last_wheel_actual[1])) <= float(
                                   self.p('wheel_actual_tolerance'))
        elif not bool(self.p('require_joint_velocities')):
            actual_still = cmd_still

        # Require an actual pose sample pair to detect movement. This also
        # detects turning-in-place when the wheel reports have little motion.
        pose_still = False
        if self.prev_pose is not None:
            oldx, oldy, oldyaw, oldt = self.prev_pose
            dt = self.last_pose[3] - oldt
            if 1e-4 < dt <= float(self.p('pose_max_age_seconds')):
                displacement_rate = math.hypot(px - oldx, py - oldy) / dt
                heading_rate = abs(angle_error(pyaw, oldyaw)) / dt
                pose_still = (displacement_rate <= float(self.p('pose_motion_tolerance')) and
                              heading_rate <= 0.12)

        # Completion: generous XY tolerance plus an actual stop. We do NOT
        # require final yaw equality; in a turn-go-turn robot it may be delayed
        # or noisy even after reaching the goal region.
        physically_still = actual_still and pose_still
        if at_goal and physically_still:
            if self.settling_since is None:
                self.settling_since = now
                self.get_logger().info(
                    f'Goal {self.index+1}: within {distance:.2f}m of target, '
                    'physically stopped; settling...')
            elif now - self.settling_since >= float(self.p('settle_seconds')):
                self.advance('COMPLETED (within XY tolerance and stationary)')
            # Don't apply stalled-goal rule while a successful completion
            # confirmation is pending.
            return
        self.settling_since = None

        # Stuck/idle recovery: 10 continuous seconds of physically stationary
        # robot, regardless of whether the EKF is inside the goal radius.
        # The new /get_task message preempts the old task in the navigator.
        if physically_still:
            if self.stationary_since is None:
                self.stationary_since = now
                self.get_logger().warn(
                    f'Goal {self.index+1}: stationary away from target; '
                    f'will skip after {float(self.p("stationary_skip_seconds")):.0f}s')
            elif now - self.stationary_since >= float(self.p('stationary_skip_seconds')):
                self.advance('SKIPPED (stationary for 10+ seconds)')
                return
        else:
            self.stationary_since = None

        # A moving robot should not be given a replacement goal on timeout.
        if now - self.goal_sent_at > float(self.p('goal_timeout_seconds')):
            self.abort('navigation timeout while robot may still be moving')
            return

        if now - self.last_log >= 5.0:
            self.last_log = now
            still_for = now - self.stationary_since if self.stationary_since else 0.0
            self.get_logger().info(
                f'Goal {self.index+1}: distance={distance:.2f}m, '
                f'yaw_error={math.degrees(yaw_err):.1f}deg, '
                f'command_zero={cmd_still}, wheels_zero={actual_still}, '
                f'pose_stationary={pose_still}, stationary_for={still_for:.1f}s')


def main():
    rclpy.init()
    node = None
    try:
        node = TaskSequencer()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    from rclpy.executors import ExternalShutdownException
    main()
