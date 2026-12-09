#!/usr/bin/env python3
"""Automatic goal -> spawn ball -> capture -> 10s hold -> delete -> next goal sequencer.

Run with navigation_stack.launch.py sequenced_retrieval:=true. Do not start the
older task_sequencer simultaneously. The patched navigator must obey
/retrieval/control_active; otherwise two controllers can command the wheels.
"""
import math
import random
import time
import sys
import select
import csv
from pathlib import Path as FilePath
from datetime import datetime, timezone
from tf2_msgs.msg import TFMessage
from sensor_msgs.msg import LaserScan
from rclpy.qos import qos_profile_sensor_data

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
    # Orange, physically collidable ball; geometry uses the requested radius.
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
            start_delay_s=1.0, post_capture_hold_s=10.0,
            log_dir='~/retrieval_ws/task_logs',
            ground_truth_topic='/gazebo/ground_truth',
            ground_truth_entity='retreival_robot',
            ground_truth_max_age_s=2.0,
            cutoff_left='/capture/cutoff_1/scan',
            cutoff_right='/capture/cutoff_2/scan',
            cutoff_distance_m=0.27,
            steering_angular_threshold_rad_s=0.05)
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
        self.ball_created = False
        self.still_since = None
        self.accepted_path = False
        self.recovery_requested = False
        self.recovery_started = None
        self.stdin_enabled = sys.stdin is not None and sys.stdin.isatty()
        # Per-task metrics are written at arrival/capture/failure, not inferred
        # from logs. A run ID avoids overwriting earlier experiment results.
        self.run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        logdir = FilePath(str(self.p('log_dir'))).expanduser()
        logdir.mkdir(parents=True, exist_ok=True)
        self.nav_fields = [
            'run_id','round','task','goal_x','goal_y','result','elapsed_s',
            'estimate_x','estimate_y','estimate_yaw_rad',
            'truth_x','truth_y','truth_yaw_rad','truth_frame','truth_entity',
            'goal_error_est_m','goal_error_truth_m',
            'localization_xy_error_m','localization_yaw_error_rad',
            'note'
        ]
        self.capture_fields = [
            'run_id','round','task','result','elapsed_s','ball_name',
            'ball_diameter_m','detections','align_entries',
            'realign_entries','steering_correction_episodes','left_cutoff_triggers','right_cutoff_triggers',
            'estimate_x','estimate_y','estimate_yaw_rad',
            'truth_x','truth_y','truth_yaw_rad',
            'localization_xy_error_m','localization_yaw_error_rad',
            'note'
        ]
        self.nav_csv = logdir / f'navigation_{self.run_id}.csv'
        self.capture_csv = logdir / f'capture_{self.run_id}.csv'
        for filename, fields in ((self.nav_csv,self.nav_fields),
                                 (self.capture_csv,self.capture_fields)):
            with filename.open('w', newline='') as f:
                csv.DictWriter(f, fieldnames=fields).writeheader()
        self.truth = None  # (x,y,yaw,monotonic,source_frame,entity)
        self.truth_names_seen = set()
        self.task_started_at = None
        self.capture_started_at = None
        self.nav_recorded = False
        self.capture_recorded = False
        self.detection_count = 0
        self.align_entries = 0
        self.realign_entries = 0
        self.approach_seen = False
        self.steering_correction_episodes = 0
        self.steering_episode_active = False
        self.cutoff_triggers = [0,0]
        self.cutoff_previous = [False,False]
        self.last_controller_state = None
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
        self.create_subscription(
            Float64MultiArray, '/wheel_velocity_controller/commands',
            self.wheel_command_cb, 10)
        self.create_subscription(
            TFMessage, str(self.p('ground_truth_topic')),
            self.ground_truth_cb, qos_profile_sensor_data)
        self.create_subscription(
            LaserScan, str(self.p('cutoff_left')),
            lambda msg: self.cutoff_cb(msg,0), qos_profile_sensor_data)
        self.create_subscription(
            LaserScan, str(self.p('cutoff_right')),
            lambda msg: self.cutoff_cb(msg,1), qos_profile_sensor_data)

        world = str(self.p('world_name'))
        self.create_client_spawn = self.create_client(SpawnEntity, f'/world/{world}/create')
        self.create_client_delete = self.create_client(DeleteEntity, f'/world/{world}/remove')
        self.set_handoff(False)
        self.create_timer(0.1, self.tick)
        self.get_logger().info('Sequencer ready: automatic navigate -> spawn -> capture -> hold -> remove -> next goal.')
        self.get_logger().info('Each captured ball is removed 10 seconds after CAPTURED; no Enter needed.')
        self.get_logger().info('If HALTED, press Enter to clean up the failed task and navigate to the NEXT goal.')
        self.get_logger().info(f'Navigation CSV: {self.nav_csv}')
        self.get_logger().info(f'Capture CSV: {self.capture_csv}')
        self.get_logger().info('Gazebo ground truth is REQUIRED for numerical localization error; missing truth remains blank.')

    @staticmethod
    def yaw_error(a,b):
        return math.atan2(math.sin(a-b), math.cos(a-b))

    @staticmethod
    def csv_value(x):
        if x is None or (isinstance(x,float) and not math.isfinite(x)):
            return ''
        return x

    def fresh_truth(self):
        t = self.truth
        if t is not None and time.monotonic()-t[3] <= float(self.p('ground_truth_max_age_s')):
            return t
        return None

    def ground_truth_cb(self, msg):
        target = str(self.p('ground_truth_entity')).strip().lstrip('/')
        # The Gazebo Pose_V->TFMessage bridge keeps entity names as child frame
        # IDs. Only use an exact configured identity, never a random link pose.
        for tr in msg.transforms:
            entity = tr.child_frame_id.strip().lstrip('/')
            if entity and entity not in self.truth_names_seen:
                self.truth_names_seen.add(entity)
                if len(self.truth_names_seen) <= 12:
                    self.get_logger().info('Gazebo pose entity discovered: '+entity)
            if entity != target:
                continue
            t = tr.transform.translation
            q = tr.transform.rotation
            self.truth = (t.x,t.y,yaw_of(q),time.monotonic(),
                          tr.header.frame_id,entity)

    def wheel_command_cb(self, msg):
        if self.state != 'RETRIEVING' or len(msg.data) < 2:
            self.steering_episode_active = False
            return
        # Differential drive: omega=(right-left)*wheel_radius/wheel_separation.
        # Count a NEW episode when steering crosses the configured magnitude.
        # Consecutive 10 Hz corrections form one episode, not ten corrections.
        radius = 0.1132
        separation = 0.76
        omega = (float(msg.data[1])-float(msg.data[0]))*radius/separation
        correcting = abs(omega) > float(self.p('steering_angular_threshold_rad_s'))
        if correcting and not self.steering_episode_active:
            self.steering_correction_episodes += 1
        self.steering_episode_active = correcting

    def cutoff_cb(self, msg, index):
        # Same threshold logic as the existing pickup controller; count rising
        # edges rather than every LaserScan frame while the beam is blocked.
        valid = [float(r) for r in msg.ranges if math.isfinite(r) and
                 r > msg.range_min+0.001]
        triggered = bool(valid) and min(valid) < min(
            float(self.p('cutoff_distance_m')), msg.range_max-0.005)
        if self.state in ('RETRIEVING','POST_CAPTURE_HOLD'):
            if triggered and not self.cutoff_previous[index]:
                self.cutoff_triggers[index] += 1
        self.cutoff_previous[index] = triggered

    def metrics(self):
        est = self.pose if self.pose_fresh() else None
        truth = self.fresh_truth()
        result = dict(estimate_x='',estimate_y='',estimate_yaw_rad='',
                      truth_x='',truth_y='',truth_yaw_rad='',truth_frame='',
                      truth_entity='',localization_xy_error_m='',
                      localization_yaw_error_rad='')
        if est:
            result.update(estimate_x=est[0],estimate_y=est[1],estimate_yaw_rad=est[2])
        if truth:
            result.update(truth_x=truth[0],truth_y=truth[1],truth_yaw_rad=truth[2],
                          truth_frame=truth[4],truth_entity=truth[5])
        if est and truth:
            result['localization_xy_error_m'] = math.hypot(est[0]-truth[0],est[1]-truth[1])
            result['localization_yaw_error_rad'] = abs(self.yaw_error(est[2],truth[2]))
        return result

    def write_csv(self, path, fields, row):
        with path.open('a',newline='') as f:
            writer = csv.DictWriter(f,fieldnames=fields,extrasaction='ignore')
            writer.writerow({k:self.csv_value(row.get(k,'')) for k in fields})
            f.flush()

    def record_navigation(self, outcome, note=''):
        if self.nav_recorded or self.task_started_at is None:
            return
        m = self.metrics()
        goal_x,goal_y = self.goals[self.index]
        est_x,est_y,truth_x,truth_y = (m[k] for k in
            ('estimate_x','estimate_y','truth_x','truth_y'))
        m.update(run_id=self.run_id,round=self.round_num,task=self.index+1,
                 goal_x=goal_x,goal_y=goal_y,result=outcome,
                 elapsed_s=time.monotonic()-self.task_started_at,note=note,
                 goal_error_est_m=math.hypot(est_x-goal_x,est_y-goal_y)
                 if est_x != '' else '',
                 goal_error_truth_m=math.hypot(truth_x-goal_x,truth_y-goal_y)
                 if truth_x != '' else '')
        self.write_csv(self.nav_csv,self.nav_fields,m)
        self.nav_recorded = True
        self.get_logger().info(f'Navigation metrics saved: task {self.index+1}, {outcome}')
        if m['truth_x'] == '':
            self.get_logger().warn('Ground truth unavailable; navigation truth/error columns left blank.')

    def record_capture(self, outcome, note=''):
        if self.capture_recorded or self.capture_started_at is None:
            return
        m = self.metrics()
        m.update(run_id=self.run_id,round=self.round_num,task=self.index+1,
                 result=outcome,elapsed_s=time.monotonic()-self.capture_started_at,
                 ball_name=self.ball_name or '',
                 ball_diameter_m=2*float(self.p('ball_radius_m')),
                 detections=self.detection_count,
                 align_entries=self.align_entries,
                 realign_entries=self.realign_entries,
                 steering_correction_episodes=self.steering_correction_episodes,
                 left_cutoff_triggers=self.cutoff_triggers[0],
                 right_cutoff_triggers=self.cutoff_triggers[1],
                 note=note)
        self.write_csv(self.capture_csv,self.capture_fields,m)
        self.capture_recorded = True
        self.get_logger().info(f'Capture metrics saved: task {self.index+1}, '
                               f'ALIGN entries={self.align_entries}, '
                               f're-aligns={self.realign_entries}, result={outcome}')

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
        value = msg.data
        if self.state in ('RETRIEVING', 'POST_CAPTURE_HOLD') and value != self.last_controller_state:
            if value == 'ALIGN':
                self.align_entries += 1
                if self.approach_seen:
                    self.realign_entries += 1
            if value in ('APPROACH','CREEP'):
                self.approach_seen = True
        self.last_controller_state = value
        self.capture_status = value
        self.capture_status_stamp = time.monotonic()

    def detection_cb(self, msg):
        if msg.header.frame_id == 'base_link':
            self.ball_seen_at = time.monotonic()
            if self.state == 'RETRIEVING':
                self.detection_count += 1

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
        self.task_started_at = time.monotonic()
        self.capture_started_at = None
        self.nav_recorded = False
        self.capture_recorded = False
        self.detection_count = 0
        self.align_entries = 0
        self.realign_entries = 0
        self.approach_seen = False
        self.steering_correction_episodes = 0
        self.steering_episode_active = False
        self.cutoff_triggers = [0,0]
        self.cutoff_previous = [False,False]
        self.last_controller_state = None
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
        self.ball_created = False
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
        self.capture_started_at = self.last_capture_started
        self.last_controller_state = None
        self.ball_seen_at = None
        self.capture_status = None
        self.log_transition('RETRIEVING', 'grippers open; waiting for CNN and cutoff sensors')

    def begin_post_capture_hold(self):
        self.record_capture('CAPTURED', 'Retrieval controller reported CAPTURED')
        # CAPTURED is published by retrieval_navigation only after the closing
        # / settling interval. Keep the grippers closed and robot stationary.
        self.log_transition(
            'POST_CAPTURE_HOLD',
            f'capture complete; holding for {float(self.p("post_capture_hold_s")):.1f}s'
        )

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
        self.capture_status = None
        self.ball_seen_at = None
        self.last_capture_started = 0.0
        self.still_since = None
        self.log_transition('READY')

    def check_enter(self):
        """Poll terminal input without blocking ROS callbacks or simulation time."""
        if not self.stdin_enabled:
            return
        try:
            readable, _, _ = select.select([sys.stdin], [], [], 0)
            if readable:
                line = sys.stdin.readline()
                if line == '':
                    self.stdin_enabled = False
                elif self.state == 'HALTED':
                    self.recovery_requested = True
                else:
                    self.get_logger().info('Enter is used only when HALTED; normal tasks advance automatically.')
        except (OSError, ValueError):
            self.stdin_enabled = False

    def initiate_recovery(self):
        """Retain retrieval wheel handoff while recovering from an aborted task."""
        self.recovery_requested = False
        self.recovery_started = time.monotonic()
        self.set_handoff(True)
        stop_msg = Bool(); stop_msg.data = True
        self.stop_pub.publish(stop_msg)
        self.log_transition('RECOVERY_WAIT', 'cleaning up failed task before next goal')

    def recovery_next_goal(self):
        """Skip the failed task and advance to the next navigation goal."""
        self.spawn_future = None
        self.delete_future = None
        self.ball_name = None
        self.ball_created = False
        self.recovery_started = None
        self.capture_status = None
        self.capture_status_stamp = 0.0
        self.ball_seen_at = None
        self.last_capture_started = 0.0
        self.get_logger().info('Failed task cleaned up; skipping to next navigation goal.')
        self.next_goal()

    def fail(self, reason):
        if self.task_started_at is not None and not self.nav_recorded:
            self.record_navigation('HALTED',reason)
        if self.capture_started_at is not None and not self.capture_recorded:
            self.record_capture('HALTED',reason)
        msg = Bool(); msg.data = True
        self.stop_pub.publish(msg)
        self.set_handoff(True)  # Navigator stays disabled on failure.
        self.log_transition('HALTED', reason)
        self.get_logger().error('TASK SEQUENCE HALTED: ' + reason)
        if self.stdin_enabled:
            self.get_logger().info('Press Enter to discard the failed task, delete its ball if present, and navigate to the next goal.')

    def tick(self):
        now = time.monotonic()
        self.check_enter()
        if self.state == 'DONE':
            return
        if self.state == 'HALTED':
            if self.recovery_requested:
                self.initiate_recovery()
            return
        if self.state == 'RECOVERY_WAIT':
            # A timed-out asynchronous spawn may still finish. Wait before
            # attempting deletion to avoid leaving an orphaned ball.
            if self.spawn_future is not None and not self.spawn_future.done():
                if now - self.recovery_started > 20.0:
                    self.fail('Old spawn still pending; cannot safely retry')
                return
            # If removal had already been requested when HALTED occurred,
            # wait for that exact request instead of attempting a second delete.
            if self.delete_future is not None:
                if not self.delete_future.done():
                    if now - self.recovery_started > 20.0:
                        self.fail('Previous ball deletion still pending; cannot advance safely')
                    return
                try:
                    result = self.delete_future.result()
                    if not result.success:
                        self.fail('Previous ball deletion failed; cannot advance safely')
                        return
                except Exception as exc:
                    self.fail(f'Previous ball deletion failed: {exc}')
                    return
                self.ball_name = None
                self.ball_created = False
                self.delete_future = None
            if self.ball_name is not None and not self.ball_created:
                # Spawn was rejected or has never been attempted.
                if self.spawn_future is not None:
                    try:
                        self.ball_created = bool(self.spawn_future.result().success)
                    except Exception:
                        self.ball_created = False
                if not self.ball_created:
                    self.ball_name = None
            if self.ball_name is not None:
                if not self.create_client_delete.service_is_ready():
                    self.fail('Gazebo remove service missing during recovery')
                    return
                self.cleanup_ball()
                # cleanup_ball() sets DELETING; handle it as recovery deletion.
                if self.state == 'DELETING':
                    self.log_transition('RECOVERY_DELETING', f'clearing {self.ball_name} before next task')
                return
            self.log_transition('RECOVERY_NEXT', 'old ball cleared; advancing to next goal')
            return
        if self.state == 'RECOVERY_DELETING':
            if self.delete_future is not None and self.delete_future.done():
                try:
                    result = self.delete_future.result()
                    if not result.success:
                        self.fail('Old ball deletion rejected; cannot advance safely')
                        return
                except Exception as exc:
                    self.fail(f'Old ball deletion failed: {exc}')
                    return
                self.ball_name = None
                self.ball_created = False
                self.log_transition('RECOVERY_NEXT', 'old ball removed; advancing to next goal')
            elif now - self.entered_at > 10.0:
                self.fail('Timed out deleting old ball during recovery')
            return
        if self.state == 'RECOVERY_NEXT':
            # Only advance once the robot is actually stationary and its
            # localization remains live. The normal READY state will then
            # send a fresh navigation goal, not spawn a ball here.
            if self.pose_fresh() and self.wheels_still():
                self.recovery_next_goal()
            elif now - self.entered_at > 15.0:
                self.fail('Cannot start next task: robot pose stale or wheels moving')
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
                    self.record_navigation('ARRIVED','Robot stationary within goal tolerance')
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
                self.ball_created = True
                self.log_transition('BALL_SPAWNED')
            elif now-self.entered_at > 10.0:
                self.fail('Timed out spawning ball')
            return
        if self.state == 'BALL_SPAWNED':
            self.begin_retrieval()
            return
        if self.state == 'RETRIEVING':
            if self.capture_status == 'CAPTURED' and self.capture_status_stamp >= self.last_capture_started:
                self.begin_post_capture_hold()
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
        if self.state == 'POST_CAPTURE_HOLD':
            # Do not reopen grippers or relinquish retrieval wheel control yet.
            # Capture controller is in CAPTURED and holds its last zero command.
            if now - self.entered_at >= float(self.p('post_capture_hold_s')):
                msg = Bool()
                msg.data = True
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
                self.ball_created = False
                self.spawn_future = None
                self.delete_future = None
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
