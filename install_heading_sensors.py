#!/usr/bin/env python3
"""Add invisible Gazebo IMU/magnetometer and ROS bridges to retreival_robot.

Run from anywhere: python3 install_heading_sensors.py ~/retrieval_ws
Backups are saved beside modified files as .before_heading_sensors.
Idempotent: running twice does not duplicate sensors, plugins, or bridges.
"""
from pathlib import Path
import sys
import re
import shutil

workspace = Path(sys.argv[1]).expanduser().resolve() if len(sys.argv) > 1 else Path.home() / 'retrieval_ws'
package = workspace / 'src' / 'retreival_robot'
xacro = package / 'urdf' / 'retreival_robot.urdf.xacro'
world = package / 'worlds' / 'retrieval_landmarks.sdf'
nav = package / 'launch' / 'navigation_stack.launch.py'

SENSORS = '''
  <!-- Virtual heading sensors; no visual/collision geometry. IMU axes = base_link axes. -->
  <gazebo reference="base_link">
    <sensor name="robot_imu" type="imu">
      <always_on>true</always_on>
      <update_rate>100</update_rate>
      <visualize>false</visualize>
      <topic>/imu/data</topic>
      <pose>0 0 0 0 0 0</pose>
    </sensor>
    <sensor name="robot_magnetometer" type="magnetometer">
      <always_on>true</always_on>
      <update_rate>30</update_rate>
      <visualize>false</visualize>
      <topic>/magnetometer</topic>
      <pose>0 0 0 0 0 0</pose>
    </sensor>
  </gazebo>
'''

IMU_PLUGIN = '''
    <!-- Simulate inertial and magnetic sensors -->
    <plugin filename="gz-sim-imu-system" name="gz::sim::systems::Imu"/>
    <plugin filename="gz-sim-magnetometer-system" name="gz::sim::systems::Magnetometer"/>
'''

BRIDGES = '''        # Gyroscope / IMU and electronic compass; Gazebo -> ROS 2.
        Node(package='ros_gz_bridge', executable='parameter_bridge', name='imu_bridge',
             arguments=['/imu/data@sensor_msgs/msg/Imu[gz.msgs.IMU'], output='screen'),
        Node(package='ros_gz_bridge', executable='parameter_bridge', name='magnetometer_bridge',
             arguments=['/magnetometer@sensor_msgs/msg/MagneticField[gz.msgs.Magnetometer'], output='screen'),
'''


def safe_update(path: Path, updated: str, original: str):
    if updated == original:
        print('Already configured:', path)
        return
    backup = path.with_name(path.name + '.before_heading_sensors')
    if not backup.exists():
        shutil.copy2(path, backup)
        print('Backup:', backup)
    path.write_text(updated)
    print('Updated:', path)

for required in (xacro, world, nav):
    if not required.is_file():
        sys.exit(f'Missing required file: {required}\nNo changes made.')

# Preflight all files before writing any of them.
x = xacro.read_text()
w = world.read_text()
n = nav.read_text()

if not re.search(r'<robot(?:\s|>)', x) or x.count('</robot>') != 1:
    sys.exit('Unexpected Xacro root; inspect manually. No changes made.')
if '<link name="base_link"' not in x and "<link name='base_link'" not in x:
    sys.exit('Could not find base_link in Xacro; inspect manually. No changes made.')
if w.count('</world>') != 1 or w.count('<world ') != 1:
    sys.exit('Expected exactly one world in SDF. No changes made.')
if 'camera_pointcloud_bridge' not in n or 'LaunchDescription([' not in n:
    sys.exit('Unexpected navigation_stack launch file. No changes made.')

if 'name="robot_imu"' not in x and 'name="robot_magnetometer"' not in x:
    x = x.replace('</robot>', SENSORS + '\n</robot>')
elif ('name="robot_imu"' in x) != ('name="robot_magnetometer"' in x):
    sys.exit('Only one of the heading sensors already exists; inspect manually. No changes made.')

plugins = ''
if 'gz-sim-imu-system' not in w:
    plugins += '    <plugin filename="gz-sim-imu-system" name="gz::sim::systems::Imu"/>\n'
if 'gz-sim-magnetometer-system' not in w:
    plugins += '    <plugin filename="gz-sim-magnetometer-system" name="gz::sim::systems::Magnetometer"/>\n'
if plugins:
    w = w.replace('</world>', plugins + '\n  </world>')
# A simple synthetic magnetic field: horizontal magnetic north = world/map +X.
# 50 microtesla is plausible magnitude, but this is a test field, not Phoenix calibration.
if '<magnetic_field>' not in w:
    w = w.replace('</world>', '    <magnetic_field>0.00005 0 0</magnetic_field>\n  </world>')

if 'name=\'imu_bridge\'' not in n and 'name=\'magnetometer_bridge\'' not in n:
    needle = "        Node(package='tf2_ros',executable='static_transform_publisher'"
    if needle not in n:
        sys.exit('Could not find expected camera TF node insertion point. No changes made.')
    n = n.replace(needle, BRIDGES + needle, 1)
elif ('name=\'imu_bridge\'' in n) != ('name=\'magnetometer_bridge\'' in n):
    sys.exit('Only one of the bridges exists; inspect manually. No changes made.')

safe_update(xacro, x, xacro.read_text())
safe_update(world, w, world.read_text())
safe_update(nav, n, nav.read_text())
print('Done. Rebuild retreival_robot and restart the full gazebo_navigation.launch.py.')
