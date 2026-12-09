#!/usr/bin/env python3
"""Start one Gazebo instance and one navigation stack; forward retrieval mode."""
import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    launch_dir = os.path.join(get_package_share_directory('retreival_robot'), 'launch')
    args = {
        'goal_x': '2.5', 'goal_y': '0.5', 'goal_yaw': '0.0',
        'enable_retrieval': 'false', 'sequenced_retrieval': 'false',
        'ball_model_path': 'yolo11n.pt', 'ball_device': 'cpu',
        'ball_processing_hz': '5.0',
    }
    return LaunchDescription([
        *[DeclareLaunchArgument(k, default_value=v) for k, v in args.items()],
        IncludeLaunchDescription(PythonLaunchDescriptionSource(
            os.path.join(launch_dir, 'gazebo.retreival.launch.py'))),
        IncludeLaunchDescription(PythonLaunchDescriptionSource(
            os.path.join(launch_dir, 'navigation_stack.launch.py')),
            launch_arguments={k: LaunchConfiguration(k) for k in args}.items()),
    ])
