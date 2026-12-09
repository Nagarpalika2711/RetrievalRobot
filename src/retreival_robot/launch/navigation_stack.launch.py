#!/usr/bin/env python3

"""
Robot perception, map navigation, and optional ball retrieval.

Gazebo + odometry are started by gazebo.retreival.launch.py.

Modes:
  Default:
      Normal navigation.

  enable_retrieval:=true:
      Ball pickup mode.

  sequenced_retrieval:=true:
      Normal navigation followed by ball retrieval.

Do not enable both retrieval modes simultaneously.
"""

import os

from ament_index_python.packages import get_package_share_directory

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, TimerAction
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import LaunchConfiguration, PythonExpression

from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():

    root = get_package_share_directory('retreival_robot')

    def p(*parts):
        return os.path.join(root, *parts)

    retrieval = LaunchConfiguration('enable_retrieval')
    sequence = LaunchConfiguration('sequenced_retrieval')

    # --------------------------------------------------
    # Launch mode conditions
    # --------------------------------------------------

    normal_navigation = UnlessCondition(retrieval)

    run_retrieval = IfCondition(
        PythonExpression([
            "'", retrieval,
            "'.lower() == 'true' or '",
            sequence,
            "'.lower() == 'true'"
        ])
    )

    normal_only = UnlessCondition(
        PythonExpression([
            "'", retrieval,
            "'.lower() == 'true' or '",
            sequence,
            "'.lower() == 'true'"
        ])
    )

    pickup_autostart = ParameterValue(
        PythonExpression([
            "'", sequence, "'.lower() != 'true'"
        ]),
        value_type=bool
    )

    # --------------------------------------------------
    # Cylinder detector parameters
    # --------------------------------------------------

    cylinder_params = {
        'use_sim_time': True,
        'target_frame': 'base_link',
        'voxel_size': 0.025,
        'cluster_radius': 0.10,
        'min_range': 0.15,
        'max_range': 100.0,
        'min_height': -0.25,
        'max_height': 1.5,
    }

    # --------------------------------------------------
    # Localization supervisor parameters
    # --------------------------------------------------

    supervisor_params = {
        'use_sim_time': True,
        'heading_tolerance_rad': 0.20,
        'max_position_std_m': 0.50,
        'max_yaw_std_rad': 0.30,
        'sensor_timeout_s': 1.0,
        'failure_count': 5,
    }

    return LaunchDescription([

        # ==============================================
        # Launch arguments
        # ==============================================

        DeclareLaunchArgument(
            'goal_x',
            default_value='2.5'
        ),

        DeclareLaunchArgument(
            'goal_y',
            default_value='0.5'
        ),

        DeclareLaunchArgument(
            'goal_yaw',
            default_value='0.0'
        ),

        DeclareLaunchArgument(
            'enable_retrieval',
            default_value='false'
        ),

        DeclareLaunchArgument(
            'sequenced_retrieval',
            default_value='false'
        ),

        DeclareLaunchArgument(
            'ball_model_path',
            default_value='yolo11n.pt'
        ),

        DeclareLaunchArgument(
            'ball_device',
            default_value='cpu'
        ),

        DeclareLaunchArgument(
            'ball_processing_hz',
            default_value='5.0'
        ),

        # ==============================================
        # Gazebo sensor bridges
        # ==============================================

        # /clock is handled by gazebo.retreival.launch.py.
        # Do not create another clock bridge here.

        Node(
            package='ros_gz_bridge',
            executable='parameter_bridge',
            name='camera_pointcloud_bridge',
            arguments=[
                '/camera/points@sensor_msgs/msg/PointCloud2[gz.msgs.PointCloudPacked'
            ],
            output='screen'
        ),

        Node(
            package='ros_gz_bridge',
            executable='parameter_bridge',
            name='camera_rear_pointcloud_bridge',
            arguments=[
                '/camera_rear/points@sensor_msgs/msg/PointCloud2[gz.msgs.PointCloudPacked'
            ],
            output='screen'
        ),

        Node(
            package='ros_gz_bridge',
            executable='parameter_bridge',
            name='imu_bridge',
            arguments=[
                '/imu/data@sensor_msgs/msg/Imu[gz.msgs.IMU'
            ],
            output='screen'
        ),

        Node(
            package='ros_gz_bridge',
            executable='parameter_bridge',
            name='magnetometer_bridge',
            arguments=[
                '/magnetometer@sensor_msgs/msg/MagneticField[gz.msgs.Magnetometer'
            ],
            output='screen'
        ),

        # ==============================================
        # Gazebo ball spawn / delete service bridge
        # ==============================================

        Node(
            package='ros_gz_bridge',
            executable='parameter_bridge',
            name='gazebo_entity_bridge',
            arguments=[
                '/world/retrieval_landmarks/create@ros_gz_interfaces/srv/SpawnEntity',
                '/world/retrieval_landmarks/remove@ros_gz_interfaces/srv/DeleteEntity',
            ],
            condition=run_retrieval,
            output='screen'
        ),

        # ==============================================
        # Camera static transforms
        # ==============================================

        Node(
            package='tf2_ros',
            executable='static_transform_publisher',
            name='camera_sensor_static_tf',
            arguments=[
                '--x', '0',
                '--y', '0',
                '--z', '0',
                '--roll', '0',
                '--pitch', '0',
                '--yaw', '0',
                '--frame-id', 'camera_link',
                '--child-frame-id',
                'retreival_robot/base_link/rgbd_camera'
            ],
            output='screen'
        ),

        Node(
            package='tf2_ros',
            executable='static_transform_publisher',
            name='rear_camera_sensor_static_tf',
            arguments=[
                '--x', '0',
                '--y', '0',
                '--z', '0',
                '--roll', '0',
                '--pitch', '0',
                '--yaw', '0',
                '--frame-id', 'camera_rear_link',
                '--child-frame-id',
                'retreival_robot/base_link/rgbd_camera_rear'
            ],
            output='screen'
        ),

        # ==============================================
        # Cylinder perception
        # ==============================================

        TimerAction(
            period=3.0,
            actions=[

                Node(
                    package='retreival_robot',
                    executable='cylinder_detector.py',
                    name='cylinder_detector',
                    parameters=[cylinder_params],
                    output='screen'
                ),

                Node(
                    package='retreival_robot',
                    executable='cylinder_detector.py',
                    name='cylinder_detector_rear',
                    parameters=[cylinder_params],
                    remappings=[
                        (
                            '/camera/points',
                            '/camera_rear/points'
                        ),
                        (
                            '/viz/detections',
                            '/viz/detections_rear'
                        )
                    ],
                    output='screen'
                ),
            ]
        ),

        # ==============================================
        # Static map publisher
        # ==============================================

        Node(
            package='retreival_robot',
            executable='map_publisher.py',
            name='static_map_publisher',
            parameters=[{
                'use_sim_time': True,
                'map_yaml': p(
                    'maps',
                    'retrieval_map.yaml'
                )
            }],
            output='screen'
        ),

        # ==============================================
        # Landmark EKF localization
        # ==============================================

        Node(
            package='retreival_robot',
            executable='landmark_localizer.py',
            name='landmark_localizer',
            parameters=[{
                'use_sim_time': True,
                'landmarks_json': p(
                    'maps',
                    'landmarks.json'
                ),
                'initial_x': 0.0,
                'initial_y': 0.0,
                'initial_yaw': 0.0,
                'association_gate_m': 0.75,
                'measurement_std_m': 0.12,
                'use_magnetometer_heading': True
            }],
            output='screen'
        ),

        # ==============================================
        # Localization supervisor
        # ==============================================

        Node(
            package='retreival_robot',
            executable='localization_supervisor.py',
            name='localization_supervisor',
            parameters=[supervisor_params],
            condition=normal_only,
            output='screen'
        ),

        # ==============================================
        # Motion planner
        # ==============================================

        TimerAction(
            period=5.0,
            actions=[

                Node(
                    package='retreival_robot',
                    executable='motion_planner.py',
                    name='motion_planner',
                    parameters=[{
                        'use_sim_time': True,
                        'robot_clearance_m': 1.5
                    }],
                    condition=normal_navigation,
                    output='screen'
                ),
            ]
        ),

        # ==============================================
        # Navigator
        # ==============================================

        Node(
            package='retreival_robot',
            executable='navigator.py',
            name='navigator',
            parameters=[{
                'use_sim_time': True,
                'wheel_radius': 0.1132,
                'wheel_separation': 0.76
            }],
            condition=normal_navigation,
            output='screen'
        ),

        # ==============================================
        # Startup goal
        # ==============================================

        Node(
            package='retreival_robot',
            executable='startup_goal.py',
            name='startup_goal',
            parameters=[{
                'use_sim_time': True,

                'goal_x': ParameterValue(
                    LaunchConfiguration('goal_x'),
                    value_type=float
                ),

                'goal_y': ParameterValue(
                    LaunchConfiguration('goal_y'),
                    value_type=float
                ),

                'goal_yaw': ParameterValue(
                    LaunchConfiguration('goal_yaw'),
                    value_type=float
                )
            }],
            condition=normal_only,
            output='screen'
        ),

        # ==============================================
        # Ball capture sensor bridge
        # ==============================================

        Node(
            package='ros_gz_bridge',
            executable='parameter_bridge',
            name='capture_cutoff_bridge',
            arguments=[
                '/capture/cutoff_1/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan',
                '/capture/cutoff_2/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan'
            ],
            condition=run_retrieval,
            output='screen'
        ),

        # ==============================================
        # CNN ball detector
        # ==============================================

        Node(
            package='retreival_robot',
            executable='ball_detector_cnn.py',
            name='ball_detector_cnn',
            parameters=[{

                'use_sim_time': True,

                'camera_topic': '/camera/points',

                'model_path': LaunchConfiguration(
                    'ball_model_path'
                ),

                'device': LaunchConfiguration(
                    'ball_device'
                ),

                'max_processing_hz': ParameterValue(
                    LaunchConfiguration(
                        'ball_processing_hz'
                    ),
                    value_type=float
                ),

                'allow_color_only_fallback': True,

                'output_frame': 'base_link'
            }],
            condition=run_retrieval,
            output='screen'
        ),

        # ==============================================
        # Retrieval navigation controller
        # ==============================================

        Node(
            package='retreival_robot',
            executable='retrieval_navigation.py',
            name='retrieval_navigation',
            parameters=[{

                'use_sim_time': True,

                'start_on_launch': pickup_autostart,

                'ball_topic': '/ball_detection'

            }],
            condition=run_retrieval,
            output='screen'
        ),

    ])
