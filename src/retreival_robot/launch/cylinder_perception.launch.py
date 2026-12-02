
#!/usr/bin/env python3

from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():

    # ==========================================
    # 1. Front Camera PointCloud2 Bridge
    # ==========================================

    front_camera_bridge = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        name="camera_pointcloud_bridge",
        arguments=[
            "/camera/points@sensor_msgs/msg/PointCloud2@gz.msgs.PointCloudPacked"
        ],
        output="screen",
    )

    # ==========================================
    # 2. Rear Camera PointCloud2 Bridge
    # ==========================================

    rear_camera_bridge = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        name="rear_camera_pointcloud_bridge",
        arguments=[
            "/camera_rear/points@sensor_msgs/msg/PointCloud2@gz.msgs.PointCloudPacked"
        ],
        output="screen",
    )

    # ==========================================
    # 3. Front Camera Static Transform
    # ==========================================

    front_camera_tf = Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        name="front_camera_sensor_static_tf",
        arguments=[
            "--x", "0",
            "--y", "0",
            "--z", "0",
            "--roll", "0",
            "--pitch", "0",
            "--yaw", "0",
            "--frame-id", "camera_link",
            "--child-frame-id",
            "retreival_robot/base_link/rgbd_camera",
        ],
        output="screen",
    )

    # ==========================================
    # 4. Rear Camera Static Transform
    # ==========================================

    rear_camera_tf = Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        name="rear_camera_sensor_static_tf",
        arguments=[
            "--x", "0",
            "--y", "0",
            "--z", "0",
            "--roll", "0",
            "--pitch", "0",
            "--yaw", "0",
            "--frame-id", "camera_rear_link",
            "--child-frame-id",
            "retreival_robot/base_link/rgbd_camera_rear",
        ],
        output="screen",
    )

    # ==========================================
    # 5. Detector Parameters
    # ==========================================

    detector_parameters = {
        "use_sim_time": True,
        "target_frame": "base_link",
        "voxel_size": 0.025,
        "cluster_radius": 0.10,
        "min_range": 0.15,
        "max_range": 100.0,
        "min_height": -0.25,
        "max_height": 1.5,
    }

    # ==========================================
    # 6. Front Cylinder Detector
    # ==========================================

    front_cylinder_detector = Node(
        package="retreival_robot",
        executable="cylinder_detector.py",
        name="cylinder_detector",
        output="screen",
        parameters=[detector_parameters],
    )

    # ==========================================
    # 7. Rear Cylinder Detector
    # ==========================================

    rear_cylinder_detector = Node(
        package="retreival_robot",
        executable="cylinder_detector.py",
        name="cylinder_detector_rear",
        output="screen",
        parameters=[detector_parameters],
        remappings=[
            ("/camera/points", "/camera_rear/points"),
            ("/viz/detections", "/viz/detections_rear"),
        ],
    )

    # ==========================================
    # 8. Launch All Nodes
    # ==========================================

    return LaunchDescription([
        front_camera_bridge,
        rear_camera_bridge,
        front_camera_tf,
        rear_camera_tf,
        front_cylinder_detector,
        rear_cylinder_detector,
    ])
