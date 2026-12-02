
#!/usr/bin/env python3

import os
import tempfile
import textwrap

from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():

    # ======================================================
    #              RVIZ DISPLAY CONFIGURATION
    # ======================================================

    rviz_config = textwrap.dedent("""
    Panels:
      - Class: rviz_common/Displays
        Name: Displays
        Property Tree Widget:
          Expanded:
            - /Global Options1
            - /Robot Model1
            - /Map1
            - /Planned Path1
            - /Front PointCloud21
            - /Rear PointCloud21
            - /Front Cylinder Detections1
            - /Rear Cylinder Detections1
          Splitter Ratio: 0.5
        Tree Height: 600

      - Class: rviz_common/Selection
        Name: Selection

      - Class: rviz_common/Tool Properties
        Name: Tool Properties
        Splitter Ratio: 0.588679

      - Class: rviz_common/Views
        Name: Views
        Expanded:
          - /Current View1

    Visualization Manager:
      Class: ""

      Global Options:
        Background Color: 48; 48; 48
        Fixed Frame: map
        Frame Rate: 30

      Displays:

        # ==================================================
        #                     GRID
        # ==================================================

        - Class: rviz_default_plugins/Grid
          Name: Grid
          Enabled: true
          Alpha: 0.5
          Cell Size: 1
          Color: 160; 160; 164
          Line Style:
            Line Width: 0.03
            Value: Lines
          Plane: XY
          Plane Cell Count: 20
          Reference Frame: <Fixed Frame>

        # ==================================================
        #                  ROBOT MODEL
        # ==================================================

        - Class: rviz_default_plugins/RobotModel
          Name: Robot Model
          Enabled: true
          Alpha: 1
          Collision Enabled: false
          Visual Enabled: true
          Update Interval: 0
          Description Source: Topic

          Description Topic:
            Value: /robot_description
            Depth: 5
            Durability Policy: Transient Local
            History Policy: Keep Last
            Reliability Policy: Reliable

        # ==================================================
        #                      MAP
        # ==================================================

        - Class: rviz_default_plugins/Map
          Name: Map
          Enabled: true
          Alpha: 0.7
          Color Scheme: map
          Draw Behind: true

          Topic:
            Value: /map
            Depth: 5
            Durability Policy: Transient Local
            History Policy: Keep Last
            Reliability Policy: Reliable

          Use Timestamp: false

        # ==================================================
        #                  PLANNED PATH
        # ==================================================

        - Class: rviz_default_plugins/Path
          Name: Planned Path
          Enabled: true
          Alpha: 1
          Color: 25; 255; 0
          Line Style: Lines
          Line Width: 0.08
          Buffer Length: 1

          Topic:
            Value: /planned_path
            Depth: 10
            Durability Policy: Volatile
            History Policy: Keep Last
            Reliability Policy: Reliable

        # ==================================================
        #               FRONT POINTCLOUD2
        # ==================================================

        - Class: rviz_default_plugins/PointCloud2
          Name: Front PointCloud2
          Enabled: true

          Topic:
            Value: /camera/points
            Depth: 5
            History Policy: Keep Last
            Reliability Policy: Best Effort
            Durability Policy: Volatile

          Alpha: 1
          Color Transformer: RGB8
          Position Transformer: XYZ

          Style: Flat Squares
          Size (Pixels): 3
          Size (m): 0.03

          Decay Time: 0
          Selectable: true
          Autocompute Intensity Bounds: true

          Autocompute Value Bounds:
            Max Value: 10
            Min Value: -10
            Value: true

          Axis: Z
          Channel Name: intensity
          Invert Rainbow: false
          Max Color: 255; 255; 255
          Min Color: 0; 0; 0
          Use Fixed Frame: true

        # ==================================================
        #                REAR POINTCLOUD2
        # ==================================================

        - Class: rviz_default_plugins/PointCloud2
          Name: Rear PointCloud2
          Enabled: true

          Topic:
            Value: /camera_rear/points
            Depth: 5
            History Policy: Keep Last
            Reliability Policy: Best Effort
            Durability Policy: Volatile

          Alpha: 1
          Color Transformer: RGB8
          Position Transformer: XYZ

          Style: Flat Squares
          Size (Pixels): 3
          Size (m): 0.03

          Decay Time: 0
          Selectable: true
          Autocompute Intensity Bounds: true

          Autocompute Value Bounds:
            Max Value: 10
            Min Value: -10
            Value: true

          Axis: Z
          Channel Name: intensity
          Invert Rainbow: false
          Max Color: 255; 255; 255
          Min Color: 0; 0; 0
          Use Fixed Frame: true

        # ==================================================
        #             FRONT CYLINDER DETECTIONS
        # ==================================================

        - Class: rviz_default_plugins/MarkerArray
          Name: Front Cylinder Detections
          Enabled: true

          Marker Topic:
            Value: /viz/detections
            Depth: 10
            Durability Policy: Volatile
            History Policy: Keep Last
            Reliability Policy: Reliable

          Namespaces: {}

        # ==================================================
        #             REAR CYLINDER DETECTIONS
        # ==================================================

        - Class: rviz_default_plugins/MarkerArray
          Name: Rear Cylinder Detections
          Enabled: true

          Marker Topic:
            Value: /viz/detections_rear
            Depth: 10
            Durability Policy: Volatile
            History Policy: Keep Last
            Reliability Policy: Reliable

          Namespaces: {}

      Enabled: true

      # ==================================================
      #                    RVIZ TOOLS
      # ==================================================

      Tools:
        - Class: rviz_default_plugins/Interact

        - Class: rviz_default_plugins/MoveCamera

        - Class: rviz_default_plugins/Select

        - Class: rviz_default_plugins/FocusCamera

        - Class: rviz_default_plugins/Measure

        - Class: rviz_default_plugins/SetInitialPose
          Topic:
            Value: /initialpose

        - Class: rviz_default_plugins/SetGoal
          Topic:
            Value: /get_task

      # ==================================================
      #                   CAMERA VIEW
      # ==================================================

      Views:
        Current:
          Class: rviz_default_plugins/Orbit

          Distance: 18

          Focal Point:
            X: 0
            Y: 0
            Z: 0

          Focal Shape Fixed Size: true
          Focal Shape Size: 0.05

          Invert Z Axis: false
          Near Clip Distance: 0.01

          Pitch: 0.75
          Yaw: 0.8

          Target Frame: <Fixed Frame>

        Saved: ~

      Value: true

    Window Geometry:
      Height: 900
      Width: 1500
      X: 80
      Y: 80
    """)

    # ======================================================
    #           GENERATE RVIZ CONFIGURATION
    # ======================================================

    config_path = os.path.join(
        tempfile.gettempdir(),
        "retreival_robot_auto.rviz"
    )

    with open(config_path, "w") as config_file:
        config_file.write(rviz_config)

    # ======================================================
    #                    LAUNCH RVIZ2
    # ======================================================

    rviz_node = Node(
        package="rviz2",
        executable="rviz2",
        name="rviz2",
        output="screen",

        arguments=[
            "-d",
            config_path
        ],

        parameters=[
            {"use_sim_time": True}
        ],

        additional_env={
            "LIBGL_ALWAYS_SOFTWARE": "1",
            "MESA_GL_VERSION_OVERRIDE": "3.3",
            "MESA_GLSL_VERSION_OVERRIDE": "330"
        }
    )

    # ======================================================
    #                 LAUNCH DESCRIPTION
    # ======================================================

    return LaunchDescription([
        rviz_node
    ])
