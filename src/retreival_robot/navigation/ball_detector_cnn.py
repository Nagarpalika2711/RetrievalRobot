#!/usr/bin/env python3
"""RGB-D orange-ball detection for retreival_robot (ROS 2 Jazzy).

Input:  /camera/points       sensor_msgs/PointCloud2 (organized XYZ + packed RGB)
Output: /ball_detection     geometry_msgs/PoseStamped in output_frame

YOLO sports-ball detections are verified against orange pixels and valid depth.
When allow_color_only_fallback is True, connected orange components are also
considered if YOLO provides no usable candidate.
"""

import math
import threading
import time

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import PointCloud2, PointField
from tf2_ros import Buffer, TransformException, TransformListener


def cloud_arrays(msg: PointCloud2):
    """Decode an organized PointCloud2 into HxWx3 XYZ and HxWx3 BGR arrays."""
    if msg.height < 1 or msg.width < 1:
        raise ValueError('Point cloud has zero width or height')
    if msg.height == 1:
        raise ValueError('Point cloud is unorganized; expected an RGB-D image cloud')

    fields = {f.name: f for f in msg.fields}
    required = ('x', 'y', 'z', 'rgb')
    if any(name not in fields for name in required):
        raise ValueError(f'Point cloud requires {required}; received {list(fields)}')
    if any(fields[name].datatype != PointField.FLOAT32 for name in ('x', 'y', 'z')):
        raise ValueError('Expected FLOAT32 x, y and z fields')
    if fields['rgb'].datatype not in (PointField.FLOAT32, PointField.UINT32):
        raise ValueError('Expected FLOAT32 or UINT32 packed rgb field')

    endian = '>' if msg.is_bigendian else '<'
    dtype = np.dtype({
        'names': ['x', 'y', 'z', 'rgb'],
        'formats': [endian + 'f4', endian + 'f4', endian + 'f4', endian + 'u4'],
        'offsets': [fields[n].offset for n in required],
        'itemsize': msg.point_step,
    })
    cloud = np.ndarray(
        shape=(msg.height, msg.width), dtype=dtype, buffer=msg.data,
        strides=(msg.row_step, msg.point_step),
    )
    xyz = np.stack((cloud['x'], cloud['y'], cloud['z']), axis=-1)
    packed = cloud['rgb'].astype(np.uint32, copy=False)
    # ROS/Gazebo packed color convention: 0x00RRGGBB.
    b = (packed & 255).astype(np.uint8)
    g = ((packed >> 8) & 255).astype(np.uint8)
    r = ((packed >> 16) & 255).astype(np.uint8)
    bgr = np.stack((b, g, r), axis=-1)
    return xyz, bgr


def rotate_quat(point, q):
    """Rotate a 3D vector by ROS quaternion (x,y,z,w)."""
    v = np.array([q.x, q.y, q.z], dtype=np.float64)
    w = float(q.w)
    norm = math.sqrt(float(np.dot(v, v)) + w * w)
    if norm < 1e-12:
        raise ValueError('Invalid zero-length TF quaternion')
    v /= norm
    w /= norm
    p = np.asarray(point, dtype=np.float64)
    t = 2.0 * np.cross(v, p)
    return p + w * t + np.cross(v, t)


class BallDetectorCNN(Node):
    def __init__(self):
        super().__init__('ball_detector_cnn')

        defaults = {
            'input_topic': '/camera/points',
            'detection_topic': '/ball_detection',
            'output_frame': 'base_link',
            'model_path': 'yolo11n.pt',
            'imgsz': 640,
            'confidence': 0.25,
            'device': 'cpu',
            'orange_fraction_min': 0.15,
            'orange_h_min': 5,
            'orange_h_max': 25,
            'orange_s_min': 100,
            'orange_v_min': 80,
            'min_depth_samples': 12,
            'max_detection_range_m': 5.0,
            'allow_color_only_fallback': True,
            'min_orange_component_area': 120,
            'component_aspect_min': 0.55,
            'component_aspect_max': 1.8,
            'process_period_s': 0.15,
            'debug_detection': True,
        }
        for name, default in defaults.items():
            if not self.has_parameter(name):
                self.declare_parameter(name, default)

        self.pub = self.create_publisher(
            PoseStamped, str(self.get_parameter('detection_topic').value), 10
        )
        self.sub = self.create_subscription(
            PointCloud2,
            str(self.get_parameter('input_topic').value),
            self.on_cloud,
            qos_profile_sensor_data,
        )
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.lock = threading.Lock()
        self.pending = None
        self.last_debug_time = 0.0

        # Keep running in color-only mode even if YOLO fails to initialize.
        self.model = None
        try:
            from ultralytics import YOLO
            self.model = YOLO(str(self.get_parameter('model_path').value))
            self.get_logger().info('YOLO sports-ball model loaded')
        except Exception as exc:
            self.get_logger().error(f'Could not load YOLO model: {exc}')
            if not bool(self.get_parameter('allow_color_only_fallback').value):
                self.get_logger().error('Color fallback is disabled; no detector available')

        period = max(0.05, float(self.get_parameter('process_period_s').value))
        self.create_timer(period, self.process_latest)
        self.get_logger().info(
            f'Listening to {self.get_parameter("input_topic").value}; '
            f'publishing {self.get_parameter("detection_topic").value} '
            f'in {self.get_parameter("output_frame").value}'
        )

    def on_cloud(self, msg):
        # Keep only the newest frame if inference takes longer than camera period.
        with self.lock:
            self.pending = msg

    def debug(self, message):
        if not bool(self.get_parameter('debug_detection').value):
            return
        now = time.monotonic()
        if now - self.last_debug_time >= 2.0:
            self.last_debug_time = now
            self.get_logger().info(message)

    def valid_points(self, points, minimum):
        points = np.asarray(points).reshape(-1, 3)
        if len(points) == 0:
            return None
        points = points[np.all(np.isfinite(points), axis=1)]
        if len(points) == 0:
            return None
        distances = np.linalg.norm(points, axis=1)
        limit = float(self.get_parameter('max_detection_range_m').value)
        points = points[(distances > 0.10) & (distances < limit)]
        if len(points) < minimum:
            return None
        return np.median(points, axis=0)

    def process_latest(self):
        with self.lock:
            msg = self.pending
            self.pending = None
        if msg is None:
            return

        try:
            xyz, bgr = cloud_arrays(msg)
            height, width = bgr.shape[:2]
            hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
            hmin = int(self.get_parameter('orange_h_min').value)
            hmax = int(self.get_parameter('orange_h_max').value)
            smin = int(self.get_parameter('orange_s_min').value)
            vmin = int(self.get_parameter('orange_v_min').value)
            orange = cv2.inRange(
                hsv,
                np.array([hmin, smin, vmin], dtype=np.uint8),
                np.array([hmax, 255, 255], dtype=np.uint8),
            ) > 0
            orange_count = int(np.count_nonzero(orange))
            minimum = int(self.get_parameter('min_depth_samples').value)
            candidates = []
            boxes_seen = 0
            valid_components = 0
            model_error = None

            # First preference: YOLO sports-ball (COCO class 32) + orange confirmation.
            if self.model is not None:
                try:
                    results = self.model.predict(
                        source=bgr,
                        imgsz=int(self.get_parameter('imgsz').value),
                        conf=float(self.get_parameter('confidence').value),
                        classes=[32],
                        device=str(self.get_parameter('device').value),
                        verbose=False,
                    )
                    if results:
                        for box in results[0].boxes:
                            boxes_seen += 1
                            x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
                            x1, x2 = max(0, x1), min(width, x2)
                            y1, y2 = max(0, y1), min(height, y2)
                            if x2 <= x1 or y2 <= y1:
                                continue
                            mask = orange[y1:y2, x1:x2]
                            fraction = float(np.mean(mask))
                            if fraction < float(self.get_parameter('orange_fraction_min').value):
                                continue
                            pos = self.valid_points(xyz[y1:y2, x1:x2][mask], minimum)
                            if pos is not None:
                                score = float(box.conf[0]) * fraction
                                candidates.append((score, pos, 'YOLO'))
                except Exception as exc:
                    model_error = str(exc)
                    self.get_logger().error(f'YOLO inference failed: {exc}')

            # Fallback: connected orange components, with shape and depth checks.
            if not candidates and bool(self.get_parameter('allow_color_only_fallback').value):
                count, labels, stats, _ = cv2.connectedComponentsWithStats(
                    orange.astype(np.uint8), 8
                )
                min_area = int(self.get_parameter('min_orange_component_area').value)
                min_aspect = float(self.get_parameter('component_aspect_min').value)
                max_aspect = float(self.get_parameter('component_aspect_max').value)
                for i in range(1, count):
                    x, y, w, h, area = (int(v) for v in stats[i])
                    if area < min_area:
                        continue
                    aspect = w / max(1, h)
                    if not (min_aspect < aspect < max_aspect):
                        continue
                    region_mask = labels[y:y + h, x:x + w] == i
                    pos = self.valid_points(xyz[y:y + h, x:x + w][region_mask], minimum)
                    if pos is None:
                        continue
                    valid_components += 1
                    candidates.append((float(area), pos, 'orange fallback'))

            self.debug(
                f'RGB-D {width}x{height}: orange_pixels={orange_count}, '
                f'yolo_boxes={boxes_seen}, valid_color_components={valid_components}, '
                f'candidates={len(candidates)}'
                + (f', yolo_error={model_error}' if model_error else '')
            )

            if not candidates:
                return

            _, pos, source = max(candidates, key=lambda c: c[0])
            output_frame = str(self.get_parameter('output_frame').value)
            input_frame = msg.header.frame_id
            if not input_frame:
                self.get_logger().warning('Point cloud has an empty frame_id')
                return

            if output_frame == input_frame:
                pbase = pos
            else:
                try:
                    transform = self.tf_buffer.lookup_transform(
                        output_frame,
                        input_frame,
                        Time.from_msg(msg.header.stamp),
                        timeout=Duration(seconds=0.10),
                    ).transform
                except TransformException as exc:
                    self.get_logger().warning(f'Camera TF unavailable: {exc}')
                    return
                pbase = rotate_quat(pos, transform.rotation) + np.array([
                    transform.translation.x,
                    transform.translation.y,
                    transform.translation.z,
                ])

            pose = PoseStamped()
            pose.header.stamp = msg.header.stamp
            pose.header.frame_id = output_frame
            pose.pose.position.x = float(pbase[0])
            pose.pose.position.y = float(pbase[1])
            pose.pose.position.z = float(pbase[2])
            pose.pose.orientation.w = 1.0
            self.pub.publish(pose)
            self.get_logger().info(
                f'Orange ball ({source}): '
                f'x={pbase[0]:.2f}, y={pbase[1]:.2f}, z={pbase[2]:.2f} m'
            )
        except Exception as exc:
            self.get_logger().error(
                f'Ball-detection processing exception: {type(exc).__name__}: {exc}'
            )


def main(args=None):
    rclpy.init(args=args)
    node = BallDetectorCNN()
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
