import rclpy
from rclpy.node import Node
from rclpy.duration import Duration
import cv2
from cv2 import aruco
import numpy as np
from sensor_msgs.msg import Image, CameraInfo
from geometry_msgs.msg import PoseStamped, PoseArray, Pose
from visualization_msgs.msg import Marker, MarkerArray
from nav_msgs.msg import Odometry
from cv_bridge import CvBridge
import json

import tf2_ros
from tf2_geometry_msgs import do_transform_pose

from std_msgs.msg import Header


class ArucoMarkerDetectorNode(Node):
    """Detects ArUco markers in camera images and publishes their poses."""

    def __init__(self):
        super().__init__('aruco_marker_detector')

        self.declare_parameter('mode', 'sim')
        self.mode = self.get_parameter('mode').get_parameter_value().string_value

        # ArUco detector setup
        self.aruco_dict = aruco.getPredefinedDictionary(aruco.DICT_ARUCO_ORIGINAL)
        self.parameters = aruco.DetectorParameters()
        self.detector = aruco.ArucoDetector(self.aruco_dict, self.parameters)

        # Camera calibration (will be updated from camera_info topic)
        self.camera_matrix = None
        self.dist_coeffs = None
        self.marker_size = 0.05  # 5 cm ArUco marker size (adjust as needed)

        # Target frame for marker poses (robot base)
        self.declare_parameter('target_frame', 'turtlebot/base_footprint')
        if self.mode == 'sim':
            self.target_frame = self.get_parameter('target_frame').value
        else:
            self.target_frame = 'base_footprint' # Real robot

        # Precompute object points for the marker in its own frame (Z = 0 plane,
        # centered at the marker, matching the detector's corner order:
        # top-left, top-right, bottom-right, bottom-left).
        s = self.marker_size / 2.0
        self.marker_object_points = np.array([
            [-s,  s, 0.0],
            [ s,  s, 0.0],
            [ s, -s, 0.0],
            [-s, -s, 0.0],
        ], dtype=np.float32)

        # TF
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        # Bridge for ROS image conversion
        self.bridge = CvBridge()

        # Publishers
        self.marker_poses_pub = self.create_publisher(
            PoseArray, '/aruco_markers/poses', 10)
        self.marker_viz_pub = self.create_publisher(
            MarkerArray, '/aruco_markers/visualization', 10)
        self.image_pub = self.create_publisher(
            Image, '/aruco_markers/detection_image', 10)
        self.detections_pub = self.create_publisher(
            Image, '/aruco_markers/annotated_image', 10)
        self.aruco_pose_pub = self.create_publisher(
            PoseStamped, '/aruco_markers/pose', 10)

        # Subscribers
        if self.mode == 'sim':
            self.create_subscription(
                Image, '/turtlebot/camera/color/image_color',
                self._image_callback, 10)
            self.create_subscription(
                CameraInfo, '/turtlebot/camera/color/camera_info',
                self._camera_info_callback, 10)
        else:
            self.create_subscription(
                Image, '/turtlebot/camera/color/image_compressed',
                self._image_callback, 10)
            self.create_subscription(
                CameraInfo, '/turtlebot/camera/color/camera_info',
                self._camera_info_callback, 10)

        # Detection storage
        self.detected_markers = {}
        self.get_logger().info("ArUco Marker Detector initialized")

    # ── ROS Callbacks ─────────────────────────────────────────────────────

    def _camera_info_callback(self, msg):
        """Extract camera calibration from camera_info topic."""
        if self.camera_matrix is None:
            self.camera_matrix = np.array(msg.k).reshape(3, 3)
            self.dist_coeffs = np.array(msg.d)
            self.get_logger().info("Camera calibration loaded")

    def _image_callback(self, msg):
        """Process incoming camera image and detect ArUco markers."""
        try:
            # Convert ROS image to OpenCV format
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as e:
            self.get_logger().error(f"Failed to convert image: {e}")
            return

        # Detect ArUco markers
        gray = cv2.cvtColor(cv_image, cv2.COLOR_BGR2GRAY)
        corners, ids, rejected = self.detector.detectMarkers(gray)
        self.get_logger().debug(f"Detected {ids} markers")

        # Process detections
        self._process_detections(corners, ids, cv_image, msg.header)

        # Publish annotated image
        annotated_image = cv_image.copy()
        if ids is not None:
            annotated_image = aruco.drawDetectedMarkers(
                annotated_image, corners, ids)
        
        self.detections_pub.publish(
            self.bridge.cv2_to_imgmsg(annotated_image, encoding='bgr8'))

    # ── Detection Processing ──────────────────────────────────────────────

    def _process_detections(self, corners, ids, cv_image, header):
        """Estimate marker poses in the camera frame, then transform to base_footprint."""
        camera_frame = "camera_color_optical_frame"  # e.g. turtlebot/camera_color_optical_frame

        # Try to look up the static camera -> base transform once per image
        transform = None
        try:
            transform = self.tf_buffer.lookup_transform(
                self.target_frame,
                camera_frame,
                rclpy.time.Time(),  # latest available
                timeout=Duration(seconds=0.1),
            )
        except (tf2_ros.LookupException,
                tf2_ros.ConnectivityException,
                tf2_ros.ExtrapolationException) as e:
            self.get_logger().warn(
                f"TF {camera_frame} -> {self.target_frame} unavailable: {e}",
                throttle_duration_sec=2.0)

        pose_array = PoseArray()
        pose_array.header.stamp = header.stamp
        pose_array.header.frame_id = (
            self.target_frame if transform is not None else camera_frame)

        marker_array = MarkerArray()
        self.detected_markers = {}

        if ids is not None and self.camera_matrix is not None:
            for i, marker_id in enumerate(ids.flatten()):
                # corners[i] has shape (1, 4, 2) — pixel coordinates of the 4 corners
                image_points = corners[i].reshape(4, 2).astype(np.float32)

                success, rvec, tvec = cv2.solvePnP(
                    self.marker_object_points,
                    image_points,
                    self.camera_matrix,
                    self.dist_coeffs,
                    flags=cv2.SOLVEPNP_IPPE_SQUARE,
                )
                if not success:
                    continue

                rvec = rvec.flatten()
                tvec = tvec.flatten()

                rotation_matrix, _ = cv2.Rodrigues(rvec)
                quat = self._rotation_matrix_to_quaternion(rotation_matrix)

                # Build pose in the camera optical frame
                pose_cam = Pose()
                pose_cam.position.x = float(tvec[0])
                pose_cam.position.y = float(tvec[1])
                pose_cam.position.z = float(tvec[2])
                pose_cam.orientation.x = quat[0]
                pose_cam.orientation.y = quat[1]
                pose_cam.orientation.z = quat[2]
                pose_cam.orientation.w = quat[3]

                # Transform into base_footprint if TF is available
                if transform is not None:
                    try:
                        pose_out = do_transform_pose(pose_cam, transform)
                    except Exception as e:
                        self.get_logger().error(f"Invalid TF transform: {e}")
                        continue
                else:
                    pose_out = pose_cam

                pose_array.poses.append(pose_out)

                # Publish a PoseStamped for the latest single marker (handy for tasks)
                ps = PoseStamped()
                ps.header = pose_array.header
                ps.pose = pose_out
                self.aruco_pose_pub.publish(ps)

                # Store marker data
                self.detected_markers[int(marker_id)] = {
                    'position': [pose_out.position.x,
                                 pose_out.position.y,
                                 pose_out.position.z],
                    'quaternion': [pose_out.orientation.x,
                                   pose_out.orientation.y,
                                   pose_out.orientation.z,
                                   pose_out.orientation.w],
                    'frame': pose_array.header.frame_id,
                }

                viz_marker = self._create_viz_marker(
                    marker_id, pose_out, pose_array.header)
                marker_array.markers.append(viz_marker)

                self.get_logger().debug(
                    f"Marker {int(marker_id)} in {pose_array.header.frame_id}: "
                    f"({pose_out.position.x:.3f}, {pose_out.position.y:.3f}, {pose_out.position.z:.3f})")

        self.marker_poses_pub.publish(pose_array)
        self.marker_viz_pub.publish(marker_array)

    def _rotation_matrix_to_quaternion(self, R):
        """Convert 3x3 rotation matrix to quaternion (x, y, z, w)."""
        trace = np.trace(R)
        
        if trace > 0:
            s = 0.5 / np.sqrt(trace + 1.0)
            w = 0.25 / s
            x = (R[2, 1] - R[1, 2]) * s
            y = (R[0, 2] - R[2, 0]) * s
            z = (R[1, 0] - R[0, 1]) * s
        elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
            s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
            w = (R[2, 1] - R[1, 2]) / s
            x = 0.25 * s
            y = (R[0, 1] + R[1, 0]) / s
            z = (R[0, 2] + R[2, 0]) / s
        elif R[1, 1] > R[2, 2]:
            s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
            w = (R[0, 2] - R[2, 0]) / s
            x = (R[0, 1] + R[1, 0]) / s
            y = 0.25 * s
            z = (R[1, 2] + R[2, 1]) / s
        else:
            s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
            w = (R[1, 0] - R[0, 1]) / s
            x = (R[0, 2] + R[2, 0]) / s
            y = (R[1, 2] + R[2, 1]) / s
            z = 0.25 * s
        
        return [x, y, z, w]

    def _create_viz_marker(self, marker_id, pose, header):
        """Create a visualization marker for RViz."""
        marker = Marker()
        marker.header = header
        marker.ns = "aruco_markers"
        marker.id = int(marker_id)
        marker.type = Marker.CUBE
        marker.action = Marker.ADD

        marker.pose = pose

        marker.scale.x = self.marker_size
        marker.scale.y = self.marker_size
        marker.scale.z = 0.01

        marker.color.a = 0.7
        marker.color.r = 0.0
        marker.color.g = 1.0
        marker.color.b = 0.0

        marker.lifetime.sec = 1

        return marker


# ─── Entry Point ──────────────────────────────────────────────────────────

def main(args=None):
    rclpy.init(args=args)
    node = ArucoMarkerDetectorNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()