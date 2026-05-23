import rclpy
from rclpy.node import Node

from std_msgs.msg import Float64MultiArray
from sensor_msgs.msg import JointState
from visualization_msgs.msg import Marker, MarkerArray
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry, Path
from geometry_msgs.msg import PoseStamped, Pose, Point
import numpy as np

from .mobile_robotics import MobileManipulator, EndEffectorPosition, EndEffectorOrientation, EndEffectorConfiguration, JointLimit, JointPosition

import numpy as np
from scipy.spatial.transform import Rotation as R
from math import cos, sin, atan2, asin, sqrt, pi

def quaternion_to_euler(x, y, z, w):
    """
    Convert a quaternion into euler angles (roll, pitch, yaw)
    roll is rotation around x in radians (counterclockwise)
    pitch is rotation around y in radians (counterclockwise)
    yaw is rotation around z in radians (counterclockwise)
    """
    t0 = +2.0 * (w * x + y * z)
    t1 = +1.0 - 2.0 * (x * x + y * y)
    roll_x = np.arctan2(t0, t1)

    t2 = +2.0 * (w * y - z * x)
    t2 = +1.0 if t2 > +1.0 else t2
    t2 = -1.0 if t2 < -1.0 else t2
    pitch_y = np.arcsin(t2)

    t3 = +2.0 * (w * z + x * y)
    t4 = +1.0 - 2.0 * (y * y + z * z)
    yaw_z = np.arctan2(t3, t4)

    return roll_x, pitch_y, yaw_z # in radians

def warp_angle(angle):
    """
    Warp an angle to the range [-pi, pi].
    """
    while angle > np.pi:
        angle -= 2 * np.pi
    while angle < -np.pi:
        angle += 2 * np.pi
    return angle

class MobileArmPublisher(Node):

    def __init__(self):
        super().__init__('mobile_arm_publisher')
        self.joint_publisher_ = self.create_publisher(Float64MultiArray, '/turtlebot/swiftpro/joint_velocity_controller/command', 10)
        self.joint_subcriber_ = self.create_subscription(JointState, '/turtlebot/joint_states', self.joint_position_callback, 10)
        self.odom_subscriber_ = self.create_subscription(Odometry, '/turtlebot/odom', self.odom_callback, 10)
        self.mobile_base_pub_ = self.create_publisher(Twist, '/turtlebot/cmd_vel', 10)
        self.goal_pos_vis_pub_ = self.create_publisher(Marker, '/goal_position_marker', 10)
        self.ee_pos_vis_pub_ = self.create_publisher(MarkerArray, '/ee_position_marker', 10)
        self.path_vis_pub_ = self.create_publisher(Path, '/ee_path', 10)
        self.timer_ = self.create_timer(0.1, self.calculate_joint_velocities)  # Timer to calculate joint velocities at a fixed rate
        self.robot_pose = None
        self.arm_joint_states = None

        # Initialize variables
        self.ee_desired = np.array([0.0, 0.0, 0.0])
        self.q_pose = None
        self.count = 0
        self.path = []

        # Initialize the mobile manipulator model
        self.manipulator = MobileManipulator()

        # Task
        self.tasks = [
            JointLimit("joint_limit", [-1.57, 1.57], 2),
            JointLimit("joint_limit", [-1.57, 0.0499], 3),
            JointLimit("joint_limit", [-1.57, 0.05], 4),
            JointLimit("joint_limit", [-1.57, 1.57], 5),
            EndEffectorPosition("ee_position", self.ee_desired.reshape(3, 1)),
            # EndEffectorOrientation("ee_orientation", 0.5),
            # EndEffectorConfiguration("ee_configuration", np.hstack((self.ee_desired, 0.0))),
            # JointPosition("joint_position", 0, 0.5),
        ]
    
    def odom_callback(self, msg):
        # Extract robot's position and orientation from odometry message
        position = msg.pose.pose.position
        orientation = msg.pose.pose.orientation
        roll, pitch, yaw = quaternion_to_euler(orientation.x, orientation.y, orientation.z, orientation.w)
        yaw = warp_angle(yaw)
        self.robot_pose = (position.x, position.y, yaw)


    def joint_position_callback(self, msg):
        q1 = msg.position[2]
        q2 = msg.position[3]
        q3 = msg.position[4]
        q4 = msg.position[11]
        self.arm_joint_states = (q1, q2, q3, q4)
    
    def random_goal_position(self):
        x = np.random.uniform(-1.0, 1.0)
        y = np.random.uniform(-1.0, 1.0)
        z = np.random.uniform(0.2, 0.3)
        return np.array([x, y, z])
    
    def scale_joint_velocities(self, q_dot, max_velocity=0.5):
        s = max(abs(q_dot) / max_velocity)
        if s > 1:
            q_dot = q_dot / s
        return q_dot

    def task_priority_control(self, tasks):

        damping_factor = 0.01  # Damping factor for DLS
        P = np.identity(self.manipulator.getDOF())  # Initialize the null space projector
        q_dot = np.zeros(self.manipulator.getDOF()).reshape(-1, 1)  # Initialize joint velocity
        W = np.diag([1.0, 1.0, 10.0, 10.0, 10.0, 10.0])  # Weight matrix for the DLS solution (higher weight for mobile base joints)
        # Loop over tasks
        for i in range(len(tasks)):
            tasks[i].update(self.manipulator)

            if tasks[i].isActivate() != 0:
                # Update task state
                # Padding Jacobian to match the dimension of the robot dof and compute the augmented Jacobian, then compute the DLS solution and accumulate velocity, and finally update the null-space projector
                Jacobian_padded = np.pad(tasks[i].getJacobian(), ((0, 0), (0, self.manipulator.getDOF() - tasks[i].getJacobian().shape[1])))
                # Compute augmented Jacobian
                J_bar = Jacobian_padded @ P
                # Task definition
                x_dot = tasks[i].getFeedforwardVelocity() + tasks[i].getGainMatrixK() @ tasks[i].getError()
                # Compute task velocity & Accumulate velocity
                q_dot = q_dot + self.manipulator.weighted_DLS(J_bar, damping_factor, W) @ (tasks[i].a * x_dot - Jacobian_padded @ q_dot)
                # Update null-space projector
                P = P - np.linalg.pinv(J_bar) @ J_bar
            else:
                q_dot = q_dot
                P = P
        
        return q_dot
    
    def calculate_joint_velocities(self):
        
        if self.robot_pose is None or self.arm_joint_states is None:
            return  # Wait until we have received the first joint state and odometry messages
        
        # Extract joint angles from the current joint state
        robot_x, robot_y, robot_theta = self.robot_pose
        q1, q2, q3, q4 = self.arm_joint_states
        self.manipulator.update_robot_joint(robot_x, robot_y, robot_theta, q1, q2, q3, q4)
        
        A_x_E, A_y_E, A_z_E = self.manipulator.forward_kinematics()
        self.get_logger().info(f"Current end-effector position: x={A_x_E:.3f}, y={A_y_E:.3f}, z={A_z_E:.3f}")
        T = self.manipulator.kinematics(robot_x, robot_y, robot_theta, q1, q2, q3, q4)
        self.visualize_coordinate_frame(T[3])

        if self.count % 150 == 0:  # Set a new goal every 150 iterations
            new_ee_desired = self.random_goal_position()
            self.tasks[4].setDesired(new_ee_desired.reshape(3, 1))  # Update the desired position for the end-effector position task
            self.ee_desired = new_ee_desired

        self.publish_goal_position_marker(self.ee_desired[0], self.ee_desired[1], self.ee_desired[2])
        self.path.append([A_x_E, A_y_E, A_z_E])
        self.visualize_path_ee(self.path)

        q_dot = self.task_priority_control(self.tasks)
        q_dot = q_dot.flatten()  # Flatten the joint velocity array to 1D
        q_dot = self.scale_joint_velocities(q_dot, max_velocity=0.5)  # Scale joint velocities to respect maximum limits

        q_dot_base = q_dot[0:2]  # Extract the first 2 elements for the mobile base
        q_dot_arm = q_dot[2:]    # Extract the remaining elements for the arm

        arm_msg = Float64MultiArray()
        arm_msg.data = q_dot_arm.tolist()
        self.joint_publisher_.publish(arm_msg)
        self.count += 1

        base_vel_msg = Twist()
        base_vel_msg.linear.x = q_dot_base[1]
        base_vel_msg.angular.z = q_dot_base[0]
        self.mobile_base_pub_.publish(base_vel_msg)
    
    def publish_goal_position_marker(self, x, y, z):
        marker = Marker()
        marker.header.frame_id = "world_enu"
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.ns = "goal_position"
        marker.id = 0
        marker.type = Marker.SPHERE
        marker.action = Marker.ADD
        marker.pose.position.x = x  # Already in meters
        marker.pose.position.y = y  # Already in meters
        marker.pose.position.z = z  # Already in meters
        marker.pose.orientation.x = 0.0
        marker.pose.orientation.y = 0.0
        marker.pose.orientation.z = 0.0
        marker.pose.orientation.w = 1.0
        marker.scale.x = 0.05  # Size of the sphere in meters
        marker.scale.y = 0.05  # Size of the sphere in meters
        marker.scale.z = 0.05  # Size of the sphere in meters
        marker.color.a = 1.0  # Alpha (opacity)
        marker.color.r = 1.0  # Red
        marker.color.g = 0.0  # Green
        marker.color.b = 0.0  # Blue

        self.goal_pos_vis_pub_.publish(marker)
    
    def visualize_path_ee(self, path):
        path_msg = Path()
        path_msg.header.frame_id = "world_enu"
        path_msg.header.stamp = self.get_clock().now().to_msg()
        path_msg.poses = []
        for point in path:
            pose = PoseStamped()
            pose.header.frame_id = "world_enu"
            pose.header.stamp = self.get_clock().now().to_msg()
            pose.pose.position.x = point[0]
            pose.pose.position.y = point[1]
            pose.pose.position.z = point[2]
            pose.pose.orientation.x = 0.0
            pose.pose.orientation.y = 0.0
            pose.pose.orientation.z = 0.0
            pose.pose.orientation.w = 1.0
            path_msg.poses.append(pose)

        self.path_vis_pub_.publish(path_msg)
    
    def visualize_coordinate_frame(self, T):
        marker_array = MarkerArray()

        origin = T[0:3, 3]
        rotation = T[0:3, 0:3]
        axis_length = 0.12

        colors = [
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, 0.0, 1.0),
        ]

        for i in range(3):
            marker = Marker()
            marker.header.frame_id = "world_enu"
            marker.header.stamp = self.get_clock().now().to_msg()
            marker.ns = "coordinate_frame"
            marker.id = i
            marker.type = Marker.ARROW
            marker.action = Marker.ADD

            start_point = Point()
            start_point.x = float(origin[0])
            start_point.y = float(origin[1])
            start_point.z = float(origin[2])

            end_point = Point()
            end_point.x = float(origin[0] + axis_length * rotation[0, i])
            end_point.y = float(origin[1] + axis_length * rotation[1, i])
            end_point.z = float(origin[2] + axis_length * rotation[2, i])

            marker.points = [start_point, end_point]

            marker.scale.x = 0.01
            marker.scale.y = 0.02
            marker.scale.z = 0.02

            marker.color.a = 1.0
            marker.color.r = colors[i][0]
            marker.color.g = colors[i][1]
            marker.color.b = colors[i][2]

            marker_array.markers.append(marker)

        self.ee_pos_vis_pub_.publish(marker_array)


def main(args=None):
    rclpy.init(args=args)

    mobile_arm_publisher = MobileArmPublisher()

    rclpy.spin(mobile_arm_publisher)

    # Destroy the node explicitly
    # (optional - otherwise it will be done automatically
    # when the garbage collector destroys the node object)
    mobile_arm_publisher.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()