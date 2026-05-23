import rclpy
from rclpy.node import Node

from std_msgs.msg import Float64MultiArray
from sensor_msgs.msg import JointState
from visualization_msgs.msg import Marker, MarkerArray
from nav_msgs.msg import Path
from geometry_msgs.msg import PoseStamped, Pose, Point

import numpy as np
import matplotlib
matplotlib.use('TkAgg')  # or 'Qt5Agg'
import matplotlib.pyplot as plt

from .mobile_robotics import Manipulator, EndEffectorPosition, EndEffectorOrientation, EndEffectorConfiguration, JointLimit, JointPosition

class ArmPublisher(Node):

    def __init__(self):
        super().__init__('arm_publisher')

        # Create publishers and subscribers
        self.publisher_ = self.create_publisher(Float64MultiArray, '/swiftpro/joint_velocity_controller/command', 10)
        self.subcriber_ = self.create_subscription(JointState, '/swiftpro/joint_states', self.joint_position_callback, 10)
        self.goal_pos_vis_pub_ = self.create_publisher(Marker, '/goal_position_marker', 10)
        self.ee_pos_vis_pub_ = self.create_publisher(MarkerArray, '/ee_position_marker', 10)
        self.path_vis_pub_ = self.create_publisher(Path, '/ee_path', 10)

        # Create a timer to periodically calculate and publish joint velocities
        self.create_timer(0.1, self.calculate_joint_velocities)  # Timer to calculate joint velocities at a fixed rate
        
        # Initialize variables
        self.ee_desired = np.array([0.0, 0.0, 0.0])
        self.q_pose = None
        self.count = 0
        self.path = []

        # Initialize the manipulator model
        self.manipulator = Manipulator()

        # Joint position history for visualization
        self.joint_position_history = []
        self.error_history = []

    
    def joint_position_callback(self, msg):
        q1 = msg.position[0]
        q2 = msg.position[1]
        q3 = msg.position[2]
        q4 = msg.position[9]
        self.q_pose = [q1, q2, q3, q4]  

    def random_goal_position(self):
        x = np.random.uniform(-1.0, 1.0)
        y = np.random.uniform(-1.0, 1.0)
        z = np.random.uniform(0.0, 0.2)
        return np.array([x, y, z])
    
    def task_priority_control(self, tasks):

        damping_factor = 0.01  # Damping factor for DLS
        P = np.identity(self.manipulator.getDOF())  # Initialize the null space projector
        q_dot = np.zeros(self.manipulator.getDOF()).reshape(-1, 1)  # Initialize joint velocity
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
                q_dot = q_dot + self.manipulator.DLS(J_bar, damping_factor) @ (tasks[i].a * x_dot - Jacobian_padded @ q_dot)
                # Update null-space projector
                P = P - np.linalg.pinv(J_bar) @ J_bar
            else:
                q_dot = q_dot
                P = P
        
        return q_dot
    
    def scale_joint_velocities(self, q_dot, max_velocity=0.5):
        s = max(abs(q_dot) / max_velocity)
        if s > 1:
            q_dot = q_dot / s
        return q_dot

    def calculate_joint_velocities(self):
        
        if self.q_pose is None:
            return  # Wait until we have received the first joint state message
        
        # Extract joint angles from the current joint state
        q1, q2, q3, q4 = self.q_pose
        self.manipulator.update_robot_joint(q1, q2, q3, q4)
        A_x_E, A_y_E, A_z_E = self.manipulator.forward_kinematics()
        T = self.manipulator.getEndEffectorTransform()
        self.visualize_coordinate_frame(T)

        tasks = [
            JointLimit("joint_limit", [-1.57, 1.57], 0),
            JointLimit("joint_limit", [-1.57, 0.05], 1),
            JointLimit("joint_limit", [-1.57, 0.05], 2),
            JointLimit("joint_limit", [-1.57, 1.57], 3),
            EndEffectorPosition("ee_position", self.ee_desired.reshape(3, 1)),
            # EndEffectorOrientation("ee_orientation", 0.5),
            # EndEffectorConfiguration("ee_configuration", np.hstack((self.ee_desired, 0.0))),
            # JointPosition("joint_position", 0, 0.5),
        ]

        if self.count % 150 == 0:  # Set a new goal every 150 iterations
            self.ee_desired = self.random_goal_position()

        self.publish_goal_position_marker(self.ee_desired[0], self.ee_desired[1], self.ee_desired[2])
        self.path.append([A_x_E, A_y_E, A_z_E])
        self.visualize_path_ee(self.path)

        q_dot = self.task_priority_control(tasks)
        q_dot = q_dot.flatten()  # Flatten the joint velocity array to 1D
        q_dot = self.scale_joint_velocities(q_dot, max_velocity=0.5)  # Scale joint velocities

        msg_out = Float64MultiArray()
        msg_out.data = q_dot.tolist()
        self.publisher_.publish(msg_out)
        self.count += 1

        # Store joint position and error for visualization
        self.joint_position_history.append(self.q_pose)
        error = np.linalg.norm(self.ee_desired - np.array([A_x_E, A_y_E, A_z_E]))
        self.error_history.append(error)

    
    def publish_goal_position_marker(self, x, y, z):
        marker = Marker()
        marker.header.frame_id = "world_enu"
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.ns = "goal_position"
        marker.id = 0
        marker.type = Marker.SPHERE
        marker.action = Marker.ADD
        marker.pose.position.x = x 
        marker.pose.position.y = y 
        marker.pose.position.z = z 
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

    arm_publisher = ArmPublisher()

    rclpy.spin(arm_publisher)
    
    arm_publisher.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()