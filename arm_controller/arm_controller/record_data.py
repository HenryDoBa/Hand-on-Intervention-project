import rclpy
from rclpy.node import Node
import numpy as np
from math import atan2, pi

from sensor_msgs.msg import JointState
from nav_msgs.msg import Odometry
from geometry_msgs.msg import PointStamped

from .mobile_robotics import MobileManipulator


def _yaw_from_quat(x, y, z, w):
    return atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))

def _warp(a):
    while a >  pi: a -= 2 * pi
    while a < -pi: a += 2 * pi
    return a


class DataRecorderNode(Node):
    """
    Records joint positions, joint velocities, EE position error,
    EE actual position, and base pose to a .npz file.

    Expects task_planning nodes to publish the current EE desired position
    on /ee_desired (geometry_msgs/PointStamped, world frame). If that topic
    is absent, the error columns are filled with NaN.

    Run:
        ros2 run arm_controller record_data --ros-args -p mode:=sim \
            -p output_file:=/tmp/robot_data
    Then Ctrl-C to stop and save.
    """

    def __init__(self):
        super().__init__('data_recorder')

        self.declare_parameter('mode', 'sim')
        self.declare_parameter('output_file', '/tmp/robot_data')

        self.mode        = self.get_parameter('mode').get_parameter_value().string_value
        self.output_file = self.get_parameter('output_file').get_parameter_value().string_value

        self._robot      = MobileManipulator(mode=self.mode)
        self._base_pose  = None   # (x, y, theta)
        self._arm_q      = None   # (q1, q2, q3, q4) measured positions
        self._arm_qdot   = None   # (qdot1..4) measured velocities
        self._ee_desired = None   # np.array([x, y, z]) world frame

        # Data buffers — one row per sample
        self._timestamps        = []
        self._joint_positions   = []   # shape (N, 4)
        self._joint_velocities  = []   # shape (N, 4)
        self._ee_errors         = []   # shape (N, 3)
        self._ee_actual         = []   # shape (N, 3) — world frame EE position
        self._base_poses        = []   # shape (N, 3) — (x, y, theta)

        self.create_subscription(JointState,   '/turtlebot/joint_states', self._joint_cb,      10)
        self.create_subscription(Odometry,     '/turtlebot/odom',         self._odom_cb,        10)
        self.create_subscription(PointStamped, '/ee_desired',             self._ee_desired_cb,  10)

        self.create_timer(0.1, self._record_tick)
        self._t0 = self.get_clock().now()

        self.get_logger().info(
            f"DataRecorder started (mode={self.mode}). "
            f"Data will be saved to '{self.output_file}.npz' on shutdown."
        )

    # ── Callbacks ─────────────────────────────────────────────────────────────

    def _joint_cb(self, msg: JointState):
        if self.mode == 'sim':
            if len(msg.position) > 11:
                self._arm_q    = (msg.position[2], msg.position[3],
                                  msg.position[4],  msg.position[11])
                self._arm_qdot = (msg.velocity[2],  msg.velocity[3],
                                  msg.velocity[4],  msg.velocity[11])
        else:
            if len(msg.position) == 4:
                self._arm_q    = tuple(msg.position)
                self._arm_qdot = tuple(msg.velocity)

    def _odom_cb(self, msg: Odometry):
        p, o = msg.pose.pose.position, msg.pose.pose.orientation
        self._base_pose = (p.x, p.y, _warp(_yaw_from_quat(o.x, o.y, o.z, o.w)))

    def _ee_desired_cb(self, msg: PointStamped):
        self._ee_desired = np.array([msg.point.x, msg.point.y, msg.point.z])

    # ── Recording timer (10 Hz) ───────────────────────────────────────────────

    def _record_tick(self):
        if self._base_pose is None or self._arm_q is None or self._arm_qdot is None:
            return

        bx, by, bt     = self._base_pose
        q1, q2, q3, q4 = self._arm_q
        self._robot.update_robot_joint(bx, by, bt, q1, q2, q3, q4)
        ee_actual = np.array(self._robot.forward_kinematics())

        if self._ee_desired is not None:
            ee_error = self._ee_desired - ee_actual
        else:
            ee_error = np.full(3, np.nan)

        t = (self.get_clock().now() - self._t0).nanoseconds * 1e-9

        self._timestamps.append(t)
        self._joint_positions.append(list(self._arm_q))
        self._joint_velocities.append(list(self._arm_qdot))
        self._ee_errors.append(ee_error.tolist())
        self._ee_actual.append(ee_actual.tolist())
        self._base_poses.append(list(self._base_pose))

    # ── Save ──────────────────────────────────────────────────────────────────

    def save_data(self):
        if not self._timestamps:
            self.get_logger().warn("No data recorded — nothing saved.")
            return

        path = self.output_file
        np.savez(
            path,
            time             = np.array(self._timestamps),
            joint_positions  = np.array(self._joint_positions),
            joint_velocities = np.array(self._joint_velocities),
            ee_errors        = np.array(self._ee_errors),
            ee_actual        = np.array(self._ee_actual),
            base_poses       = np.array(self._base_poses),
        )
        self.get_logger().info(
            f"Saved {len(self._timestamps)} samples → '{path}.npz'"
        )


def main(args=None):
    rclpy.init(args=args)
    node = DataRecorderNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.save_data()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()