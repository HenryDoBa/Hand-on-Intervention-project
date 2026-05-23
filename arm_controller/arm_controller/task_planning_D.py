import rclpy
from rclpy.node import Node
import py_trees
import numpy as np
from math import atan2, pi, cos, sin

from std_msgs.msg import Float64MultiArray
from std_srvs.srv import SetBool
from sensor_msgs.msg import JointState
from geometry_msgs.msg import Twist, PoseStamped, PointStamped
from nav_msgs.msg import Odometry, Path
from visualization_msgs.msg import Marker

from .mobile_robotics import MobileManipulator, EndEffectorConfiguration, JointLimit


# ─── Helpers ─────────────────────────────────────────────────────────────────

def _yaw_from_quat(x, y, z, w):
    return atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))

def _yaw_from_rotmat(R):
    return atan2(R[1, 0], R[0, 0])

def _rotmat_from_yaw(yaw):
    return np.array([[cos(yaw), -sin(yaw), 0],
                     [sin(yaw),  cos(yaw), 0],
                     [0,            0,           1]])

def _warp(a):
    while a >  pi: a -= 2 * pi
    while a < -pi: a += 2 * pi
    return a

    
def _transform_to_base_frame(pos, ori, base_pose):
    """Transforms a position and orientation from world_enu/odom to base_footprint frame."""
    bx, by, bt = base_pose
    R = np.array([[np.cos(bt), np.sin(bt), 0],
                  [-np.sin(bt), np.cos(bt), 0],
                  [0,          0,          1]])
    t = np.array([bx, by, 0])
    t_base_frame = R @ (pos - t)
    angle_base_frame = _yaw_from_rotmat(R @ ori)
    return np.array([t_base_frame[0], t_base_frame[1], t_base_frame[2], angle_base_frame])

def _transform_to_world_frame(pos, ori, base_pose):
    """Transforms a position and orientation from base_footprint to world_enu/odom frame."""
    bx, by, bt = base_pose
    R = np.array([[np.cos(bt), -np.sin(bt), 0],
                  [np.sin(bt),  np.cos(bt), 0],
                  [0,           0,          1]])
    t = np.array([bx, by, 0])
    t_world = R @ pos + t
    angle_world = _yaw_from_rotmat(R @ ori)
    return np.array([t_world[0], t_world[1], t_world[2], angle_world])


# ─── Blackboard keys ──────────────────────────────────────────────────────────

BB_ALL_KEYS = (
    "base_pose", "ee_config",
    "goal_pos", "home_pos",
    "pre_home_pos", "ee_desired",
    "home_flag", "pre_home_flag",
)
BB_NODE_WRITE_KEYS = (
    "base_pose", "ee_config",
    "goal_pos", "home_pos",
    "pre_home_pos", "ee_desired",
    "home_flag", "pre_home_flag",
)
BB_NODE_READ_KEYS = (
    "base_pose", "ee_config",
    "goal_pos", "home_pos",
    "pre_home_pos", "ee_desired",
    "home_flag", "pre_home_flag",
)


# ─── Condition nodes ──────────────────────────────────────────────────────────

class IsEENear(py_trees.behaviour.Behaviour):
    """SUCCESS when the end-effector is within `thr` metres of the 3-D target."""

    def __init__(self, name, target_key, thr=0.05):
        super().__init__(name)
        self._key = target_key
        self._thr = thr
        self._bb = self.attach_blackboard_client(name=name)
        self._bb.register_key("ee_config",   access=py_trees.common.Access.READ)
        self._bb.register_key(target_key, access=py_trees.common.Access.READ)
        self._bb.register_key("pre_home_flag", access=py_trees.common.Access.WRITE)
        self._bb.register_key("home_flag", access=py_trees.common.Access.WRITE)

    def update(self):
        ee     = self._bb.ee_config
        target = getattr(self._bb, self._key)
        if ee is None or target is None:
            return py_trees.common.Status.FAILURE
        d = np.linalg.norm(np.asarray(target[:3]) - np.asarray(ee[:3]))
        # print(f"Checking if EE is near {self._key} at {target[:3]} from {ee[:3]} — current distance: {d:.3f} m")
        if self._key == "pre_home_pos" and d < self._thr:
            self._bb.pre_home_flag = True
        if self._key == "home_pos" and d < self._thr:
            self._bb.home_flag = True
        return (py_trees.common.Status.SUCCESS
                if d < self._thr else py_trees.common.Status.FAILURE)


# ─── Action nodes ─────────────────────────────────────────────────────────────

class ArmToTarget(py_trees.behaviour.Behaviour):
    """Writes the desired EE position so the control loop moves the arm."""

    def __init__(self, name, target_key, thr=0.05):
        super().__init__(name)
        self._key = target_key
        self._thr = thr
        self._bb = self.attach_blackboard_client(name=name)
        self._bb.register_key("ee_config",     access=py_trees.common.Access.READ)
        self._bb.register_key(target_key,   access=py_trees.common.Access.READ)
        self._bb.register_key("ee_desired", access=py_trees.common.Access.WRITE)
        self._bb.register_key("pre_home_flag", access=py_trees.common.Access.WRITE)

    def update(self):
        ee     = self._bb.ee_config
        target = getattr(self._bb, self._key)
        if ee is None or target is None:
            return py_trees.common.Status.FAILURE

        self._bb.ee_desired = np.asarray(target)

        d = np.linalg.norm(target[:3] - ee[:3])
        angle_diff = abs(_warp(target[3] - ee[3]))
        # print(f"Moving towards {self._key} at {target[:3]} from {ee[:3]} — current distance: {d:.3f} m, angle diff: {angle_diff:.3f}")
        if d < self._thr and angle_diff < self._thr:
            if self._key == "pre_home_pos":
                self._bb.pre_home_flag = True
            return py_trees.common.Status.SUCCESS
        return py_trees.common.Status.RUNNING


class GoHome(py_trees.behaviour.Behaviour):
    """Sets home_flag once the EE is within 3 cm of home; gates the arm-spin phase."""

    def __init__(self, name):
        super().__init__(name)
        self._bb = self.attach_blackboard_client(name=name)
        self._bb.register_key("home_pos",  access=py_trees.common.Access.READ)
        self._bb.register_key("ee_config",    access=py_trees.common.Access.READ)
        self._bb.register_key("home_flag", access=py_trees.common.Access.WRITE)

    def update(self):
        d = np.linalg.norm(
            np.asarray(self._bb.home_pos[:3]) - np.asarray(self._bb.ee_config[:3])
        )
        if d < 0.05:
            print("Reach Home")
            self._bb.home_flag = True
            return py_trees.common.Status.SUCCESS
        return py_trees.common.Status.RUNNING


# ─── Tree factory ─────────────────────────────────────────────────────────────

def _phase(name, condition, action):
    """Selector: skip action when condition already holds."""
    sel = py_trees.composites.Selector(name, memory=True)
    sel.add_children([condition, action])
    return sel

def _sequence(name, *children):
    seq = py_trees.composites.Sequence(name, memory=True)
    seq.add_children(list(children))
    return seq


def build_tree():
    root = py_trees.composites.Sequence("PickAndPlace", memory=True)
    root.add_children([
        _phase("MoveHome", 
               IsEENear("EENearHome?", "home_pos"),
               _sequence("GoHomeSeq",
                         _phase("GoPreHome",
                                IsEENear("EENearPreHome?", "pre_home_pos"),
                                ArmToTarget("MovePreHome", "pre_home_pos"),
                                ),
                         GoHome("GoHome"),
                         ),
               ),
        _phase("GoPrePick",
               IsEENear("EENearPrePick?",   "goal_pos"),
               ArmToTarget("MovePrePick",   "goal_pos"),
               ),
    ])
    return root


# ─── ROS 2 node ───────────────────────────────────────────────────────────────

class TaskPlannerNode(Node):

    # ── Task positions (metres, world_enu frame) — edit as needed ─────────────
    HOME_POS     = np.array([0.279,   -0.02,  0.376, 0])   # safe arm retract position
    PRE_HOME_POS = np.array([0.0,   -0.25,  0.376, -np.pi/2])   # pre-pick position above the home position
    GOAL_POS     = np.array([0.5,   -0.25,  0.35, 0])   # where the object to pick is located

    def __init__(self):
        super().__init__('task_planner')

        self.declare_parameter('mode', 'sim')
        self.mode = self.get_parameter('mode').get_parameter_value().string_value

        # Publishers
        if self.mode == 'sim':
            self._arm_pub  = self.create_publisher(
                Float64MultiArray,
                '/turtlebot/swiftpro/joint_velocity_controller/command', 10)
        else:
            self._arm_pub  = self.create_publisher(
                Float64MultiArray,
                '/turtlebot/joint_velocity_controller/commands', 10)
        self._base_pub = self.create_publisher(Twist,  '/turtlebot/cmd_vel',            10)
        self._goal_pub = self.create_publisher(Marker, '/goal_position_marker',         10)
        self._home_pub = self.create_publisher(Marker, '/home_position_marker',         10)
        self._path_pub   = self.create_publisher(Path,         '/planned_path_marker', 10)
        self._ee_des_pub = self.create_publisher(PointStamped, '/ee_desired',          10)

        # Subscribers
        self.create_subscription(
            JointState, '/turtlebot/joint_states', self._joint_cb, 10)
        self.create_subscription(
            Odometry, '/turtlebot/odom', self._odom_cb, 10)

        self._base_pose = None   # (x, y, theta)
        self._arm_q     = None   # (q1, q2, q3, q4)

        # Sensor state
        self._base_pose = None  # (x, y, theta)
        self._arm_q     = None  # (q1, q2, q3, q4)

        # Initialize robot
        self._robot = MobileManipulator(mode=self.mode)

        # Initialize world coordinate
        if self.mode == 'sim':
            self.world_coordinate = 'world_enu'
        else:
            self.world_coordinate = 'odom'

        # Phase flags / completion
        self._task_done                = False
        self.home_flag                 = False
        self.pre_home_flag             = False

        self._planned_path = []

        # Task stack — same priority ordering as mobile_arm_pub
        self._tasks = [
            JointLimit("jl1", [-1.57, 1.57], 2),
            JointLimit("jl2", [-1.57, 0.05], 3),
            JointLimit("jl3", [-1.57, 0.05], 4),
            JointLimit("jl4", [-1.57, 1.57], 5),
            EndEffectorConfiguration("ee_config", np.zeros((4, 1))),
        ]

        self._init_blackboard()
        self._tree = build_tree()
        self._tree.setup(timeout=5)

        self.create_timer(0.1, self._tick)
        self.get_logger().info("TaskPlanner ready — waiting for sensor data …")

    # ── Setup ─────────────────────────────────────────────────────────────────

    def _init_blackboard(self):
        py_trees.blackboard.Blackboard.enable_activity_stream()

        _init = py_trees.blackboard.Client(name="init")
        for key in BB_ALL_KEYS:
            _init.register_key(key, access=py_trees.common.Access.WRITE)

        _init.base_pose     = None
        _init.ee_config     = None
        _init.goal_pos      = self.GOAL_POS
        _init.home_pos      = self.HOME_POS
        _init.pre_home_pos  = self.PRE_HOME_POS
        _init.ee_desired    = None
        _init.home_flag     = False
        _init.pre_home_flag = False

        self._bb_rw = py_trees.blackboard.Client(name="node_rw")
        for key in BB_NODE_WRITE_KEYS:
            self._bb_rw.register_key(key, access=py_trees.common.Access.WRITE)

        self._bb_rd = py_trees.blackboard.Client(name="node_rd")
        for key in BB_NODE_READ_KEYS:
            self._bb_rd.register_key(key, access=py_trees.common.Access.READ)

    # ── ROS callbacks ─────────────────────────────────────────────────────────

    def _joint_cb(self, msg):
        # Simulation
        if self.mode == 'sim':
            self._arm_q = (
                msg.position[2],
                msg.position[3],
                msg.position[4],
                msg.position[11],
            )
        # Real robot
        else:
            position = msg.position # msg subscribe both arm and wheel of robot but different timeframe -> Filter to get only arm joints
            if len(position) == 4:
                self._arm_q = (
                    position[0],
                    position[1],
                    position[2],
                    position[3],
                )

    def _odom_cb(self, msg):
        p, ori = msg.pose.pose.position, msg.pose.pose.orientation
        self._base_pose = (
            p.x, p.y,
            _warp(_yaw_from_quat(ori.x, ori.y, ori.z, ori.w)),
        )

    # ── Control loop (10 Hz) ──────────────────────────────────────────────────

    def _tick(self):
        if self._base_pose is None or self._arm_q is None:
            return

        ee_pos, base_pos = self._sync_state()

        self._tree.tick_once()
        self.home_flag               = self._bb_rd.home_flag
        self.pre_home_flag           = self._bb_rd.pre_home_flag

        # self.get_logger().info(f"home_flag: {self.home_flag}, pre_home_flag: {self.pre_home_flag}")
        if not self.home_flag:
            if not self.pre_home_flag:
                self.get_logger().info(f"{self._bb_rd.ee_desired[0:2]}")
                self.get_logger().info(f"{self._base_pose}")
                ee_des_world = _transform_to_world_frame(self._bb_rd.ee_desired[0:3], _rotmat_from_yaw(self._bb_rd.ee_desired[3]), self._base_pose)

                if ee_des_world is None:
                    return
                self._step_task_priority(ee_des_world, ee_pos)
            else:
                self._spin_arm_to_home()
            
            return

        if not self._task_done and self._tree.status == py_trees.common.Status.SUCCESS:
            self._task_done = True
        if self._task_done:
            self._publish_stop()
            return

        ee_des_world = _transform_to_world_frame(self._bb_rd.ee_desired[0:3], _rotmat_from_yaw(self._bb_rd.ee_desired[3]), base_pos)
        self._step_task_priority(ee_des_world, ee_pos)

    # ── Tick helpers ──────────────────────────────────────────────────────────

    def _sync_state(self):
        bx, by, bt     = self._base_pose
        q1, q2, q3, q4 = self._arm_q
        self._robot.update_robot_joint(bx, by, bt, q1, q2, q3, q4)

        ee_pos_world    = self._robot.forward_kinematics()
        ee_orient_world = self._robot.getEndEffectorTransform()[0:3, 0:3].reshape(3,3)
        ee_config_base  = _transform_to_base_frame(ee_pos_world, ee_orient_world, self._base_pose)

        self._bb_rw.base_pose    = self._base_pose
        self._bb_rw.ee_config    = ee_config_base
        self._bb_rw.goal_pos     = _transform_to_base_frame(self.GOAL_POS[0:3], _rotmat_from_yaw(self.GOAL_POS[3]), self._base_pose)

        return ee_pos_world, self._base_pose

    def _spin_arm_to_home(self):
        arm_msg = Float64MultiArray()
        arm_msg.data = [-0.2, 0.0, 0.0, 0.0]
        self._arm_pub.publish(arm_msg)
        self._publish_home_position(_transform_to_world_frame(self._bb_rd.home_pos[0:3], _rotmat_from_yaw(self._bb_rd.home_pos[3]), self._base_pose)[0:3])

    def _publish_stop(self):
        self._bb_rw.ee_desired = None

        arm_msg = Float64MultiArray()
        arm_msg.data = [0.0, 0.0, 0.0, 0.0]
        self._arm_pub.publish(arm_msg)

        twist = Twist()
        twist.linear.x  = 0.0
        twist.angular.z = 0.0
        self._base_pub.publish(twist)

        self._publish_home_position(_transform_to_world_frame(self._bb_rd.home_pos[0:3], _rotmat_from_yaw(self._bb_rd.home_pos[3]), self._base_pose)[0:3])
        self._publish_goal(_transform_to_world_frame(self._bb_rd.goal_pos[0:3], _rotmat_from_yaw(self._bb_rd.goal_pos[3]), self._base_pose)[0:3])
        self._publish_path(self._planned_path)

    def _step_task_priority(self, ee_des, ee_pos):
        self._tasks[4].setDesired(ee_des.reshape(4, 1))
        q_dot = self._task_priority().flatten()
        s = np.max(np.abs(q_dot) / 0.3)
        if s > 1.0:
            q_dot /= s

        arm_msg = Float64MultiArray()
        arm_msg.data = q_dot[2:].tolist()
        self._arm_pub.publish(arm_msg)

        twist = Twist()
        twist.linear.x  = float(q_dot[1])  # base x-velocity from null-space projection
        twist.angular.z = float(q_dot[0])  # base angular velocity from null-space projection
        self._base_pub.publish(twist)

        self._planned_path.append(ee_pos)
        self._publish_goal(ee_des[0:3])
        self._publish_home_position(_transform_to_world_frame(self._bb_rd.home_pos[0:3], _rotmat_from_yaw(self._bb_rd.home_pos[3]), self._base_pose)[0:3])
        self._publish_path(self._planned_path)
        self._publish_ee_desired(ee_des[0:3])

    def _publish_ee_desired(self, pos):
        msg = PointStamped()
        msg.header.frame_id = self.world_coordinate
        msg.header.stamp    = self.get_clock().now().to_msg()
        msg.point.x = float(pos[0])
        msg.point.y = float(pos[1])
        msg.point.z = float(pos[2])
        self._ee_des_pub.publish(msg)

    # ── Task-priority solver ──────────────────────────────────────────────────

    def _task_priority(self):
        P    = np.eye(self._robot.getDOF())
        qdot = np.zeros((self._robot.getDOF(), 1))
        ee_des_world = _transform_to_world_frame(self._bb_rd.ee_desired[0:3], _rotmat_from_yaw(self._bb_rd.ee_desired[3]), self._base_pose)
        dist_base = np.linalg.norm(ee_des_world[0:2] - self._bb_rd.base_pose[0:2])

        if dist_base < 0.4:
            W    = np.diag([50.0, 50.0, 0.1, 0.1, 0.1, 0.1])   # task weighting matrix — higher weight means more likely to be satisfied when conflicts arise
        else: 
            W    = np.diag([0.1, 0.1, 50.0, 50.0, 50.0, 50.0])   # task weighting matrix — higher weight means more likely to be satisfied when conflicts arise
        lam  = 0.01

        for t in self._tasks:
            t.update(self._robot)
            if t.isActivate() == 0:
                continue
            dof  = self._robot.getDOF()
            J    = np.pad(t.getJacobian(),
                          ((0, 0), (0, dof - t.getJacobian().shape[1])))
            Jbar = J @ P
            xdot = t.getFeedforwardVelocity() + t.getGainMatrixK() @ t.getError()
            qdot = qdot + self._robot.weighted_DLS(Jbar, lam, W) @ (
                t.a * xdot - J @ qdot)
            P    = P - np.linalg.pinv(Jbar) @ Jbar

        return qdot

    # ── Visualization ─────────────────────────────────────────────────────────

    def _publish_sphere(self, publisher, ns, pos, rgb, marker_id=0):
        m = Marker()
        m.header.frame_id    = self.world_coordinate
        m.header.stamp       = self.get_clock().now().to_msg()
        m.ns, m.id           = ns, marker_id
        m.type               = Marker.SPHERE
        m.action             = Marker.ADD
        m.pose.position.x    = float(pos[0])
        m.pose.position.y    = float(pos[1])
        m.pose.position.z    = float(pos[2])
        m.pose.orientation.w = 1.0
        m.scale.x = m.scale.y = m.scale.z = 0.05
        m.color.a = 1.0
        m.color.r, m.color.g, m.color.b = rgb
        publisher.publish(m)

    def _publish_goal(self, pos):
        self._publish_sphere(self._goal_pub, "goal", pos, (0.0, 1.0, 0.0))

    def _publish_home_position(self, pos):
        self._publish_sphere(self._home_pub, "home", pos, (1.0, 0.0, 0.0))

    def _publish_path(self, path):
        p = Path()
        p.header.frame_id = self.world_coordinate
        p.header.stamp    = self.get_clock().now().to_msg()
        p.poses = []
        for pos in path:
            pose = PoseStamped()
            pose.header.frame_id = self.world_coordinate
            pose.header.stamp    = self.get_clock().now().to_msg()
            pose.pose.position.x = float(pos[0])
            pose.pose.position.y = float(pos[1])
            pose.pose.position.z = float(pos[2])
            pose.pose.orientation.w = 1.0
            p.poses.append(pose)
        self._path_pub.publish(p)


# ─── Entry point ──────────────────────────────────────────────────────────────

def main(args=None):
    rclpy.init(args=args)
    node = TaskPlannerNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
