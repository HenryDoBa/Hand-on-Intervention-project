import rclpy
from rclpy.node import Node
import py_trees
import numpy as np
from math import atan2, pi

from std_msgs.msg import Float64MultiArray
from control_msgs.msg import DynamicInterfaceGroupValues, InterfaceValue
from std_srvs.srv import SetBool
from sensor_msgs.msg import JointState
from geometry_msgs.msg import Twist, PoseStamped, PointStamped
from nav_msgs.msg import Odometry, Path
from visualization_msgs.msg import Marker

from .mobile_robotics import MobileManipulator, EndEffectorPosition, JointLimit


# ─── Helpers ─────────────────────────────────────────────────────────────────

def _yaw_from_quat(x, y, z, w):
    return atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))

def _warp(a):
    while a >  pi: a -= 2 * pi
    while a < -pi: a += 2 * pi
    return a

    
def _transform_to_base_frame(pos, base_pose):
    """Transforms a position from world_enu/odom to base_footprint frame."""
    bx, by, bt = base_pose
    R = np.array([[np.cos(bt), np.sin(bt), 0],
                  [-np.sin(bt), np.cos(bt), 0],
                  [0,          0,          1]])
    t = np.array([bx, by, 0])
    t_base_frame = R @ (pos - t)
    return np.array([t_base_frame[0], t_base_frame[1], t_base_frame[2]])

def _transform_to_world_frame(pos, base_pose):
    """Transforms a position from base_footprint to world_enu/odom frame."""
    bx, by, bt = base_pose
    R = np.array([[np.cos(bt), -np.sin(bt), 0],
                  [np.sin(bt),  np.cos(bt), 0],
                  [0,           0,          1]])
    t = np.array([bx, by, 0])
    t_world = R @ pos + t
    return np.array([t_world[0], t_world[1], t_world[2]])


# ─── Blackboard keys ──────────────────────────────────────────────────────────

BB_ALL_KEYS = (
    "base_pose", "ee_pos",
    "goal_pick", "goal_pre_pick", "home_pos",
    "pre_home_pos", "ee_desired",
    "home_flag", "pre_home_flag",
    "gripper_state", "goal_pre_place", "pre_place_platform",
    "pre_place_platform_flag", "place_platform_pos",
    "place_vicinity", "pre_place_position", "place_position",
    "pick_object_flag",
)
BB_NODE_WRITE_KEYS = (
    "base_pose", "ee_pos",
    "goal_pick", "goal_pre_pick", "home_pos",
    "pre_home_pos", "ee_desired",
    "home_flag", "pre_home_flag",
    "gripper_state", "goal_pre_place", "pre_place_platform",
    "pre_place_platform_flag", "place_platform_pos",
    "place_vicinity", "pre_place_position", "place_position",
    "pick_object_flag",
)
BB_NODE_READ_KEYS = (
    "base_pose", "ee_pos",
    "goal_pick", "goal_pre_pick", "home_pos",
    "pre_home_pos", "ee_desired",
    "home_flag", "pre_home_flag",
    "gripper_state", "goal_pre_place", "pre_place_platform",
    "pre_place_platform_flag", "place_platform_pos",
    "place_vicinity", "pre_place_position", "place_position",
    "pick_object_flag",
)


# ─── Condition nodes ──────────────────────────────────────────────────────────

class IsEENear(py_trees.behaviour.Behaviour):
    """SUCCESS when the end-effector is within `thr` metres of the 3-D target."""

    def __init__(self, name, target_key, thr=0.05):
        super().__init__(name)
        self._key = target_key
        self._thr = thr
        self._bb = self.attach_blackboard_client(name=name)
        self._bb.register_key("ee_pos",   access=py_trees.common.Access.READ)
        self._bb.register_key(target_key, access=py_trees.common.Access.READ)
        self._bb.register_key("pre_home_flag", access=py_trees.common.Access.WRITE)
        self._bb.register_key("home_flag", access=py_trees.common.Access.WRITE)

    def update(self):
        ee     = self._bb.ee_pos
        target = getattr(self._bb, self._key)
        if ee is None or target is None:
            return py_trees.common.Status.FAILURE
        d = np.linalg.norm(np.asarray(target[:3]) - np.asarray(ee[:3]))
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
        self._bb.register_key("ee_pos",     access=py_trees.common.Access.READ)
        self._bb.register_key(target_key,   access=py_trees.common.Access.READ)
        self._bb.register_key("ee_desired", access=py_trees.common.Access.WRITE)
        self._bb.register_key("pre_home_flag", access=py_trees.common.Access.WRITE)

    def update(self):
        ee     = self._bb.ee_pos
        target = getattr(self._bb, self._key)
        if ee is None or target is None:
            return py_trees.common.Status.FAILURE

        self._bb.ee_desired = np.asarray(target)

        d = np.linalg.norm(target[:3] - ee[:3])
        if d < self._thr:
            if self._key == "pre_home_pos":
                self._bb.pre_home_flag = True
            return py_trees.common.Status.SUCCESS
        return py_trees.common.Status.RUNNING

class GoPlatformPrePlace(py_trees.behaviour.Behaviour):
    """Drives pre_place_platform_flag = (not arrived); used to trigger the arm-spin phase."""

    def __init__(self, name):
        super().__init__(name)
        self._bb = self.attach_blackboard_client(name=name)
        self._bb.register_key("pre_place_platform",      access=py_trees.common.Access.READ)
        self._bb.register_key("ee_pos",                  access=py_trees.common.Access.READ)
        self._bb.register_key("pre_place_platform_flag", access=py_trees.common.Access.WRITE)

    def update(self):
        d = np.linalg.norm(
            np.asarray(self._bb.pre_place_platform[:3])
            - np.asarray(self._bb.ee_pos[:3])
        )
        arrived = d < 0.05
        self._bb.pre_place_platform_flag = not arrived
        return (py_trees.common.Status.SUCCESS if arrived
                else py_trees.common.Status.RUNNING)
    
class SetGripper(py_trees.behaviour.Behaviour):
    """Writes the desired EE position so the control loop moves the arm."""

    def __init__(self, name, state):
        super().__init__(name)
        self.state = state
        self._bb = self.attach_blackboard_client(name=name)
        self._bb.register_key("gripper_state", access=py_trees.common.Access.WRITE)
        self._bb.register_key("pick_object_flag", access=py_trees.common.Access.WRITE)

    def update(self):
        self._bb.gripper_state = self.state
        self._bb.pick_object_flag = True
        return py_trees.common.Status.SUCCESS


class GoHome(py_trees.behaviour.Behaviour):
    """Sets home_flag once the EE is within 3 cm of home; gates the arm-spin phase."""

    def __init__(self, name):
        super().__init__(name)
        self._bb = self.attach_blackboard_client(name=name)
        self._bb.register_key("home_pos",  access=py_trees.common.Access.READ)
        self._bb.register_key("ee_pos",    access=py_trees.common.Access.READ)
        self._bb.register_key("home_flag", access=py_trees.common.Access.WRITE)

    def update(self):
        d = np.linalg.norm(
            np.asarray(self._bb.home_pos[:3]) - np.asarray(self._bb.ee_pos[:3])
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
        _sequence("PickObject",
                _phase("GoPrePick",
                        IsEENear("EENearPrePick?",   "goal_pre_pick"),
                        ArmToTarget("MovePrePick",   "goal_pre_pick"),
                        ),
                _phase("GoPick",
                       IsEENear("EENearPick?",   "goal_pick"),
                       ArmToTarget("MovePick",   "goal_pick"),
                       ),
                SetGripper("TurnOnGripper", True),
                _phase("GoPrePickBack",
                       IsEENear("EENearPrePickBack?",   "goal_pre_pick"),
                       ArmToTarget("MovePrePickBack",   "goal_pre_pick"),
                       ),
                _phase("TurnToPlatformoffset",
                       IsEENear("EENearPlatformOffset?", "goal_pre_place"),
                       ArmToTarget("MovePlatformOffset", "goal_pre_place")),
                GoPlatformPrePlace("GoPlatformPrePlace"),
                ),
        _sequence("PlaceObject",
                  _phase("GoPlaceVicinity",
                         IsEENear("EENearPlaceVicinity?", "place_vicinity"),
                         ArmToTarget("MovePlaceVicinity", "place_vicinity")),
                  _phase("GoPrePlacePosition",
                         IsEENear("EENearPrePlacePosition?", "pre_place_position"),
                         ArmToTarget("MovePrePlacePosition", "pre_place_position")),
                  _phase("GoPlacePosition",
                         IsEENear("EENearPlacePosition?", "place_position"),
                         ArmToTarget("MovePlacePosition", "place_position")),
                  SetGripper("TurnOffGripper", False),
                  _phase("GoPrePlaceBack",
                           IsEENear("EENearPrePlaceBack?", "pre_place_position"),
                           ArmToTarget("MovePrePlaceBack", "pre_place_position")),)
        
    ])
    return root


# ─── ROS 2 node ───────────────────────────────────────────────────────────────

class TaskPlannerNode(Node):

    # ── Task positions (metres, world_enu frame) — edit as needed ─────────────
    HOME_POS     = np.array([0.279,   -0.02,  0.376]) # home position
    PRE_HOME_POS = np.array([0.0,   -0.25,  0.376])   # pre-home position
    GOAL_PRE_PICK = np.array([0.279,   -0.05,  0.3])   # Pre-pick position
    PRE_PLACE_POS      = np.array([ 0.17,  -0.16,  0.38 ])  # pre-place (above platform)
    PRE_PLACE_PLATFORM = np.array([-0.217, -0.01,  0.376])  # above placement spot, arm-spin start pose
    PLACE_PLATFORM_POS = np.array([-0.167, -0.12,  0.34 ])  # platform place target
    PLACE_VICINITY     = np.array([2.0, -0.5,  0.376])  # place location (3 cm above to avoid collision)
    PRE_PLACE_POSITION = np.array([0.0, -0.25,  0.376])  # above placement spot, arm-spin start pose
    PLACE_POSITION     =    np.array([0.0, -0.25,  0.11])  # place location

    def __init__(self):
        super().__init__('task_planner')

        self.declare_parameter('mode', 'sim')
        self.mode = self.get_parameter('mode').get_parameter_value().string_value

        if self.mode == 'sim':
            self.PLACE_POSITION = np.array([0.0, -0.25,  0.11])
        else:
            self.PLACE_POSITION = np.array([0.0, -0.25,  0.103])

        # Publishers
        if self.mode == 'sim':
            self._arm_pub  = self.create_publisher(
                Float64MultiArray,
                '/turtlebot/swiftpro/joint_velocity_controller/command', 10)
        else:
            self._arm_pub  = self.create_publisher(
                Float64MultiArray,
                '/turtlebot/joint_velocity_controller/commands', 10)
            
        self._base_pub     = self.create_publisher(Twist,        '/turtlebot/cmd_vel',       10)
        self._goal_pub     = self.create_publisher(Marker,       '/goal_position_marker',    10)
        self._home_pub     = self.create_publisher(Marker,       '/home_position_marker',    10)
        self._path_pub     = self.create_publisher(Path,         '/planned_path_marker',     10)
        self._ee_des_pub   = self.create_publisher(PointStamped, '/ee_desired',              10)

        # Subscribers
        self.create_subscription(
            JointState, '/turtlebot/joint_states', self._joint_cb, 10)
        self.create_subscription(
            Odometry, '/turtlebot/odom', self._odom_cb, 10)
        self.create_subscription(
            PoseStamped, '/aruco_markers/pose', self._marker_pose_cb, 10)
        
        # Topic gripper
        if self.mode == 'sim':
            self.gripper_client = self.create_client(SetBool, '/turtlebot/swiftpro/vacuum_gripper/set_pump')
        else:
            self.gripper_publisher = self.create_publisher(DynamicInterfaceGroupValues, '/turtlebot/gpio_controller/commands', 10)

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

        # Initialize aruco pose
        self.aruco_pose = None
        self.history_aruco_pose = None
        self.distance_aruco_threshold = 0.38
        self.flag_aruco_close = False

        # Task stack — same priority ordering as mobile_arm_pub
        self._tasks = [
            JointLimit("jl1", [-1.57, 1.57], 2),
            JointLimit("jl2", [-1.57, 0.05], 3),
            JointLimit("jl3", [-1.57, 0.05], 4),
            JointLimit("jl4", [-1.57, 1.57], 5),
            EndEffectorPosition("ee_pos", np.zeros((3, 1))),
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

        _init.base_pose                = None
        _init.ee_pos                   = None
        _init.goal_pick                = None
        _init.goal_pre_pick            = None
        _init.home_pos                 = self.HOME_POS
        _init.pre_home_pos             = self.PRE_HOME_POS
        _init.ee_desired               = None
        _init.home_flag                = False
        _init.pre_home_flag            = False
        _init.gripper_state            = False
        _init.goal_pre_place           = self.PRE_PLACE_POS
        _init.pre_place_platform       = self.PRE_PLACE_PLATFORM
        _init.pre_place_platform_flag  = False
        _init.place_platform_pos       = self.PLACE_PLATFORM_POS
        _init.place_vicinity           = self.PLACE_VICINITY
        _init.pre_place_position       = self.PRE_PLACE_POSITION
        _init.place_position           = self.PLACE_POSITION
        _init.pick_object_flag         = False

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
    
    def _marker_pose_cb(self, msg):
        # Update the pre-place platform position based on the detected marker pose
        self.aruco_pose = np.array([msg.pose.position.x, msg.pose.position.y, msg.pose.position.z])
        self.get_logger().info(f"Dist to Aruco: {np.linalg.norm(self.aruco_pose[0:2])}")
        if np.linalg.norm(self.aruco_pose[0:2]) < self.distance_aruco_threshold:
            self.flag_aruco_close = True
            self.history_aruco_pose = _transform_to_world_frame(self.aruco_pose, self._base_pose)


    # ── Control loop (10 Hz) ──────────────────────────────────────────────────

    def _tick(self):
        if self._base_pose is None or self._arm_q is None:
            return
        
        if self.aruco_pose is None:
            return

        ee_pos, base_pos = self._sync_state()

        self._tree.tick_once()
        self.home_flag               = self._bb_rd.home_flag
        self.pre_home_flag           = self._bb_rd.pre_home_flag
        self.pre_place_platform_flag = self._bb_rd.pre_place_platform_flag

        # self.get_logger().info(f"home_flag: {self.home_flag}, pre_home_flag: {self.pre_home_flag}")
        if not self.home_flag:
            if not self.pre_home_flag:
                ee_des_world = _transform_to_world_frame(self._bb_rd.ee_desired[0:3], self._base_pose)

                if ee_des_world is None:
                    return
                self._step_task_priority(ee_des_world, ee_pos)
            else:
                self._spin_arm_to_home()
            
            return
        
        if self.pre_place_platform_flag:
            self._spin_arm_to_pre_place()
            self._planned_path.append(ee_pos)
            return
        
        self._call_gripper(self._bb_rd.gripper_state)

        if not self._task_done and self._tree.status == py_trees.common.Status.SUCCESS:
            self._task_done = True
        if self._task_done:
            self._publish_stop()
            return

        ee_des_world = _transform_to_world_frame(self._bb_rd.ee_desired, base_pos)
        self._step_task_priority(ee_des_world, ee_pos)

    # ── Tick helpers ──────────────────────────────────────────────────────────

    def _sync_state(self):
        bx, by, bt     = self._base_pose
        q1, q2, q3, q4 = self._arm_q
        self._robot.update_robot_joint(bx, by, bt, q1, q2, q3, q4)

        ee_pos_world    = self._robot.forward_kinematics()

        self._bb_rw.base_pose         = self._base_pose
        self._bb_rw.ee_pos            = _transform_to_base_frame(ee_pos_world, self._base_pose)

        # Switch between sim and real
        if self.mode == 'sim':
            if self._bb_rd.pick_object_flag is False:
                self._bb_rw.goal_pre_pick     = np.array([self.aruco_pose[0] - 0.21, self.aruco_pose[1] - 0.012, self.aruco_pose[2] + 0.22])
            else:
                self._bb_rw.goal_pre_pick = self.GOAL_PRE_PICK
            self._bb_rw.goal_pick         = np.array([self.aruco_pose[0] - 0.023, self.aruco_pose[1] - 0.023, self.aruco_pose[2] + 0.0353])
        else:
            if self.flag_aruco_close == True:
                self.aruco_pose = _transform_to_base_frame(self.history_aruco_pose, self._base_pose)
                # self.get_logger().info(f"{self.aruco_pose}")
            if self._bb_rd.pick_object_flag is False:
                self._bb_rw.goal_pre_pick     = np.array([self.aruco_pose[0] - 0.13, self.aruco_pose[1] - 0.012, self.aruco_pose[2] + 0.22])
            else:
                self._bb_rw.goal_pre_pick = self.GOAL_PRE_PICK
            self._bb_rw.goal_pick         = np.array([self.aruco_pose[0] + 0.065, self.aruco_pose[1] - 0.016, self.aruco_pose[2] + 0.039])

        self._bb_rw.place_vicinity    = _transform_to_base_frame(self.PLACE_VICINITY, self._base_pose)

        return ee_pos_world, self._base_pose

    def _spin_arm_to_home(self):
        arm_msg = Float64MultiArray()
        arm_msg.data = [-0.2, 0.0, 0.0, 0.0]
        self._arm_pub.publish(arm_msg)
        self._publish_home_position(_transform_to_world_frame(self._bb_rd.home_pos, self._base_pose))
    
    def _spin_arm_to_pre_place(self):
        arm_msg = Float64MultiArray()
        arm_msg.data = [0.2, 0.0, 0.0, 0.0]
        self._arm_pub.publish(arm_msg)
    
    def _call_gripper(self, state):
        if self.mode == 'sim':
            req = SetBool.Request()
            req.data = bool(state)
            self.gripper_client.call_async(req)
        else:
            msg_cmd = DynamicInterfaceGroupValues()
            msg_cmd.interface_groups = ['swiftpro/pump']
            
            interface_val = InterfaceValue()
            interface_val.interface_names = ['pump']
            interface_val.values = [1.0 if state else 0.0] 
            
            msg_cmd.interface_values = [interface_val]
            self.gripper_publisher.publish(msg_cmd)

    def _publish_stop(self):
        self._bb_rw.ee_desired = None

        arm_msg = Float64MultiArray()
        arm_msg.data = [0.0, 0.0, 0.0, 0.0]
        self._arm_pub.publish(arm_msg)

        twist = Twist()
        twist.linear.x  = 0.0
        twist.angular.z = 0.0
        self._base_pub.publish(twist)

        self._publish_home_position(_transform_to_world_frame(self._bb_rd.home_pos, self._base_pose))
        self._publish_goal(_transform_to_world_frame(self._bb_rd.goal_pick, self._base_pose))
        self._publish_path(self._planned_path)

    def _step_task_priority(self, ee_des, ee_pos):
        self._tasks[4].setDesired(ee_des.reshape(3, 1))
        q_dot = self._task_priority().flatten()
        s = np.max(np.abs(q_dot) / 0.2)
        if s > 1.0:
            q_dot /= s

        arm_msg = Float64MultiArray()
        arm_msg.data = q_dot[2:].tolist()
        self._arm_pub.publish(arm_msg)

        twist = Twist()
        if self.mode == 'sim':
            twist.linear.x  = float(q_dot[1])  # base x-velocity from null-space projection
            twist.angular.z = float(q_dot[0])  # base angular velocity from null-space projection
        else:
            twist.linear.x  = float(q_dot[1] + np.sign(q_dot[1]) * 0.01)  # base x-velocity from null-space projection
            twist.angular.z = float(q_dot[0] + np.sign(q_dot[0]) * 0.17)  # base angular velocity from null-space projection
        self._base_pub.publish(twist)

        self._planned_path.append(ee_pos)
        self._publish_goal(ee_des[0:3])
        self._publish_home_position(_transform_to_world_frame(self._bb_rd.home_pos, self._base_pose))
        self._publish_path(self._planned_path)
        self._publish_ee_desired(ee_des[0:3])

    # ── Task-priority solver ──────────────────────────────────────────────────

    def _task_priority(self):
        P    = np.eye(self._robot.getDOF())
        qdot = np.zeros((self._robot.getDOF(), 1))
        ee_des_world = _transform_to_world_frame(self._bb_rd.ee_desired, self._base_pose)
        dist_base = np.linalg.norm(ee_des_world[0:2] - self._bb_rd.base_pose[0:2])
        if dist_base < 0.35:
            W    = np.diag([70.0, 70.0, 0.1, 0.1, 0.1, 0.1])   # task weighting matrix — higher weight means more likely to be satisfied when conflicts arise
        else: 
            W    = np.diag([0.1, 0.1, 70.0, 70.0, 70.0, 70.0])   # task weighting matrix — higher weight means more likely to be satisfied when conflicts arise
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

    def _publish_ee_desired(self, pos):
        msg = PointStamped()
        msg.header.frame_id = self.world_coordinate
        msg.header.stamp    = self.get_clock().now().to_msg()
        msg.point.x = float(pos[0])
        msg.point.y = float(pos[1])
        msg.point.z = float(pos[2])
        self._ee_des_pub.publish(msg)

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
    