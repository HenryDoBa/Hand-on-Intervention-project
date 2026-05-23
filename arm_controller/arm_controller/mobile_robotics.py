import numpy as np
from math import cos, sin
from scipy.spatial.transform import Rotation as R

class Manipulator:

    def __init__(self):
        self.q1 = 0.0
        self.q2 = 0.0
        self.q3 = 0.0
        self.q4 = 0.0
    
    def update_robot_joint(self, q1, q2, q3, q4):
        self.q1 = q1
        self.q2 = q2
        self.q3 = q3
        self.q4 = q4

    def getJointPosition(self, index):
        if index == 0:
            return self.q1
        elif index == 1:
            return self.q2
        elif index == 2:
            return self.q3
        elif index == 3:
            return self.q4
        else:
            raise ValueError("Invalid joint index")
    
    def getDOF(self):
        return 4
        
    def getEndEffectorTransform(self):
        A_x_E, A_y_E, A_z_E = self.forward_kinematics()
        T = np.array([[cos(self.q1 + self.q4), sin(self.q1 + self.q4), 0, A_x_E],
                      [-sin(self.q1 + self.q4), cos(self.q1 + self.q4), 0, A_y_E],
                      [0, 0, 1, A_z_E],
                      [0, 0, 0, 1]])
    
        return T
    
    def forward_kinematics(self):
        A_x_E = -0.142 * np.cos(self.q1) * np.sin(self.q2) + 0.1588 * np.cos(self.q1) * np.cos(self.q3) + 0.0697 * np.cos(self.q1)
        A_y_E = 0.142 * np.sin(self.q1) * np.sin(self.q2) - 0.1588 * np.sin(self.q1) * np.cos(self.q3) - 0.0697 * np.sin(self.q1)
        A_z_E = 0.142 * np.cos(self.q2) + 0.1588 * np.sin(self.q3) + 0.108 - 0.0722

        return A_x_E, A_y_E, A_z_E 
    
    def Jacobian(self, link):
        Full_J = np.array([
            [-0.1588 * np.sin(self.q1) * np.cos(self.q3) + 0.142 * np.sin(self.q1) * np.sin(self.q2) - 0.0697 * np.sin(self.q1), -0.142 * np.cos(self.q1) * np.cos(self.q2), -0.1588 * np.cos(self.q1) * np.sin(self.q3), 0],
            [-0.1588 * np.cos(self.q1) * np.cos(self.q3) + 0.142 * np.cos(self.q1) * np.sin(self.q2) - 0.0697 * np.cos(self.q1), 0.142 * np.sin(self.q1) * np.cos(self.q2), 0.1588 * np.sin(self.q1) * np.sin(self.q3), 0],
            [0, -0.142 * np.sin(self.q2), 0.1588 * np.cos(self.q3), 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [1, 0, 0, -1]
        ])
        J = Full_J[:, :link]
        return J
    
    def DLS(self, J, lambda_):
        """
        Damped Least Squares (DLS) method for computing the pseudoinverse of the Jacobian.
        J: Jacobian matrix
        lambda_: Damping factor
        Returns the pseudoinverse of J using DLS.
        """
        m, n = J.shape
        return J.T @ np.linalg.inv(J @ J.T + lambda_**2 * np.eye(m))
    
    # Damped Least-Squares
    def weighted_DLS(self, A, damping, W):
        """
        Function computes the damped least-squares (DLS) solution to the matrix inverse problem.

        Arguments:
        A (Numpy array): matrix to be inverted
        damping (double): damping factor
        weight (Numpy array): weight matrix

        Returns:
        (Numpy array): inversion of the input matrix
        """
        DLS_weighted_matrix = np.linalg.inv(W) @ A.T @ np.linalg.inv(A @ np.linalg.inv(W) @ A.T + damping**2 * np.identity(len(A)))
        return DLS_weighted_matrix  # Implement the formula to compute the DLS of matrix A.

class MobileManipulator:

    def __init__(self, mode='sim'):
        self.robot_x = 0.0
        self.robot_y = 0.0
        self.robot_theta = 0.0
        self.q1 = 0.0
        self.q2 = 0.0
        self.q3 = 0.0
        self.q4 = 0.0
        self.mode = mode
    
    def update_robot_joint(self, robot_x, robot_y, robot_theta, q1, q2, q3, q4):
        self.robot_x = robot_x
        self.robot_y = robot_y
        self.robot_theta = robot_theta
        self.q1 = q1
        self.q2 = q2
        self.q3 = q3
        self.q4 = q4
    
    def getDOF(self):
        return 6
    
    def getJointPosition(self, index):
        if index == 0:
            return self.robot_theta
        elif index == 2:
            return self.q1
        elif index == 3:
            return self.q2
        elif index == 4:
            return self.q3
        elif index == 5:
            return self.q4
        else:
            raise ValueError("Invalid joint index")

    def DH(self, a, alpha, d, theta):
        """
        Compute the Denavit-Hartenberg transformation matrix.
        Args:
            a: Link length
            alpha: Link twist
            d: Link offset
            theta: Joint angle
        Returns:
            A 4x4 transformation matrix
        """
        # 1. Build matrices representing elementary transformations (based on input parameters).
        T_d = np.array([[1, 0, 0, 0], 
                        [0, 1, 0, 0], 
                        [0, 0, 1, d], 
                        [0, 0, 0, 1]]) 
        T_theta = np.array(
            [
                [cos(theta), -sin(theta), 0, 0],
                [sin(theta), cos(theta), 0, 0],
                [0, 0, 1, 0],
                [0, 0, 0, 1],
            ]
        )
        T_a = np.array([[1, 0, 0, a], 
                        [0, 1, 0, 0], 
                        [0, 0, 1, 0], 
                        [0, 0, 0, 1]])
        T_alpha = np.array(
            [
                [1, 0, 0, 0],
                [0, cos(alpha), -sin(alpha), 0],
                [0, sin(alpha), cos(alpha), 0],
                [0, 0, 0, 1],
            ]
        )
        # 2. Multiply matrices in the correct order (result in T).
        T = T_d @ T_theta @ T_a @ T_alpha
        return T
        

    def kinematics(self, robot_x, robot_y, robot_theta, q1, q2, q3, q4):
         
        # Robot base transformation
        T_base = np.array([[cos(robot_theta), -sin(robot_theta), 0, robot_x],
                           [sin(robot_theta), cos(robot_theta), 0, robot_y],
                           [0, 0, 1, 0],
                           [0, 0, 0, 1]])
        
        T = [T_base]
        # Combined transformation from mobile base to arm base
        T.append(T[-1] @ self.DH(0, np.pi/2, 0.198, np.pi/2))
        T.append(T[-1] @ self.DH(0, -np.pi/2, 0.0507, np.pi))

        # Combined transformation from arm base to end-effector
        A_x_E = -0.142 * cos(q1) * sin(q2) + 0.1588 * cos(q1) * cos(q3) + 0.0697 * cos(q1)
        A_y_E = -0.142 * sin(q1) * sin(q2) + 0.1588 * sin(q1) * cos(q3) + 0.0697 * sin(q1)
        A_z_E = -0.142 * cos(q2) - 0.1588 * sin(q3) - 0.108 + 0.0722
        T_base_to_ee = np.array([[cos(q1 + q4), sin(q1 + q4), 0, A_x_E],
                                  [sin(q1 + q4), -cos(q1 + q4), 0, A_y_E],
                                  [0, 0, -1, A_z_E],
                                  [0, 0, 0, 1]])
        T.append(T[-1] @ T_base_to_ee)

        return T
    
    def forward_kinematics(self):
        T = self.kinematics(self.robot_x, self.robot_y, self.robot_theta, self.q1, self.q2, self.q3, self.q4)
        W_x_E = T[-1][0, 3]
        W_y_E = T[-1][1, 3]
        W_z_E = T[-1][2, 3]

        return W_x_E, W_y_E, W_z_E
    
    def Jacobian(self, link):
        T = self.kinematics(self.robot_x, self.robot_y, self.robot_theta, self.q1, self.q2, self.q3, self.q4)

        A_x_E = -0.142 * cos(self.q1) * sin(self.q2) + 0.1588 * cos(self.q1) * cos(self.q3) + 0.0697 * cos(self.q1)
        A_y_E = -0.142 * sin(self.q1) * sin(self.q2) + 0.1588 * sin(self.q1) * cos(self.q3) + 0.0697 * sin(self.q1)
        # Caculate the derivative of the end-effector position w.r.t each joint variable (mobile base + arm joints)
        d_x_q1 = 0.142 * sin(self.q1) * sin(self.q2) - 0.1588 * sin(self.q1) * cos(self.q3) - 0.0697 * sin(self.q1)
        d_y_q1 = -0.142 * cos(self.q1) * sin(self.q2) + 0.1588 * cos(self.q1) * cos(self.q3) + 0.0697 * cos(self.q1)
        d_z_q1 = 0
        d_x_q2 = -0.142 * cos(self.q1) * cos(self.q2)
        d_y_q2 = -0.142 * sin(self.q1) * cos(self.q2)
        d_z_q2 = 0.142 * sin(self.q2)
        d_x_q3 = -0.1588 * cos(self.q1) * sin(self.q3)
        d_y_q3 = -0.1588 * sin(self.q1) * sin(self.q3)
        d_z_q3 = -0.1588 * cos(self.q3)
        # Compute the Jacobian matrix based on the transformations
        # For the mobile base (first 2 columns)

        J_1 = np.array([
            [A_x_E * cos(self.robot_theta) + A_y_E * sin(self.robot_theta) - 0.0507 * sin(self.robot_theta)],
            [A_x_E * sin(self.robot_theta) - A_y_E * cos(self.robot_theta) + 0.0507 * cos(self.robot_theta)],
            [0],
            [0],
            [0],
            [1]
        ]) # Jacobian contribution from the first joint (rotation around z-axis)
        J_2 = np.hstack((np.array([cos(self.robot_theta), sin(self.robot_theta), 0]), np.array([0, 0, 0]))).reshape(6,1) # Jacobian contribution from the second joint (translation along x-axis)
        J_3 = np.array([[d_x_q1 * sin(self.robot_theta) - d_y_q1 * cos(self.robot_theta)],
                        [-d_x_q1 * cos(self.robot_theta) - d_y_q1 * sin(self.robot_theta)],
                        [-d_z_q1],
                        [0],
                        [0],
                        [-1]]) # Jacobian contribution from the first arm joint
        J_4 = np.array([[d_x_q2 * sin(self.robot_theta) - d_y_q2 * cos(self.robot_theta)],
                        [-d_x_q2 * cos(self.robot_theta) - d_y_q2 * sin(self.robot_theta)],
                        [-d_z_q2],
                        [0],
                        [0],
                        [0]]) # Jacobian contribution from the second arm joint
        J_5 = np.array([[d_x_q3 * sin(self.robot_theta) - d_y_q3 * cos(self.robot_theta)],
                        [-d_x_q3 * cos(self.robot_theta) - d_y_q3 * sin(self.robot_theta)],
                        [-d_z_q3],
                        [0],
                        [0],
                        [0]]) # Jacobian contribution from the third arm joint
        J_6 = np.array([[0],
                        [0],
                        [0],
                        [0],
                        [0],
                        [-1]]) # Jacobian contribution from the fourth arm joint
        Full_J = np.hstack((J_1, J_2, J_3, J_4, J_5, J_6))
        J = Full_J[:, :link]
        return J
    
    def getEndEffectorTransform(self):
        T = self.kinematics(self.robot_x, self.robot_y, self.robot_theta, self.q1, self.q2, self.q3, self.q4)
        return T[-1]
    
    def DLS(self, J, lambda_):
        """
        Damped Least Squares (DLS) method for computing the pseudoinverse of the Jacobian.
        J: Jacobian matrix
        lambda_: Damping factor
        Returns the pseudoinverse of J using DLS.
        """
        m, n = J.shape
        return J.T @ np.linalg.inv(J @ J.T + lambda_**2 * np.eye(m))
    
    # Damped Least-Squares
    def weighted_DLS(self, A, damping, W):
        """
        Function computes the damped least-squares (DLS) solution to the matrix inverse problem.

        Arguments:
        A (Numpy array): matrix to be inverted
        damping (double): damping factor
        weight (Numpy array): weight matrix

        Returns:
        (Numpy array): inversion of the input matrix
        """
        DLS_weighted_matrix = np.linalg.inv(W) @ A.T @ np.linalg.inv(A @ np.linalg.inv(W) @ A.T + damping**2 * np.identity(len(A)))
        return DLS_weighted_matrix  # Implement the formula to compute the DLS of matrix A.


class Task:
    '''
        Constructor.

        Arguments:
        name (string): title of the task
        desired (Numpy array): desired sigma (goal)
    '''
    def __init__(self, name, desired):
        self.name = name # task title
        self.sigma_d = desired # desired sigma
        self.a = 0 # Activation value
        self.ff_vel = None
        self.gain_matrix_K = None
        
    '''
        Method updating the task variables (abstract).

        Arguments:
        robot (object of class Manipulator): reference to the manipulator
    '''
    def update(self, robot):
        pass

    ''' 
        Method setting the desired sigma.

        Arguments:
        value(Numpy array): value of the desired sigma (goal)
    '''
    def setDesired(self, value):
        self.sigma_d = value

    '''
        Method returning the desired sigma.
    '''
    def getDesired(self):
        return self.sigma_d

    ''' 
        Method setting the feedforward velocity.

        Arguments:
        value(Numpy array): value of the feedforward velocity vector
    '''
    def setFeedforwardVelocity(self, value):
        self.ff_vel = value
    
    '''
        Method returning the feedforward velocity vector.
    '''
    def getFeedforwardVelocity(self):
        return self.ff_vel
    
    ''' 
        Method setting the gain matrix K.

        Arguments:
        value(Numpy array): value of the gain matrix K
    '''
    def setGainMatrixK(self, value):
        self.gain_matrix_K = value
    
    '''
        Method returning the gain matrix K.
    '''
    def getGainMatrixK(self):
        return self.gain_matrix_K

    '''
        Method returning the task Jacobian.
    '''
    def getJacobian(self):
        return self.J

    '''
        Method returning the task error (tilde sigma).
    '''    
    def getError(self):
        return self.err
    
    '''
        Method checking the active state.
    '''    
    def isActivate(self) -> bool:
        return self.a

'''
    Subclass of Task, representing the end effector position task.
'''
class EndEffectorPosition(Task):
    def __init__(self, name, desired):
        super().__init__(name, desired)
        self.err = np.zeros(desired.shape) # Initialize with proper dimensions
        self.ff_vel = np.zeros(desired.shape).reshape(-1, 1) # Initialize feedforward velocity
        self.gain_matrix_K = np.eye(desired.shape[0]) # Initialize gain matrix K
        self.a = 1 # Initialize activate value of task
        
    def update(self, robot):
        robot_dof = robot.getDOF()
        self.J = robot.Jacobian(robot_dof)[0:3, :]   # Update task Jacobian # 4 for only arm, 6 for mobile base + arm
        self.err = self.getDesired() - robot.getEndEffectorTransform()[0:3, 3].reshape(3,1)# Update task error
        
'''
    Subclass of Task, representing the end effector orientation task.
'''
class EndEffectorOrientation(Task):
    def __init__(self, name, desired):
        super().__init__(name, desired)
        self.err = 0.0 # Initialize with proper dimensions
        self.ff_vel = np.zeros(1) # Initialize feedforward velocity
        self.a = 1 # Initialize activate value of task
        self.gain_matrix_K = np.eye(1) # Initialize gain matrix K

    def update(self, robot):
        robot_dof = robot.getDOF()
        self.J = robot.Jacobian(robot_dof)[5, :].reshape(1, robot_dof) # Update task Jacobian # 4 for only arm, 6 for mobile base + arm
        rotation_matrix_desired = R.from_euler('z', self.getDesired()).as_matrix() # Convert desired orientation from Euler angles to rotation matrix
        w_d, epsilon_d = self.quaternion_from_rotation_matrix(rotation_matrix_desired)
        w, epsilon = self.quaternion_from_rotation_matrix(robot.getEndEffectorTransform()[0:3, 0:3])
        self.err = (w * epsilon_d - w_d * epsilon - np.cross(epsilon, epsilon_d))[-1]# Update task error
        self.err = np.array(self.err).reshape(1, 1) # Reshape error to be a column vector

    # Method to convert rotation matrix to quaternion (scalar-first convention)
    def quaternion_from_rotation_matrix(self, orientation_matrix):
        orientation_matrix = R.from_matrix(orientation_matrix)
        quaternion = orientation_matrix.as_quat(scalar_first=True)
        w = quaternion[0]
        epsilon = quaternion[1:4]

        return w, epsilon

'''
    Subclass of Task, representing the end effector configuration task.
'''
class EndEffectorConfiguration(Task):
    def __init__(self, name, desired):
        super().__init__(name, desired)
        self.err = np.zeros(desired.shape) # Initialize with proper dimensions
        self.ff_vel = np.zeros(desired.shape).reshape(-1, 1) # Initialize feedforward velocity
        self.gain_matrix_K = np.eye(desired.shape[0]) # Initialize gain matrix K
        print(self.gain_matrix_K.shape)
        self.a = 1 # Initialize activate value of task

    def update(self, robot):
        robot_dof = robot.getDOF()
        self.J = np.vstack((robot.Jacobian(robot_dof)[0:3,:], robot.Jacobian(robot_dof)[5, :])).reshape(4, robot_dof)# Update task Jacobian # 4 for only arm, 6 for mobile base + arm
        rotation_matrix_desired = R.from_euler('z', self.getDesired()[-1]).as_matrix() # Convert desired orientation from Euler angles to rotation matrix
        w_d, epsilon_d = self.quaternion_from_rotation_matrix(rotation_matrix_desired) # Desired orientation in quaternion form
        w, epsilon = self.quaternion_from_rotation_matrix(robot.getEndEffectorTransform()[0:3, 0:3]) # Current orientation in quaternion form
        self.err = np.vstack((self.getDesired()[0:3].reshape(3,1) - robot.getEndEffectorTransform()[0:3, 3].reshape(3,1), 
                              (w * epsilon_d - w_d * epsilon - np.cross(epsilon, epsilon_d))[-1]))# Update task error
        self.err = self.err.reshape(4, 1) # Reshape error to be a column vector

    def quaternion_from_rotation_matrix(self, orientation_matrix):
        orientation_matrix = R.from_matrix(orientation_matrix)
        quaternion = orientation_matrix.as_quat(scalar_first=True)
        w = quaternion[0]
        epsilon = quaternion[1:4]

        return w, epsilon

'''
    Subclass of Task, representing the base orientation task.
'''
class BaseOrientation(Task):
    def __init__(self, name, desired):
        super().__init__(name, desired)
        self.err = 0.0 # Initialize with proper dimensions
        self.ff_vel = np.zeros(1) # Initialize feedforward velocity
        self.gain_matrix_K = np.eye(1) # Initialize gain matrix K
        self.a = 1 # Initialize activate value of task

    def update(self, robot):
        self.J = np.hstack((np.array([1, 0, 0]), np.array([0, 0, 0]))).reshape(6,1) # Update task Jacobian
        self.err = self.getDesired() - robot.getJointPosition(0) # Update task error
        self.err = np.array(self.err).reshape(1, 1) # Reshape error to be a column vector


''' 
    Subclass of Task, representing the joint position task.
'''
class JointPosition(Task):
    def __init__(self, name, index, desired):
        super().__init__(name, desired)
        self.err = 0.0 # Initialize with proper dimensions
        self.index = index # Index of the joint for which the task is defined
        self.ff_vel = np.zeros(1) # Initialize feedforward velocity
        self.gain_matrix_K = np.eye(1) # Initialize gain matrix K
        self.a = 1 # Initialize activate value of task
      
    def update(self, robot):
        self.J = np.zeros((1, robot.getDOF())) # Update task Jacobian
        self.J[0, self.index] = 1 # Set the column corresponding to the joint index to 1
        self.err = self.getDesired() - robot.getJointPosition(self.index) # Update task error
        self.err = np.array(self.err).reshape(1, 1) # Reshape error to be a column vector

''' 
    Subclass of Task, representing the joint limit task.
'''
class JointLimit(Task):
    def __init__(self, name, safe_set, index):
        super().__init__(name, safe_set)
        self.err = 0.0 # Initialize with proper dimensions
        self.index = index
        self.ff_vel = np.zeros(1).reshape(1, 1) # Initialize feedforward velocity
        self.gain_matrix_K = np.eye(1) # Initialize gain matrix K
        self.alpha = 0.005
        self.gamma = 0.01
        
    def update(self, robot):
        self.J = np.zeros((1, robot.getDOF())) # Update task Jacobian
        self.J[0, self.index] = 1 # Set the column corresponding to the joint index to 1
        self.err = np.array([[1]])
        joint_pos = robot.getJointPosition(self.index)

        # Task switching logic
        if self.isActivate() == 0 and joint_pos >= (self.getDesired()[1] - self.alpha):
            self.a = -1
        elif self.isActivate() == 0 and joint_pos <= (self.getDesired()[0] + self.alpha):
            self.a = 1
        elif self.isActivate() == -1 and joint_pos <= (self.getDesired()[1] - self.gamma):
            self.a = 0
        elif self.isActivate() == 1 and joint_pos >= (self.getDesired()[0] + self.gamma):
            self.a = 0