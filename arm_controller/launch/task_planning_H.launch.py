import launch
import launch_ros.actions
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    mode = LaunchConfiguration('mode')
    mode_arg = DeclareLaunchArgument(
        'mode',
        default_value='sim',
        description='Run profile: sim or real',
    )
    return launch.LaunchDescription([
        mode_arg,
        # ArUco marker detector node
        launch_ros.actions.Node(
            package='arm_controller',
            executable='aruco_marker_detector',
            name='aruco_marker_detector',
            output='screen',
            parameters=[
                {'mode': mode}
            ]
        ),
        
        # Task planning H node
        launch_ros.actions.Node(
            package='arm_controller',
            executable='task_planning_H',
            name='task_planning_H',
            output='screen',
            parameters=[
                {'mode': mode}
            ]
        ),
    ])