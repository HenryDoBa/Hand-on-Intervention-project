from setuptools import find_packages, setup

package_name = 'arm_controller'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', ['launch/task_planning_H.launch.py']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='giang',
    maintainer_email='giang.nht108201@gmail.com',
    description='TODO: Package description',
    license='Apache-2.0',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'arm_pub = arm_controller.arm_pub:main',
            'mobile_arm_pub = arm_controller.mobile_arm_pub:main',
            'task_planning_D = arm_controller.task_planning_D:main',
            'task_planning_E = arm_controller.task_planning_E:main',
            'task_planning_F = arm_controller.task_planning_F:main', 
            'task_planning_G = arm_controller.task_planning_G:main',
            'task_planning_H = arm_controller.task_planning_H:main',
            'aruco_marker_detector = arm_controller.aruco_marker_detector:main',
            'record_data = arm_controller.record_data:main',
        ],
    },
)
