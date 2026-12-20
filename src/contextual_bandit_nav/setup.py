cat << 'EOF' > ~/ros2_ws/src/contextual_bandit_nav/setup.py
from setuptools import find_packages, setup

package_name = 'contextual_bandit_nav'

setup(
    name=package_name,
    version='0.0.1',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='likhith',
    maintainer_email='likhith@todo.todo',
    description='Contextual Bandit Navigation using ROS 2 and Gazebo',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'bandit_node = contextual_bandit_nav.bandit_node:main',
        ],
    },
)
EOF