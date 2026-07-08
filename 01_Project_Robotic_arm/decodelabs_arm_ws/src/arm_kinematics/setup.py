from setuptools import setup, find_packages

package_name = 'arm_kinematics'

setup(
    name=package_name,
    version='1.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='DecodeLabs',
    maintainer_email='decodelabs.tech@gmail.com',
    description='FK/IK and quintic trajectory generation for the DecodeLabs D6A arm.',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'fk_node = arm_kinematics.forward_kinematics_node:main',
            'ik_node = arm_kinematics.inverse_kinematics_node:main',
            'trajectory_demo = arm_kinematics.trajectory_demo:main',
        ],
    },
)
