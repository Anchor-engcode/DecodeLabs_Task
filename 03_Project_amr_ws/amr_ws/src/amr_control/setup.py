"""Setup for amr_control."""
import os
from glob import glob

from setuptools import setup

package_name = "amr_control"


def _files(pattern):
    return [f for f in glob(pattern) if os.path.isfile(f)]


data_files = [
    ("share/ament_index/resource_index/packages",
     ["resource/" + package_name]),
    ("share/" + package_name, ["package.xml"]),
]
for _sub in ("launch", "config", "urdf", "rviz", "worlds", "maps"):
    _fs = _files(os.path.join(_sub, "*"))
    if _fs:
        data_files.append((os.path.join("share", package_name, _sub), _fs))
_fs = _files(os.path.join("models", "dynamic_obstacle", "*"))
if _fs:
    data_files.append(
        (os.path.join("share", package_name, "models", "dynamic_obstacle"),
         _fs))

setup(
    name=package_name,
    version="1.0.0",
    packages=[package_name],
    data_files=data_files,
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="DecodeLabs Trainee",
    maintainer_email="trainee@decodelabs.tech",
    description="Pure-pursuit path follower and LiDAR obstacle monitor with tanh smooth-deceleration and stop logic (PDF requirement 3)",
    license="MIT",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "path_follower = amr_control.path_follower_node:main",
            "obstacle_monitor = amr_control.obstacle_monitor_node:main",
        ],
    },
)
