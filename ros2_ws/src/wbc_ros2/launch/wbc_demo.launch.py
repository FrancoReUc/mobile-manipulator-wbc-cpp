"""Controller node plus MuJoCo bridge. The launch ends when the bridge exits.

The bridge is run from scripts/ of the repository (WBC_ROOT) with the Python in
WBC_PYTHON, which has MuJoCo, plus the system packages that rclpy needs.
"""

import os
from pathlib import Path

from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, EmitEvent, ExecuteProcess, OpaqueFunction,
                            RegisterEventHandler)
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

SYSTEM_PACKAGES = "/usr/lib/python3/dist-packages"


def _fail(message):
    def raise_error(context):
        raise RuntimeError(message)

    return OpaqueFunction(function=raise_error)


def generate_launch_description():
    missing = [name for name in ("WBC_ROOT", "WBC_PYTHON") if name not in os.environ]
    if missing:
        raise RuntimeError(f"{', '.join(missing)} not set: source scripts/env.sh first")
    root = Path(os.environ["WBC_ROOT"])

    arguments = [
        DeclareLaunchArgument("controller", default_value="qp", choices=["qp", "dls"]),
        DeclareLaunchArgument("scenario", default_value="B", choices=["A", "B", "C", "D"]),
        DeclareLaunchArgument("duration", default_value="0.0",
                              description="simulated seconds, 0 for the scenario default"),
        DeclareLaunchArgument("realtime", default_value="false", choices=["true", "false"]),
        DeclareLaunchArgument("output_prefix", default_value="",
                              description="default outputs/phase4_ros2"),
    ]

    controller = Node(
        package="wbc_ros2",
        executable="wbc_controller_node",
        output="screen",
        parameters=[{
            "urdf_path": str(root / "models" / "mobile_manipulator.urdf"),
            "controller_mode": LaunchConfiguration("controller"),
            "control_rate_hz": 500.0,
            "sync_inputs": True,
        }],
    )

    python_path = os.pathsep.join(filter(None, [os.environ.get("PYTHONPATH"), SYSTEM_PACKAGES]))
    bridge = ExecuteProcess(
        cmd=[os.environ["WBC_PYTHON"], str(root / "scripts" / "mujoco_ros2_bridge.py"),
             "--controller", LaunchConfiguration("controller"),
             "--scenario", LaunchConfiguration("scenario"),
             "--duration", LaunchConfiguration("duration"),
             "--realtime", LaunchConfiguration("realtime"),
             ["--output-prefix=", LaunchConfiguration("output_prefix")]],
        additional_env={"PYTHONPATH": python_path},
        output="screen",
    )

    def on_bridge_exit(event, context):
        actions = [EmitEvent(event=Shutdown(reason="bridge finished"))]
        if event.returncode != 0:
            actions.append(_fail(f"bridge failed with exit code {event.returncode}"))
        return actions

    stop = RegisterEventHandler(OnProcessExit(target_action=bridge, on_exit=on_bridge_exit))
    return LaunchDescription([*arguments, controller, bridge, stop])
