#!/usr/bin/env python3
"""MuJoCo plant for wbc_controller_node, in lockstep over ROS 2 topics.

Each control step publishes the target, the obstacles and the joint state,
waits for the torque command and diagnostics of that state, then advances
physics. Scenarios, physics loop and metrics are those of scripts/wbc_sim.py.

Needs MuJoCo and rclpy in one interpreter (see README.md).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.utilities import remove_ros_args
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray
from tf2_msgs.msg import TFMessage
from visualization_msgs.msg import Marker, MarkerArray

import wbc_sim as sim
from wbc_bridge import DOF, ROOT, ControlResult

# Stamps are simulation time plus this offset, since stamp 0 means "latest".
STAMP_OFFSET_NS = 1_000_000_000
STARTUP_TIMEOUT = 30.0
SETTLE_TIME = 0.5


class BridgeError(RuntimeError):
    """The controller node is missing or stopped answering."""


class RosController(Node):
    """The remote controller, with the compute() method wbc_sim.simulate expects."""

    def __init__(self, timeout: float, realtime: bool):
        super().__init__("mujoco_bridge")
        self.timeout = timeout
        self.realtime = realtime
        self.step = 0
        self.timeouts = 0
        self.loop_start = 0.0
        self.published = {"/joint_states": 0, "/wbc/target_pose": 0, "/wbc/obstacles": 0}
        self.received = {"/wbc/torque_cmd": 0, "/wbc/diagnostics": 0, "/wbc/markers": 0,
                         "/tf": 0}
        self.torque = None
        self.diagnostics = None

        self.joint_pub = self.create_publisher(JointState, "/joint_states", 10)
        self.target_pub = self.create_publisher(PoseStamped, "/wbc/target_pose", 10)
        self.obstacle_pub = self.create_publisher(MarkerArray, "/wbc/obstacles", 10)
        self.create_subscription(Float64MultiArray, "/wbc/torque_cmd", self._on_torque, 10)
        self.create_subscription(
            Float64MultiArray, "/wbc/diagnostics", self._on_diagnostics, 10)
        self.create_subscription(
            MarkerArray, "/wbc/markers", lambda _: self._count("/wbc/markers"), 100)
        self.create_subscription(TFMessage, "/tf", lambda _: self._count("/tf"), 100)

        self.executor_ = SingleThreadedExecutor()
        self.executor_.add_node(self)

    def _count(self, topic):
        self.received[topic] += 1

    def _on_torque(self, msg):
        self._count("/wbc/torque_cmd")
        self.torque = np.array(msg.data)

    def _on_diagnostics(self, msg):
        self._count("/wbc/diagnostics")
        self.diagnostics = np.array(msg.data)

    def spin_once(self) -> None:
        # The timeout must not change between calls: rclpy would then rebuild
        # its ready list and starve the subscriptions at the end of it.
        self.executor_.spin_once(timeout_sec=0.01)

    def spin(self, seconds: float) -> None:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.spin_once()

    def connect(self) -> None:
        """Waits until exactly one controller node is connected."""
        outputs = ("/wbc/torque_cmd", "/wbc/diagnostics")
        inputs = (self.joint_pub, self.target_pub, self.obstacle_pub)
        deadline = time.monotonic() + STARTUP_TIMEOUT
        while not (all(self.count_publishers(t) for t in outputs)
                   and all(p.get_subscription_count() for p in inputs)):
            if time.monotonic() > deadline:
                raise BridgeError(f"no controller node after {STARTUP_TIMEOUT:.0f} s")
            self.spin(0.05)
        self.spin(SETTLE_TIME)  # let the node finish matching our endpoints
        if any(self.count_publishers(t) != 1 for t in outputs):
            raise BridgeError("more than one controller node is running")

    def compute(self, q, dq, target_pos, target_quat_wxyz, target_twist, target_acc,
                obstacles) -> ControlResult:
        # The twist and acceleration are not sent: the node estimates them.
        stamp_ns = STAMP_OFFSET_NS + round(self.step * sim.CONTROL_DT * 1e9)
        if self.step == 0:
            self.loop_start = time.perf_counter()
        elif self.realtime:
            time.sleep(max(0.0, self.loop_start + self.step * sim.CONTROL_DT
                           - time.perf_counter()))

        self.torque = self.diagnostics = None
        self._publish(stamp_ns, q, dq, target_pos, target_quat_wxyz, obstacles)

        deadline = time.monotonic() + self.timeout
        stamp = stamp_ns * 1e-9
        while (self.torque is None or self.diagnostics is None
               or abs(self.diagnostics[4] - stamp) > 1e-6):
            if time.monotonic() > deadline:
                self.timeouts += 1
                raise BridgeError(
                    f"no torque command for step {self.step} within {self.timeout} s")
            self.spin_once()
        if self.torque.shape != (DOF,) or not np.all(np.isfinite(self.torque)):
            raise BridgeError(f"invalid torque command: {self.torque}")

        self.step += 1
        solve_time, clearance, _, solved = self.diagnostics[:4]
        return ControlResult(self.torque, np.zeros(DOF), solve_time, clearance, bool(solved))

    def _publish(self, stamp_ns, q, dq, position, quat, obstacles):
        sec, nanosec = divmod(stamp_ns, 1_000_000_000)

        def header(msg):
            msg.header.stamp.sec = sec
            msg.header.stamp.nanosec = nanosec
            msg.header.frame_id = "world"
            return msg

        target = header(PoseStamped())
        p, o = target.pose.position, target.pose.orientation
        p.x, p.y, p.z = map(float, position)
        o.w, o.x, o.y, o.z = map(float, quat)

        markers = MarkerArray()
        for i, row in enumerate(obstacles):
            marker = header(Marker())
            marker.ns, marker.id = "obstacles", i
            marker.type, marker.action = Marker.SPHERE, Marker.ADD
            p = marker.pose.position
            p.x, p.y, p.z = map(float, row[:3])
            marker.pose.orientation.w = 1.0
            marker.scale.x = marker.scale.y = marker.scale.z = 2.0 * float(row[6])
            marker.text = " ".join(repr(float(v)) for v in row[3:6])
            markers.markers.append(marker)
        if not markers.markers:
            marker = header(Marker())
            marker.action = Marker.DELETEALL
            markers.markers.append(marker)

        state = header(JointState())
        state.name = sim.JOINT_NAMES
        state.position = q.tolist()
        state.velocity = dq.tolist()

        for topic, publisher, msg in (("/wbc/target_pose", self.target_pub, target),
                                      ("/wbc/obstacles", self.obstacle_pub, markers),
                                      ("/joint_states", self.joint_pub, state)):
            publisher.publish(msg)
            self.published[topic] += 1


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--controller", choices=sorted(sim.CONTROLLERS), default="qp",
                        help="mode of the running node, recorded in the report")
    parser.add_argument("--scenario", choices=sorted(sim.SCENARIOS), default="B")
    parser.add_argument("--duration", type=float, default=0.0,
                        help="simulated seconds, 0 for the scenario default")
    parser.add_argument("--timeout", type=float, default=2.0,
                        help="wall seconds to wait for each command")
    parser.add_argument("--realtime", choices=("true", "false"), default="false",
                        help="pace the loop to the wall clock")
    parser.add_argument("--output-prefix", default="",
                        help="default outputs/phase4_ros2, with _dls for DLS")
    return parser.parse_args(remove_ros_args(sys.argv)[1:])


def report(args, ros: RosController, run: dict, wall: float) -> dict:
    steps = len(run["t"])
    metrics = sim.metrics(run)
    solve = run["solve_time_us"]
    return {
        "controller_mode": args.controller,
        "scenario": args.scenario,
        "duration_s": round(steps * sim.CONTROL_DT, 3),
        "physics_rate_hz": round(1.0 / sim.PHYSICS_DT),
        "control_rate_hz": round(1.0 / sim.CONTROL_DT),
        "control_steps": steps,
        "realtime_pacing": args.realtime == "true",
        "messages_published": ros.published,
        "messages_received": ros.received,
        "timeouts": ros.timeouts,
        "wall_time_s": round(wall, 2),
        "achieved_loop_rate_hz": round(steps / wall, 1),
        "position_rmse_mm": metrics["position_rmse_mm"],
        "orientation_rmse_deg": metrics["orientation_rmse_deg"],
        "min_clearance_m": metrics["min_clearance_m"],
        "collision_count": metrics["collision_count"],
        "collision_frames": metrics["collision_frames"],
        "max_torque_ratio": metrics["max_torque_ratio"],
        "max_velocity_ratio": metrics["max_velocity_ratio"],
        "max_joint_limit_violation_rad": metrics["max_joint_limit_violation_rad"],
        "solve_time_us_median": metrics["solve_time_us_median"],
        "solve_time_us_p99": metrics["solve_time_us_p99"],
        "solve_time_us_max": round(float(solve.max()), 2),
        "unsolved_steps": metrics["unsolved_steps"],
        "all_solved": metrics["unsolved_steps"] == 0,
    }


def main() -> int:
    args = parse_args()
    suffix = "" if args.controller == "qp" else f"_{args.controller}"
    prefix = Path(args.output_prefix or ROOT / "outputs" / f"phase4_ros2{suffix}")

    rclpy.init()
    ros = RosController(args.timeout, args.realtime == "true")
    try:
        ros.connect()
        run = sim.simulate(sim.SCENARIOS[args.scenario], args.controller,
                           args.duration or None, controller=ros)
        wall = time.perf_counter() - ros.loop_start
        ros.spin(SETTLE_TIME)  # drain TF and marker messages
        result = report(args, ros, run, wall)
    except BridgeError as error:
        ros.get_logger().error(f"{error} (timeouts: {ros.timeouts}, commands received: "
                               f"{ros.received['/wbc/torque_cmd']})")
        return 1
    finally:
        ros.executor_.shutdown()
        ros.destroy_node()
        rclpy.try_shutdown()

    prefix.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(result, indent=2, allow_nan=False) + "\n"
    Path(f"{prefix}_e2e.json").write_text(text, encoding="ascii")
    np.savez_compressed(
        f"{prefix}_timeseries.npz",
        **{name: run[name] for name in ("t", "position_error", "clearance", "torque_ratio",
                                        "velocity_ratio", "solve_time_us")})
    print(text, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
