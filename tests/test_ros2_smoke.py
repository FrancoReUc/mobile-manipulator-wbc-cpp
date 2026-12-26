"""Short live run of the ROS 2 demo; skipped without a built ROS 2 workspace."""

import json
import os
import shlex
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SETUP = ROOT / "ros2_ws" / "install" / "setup.bash"


@pytest.mark.skipif(not SETUP.is_file() or shutil.which("ros2") is None
                    or "WBC_PYTHON" not in os.environ,
                    reason="ROS 2 workspace not built or environment not sourced")
def test_ros2_demo(tmp_path):
    prefix = tmp_path / "smoke"
    launch = ["ros2", "launch", "wbc_ros2", "wbc_demo.launch.py", "duration:=0.5",
              f"output_prefix:={prefix}"]
    # A separate domain keeps the test apart from other running nodes.
    env = dict(os.environ, ROS_DOMAIN_ID=str(1 + os.getpid() % 100))
    result = subprocess.run(
        ["bash", "-c", f"source {shlex.quote(str(SETUP))} && {shlex.join(launch)}"],
        env=env, capture_output=True, text=True, timeout=90)
    assert result.returncode == 0, result.stdout + result.stderr

    report = json.loads(Path(f"{prefix}_e2e.json").read_text())
    assert report["messages_received"]["/wbc/torque_cmd"] == report["control_steps"] == 250
    assert report["timeouts"] == 0
    assert report["all_solved"]
    assert report["max_torque_ratio"] <= 1.0
