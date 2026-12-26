"""ctypes wrapper of libwbc_c_api.so (see include/wbc/c_api.h).

The library is looked up in build/, or in the directory named by WBC_BUILD_DIR.
"""

from __future__ import annotations

import ctypes
import os
from ctypes import POINTER, c_char_p, c_double, c_int, c_void_p
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
URDF = ROOT / "models" / "mobile_manipulator.urdf"
DOF = 9

_DOUBLES = POINTER(c_double)
_COMPUTE_ARGS = [c_void_p, *([_DOUBLES] * 7), c_int, *([_DOUBLES] * 4), POINTER(c_int)]


class WbcError(RuntimeError):
    """A C interface call failed."""


@dataclass
class ControlResult:
    tau: np.ndarray
    ddq: np.ndarray
    solve_time_us: float
    min_clearance: float
    solved: bool


@lru_cache(maxsize=1)
def load_library() -> ctypes.CDLL:
    path = Path(os.environ.get("WBC_BUILD_DIR", ROOT / "build")) / "libwbc_c_api.so"
    if not path.is_file():
        raise WbcError(f"{path.name} not found: build the project first (see README.md)")
    lib = ctypes.CDLL(str(path.resolve()))

    lib.wbc_version.restype = c_char_p
    lib.wbc_version.argtypes = []
    lib.wbc_qp_create.restype = c_void_p
    lib.wbc_qp_create.argtypes = [c_char_p]
    lib.wbc_qp_create_with_period.restype = c_void_p
    lib.wbc_qp_create_with_period.argtypes = [c_char_p, c_double]
    lib.wbc_dls_create.restype = c_void_p
    lib.wbc_dls_create.argtypes = [c_char_p]
    for name in ("wbc_qp_destroy", "wbc_qp_reset", "wbc_dls_destroy"):
        getattr(lib, name).restype = None
        getattr(lib, name).argtypes = [c_void_p]
    for name in ("wbc_qp_compute", "wbc_dls_compute"):
        getattr(lib, name).restype = c_int
        getattr(lib, name).argtypes = _COMPUTE_ARGS
    return lib


def _array(values, shape) -> np.ndarray:
    array = np.ascontiguousarray(values, dtype=np.float64)
    if array.shape != shape:
        raise ValueError(f"expected shape {shape}, got {array.shape}")
    return array


def _pointer(array: np.ndarray):
    return array.ctypes.data_as(_DOUBLES)


class _Controller:
    _prefix = ""

    def __init__(self, handle: int | None, lib: ctypes.CDLL):
        if not handle:
            raise WbcError("could not create the controller (check the URDF path)")
        self._handle = handle
        self._lib = lib

    def close(self) -> None:
        if getattr(self, "_handle", None):
            getattr(self._lib, f"{self._prefix}_destroy")(self._handle)
            self._handle = None

    def __del__(self):
        self.close()

    def compute(self, q, dq, target_pos, target_quat_wxyz, target_twist=None,
                target_acc=None, obstacles=None) -> ControlResult:
        """obstacles is an (N, 7) array: position, velocity, radius."""
        twist = np.zeros(6) if target_twist is None else target_twist
        acc = np.zeros(6) if target_acc is None else target_acc
        rows = np.zeros((0, 7)) if obstacles is None else np.atleast_2d(obstacles)
        rows = _array(rows, (len(rows), 7))
        inputs = [
            _array(q, (DOF,)), _array(dq, (DOF,)), _array(target_pos, (3,)),
            _array(target_quat_wxyz, (4,)), _array(twist, (6,)), _array(acc, (6,)), rows,
        ]
        tau, ddq = np.zeros(DOF), np.zeros(DOF)
        solve_time, clearance, solved = c_double(), c_double(), c_int()
        status = getattr(self._lib, f"{self._prefix}_compute")(
            self._handle, *map(_pointer, inputs), len(rows), _pointer(tau), _pointer(ddq),
            ctypes.byref(solve_time), ctypes.byref(clearance), ctypes.byref(solved))
        if status != 0:
            raise WbcError(f"{self._prefix}_compute returned error {status}")
        return ControlResult(tau, ddq, solve_time.value, clearance.value, bool(solved.value))


class QPController(_Controller):
    _prefix = "wbc_qp"

    def __init__(self, urdf_path: Path = URDF, control_period: float = 0.001):
        lib = load_library()
        super().__init__(
            lib.wbc_qp_create_with_period(str(urdf_path).encode(), control_period), lib)

    def reset(self) -> None:
        self._lib.wbc_qp_reset(self._handle)


class DLSController(_Controller):
    _prefix = "wbc_dls"

    def __init__(self, urdf_path: Path = URDF):
        lib = load_library()
        super().__init__(lib.wbc_dls_create(str(urdf_path).encode()), lib)
