"""Collects the worst parity errors and prints them after the test run."""

import pytest

_ERRORS: dict[str, tuple[float, float]] = {}


@pytest.fixture(scope="session")
def error_report():
    """Record the worst error of a quantity together with its tolerance."""

    def record(name: str, error: float, tolerance: float) -> None:
        worst = max(error, _ERRORS.get(name, (0.0, tolerance))[0])
        _ERRORS[name] = (worst, tolerance)

    return record


def pytest_terminal_summary(terminalreporter):
    if not _ERRORS:
        return
    terminalreporter.section("Pinocchio (C++) vs MuJoCo: max absolute errors")
    for name, (error, tolerance) in _ERRORS.items():
        terminalreporter.write_line(f"{name:<34} {error:.3e}   (tolerance {tolerance:.0e})")
