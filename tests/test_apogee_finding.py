"""The mission requirement had no finding.

This packet checks slosh separation, fin flutter, wind incidence, throat heat
flux, cooling closure, tank walls, buckling, mass closure and a dozen other
things. It did not check whether the vehicle reaches the altitude the
specification asked for.

The error was computed, printed in the first paragraph of the report, and
never judged. A 100 kg vehicle sent to 10,000 km comes back 9.2% over from the
bare planner -- a 923 km miss -- with an all-pass findings list and nothing in
it about the one thing the mission was for.

What a pass here means is narrower than it looks, and the detail text says so.
It means the propellant search converged on a vehicle whose integrated
trajectory reaches the target. It does not mean the vehicle will reach that
altitude: the model uncertainties are larger than this tolerance and are
reported separately, with the constant transonic drag coefficient alone worth
6 to 25% of apogee.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from cadflow.planner import SOLVE_TOL  # noqa: E402
from scripts.plan_and_verify import (  # noqa: E402
    APOGEE_CHECK,
    APOGEE_CONVERGED_PCT,
    apogee_finding,
)


def test_a_converged_mission_passes():
    f = apogee_finding(2000.0, 2009.8)
    assert f["severity"] == "pass"
    assert f["check"] == APOGEE_CHECK


def test_the_923_km_miss_fails():
    """The case that exposed the gap.

    100 kg to 10,000 km from the bare planner. Every other finding passed.
    """
    f = apogee_finding(10_000.0, 10_923.0)
    assert f["severity"] == "fail"
    assert "923 km over" in f["detail"]


def test_falling_short_is_reported_as_short():
    """Over and under are different failures and must read differently."""
    f = apogee_finding(400.0, 300.0)
    assert f["severity"] == "fail"
    assert "short" in f["detail"]
    assert "over" not in f["detail"].split("short")[0]


def test_the_tolerance_is_looser_than_the_search_tolerance():
    """Rejecting at the solver's own tolerance would fail solved vehicles.

    The search accepts the first iterate inside SOLVE_TOL and keeps its
    closest otherwise, so a small overshoot is expected behaviour rather than
    a defect.
    """
    assert APOGEE_CONVERGED_PCT > 100.0 * SOLVE_TOL


def test_a_pass_does_not_claim_the_vehicle_will_fly_there():
    """The honest limit of what this check establishes.

    Model uncertainty exceeds the convergence tolerance by a wide margin, so a
    pass that read as "this vehicle reaches 400 km" would overclaim by more
    than the thing it is asserting.
    """
    f = apogee_finding(400.0, 399.0)
    assert f["severity"] == "pass"
    assert "not that the vehicle will" in f["detail"]


def test_the_boundary_is_inclusive():
    exact = 1000.0 * (1.0 + APOGEE_CONVERGED_PCT / 100.0)
    assert apogee_finding(1000.0, exact)["severity"] == "pass"
    assert apogee_finding(1000.0, exact * 1.001)["severity"] == "fail"


def test_a_missing_specification_produces_no_finding():
    """Nothing was asked for, so nothing is judged."""
    assert apogee_finding(0.0, 100.0) is None
    assert apogee_finding(-10.0, 100.0) is None


@pytest.mark.parametrize("achieved", [396.6, 500.0, 300.0])
def test_every_branch_is_shaped_like_a_finding(achieved):
    f = apogee_finding(400.0, achieved)
    assert set(f) == {"check", "passed", "detail", "severity"}
    assert f["passed"] == (f["severity"] == "pass")


def test_the_reported_error_matches_the_numbers_it_quotes():
    """A finding whose percentage disagrees with its own kilometres is worse
    than none, because both look authoritative."""
    f = apogee_finding(2000.0, 2100.0)
    assert "2,100.0" in f["detail"]
    assert "2,000.0" in f["detail"]
    assert "+5.00%" in f["detail"]
    assert "100 km over" in f["detail"]
