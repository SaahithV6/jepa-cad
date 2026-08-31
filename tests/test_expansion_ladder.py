"""Expansion ratio is assigned by stage position, not by the air it lights in.

Every other property of a stage is derived: the ambient it ignites at comes
from the flown trajectory and its throat is sized against that. The expansion
ratio is still a ladder indexed by stage number, so a second stage gets 30
whether it lights at 20 kPa or at 0.14.

Measured against the thrust optimum at each stage's own ignition pressure,
stage 1 is over-expanded at sea level and loses 1.4%, and an upper stage
lighting near vacuum loses 8%.

That is the size of an assumption, not performance available for the taking.
The optimum prices only the gas: a bell sized for near-vacuum is long and
heavy and has to fit inside the interstage, and none of that is in this model.
Replacing the ladder with the aerodynamic optimum would trade a modelled
constraint for an unmodelled one.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cadflow.planner import (  # noqa: E402
    eps_ladder_value,
    expansion_ratio_gap,
    plan,
)


def test_the_ladder_has_one_owner():
    """build_stack_n must not carry its own copy of the ratios.

    The thrust-to-weight ladder was de-duplicated three lines above this one
    and the expansion ladder was left as a literal in the same edit, which
    would have let the gap measurement report a shortfall against a ladder the
    stack was not built with.
    """
    import inspect

    from cadflow import planner

    src = inspect.getsource(planner.build_stack_n)
    assert "[12.0, 30.0, 60.0, 80.0]" not in src
    assert "eps_ladder_value" in src
    assert eps_ladder_value(0) == 12.0
    assert eps_ladder_value(1) == 30.0
    assert eps_ladder_value(9) == 80.0, "beyond the ladder, the last value holds"


def test_a_near_vacuum_stage_has_no_finite_optimum():
    """Reporting a number there would be quoting the sweep's own boundary.

    In vacuum thrust rises monotonically with area and only nozzle mass stops
    it. The first version of this returned 400 -- the top of its grid -- for a
    stage lighting at 0.14 kPa, which is the mistake its own comment was
    written to avoid.
    """
    p = plan(2000.0, 1000.0)
    rows = expansion_ratio_gap(p)
    if not rows:
        pytest.skip("no expansion gap computed for this mission")
    for r in rows:
        if r.get("optimum_is_unbounded"):
            assert r["expansion_ratio_optimum"] is None, (
                "an unbounded optimum must not be reported as a number")
        else:
            assert r["expansion_ratio_optimum"] is not None
            assert r["expansion_ratio_optimum"] < 399.0


def test_the_first_stage_is_over_expanded_at_sea_level():
    """eps 12 against an optimum near 8, which is a real if small loss."""
    p = plan(2000.0, 1000.0)
    rows = expansion_ratio_gap(p)
    if not rows:
        pytest.skip("no expansion gap computed")
    first = rows[0]
    assert first["ignition_ambient_pa"] > 50_000.0, "stage 1 lights low down"
    assert first["expansion_ratio_used"] == 12.0
    assert not first["optimum_is_unbounded"], (
        "at sea level there is a finite optimum")
    assert first["expansion_ratio_optimum"] < first["expansion_ratio_used"]
    assert 0.0 < first["thrust_shortfall_pct"] < 5.0


def test_the_shortfall_is_never_negative():
    """The ladder cannot beat the optimum it is measured against."""
    p = plan(2000.0, 1000.0)
    for r in expansion_ratio_gap(p) or []:
        assert r["thrust_shortfall_pct"] >= 0.0


def test_a_degenerate_plan_reports_nothing_rather_than_zero():
    """No measurement is not the same claim as no gap."""
    class _Empty:
        stack: list = []
        trajectory: dict = {}

    assert expansion_ratio_gap(_Empty()) is None


def test_the_ignition_optimum_is_not_the_flight_optimum():
    """A first stage is deliberately over-expanded when it lights.

    expansion_ratio_gap compares against the thrust optimum at the ambient
    each stage *ignites* in. For an upper stage that is close enough -- it
    lights near vacuum and stays there. For a first stage it is the wrong
    reference: it burns from sea level upward, and the ratio that maximises
    thrust at liftoff is not the one that maximises apogee.

    The packet briefly said stage 1 was getting a free improvement, being
    "lighter and higher thrust" at its sea-level optimum. Flying it says
    otherwise, and by a wide margin.
    """
    import cadflow.planner as planner

    base = planner.plan(2000.0, 1000.0)
    total = sum(s.prop_mass_kg for s in base.stack)
    real = planner.eps_ladder_value
    try:
        flown = {}
        for eps1 in (8.0, 12.0):
            planner.eps_ladder_value = (
                lambda i, _e=eps1: _e if i == 0 else real(i))
            flown[eps1], *_ = planner.fly_plan(
                total, base.split, 1000.0, 55e5, "lox_rp1", 1.5)
    finally:
        planner.eps_ladder_value = real

    assert flown[12.0] > flown[8.0], (
        f"the ladder's eps 12 flies {flown[12.0]:.1f} km against "
        f"{flown[8.0]:.1f} km at the sea-level optimum of 8; if this inverts, "
        f"the ladder really is over-expanded and the packet should say so")
    assert (flown[12.0] - flown[8.0]) / flown[12.0] > 0.02, (
        "the margin should be large enough to be a real effect rather than "
        "solver noise")


def test_the_report_does_not_call_an_ignition_saving_free():
    """The wording that was wrong, pinned so it does not return."""
    from pathlib import Path

    src = (Path(__file__).resolve().parents[1] / "scripts"
           / "plan_and_verify.py").read_text()
    assert "nothing is traded there" not in src
    assert "ignition-ambient comparisons" in src
