"""The structural coefficient knob only ever moved upward.

`raise structural coefficient` steps the asserted coefficient toward what the
loads demand. It fires on a violation, and the violation only fires when the
requirement *exceeds* what the vehicle was sized at, so nothing ever walked it
back. A design that grew a heavy structure early and then lightened it -- a
cooler skin, a lighter alloy, a dropped stage -- kept the coefficient its
heaviest iterate needed, and carried the mass that goes with it.

That is the third instance of one pattern in this loop. The material knob had
it (fixed by _right_size_material), the stage count had it (fixed by
_drop_a_stage_if_it_still_closes), and the coefficient had it here. In each
case a repair moves a knob one way to fix a violation, and nothing asks
afterwards whether the design still needs the fix.

It was the most expensive of the three. The 5 kg to 4,000 km vehicle converged
asserted at 0.273 needing 0.178, and right-sizing takes it from 613 to 285 kg.
"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cadflow.autodesign import (  # noqa: E402
    DEFAULT_LIMITS,
    Knobs,
    _charged_mass,
    _right_size_structure,
    autodesign,
    evaluate,
)

TOL = DEFAULT_LIMITS["struct_closure_tol"]


@pytest.fixture(scope="module")
def designs():
    out = {}
    for payload, apogee in ((1000.0, 2000.0), (50.0, 400.0), (5.0, 4000.0)):
        out[(payload, apogee)] = autodesign(payload, apogee, max_iters=6)
    return out


def test_a_converged_design_is_sized_for_its_own_loads(designs):
    """The property the whole step exists to establish.

    Asserted and required must agree to within the closure tolerance in both
    directions. Exceeding it upward was already a violation; falling short of
    it downward was free, and that is what carried the mass.
    """
    for (payload, apogee), result in designs.items():
        ev = result.get("evaluation")
        if ev is None or not result.get("converged"):
            pytest.skip(f"{payload} kg to {apogee} km no longer converges")
        asserted = ev.struct_coeff_asserted
        required = ev.struct_coeff_required
        assert required >= asserted * (1.0 - TOL) - 1e-9, (
            f"{payload} kg to {apogee} km is sized at {asserted:.4f} and only "
            f"needs {required:.4f} -- {100*(1-required/asserted):.1f}% of "
            f"structure it is carrying for nothing")


def test_the_step_never_returns_something_that_does_not_fly(designs):
    """Lighter is not an improvement if it stops closing.

    The 50 kg vehicle does not close if the whole drop is taken at once, which
    is why the walk is damped and every step re-measures.
    """
    for (payload, apogee), result in designs.items():
        ev = result.get("evaluation")
        if ev is None:
            continue
        assert ev.feasible, f"{payload} kg to {apogee} km came back infeasible"


def test_right_sizing_only_ever_reduces_the_coefficient():
    """It is a trim, not a search. Raising is the violation repair's job."""
    result = autodesign(1000.0, 2000.0, max_iters=6)
    ev, knobs = result["evaluation"], result["knobs"]
    out = _right_size_structure(1000.0, 2000.0, knobs, ev, None)
    if out is None:
        return  # already tight, which is the expected converged state
    trial, got = out
    assert float(trial.struct_coeff) < float(ev.struct_coeff_asserted)
    assert _charged_mass(got) < _charged_mass(ev)


def test_a_design_already_at_its_requirement_is_left_alone():
    """No step at all beats a step that churns the design for nothing."""
    result = autodesign(1000.0, 2000.0, max_iters=6)
    ev, knobs = result["evaluation"], result["knobs"]
    # converged designs should be tight, so a second call has nothing to do
    assert _right_size_structure(1000.0, 2000.0, knobs, ev, None) is None


def test_an_over_specified_design_is_trimmed(designs):
    """The case the step is for, constructed rather than waited for.

    Built from a converged design with only the coefficient inflated. A bare
    Knobs(struct_coeff=0.30) does not close at all -- it fails on skin
    temperature and axial acceleration, which have nothing to do with the
    structure -- so the test would have skipped and proved nothing about the
    trim. Isolating the one knob is what makes this a test of it.
    """
    result = designs[(1000.0, 2000.0)]
    if not result.get("converged"):
        pytest.skip("mission does not converge")
    tight_knobs = result["knobs"]
    inflated = float(tight_knobs.struct_coeff or 0.0) * 1.5
    assert inflated > 0.0, "fixture: the converged design must assert one"

    heavy = replace(tight_knobs, struct_coeff=inflated)
    ev = evaluate(1000.0, 2000.0, heavy, None)
    assert ev.feasible, (
        "fixture: inflating the coefficient must leave a flyable vehicle, or "
        "this measures something other than the trim")
    assert ev.struct_coeff_required < inflated * (1.0 - TOL), (
        "fixture: this coefficient must be over-specified to test the trim")

    out = _right_size_structure(1000.0, 2000.0, heavy, ev, None)
    assert out is not None, "an over-specified design was not trimmed"
    trial, got = out
    assert float(trial.struct_coeff) < inflated
    assert _charged_mass(got) < _charged_mass(ev)
    assert got.feasible


def test_the_trim_is_worth_taking(designs):
    """Guard against the step quietly becoming a no-op.

    If a refactor disconnects it, every test above still passes -- they assert
    the converged design is tight, and a design that was never trimmed can be
    tight by luck. This pins that the step actually moves these missions.
    """
    ev = designs[(5.0, 4000.0)].get("evaluation")
    if ev is None:
        pytest.skip("mission does not converge")
    untrimmed = evaluate(5.0, 4000.0,
                         replace(designs[(5.0, 4000.0)]["knobs"],
                                 struct_coeff=0.2728), None)
    if not untrimmed.feasible:
        pytest.skip("the pre-trim coefficient no longer closes")
    assert ev.gross_kg < 0.75 * untrimmed.gross_kg, (
        f"trimmed {ev.gross_kg:.0f} kg against {untrimmed.gross_kg:.0f} kg "
        f"untrimmed; the step is no longer paying for itself")


def test_the_history_records_what_it_saved(designs):
    """A silent mass change is not auditable.

    Every other repair in this loop reports itself, and this one moves more
    mass than most.
    """
    for result in designs.values():
        notes = [h for h in result.get("history", [])
                 if "structural coefficient right-sized" in str(h.get("note"))]
        for note in notes:
            assert note["saved_kg"] > 0.0
            assert note["struct_coeff"] > 0.0
            assert "struct_coeff_required" in note
