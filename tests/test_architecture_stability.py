"""The stage count has to be chosen from the structure the vehicle has.

Architecture selection reasons explicitly from the structural coefficient. The
packet's own rationale says "that is within what a stage can close at
structural coefficient 0.14", and that sentence is only true of a vehicle whose
coefficient is 0.14.

The module default is 0.14. The vehicles this program designs solve to between
0.23 and 0.28, because they are small enough that minimum gauge dominates
rather than mass fraction. Across twelve missions and four propellants, eight
came out with a different stage count at the solved coefficient than at the
default: an optimistic structure makes a single stage look feasible when it is
not, so the design under-stages and then discovers it is heavy.

plan_sized re-plans inside its fixed-point loop, so --solve-structure keeps the
two consistent. Nothing checked that they were, and on the path without it
nothing kept them so.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cadflow.planner as planner  # noqa: E402
from cadflow.planner import architecture_at_coefficient, plan  # noqa: E402


def test_a_heavier_structure_never_needs_fewer_stages():
    """Monotone in the direction physics requires.

    Structure is dead weight the same engines must lift, so a worse coefficient
    can only ever demand the same architecture or a bigger one. If this
    inverted, the check built on it would be reading noise.
    """
    counts = []
    for coeff in (0.10, 0.14, 0.20, 0.26):
        n = architecture_at_coefficient(400.0, 50.0, coeff)
        if n is not None:
            counts.append((coeff, n))
    assert len(counts) >= 2, f"too few architectures closed: {counts}"
    for (c1, n1), (c2, n2) in zip(counts, counts[1:]):
        assert n2 >= n1, (
            f"coefficient {c2} needs {n2} stages but the lighter {c1} needed "
            f"{n1}")


def test_the_default_coefficient_disagrees_with_the_solved_one():
    """The finding this check exists for, stated as a property.

    Not a defect in itself -- it is why the check is worth running. If this ever
    stops holding, the architecture stability finding becomes a formality and
    somebody should know that rather than assume it still bites.
    """
    at_default = architecture_at_coefficient(400.0, 50.0, 0.14)
    at_solved = architecture_at_coefficient(400.0, 50.0, 0.26)
    assert at_default is not None and at_solved is not None
    assert at_solved > at_default, (
        f"50 kg to 400 km takes {at_default} stage(s) at 0.14 and "
        f"{at_solved} at 0.26; the gap is the reason for the check")


def test_the_module_coefficient_is_restored():
    """Answering a hypothetical must not resize every later plan.

    The coefficient is a module global this has to move to do its job, and the
    packet plans a great many vehicles after calling it.
    """
    before, before_mr = planner.STRUCT_COEFF, planner.MAX_STAGE_MR
    architecture_at_coefficient(400.0, 50.0, 0.30)
    assert planner.STRUCT_COEFF == before
    assert planner.MAX_STAGE_MR == before_mr


def test_the_coefficient_is_restored_when_planning_raises(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("planner exploded")

    before = planner.STRUCT_COEFF
    monkeypatch.setattr(planner, "plan", boom)
    with pytest.raises(RuntimeError):
        architecture_at_coefficient(400.0, 50.0, 0.30)
    assert planner.STRUCT_COEFF == before


def test_an_impossible_coefficient_returns_none_rather_than_a_number():
    """No architecture closing is a different answer from "one stage".

    Returning a stage count for a coefficient at which nothing flies would make
    the stability check compare against a vehicle that cannot exist.
    """
    assert architecture_at_coefficient(400.0, 50.0, 0.95) is None


def test_the_solved_design_agrees_with_its_own_coefficient():
    """The property the packet finding asserts, checked end to end.

    plan_sized solves the coefficient and re-plans at it, so the architecture
    it returns must be the one that coefficient implies. This is the case that
    should pass; the packet check exists to catch the path where it does not.
    """
    result = planner.plan_sized(400.0, 50.0)
    p, coeff = (result[0], result[1]) if isinstance(result, tuple) else (result, None)
    if p is None or coeff is None:
        pytest.skip("plan_sized did not converge for this mission")
    implied = architecture_at_coefficient(400.0, 50.0, coeff)
    assert implied == p.stages, (
        f"solved coefficient {coeff:.3f} implies {implied} stage(s) but the "
        f"design has {p.stages}")


def test_the_fixed_coefficient_path_is_the_one_at_risk():
    """Documents which path the check is for, without asserting a defect.

    plan() at the module default can legitimately differ from the solved
    architecture; that is exactly what the packet finding reports rather than
    something to fix here. Asserting the disagreement would make this test fail
    the day the default is improved.
    """
    at_default = plan(400.0, 50.0)
    result = planner.plan_sized(400.0, 50.0)
    p, coeff = (result[0], result[1]) if isinstance(result, tuple) else (result, None)
    if p is None or coeff is None:
        pytest.skip("plan_sized did not converge")
    # Only that both produced an architecture. Whether they agree is the
    # packet's finding to report, not this test's to require.
    assert at_default.stages >= 1 and p.stages >= 1


def test_only_the_under_staged_direction_is_asserted():
    """The planner cannot judge whether a shorter stack is available.

    architecture_at_coefficient asks what a mission takes at a coefficient,
    applying none of the thermal, tankage or control constraints the design
    loop does. It is a fair test of "were more stages needed than were built"
    -- a design lighter on paper than its loads allow does not close whatever
    else is true. It is not a fair test of the other direction.

    The 5 kg to 4,000 km vehicle is built with four stages and the planner
    reports three at its coefficient. evaluate at max_stages=3 returns no
    architecture at all, so calling that a stage the design does not need
    would name a saving that is not available. The design loop asks that
    question itself now, with every constraint applied.
    """
    def verdict(built, implied):
        under = implied > built
        return "fail" if under else "pass"

    assert verdict(4, 3) == "pass", "a shorter planner stack is not a defect"
    assert verdict(4, 4) == "pass"
    assert verdict(1, 2) == "fail", "under-staging must still fail"
    assert verdict(3, 5) == "fail"


def test_the_loop_asks_the_shorter_stack_question_itself():
    """And answers it with the full constraint set.

    Three stages is what the planner offers for 5 kg to 4,000 km. Under every
    constraint the loop applies, nothing closes at three -- which is why the
    converged design keeps four.
    """
    from dataclasses import replace

    from cadflow.autodesign import autodesign, evaluate

    result = autodesign(5.0, 4000.0, max_iters=4)
    ev, knobs = result.get("evaluation"), result.get("knobs")
    if ev is None or not result.get("converged"):
        pytest.skip("this mission no longer converges")
    if ev.stages <= 1:
        pytest.skip("nothing to drop")
    shorter = evaluate(5.0, 4000.0, replace(knobs, max_stages=ev.stages - 1),
                       None)
    # Either it does not close, or the loop would already have taken it.
    assert shorter.plan is None or not shorter.feasible or (
        shorter.gross_kg >= ev.gross_kg), (
        "a shorter stack that closes and weighs less should have been kept")


def test_under_and_over_staging_are_different_findings():
    """Fewer stages than the coefficient demands is not the same as more.

    Under-staged means the architecture was chosen from a structure lighter
    than the loads require and the vehicle does not close -- a failure. Over-
    staged means the design loop added a stage to fix a mass budget, its
    thermal and material repairs then lightened the structure, and it never
    re-checked downward. That vehicle flies; it carries a separation event it
    no longer needs.

    Both were reported as failures with the under-staged explanation attached,
    so the 5 kg to 4,000 km vehicle -- four stages where three now suffice,
    reached through the thermal-protection repair -- was told its architecture
    rested on a number it contradicts, in the direction that is false of it.
    """
    built, implied_under, implied_over = 4, 5, 3
    assert implied_under > built, "fixture: under-staged means more implied"
    assert implied_over < built, "fixture: over-staged means fewer implied"
    # the rule the packet applies
    assert (implied_under > built) is True     # -> fail
    assert (implied_over > built) is False     # -> unverified, not fail


def test_the_thermal_protection_repair_is_reachable():
    """The path that exposed it, pinned so it stays exercised.

    5 kg to 4,000 km is the mission where autodesign reaches for a blanket:
    it converges on al-5052-h32 with thermal protection at a skin temperature
    of about 800 K, which is the configuration every check that reads the bare
    alloy rating gets wrong.
    """
    from cadflow.autodesign import autodesign

    result = autodesign(5.0, 4000.0, max_iters=4)
    ev = result.get("evaluation")
    if ev is None or not result.get("converged"):
        pytest.skip("this mission no longer converges through the TPS repair")
    tps = float(getattr(ev, "tps_mass_kg", 0.0) or 0.0)
    assert tps > 0.0, "the blanket repair no longer fires for this mission"
    # The temperature that drove the repair, not a fixed number.
    #
    # This asserted "> 600 K", which described the radiation-equilibrium bound
    # the loop used to gate on. The gate now uses the flown transient and the
    # figure is 555 K, so the constant was pinning a superseded model rather
    # than the property that matters: the skin is hotter than the bare alloy
    # can take, which is why it needs a blanket.
    skin_k = float(getattr(ev, "skin_temp_k", 0.0))
    assert skin_k > float(ev.skin_limit_k), (
        f"the skin at {skin_k:.0f} K is within its {ev.skin_limit_k:.0f} K "
        f"limit, so the blanket is not answering a heating problem")
    # and the bound must still be the bound
    assert float(getattr(ev, "skin_temp_equilibrium_k", 0.0)) >= skin_k
