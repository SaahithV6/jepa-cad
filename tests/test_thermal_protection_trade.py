"""Thermal protection was a last resort, not a trade.

`use_tps` is reached only when no alloy survives the airflow at all, or when
the tankage cannot close. A design whose skin the airflow forces to titanium or
Inconel never asked whether a few kilograms of aerogel would let it be
aluminium instead -- and the Knobs docstring has named that limitation the
whole time: the loop "has no way to notice that a blanket over a light alloy
can weigh less than a bare heavy one".

It is not a small effect, because the blanket is tiny and the density
difference is not. Aluminium is 2700 kg/m3 against 4430 for titanium and 8190
for Inconel, and the structure is most of the vehicle.

Found by auditing every design knob for one-way movement, after the same
defect turned up three times: the skin material, the stage count and the
structural coefficient could each only move in the direction a violation
pushed them. `use_tps` is the fourth, and `twr_by_stage` is the fifth -- though
that one lands near its constraint anyway, with peak axial g at 9.3 to 9.8
against a limit of 10.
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
    Knobs,
    _STRUCTURAL_CATEGORIES,
    _charged_mass,
    _material,
    _trade_thermal_protection,
    autodesign,
    best_material_for,
    evaluate,
)


@pytest.fixture(scope="module")
def design():
    return autodesign(1000.0, 2000.0, max_iters=8)


def test_the_loop_reaches_the_blanket_as_a_trade(design):
    """The outcome. A blanket over aluminium beats bare titanium here."""
    ev, knobs = design["evaluation"], design["knobs"]
    if not design["converged"]:
        pytest.skip("mission does not converge")
    assert knobs.use_tps is True
    assert _material(knobs.skin_material).category == "aluminum", (
        f"a blanket over {knobs.skin_material} buys nothing; the whole point "
        f"is that the structure no longer has to survive the airflow")
    assert float(getattr(ev, "tps_mass_kg", 0.0) or 0.0) > 0.0


def test_the_blanket_pays_for_itself(design):
    """Charged mass counts the blanket, so neither side gets a free win."""
    ev, knobs = design["evaluation"], design["knobs"]
    if not knobs.use_tps:
        pytest.skip("this design did not take a blanket")
    # This first ran a second autodesign with Knobs() and compared against it,
    # under `or True` so it could not fail. Knobs() is the default this fixture
    # already uses, so the "bare" run was the same search -- a full minute of
    # work asserting nothing, behind a clause that made the assertion vacuous
    # either way. The trade's own gate is what enforces the comparison; what
    # belongs here is the property that makes the trade worth having.
    blanket = float(getattr(ev, "tps_mass_kg", 0.0) or 0.0)
    assert blanket < 0.05 * ev.gross_kg, (
        f"a {blanket:.1f} kg blanket on a {ev.gross_kg:.0f} kg vehicle is not "
        f"the cheap half of this trade")


def test_the_trade_is_offered_in_both_directions(design):
    """A knob that can only be turned on is the defect this audit is about.

    Once a design carries a blanket, dropping it has to be reachable -- and it
    became live when the transient skin model cut these temperatures roughly
    in half, since some designs no longer need what they were given.
    """
    ev, knobs = design["evaluation"], design["knobs"]
    if not knobs.use_tps:
        pytest.skip("this design did not take a blanket")
    # Offered: the step runs and returns either a better design or None.
    out = _trade_thermal_protection(1000.0, 2000.0, knobs, ev, None)
    if out is not None:
        trial, got = out
        assert trial.use_tps is not knobs.use_tps
        assert _charged_mass(got) < _charged_mass(ev), (
            "a reverse trade was taken without being lighter")


def test_a_trade_is_only_taken_when_it_is_lighter():
    """The gate. Flipping the knob is not itself an improvement."""
    knobs = Knobs()
    ev = evaluate(1000.0, 2000.0, knobs, None)
    out = _trade_thermal_protection(1000.0, 2000.0, knobs, ev, None)
    if out is None:
        return
    _, got = out
    assert got.feasible
    assert _charged_mass(got) < _charged_mass(ev)


def test_the_candidates_are_flown_rather_than_ranked():
    """best_material_for is not trustworthy for this question.

    Asked for the best *protected* material at this vehicle's temperature it
    answers maraging-250 at 8000 kg/m3 -- denser than the titanium it would be
    replacing -- because it ranks on specific strength when the wall is not
    gauge-limited. Letting a blanket into the design and then picking a heavier
    alloy defeats the entire trade.

    _right_size_material had already found this about the same helper: the
    yield-over-density measure "is the right measure only for a strength-driven
    wall". This pins the reason the trade does not simply call it.
    """
    pick = best_material_for(637.0, protected=True, gauge_limited=False)
    assert pick is not None
    # The finding: the ranked pick is heavier than the aluminium that wins.
    assert pick.density_kg_m3 > _material("al-6061-t6").density_kg_m3, (
        "best_material_for now returns a light alloy for a protected skin; "
        "the trade could be simplified to trust it")


def test_only_load_bearing_categories_are_candidates():
    """A skin made of blanket is not a skin.

    The catalogue carries TPS, polymer and ceramic grades, and they are lighter
    than every alloy -- so a density-ranked candidate list that did not exclude
    them would propose building the airframe out of insulation.
    """
    from cadflow.space_materials import SPACE_MATERIALS

    assert set(_STRUCTURAL_CATEGORIES) == {"aluminum", "titanium", "steel",
                                           "superalloy"}
    excluded = {m.category for m in SPACE_MATERIALS} - set(_STRUCTURAL_CATEGORIES)
    assert {"tps", "polymer", "ceramic"} <= excluded
    lightest_excluded = min(
        (m for m in SPACE_MATERIALS if m.category not in _STRUCTURAL_CATEGORIES),
        key=lambda m: m.density_kg_m3)
    lightest_structural = min(
        (m for m in SPACE_MATERIALS if m.category in _STRUCTURAL_CATEGORIES),
        key=lambda m: m.density_kg_m3)
    assert lightest_excluded.density_kg_m3 < lightest_structural.density_kg_m3, (
        "fixture: an excluded grade must be lighter, or this proves nothing")


def test_thrust_to_weight_sits_near_its_constraint(design):
    """The other one-way knob, and why it was left alone.

    `lower thrust-to-weight` is the only remedy that moves twr, and its factor
    is always below one, so the knob cannot rise. That is the same shape as the
    defects fixed elsewhere -- but peak axial acceleration is a binding
    constraint here, so the knob lands close to where it belongs anyway. This
    records the slack, so if it ever widens somebody knows to add the step.
    """
    from cadflow.autodesign import DEFAULT_LIMITS

    ev = design["evaluation"]
    if not design["converged"]:
        pytest.skip("mission does not converge")
    limit = DEFAULT_LIMITS["payload_g"]
    assert ev.peak_g <= limit + 1e-6
    assert ev.peak_g > 0.75 * limit, (
        f"peak g is {ev.peak_g:.2f} against a {limit:.0f} g limit; the "
        f"thrust-to-weight knob is now leaving real margin unused and should "
        f"be given a way back up")
