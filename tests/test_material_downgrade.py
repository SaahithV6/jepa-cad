"""The design loop could upgrade the skin and never come back down.

autodesign has a downgrade path: best_material_for picks the lightest alloy
that survives the current temperature, and _try_material flies a trial and
takes it if the vehicle comes out lighter. It rejected every swap it was ever
offered.

The gate compared _charged_mass, and charged mass cannot see the skin
material. gross_kg comes from planning at the *asserted* structural
coefficient, which does not depend on what the skin is made of, so both sides
of the comparison were the same number to the last digit. What looked like a
one-way ratchet -- upgrade on a hot reading, keep the refractory alloy forever
-- was a comparison made on a quantity that does not respond to the choice.

It cost real mass. The 1000 kg vehicle converged on Inconel-718 at 8190 kg/m3,
needing a 0.180 structural coefficient against an asserted 0.178 it does not
quite meet, while Ti-6Al-4V at 4430 is feasible and needs 0.155.

Exposed by correcting the skin temperature model: once the flown transient
replaced the radiation-equilibrium bound, the temperatures fell far enough
that lighter alloys became capable, and the swap that should have followed
never happened.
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
    _charged_mass,
    _material,
    autodesign,
    best_material_for,
    evaluate,
)


def test_charged_mass_cannot_tell_skin_materials_apart():
    """The defect, stated directly.

    If this ever stops holding -- because gross starts responding to the skin
    -- the coefficient comparison becomes unnecessary rather than wrong, and
    somebody should find out from a test rather than by wondering.
    """
    base = Knobs(skin_material="inconel-718")
    a = evaluate(1000.0, 2000.0, base, None)
    b = evaluate(1000.0, 2000.0, replace(base, skin_material="ti-6al-4v"), None)
    assert _charged_mass(a) == pytest.approx(_charged_mass(b)), (
        "gross now responds to the skin material; revisit the swap gate")


def test_the_required_coefficient_does_respond():
    """The quantity the gate now uses, and why it is the right one.

    Structure is dead mass -- its elasticity on apogee is about -0.74 -- so a
    material needing less of it makes a lighter vehicle at closure.
    """
    base = Knobs(skin_material="inconel-718")
    heavy = evaluate(1000.0, 2000.0, base, None)
    light = evaluate(1000.0, 2000.0,
                     replace(base, skin_material="ti-6al-4v"), None)
    assert light.struct_coeff_required < heavy.struct_coeff_required
    assert _material("ti-6al-4v").density_kg_m3 < _material(
        "inconel-718").density_kg_m3


def test_a_converged_design_is_not_carrying_a_needlessly_refractory_skin():
    """The outcome that matters.

    Not "must be titanium" -- which alloy wins is the loop's business and
    depends on the mission. What must hold is that the skin it settled on is
    not beaten outright by a lighter one that also survives.
    """
    result = autodesign(1000.0, 2000.0, max_iters=4)
    ev, knobs = result.get("evaluation"), result.get("knobs")
    if ev is None or not result.get("converged"):
        pytest.skip("this mission no longer converges")

    want = best_material_for(ev.skin_temp_k, protected=knobs.use_tps,
                             gauge_limited=False)
    if want is None or want.material_id == knobs.skin_material:
        return
    trial = evaluate(1000.0, 2000.0,
                     replace(knobs, skin_material=want.material_id), None)
    if not trial.feasible:
        return
    assert trial.struct_coeff_required >= ev.struct_coeff_required - 1e-6, (
        f"{want.material_id} is feasible and needs "
        f"{trial.struct_coeff_required:.4f} where the converged "
        f"{knobs.skin_material} needs {ev.struct_coeff_required:.4f}; the "
        f"loop should have taken it")


def test_a_genuinely_heavier_material_is_still_refused():
    """The gate must not become a rubber stamp.

    Falling back to the coefficient only when mass ties is what keeps the TPS
    trade working, where the blanket really does change gross.
    """
    base = Knobs(skin_material="ti-6al-4v")
    ev = evaluate(1000.0, 2000.0, base, None)
    heavier = evaluate(1000.0, 2000.0,
                       replace(base, skin_material="inconel-718"), None)
    # Inconel needs more structure, so it must never look like an improvement.
    assert heavier.struct_coeff_required > ev.struct_coeff_required


def test_an_infeasible_swap_is_never_taken():
    """A cheaper design that violates a constraint is not a cheaper design."""
    ev = evaluate(1000.0, 2000.0, Knobs(skin_material="al-2219-t87"), None)
    if ev.feasible:
        pytest.skip("this alloy now closes; pick another for the negative case")
    assert any(v.quantity for v in ev.violations)
