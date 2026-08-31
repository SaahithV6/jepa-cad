"""Every design knob, checked for whether the loop can actually move it.

The same defect turned up four times: a repair moves a knob the direction a
violation pushes it, and nothing asks afterwards whether the design still needs
the fix. The skin material, the stage count, the structural coefficient and
thermal protection could each only move one way. This file finishes the audit
and pins what it found, so a knob added later is checked rather than assumed.

    chamber_bar    two-way already -- two thermal constraints pull it in
                   opposite directions and between them define a window
    skin_material  fixed by _right_size_material
    max_stages     downward-only writes, but no converged design carries a cap
                   and uncapping changes nothing; latent, not live
    struct_coeff   fixed by _right_size_structure
    use_tps        fixed by _trade_thermal_protection
    nose_shape     already a real choice: every shape with a measured CFD
                   factor is flown and ranked on gross mass
    twr_by_stage   one-way, but peak axial g is a binding constraint so it
                   lands near where it belongs; recorded, not repaired
    of_ratio       a knob with no hand on it at all -- fixed here
"""

from __future__ import annotations

import sys
from dataclasses import fields, replace
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cadflow.autodesign import (  # noqa: E402
    _OF_RATIO_TRIALS,
    Knobs,
    _charged_mass,
    _choose_of_ratio,
    autodesign,
    evaluate,
)
from cadflow.combustion import REFERENCE  # noqa: E402


@pytest.fixture(scope="module")
def designs():
    return {(p, a): autodesign(p, a, max_iters=8)
            for p, a in ((1000.0, 2000.0), (100.0, 1000.0), (5.0, 4000.0))}


# --------------------------------------------------------------- of_ratio
def test_the_loop_can_move_the_mixture_ratio(designs):
    """It could not. of_ratio was declared, documented and plumbed, and no
    step ever assigned it -- so every vehicle this project designed flew the
    catalogue value because nothing was able to choose anything else."""
    chosen = [r["knobs"].of_ratio for r in designs.values()]
    assert any(o is not None for o in chosen), (
        "no mission moved the mixture ratio; the knob is unreachable again")


def test_the_chosen_ratio_is_lighter_than_the_catalogue_one(designs):
    for (payload, apogee), result in designs.items():
        knobs, ev = result["knobs"], result["evaluation"]
        if knobs.of_ratio is None:
            continue
        catalogue = evaluate(payload, apogee, replace(knobs, of_ratio=None),
                             None)
        if not catalogue.feasible:
            continue
        assert _charged_mass(ev) <= _charged_mass(catalogue) * 1.001, (
            f"{payload} kg to {apogee} km chose O/F {knobs.of_ratio:.3f} and "
            f"came out heavier than the catalogue value")


def test_the_trials_are_relative_to_the_propellant():
    """A fixed list of ratios would be meaningless for most propellants.

    The catalogue runs from 1.9 for N2O4/MMH to 5.5 for LOX/LH2, so absolute
    candidates tuned for kerosene would be far outside the flammable range of
    hydrogen.
    """
    assert all(0.5 < f < 2.0 for f in _OF_RATIO_TRIALS), (
        "these are multipliers, not ratios")
    assert 1.0 not in _OF_RATIO_TRIALS, (
        "the catalogue value is the incumbent; trying it again is wasted work")
    # both directions, because which one wins depends on the vehicle
    assert any(f < 1.0 for f in _OF_RATIO_TRIALS)
    assert any(f > 1.0 for f in _OF_RATIO_TRIALS)
    spread = {p: (REFERENCE[p][0] * min(_OF_RATIO_TRIALS),
                  REFERENCE[p][0] * max(_OF_RATIO_TRIALS))
              for p in REFERENCE}
    assert spread["lox_lh2"][0] > spread["lox_rp1"][1], (
        "fixture: hydrogen and kerosene ranges must not overlap, or this "
        "proves nothing about relative candidates")


def test_an_unknown_propellant_gets_no_choice_rather_than_a_guess():
    """A ratio invented for a propellant with no reference is not a choice."""
    knobs = Knobs(propellant="unobtainium_ice")
    ev = evaluate(1000.0, 2000.0, Knobs(), None)
    assert _choose_of_ratio(1000.0, 2000.0, knobs, ev, None) is None


def test_a_ratio_is_only_taken_when_it_is_lighter():
    knobs = Knobs()
    ev = evaluate(1000.0, 2000.0, knobs, None)
    out = _choose_of_ratio(1000.0, 2000.0, knobs, ev, None)
    if out is None:
        return
    trial, got = out
    assert got.feasible
    assert _charged_mass(got) < _charged_mass(ev)
    assert trial.of_ratio != knobs.of_ratio


def test_the_density_impulse_hypothesis_is_not_assumed():
    """The Knobs docstring argues peak density impulse should beat peak Isp
    here, because tanks are sized by surface area at minimum gauge rather than
    by pressure. Measured on the 1000 kg vehicle it is wrong -- 2.56 comes out
    heavier than either -- which is why this sweeps instead of reasoning.

    Asserted as "the loop does not simply pick 2.56", not as a claim about
    which ratio wins, because that is the vehicle's business and moves.
    """
    result = autodesign(1000.0, 2000.0, max_iters=8)
    chosen = result["knobs"].of_ratio
    if chosen is None:
        pytest.skip("this mission kept the catalogue ratio")
    assert chosen < 2.5, (
        f"chose O/F {chosen:.3f}; if the density-impulse optimum now wins, "
        f"the docstring's reasoning should be revisited rather than left "
        f"contradicted")


# ------------------------------------------------------------- max_stages
def test_no_converged_design_carries_a_stage_cap(designs):
    """max_stages is written only downward, which is the shape of the defect
    fixed three times elsewhere -- but it is latent here.

    The caps exist inside stage-drop trials, and a cap that wins encodes a
    decision that was measured rather than assumed. If a converged design ever
    does carry one, uncapping should be checked the way the others were.
    """
    for (payload, apogee), result in designs.items():
        cap = result["knobs"].max_stages
        if cap is None:
            continue
        uncapped = evaluate(payload, apogee,
                            replace(result["knobs"], max_stages=None), None)
        if not uncapped.feasible:
            continue
        assert _charged_mass(uncapped) >= _charged_mass(
            result["evaluation"]) - 1e-6, (
            f"{payload} kg to {apogee} km is capped at {cap} stages and is "
            f"lighter without the cap; max_stages needs a way back up")


# ------------------------------------------------------------- nose_shape
def test_the_nose_shape_is_chosen_from_every_measured_candidate():
    """Already a real choice rather than a one-way repair, and it must stay
    one: the chooser starts from the incumbent and ranks on gross mass, so a
    shape only wins by weighing less."""
    from cadflow.wave_drag import CFD_FOREBODY_FACTOR

    assert len(CFD_FOREBODY_FACTOR) >= 2, (
        "a chooser with one candidate is not a choice")
    result = autodesign(1000.0, 2000.0, max_iters=8)
    assert result["knobs"].nose_shape in CFD_FOREBODY_FACTOR


# --------------------------------------------------------------- coverage
def test_every_knob_is_named_in_this_audit():
    """A knob added later must not slip through unaudited.

    The failure this guards is a new design variable being declared, plumbed
    and never given a step that moves it -- which is exactly what happened to
    of_ratio, for long enough that it shipped in every packet.
    """
    audited = {
        "chamber_bar", "twr_by_stage", "propellant", "struct_coeff",
        "skin_material", "nose_shape", "of_ratio", "use_tps", "max_stages",
    }
    declared = {f.name for f in fields(Knobs)}
    assert declared <= audited, (
        f"unaudited knob(s): {sorted(declared - audited)}. Check whether any "
        f"step actually assigns them, and add them here either way.")
