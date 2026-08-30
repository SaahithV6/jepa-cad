"""The engine is sized by the thrust it makes, not the load the shells carry.

``required_struct_coeff`` computes one number and used it for both. It takes
the mass at ignition and multiplies by the peak axial acceleration, which is a
defensible upper bound for the shells -- they must survive the worst axial load
-- and simply the wrong number for the engine, because peak g arrives at
burnout when most of that mass has gone, while the engine produces its liftoff
thrust throughout.

On the 50 kg to 400 km vehicle those differ by 3.42x: 52.9 kN of shell load
against 15.5 kN of flown thrust. The engine is 85% of the structural mass, so
the coefficient came out at 0.2896 where the same vehicle sized on real thrust
gives 0.1280.

That matters beyond tidiness. The structural coefficient carries the largest
elasticity of any assumed input on apogee, and the packet has been reporting
its own vehicles as sitting "above the flown range 0.036-0.118, by 98%" and
explaining it as an effect of their small size. The corrected values land just
above the flown range, which is where vehicles far smaller than anything in the
reference set should sit -- so the explanation was covering for a modelling
error rather than describing one.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cadflow.flown_envelope import flown_coefficients  # noqa: E402
from cadflow.planner import plan, required_struct_coeff  # noqa: E402
from cadflow.structural_sizing import (  # noqa: E402
    ENGINE_THRUST_TO_WEIGHT,
    stage_structural_mass,
)

SHELL_LOAD_N = 52_946.0
ENGINE_THRUST_N = 15_474.0


def _engine(parts: list[dict]) -> dict:
    return next(p for p in parts if p["name"] == "engine")


def test_engine_thrust_defaults_to_the_shell_load():
    """Backwards compatible: an unaware caller gets exactly what it got before."""
    _t, parts = stage_structural_mass(258.6, 0.194, SHELL_LOAD_N)
    assert _engine(parts)["thrust_n"] == pytest.approx(SHELL_LOAD_N)


def test_a_separate_engine_thrust_is_used_for_the_engine_only():
    total_a, parts_a = stage_structural_mass(258.6, 0.194, SHELL_LOAD_N)
    total_b, parts_b = stage_structural_mass(
        258.6, 0.194, SHELL_LOAD_N, engine_thrust_n=ENGINE_THRUST_N)
    assert _engine(parts_b)["thrust_n"] == pytest.approx(ENGINE_THRUST_N)
    assert total_b < total_a
    # the shells are untouched: only the engine row moved
    shells_a = {p["name"]: p["mass_kg"] for p in parts_a if p["name"] != "engine"}
    shells_b = {p["name"]: p["mass_kg"] for p in parts_b if p["name"] != "engine"}
    assert shells_a == shells_b


def test_engine_mass_follows_the_thrust_it_is_given():
    """T/W is the whole model, so mass must be exactly thrust/(g0 T/W)."""
    _t, parts = stage_structural_mass(
        258.6, 0.194, SHELL_LOAD_N, engine_thrust_n=ENGINE_THRUST_N)
    expected = ENGINE_THRUST_N / (9.80665 * ENGINE_THRUST_TO_WEIGHT)
    assert _engine(parts)["mass_kg"] == pytest.approx(expected)


def test_the_engine_dominates_the_structural_mass():
    """Why the wrong thrust mattered so much.

    If this ever stops being true the fix above becomes a detail, and somebody
    should know that rather than assume the engine still governs.
    """
    total, parts = stage_structural_mass(
        258.6, 0.194, SHELL_LOAD_N, engine_thrust_n=ENGINE_THRUST_N)
    assert _engine(parts)["mass_kg"] / total > 0.5


@pytest.mark.parametrize("mission", [(400.0, 50.0), (800.0, 50.0),
                                     (300.0, 100.0)])
def test_the_solved_coefficient_is_near_flown_hardware(mission):
    """The independent corroboration that the correction is right.

    These vehicles are far smaller than anything in the reference set -- no
    flown stage below 10,200 kg wet against a few hundred kg here -- so they
    should sit a little above the flown band, not at twice its top. Before the
    correction they read 0.21 to 0.29 against a flown range topping out at
    0.118.
    """
    apogee, payload = mission
    coeff = required_struct_coeff(plan(apogee, payload))
    hi = max(c for _name, c, _src in flown_coefficients())
    assert coeff > 0.0
    assert coeff < 2.0 * hi, (
        f"{payload:.0f} kg to {apogee:.0f} km solves to {coeff:.4f}, more than "
        f"twice the heaviest flown stage at {hi:.3f}")


def test_shell_sizing_still_uses_the_worst_axial_load():
    """The conservatism that was correct must survive the correction.

    Only the engine changed. A heavier shell load must still give heavier
    shells, or the fix quietly removed a real margin.
    """
    light = stage_structural_mass(258.6, 0.194, 10_000.0,
                                  engine_thrust_n=ENGINE_THRUST_N)[1]
    heavy = stage_structural_mass(258.6, 0.194, 100_000.0,
                                  engine_thrust_n=ENGINE_THRUST_N)[1]
    light_shell = sum(p["mass_kg"] for p in light if p["name"] != "engine")
    heavy_shell = sum(p["mass_kg"] for p in heavy if p["name"] != "engine")
    assert heavy_shell > light_shell
    # and the engine did not move with it
    assert _engine(light)["mass_kg"] == pytest.approx(_engine(heavy)["mass_kg"])


def test_the_attribution_note_agrees_with_its_own_table():
    """The sentence must not name a leader the numbers contradict.

    It computed the dominant term for its first clause and then asserted "and
    it is the single largest term" about the engine regardless. A packet
    printed "shell is 37% of stage structure. The engine ... is the single
    largest term" directly above a table showing the engine at 27%, the
    smallest of the three.
    """
    from cadflow.structural_sizing import coefficient_attribution

    # a vehicle where the engine does not lead
    a = coefficient_attribution(258.6, 0.60, 3_000.0)
    assert a["dominant"] != "engine"
    assert "single largest term" not in a["note"], (
        "the note claims the engine leads while the terms say otherwise")
    assert a["dominant"] in a["note"]


def test_the_note_still_says_so_when_the_engine_does_lead():
    """The fix must not have removed a true statement along with the false one."""
    from cadflow.structural_sizing import coefficient_attribution

    a = coefficient_attribution(258.6, 0.194, 15_474.0)
    assert a["dominant"] == "engine"
    assert "single largest term" in a["note"]
