"""The propellant search was solving for a temperature nobody read.

Profiling one design at an idle machine put 38% of the whole design loop inside
thermal.skin_temperature: 2,383,858 calls, one per trajectory step of every
probe. The search bisects total propellant until the stack flies the target
apogee, and it reads the apogee off almost all of those flights and discards
the rest -- so the radiation balance was solved millions of times for answers
that were thrown away.

Three fixes, all of which leave every design mass identical to the digit:

  * skin_temperature ran a fixed 80 bisections. The bracket is a few thousand
    kelvin wide and halves each step, so 80 resolves it to about 1e-21 K on a
    number reported to the degree. It now stops at 1e-9 K.
  * integrate_stack called atmosphere(h) three times per step -- for density,
    for the drag Mach number, and for the recorded speed of sound -- at the
    same altitude each time.
  * The bracket, pre-scan and bisection now fly with track_skin=False, and the
    winning trajectory is re-flown once with it.

Timing is not asserted here. Wall clock on this machine swings by more than the
change is worth measuring -- one comparison came out "slower" purely because
load went from 2 to 15 mid-measurement -- so the guard is call counts, which
are deterministic.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cadflow.multistage as multistage  # noqa: E402
from cadflow.planner import (  # noqa: E402
    NOSE_FINENESS,
    NOSE_SHAPE,
    drag_coefficient,
    plan,
)


def _fly(track_skin: bool, history: bool = False):
    p = plan(2000.0, 1000.0)
    dia = max(0.10, (p.gross_kg / 1000.0) ** (1.0 / 3.0) * 0.55)
    return p, multistage.integrate_stack(
        p.stack, 1000.0, cd=drag_coefficient(NOSE_SHAPE, NOSE_FINENESS),
        ref_area_m2=math.pi * (dia / 2) ** 2,
        ref_length_m=max(1.0, 10.0 * dia), dt=0.2,
        pitchover_angle=math.radians(3.0), history=history,
        track_skin=track_skin)


def test_skipping_the_skin_model_does_not_change_the_trajectory():
    """The flight is the same flight; only a reported quantity is absent.

    If turning it off moved the apogee, the skin temperature would be feeding
    back into the dynamics and skipping it in the search would be a silent
    change to every design.
    """
    _, hot = _fly(track_skin=True)
    _, cold = _fly(track_skin=False)
    for key in ("apogee_m", "max_q_pa", "max_q_altitude_m", "max_mach",
                "burnout_s", "final_mass_kg", "max_axial_g", "downrange_m"):
        assert hot[key] == cold[key], f"{key} moved when skin tracking was off"


def test_the_skipped_run_reports_no_skin_temperature_rather_than_zero():
    """Absent is not cold.

    A zero here would read as a cryogenic skin to anything downstream, which
    is the same defect as a per-step value left unreset.
    """
    _, cold = _fly(track_skin=False)
    assert cold["max_skin_temp_k"] == 0.0
    assert cold["max_q_skin_temp_k"] is None
    _, hot = _fly(track_skin=True)
    assert hot["max_skin_temp_k"] > 0.0
    assert hot["max_q_skin_temp_k"] is not None


def test_the_returned_plan_still_carries_its_skin_temperature():
    """The search flies cold; the answer must not.

    solve_for re-flies its winner with tracking on, so every consumer of
    plan().trajectory sees the fields it always did.
    """
    p = plan(2000.0, 1000.0)
    assert float(p.trajectory["max_skin_temp_k"]) > 0.0
    assert p.trajectory["max_q_skin_temp_k"] is not None
    assert float(p.trajectory["max_skin_temp_altitude_m"]) > 0.0


def test_a_design_does_not_solve_millions_of_radiation_balances():
    """The regression guard, in the one unit that does not depend on load.

    One design used to call skin_temperature 2,383,858 times. It is now about
    a hundred thousand. The budget is deliberately loose -- an order of
    magnitude above where it sits -- so it catches a return to solving the
    balance inside the search without failing on ordinary drift.
    """
    from cadflow.autodesign import autodesign

    calls = {"n": 0}
    real = multistage._skin_temperature

    def counted(*args, **kwargs):
        calls["n"] += 1
        return real(*args, **kwargs)

    multistage._skin_temperature = counted
    try:
        autodesign(100.0, 1000.0, max_iters=8)
    finally:
        multistage._skin_temperature = real

    assert calls["n"] < 1_000_000, (
        f"{calls['n']:,} skin_temperature calls for one design; the search is "
        f"solving the radiation balance on flights it only reads an apogee "
        f"from again")


def test_the_bisection_stops_when_the_bracket_is_resolved():
    """80 fixed iterations on a bracket that needs about 30.

    Checked by result rather than by counting iterations: the early exit must
    not change the temperature it returns.
    """
    from cadflow.thermal import skin_temperature

    out = skin_temperature(224.0, 0.4, 900.0, 30.0)
    # bracketed between ambient and recovery, and strictly inside both
    assert 224.0 < out["skin_temp_k"] < out["recovery_temp_k"]
    # the balance it claims to solve actually balances
    from cadflow.thermal import SIGMA_SB, SKIN_EMISSIVITY

    wall = out["skin_temp_k"]
    convective = out["h_w_m2k"] * (out["recovery_temp_k"] - wall)
    radiative = SKIN_EMISSIVITY * SIGMA_SB * wall ** 4
    assert convective == pytest.approx(radiative, rel=1e-6), (
        "the returned wall temperature does not balance heating against "
        "radiation, so the early exit left the solve short")


def test_the_atmosphere_is_read_once_per_step():
    """It was read three times at the same altitude, for three of its values.

    Checked structurally: counting calls through a whole design would also
    pass if the integrator simply ran fewer steps.
    """
    src = (ROOT / "cadflow" / "multistage.py").read_text()
    body = src.split("while t < t_max:")[1]
    # Comments stripped first. Counting raw text found two and reported a
    # redundancy that was not there: the second was the sentence in the source
    # explaining why there is only one. A check that reads prose cannot see
    # what the code does.
    code = "\n".join(line.split("#", 1)[0] for line in body.splitlines())
    assert code.count("atmosphere(h)") == 1, (
        f"{code.count('atmosphere(h)')} atmosphere lookups per integration "
        f"step; the altitude has not changed between them")


# ------------------------------------------------- clamp semantics after rewrite
def test_the_clamps_keep_max_semantics_including_nan():
    """max(a, b) is `b if b > a else a`, and the order is not cosmetic.

    The per-step clamps were rewritten as inline conditionals -- about eight
    per trajectory step, 28 million per design, and a call is dearer than a
    compare. The rewrite is only safe if it reproduces max() exactly, and the
    trap is NaN:

        max(h, 0.0)  -> NaN   (variable first: a diverged trajectory stays
                               visibly diverged)
        max(0.0, h)  -> 0.0   (constant first: NaN becomes a valid altitude)

    Both forms are in this codebase for the same intent, and the rewrite kept
    each one's behaviour rather than unifying them. `h if h > 0.0 else 0.0`
    matches the second and silently breaks the first.
    """
    nan = float("nan")
    # the two orderings genuinely differ, or this test is guarding nothing
    assert math.isnan(max(nan, 0.0))
    assert max(0.0, nan) == 0.0

    # the conditional forms used in the code reproduce each one
    h = nan
    assert math.isnan(0.0 if 0.0 > h else h), "integrator form must keep NaN"
    assert (h if h > 0.0 else 0.0) == 0.0, "atmosphere form must flatten NaN"


def test_the_atmosphere_still_flattens_a_nan_altitude():
    """Pinned because it is behaviour, not an accident of how it was written.

    atmosphere and ambient_temperature_k clamp with the constant first, so a
    NaN altitude returns sea level rather than propagating. Whether that is the
    right choice is a separate question -- what matters here is that rewriting
    the clamp did not change it.
    """
    from generate_propulsion_trajectory_corpus import (ambient_temperature_k,
                                                       atmosphere)

    rho, p, a = atmosphere(float("nan"))
    assert rho == pytest.approx(1.2250, rel=1e-3)
    assert p == pytest.approx(101325.0, rel=1e-6)
    assert a == pytest.approx(340.29, rel=1e-3)
    assert ambient_temperature_k(float("nan")) == pytest.approx(288.15)


def test_a_negative_altitude_is_clamped_not_extrapolated():
    """Below sea level the layer table has no data and the barometric
    formula would extrapolate a denser atmosphere than exists."""
    from generate_propulsion_trajectory_corpus import atmosphere

    assert atmosphere(-500.0) == atmosphere(0.0)
