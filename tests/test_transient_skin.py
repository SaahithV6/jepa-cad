"""The skin never reaches the temperature the program designed against.

thermal.skin_temperature returns the radiation-equilibrium wall temperature --
where convective heating and radiative cooling balance if the vehicle sat at
that condition forever. Its own docstring says so, and says the vehicle "is
often not there long enough to reach it". Every consumer read it as the
temperature of the skin anyway.

It is not close. On the 1000 kg vehicle the equilibrium peak is 1010 K at
28.5 km, where the skin's thermal time constant is 174 s and the entire ascent
to that point takes 37 s. Integrating the lumped-capacitance heat balance over
the flown trajectory gives 512 K at the thickness the design carries, or 876 K
at minimum gauge.

That governed real decisions. autodesign gates skin material selection and
thermal protection on it, so the loop was reaching for refractory alloys and
blankets against a temperature roughly twice the flown one -- the same defect
as the speed-of-sound units error, and about twice the size.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cadflow.space_materials import (  # noqa: E402
    SPECIFIC_HEAT_J_KGK,
    specific_heat_j_kgk,
)
from cadflow.thermal import (  # noqa: E402
    LUMPED_BIOT_LIMIT,
    flown_skin_peak_k,
    skin_temperature,
    transient_skin_temperature,
)
from generate_propulsion_trajectory_corpus import (  # noqa: E402
    ambient_temperature_k,
    atmosphere,
)


def _flight(seconds: float, altitude_m: float, velocity_ms: float,
            dt: float = 0.2) -> list[dict]:
    """A vehicle held at one condition, so the answer is checkable by hand."""
    rho, p, _ = atmosphere(altitude_m)
    t_amb = ambient_temperature_k(altitude_m)
    n = int(seconds / dt)
    return [{"t_s": i * dt, "altitude_m": altitude_m, "velocity_ms": velocity_ms,
             "density_kg_m3": rho, "pressure_pa": p, "ambient_temp_k": t_amb,
             "q_pa": 0.5 * rho * velocity_ms ** 2, "skin_temp_k": None,
             "mach": 0.0, "mass_kg": 1.0, "stage_index": 0, "axial_g": 0.0}
            for i in range(n)]


# ------------------------------------------------------------- the physics
def test_held_long_enough_the_transient_reaches_equilibrium():
    """The two models have to agree in the limit where the old one is right.

    Equilibrium is the steady state of this ODE, so a vehicle parked at one
    condition for many time constants must converge to it. If it did not, the
    transient would be wrong rather than the equilibrium pessimistic.
    """
    alt, v = 10_000.0, 900.0
    eq = skin_temperature(ambient_temperature_k(alt), atmosphere(alt)[0], v,
                          30.0)["skin_temp_k"]
    out = transient_skin_temperature(
        _flight(4000.0, alt, v), areal_capacity_j_m2k=2700 * 0.003 * 900,
        length_m=30.0)
    assert out["peak_temp_k"] == pytest.approx(eq, rel=0.02)


def test_a_short_exposure_stays_far_below_equilibrium():
    """The defect, stated as a property.

    Thirty seconds at a condition whose time constant is minutes cannot bring
    the skin anywhere near its steady state.
    """
    alt, v = 28_000.0, 2_000.0
    eq = skin_temperature(ambient_temperature_k(alt), atmosphere(alt)[0], v,
                          30.0)["skin_temp_k"]
    out = transient_skin_temperature(
        _flight(30.0, alt, v), areal_capacity_j_m2k=2700 * 0.003 * 900,
        length_m=30.0)
    assert out["peak_temp_k"] < 0.7 * eq


def test_a_thicker_skin_runs_cooler():
    """Thermal mass is the whole mechanism, so this must be monotone."""
    hist = _flight(60.0, 12_000.0, 1_200.0)
    peaks = [transient_skin_temperature(
        hist, areal_capacity_j_m2k=2700 * t * 900, length_m=30.0)["peak_temp_k"]
        for t in (0.0008, 0.002, 0.004, 0.010)]
    assert peaks == sorted(peaks, reverse=True)


def test_the_skin_never_exceeds_its_recovery_temperature():
    """Nothing can heat past the gas that is heating it."""
    alt, v = 10_000.0, 1_500.0
    cond = skin_temperature(ambient_temperature_k(alt), atmosphere(alt)[0], v,
                            30.0)
    out = transient_skin_temperature(
        _flight(3000.0, alt, v), areal_capacity_j_m2k=2700 * 0.001 * 900,
        length_m=30.0)
    assert out["peak_temp_k"] <= cond["recovery_temp_k"] * 1.001


def test_a_skin_that_is_never_heated_stays_where_it_started():
    out = transient_skin_temperature(
        _flight(100.0, 200_000.0, 0.0), areal_capacity_j_m2k=7290.0,
        length_m=30.0, initial_temp_k=288.15)
    assert out["peak_temp_k"] == pytest.approx(288.15, abs=1.0)


# ---------------------------------------------------- honesty about validity
def test_lumped_capacitance_is_checked_rather_than_assumed():
    """A thick, low-conductivity wall has a gradient through it.

    Lumping it reports one temperature for a skin whose surface is hotter,
    which is the unsafe direction for a survival check.
    """
    hist = _flight(60.0, 10_000.0, 1_000.0)
    thin = transient_skin_temperature(
        hist, areal_capacity_j_m2k=2700 * 0.003 * 900, length_m=30.0,
        thickness_m=0.003, conductivity_w_mk=167.0)
    assert thin["max_biot"] < LUMPED_BIOT_LIMIT
    assert thin["lumped_valid"] is True

    thick = transient_skin_temperature(
        hist, areal_capacity_j_m2k=8000 * 0.030 * 500, length_m=30.0,
        thickness_m=0.030, conductivity_w_mk=16.0)
    assert thick["max_biot"] > LUMPED_BIOT_LIMIT
    assert thick["lumped_valid"] is False


def test_validity_is_unknown_rather_than_true_without_the_data():
    """No conductivity means the Biot number was never computed.

    Reporting True there would claim a check that did not run.
    """
    out = transient_skin_temperature(
        _flight(20.0, 10_000.0, 900.0), areal_capacity_j_m2k=7290.0,
        length_m=30.0)
    assert out["lumped_valid"] is None
    assert out["max_biot"] is None


def test_an_empty_or_massless_skin_returns_none():
    assert transient_skin_temperature([], areal_capacity_j_m2k=7290.0,
                                      length_m=30.0) is None
    assert transient_skin_temperature(_flight(10.0, 5_000.0, 500.0),
                                      areal_capacity_j_m2k=0.0,
                                      length_m=30.0) is None


# ------------------------------------------------------------- the catalogue
def test_specific_heat_exists_for_every_structural_family():
    """The catalogue had no specific heat at all, so there was no thermal mass."""
    for family in ("aluminum", "titanium", "steel", "superalloy", "copper"):
        assert specific_heat_j_kgk(family) > 0.0
        assert family in SPECIFIC_HEAT_J_KGK


def test_an_unknown_family_has_no_specific_heat_rather_than_a_default():
    """A guessed thermal mass would silently set the gate temperature."""
    assert specific_heat_j_kgk("unobtainium") is None


def test_the_values_are_in_the_right_order():
    """Aluminium holds far more heat per kilogram than the dense alloys."""
    assert (specific_heat_j_kgk("aluminum")
            > specific_heat_j_kgk("titanium")
            > specific_heat_j_kgk("steel")
            > specific_heat_j_kgk("superalloy")
            > specific_heat_j_kgk("copper"))


# ----------------------------------------------------------- end to end
def test_a_flown_vehicle_is_far_cooler_than_its_equilibrium_bound():
    from cadflow.planner import plan

    p = plan(2000.0, 1000.0)
    bound = float(p.trajectory["max_skin_temp_k"])
    out = flown_skin_peak_k(p, 1000.0, skin_material_id="al-6061-t6",
                            thickness_m=0.004)
    assert out is not None
    assert out["peak_temp_k"] < 0.7 * bound, (
        f"flown {out['peak_temp_k']:.0f} K against a {bound:.0f} K bound")


def test_minimum_gauge_is_the_conservative_choice():
    """The design loop does not know the wall thickness when it decides.

    A thinner skin is less thermal mass and so a hotter answer, so minimum
    gauge cannot understate the temperature the way a guessed thickness could.
    """
    from cadflow.planner import plan

    p = plan(2000.0, 1000.0)
    thin = flown_skin_peak_k(p, 1000.0, skin_material_id="al-6061-t6",
                             thickness_m=0.0008)
    thick = flown_skin_peak_k(p, 1000.0, skin_material_id="al-6061-t6",
                              thickness_m=0.004)
    assert thin["peak_temp_k"] > thick["peak_temp_k"]


def test_a_material_with_no_specific_heat_gets_no_transient():
    """Refusing beats a fallback: this number decides the thermal gate."""
    from cadflow.planner import plan

    p = plan(2000.0, 1000.0)
    assert flown_skin_peak_k(p, 1000.0, skin_material_id="nonexistent-alloy",
                             thickness_m=0.003) is None


def test_the_design_loop_gates_on_the_flown_temperature():
    """The fix that matters: the report and the decision must agree.

    Correcting the packet while autodesign still read the bound would leave
    the number that decides the design untouched -- the defect this codebase
    keeps producing.
    """
    from cadflow.autodesign import Knobs, evaluate

    ev = evaluate(1000.0, 2000.0, Knobs(skin_material="al-6061-t6"), None)
    assert ev.skin_temp_is_transient is True
    assert ev.skin_temp_k < ev.skin_temp_equilibrium_k
    assert ev.skin_temp_equilibrium_k > 0.0


def test_a_caller_cap_below_a_surviving_alloy_is_a_violation_not_a_blanket():
    """"No upgrade available" meant two different things.

    coolest_capable_material returns None both when nothing in the catalogue
    survives and when the current skin already does. The last-resort branch
    treated them alike, so a caller asking Inconel-718 -- rated 920 K -- to
    stay under 300 K got a 5.5 kg aerogel blanket sized for it with use_tps
    False. The alloy survives its own airflow; the cap is the caller's.
    """
    from cadflow.autodesign import Knobs, evaluate

    ev = evaluate(1000.0, 2000.0, Knobs(skin_material="inconel-718"),
                  {"skin_temp_k": 300.0})
    assert ev.skin_limit_k == pytest.approx(300.0)
    if ev.skin_temp_k > 300.0:
        assert any("skin" in v.quantity.lower() or "peak skin" in v.quantity
                   for v in ev.violations), (
            "a cap the design does not meet must be reported")
        assert not ev.tps, (
            "thermal protection was sized without use_tps being asked for")
