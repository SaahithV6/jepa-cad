"""The speed of sound is not the temperature, though both are a few hundred.

``atmosphere(h)`` returns ``(density, pressure, speed of sound)`` and says so
in its docstring. cadflow.multistage unpacked the third value as ``t_amb`` and
handed it to ``skin_temperature``, whose first argument is ambient temperature
in Kelvin. So every skin temperature this project computed used about 300 where
about 224 belonged, and came out 45 to 70 K hot across the flight envelope.

Nothing looked wrong at any point, which is the whole difficulty: 300 m/s and
224 K are both "a few hundred" in SI units, so the resulting skin temperature
was plausible at every altitude. It fed the thermal gate, the TPS trade and
skin material selection -- conservative rather than dangerous, but buying
refractory alloys for heat that was not there.

The same mistake was then made again in the fin flutter call, by copying the
convention of the code beside it. That is the argument for a test that pins the
two apart by magnitude rather than for being careful next time.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from generate_propulsion_trajectory_corpus import (  # noqa: E402
    GAMMA_SOUND,
    R_AIR,
    ambient_temperature_k,
    atmosphere,
)

ALTITUDES = (0.0, 5_000.0, 9_800.0, 20_000.0, 40_000.0)


@pytest.mark.parametrize("h", ALTITUDES)
def test_the_third_value_is_a_speed_not_a_temperature(h):
    """Pinned by magnitude, because that is the only thing that separates them.

    Sea-level sound speed is 340 m/s; sea-level air is 288 K. At altitude the
    two diverge further, and confusing them is a 30% error that reads as
    reasonable.
    """
    _rho, _p, a = atmosphere(h)
    expected = math.sqrt(GAMMA_SOUND * R_AIR * ambient_temperature_k(h))
    assert a == pytest.approx(expected)


@pytest.mark.parametrize("h", ALTITUDES)
def test_temperature_and_sound_speed_are_never_interchangeable(h):
    """They must stay far enough apart that a swap cannot pass unnoticed."""
    _rho, _p, a = atmosphere(h)
    t = ambient_temperature_k(h)
    assert abs(a - t) > 30.0, (
        f"at {h/1000:.1f} km the speed of sound is {a:.1f} and the temperature "
        f"{t:.1f}; too close for a units error to be visible")


def test_sea_level_values_are_the_standard_ones():
    rho, p, a = atmosphere(0.0)
    assert ambient_temperature_k(0.0) == pytest.approx(288.15)
    assert a == pytest.approx(340.3, abs=1.0)
    assert p == pytest.approx(101325.0, rel=0.01)
    assert rho == pytest.approx(1.225, rel=0.02)


def test_the_temperature_profile_is_the_atmosphere_earth_has():
    """Lapse, isothermal tropopause, then the stratospheric rise.

    This asserted the profile was monotone and constant above 11 km forever,
    which was true of the crude model it was written against and is not true
    of the atmosphere. Ozone absorption warms the stratosphere back to 270.65
    K by 47 km -- a 54 K rise over the tropopause -- so a test demanding
    216.65 K at 40 km was pinning a model limitation as if it were physics.

    Monotonicity is a real property of the troposphere and is kept for it.
    """
    troposphere = [ambient_temperature_k(h)
                   for h in (0.0, 2_000.0, 5_000.0, 8_000.0, 11_000.0)]
    assert troposphere == sorted(troposphere, reverse=True)
    assert troposphere[0] == pytest.approx(288.15)
    assert troposphere[-1] == pytest.approx(216.65, abs=0.2)

    # isothermal from the tropopause to 20 km
    assert ambient_temperature_k(15_000.0) == pytest.approx(216.65, abs=0.2)
    assert ambient_temperature_k(20_000.0) == pytest.approx(216.65, abs=0.2)

    # then the ozone-driven rise, which the old profile denied existed
    assert ambient_temperature_k(32_000.0) > ambient_temperature_k(20_000.0)
    assert ambient_temperature_k(47_000.0) == pytest.approx(270.65, abs=1.0)
    assert ambient_temperature_k(40_000.0) == pytest.approx(250.35, abs=1.0)

    # and the mesosphere cools again
    assert ambient_temperature_k(71_000.0) < ambient_temperature_k(51_000.0)


def test_the_gas_law_holds_at_every_altitude():
    """The defect that the whole standard atmosphere was written to fix.

    The old model was rho = RHO0*exp(-h/H) and p = P0*exp(-h/H) on one scale
    height, which fixes p/rho at R*288.15 everywhere while the temperature
    profile returned 216.65 K above the tropopause. The two disagreed by
    exactly 288.15/216.65 = 1.330, so the model violated the ideal gas law by
    33% through the entire stratosphere -- density off by up to +95% and
    pressure by +148% against the 1976 tables.

    Nothing checked that the three values it returns describe the same air.
    """
    for h in range(0, 80_001, 1_000):
        rho, p, a = atmosphere(float(h))
        t = ambient_temperature_k(float(h))
        assert p / (rho * R_AIR * t) == pytest.approx(1.0, rel=1e-9), (
            f"at {h/1000:.0f} km the density, pressure and temperature are "
            f"not the same air")
        # the speed of sound must come from that same temperature
        assert a == pytest.approx(math.sqrt(1.4 * R_AIR * t), rel=1e-9)


def test_density_and_pressure_match_the_1976_tables():
    """A self-consistent atmosphere can still be the wrong one.

    The gas law above is satisfied by any isothermal atmosphere at any
    temperature, so it cannot tell whether this is Earth's. These are the
    published values at altitudes the vehicles actually fly through.
    """
    # altitude m: (density kg/m^3, pressure Pa)
    table = {0: (1.2250, 101325.0), 5_000: (0.73643, 54048.0),
             11_000: (0.36392, 22632.0), 20_000: (0.08891, 5474.9),
             30_000: (0.01841, 1197.0)}
    for h, (rho_ref, p_ref) in table.items():
        rho, p, _ = atmosphere(float(h))
        assert rho == pytest.approx(rho_ref, rel=0.01), f"density at {h} m"
        assert p == pytest.approx(p_ref, rel=0.01), f"pressure at {h} m"


def test_density_and_pressure_fall_monotonically():
    """Whatever the temperature does, these only ever decrease."""
    rhos = [atmosphere(float(h))[0] for h in range(0, 80_001, 2_000)]
    ps = [atmosphere(float(h))[1] for h in range(0, 80_001, 2_000)]
    assert rhos == sorted(rhos, reverse=True)
    assert ps == sorted(ps, reverse=True)
    assert all(x > 0.0 for x in rhos + ps), "no layer may reach zero or below"


def test_the_skin_temperature_model_is_given_kelvin():
    """The consumer that was wrong, checked against what it should produce.

    Passing the speed of sound instead of the temperature raises the computed
    skin temperature by tens of kelvin -- enough to change which alloy the
    design loop selects, since aluminium is rated to 420 K and titanium to 670.
    """
    from cadflow.thermal import skin_temperature

    h, v = 9_800.0, 800.0
    rho, _p, a = atmosphere(h)
    t = ambient_temperature_k(h)
    right = skin_temperature(t, rho, v, 4.0)["skin_temp_k"]
    wrong = skin_temperature(a, rho, v, 4.0)["skin_temp_k"]
    assert wrong > right + 40.0, (
        "the two inputs should give visibly different answers, or this test "
        "cannot detect the swap it exists for")
    assert right < wrong


def test_the_trajectory_reports_a_cooler_skin_than_the_bug_did():
    """End to end: the flown skin temperature uses ambient temperature.

    A regression here would not raise; it would quietly re-inflate every
    aeroheating number in the packet, so it is asserted against the physics
    rather than against a stored value.
    """
    from cadflow.planner import plan

    p = plan(400.0, 50.0)
    skin = float(p.trajectory.get("max_skin_temp_k") or 0.0)
    alt = float(p.trajectory.get("max_skin_temp_altitude_m") or 0.0)
    if skin <= 0:
        pytest.skip("no aeroheating in this trajectory")
    # The skin cannot be cooler than the air it is flying through.
    assert skin > ambient_temperature_k(alt)
    # And it must be a temperature, not a speed: a vehicle doing several
    # hundred m/s has a recovery temperature well above the sound speed there.
    assert skin > atmosphere(alt)[2]
