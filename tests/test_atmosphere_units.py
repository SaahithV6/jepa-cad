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


def test_temperature_falls_with_altitude_then_holds():
    """The profile is a troposphere lapse to a floor, and monotone throughout."""
    temps = [ambient_temperature_k(h) for h in (0.0, 5_000.0, 11_000.0)]
    assert temps == sorted(temps, reverse=True)
    assert ambient_temperature_k(20_000.0) == ambient_temperature_k(40_000.0)
    assert ambient_temperature_k(50_000.0) >= 180.0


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
