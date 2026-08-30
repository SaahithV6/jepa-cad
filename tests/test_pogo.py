"""The longitudinal mode, and the feed-system band it forbids.

assembly_modes computed bending modes and nothing else, and bending is not the
mode that has destroyed vehicles by coupling with the propulsion system.

Pogo is a closed loop: the stack oscillates axially, that acceleration
modulates the pressure at the pump inlet, the modulated inlet pressure
modulates thrust, and the modulated thrust drives the axial oscillation. It
closes when the first longitudinal structural mode sits near a feed-system
mode. Gemini-Titan and the Saturn V S-IC both flew with it, and both were
fixed by retuning the feed system rather than the structure.

The frequency that closes that loop was never computed here, so nothing could
be compared against it.

It is reported as a band the feed system must avoid rather than as a verdict,
because this program designs no feed lines: line length, diameter and
accumulator compliance set the other frequency and none of them exists in this
model. That is the same shape as the fin flutter check, which reports a
required thickness instead of a margin it has no input for.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cadflow.assembly_modes import (  # noqa: E402
    POGO_SEPARATION_FACTOR,
    pogo_exclusion_band_hz,
    vehicle_axial_mode_hz,
)

E_AL = 68.9e9
RHO_AL = 2700.0


def _tube(length_m: float, radius_m: float = 0.2, wall_m: float = 0.002) -> dict:
    """A uniform aluminium tube, whose axial mode has a closed form."""
    mu = RHO_AL * (2.0 * math.pi * radius_m * wall_m)
    return {"length_m": length_m, "radius_m": radius_m,
            "section_extents": [("body", 0.0, length_m, mu * length_m)]}


def test_a_uniform_tube_matches_the_closed_form():
    """EA/m' reduces to E/rho for a uniform shell, so f1 = (1/2L) sqrt(E/rho).

    The magnitude check, not just the trend. A formula that scales correctly
    while being wrong by a constant is the failure the fin flutter model
    nearly shipped with, and only a known answer catches it.
    """
    got = vehicle_axial_mode_hz(_tube(6.0), youngs_pa=E_AL, wall_m=0.002)
    want = (1.0 / (2.0 * 6.0)) * math.sqrt(E_AL / RHO_AL)
    assert got == pytest.approx(want, rel=1e-9)


def test_the_implied_bar_speed_is_aluminium():
    """sqrt(E/rho) is a material property with a known value.

    About 5050 m/s for aluminium. If this drifts, the modulus and density have
    stopped describing the same material.
    """
    assert math.sqrt(E_AL / RHO_AL) == pytest.approx(5050.0, rel=0.01)


def test_a_longer_vehicle_has_a_lower_axial_mode():
    short = vehicle_axial_mode_hz(_tube(6.0), youngs_pa=E_AL, wall_m=0.002)
    long = vehicle_axial_mode_hz(_tube(12.0), youngs_pa=E_AL, wall_m=0.002)
    assert long == pytest.approx(short / 2.0, rel=1e-9)


def test_the_axial_mode_is_far_above_the_bending_mode():
    """Axial and bending are different modes and must not be confused.

    A rod is enormously stiffer along its axis than across it, so the two
    should differ by orders of magnitude. If they came out close, one of them
    is being computed with the wrong stiffness.
    """
    from cadflow.assembly_modes import vehicle_bending_modes

    tube = _tube(6.0)
    axial = vehicle_axial_mode_hz(tube, youngs_pa=E_AL, wall_m=0.002)
    bending = vehicle_bending_modes(
        tube, youngs_pa=E_AL, wall_m=0.002).first_bending_hz
    assert axial > 5.0 * bending, (
        f"axial {axial:.1f} Hz against bending {bending:.1f} Hz; a rod is much "
        f"stiffer along its axis than across it")


def test_a_vehicle_without_a_mass_distribution_is_refused():
    """No mass distribution is not a frequency of zero."""
    with pytest.raises(ValueError):
        vehicle_axial_mode_hz({"length_m": 6.0, "radius_m": 0.2},
                              youngs_pa=E_AL, wall_m=0.002)


@pytest.mark.parametrize("bad", [
    {"length_m": 0.0, "radius_m": 0.2},
    {"length_m": 6.0, "radius_m": 0.0},
])
def test_degenerate_geometry_is_refused(bad):
    veh = dict(bad, section_extents=[("body", 0.0, 1.0, 10.0)])
    with pytest.raises(ValueError):
        vehicle_axial_mode_hz(veh, youngs_pa=E_AL, wall_m=0.002)


def test_a_zero_wall_is_refused():
    with pytest.raises(ValueError):
        vehicle_axial_mode_hz(_tube(6.0), youngs_pa=E_AL, wall_m=0.0)


def test_the_exclusion_band_brackets_the_mode():
    band = pogo_exclusion_band_hz(220.0)
    assert band[0] < 220.0 < band[1]
    assert band[0] == pytest.approx(220.0 / POGO_SEPARATION_FACTOR)
    assert band[1] == pytest.approx(220.0 * POGO_SEPARATION_FACTOR)


def test_the_band_is_a_factor_not_a_percentage():
    """Both frequencies move through the burn as propellant drains.

    A few percent either side would be a band that the vehicle walks out of on
    its way uphill, which is why suppression is a detuning problem rather than
    a damping one.
    """
    assert POGO_SEPARATION_FACTOR >= 1.5
    lo, hi = pogo_exclusion_band_hz(100.0)
    assert hi / lo >= 2.25


def test_a_nonsense_frequency_is_refused_rather_than_banded():
    for bad in (0.0, -10.0):
        with pytest.raises(ValueError):
            pogo_exclusion_band_hz(bad)
    with pytest.raises(ValueError):
        pogo_exclusion_band_hz(100.0, factor=0.0)
