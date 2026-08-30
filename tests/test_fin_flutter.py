"""Fin flutter, the failure mode that destroys a fin nothing is wrong with.

Every other structural check in this project asks whether a part carries its
load. Flutter does not care about load: above a critical airspeed the fin's
bending and torsion modes couple through the airflow and it departs in under a
second, whatever its stress margins are.

It was missing in a telling way. physics_targets declares flutter_margin as a
training target with bounds 1.15 to 2.0 and one of the heaviest conditioning
weights in the table, and nothing in the repository computed it -- the corpus
values come from hashing a part fingerprint and interpolating between those
bounds. The packet analysed fin stress and fin modes and then described modal
analysis as "the quantity a flutter assessment starts from", which is where it
stopped.

The magnitude tests here are the ones that matter. The first implementation had
the scaling law exactly right -- doubling thickness moved the boundary by
2^1.5 -- while being wrong by a factor of sixty, because it used the (P/P0)
form of the criterion, which leaves G/denominator carrying units of pressure. A
formula that behaves sensibly is not the same as a formula that is right, and
only a known magnitude catches the difference.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cadflow.fin_flutter import (  # noqa: E402
    REQUIRED_MARGIN,
    aspect_ratio,
    check,
    flutter_speed_ms,
    minimum_thickness_m,
    shear_modulus_pa,
    speed_of_sound_ms,
)

#: A 6061-T6 fin: 100 mm span, 150 mm root, 75 mm tip, at sea level.
FIN = dict(span_m=0.10, root_chord_m=0.15, tip_chord_m=0.075,
           shear_modulus_pa=25.9e9, ambient_pressure_pa=101325.0,
           temperature_k=288.15)


def test_the_shear_modulus_is_the_isotropic_one():
    """G = E / 2(1+v). 6061-T6 at 68.9 GPa and 0.33 gives about 25.9 GPa."""
    assert shear_modulus_pa(68.9e9, 0.33) == pytest.approx(25.9e9, rel=0.01)


def test_the_speed_of_sound_is_right_at_sea_level():
    assert speed_of_sound_ms(288.15) == pytest.approx(340.3, abs=1.0)


def test_the_aspect_ratio_is_the_panel_one():
    """b^2/S for a single cantilever panel, not a wing-style full span."""
    # S = 0.5 * (0.15 + 0.075) * 0.10 = 0.01125; AR = 0.01/0.01125
    assert aspect_ratio(0.10, 0.15, 0.075) == pytest.approx(0.8889, rel=1e-3)


def test_a_thin_aluminium_fin_flutters_in_the_transonic_range():
    """The magnitude check that catches a dimensionally wrong criterion.

    A 1.5 mm 6061 fin of these proportions should flutter around Mach 1 at sea
    level -- which is exactly why thin fins are the classic sounding-rocket
    failure. The first implementation put it at 20,458 m/s.
    """
    v = flutter_speed_ms(thickness_m=0.0015, **FIN)
    mach = v / speed_of_sound_ms(288.15)
    assert 0.6 < mach < 1.8, f"1.5 mm fin flutters at Mach {mach:.2f}"


def test_a_very_thin_fin_flutters_subsonically():
    """1 mm is not safe, and the criterion has to say so.

    A model that only ever returns supersonic boundaries would pass every
    vehicle this program designs and be useless.
    """
    v = flutter_speed_ms(thickness_m=0.001, **FIN)
    assert v < speed_of_sound_ms(288.15)


def test_flutter_speed_goes_as_the_three_halves_power_of_thickness():
    """The scaling that makes the check actionable.

    Geometry dominates: doubling thickness buys 2^1.5, while the square root on
    shear modulus means doubling stiffness buys only 41%. That is why the
    packet reports a thickness requirement and not an alloy change.
    """
    thin = flutter_speed_ms(thickness_m=0.003, **FIN)
    thick = flutter_speed_ms(thickness_m=0.006, **FIN)
    assert thick / thin == pytest.approx(2 ** 1.5, rel=1e-6)


def test_material_stiffness_only_buys_a_square_root():
    quadrupled = dict(FIN, shear_modulus_pa=4 * FIN["shear_modulus_pa"])
    assert (flutter_speed_ms(thickness_m=0.003, **quadrupled)
            / flutter_speed_ms(thickness_m=0.003, **FIN)) == pytest.approx(2.0)


def test_the_boundary_rises_with_altitude():
    """Vf goes as 1/sqrt(P), so thin air is safer for a given speed."""
    low = flutter_speed_ms(thickness_m=0.002, **FIN)
    high = flutter_speed_ms(thickness_m=0.002,
                            **dict(FIN, ambient_pressure_pa=26500.0,
                                   temperature_k=223.0))
    assert high > low


def test_a_zero_thickness_fin_is_refused_rather_than_returned():
    """No torsional stiffness is not a very low flutter speed, it is no fin."""
    with pytest.raises(ValueError):
        flutter_speed_ms(thickness_m=0.0, **FIN)


def test_a_zero_area_fin_has_no_aspect_ratio():
    with pytest.raises(ValueError):
        aspect_ratio(0.0, 0.0, 0.0)


@pytest.mark.parametrize("speed", [200.0, 300.0, 400.0, 800.0])
def test_the_minimum_thickness_inverts_the_criterion_exactly(speed):
    """The inversion has to round-trip, or the requirement is a guess.

    This is the number the packet publishes as a design requirement, so it must
    reproduce exactly the margin it claims rather than approximately.
    """
    t = minimum_thickness_m(flown_speed_ms=speed, **FIN)
    v = flutter_speed_ms(thickness_m=t, **FIN)
    assert v / speed == pytest.approx(REQUIRED_MARGIN, rel=1e-9)


def test_a_faster_vehicle_needs_a_thicker_fin():
    thicknesses = [minimum_thickness_m(flown_speed_ms=s, **FIN)
                   for s in (200.0, 400.0, 800.0)]
    assert thicknesses == sorted(thicknesses)


def test_check_reports_a_thin_fin_as_unsafe():
    r = check(span_m=0.10, root_chord_m=0.15, tip_chord_m=0.075,
              thickness_m=0.001, youngs_modulus_pa=68.9e9, poisson=0.33,
              flown_speed_ms=400.0, ambient_pressure_pa=101325.0,
              temperature_k=288.15)
    assert r.safe is False
    assert r.margin < 1.0
    assert "flutter regime" in r.note


def test_check_reports_a_thick_fin_as_safe():
    r = check(span_m=0.10, root_chord_m=0.15, tip_chord_m=0.075,
              thickness_m=0.006, youngs_modulus_pa=68.9e9, poisson=0.33,
              flown_speed_ms=400.0, ambient_pressure_pa=101325.0,
              temperature_k=288.15)
    assert r.safe is True
    assert r.margin >= REQUIRED_MARGIN


def test_a_margin_between_one_and_the_requirement_is_not_a_pass():
    """Flutter has no graceful failure, so clearing it barely is not clearing it.

    Below the boundary a fin departs rather than deflecting further, which is
    why a margin that would be comfortable for a stress check is not one here.
    """
    lo, hi = 0.001, 0.010
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        r = check(span_m=0.10, root_chord_m=0.15, tip_chord_m=0.075,
                  thickness_m=mid, youngs_modulus_pa=68.9e9, poisson=0.33,
                  flown_speed_ms=400.0, ambient_pressure_pa=101325.0,
                  temperature_k=288.15)
        if r.margin < 1.05:
            lo = mid
        else:
            hi = mid
    r = check(span_m=0.10, root_chord_m=0.15, tip_chord_m=0.075,
              thickness_m=0.5 * (lo + hi), youngs_modulus_pa=68.9e9,
              poisson=0.33, flown_speed_ms=400.0,
              ambient_pressure_pa=101325.0, temperature_k=288.15)
    assert 1.0 <= r.margin < REQUIRED_MARGIN
    assert r.safe is False, "a margin inside the requirement must not read safe"
    assert "not a pass" in r.note


def test_the_flight_fin_thickness_is_a_designed_quantity():
    """It is 2% of exposed span with a 3 mm floor, and it is weighed.

    The packet reported this as unverified and said the program does not size
    flight fin thickness. build_assembly had been drawing every fin at this
    rule and weighing them -- 151 kg apiece on the 21 t vehicle -- while the
    rule sat inline where no check could read it. Naming it is what let the
    flutter check compare against the fin that exists rather than declare the
    question open.
    """
    from cadflow.assembly import (FIN_THICKNESS_FLOOR_MM,
                                  FIN_THICKNESS_FRACTION, fin_thickness_m,
                                  fin_thickness_mm)

    assert fin_thickness_mm(1569.8) == pytest.approx(31.396)
    assert fin_thickness_mm(50.0) == FIN_THICKNESS_FLOOR_MM
    assert FIN_THICKNESS_FRACTION == 0.02
    # the SI wrapper must agree with the millimetre one
    assert fin_thickness_m(1.5698) == pytest.approx(0.031396)


def test_the_built_fin_clears_flutter_on_the_vehicles_designed_here():
    """The comparison the packet now makes, on real geometry.

    2% of span grows faster with vehicle size than the flutter requirement
    does, so a bigger vehicle is not in more danger -- which is worth pinning,
    because the opposite would mean the rule stops working exactly where the
    dynamic pressure is highest.
    """
    from cadflow.assembly import fin_thickness_m

    for span_m, root_chord_m, speed in ((1.5698, 1.5178, 758.0),
                                        (1.1066, 1.1719, 712.0)):
        built = fin_thickness_m(span_m)
        needed = minimum_thickness_m(
            span_m=span_m, root_chord_m=root_chord_m,
            tip_chord_m=root_chord_m * 0.5,
            shear_modulus_pa=shear_modulus_pa(218e9, 0.3),
            flown_speed_ms=speed, ambient_pressure_pa=30_200.0,
            temperature_k=224.0)
        assert built >= needed, (
            f"a {span_m*1000:.0f} mm span fin is built {built*1000:.1f} mm "
            f"thick and needs {needed*1000:.1f} mm")
