"""The angle of attack at max-Q is not a choice, it is what the wind does.

The packet sizes fin loads and gimbal authority from DESIGN_ALPHA_RAD, a
stated five degrees whose own comment calls it an assumption. It is also what
sets the normal force on the nose and fins, the bending moment through the
vehicle, and the gimbal angle needed to trim -- so if the real incidence is
larger, all of those are understated together and in the same proportion.

A vehicle climbing at V through a crosswind W flies at atan(W/V) whatever its
guidance intends, and the worst winds sit between 9 and 14 km. These vehicles
reach max-Q at 9.8 km, which is not a coincidence: max-Q happens where the
vehicle is fast and the air still thick, and the jet stream is in the same
band. At 597 m/s in a 75 m/s wind that is 7.2 degrees, so the loads are about
40% larger than the assumption allows.

Wind speed is a launch-site and season input rather than a property of the
vehicle, so these tests pin the relationship and the classification, never a
verdict about a particular site.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from cadflow.wind_loads import (  # noqa: E402
    DESIGN_WIND_MS,
    angle_of_attack_rad,
    incidence_at_max_q,
    required_wind_for,
)
from scripts.plan_and_verify import (  # noqa: E402
    DESIGN_ALPHA_RAD,
    WIND_CHECK,
    wind_incidence_finding,
)

FIVE_DEG = math.radians(5.0)


def test_the_incidence_is_the_arctangent_not_the_ratio():
    """atan, because the small-angle form is badly wrong where it matters most.

    A slow vehicle in a strong wind is the dangerous case, and that is exactly
    where W/V diverges from atan(W/V): the ratio would call a 45 degree
    incidence 57 degrees.
    """
    assert angle_of_attack_rad(75.0, 75.0) == pytest.approx(math.pi / 4)
    assert angle_of_attack_rad(75.0, 597.0) == pytest.approx(
        math.atan(75.0 / 597.0))


def test_a_faster_vehicle_sees_less_incidence_from_the_same_wind():
    speeds = [angle_of_attack_rad(75.0, v) for v in (300.0, 600.0, 900.0)]
    assert speeds == sorted(speeds, reverse=True)


def test_a_stationary_vehicle_is_refused_rather_than_returned():
    """Zero airspeed is a pad problem, not an angle of attack."""
    with pytest.raises(ValueError):
        angle_of_attack_rad(75.0, 0.0)


def test_the_inverse_says_what_wind_the_assumption_covers():
    """The statement a reader can act on without converting anything.

    Five degrees at 597 m/s covers 52 m/s, which is well under the 75 m/s a
    mid-latitude design wind assumes -- and comparing two wind speeds is
    easier than comparing an angle to a wind.
    """
    covered = required_wind_for(FIVE_DEG, 597.0)
    assert covered == pytest.approx(52.2, abs=0.5)
    assert covered < DESIGN_WIND_MS


def test_the_inverse_round_trips_against_the_forward_relation():
    for v in (200.0, 597.0, 1200.0):
        w = required_wind_for(FIVE_DEG, v)
        assert angle_of_attack_rad(w, v) == pytest.approx(FIVE_DEG)


def test_the_load_ratio_is_the_ratio_of_incidences():
    """Normal force goes as alpha, so one number covers fin, bending and gimbal."""
    r = incidence_at_max_q(vehicle_ms=597.0, altitude_m=9_800.0,
                           assumed_alpha_rad=FIVE_DEG)
    assert r.load_ratio == pytest.approx(r.alpha_rad / FIVE_DEG)
    assert r.load_ratio > 1.4


def test_the_jet_stream_band_is_reported():
    inside = incidence_at_max_q(vehicle_ms=597.0, altitude_m=9_800.0,
                                assumed_alpha_rad=FIVE_DEG)
    outside = incidence_at_max_q(vehicle_ms=597.0, altitude_m=30_000.0,
                                 assumed_alpha_rad=FIVE_DEG)
    assert inside.in_jet_stream is True
    assert outside.in_jet_stream is False


def test_a_fast_vehicle_high_up_is_covered():
    """The check must be able to pass, or it reports nothing.

    A vehicle already at 900 m/s when it reaches max-Q sees under five degrees
    from the design wind and is genuinely fine.
    """
    r = incidence_at_max_q(vehicle_ms=900.0, altitude_m=12_000.0,
                           assumed_alpha_rad=FIVE_DEG)
    assert r.covered is True
    assert r.load_ratio < 1.0


def test_no_trajectory_produces_no_finding():
    assert wind_incidence_finding(0.0, 9_800.0, DESIGN_ALPHA_RAD, None) is None


def test_an_uncovered_incidence_without_a_site_wind_is_open():
    """Not a defect: nobody said where this vehicle launches from.

    The default is a mid-latitude convention, and an equatorial site would
    make five degrees ample. Failing every vehicle against a number the caller
    never supplied is the overclaim this three-way split exists to avoid.
    """
    f = wind_incidence_finding(597.0, 9_800.0, DESIGN_ALPHA_RAD, None)
    assert f["severity"] == "unverified"
    assert f["check"] == WIND_CHECK
    assert "--design-wind-ms" in f["detail"]


def test_a_stated_calm_site_passes():
    f = wind_incidence_finding(597.0, 9_800.0, DESIGN_ALPHA_RAD, 20.0)
    assert f["severity"] == "pass"
    assert f["passed"] is True


def test_a_stated_windy_site_fails():
    """With the site named, the packet can say the loads are wrong."""
    f = wind_incidence_finding(597.0, 9_800.0, DESIGN_ALPHA_RAD, 90.0)
    assert f["severity"] == "fail"
    assert f["passed"] is False


def test_the_finding_reports_what_the_understatement_costs():
    """A reader needs the factor, not just that the angle is exceeded."""
    f = wind_incidence_finding(597.0, 9_800.0, DESIGN_ALPHA_RAD, 90.0)
    assert "fin load, body bending and trim gimbal" in f["detail"]


@pytest.mark.parametrize("wind", [None, 20.0, 90.0])
def test_every_branch_is_shaped_like_a_finding(wind):
    f = wind_incidence_finding(597.0, 9_800.0, DESIGN_ALPHA_RAD, wind)
    assert set(f) == {"check", "passed", "detail", "severity"}
    assert f["passed"] == (f["severity"] == "pass")
