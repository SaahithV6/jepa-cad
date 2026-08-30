"""Holding the drag coefficient constant through transonic has a price.

The trajectory flies one body Cd the whole way up. Linear slender-body theory
supports that supersonically -- wave drag area is Mach-independent to first
order -- and explicitly does not support it transonic, which is the one regime
where real body Cd moves most, rising by a factor of two to three between Mach
0.8 and 1.2.

The packet disclosed missing fin drag and its single skin-friction
coefficient, and said nothing about this. It matters because apogee is
violently sensitive to drag: raising Cd by half costs 32% of apogee on the
50 kg to 400 km vehicle. And the cost is not guessable from a rule, because it
tracks how long the vehicle lingers in the band -- 3.8 s for a fast one against
17.8 s for a small slow one, which is 6% of apogee against 25%.

So it is computed per vehicle and reported as the size of an error rather than
as a correction: the rise curve is a generic shape, not a measurement of this
body, and substituting it wholesale would trade a known-optimistic constant for
an unvalidated one.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cadflow.multistage import integrate_stack  # noqa: E402
from cadflow.planner import (  # noqa: E402
    build_stack_n,
    plan,
    transonic_apogee_sensitivity,
    transonic_cd_factor,
)


def test_the_rise_is_flat_subsonic_and_gone_hypersonic():
    """Outside the band the multiplier must not touch the drag."""
    assert transonic_cd_factor(0.3) == 1.0
    assert transonic_cd_factor(0.79) == 1.0
    assert transonic_cd_factor(5.0) == 1.0


def test_the_rise_peaks_just_above_mach_one():
    """Where real body drag peaks, and by roughly the right amount."""
    peak = transonic_cd_factor(1.05)
    assert 1.8 < peak < 2.2
    assert peak > transonic_cd_factor(0.9)
    assert peak > transonic_cd_factor(1.5)


def test_the_factor_never_reduces_drag():
    """A drag rise that could subtract would flatter the vehicle."""
    for i in range(0, 400):
        m = i / 50.0
        assert transonic_cd_factor(m) >= 1.0, m


@pytest.mark.parametrize("mach", [0.8, 1.05, 2.0, 3.0])
def test_the_curve_is_continuous_at_its_joins(mach):
    """A step in Cd would show up as a discontinuity in the trajectory."""
    lo = transonic_cd_factor(mach - 1e-6)
    hi = transonic_cd_factor(mach + 1e-6)
    assert lo == pytest.approx(hi, abs=1e-3), f"jump at Mach {mach}"


def test_the_integrator_accepts_a_mach_dependent_drag():
    """The mechanism that makes the sensitivity measurable at all.

    Passing a callable must actually change the flight, or the comparison
    below would be two identical runs reporting no penalty.
    """
    p = plan(400.0, 50.0)
    total = sum(s.prop_mass_kg for s in p.stack)
    stack, gross, _split = build_stack_n(total, p.split, 50.0, 55e5, "lox_rp1")
    dia = max(0.10, (gross / 1000.0) ** (1.0 / 3.0) * 0.55)
    kw = dict(ref_area_m2=math.pi * (dia / 2) ** 2,
              ref_length_m=max(1.0, 10.0 * dia), dt=0.2,
              pitchover_angle=math.radians(1.5))
    flat = integrate_stack(stack, 50.0, cd=0.42, **kw)
    risen = integrate_stack(stack, 50.0,
                            cd=lambda m: 0.42 * transonic_cd_factor(m), **kw)
    assert risen["apogee_m"] < flat["apogee_m"]


def test_the_trajectory_records_what_the_sensitivity_needs():
    """Peak Mach and transonic dwell were computed every step and discarded."""
    t = plan(400.0, 50.0).trajectory
    assert t["max_mach"] > 1.0
    assert t["transonic_dwell_s"] > 0.0


def test_the_penalty_is_real_and_in_the_optimistic_direction():
    """Constant Cd always flatters the vehicle, never the reverse."""
    p = plan(400.0, 50.0)
    s = transonic_apogee_sensitivity(p, payload_kg=50.0)
    assert s is not None
    assert s["apogee_delta_pct"] < 0.0
    assert s["transonic_rise_km"] < s["constant_cd_km"]


def test_a_vehicle_that_lingers_transonic_pays_more():
    """The reason this is computed per vehicle instead of quoted as a rule.

    A small slow vehicle spends far longer in the band than a fast one and
    loses several times as much apogee, so a single published percentage would
    be wrong for most designs.
    """
    slow = plan(200.0, 10.0)
    fast = plan(800.0, 50.0)
    s_slow = transonic_apogee_sensitivity(slow, payload_kg=10.0)
    s_fast = transonic_apogee_sensitivity(fast, payload_kg=50.0)
    if not (s_slow and s_fast):
        pytest.skip("a sensitivity could not be computed for both vehicles")
    assert (s_slow["transonic_dwell_s"] > s_fast["transonic_dwell_s"]), (
        "fixture assumes the small vehicle lingers longer")
    assert abs(s_slow["apogee_delta_pct"]) > abs(s_fast["apogee_delta_pct"])


def test_a_degenerate_plan_reports_nothing_rather_than_zero():
    """No penalty computed is not the same statement as no penalty.

    A zero here would read as "constant Cd costs nothing", which is the
    opposite of what an absent measurement means.
    """
    class _Empty:
        stack: list = []
        split: list = []
        trajectory: dict = {}

    assert transonic_apogee_sensitivity(_Empty(), payload_kg=50.0) is None
