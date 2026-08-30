"""The area-Mach inversion is the hottest function in the project.

The trajectory integrator calls it once per timestep per stage. At 142 us a
call, a single autodesign evaluation of a 5 t / 20,000 km mission spent over
six minutes inside it -- most of the runtime of the slowest test in the suite,
which could not finish inside a ten-minute window at all.

Two changes made it cheap, and both have to stay correct rather than merely
fast: the bisection stops when the bracket can no longer be split instead of
always running 200 steps, and the result is cached because the function is pure
and the integrator asks the same question every timestep once the nozzle stops
being separated.

The speed is not what these tests pin. The answer is.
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
    area_ratio_from_mach,
    exit_mach_from_area_ratio,
)


def _reference(eps: float, gamma: float) -> float:
    """The original fixed 200-step bisection, kept verbatim as the oracle."""
    if eps <= 1.0:
        return 1.0

    def ar(m: float) -> float:
        t = (2.0 / (gamma + 1.0)) * (1.0 + 0.5 * (gamma - 1.0) * m * m)
        return (1.0 / m) * t ** ((gamma + 1.0) / (2.0 * (gamma - 1.0)))

    lo, hi = 1.0000001, 50.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if ar(mid) < eps:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


EPS_VALUES = (1.5, 2.0, 5.0, 10.0, 25.0, 60.0, 150.0, 300.0)
GAMMAS = (1.13, 1.2, 1.22, 1.4)


@pytest.mark.parametrize("eps", EPS_VALUES)
@pytest.mark.parametrize("gamma", GAMMAS)
def test_the_faster_solver_returns_the_same_double(eps, gamma):
    """Not "close enough" -- the identical double.

    An optimisation of a function this deep in the physics has to be provably
    the same answer, or every trajectory in the corpus quietly moves and no
    test that checks a trajectory would know which change caused it.
    """
    assert exit_mach_from_area_ratio(eps, gamma) == _reference(eps, gamma)


@pytest.mark.parametrize("eps", EPS_VALUES)
@pytest.mark.parametrize("gamma", GAMMAS)
def test_it_actually_inverts_the_area_ratio(eps, gamma):
    """Agreeing with the old bisection would not help if both were wrong.

    Checked against the forward relation the solver is inverting, which is an
    independent statement about the physics rather than about the algorithm.
    """
    mach = exit_mach_from_area_ratio(eps, gamma)
    assert mach > 1.0, "the supersonic branch is the one being solved for"
    assert area_ratio_from_mach(mach, gamma) == pytest.approx(eps, rel=1e-9)


def test_a_subsonic_or_unity_ratio_returns_mach_one():
    """The throat itself, and anything the relation does not describe."""
    assert exit_mach_from_area_ratio(1.0, 1.2) == 1.0
    assert exit_mach_from_area_ratio(0.5, 1.2) == 1.0


def test_the_result_is_monotonic_in_the_area_ratio():
    """A bigger nozzle runs faster. A caching bug would break this first."""
    machs = [exit_mach_from_area_ratio(e, 1.2) for e in EPS_VALUES]
    assert machs == sorted(machs)
    assert len(set(machs)) == len(machs)


def test_repeated_questions_are_answered_from_the_cache():
    """The integrator asks the identical question every timestep of a burn.

    Pinned because the caching is the difference between this function costing
    142 us and 0.4 us, and a future edit that drops the decorator would leave
    every test passing and the suite five times slower.
    """
    exit_mach_from_area_ratio.cache_clear()
    exit_mach_from_area_ratio(25.0, 1.2)
    exit_mach_from_area_ratio(25.0, 1.2)
    info = exit_mach_from_area_ratio.cache_info()
    assert info.hits >= 1, "a repeated identical call was recomputed"


def test_the_cache_does_not_confuse_different_gammas():
    """Two propellants, one eps. Distinct answers or the cache is lying."""
    exit_mach_from_area_ratio.cache_clear()
    a = exit_mach_from_area_ratio(25.0, 1.13)
    b = exit_mach_from_area_ratio(25.0, 1.4)
    assert a != b
    assert a == _reference(25.0, 1.13)
    assert b == _reference(25.0, 1.4)


def test_it_converges_rather_than_running_a_fixed_count():
    """The early exit must not fire early enough to lose precision.

    Guarded by the forward relation at full tolerance: if the bracket were
    abandoned before the answer settled, the round trip would drift.
    """
    for eps in (1.0000002, 1.01, 999.0):
        m = exit_mach_from_area_ratio(eps, 1.2)
        if eps > 1.0:
            assert math.isfinite(m)
            assert area_ratio_from_mach(m, 1.2) == pytest.approx(eps, rel=1e-9)
