"""Gross mass has to be a function of the mission.

A sweep across twenty missions found two plans with bit-identical gross masses:
10 kg to 400 km and 10 kg to 800 km, both 105.0944826107027 kg, one stage and
two. Sixteen matching significant digits is not a coincidence.

The cause was not a cache. ``solve_for`` bisects propellant and stops at the
first iterate inside its tolerance, and the pre-scan grid depends only on
payload -- so both missions got the same bracket and accepted the same
midpoint, 396.6 km against 400 requested and 814.1 against 800, both inside 2%.
The vehicle was sized to the first bracket point that landed close enough
rather than to the specification.

That matters because gross mass is what every downstream model sizes from:
structure, tankage, the flown-envelope comparison. A mass that does not vary
with the mission at fine resolution makes those comparisons meaningless without
saying so.

These tests pin the resolution, not the tolerance constant. They should keep
passing if the search is made better by some other means.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cadflow.planner import plan  # noqa: E402

#: Missions spread across payload and energy, kept small so the whole file
#: stays a few seconds.
MISSIONS = ((10.0, 200.0), (10.0, 400.0), (10.0, 800.0),
            (100.0, 400.0), (100.0, 800.0))

#: What the planner should be able to hit. Deliberately looser than the search
#: tolerance: some missions cannot be resolved to it within the iteration
#: budget and keep their closest iterate instead, which is honest behaviour.
APOGEE_TOLERANCE_PCT = 1.5


@pytest.fixture(scope="module")
def plans() -> dict:
    # Deliberately not clearing the plan cache. plan() is deterministic given
    # its arguments and the coefficients its key carries, so a cached answer is
    # the same answer and clearing would only discard entries the rest of the
    # suite can reuse.
    #
    # No claim here about what that saves: it was measured on a machine at load
    # average 25, where suite timings varied by a factor of three between
    # identical runs, so any number would have described the load rather than
    # the change.
    return {(payload, apogee): plan(apogee, payload)
            for payload, apogee in MISSIONS}


def test_every_mission_closes(plans):
    for key, p in plans.items():
        assert p is not None, f"no architecture for {key}"


@pytest.mark.parametrize("mission", MISSIONS)
def test_the_flown_apogee_is_close_to_the_one_requested(plans, mission):
    p = plans[mission]
    err = 100.0 * abs(p.achieved_km - mission[1]) / mission[1]
    assert err <= APOGEE_TOLERANCE_PCT, (
        f"{mission[0]:.0f} kg to {mission[1]:.0f} km flew {p.achieved_km:.1f} "
        f"km, {err:.2f}% off")


def test_no_two_missions_share_a_gross_mass(plans):
    """The symptom that exposed the coarse search.

    Two different specifications producing the identical double means the mass
    was decided by the shape of the bracket rather than by either mission.
    """
    by_mass: dict[float, list] = {}
    for key, p in plans.items():
        by_mass.setdefault(round(p.gross_kg, 6), []).append(key)
    collisions = {m: k for m, k in by_mass.items() if len(k) > 1}
    assert not collisions, f"distinct missions sharing a gross mass: {collisions}"


def test_a_higher_apogee_costs_more_at_a_fixed_architecture(plans):
    """More energy costs more mass, all else equal.

    Restricted to pairs with the same stage count on purpose. Across a stage
    count the comparison legitimately inverts -- 10 kg to 800 km stages and
    weighs less than the single-stage 400 km vehicle -- because the planner
    prefers fewer stages and pays for it. That trade is real and is priced
    separately in the architecture trade, so asserting monotonicity across it
    would be asserting the preference away.
    """
    for payload in {m[0] for m in MISSIONS}:
        rows = sorted(((a, plans[(payload, a)]) for _p, a in MISSIONS
                       if _p == payload), key=lambda r: r[0])
        for (a1, p1), (a2, p2) in zip(rows, rows[1:]):
            if p1.stages != p2.stages:
                continue
            assert p2.gross_kg > p1.gross_kg, (
                f"{payload:.0f} kg: {a2:.0f} km ({p2.gross_kg:.1f} kg, "
                f"{p2.stages} stages) is not heavier than {a1:.0f} km "
                f"({p1.gross_kg:.1f} kg, {p1.stages} stages)")


def test_a_heavier_payload_costs_more(plans):
    """The other monotonicity, at fixed apogee."""
    for apogee in {m[1] for m in MISSIONS}:
        rows = sorted(((p_kg, plans[(p_kg, apogee)]) for p_kg, a in MISSIONS
                       if a == apogee), key=lambda r: r[0])
        for (m1, p1), (m2, p2) in zip(rows, rows[1:]):
            if p1.stages != p2.stages:
                continue
            assert p2.gross_kg > p1.gross_kg, (
                f"{apogee:.0f} km: {m2:.0f} kg payload is not heavier than "
                f"{m1:.0f} kg")
