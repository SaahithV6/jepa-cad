"""A nozzle that had a contour, a wall and a solid, and no mass.

sculpt.py exists because "the nozzle existed only as an area ratio. It had no
contour, no mass, no wall." The contour and the wall were built; the mass was
not, and its absence showed up twice. The engine is sized as thrust/(g0 T/W),
one ratio lumping the bell in with the turbopump, and the expansion ratio is
picked from a positional ladder justified by a bell at high eps being "long
and heavy" -- a cost asserted and never carried.

With both sides in the same units the ladder is defensible for an upper stage
and wrong for a first stage: at sea level the optimum is lighter *and* higher
thrust, so nothing is being traded there at all.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cadflow.sculpt import (  # noqa: E402
    bell_contour,
    bell_mass_by_area_ratio,
    bell_wall_mass_kg,
)

RENE = 8250.0


def test_the_contour_is_radius_then_axial():
    """The ordering the mass integral depends on, pinned.

    bell_contour documents "(radius, z) from throat to exit" and nozzle_solid
    unpacks `for r, z in`. Reading it as (x, r) integrates a surface that does
    not exist and came out at twice a straight-cone check -- the same
    positional-tuple hazard as atmosphere() returning a speed where a caller
    read a temperature.
    """
    bell = bell_contour(0.05, 30.0)
    first, last = bell.contour[0], bell.contour[-1]
    assert first[0] == pytest.approx(bell.throat_radius_m)
    assert first[1] == pytest.approx(0.0)
    assert last[0] == pytest.approx(bell.exit_radius_m)
    assert last[1] == pytest.approx(bell.length_m)


def test_the_mass_is_near_a_straight_cone_of_the_same_ends():
    """The magnitude check that caught the swapped ordering.

    A bell bulges outward from the chord between throat and exit, so its
    surface is a little larger than that cone -- not twice it, and not less.
    """
    bell = bell_contour(0.05, 30.0)
    got = bell_wall_mass_kg(bell, 0.002, RENE)
    slant = math.hypot(bell.length_m, bell.exit_radius_m - bell.throat_radius_m)
    cone = math.pi * (bell.throat_radius_m + bell.exit_radius_m) * slant \
        * 0.002 * RENE
    assert 1.0 < got / cone < 1.4, f"bell/cone = {got / cone:.3f}"


def test_mass_scales_with_wall_and_density():
    bell = bell_contour(0.05, 30.0)
    base = bell_wall_mass_kg(bell, 0.002, RENE)
    assert bell_wall_mass_kg(bell, 0.004, RENE) == pytest.approx(2 * base)
    assert bell_wall_mass_kg(bell, 0.002, 2 * RENE) == pytest.approx(2 * base)


def test_a_bigger_bell_weighs_more():
    rows = bell_mass_by_area_ratio(0.05, [30, 60, 100, 200], 0.002, RENE)
    masses = [r["wall_mass_kg"] for r in rows]
    lengths = [r["length_m"] for r in rows]
    assert masses == sorted(masses)
    assert lengths == sorted(lengths)


def test_chasing_a_vacuum_optimum_costs_real_mass():
    """The number the ladder's justification was missing.

    Going from the ladder's 30 to a near-optimal 183 on an upper stage is the
    difference this trade turns on, and it is large against a stack whose whole
    structure is a few hundred kilograms.
    """
    rows = bell_mass_by_area_ratio(0.065, [30, 183], 0.002, RENE)
    ladder, optimum = rows[0]["wall_mass_kg"], rows[1]["wall_mass_kg"]
    assert optimum > ladder * 3.0, (
        f"eps 183 weighs {optimum:.1f} kg against {ladder:.1f} kg at eps 30")


def test_a_degenerate_bell_is_refused():
    """No wall and no contour are not a nozzle of zero mass."""
    bell = bell_contour(0.05, 30.0)
    with pytest.raises(ValueError):
        bell_wall_mass_kg(bell, 0.0, RENE)
