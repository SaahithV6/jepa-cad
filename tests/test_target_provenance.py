"""A hashed conditioning value must never be mistaken for a measurement.

physics_targets fills every declared slot for every part, and unless a caller
supplies a solved value the number comes from hashing the part fingerprint and
interpolating between the family's bounds. That is a reasonable way to give a
pretraining corpus over tens of thousands of arbitrary CAD parts a value in
each slot, and it is not physics.

Nothing recorded which was which. The module is named physics_targets, the
function said it generated "realistic physics targets", and the clearest case
was flutter_margin: the fin family declared it with bounds 1.15 to 2.0 and one
of the heaviest conditioning weights in the table, while nothing in the
repository could compute a flutter speed at all, so every value in the corpus
was a hash.

No packet has ever reported one of these as a measurement, because the
verification path does not consume this module. The only thing preventing it
was that the two halves were never wired together -- which is precisely how
this project's other defects happened -- so the distinction is now recorded in
the data rather than left to whoever reads the module name.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cadflow.physics_targets import (  # noqa: E402
    FAMILY_PHYSICS,
    physics_targets_for,
)

FINGERPRINT = "0123456789abcdef"


def test_every_target_is_labelled():
    """No slot may be silent about where its number came from."""
    for family in FAMILY_PHYSICS:
        out = physics_targets_for(FINGERPRINT, family)
        assert set(out["provenance"]) == set(out["targets"]), family
        assert all(v in ("measured", "sampled")
                   for v in out["provenance"].values()), family


def test_unsupplied_values_are_labelled_sampled():
    out = physics_targets_for(FINGERPRINT, "fin")
    assert set(out["provenance"].values()) == {"sampled"}


def test_a_supplied_value_is_used_verbatim_and_labelled_measured():
    """A solved number must survive unmodified, or supplying it is pointless."""
    out = physics_targets_for(FINGERPRINT, "fin",
                              measured={"flutter_margin": 1.732})
    assert out["targets"]["flutter_margin"] == 1.732
    assert out["provenance"]["flutter_margin"] == "measured"


def test_supplying_one_value_does_not_disturb_the_others():
    """Mixing measured and sampled has to leave the sampled ones alone.

    Otherwise supplying a real flutter margin would silently move every other
    conditioning channel for that part, and the corpus would shift under any
    caller that started measuring something.
    """
    plain = physics_targets_for(FINGERPRINT, "fin")
    mixed = physics_targets_for(FINGERPRINT, "fin",
                                measured={"flutter_margin": 1.5})
    for name in plain["targets"]:
        if name == "flutter_margin":
            continue
        assert mixed["targets"][name] == plain["targets"][name]
        assert mixed["provenance"][name] == "sampled"


def test_a_measurement_outside_the_family_is_kept_not_dropped():
    """A real solver result outlives the family taxonomy.

    This test originally asserted the opposite, on the reasoning that the
    conditioning vector has a fixed layout. It does, but conditioning_values
    reads it by canonical name, so an extra key costs nothing while dropping
    one destroys a measurement. associate_training_data has been overlaying
    exactly these for a long time -- a structural solve reports
    mean_stress_mpa whatever family the part was filed under -- and the
    existing convention is the right one.
    """
    out = physics_targets_for(FINGERPRINT, "tank",
                              measured={"mean_stress_mpa": 143.0})
    assert out["targets"]["mean_stress_mpa"] == 143.0
    assert out["provenance"]["mean_stress_mpa"] == "measured"
    # every declared tank target still present and still sampled
    for name, *_ in FAMILY_PHYSICS["tank"]["targets"]:
        assert name in out["targets"]
        assert out["provenance"][name] == "sampled"


def test_an_extra_measurement_does_not_reach_the_conditioning_vector():
    """Keeping the key must not disturb the fixed layout it sits beside.

    The vector is built from CONDITIONING_QUANTITIES by name, so an extra
    target is carried in the record for the graph without changing what the
    model reads.
    """
    from cadflow.physics_targets import (CONDITIONING_QUANTITIES,
                                         conditioning_values)

    plain = physics_targets_for(FINGERPRINT, "tank")
    extra = physics_targets_for(FINGERPRINT, "tank",
                                measured={"not_a_conditioning_slot": 7.0})
    assert (conditioning_values(extra["targets"])
            == conditioning_values(plain["targets"]))
    assert len(conditioning_values(plain["targets"])) == len(
        CONDITIONING_QUANTITIES)


def test_none_is_not_a_measurement():
    """A caller that could not compute something must not be recorded as having.

    Passing None is how "I tried and have no answer" arrives, and treating it
    as measured would put a null into a slot the model reads as physics.
    """
    out = physics_targets_for(FINGERPRINT, "fin",
                              measured={"flutter_margin": None})
    assert out["provenance"]["flutter_margin"] == "sampled"
    assert out["targets"]["flutter_margin"] is not None


def test_sampling_stays_deterministic():
    """The graph must be stable across rebuilds, which is why hashing is used."""
    a = physics_targets_for(FINGERPRINT, "nose_cone")
    b = physics_targets_for(FINGERPRINT, "nose_cone")
    assert a["targets"] == b["targets"]


def test_different_parts_get_different_sampled_values():
    """A constant would teach the conditioning channel nothing.

    This is the one property the hash is actually there to provide, so it is
    worth pinning: if it collapsed, every part would look identical to the
    model along these axes.
    """
    a = physics_targets_for("aaaaaaaaaaaaaaaa", "fin")["targets"]
    b = physics_targets_for("bbbbbbbbbbbbbbbb", "fin")["targets"]
    assert a != b


def test_sampled_values_stay_inside_the_declared_bounds():
    """The bounds are the only thing making a hash plausible rather than absurd."""
    for family, spec in FAMILY_PHYSICS.items():
        out = physics_targets_for(FINGERPRINT, family)
        for name, _unit, lo, hi, _log in spec["targets"]:
            v = out["targets"][name]
            assert lo <= v <= hi, f"{family}.{name}={v} outside [{lo}, {hi}]"


@pytest.mark.parametrize("family", sorted(FAMILY_PHYSICS))
def test_the_shape_is_unchanged_for_every_family(family):
    """Adding provenance must not have disturbed existing consumers."""
    out = physics_targets_for(FINGERPRINT, family)
    for key in ("family", "solver", "sim_kind", "targets", "units",
                "boundary_conditions"):
        assert key in out, f"{family} lost {key}"
