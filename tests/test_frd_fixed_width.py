"""FRD result lines are fixed-width, and reading them as whitespace lost most.

CalculiX writes results in 12-character fields. A negative value fills its
leading column, so consecutive fields run together:

    1.11235E-07-1.36792E-07

Splitting on whitespace hands ``float()`` that whole string, it raises, and the
line was skipped by a bare ``continue``. A stress tensor has six components and
compressive stresses are negative, so almost every stress line ran together
somewhere.

On a 241-node case, 12 stress lines and 85 displacement lines survived. Peak
von Mises -- the packet's central structural claim -- was the maximum over 5% of
the mesh, chosen by which nodes happened to be in tension on every axis. Across
six real cases the corrected peak is higher by 0% to 126%, so every structural
verdict resting on those numbers was optimistic.

The displacement side failed more visibly and was noticed less: the nodes that
always parsed were the constrained ones reading 0.00000E+00 on every axis, so
max displacement came back as exactly zero while a 3 mm acceptance limit sat
downstream of it and could never fail.

Two silences let this last. The parse error was swallowed, and the end-to-end
FEA test that exercises this path was skipping on a hardcoded path into another
user's home directory, so it had never run here at all.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cadflow.msh_to_calculix import _FRD_FIELD_W, _frd_values  # noqa: E402


def test_positive_fields_read_the_same_as_a_whitespace_split():
    """The easy case has to keep working, or the fix broke what did work."""
    body = " 1.31234E-06 1.11235E-07 1.36792E-07"
    assert _frd_values(body) == pytest.approx(
        [float(t) for t in body.split()])


def test_a_negative_field_touching_its_neighbour_is_still_two_values():
    """The exact line shape that was being discarded."""
    body = " 1.31234E-06 1.11235E-07-1.36792E-07"
    with pytest.raises(ValueError):
        [float(t) for t in body.split()]
    assert _frd_values(body) == pytest.approx(
        [1.31234e-06, 1.11235e-07, -1.36792e-07])


def test_every_field_negative_still_parses():
    body = "-1.31234E-06-1.11235E-07-1.36792E-07"
    assert _frd_values(body) == pytest.approx(
        [-1.31234e-06, -1.11235e-07, -1.36792e-07])


def test_a_full_stress_tensor_parses():
    """Six components, which is where the loss was worst.

    A tensor with any compressive component ran together, and most do.
    """
    body = ("-2.50000E+07 1.20000E+07-3.10000E+06"
            " 4.40000E+05-1.10000E+06 2.20000E+05")
    values = _frd_values(body)
    assert len(values) == 6
    assert values[0] == pytest.approx(-2.5e7)
    assert values[-1] == pytest.approx(2.2e5)


def test_the_field_width_matches_the_format():
    """Twelve characters, sign included."""
    assert _FRD_FIELD_W == 12
    assert len(" 1.31234E-06") == _FRD_FIELD_W
    assert len("-1.31234E-06") == _FRD_FIELD_W


def test_trailing_whitespace_and_short_lines_do_not_invent_values():
    assert _frd_values("") == []
    assert _frd_values("            ") == []
    assert _frd_values(" 1.00000E+00\n") == pytest.approx([1.0])


def test_zero_rows_parse_as_zero_not_as_absent():
    """The constrained nodes, which were the only ones surviving before.

    They must still read as real zeros rather than being dropped, or a fixed
    boundary would look unanalysed.
    """
    body = " 0.00000E+00 0.00000E+00 0.00000E+00"
    assert _frd_values(body) == [0.0, 0.0, 0.0]


@pytest.mark.parametrize("count", [3, 6, 9])
def test_the_number_of_values_is_the_number_of_fields(count):
    body = "".join(f"{-1.5e-6 * (i + 1):12.5E}" for i in range(count))
    assert len(body) == count * _FRD_FIELD_W
    assert len(_frd_values(body)) == count


def test_a_real_frd_reads_its_whole_mesh():
    """End to end against a solver output that exists in the repo.

    The synthetic cases above pin the format; this pins that the format is the
    one CalculiX actually writes.
    """
    from cadflow.msh_to_calculix import parse_frd_summary

    candidates = sorted(ROOT.glob("artifacts/**/*.frd"))
    real = [c for c in candidates if c.stat().st_size > 10_000]
    if not real:
        pytest.skip("no solved FRD in the repo to read")
    summary = parse_frd_summary(real[0], min_bytes=1_000)
    assert summary is not None
    assert summary.node_count > 100, (
        f"only {summary.node_count} nodes read from {real[0].name}; the "
        f"whitespace split used to keep a small fraction of them")
    assert summary.max_von_mises_mpa > 0.0


def test_there_is_one_reader_for_this_format():
    """The shard builder must not carry its own copy again.

    It had the correct fixed-width implementation while the summary path split
    on whitespace, so the repository held two readers of one format and the
    wrong one fed every structural verdict the packet made. Delegation is what
    stops that recurring.
    """
    from cadflow.build_physics_shards import _fixed_width_floats
    from cadflow.msh_to_calculix import frd_fixed_width_floats

    body = " 1.31234E-06 1.11235E-07-1.36792E-07"
    assert _fixed_width_floats(body) == frd_fixed_width_floats(
        body, strict=False)


def test_the_shard_builder_keeps_its_leniency():
    """Its semantics were not changed by the consolidation.

    It drops incomplete nodes anyway, so a malformed field there is not a
    silent loss the way it was on the summary path.
    """
    from cadflow.build_physics_shards import _fixed_width_floats

    assert _fixed_width_floats(" 1.0000E+00 NOTANUMBER") == [1.0]


def test_the_summary_path_is_strict():
    """Strictness is what lets unreadable lines be counted rather than lost."""
    from cadflow.msh_to_calculix import frd_fixed_width_floats

    with pytest.raises(ValueError):
        frd_fixed_width_floats(" 1.0000E+00 NOTANUMBER", strict=True)


def test_a_non_frd_field_width_is_refused():
    """The width is a property of the format, not a caller's choice."""
    from cadflow.build_physics_shards import _fixed_width_floats

    with pytest.raises(ValueError):
        _fixed_width_floats(" 1.0000E+00", width=10)


def test_von_mises_has_one_implementation():
    """The formula must not be written twice, however well the copies agree.

    They did agree exactly over random tensors. So did nothing else about the
    two FRD readers in these same modules, until one of them was changed and
    the disagreement cost 95% of the stress nodes on the packet's critical
    path. Agreement today is not a guarantee.
    """
    import math

    from cadflow.build_physics_shards import _von_mises as from_list
    from cadflow.msh_to_calculix import von_mises

    tensor = [1e7, -2e7, 3e6, 4e5, -1e6, 2e5]
    assert from_list(tensor) == von_mises(*tensor)
    # and it is the right formula, not merely a consistent one
    assert von_mises(100, 0, 0, 0, 0, 0) == pytest.approx(100.0)
    assert von_mises(0, 0, 0, 100, 0, 0) == pytest.approx(math.sqrt(3) * 100)
    assert von_mises(50, 50, 50, 0, 0, 0) == pytest.approx(0.0), (
        "hydrostatic stress produces no distortion and must give zero")
