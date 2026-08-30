"""Checked and failed, versus never checked at all.

The packet already learned once that a boolean cannot carry three outcomes, and
gave its assembly findings VERIFIED / FAILED / INCOMPLETE. The component path
learned the same lesson separately and learned it too narrowly: "could not be
analysed" was defined as ``mesh_was_hull``, the one cause that was visible when
it was written.

Running with the CalculiX wrapper off PATH produced identical silence from a
different cause -- no stress, no error, no hull marker -- and all six coupons
were counted as design failures. The report read "All 6 coupons passed: False.
Overall: FAILED" for a vehicle nothing had actually analysed.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from scripts.plan_and_verify import was_not_analysed  # noqa: E402


def _result(**over) -> dict:
    """A component that passed, which every case here modifies one way."""
    base = {"name": "stage 1 tank", "passed": True, "stress_dist": {"p95": 120.0},
            "shell_von_mises_mpa": 120.0, "error": None, "mesh_was_hull": False}
    base.update(over)
    return base


def test_a_passing_component_was_analysed():
    assert was_not_analysed(_result()) is False


def test_a_component_that_failed_on_strength_was_analysed():
    """Numbers came back and they were bad. That is a design verdict.

    The guard against over-reaching: a real failure must never be softened into
    "not checked", or the packet would stop reporting the defects it exists to
    find.
    """
    r = _result(passed=False, shell_von_mises_mpa=980.0,
                stress_dist={"p95": 980.0})
    assert was_not_analysed(r) is False


def test_the_convex_hull_fallback_is_unanalysed():
    """The original case, which must keep working."""
    r = _result(passed=False, stress_dist=None, shell_von_mises_mpa=None,
                mesh_was_hull=True)
    assert was_not_analysed(r) is True


def test_an_absent_solver_is_unanalysed_without_a_hull_marker():
    """The case that was being reported as a broken rocket.

    No stress, no error, and the mesh was fine -- the FEA backend simply never
    ran. Before this, the missing hull marker put it in the failed pile.
    """
    r = _result(passed=False, stress_dist=None, shell_von_mises_mpa=None,
                mesh_was_hull=False)
    assert was_not_analysed(r) is True


def test_a_component_that_raised_is_a_failure_not_a_gap():
    """Something went wrong and said so, which is a reportable failure.

    An error is evidence. Silence is the absence of evidence, and only the
    second one is an open question.
    """
    r = _result(passed=False, stress_dist=None, shell_von_mises_mpa=None,
                error="RuntimeError: gmsh mesh failed")
    assert was_not_analysed(r) is False


def test_a_partial_result_still_counts_as_analysed():
    """One number back is enough to have an opinion.

    If the solve produced a von Mises peak but no distribution, the part was
    checked -- reporting it as unanalysed would hide a real verdict behind an
    open question.
    """
    r = _result(passed=False, stress_dist=None, shell_von_mises_mpa=640.0)
    assert was_not_analysed(r) is False


def test_the_flight_analysis_does_not_depend_on_the_coupons():
    """Eleven findings were gated on a coupon having meshed.

    The flight vehicle is built from the planner's stack long before any
    component is meshed, and slosh, control authority, tank pressure,
    interstage buckling, nozzle ambient and the mass budget are all computed
    from it. They sat inside `if placed:` -- true only when at least one coupon
    meshed and could be stacked -- so a meshing failure took eleven verdicts
    about the vehicle with it.

    Running without gmsh produced three findings where a working run produces
    fourteen. The eleven that vanished were not unavailable; they were never
    attempted, because something unrelated had failed. That is a gap in the
    analysis wearing the appearance of an absence of questions.

    Checked structurally rather than by running a packet, so the test is cheap
    and says which line is responsible.
    """
    import re
    from pathlib import Path

    src = Path(__file__).resolve().parents[1] / "scripts" / "plan_and_verify.py"
    lines = src.read_text().split("\n")

    guard = next((i for i, l in enumerate(lines)
                  if l.strip() == "if placed:" and l.startswith("    if")), None)
    assert guard is None, (
        f"line {guard + 1} gates the flight-level analysis on the coupons "
        f"having meshed; only the coupon-stack paragraph may do that")

    # the flight vehicle must still be built before any component is meshed
    fv_line = next(i for i, l in enumerate(lines)
                   if re.match(r"\s*fv = flight_vehicle_properties\(", l))
    placed_line = next(i for i, l in enumerate(lines)
                       if re.match(r"\s*placed, station = ", l))
    assert fv_line < placed_line, (
        "the flight vehicle is built after the coupons, so the checks that "
        "use it genuinely would depend on them")
