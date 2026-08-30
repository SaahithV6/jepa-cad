"""The peak axial acceleration has to reach the verdict, not just the prose.

PAYLOAD_G_LIMIT's own docstring said exceeding it "is a design finding and
belongs in the packet". The only thing that consumed it was a markdown
blockquote, so a vehicle pulling 14.8 g -- the default 100 kg to 300 km plan --
printed an accurate sentence in the body while reporting a clean findings list
and a clean status. The JSON did not mention g at all.

These tests pin the classification rather than the wording, because the
three-way severity is the part that is easy to get wrong in both directions:
failing every vehicle above a generic convention overclaims, and passing them
silently is the original bug.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from scripts.plan_and_verify import (  # noqa: E402
    PAYLOAD_G_CHECK,
    PAYLOAD_G_LIMIT,
    payload_g_finding,
)


def test_no_trajectory_produces_no_finding():
    """Nothing was flown, so there is no number to judge.

    Returning a passing finding here would be the packet asserting the payload
    survives a ride that was never integrated.
    """
    assert payload_g_finding(0.0, None) is None
    assert payload_g_finding(0.0, 25.0) is None


def test_below_the_generic_level_passes_without_a_rating():
    """Under 10 g, any conventionally qualified payload survives.

    This is the one case the packet can settle on its own, because the
    convention is a floor on what payloads are built to rather than a guess
    about this one.
    """
    f = payload_g_finding(PAYLOAD_G_LIMIT - 3.0, None)
    assert f["severity"] == "pass"
    assert f["passed"] is True
    assert f["check"] == PAYLOAD_G_CHECK


def test_above_the_generic_level_without_a_rating_is_open():
    """Not a failure: the packet was not told what the payload takes.

    The default 100 kg to 300 km vehicle pulls 14.8 g. Sounding-rocket payloads
    are routinely qualified past 10 g, so calling this failed asserts something
    about hardware nobody described -- and calling it passed is the bug.
    """
    f = payload_g_finding(14.8, None)
    assert f["severity"] == "unverified"
    assert f["passed"] is False


def test_the_open_finding_names_what_would_settle_it():
    """An unverified item no input can resolve is an asterisk, not a question.

    The CLI argument is part of the fix, so the detail text has to point at it
    -- otherwise a reader is told the verdict is open and given no way to close
    it.
    """
    f = payload_g_finding(14.8, None)
    assert "--payload-qual-g" in f["detail"]


def test_a_stated_rating_above_the_flown_g_passes():
    f = payload_g_finding(14.8, 25.0)
    assert f["severity"] == "pass"
    assert f["passed"] is True


def test_a_stated_rating_below_the_flown_g_fails():
    """The one branch that is a real failure rather than an open question."""
    f = payload_g_finding(14.8, 3.0)
    assert f["severity"] == "fail"
    assert f["passed"] is False
    assert "11.8 g beyond it" in f["detail"]


def test_the_boundary_is_inclusive_on_both_paths():
    """Exactly at the limit is a pass, not a failure.

    A payload qualified to exactly what it sees is qualified for the flight.
    Off-by-one here would fail vehicles that are precisely rated, which is the
    population most likely to sit on the boundary deliberately.
    """
    assert payload_g_finding(PAYLOAD_G_LIMIT, None)["severity"] == "pass"
    assert payload_g_finding(9.0, 9.0)["severity"] == "pass"


def test_a_rating_overrides_the_convention_in_the_strict_direction():
    """A payload rated below the generic level is judged against its own number.

    Optics and some detectors are qualified under 10 g. Falling back to the
    convention for them would pass a vehicle that breaks the payload, which is
    the same overclaim as the original defect wearing different clothes.
    """
    f = payload_g_finding(8.0, 5.0)
    assert f["severity"] == "fail", (
        "a 5 g payload on an 8 g ride must fail even though 8 g is inside the "
        "generic convention")


@pytest.mark.parametrize("qual", [None, 25.0, 3.0])
def test_every_branch_is_shaped_like_a_finding(qual):
    """Whatever the verdict, the record has to be consumable.

    The packet counts severities to derive its status, so a finding missing a
    severity or a passed flag would silently drop out of the verdict -- which
    is how this class of bug survives.
    """
    f = payload_g_finding(14.8, qual)
    assert set(f) == {"check", "passed", "detail", "severity"}
    assert f["severity"] in ("pass", "fail", "unverified")
    assert isinstance(f["passed"], bool)
    # passed and severity must agree; a finding that says pass in one field and
    # fail in the other is worse than either.
    assert f["passed"] == (f["severity"] == "pass")
