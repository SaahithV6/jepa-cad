"""The report must not deny a check it also reports the result of.

A packet was caught telling a reader "this packet does not analyse them
separately" about the interstages, twenty lines above a passing finding named
"interstage buckling, unpressurised". It also said "Baffles are not modelled"
in a document that sizes a ring baffle and charges its mass to the closure.

Neither was a lie when written. Both sentences described the packet accurately
until the capability they denied was added somewhere else in the file, and
nothing connected the new code to the old sentence. That is the same shape as
the defects this project keeps finding in its logic -- a fix applied where it
was noticed rather than everywhere it applies -- except that here the stale
half is prose, which no test was watching.

The direction of the contradiction is not the point. A reader who finds the
document disagreeing with itself has no way to know which half to believe, so
the passing finding is devalued exactly as much as the false denial is.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKETS = sorted((ROOT / "artifacts/verification").glob("packet_*/PACKET.json"))

pytestmark = pytest.mark.skipif(
    not PACKETS, reason="run scripts/plan_and_verify.py to produce a packet")

#: Claims the report must not make while the named check appears in its own
#: findings list.
#:
#: Deliberately an explicit table rather than a clever scan. A general "find
#: every denial" heuristic would either miss the phrasings that matter or flag
#: the many honest caveats this packet makes about things it genuinely does not
#: do -- plume impingement, tip-off, control-system sizing -- which are the
#: report at its most useful and must not be discouraged.
CONTRADICTIONS = (
    ("does not analyse them separately", "interstage buckling"),
    ("Baffles are not modelled", "slosh"),
)


@pytest.fixture(scope="module")
def newest() -> Path:
    return max(PACKETS, key=lambda p: p.stat().st_mtime)


@pytest.fixture(scope="module")
def packet(newest: Path) -> dict:
    return json.loads(newest.read_text())


@pytest.fixture(scope="module")
def report(newest: Path) -> str:
    md = list(newest.parent.glob("*.md"))
    if not md:
        pytest.skip("packet has no markdown report")
    return md[0].read_text()


@pytest.mark.parametrize("claim,check_substring", CONTRADICTIONS)
def test_the_report_does_not_deny_a_check_it_performed(
        report, packet, claim, check_substring):
    performed = [f["check"] for f in packet.get("assembly_findings", [])
                 if check_substring in f["check"]]
    if not performed:
        pytest.skip(f"no {check_substring!r} finding in this packet")
    assert claim not in report, (
        f"the report says {claim!r} while also reporting {performed!r}. "
        f"One of the two is out of date, and a reader cannot tell which")


def test_every_finding_appears_in_the_prose_by_name(report, packet):
    """A verdict a reader cannot locate is a verdict they cannot check.

    The findings table and the narrative are two views of one document. A
    finding present in JSON and absent from the report is how the packet
    previously carried results nothing forced a reader to see.
    """
    missing = [f["check"] for f in packet.get("assembly_findings", [])
               if f["check"] not in report]
    assert not missing, f"findings absent from the written report: {missing}"


def test_the_honest_caveats_are_not_collateral_damage(report):
    """Guard the guard.

    The rule above must never be satisfied by deleting the packet's admissions
    of what it does not do. Those are the most valuable sentences in the
    document, and a test that pushed toward removing them would be worse than
    no test. At least one genuine limitation has to survive.
    """
    admissions = [
        "does not size a control system",
        "are not modelled",
        "not verified here",
    ]
    assert any(a in report for a in admissions), (
        "the report no longer admits any limitation, which is far more likely "
        "to mean the caveats were stripped than that the packet became "
        "complete")
