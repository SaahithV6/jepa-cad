"""A check that did not run reads exactly like one that passed.

Findings are appended from a dozen separate blocks, most wrapped in a try that
prints its reason to stdout and moves on. A block that raises therefore deletes
its verdict from the packet, and nothing downstream can distinguish a question
answered well from a question never asked.

That is not hypothetical. Replacing a hardcoded slosh acceleration left a
second use of the same variable raising NameError; the report swallowed it as
"assembly flight loads unavailable" and three findings vanished -- slosh
separation, flexible mode stabilisation and thrust vector control authority.
The run exited zero and the packet read as healthy. It was caught by diffing
the finding list against an earlier packet, which is a habit rather than a
guard, so this makes it a guard.

The first version of this test read packets out of artifacts/verification and
compared their finding lists. That was the wrong foundation twice over: those
files predate half the checks in the program, so the test reported on history
rather than on the code, and it would have passed vacuously the moment the
directory was cleared. The guard belongs where the findings are produced.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from scripts.plan_and_verify import (  # noqa: E402
    CORE_FINDINGS,
    CORE_LIQUID_FINDINGS,
    missing_core_findings,
)


def _findings(names) -> list[dict]:
    return [{"check": n, "passed": True, "severity": "pass", "detail": "x"}
            for n in names]


def test_a_complete_liquid_packet_is_missing_nothing():
    full = _findings(CORE_FINDINGS + CORE_LIQUID_FINDINGS)
    assert missing_core_findings(full) == []


def test_the_three_findings_that_actually_vanished_are_caught():
    """The regression this exists for, replayed.

    NameError inside the flight-loads block took these three with it.
    """
    dropped = {"slosh / pitch-mode separation", "flexible mode stabilisation",
               "thrust vector control authority"}
    survived = _findings(
        n for n in CORE_FINDINGS + CORE_LIQUID_FINDINGS if n not in dropped)
    assert set(missing_core_findings(survived)) == dropped


def test_a_solid_is_not_told_it_dropped_its_tank_checks():
    """A cast grain has no ullage and nothing to slosh.

    Reporting these as missing would invent a gap, which is the mirror of the
    defect the guard exists to catch -- and the same error as counting
    unmeshed coupons as design failures.
    """
    solid = _findings(CORE_FINDINGS)
    assert missing_core_findings(solid, has_liquid=False) == []
    # ...but a liquid missing the same three is a real hole
    assert set(missing_core_findings(solid, has_liquid=True)) == set(
        CORE_LIQUID_FINDINGS)


def test_an_empty_finding_list_reports_everything():
    """The total-failure case must not come back clean."""
    assert set(missing_core_findings([])) == set(
        CORE_FINDINGS + CORE_LIQUID_FINDINGS)


def test_the_order_is_stable():
    """The packet quotes this list, so it must not shuffle between runs."""
    partial = _findings(CORE_FINDINGS[:2])
    once = missing_core_findings(partial)
    assert once == missing_core_findings(list(reversed(partial)))
    assert once == [n for n in CORE_FINDINGS + CORE_LIQUID_FINDINGS
                    if n not in CORE_FINDINGS[:2]]


def test_the_core_set_names_no_check_that_needs_a_solver():
    """Guard against the set growing into things that go missing honestly.

    Fin flutter needs fins static margin sized, the engine thermal pair needs
    a combustion model, and the component findings need a mesher. Those report
    themselves as unverified when they are unavailable; putting them here
    would turn a documented absence into a spurious alarm.
    """
    solver_dependent = {
        "fin thickness clears flutter",
        "throat survives its own heat flux",
        "regenerative cooling closes",
        "flight barrel stress",
    }
    assert not solver_dependent & set(CORE_FINDINGS + CORE_LIQUID_FINDINGS)


def test_the_apogee_check_is_named_once():
    """The mission requirement is referenced, not restated.

    A second spelling of the same check name would make the guard look for a
    finding no block produces, which is how a duplicated fact becomes a false
    alarm.
    """
    from scripts.plan_and_verify import APOGEE_CHECK
    assert APOGEE_CHECK in CORE_FINDINGS


def test_every_core_name_is_produced_by_the_packet_source():
    """The set has to describe the program, not when it was written.

    A hardcoded expectation drifts: rename a check and this guard starts
    demanding a finding that no longer exists, failing every run for a reason
    that has nothing to do with the vehicle. Checked against the source rather
    than a packet so it stays cheap and needs no artifacts on disk.
    """
    src = (ROOT / "scripts" / "plan_and_verify.py").read_text()
    for name in CORE_FINDINGS + CORE_LIQUID_FINDINGS:
        assert src.count(f'"{name}"') >= 1, (
            f"the guard expects a finding named {name!r} that nothing in the "
            f"packet emits")
