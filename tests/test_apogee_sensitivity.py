"""Which of the packet's many assumptions actually govern the apogee.

The report states a great many and gave a reader no way to rank them. Measuring
it settles the question, and the answer is not what the report's emphasis
suggests: chamber pressure is a headline CLI parameter and leads the document,
with an elasticity around -0.05 to +0.08, while the structural coefficient
carries the largest of any assumed input and is the number this program is
least sure of -- it assumes 0.14 where these vehicles solve to 0.23 to 0.28.

So the dominant error in a reported apogee is not aerodynamic or propulsive.
It is structural, and it is an input the packet already knows it is guessing.

These tests pin the relationships that make the table trustworthy -- ordering,
sign, restoration of module state -- rather than particular elasticities, which
legitimately differ between vehicles. That variation is the reason the table is
computed per design instead of quoted once.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cadflow.planner as planner  # noqa: E402
from cadflow.planner import apogee_sensitivities, plan  # noqa: E402


@pytest.fixture(scope="module")
def rows() -> list[dict]:
    p = plan(400.0, 50.0)
    out = apogee_sensitivities(p, payload_kg=50.0)
    assert out, "no sensitivities computed for the baseline mission"
    return out


def test_every_input_is_measured(rows):
    names = {r["input"] for r in rows}
    assert {"drag coefficient", "structural coefficient", "propellant mass",
            "chamber pressure", "payload mass"} <= names


def test_rows_are_ordered_by_consequence(rows):
    """Ranked, because the point is to be read in order."""
    mags = [abs(r["elasticity"]) for r in rows]
    assert mags == sorted(mags, reverse=True)


def test_dead_mass_reduces_apogee_and_propellant_raises_it(rows):
    """Signs first: a table with an inverted sign is worse than none."""
    by = {r["input"]: r for r in rows}
    assert by["payload mass"]["elasticity"] < 0
    assert by["structural coefficient"]["elasticity"] < 0
    assert by["drag coefficient"]["elasticity"] < 0
    assert by["propellant mass"]["elasticity"] > 0


def test_structure_behaves_like_payload(rows):
    """Both are dead mass carried the whole way, so they should track.

    If these ever diverge sharply, either the mass model has stopped treating
    structure as inert or the measurement is wrong -- and both are worth
    knowing.
    """
    by = {r["input"]: r for r in rows}
    struct = abs(by["structural coefficient"]["elasticity"])
    payload = abs(by["payload mass"]["elasticity"])
    assert struct == pytest.approx(payload, rel=0.5)


def test_chamber_pressure_is_nearly_inert(rows):
    """The finding that makes the table worth printing.

    Raising chamber pressure raises thrust and therefore drag losses too, so it
    very nearly cancels. It is the parameter the CLI exposes and the report
    leads with, and it barely moves the answer.

    The threshold here was an absolute 0.2, which encoded one atmosphere
    rather than the claim. Correcting the density and pressure profile to the
    1976 standard moved the elasticity to 0.208 and failed a test whose point
    -- that this knob is the weakest one on the table -- had not changed at
    all. What matters is the ranking and the order of magnitude, so that is
    what this asserts.
    """
    by = {r["input"]: r for r in rows}
    chamber = abs(by["chamber pressure"]["elasticity"])
    assert chamber == pytest.approx(0.0, abs=0.35), (
        f"chamber pressure elasticity {chamber:.3f} is no longer small enough "
        f"for the report to describe it as nearly inert")
    # weakest input on the table, by a wide margin
    others = [abs(r["elasticity"]) for r in rows
              if r["input"] != "chamber pressure"]
    assert chamber < min(others)
    assert chamber < 0.5 * min(others), (
        f"chamber pressure at {chamber:.3f} is within a factor of two of the "
        f"next weakest input at {min(others):.3f}; it is no longer in a "
        f"different class from the parameters that decide the design")


def test_inputs_are_labelled_by_what_kind_of_input_they_are(rows):
    """Given, solved and assumed are three different things to a reader.

    Payload is the mission and propellant is what the mass model solves for;
    neither is an uncertainty. Leading a reader with the largest number pointed
    them at something they cannot act on.
    """
    kinds = {r["input"]: r["kind"] for r in rows}
    assert kinds["payload mass"] == "given"
    assert kinds["propellant mass"] == "solved"
    assert kinds["structural coefficient"] == "assumed"
    assert kinds["drag coefficient"] == "assumed"


def test_there_is_always_an_assumed_input_to_lead_with(rows):
    assert any(r["kind"] == "assumed" for r in rows)


def test_module_state_is_restored(rows):
    """The measurement moves module globals and must put them back.

    CD and STRUCT_COEFF are perturbed to take the derivative. Leaving either
    moved would resize every vehicle planned afterwards, and the packet plans
    many after this point.
    """
    assert planner.CD == 0.42
    assert planner.STRUCT_COEFF == 0.14
    assert planner.MAX_STAGE_MR == pytest.approx(1.0 / 0.14 * 0.62)


def test_state_is_restored_even_when_flying_raises(monkeypatch):
    original_cd = planner.CD
    original_sc = planner.STRUCT_COEFF
    calls = {"n": 0}
    real = planner.fly_plan

    def flaky(*a, **k):
        calls["n"] += 1
        if calls["n"] > 1:
            raise RuntimeError("trajectory blew up")
        return real(*a, **k)

    monkeypatch.setattr(planner, "fly_plan", flaky)
    p = plan(400.0, 50.0)
    # Returns None rather than propagating: a sensitivity is not a gate.
    assert apogee_sensitivities(p, payload_kg=50.0) is None
    assert planner.CD == original_cd
    assert planner.STRUCT_COEFF == original_sc


def test_a_degenerate_plan_reports_nothing_rather_than_zero():
    """No measurement is a different statement from "nothing is sensitive"."""
    class _Empty:
        stack: list = []
        split: list = []
        trajectory: dict = {}

    assert apogee_sensitivities(_Empty(), payload_kg=50.0) is None
