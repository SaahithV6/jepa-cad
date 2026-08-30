"""The engine's own heat has to reach the verdict too.

The thermal section computed throat heat flux and regenerative cooling closure
and printed both in a table -- including a literal "cooling closes: **yes**/
**NO**" -- while the findings list, the status field and PACKET.json said
nothing about either. autodesign gates on both and repairs the design when they
are exceeded, so they governed the --autodesign route to the document and not
the document itself.

Same family as the skin-temperature and payload-g defects: a quantity that is
computed correctly, rendered accurately, and never allowed to decide anything.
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
    _engine_limits,
    engine_thermal_findings,
)

FLUX_LIMIT, MARGIN_LIMIT = _engine_limits()


def _thermal(flux: float = 35.0, margin: float = 80.0,
             feasible: bool = True) -> dict:
    return {"throat_heat_flux_MWm2": flux,
            "coolant": {"fuel": "rp1", "margin_k": margin,
                        "outlet_temp_k": 700.0 - margin,
                        "limit_temp_k": 700.0, "feasible": feasible}}


def _by_check(findings: list[dict], name: str) -> dict | None:
    for f in findings:
        if f["check"] == name:
            return f
    return None


def test_no_thermal_section_produces_no_findings():
    """A propellant with no combustion model was never judged, not passed."""
    assert engine_thermal_findings(None) == []
    assert engine_thermal_findings({}) == []


def test_the_limits_come_from_the_design_loop():
    """Both entry points have to agree on what a survivable throat is.

    Restating the numbers here would let the packet and the repair loop drift
    into disagreeing about the same engine, which is the defect this whole
    audit is about rather than a detail of it.
    """
    from cadflow.autodesign import DEFAULT_LIMITS
    assert FLUX_LIMIT == float(DEFAULT_LIMITS["throat_flux_mw_m2"])
    assert MARGIN_LIMIT == float(DEFAULT_LIMITS["coolant_margin_k"])


def test_a_healthy_engine_passes_both():
    fs = engine_thermal_findings(_thermal())
    assert {f["severity"] for f in fs} == {"pass"}
    assert len(fs) == 2


def test_a_throat_past_its_flux_limit_fails():
    f = _by_check(engine_thermal_findings(_thermal(flux=FLUX_LIMIT + 30)),
                  "throat survives its own heat flux")
    assert f["severity"] == "fail"
    assert f["passed"] is False


def test_the_flux_boundary_is_inclusive():
    f = _by_check(engine_thermal_findings(_thermal(flux=FLUX_LIMIT)),
                  "throat survives its own heat flux")
    assert f["severity"] == "pass"


def test_coolant_past_its_own_limit_is_a_burn_through():
    """Negative margin is a failure, not an open question.

    The coolant leaves the jacket hotter than it can survive; there is nothing
    unresolved about that.
    """
    f = _by_check(engine_thermal_findings(_thermal(margin=-30.0,
                                                   feasible=False)),
                  "regenerative cooling closes")
    assert f["severity"] == "fail"
    assert "burn-through" in f["detail"]


def test_a_thin_but_positive_margin_is_open_rather_than_failed():
    """The engine closes, so calling it failed would be an overclaim.

    It clears its limit by less than the design loop demands, which means the
    loop would have repaired it -- and this design was never offered that. That
    is an unestablished verdict, matching how the packet already treats a
    margin thinner than its own error bar.
    """
    f = _by_check(engine_thermal_findings(_thermal(margin=MARGIN_LIMIT / 2)),
                  "regenerative cooling closes")
    assert f["severity"] == "unverified"
    assert f["passed"] is False


def test_the_margin_boundary_is_inclusive():
    f = _by_check(engine_thermal_findings(_thermal(margin=MARGIN_LIMIT)),
                  "regenerative cooling closes")
    assert f["severity"] == "pass"


def test_infeasible_outranks_a_healthy_looking_margin():
    """The feasibility flag is not allowed to disagree with the verdict.

    If the cooling model says it does not close, a positive margin number does
    not overrule it -- two fields contradicting each other must resolve to the
    worse answer, never the better one.
    """
    f = _by_check(engine_thermal_findings(_thermal(margin=80.0,
                                                   feasible=False)),
                  "regenerative cooling closes")
    assert f["severity"] == "fail"


def test_a_self_contradicting_model_is_described_as_one():
    """Failing is right; calling it a burn-through would not be.

    The first version printed "620 K against its own 700 K limit, -80 K past
    it" -- a confident sentence describing nothing, built by negating a margin
    that was never negative. The verdict must be the worse of the two readings
    and the explanation must be the true one.
    """
    f = _by_check(engine_thermal_findings(_thermal(margin=80.0,
                                                   feasible=False)),
                  "regenerative cooling closes")
    assert "burn-through" not in f["detail"]
    assert "-80 K past it" not in f["detail"]
    assert "contradicting itself" in f["detail"]


def test_every_finding_is_shaped_like_a_finding():
    """The packet counts severities to derive status; malformed drops out."""
    for t in (_thermal(), _thermal(flux=200.0, margin=-5.0, feasible=False),
              _thermal(margin=1.0)):
        for f in engine_thermal_findings(t):
            assert set(f) == {"check", "passed", "detail", "severity"}
            assert f["severity"] in ("pass", "fail", "unverified")
            assert f["passed"] == (f["severity"] == "pass")


def test_an_analysis_that_could_not_run_is_reported_not_omitted():
    """Silence and "nothing to answer for" are different claims.

    Without cantera the two engine-thermal findings simply did not appear, and
    the reason went to stdout. A reader kept a packet with fifteen passing
    checks and nothing saying the throat heat flux and cooling closure had
    never been evaluated -- a gap in the analysis wearing the appearance of an
    absence of questions.
    """
    out = engine_thermal_findings(
        None, unavailable="ImportError: No module named 'cantera'")
    assert len(out) == 1
    assert out[0]["severity"] == "unverified"
    assert out[0]["passed"] is False
    assert "cantera" in out[0]["detail"]


def test_a_propellant_with_no_chamber_reports_nothing():
    """A cast grain is not a regeneratively cooled engine.

    The same reasoning that gives a solid no ullage and no slosh mode: there
    is genuinely nothing to report, so reporting an open question would be
    inventing one.
    """
    assert engine_thermal_findings(None, unavailable=None) == []
    assert engine_thermal_findings(None, unavailable=None,
                                   applies=False) == []


def test_a_working_analysis_is_unaffected_by_the_new_arguments():
    """The normal path must be untouched by the gap-reporting."""
    plain = engine_thermal_findings(_thermal())
    with_args = engine_thermal_findings(_thermal(), unavailable=None,
                                        applies=True)
    assert plain == with_args
    assert len(plain) == 2


def test_the_finding_says_which_kind_of_limit_was_exceeded():
    """Coking, decomposition and a wall limit are different claims.

    RP1 and CH4 coke: they crack and lay carbon on the channel wall, which
    insulates it and runs it hotter until it burns through. MMH decomposes.
    Those are properties of the propellant and exceeding them is a real
    burn-through.

    Hydrogen does neither at any temperature a jacket reaches, so its 500 K is
    not a fluid property -- it stands in for embrittlement and the wall's own
    service temperature. A 50 kg to 400 km LOX/LH2 stage fails on it by 17 K,
    and a reader deciding what to do about that needs to know the limit
    describes the channel rather than what is flowing through it.
    """
    def cooling(fuel, kind):
        return {"throat_heat_flux_MWm2": 35.0,
                "coolant": {"fuel": fuel, "margin_k": -17.0,
                            "outlet_temp_k": 517.0, "limit_temp_k": 500.0,
                            "feasible": False, "limit_kind": kind}}

    coking = _by_check(engine_thermal_findings(cooling("rp1", "coking")),
                       "regenerative cooling closes")
    assert "cokes above that temperature" in coking["detail"]

    wall = _by_check(engine_thermal_findings(cooling("lh2", "wall")),
                     "regenerative cooling closes")
    assert "describes the channel wall rather than the fluid" in wall["detail"]
    assert "cokes above" not in wall["detail"], (
        "hydrogen does not coke and the finding must not say it does")

    decomp = _by_check(engine_thermal_findings(cooling("mmh", "decomposition")),
                       "regenerative cooling closes")
    assert "decomposes above" in decomp["detail"]


def test_the_coolant_table_records_what_each_limit_means():
    """Four numbers with three different physical bases, stated as such."""
    from cadflow.thermal import COOLANTS

    kinds = {f: p.get("limit") for f, p in COOLANTS.items()}
    assert kinds["rp1"] == "coking"
    assert kinds["ch4"] == "coking"
    assert kinds["mmh"] == "decomposition"
    assert kinds["lh2"] == "wall", (
        "hydrogen's jacket limit is not a fluid property and must not be "
        "filed as one")
