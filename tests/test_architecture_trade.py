"""A preference stated without its price is not a decision a reader can check.

``plan`` stops at the first stage count that closes and records "simpler
architectures are preferred so this is selected". That is a real engineering
preference -- every separation is a failure mode somebody has to buy -- and it
was reported honestly except for the one number that makes it judgeable.

For 10 kg to 400 km the selected single stage weighs 106.1 kg where two stages
close at 63.0 kg. The simplicity cost 41% of the vehicle and nothing said so,
because the alternative was never computed. A reader could not tell that from a
3% premium, and the two call for different decisions.

These pin the pricing, not the preference. Nothing here asks ``plan`` to select
differently.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cadflow.planner import (  # noqa: E402
    architecture_trade,
    plan,
    simplicity_premium,
)


@pytest.fixture(scope="module")
def trade_10kg_400km() -> list[dict]:
    return architecture_trade(400.0, 10.0)


def test_the_trade_prices_more_than_one_architecture(trade_10kg_400km):
    """A trade with one row prices nothing."""
    assert len(trade_10kg_400km) >= 2
    assert [t["stages"] for t in trade_10kg_400km] == sorted(
        t["stages"] for t in trade_10kg_400km)


def test_every_priced_architecture_actually_reaches_the_target(trade_10kg_400km):
    """A cheaper vehicle that misses the mission is not an alternative.

    The comparison is only meaningful between architectures that all do the
    job, so an entry that closes to a different apogee would make the premium
    a comparison of two different missions.
    """
    for t in trade_10kg_400km:
        assert abs(t["achieved_km"] - 400.0) / 400.0 < 0.05, t


def test_staging_is_lighter_for_this_mission(trade_10kg_400km):
    """The finding that prompted this, stated as a property.

    If this ever stops holding the premium below becomes meaningless, so it is
    worth asserting directly rather than leaving implied.
    """
    by_n = {t["stages"]: t["gross_kg"] for t in trade_10kg_400km}
    assert by_n[2] < by_n[1], (
        f"two stages should beat one for 10 kg to 400 km: {by_n}")


def test_the_premium_is_reported_when_the_selection_is_not_lightest():
    selected = plan(400.0, 10.0)
    trade = architecture_trade(400.0, 10.0)
    premium = simplicity_premium(trade, selected.stages)
    lightest = min(trade, key=lambda t: t["gross_kg"])
    if selected.stages == lightest["stages"]:
        pytest.skip("the planner already selects the lightest architecture")
    assert premium is not None
    assert premium["penalty_kg"] > 0
    assert premium["penalty_pct"] > 0
    assert premium["selected_stages"] == selected.stages
    assert premium["lightest_stages"] == lightest["stages"]


def test_no_premium_is_claimed_when_the_selection_is_lightest():
    """Silence is the right answer when the preference cost nothing.

    Reporting a zero premium on every high-energy mission -- where staging is
    not optional and the planner picks the lightest anyway -- would be noise
    that trains a reader to skip the section that matters.
    """
    trade = [{"stages": 2, "gross_kg": 900.0, "achieved_km": 2000.0,
              "split": [0.5, 0.5]},
             {"stages": 3, "gross_kg": 950.0, "achieved_km": 2000.0,
              "split": [0.4, 0.3, 0.3]}]
    assert simplicity_premium(trade, 2) is None


def test_an_empty_trade_prices_nothing():
    """No architectures priced means no claim, not a division by zero."""
    assert simplicity_premium([], 1) is None


def test_a_selection_absent_from_the_trade_is_not_priced():
    """Never compare the chosen vehicle against a row describing another one.

    If the search that priced the alternatives did not reach the architecture
    actually selected, the honest output is no premium rather than a number
    computed from a mismatched pair.
    """
    trade = [{"stages": 2, "gross_kg": 900.0, "achieved_km": 2000.0,
              "split": [0.5, 0.5]}]
    assert simplicity_premium(trade, 1) is None


def test_the_trade_is_priced_at_the_coefficient_it_is_told_to_use():
    """Alternatives must be weighed at the design's own structural coefficient.

    The first version of this function ignored the coefficient and priced every
    architecture at the module default of 0.14. A packet whose vehicle closed
    at 0.3039 and weighed 127.5 kg then printed a table saying its own selected
    architecture weighed 63.0 kg -- both numbers correct, describing different
    vehicles.

    That is the same defect the packet's provenance crosses exist to catch: a
    model applied to an input nobody gave it. Structure is a fraction of
    propellant, so a heavier coefficient must produce a heavier vehicle for the
    same mission.
    """
    light = architecture_trade(400.0, 10.0, struct_coeff=0.14)
    heavy = architecture_trade(400.0, 10.0, struct_coeff=0.30)
    by_n_light = {t["stages"]: t["gross_kg"] for t in light}
    by_n_heavy = {t["stages"]: t["gross_kg"] for t in heavy}
    shared = set(by_n_light) & set(by_n_heavy)
    assert shared, "no architecture closed under both coefficients"
    for n in shared:
        assert by_n_heavy[n] > by_n_light[n], (
            f"{n} stage(s) must weigh more at a 0.30 coefficient than at "
            f"0.14: {by_n_light[n]:.1f} vs {by_n_heavy[n]:.1f}")


def test_each_priced_row_records_the_coefficient_it_used():
    """So a reader can check the comparison rather than trust it."""
    for t in architecture_trade(400.0, 10.0, struct_coeff=0.22):
        assert t["struct_coeff"] == pytest.approx(0.22)


def test_the_module_coefficient_is_restored_afterwards():
    """Pricing a trade must not resize every vehicle planned afterwards.

    The coefficient is a module global that this function has to move to do its
    job. Leaving it moved would silently change every later plan in the
    process -- the packet plans a great many after this point.
    """
    import cadflow.planner as planner_module

    before = planner_module.STRUCT_COEFF
    before_mr = planner_module.MAX_STAGE_MR
    architecture_trade(400.0, 10.0, struct_coeff=0.30)
    assert planner_module.STRUCT_COEFF == before
    assert planner_module.MAX_STAGE_MR == before_mr


def test_the_coefficient_is_restored_even_when_the_search_raises(monkeypatch):
    """The restore has to survive a failure, or one bad mission poisons the run."""
    import cadflow.planner as planner_module

    def boom(*a, **k):
        raise RuntimeError("trajectory blew up")

    before = planner_module.STRUCT_COEFF
    monkeypatch.setattr(planner_module, "solve_for", boom)
    with pytest.raises(RuntimeError):
        architecture_trade(400.0, 10.0, struct_coeff=0.30)
    assert planner_module.STRUCT_COEFF == before


def test_the_premium_arithmetic_is_against_the_lightest():
    trade = [{"stages": 1, "gross_kg": 106.0, "achieved_km": 400.0,
              "split": [1.0]},
             {"stages": 2, "gross_kg": 63.0, "achieved_km": 400.0,
              "split": [0.5, 0.5]}]
    p = simplicity_premium(trade, 1)
    assert p["penalty_kg"] == pytest.approx(43.0)
    assert p["penalty_pct"] == pytest.approx(100.0 * 43.0 / 63.0)
