"""Flutter has to be judged where the margin is smallest, at the stiffness the
fin actually has.

Two defects, found by asking whether max-Q is really the worst point for
flutter rather than assuming it. The reasoning had been "Vf goes as 1/sqrt(P)
and V rises through the burn, so max-Q is probably worst", which is a guess
dressed as an argument.

Working it properly: Vf = a*sqrt(G/(...P...)), and with a = sqrt(gamma R T) and
P = rho R T the temperature cancels exactly, leaving Vf proportional to
1/sqrt(rho) and the margin to 1/sqrt(2q). With a constant modulus max-Q is
therefore *exactly* the critical point, not approximately. Testing that
numerically is what exposed the atmosphere: Vf*sqrt(rho) should have been
constant and drifted 15% instead.

The modulus is not constant, so the margin really goes as sqrt(G(T)/2q) and
the critical point can move. Whether it does is a question about the fin's
temperature, and the first answer here was wrong.

Those temperatures came from ``skin_temp_k``, which is radiation equilibrium
-- what the part would reach sitting at that condition forever. On that basis
the fin read 596 K at max-Q and 776 K at 14.5 km, the softening beat the
falling dynamic pressure, the critical point moved to 14.5 km and the 1000 kg
vehicle's requirement went from 25.6 to 30.1 mm.

Integrating the fin's own heat balance says it is at 300 K at max-Q. A 23.6 mm
aluminium fin has a thermal time constant of minutes and max-Q arrives 23 s
after liftoff, so it has barely begun to warm. The knockdown is under 2%, the
critical point is max-Q again exactly as the constant-modulus algebra says,
and the requirement is back to 25.6 mm.

Both directions were errors of the same kind: judging a part by a temperature
nothing established it reaches. The sweep is still what decides -- a thin fin
does heat fast enough to matter -- but it now runs on flown temperatures.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cadflow.fin_flutter import (  # noqa: E402
    critical_point,
    flutter_speed_ms,
)
from cadflow.space_materials import (  # noqa: E402
    MODULUS_RETENTION,
    modulus_retention,
    retention_curve_limit_k,
)
from generate_propulsion_trajectory_corpus import (  # noqa: E402
    ambient_temperature_k,
    atmosphere,
)

FIN = dict(span_m=1.5698, root_chord_m=1.5178, tip_chord_m=0.7589,
           shear_modulus_pa=83.8e9)


# ------------------------------------------------------ the cancelling algebra
def test_flutter_speed_depends_only_on_density():
    """Vf ~ a/sqrt(P), and a/sqrt(rho R T) leaves sqrt(gamma/rho).

    So Vf*sqrt(rho) is a constant of the fin, independent of altitude. This is
    the identity that makes max-Q exactly critical for a constant modulus, and
    the check that caught the exponential atmosphere: it held in the isothermal
    stratosphere and drifted 15% through the troposphere, because that model's
    pressure and density did not satisfy the gas law.
    """
    vals = []
    for h in (0.0, 2_000.0, 5_000.0, 8_000.0, 11_000.0, 15_000.0, 20_000.0,
              30_000.0):
        rho, p, _ = atmosphere(h)
        vf = flutter_speed_ms(thickness_m=0.031396, ambient_pressure_pa=p,
                              temperature_k=ambient_temperature_k(h), **FIN)
        vals.append(vf * math.sqrt(rho))
    assert max(vals) / min(vals) == pytest.approx(1.0, rel=1e-9)


# ------------------------------------------------------------ stiffness vs heat
def test_every_curve_starts_at_room_temperature_and_falls():
    for family, curve in MODULUS_RETENTION.items():
        assert curve[0][1] == 1.0, f"{family} is not normalised to 1.0"
        temps = [t for t, _ in curve]
        fracs = [f for _, f in curve]
        assert temps == sorted(temps), f"{family} knots are out of order"
        assert fracs == sorted(fracs, reverse=True), (
            f"{family} stiffens as it heats")
        assert all(0.0 < f <= 1.0 for f in fracs)


def test_a_cold_fin_is_not_credited_with_extra_stiffness():
    """These alloys do stiffen slightly when cold; claiming it would be
    reading a conservatism as a gain."""
    assert modulus_retention("aluminum", 100.0)[0] == 1.0
    assert modulus_retention("steel", 4.0)[0] == 1.0


def test_aluminium_softens_faster_than_steel():
    """The reason the critical point moves on one and not the other."""
    for t in (500.0, 600.0, 700.0):
        assert (modulus_retention("aluminum", t)[0]
                < modulus_retention("steel", t)[0])


def test_an_unknown_family_is_named_rather_than_silently_defaulted():
    frac, family = modulus_retention("unobtainium", 600.0)
    assert family == "steel", "the fallback family must be reported"
    assert frac == modulus_retention("steel", 600.0)[0]
    # ...and a known one reports itself
    assert modulus_retention("titanium", 600.0)[1] == "titanium"


def test_retention_is_held_flat_past_the_last_knot_not_extrapolated():
    """Extrapolating a falling line gives a negative modulus.

    Held flat instead, and the packet says so when it happens rather than
    quoting a stiffness the curve has no data for.
    """
    limit = retention_curve_limit_k("aluminum")
    assert modulus_retention("aluminum", limit + 500.0)[0] == (
        modulus_retention("aluminum", limit)[0])
    assert modulus_retention("aluminum", limit + 500.0)[0] > 0.0


def test_the_curve_limit_is_reported_for_the_family_that_answers():
    assert retention_curve_limit_k("aluminum") == MODULUS_RETENTION[
        "aluminum"][-1][0]
    # unknown families fall back, and the limit must follow the fallback
    assert retention_curve_limit_k("unobtainium") == MODULUS_RETENTION[
        "steel"][-1][0]


# --------------------------------------------------------- the critical point
def _history(points) -> list[dict]:
    """(t, altitude, q, skin K) -> history rows."""
    out = []
    for t, alt, q, skin in points:
        rho, p, _ = atmosphere(alt)
        out.append({"t_s": t, "altitude_m": alt, "q_pa": q,
                    "skin_temp_k": skin, "velocity_ms": math.sqrt(2 * q / rho),
                    "pressure_pa": p, "ambient_temp_k": ambient_temperature_k(alt),
                    "mach": 0.0, "density_kg_m3": rho, "mass_kg": 1.0,
                    "stage_index": 0})
    return out


def test_a_constant_temperature_fin_is_critical_exactly_at_max_q():
    """The identity, through the sweep rather than the formula.

    If the modulus never changes, the worst point must be max-Q and the
    relative margin must be exactly 1.0.
    """
    h = _history([(0.0, 1_000.0, 50e3, 300.0), (10.0, 9_800.0, 188e3, 300.0),
                  (20.0, 15_000.0, 140e3, 300.0)])
    worst, at_q = critical_point(h, category="steel")
    assert worst.altitude_m == at_q.altitude_m == 9_800.0
    assert worst.relative_margin == pytest.approx(1.0)


def test_a_softening_fin_moves_the_critical_point_off_max_q():
    """The finding, as a property.

    At 15 km the dynamic pressure has fallen to 74% of max-Q but the fin is
    200 K hotter, and for aluminium that is the worse trade.
    """
    h = _history([(10.0, 9_800.0, 188e3, 596.0), (20.0, 15_000.0, 140e3, 790.0)])
    worst, at_q = critical_point(h, category="aluminum")
    assert at_q.altitude_m == 9_800.0
    assert worst.altitude_m == 15_000.0
    assert worst.relative_margin < 1.0


def test_the_same_profile_on_steel_stays_at_max_q():
    """Whether the point moves is a property of the alloy, not the trajectory.

    My first hand-sweep used steel and concluded max-Q was still critical. The
    vehicle's fins are aluminium. Same trajectory, different answer -- which is
    why the packet sweeps per vehicle instead of quoting a measured constant.
    """
    h = _history([(10.0, 9_800.0, 188e3, 596.0), (20.0, 15_000.0, 140e3, 790.0)])
    worst, at_q = critical_point(h, category="steel")
    assert worst.altitude_m == at_q.altitude_m == 9_800.0


def test_points_after_fin_separation_are_excluded():
    """The fins leave with stage 1.

    Peak heating happens above 28 km on these vehicles, long after separation
    on some of them. Judging a fin by conditions it is not present for would
    be the same defect as pairing a full tank with a burnout acceleration.
    """
    # The late point is made severe enough to win outright, so that excluding
    # it is what this measures. A realistic post-separation point loses on its
    # own -- which would let the test pass without the cut-off doing anything.
    h = _history([(10.0, 9_800.0, 188e3, 596.0),
                  (50.0, 28_000.0, 300e3, 1010.0)])  # after separation
    worst_all, _ = critical_point(h, category="aluminum")
    assert worst_all.altitude_m == 28_000.0, (
        "fixture: the late point must dominate, or the cut-off is untested")

    worst, _ = critical_point(h, category="aluminum", until_s=40.0)
    assert worst.altitude_m == 9_800.0, (
        "a post-separation point was allowed to set the flutter requirement")


def test_a_history_with_nothing_to_judge_returns_none():
    """Vacuum coast and pre-model steps are not a zero-margin fin."""
    assert critical_point([], category="steel") is None
    assert critical_point(_history([(0.0, 200_000.0, 0.0, 300.0)]),
                          category="steel") is None
    # a step with q but no skin temperature cannot be scored
    assert critical_point([{"t_s": 1.0, "altitude_m": 100.0, "q_pa": 5e3,
                            "skin_temp_k": None}], category="steel") is None


def test_the_critical_point_carries_what_sizing_needs():
    """Reporting that max-Q is wrong without saying what to use instead
    would leave the packet unable to act on its own finding."""
    h = _history([(10.0, 9_800.0, 188e3, 596.0), (20.0, 15_000.0, 140e3, 790.0)])
    worst, _ = critical_point(h, category="aluminum")
    assert worst.velocity_ms > 0.0
    assert worst.pressure_pa > 0.0
    assert worst.ambient_temp_k > 0.0
    assert 0.0 < worst.retention <= 1.0


# ------------------------------------------------------- the integrator's part
def test_the_integrator_records_the_fin_temperature_at_max_q():
    """max_skin_temp is the peak and happens ~20 km above max-Q.

    A flutter check handed the peak would judge the wrong point; one handed
    nothing used room temperature for a fin 300 K above it.
    """
    from cadflow.planner import plan

    p = plan(2000.0, 1000.0)
    tr = p.trajectory
    at_q = tr["max_q_skin_temp_k"]
    assert at_q is not None and at_q > 0.0
    assert at_q < tr["max_skin_temp_k"], (
        "the fin at max-Q cannot be hotter than the peak")
    assert tr["max_q_altitude_m"] < tr["max_skin_temp_altitude_m"]


def test_history_is_off_by_default():
    """The propellant search integrates thousands of trajectories."""
    from cadflow.planner import plan

    assert plan(2000.0, 1000.0).trajectory["history"] == []


def test_history_records_a_consistent_flight():
    from cadflow.multistage import integrate_stack
    from cadflow.planner import (NOSE_FINENESS, NOSE_SHAPE, drag_coefficient,
                                 plan)

    p = plan(2000.0, 1000.0)
    dia = max(0.10, (p.gross_kg / 1000.0) ** (1.0 / 3.0) * 0.55)
    r = integrate_stack(p.stack, 1000.0,
                        cd=drag_coefficient(NOSE_SHAPE, NOSE_FINENESS),
                        ref_area_m2=math.pi * (dia / 2) ** 2,
                        ref_length_m=max(1.0, 10.0 * dia), dt=0.2,
                        pitchover_angle=math.radians(3.0), history=True)
    hist = r["history"]
    assert len(hist) > 100
    # the recorded peak must be the peak of the record
    assert max(s["q_pa"] for s in hist) == pytest.approx(r["max_q_pa"])
    hottest = max((s["skin_temp_k"] for s in hist if s["skin_temp_k"]),
                  default=0.0)
    assert hottest == pytest.approx(r["max_skin_temp_k"], rel=1e-6)
    # time advances and the vehicle never gains mass
    assert [s["t_s"] for s in hist] == sorted(s["t_s"] for s in hist)


def test_the_skin_temperature_is_not_carried_forward_into_vacuum():
    """A per-step value left unreset reports a hot fin coasting in vacuum."""
    from cadflow.multistage import integrate_stack
    from cadflow.planner import (NOSE_FINENESS, NOSE_SHAPE, drag_coefficient,
                                 plan)

    p = plan(2000.0, 1000.0)
    dia = max(0.10, (p.gross_kg / 1000.0) ** (1.0 / 3.0) * 0.55)
    r = integrate_stack(p.stack, 1000.0,
                        cd=drag_coefficient(NOSE_SHAPE, NOSE_FINENESS),
                        ref_area_m2=math.pi * (dia / 2) ** 2,
                        ref_length_m=max(1.0, 10.0 * dia), dt=0.2,
                        pitchover_angle=math.radians(3.0), history=True)
    high = [s for s in r["history"] if s["altitude_m"] > 150_000.0]
    assert high, "this vehicle should coast well above the atmosphere"
    assert all(s["skin_temp_k"] is None for s in high), (
        "the skin model does not apply in vacuum and must report no answer "
        "rather than the last one it had")


# ------------------------------------- the temperature the sweep should use
def test_the_sweep_prefers_the_flown_temperature_over_the_bound():
    """skin_temp_k is radiation equilibrium and runs about twice the flown value.

    Judging a stiffness knockdown by it overstates the softening, which
    overstates the thickness the fin needs. The first version of this sweep did
    exactly that: it moved the critical point off max-Q to 14.5 km and raised
    the 1000 kg vehicle's requirement from 25.6 to 30.1 mm, on a fin the flown
    integration puts at 300 K rather than the 596 K equilibrium claimed. A
    23.6 mm aluminium fin has a thermal time constant of minutes and max-Q
    arrives 23 s after liftoff.
    """
    # Chosen inside the curve's data range on purpose. The first version used
    # 900 and 950 K, both past aluminium's last knot at 773 K where retention
    # is held flat, so the two points had identical stiffness and the premise
    # -- that equilibrium temperatures move the critical point -- was never
    # exercised.
    rows = _history([(10.0, 9_800.0, 188e3, 596.0),
                     (20.0, 15_000.0, 140e3, 790.0)])
    assert (modulus_retention("aluminum", 596.0)[0]
            != modulus_retention("aluminum", 790.0)[0]), (
        "fixture: the two temperatures must differ in stiffness")

    # equilibrium temperatures alone soften the fin badly at 15 km
    hot_worst, _ = critical_point(rows, category="aluminum")
    assert hot_worst.altitude_m == 15_000.0

    # the flown temperatures say it is barely warm, and max-Q governs again
    for row, flown in zip(rows, (310.0, 330.0)):
        row["skin_temp_transient_k"] = flown
    cool_worst, cool_q = critical_point(rows, category="aluminum")
    assert cool_worst.altitude_m == cool_q.altitude_m == 9_800.0
    assert cool_worst.skin_temp_k == 310.0
    assert cool_worst.retention > 0.99


def test_equilibrium_is_used_when_no_transient_was_integrated():
    """Falling back is the conservative direction, so it must still work.

    A caller that could not integrate a transient -- no specific heat on file,
    a Biot number outside the lumped range -- gets the bound, which overstates
    the softening rather than understating it.
    """
    rows = _history([(10.0, 9_800.0, 188e3, 900.0)])
    assert "skin_temp_transient_k" not in rows[0]
    worst, _ = critical_point(rows, category="aluminum")
    assert worst.skin_temp_k == 900.0


def test_a_thick_fin_barely_heats_before_max_q():
    """Thermal mass is why the knockdown vanished on these vehicles.

    Not a claim about fins in general: it is measured for the thickness the
    design carries, and a thin fin on the same trajectory runs much hotter.
    """
    from cadflow.multistage import integrate_stack
    from cadflow.planner import (NOSE_FINENESS, NOSE_SHAPE, drag_coefficient,
                                 plan)
    from cadflow.thermal import transient_skin_temperature

    p = plan(4000.0, 5.0)
    dia = max(0.10, (p.gross_kg / 1000.0) ** (1.0 / 3.0) * 0.55)
    length = max(1.0, 10.0 * dia)
    flown = integrate_stack(p.stack, 5.0,
                            cd=drag_coefficient(NOSE_SHAPE, NOSE_FINENESS),
                            ref_area_m2=math.pi * (dia / 2) ** 2,
                            ref_length_m=length, dt=0.2,
                            pitchover_angle=math.radians(3.0), history=True)
    hist = flown["history"]
    at_q = max(range(len(hist)), key=lambda i: hist[i]["q_pa"])

    temps = {}
    for mm in (1.0, 24.0):
        out = transient_skin_temperature(
            hist, areal_capacity_j_m2k=2700 * (mm / 1000.0) * 900,
            length_m=length, thickness_m=mm / 1000.0, conductivity_w_mk=167.0)
        temps[mm] = out["profile_k"][at_q]

    assert temps[24.0] < temps[1.0], "thermal mass must cool the thicker fin"
    assert temps[24.0] < 320.0, "a thick fin is barely above ambient at max-Q"
    assert temps[1.0] > temps[24.0] + 50.0, (
        "a 1 mm fin should be meaningfully hotter, or the mechanism is absent")
