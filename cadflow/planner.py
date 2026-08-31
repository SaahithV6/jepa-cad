"""Mission planner: choose the architecture, then size it.

Everything before this took the architecture as given -- two stages, split 0.72,
solved against a precomputed grid of payload and apogee. That answers the
specifications it was built for and nothing else, and it never *decides*
anything: the stage count and split were conventions in the source, not
conclusions from the mission.

This is the agent-planner layer from the statement of intent. Given any payload
and altitude, it:

  1. estimates the delta-v the mission needs,
  2. chooses a stage count from that, escalating when a simpler architecture
     would demand a mass ratio no structure can carry,
  3. optimises the propellant split across stages by search rather than
     convention,
  4. reports why it chose what it chose.

Architecture selection is a real decision here: a single stage is preferred
when it closes, because staging costs structure and complexity, and stages are
added only when the required mass ratio exceeds what the structural coefficient
allows. That is the same reasoning a person would apply, made explicit.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from cadflow.multistage import Stage, integrate_stack
from cadflow.wave_drag import cd_multiplier


def _bulk_density(propellant: str, of_ratio: float | None = None) -> float:
    """Loaded propellant bulk density, kg/m^3, falling back if chemistry is off."""
    try:
        from cadflow.combustion import REFERENCE, bulk_density

        of = REFERENCE[propellant][0] if of_ratio is None else float(of_ratio)
        return bulk_density(propellant, of)
    except Exception:  # noqa: BLE001
        return 1030.0


def chamber_properties(propellant: str, of_ratio: float | None = None):
    """(gamma, chamber temperature, molecular mass) from equilibrium chemistry.

    Replaces a lookup table that had one row per propellant and no dependence on
    mixture ratio, which meant the planner could not trade the single most
    important variable it has. Falls back to the old table only if the chemistry
    is unavailable, so a machine without Cantera still runs.
    """
    try:
        from cadflow.combustion import REFERENCE, chamber_equilibrium

        of = REFERENCE[propellant][0] if of_ratio is None else float(of_ratio)
        state = chamber_equilibrium(propellant, of)
        return state.gamma, state.chamber_temp_k, state.molecular_mass
    except Exception:  # noqa: BLE001 - chemistry is an enhancement, not a gate
        return PROPELLANTS[propellant]
from generate_propulsion_trajectory_corpus import (
    G0, P0, PROPELLANTS, nozzle_performance,
)

STRUCT_COEFF = 0.14
CD = 0.42

#: Liftoff thrust-to-weight per stage, the ladder build_stack_n sizes throats
#: against. Named here so the engine mass model and the throat sizing cannot
#: disagree about what thrust a stage produces.
_LIFTOFF_TWR: tuple[float, ...] = (4.5, 3.0, 2.2, 2.0)

#: Nose geometry the reference CD above is taken to describe. Shape reaches the
#: trajectory from here: cd_multiplier returns exactly 1.0 for a tangent ogive,
#: so the default vehicle flies precisely as it always did, and any other nose
#: moves the wave-drag share of CD by the amount slender-body theory predicts.
NOSE_SHAPE = "ogive"
NOSE_FINENESS = 3.0


def drag_coefficient(nose_shape: str = NOSE_SHAPE,
                     nose_fineness: float = NOSE_FINENESS) -> float:
    """Zero-lift CD for a vehicle with the given nose."""
    # forebody=True: a launch vehicle has no tail closure, so the CFD-measured
    # open-base ratio is the right one. The closed-body slender-body factor
    # dilutes every shape difference with a tail this vehicle does not have,
    # and refuses cones outright.
    return CD * cd_multiplier(nose_shape, nose_fineness, forebody=True)
# Above this mass ratio a stage's structure cannot be closed at STRUCT_COEFF:
# dry mass would have to be smaller than the tank holding the propellant.
MAX_STAGE_MR = 1.0 / STRUCT_COEFF * 0.62


@dataclass
class Plan:
    stages: int
    split: list[float]
    gross_kg: float
    achieved_km: float
    stack: list = field(default_factory=list)
    trajectory: dict = field(default_factory=dict)
    rationale: list[str] = field(default_factory=list)


# Earth gravitational parameter, for the energy form of the apogee relation.
MU_EARTH = 3.986004418e14
R_EARTH_M = 6.371e6


def required_delta_v(apogee_km: float) -> float:
    """Delta-v for a ballistic apogee, including gravity and drag losses.

    This used sqrt(2 g h), which assumes gravity is constant all the way up.
    That is fine low down and badly wrong high up, because g falls as 1/r^2:
    at 12,000 km it overstates the burnout speed by 1.7x and at 40,000 km by
    2.7x. The planner then demanded architectures the mission did not need, and
    declared reachable missions impossible.

    The energy form is exact for a ballistic arc:
        v = sqrt( 2 mu (1/R - 1/(R + h)) )
    """
    h = apogee_km * 1000.0
    v = math.sqrt(2.0 * MU_EARTH * (1.0 / R_EARTH_M - 1.0 / (R_EARTH_M + h)))
    return v * 1.35


def build_stack_n(total_prop: float, fractions: list[float], payload: float,
                  pc: float, prop: str, of_ratio: float | None = None,
                  twr_by_stage: list[float] | None = None,
                  ignition_ambient_pa: list[float] | None = None
                  ) -> tuple[list[Stage], float, list[tuple]]:
    """Build an N-stage stack given the propellant split.

    ``ignition_ambient_pa`` is the ambient pressure each stage is actually lit
    at, from a previous flight of this stack. Without it every throat is sized
    at sea level, which is right for stage 1 and wrong for everything above it:
    an upper stage's expansion ratio is over-expanded at 101 kPa, so the nozzle
    model truncates it at the separation plane and returns the thrust of a
    nozzle the stage does not have. See ``cadflow.nozzle_ambient``.
    """
    gamma, tc, mol = chamber_properties(prop, of_ratio)
    props = [total_prop * f for f in fractions]
    structs = [p * STRUCT_COEFF / (1 - STRUCT_COEFF) for p in props]

    # mass each stage must lift = payload + everything above it
    supported = []
    running = payload
    for i in range(len(props) - 1, -1, -1):
        running += props[i] + structs[i]
        supported.append(running)
    supported = list(reversed(supported))
    gross = supported[0]

    # Expansion ratio is assigned by stage position, not derived from the air
    # the stage lights in.
    #
    # Everything else about a stage is computed: the ambient it ignites at
    # comes from the flown trajectory and each throat is sized against it. The
    # expansion ratio is still a ladder indexed by stage number, so a second
    # stage gets 30 whether it lights at 20 kPa or at 1.
    #
    # Measured against the aerodynamic optimum at each stage's own ignition
    # pressure: stage 1 is over-expanded at sea level and loses 1.4% of
    # thrust, and an upper stage lighting near 1 kPa loses 4 to 5%, because
    # the optimum there is above 120 rather than 30.
    #
    # The ladder is not simply wrong. That optimum prices only the gas: a bell
    # at eps 120 is enormous, and its mass, its length and whether it fits
    # inside the interstage are costs this model does not carry. The ladder
    # stands in for those, and replacing it with the aerodynamic optimum would
    # trade a modelled constraint for an unmodelled one. What is reported is
    # the size of the gap, not a correction to apply -- the same treatment the
    # constant transonic drag coefficient gets.
    # eps_ladder_value owns the ladder, so the gap measurement below cannot
    # report a shortfall against a different one than the stack was built
    # with. Left as a literal here for one commit and caught immediately: the
    # thrust-to-weight ladder had just been de-duplicated three lines up.
    eps_by_stage = [eps_ladder_value(i) for i in range(4)]
    # Liftoff thrust-to-weight per stage. Exposed as an argument because it is
    # the lever that sets peak axial acceleration: hold thrust while mass falls
    # and acceleration climbs through the burn in proportion to the starting
    # ratio. A design loop that finds 16 g on a 10 g payload has to be able to
    # act on something.
    # _LIFTOFF_TWR, not a second copy of it.
    #
    # That constant was named so the engine mass model and the throat sizing
    # could not disagree about what thrust a stage produces, and this literal
    # was left standing beside it -- so the fact still had two homes and the
    # comment claiming otherwise was the only thing holding them together.
    twr_by_stage = list(twr_by_stage or _LIFTOFF_TWR)

    from cadflow.nozzle_ambient import sizing_ambient_pa

    stages = []
    for i, (p_i, s_i) in enumerate(zip(props, structs)):
        eps = eps_by_stage[min(i, len(eps_by_stage) - 1)]
        twr = twr_by_stage[min(i, len(twr_by_stage) - 1)]
        # Size each throat against the air its own stage lights in. Falls back
        # to sea level only for stage 1, which is where stage 1 lights; a
        # missing pressure for an upper stage means no trajectory has been flown
        # yet, and vacuum is the right first guess for a stage that ignites
        # above the atmosphere.
        if ignition_ambient_pa is not None and i < len(ignition_ambient_pa):
            p_size = sizing_ambient_pa(ignition_ambient_pa[i])
        else:
            p_size = P0 if i == 0 else 0.0
        u = nozzle_performance(chamber_pressure=pc, chamber_temp=tc,
                               expansion_ratio=eps, throat_area=1.0,
                               gamma=gamma, mol_mass=mol,
                               ambient_pressure=p_size)
        at = (twr * supported[i] * G0) / max(u["thrust"], 1e-9)
        stages.append(Stage(p_i, s_i, at, pc, eps, gamma, tc, mol, p_size))
    return stages, gross, list(zip(props, structs))


def fly_plan(total_prop: float, fractions: list[float], payload: float,
             pc: float, prop: str, pitchover_deg: float = 3.0,
             nose_shape: str = NOSE_SHAPE,
             nose_fineness: float = NOSE_FINENESS,
             of_ratio: float | None = None,
             twr_by_stage: list[float] | None = None,
             history: bool = False,
             track_skin: bool = True):
    stages, gross, split = build_stack_n(total_prop, fractions, payload, pc, prop,
                                         of_ratio, twr_by_stage)
    dia = max(0.10, (gross / 1000.0) ** (1.0 / 3.0) * 0.55)
    r = integrate_stack(stages, payload,
                        cd=drag_coefficient(nose_shape, nose_fineness),
                        ref_area_m2=math.pi * (dia / 2) ** 2,
                        # boundary-layer length: a vehicle is roughly ten
                        # diameters long, which is what sets its skin Reynolds
                        ref_length_m=max(1.0, 10.0 * dia),
                        dt=0.2,
                        pitchover_angle=math.radians(pitchover_deg),
                        history=history, track_skin=track_skin)
    return r["apogee_m"] / 1000.0, gross, stages, split, r


#: Apogee tolerance the propellant search accepts, as a fraction.
#:
#: Was 0.02, and the search stops at the *first* iterate inside it. The
#: pre-scan grid depends only on payload, so two different missions could get
#: the same bracket and accept the same midpoint: 10 kg to 400 km and 10 kg to
#: 800 km both came back at 105.0944826107027 kg, one stage and two, sixteen
#: matching significant digits. The vehicle was sized to the first bracket
#: point that landed within tolerance rather than to the mission, which makes
#: gross mass -- the number every downstream model sizes from -- not a function
#: of the specification at fine resolution.
#:
#: 0.005 separates them and holds apogee error inside about 1% across the
#: mission space. It costs more trajectory integrations, which is affordable
#: now only because the area-Mach inversion stopped costing 142 us a call:
#: before that this would have put the suite back over twenty minutes.
SOLVE_TOL = 0.005


def solve_for(target_km: float, fractions: list[float], payload: float,
              pc: float, prop: str, tol: float = SOLVE_TOL,
              pitchover_deg: float = 3.0,
              nose_shape: str = NOSE_SHAPE,
              nose_fineness: float = NOSE_FINENESS,
              of_ratio: float | None = None,
              twr_by_stage: list[float] | None = None):
    """Bisect total propellant until the stack flies the target."""
    # Near-escape missions need mass ratios around 95, so the upper bound has
    # to allow a vehicle that heavy or the search reports no solution for a
    # mission that is merely expensive. 40,000 km already needs ~650x payload.
    lo, hi = payload * 0.3, payload * 400000.0
    # Bracket and pre-scan read the apogee and discard everything else, so
    # they have no use for a skin temperature. Computing one at every step of
    # every probe was the single largest cost in the design loop.
    a_lo, *_ = fly_plan(lo, fractions, payload, pc, prop, pitchover_deg, nose_shape, nose_fineness, of_ratio, twr_by_stage, track_skin=False)
    a_hi, *_ = fly_plan(hi, fractions, payload, pc, prop, pitchover_deg, nose_shape, nose_fineness, of_ratio, twr_by_stage, track_skin=False)
    if not (a_lo <= target_km <= a_hi):
        return None

    # Coarse pre-scan to tighten the bracket before bisecting. The initial
    # bracket spans six orders of magnitude in propellant while, near escape,
    # the band that lands on a given apogee can be a few hundred kg wide:
    # apogee climbs 2,761 -> 12,766 -> 25,228 km and then goes to escape
    # between 1,000 and 2,000 kg. Bisection from the full bracket steps past
    # that band. Walking a log grid first finds the last point below target and
    # the first at or above it, which brackets the crossing tightly whatever
    # its width.
    n_scan = 40
    prev_x, prev_a = lo, a_lo
    for i in range(1, n_scan + 1):
        x = lo * (hi / lo) ** (i / n_scan)
        a, *_ = fly_plan(x, fractions, payload, pc, prop, pitchover_deg, nose_shape, nose_fineness, of_ratio, twr_by_stage, track_skin=False)
        if a >= target_km:
            lo, hi = prev_x, x
            break
        prev_x, prev_a = x, a
    # Keep the closest iterate, not the latest. Bisection probes both sides, and
    # a probe near the top of the bracket can be an escape trajectory with
    # infinite apogee; keeping the last one then throws away a solve that had
    # already converged.
    # Near escape, apogee is extraordinarily sensitive to delta-v: for a 5 kg
    # payload the four-stage bracket runs from 5.9 km to escape, so the band
    # that lands on 40,000 km is very narrow and 26 bisection steps cannot
    # resolve it. Each evaluation is a ~0.1 s trajectory, so more steps are
    # cheap.
    best = None
    best_err = float("inf")
    for _ in range(40):
        mid = math.sqrt(lo * hi)
        a, gross, stages, split, r = fly_plan(mid, fractions, payload, pc, prop,
                                             pitchover_deg, nose_shape, nose_fineness, of_ratio, twr_by_stage,
                                             track_skin=False)
        err = abs(a - target_km) / target_km if math.isfinite(a) else float("inf")
        if err < best_err:
            best_err, best = err, (mid, a, gross, stages, split, r)
        if err < tol:
            break
        if a < target_km:
            lo = mid
        else:
            hi = mid
    if best is None or best_err > 0.10:
        return None
    # Re-fly the winner once, with the skin temperature this time.
    #
    # The bisection compares apogees and nothing else, so every probe computing
    # a full skin-temperature history was work for an answer only the winner's
    # caller ever reads -- up to forty trajectories per solve, each solving a
    # radiation balance at every step. Flying the chosen one again costs a
    # single integration and leaves the returned trajectory carrying exactly
    # the fields it always did.
    #
    # Deterministic, so this reproduces the probe's own apogee; asserting that
    # would be checking Python's arithmetic rather than this program.
    mid = best[0]
    return (mid,) + tuple(fly_plan(mid, fractions, payload, pc, prop,
                                   pitchover_deg, nose_shape, nose_fineness,
                                   of_ratio, twr_by_stage))


def _splits_for(n: int) -> list[list[float]]:
    """Candidate propellant splits for an n-stage stack.

    Previously this hardcoded one, two and "else three" entries, so a candidate
    of four or five silently built a three-stage vehicle and missions needing
    more than three stages reported no solution. Generalised: each stage takes a
    geometric share of what remains, swept over the ratio, which brackets the
    usual optimum without an exhaustive search.
    """
    if n <= 1:
        return [[1.0]]
    out: list[list[float]] = []
    for ratio in (0.50, 0.58, 0.66, 0.74, 0.82):
        fr: list[float] = []
        remaining = 1.0
        for i in range(n - 1):
            take = remaining * ratio
            fr.append(take)
            remaining -= take
        fr.append(remaining)
        out.append(fr)
    return out


#: Bounded cache of completed plans. plan() is deterministic given its
#: arguments and the two module-level constants plan_sized mutates, so repeated
#: identical requests can be answered from here. The design loop asks for the
#: same vehicle many times while searching, and so does every test that
#: exercises the same mission twice.
#:
#: The key carries STRUCT_COEFF and MAX_STAGE_MR explicitly, because plan_sized
#: changes them mid-solve -- keying on the arguments alone would hand back a
#: vehicle sized at a different structural coefficient than the one asked for,
#: which is exactly the sort of silent wrong answer a cache is good at.
_PLAN_CACHE: dict = {}
_PLAN_CACHE_LIMIT = 512


def _remember_plan(key, value):
    """Store a plan, discarding the oldest entries once the cache is full."""
    if len(_PLAN_CACHE) >= _PLAN_CACHE_LIMIT:
        for stale in list(_PLAN_CACHE)[:_PLAN_CACHE_LIMIT // 4]:
            _PLAN_CACHE.pop(stale, None)
    _PLAN_CACHE[key] = value


def clear_plan_cache() -> None:
    """Drop every cached plan. For tests that mutate module-level physics."""
    _PLAN_CACHE.clear()


def plan(target_km: float, payload_kg: float, *, propellant: str = "lox_rp1",
         chamber_bar: float = 55.0, nose_shape: str = NOSE_SHAPE,
         nose_fineness: float = NOSE_FINENESS,
         of_ratio: float | None = None,
         twr_by_stage: list[float] | None = None,
         max_stages: int | None = None) -> Plan | None:
    """Choose an architecture for this mission and size it.

    ``max_stages`` caps the architecture. It exists because selection here is
    by gross mass alone -- ``if gross < best_plan.gross_kg`` -- and gross mass
    cannot see whether a stage can afford the tank it needs. A structural
    coefficient is a fraction, so structure scales with propellant, while
    minimum gauge scales with nothing; below some size the two cross and a
    stage's tank ends alone cost more than its whole structural allowance. This
    optimiser will happily pick that architecture, because every number it reads
    says the architecture is lighter. The cap is how a caller that *can* see the
    tankage tells it otherwise.
    """
    key = (round(float(target_km), 6), round(float(payload_kg), 6), propellant,
           round(float(chamber_bar), 6), nose_shape, round(float(nose_fineness), 6),
           None if of_ratio is None else round(float(of_ratio), 6),
           None if twr_by_stage is None else tuple(round(float(t), 6)
                                                   for t in twr_by_stage),
           # In the cache key, or the second call with a different cap gets the
           # first call's answer. plan() is memoised on every other argument
           # that changes its result and this one changes it more than most.
           None if max_stages is None else int(max_stages),
           round(STRUCT_COEFF, 9), round(MAX_STAGE_MR, 9))
    if key in _PLAN_CACHE:
        return _PLAN_CACHE[key]

    pc = chamber_bar * 1e5
    rationale: list[str] = []
    dv = required_delta_v(target_km)
    gamma, tc, mol = chamber_properties(propellant, of_ratio)
    u = nozzle_performance(chamber_pressure=pc, chamber_temp=tc,
                           expansion_ratio=20.0, throat_area=1.0,
                           gamma=gamma, mol_mass=mol, ambient_pressure=0.0)
    isp = u["isp"]
    mr_single = math.exp(dv / (isp * G0))
    rationale.append(
        f"mission needs about {dv/1000:.2f} km/s; at Isp {isp:.0f} s a single "
        f"stage would need mass ratio {mr_single:.2f}")

    if mr_single <= MAX_STAGE_MR:
        rationale.append(
            f"that is within what a stage can close at structural coefficient "
            f"{STRUCT_COEFF} (limit {MAX_STAGE_MR:.2f}), so try a single stage first")
        candidates = [1, 2, 3]
    else:
        n_needed = max(2, math.ceil(math.log(mr_single) / math.log(MAX_STAGE_MR)))
        rationale.append(
            f"that exceeds the {MAX_STAGE_MR:.2f} a stage can close, so at least "
            f"{n_needed} stages are required")
        candidates = [n_needed, n_needed + 1, n_needed + 2]
    if max_stages is not None:
        kept = [n for n in candidates if n <= int(max_stages)]
        if not kept:
            rationale.append(
                f"every architecture this mission needs has more than the "
                f"{int(max_stages)} stage(s) allowed")
            _remember_plan(key, None)
            return None
        candidates = kept

    best_plan = None
    for n in candidates:
        # search the split; equal-ish splits with more in the booster are the
        # usual optimum, so sample around that rather than exhaustively
        splits = _splits_for(n)
        for fr in splits:
          # The ascent profile is part of the design, not a constant. A 3 deg
          # pitchover suits a sounding rocket; on a high-energy flight it turns
          # the vehicle horizontal early, so beyond some point extra propellant
          # buys downrange instead of altitude and apogee stops responding --
          # non-monotonic, which no amount of bisection resolves. Steeper
          # profiles are searched alongside the mass.
          # Steeper first: high-energy missions need a more vertical profile,
          # and stopping at the first profile that closes keeps the search from
          # multiplying out to thousands of trajectory integrations.
          for pitch in (1.5, 3.0, 6.0):
            got = solve_for(target_km, fr, payload_kg, pc, propellant,
                            pitchover_deg=pitch, nose_shape=nose_shape,
                            nose_fineness=nose_fineness, of_ratio=of_ratio,
                            twr_by_stage=twr_by_stage)
            if got is None:
                continue
            tp, achieved, gross, stages, split, r = got
            if best_plan is None or gross < best_plan.gross_kg:
                # stage count comes from the split actually built, not from the
                # candidate n. The split table only generates up to 3 entries,
                # so a candidate of 4 or 5 was being reported against a 3-stage
                # vehicle -- a design packet claiming five stages for a stack
                # that has three.
                best_plan = Plan(stages=len(fr), split=fr, gross_kg=gross,
                                 achieved_km=achieved, stack=stages,
                                 trajectory=r, rationale=list(rationale))
            break   # this profile closed the mission; move to the next split
        if best_plan is not None and n == candidates[0]:
            best_plan.rationale.append(
                f"{best_plan.stages} stage(s) closes the mission at "
                f"{best_plan.gross_kg:.1f} kg "
                f"gross; simpler architectures are preferred so this is selected")
            break

    if best_plan is None:
        rationale.append("no architecture up to 3 stages closes this mission")
        _remember_plan(key, None)
        return None
    if not any("selected" in s for s in best_plan.rationale):
        best_plan.rationale.append(
            f"{best_plan.stages} stages selected, split "
            f"{[round(f,2) for f in best_plan.split]}, "
            f"{best_plan.gross_kg:.1f} kg gross")
    _remember_plan(key, best_plan)
    return best_plan


def apogee_sensitivities(p, *, payload_kg: float, chamber_bar: float = 55.0,
                         propellant: str = "lox_rp1",
                         pitchover_deg: float = 1.5,
                         step: float = 0.10) -> list[dict] | None:
    """Which assumptions the reported apogee actually depends on.

    The packet states a great many assumptions and gives a reader no way to
    tell which ones govern the answer. This perturbs each by a fixed fraction,
    re-flies the same mission, and reports the elasticity -- percent change in
    apogee per percent change in the input -- so the caveats can be read in
    order of consequence instead of in the order they happen to appear.

    On the 50 kg to 400 km vehicle the answer is sharper than the caveat list
    suggests. The structural coefficient has unit elasticity, the same as
    payload, because structure is dead mass carried the whole way; drag is
    -0.72; and chamber pressure is -0.05, which is to say the headline
    parameter the CLI exposes and the report leads with barely moves the
    result at all.

    That combination is what makes it worth computing rather than reasoning
    about. The structural coefficient is simultaneously the most consequential
    input and the one this program is least sure of -- it assumes 0.14 while
    these vehicles solve to between 0.23 and 0.28 -- so the dominant error in a
    reported apogee is not aerodynamic or propulsive, it is structural.

    Returns None rather than an empty list if the baseline cannot be flown, so
    an absent measurement never reads as "nothing is sensitive".
    """
    try:
        total_prop = sum(s.prop_mass_kg for s in p.stack)
        if total_prop <= 0:
            return None
        pc = float(chamber_bar) * 1e5

        def fly(**over) -> float:
            return fly_plan(
                over.get("prop", total_prop), p.split,
                over.get("payload", payload_kg), over.get("pc", pc),
                propellant, over.get("pitch", pitchover_deg))[0]

        base_km = fly()
        if base_km <= 0:
            return None
        out: list[dict] = []

        def record(name: str, apogee: float, fraction: float, note: str,
                   kind: str = "assumed"):
            delta = 100.0 * (apogee - base_km) / base_km
            out.append({"input": name, "kind": kind,
                        "step_pct": 100.0 * fraction,
                        "apogee_km": apogee, "apogee_delta_pct": delta,
                        "elasticity": delta / (100.0 * fraction),
                        "note": note})

        saved_cd = globals()["CD"]
        globals()["CD"] = saved_cd * (1.0 + step)
        try:
            record("drag coefficient", fly(), step,
                   "aerodynamics: the constant-Cd assumption and the missing "
                   "fin drag both land here")
        finally:
            globals()["CD"] = saved_cd

        saved_sc, saved_mr = globals()["STRUCT_COEFF"], globals()["MAX_STAGE_MR"]
        globals()["STRUCT_COEFF"] = saved_sc * (1.0 + step)
        globals()["MAX_STAGE_MR"] = 1.0 / globals()["STRUCT_COEFF"] * 0.62
        try:
            record("structural coefficient", fly(), step,
                   "structure is dead mass carried the whole way, so this "
                   "behaves exactly like payload")
        finally:
            globals()["STRUCT_COEFF"] = saved_sc
            globals()["MAX_STAGE_MR"] = saved_mr

        record("propellant mass", fly(prop=total_prop * (1.0 + step)), step,
               "what the mass model is solving for", kind="solved")
        record("chamber pressure", fly(pc=pc * (1.0 + step)), step,
               "raises thrust and therefore drag losses too, so it very nearly "
               "cancels")
        record("payload mass", fly(payload=payload_kg * (1.0 + step)), step,
               "the mission itself, listed for scale rather than as an "
               "uncertainty", kind="given")

        out.sort(key=lambda r: -abs(r["elasticity"]))
        return out
    except Exception:  # noqa: BLE001 - a sensitivity is not a gate
        return None


def transonic_cd_factor(mach: float) -> float:
    """Conventional transonic drag-rise multiplier on body Cd.

    A generic shape, not a measurement of this vehicle: flat below Mach 0.8,
    roughly doubling by Mach 1.05, decaying through Mach 2 and gone by Mach 3.
    Real bodies vary substantially around it with fineness and boattail.

    It exists to size an error bar, not to replace the constant. The drag model
    here is linear slender-body theory, which gives a Mach-independent wave
    drag area -- defensible supersonically and explicitly not valid transonic,
    which is precisely where Cd moves most.
    """
    m = float(mach)
    if m < 0.8:
        return 1.0
    if m < 1.05:
        return 1.0 + 4.0 * (m - 0.8)
    if m < 2.0:
        return 2.0 - 0.947 * (m - 1.05)
    if m < 3.0:
        return 1.1 - 0.1 * (m - 2.0)
    return 1.0


def transonic_apogee_sensitivity(p, *, payload_kg: float,
                                 chamber_bar: float = 55.0,
                                 propellant: str = "lox_rp1",
                                 pitchover_deg: float = 1.5) -> dict | None:
    """What holding Cd constant through transonic is worth, in apogee.

    The trajectory flies one drag coefficient the whole way up. Apogee is
    violently sensitive to it -- a 50% error in Cd costs 32% of apogee on the
    50 kg to 400 km vehicle -- so the one regime the drag model does not cover
    is worth a number rather than a caveat.

    Re-flies the same stack with the transonic rise applied and reports the
    difference. The cost tracks how long the vehicle lingers in the band: 3.8 s
    of dwell costs 6 to 9% of apogee, while a small vehicle spending 17.8 s
    there loses a quarter of it. That spread is why this is computed per
    vehicle instead of quoted as a rule.

    Returns None if the comparison cannot be made, rather than a zero that
    would read as "no penalty".
    """
    try:
        total_prop = sum(s.prop_mass_kg for s in p.stack)
        if total_prop <= 0:
            return None
        pc = float(chamber_bar) * 1e5
        constant_km, *_ = fly_plan(total_prop, p.split, payload_kg, pc,
                                   propellant, pitchover_deg)
        saved = globals()["drag_coefficient"]

        def _mach_dependent(*args, **kwargs):
            base = saved(*args, **kwargs)
            return lambda m: base * transonic_cd_factor(m)

        globals()["drag_coefficient"] = _mach_dependent
        try:
            risen_km, *_ = fly_plan(total_prop, p.split, payload_kg, pc,
                                    propellant, pitchover_deg)
        finally:
            globals()["drag_coefficient"] = saved
        if constant_km <= 0:
            return None
        return {
            "constant_cd_km": constant_km,
            "transonic_rise_km": risen_km,
            "apogee_delta_pct": 100.0 * (risen_km - constant_km) / constant_km,
            "transonic_dwell_s": float(
                p.trajectory.get("transonic_dwell_s") or 0.0),
            "max_mach": float(p.trajectory.get("max_mach") or 0.0),
        }
    except Exception:  # noqa: BLE001 - a sensitivity is not a gate
        return None


def architecture_trade(target_km: float, payload_kg: float, *,
                       propellant: str = "lox_rp1",
                       chamber_bar: float = 55.0,
                       of_ratio: float | None = None,
                       twr_by_stage: list[float] | None = None,
                       max_n: int = 3,
                       tol: float = 0.005,
                       struct_coeff: float | None = None) -> list[dict]:
    """What every architecture that closes this mission would weigh.

    ``plan`` stops at the first stage count that closes and records "simpler
    architectures are preferred so this is selected". That preference is
    defensible -- each separation is a failure mode nobody wants to buy -- but
    it was stated without its price, because the alternatives were never
    computed. For 10 kg to 400 km the single stage it selects weighs 106.1 kg
    where two stages close at 63.0 kg: the simplicity cost 41% of the vehicle,
    and nothing in the packet said so.

    This does not change what ``plan`` selects. It prices the decision, so a
    reader can tell a 3% premium from a 41% one and take the trade knowingly
    rather than by default.

    Ordered by stage count. Architectures that do not close are omitted rather
    than reported as infinitely heavy, because "no solution found within the
    search bounds" and "too heavy to fly" are different statements.

    ``struct_coeff`` has to be the coefficient the design was actually sized
    at. The first version of this omitted it and priced every architecture at
    the module default of 0.14, so a packet whose vehicle closed at 0.3039 and
    weighed 127.5 kg printed a table saying its own selected architecture
    weighed 63.0 kg. Both numbers were computed correctly and they describe
    different vehicles, which is the exact defect -- a model applied to inputs
    nobody supplied -- that this packet's provenance checks exist to catch.
    """
    pc = float(chamber_bar) * 1e5
    out: list[dict] = []
    _saved_coeff = STRUCT_COEFF
    _saved_mr = MAX_STAGE_MR
    try:
        if struct_coeff is not None:
            globals()["STRUCT_COEFF"] = float(struct_coeff)
            globals()["MAX_STAGE_MR"] = 1.0 / float(struct_coeff) * 0.62
        for n in range(1, int(max_n) + 1):
            best: tuple[float, float, list[float]] | None = None
            for fr in _splits_for(n):
                for pitch in (1.5, 3.0, 6.0):
                    got = solve_for(target_km, fr, payload_kg, pc, propellant,
                                    tol=tol, pitchover_deg=pitch,
                                    of_ratio=of_ratio,
                                    twr_by_stage=twr_by_stage)
                    if got is None:
                        continue
                    _tp, achieved, gross, _stack, _split, _r = got
                    if best is None or gross < best[0]:
                        best = (gross, achieved, list(fr))
                    # This profile closed it; the next split is a better use of
                    # the time than a third pitchover on the same one.
                    break
            if best is not None:
                out.append({"stages": len(best[2]), "gross_kg": best[0],
                            "achieved_km": best[1],
                            "split": [round(f, 4) for f in best[2]],
                            "struct_coeff": round(STRUCT_COEFF, 6)})
    finally:
        globals()["STRUCT_COEFF"] = _saved_coeff
        globals()["MAX_STAGE_MR"] = _saved_mr
    return out


def architecture_at_coefficient(target_km: float, payload_kg: float,
                                struct_coeff: float, *,
                                propellant: str = "lox_rp1",
                                chamber_bar: float = 55.0,
                                of_ratio: float | None = None) -> int | None:
    """The stage count this mission would be given at a stated coefficient.

    Architecture selection reasons from the structural coefficient -- "that is
    within what a stage can close at structural coefficient 0.14" is in the
    packet's own rationale -- so the coefficient assumed while choosing has to
    be the one the finished vehicle has, or the reasoning describes a different
    vehicle.

    The module default is 0.14. The vehicles this program actually designs
    solve to between 0.23 and 0.28, because they are small enough that minimum
    gauge dominates. Across twelve missions and four propellants, eight came
    out with a different stage count at the solved coefficient than at 0.14:
    an optimistic structure makes single stages look feasible when they are
    not.

    Returns None when no architecture closes at that coefficient.
    """
    _saved_coeff = STRUCT_COEFF
    _saved_mr = MAX_STAGE_MR
    try:
        globals()["STRUCT_COEFF"] = float(struct_coeff)
        globals()["MAX_STAGE_MR"] = 1.0 / float(struct_coeff) * 0.62
        p = plan(target_km, payload_kg, propellant=propellant,
                 chamber_bar=chamber_bar, of_ratio=of_ratio)
        return None if p is None else int(p.stages)
    finally:
        globals()["STRUCT_COEFF"] = _saved_coeff
        globals()["MAX_STAGE_MR"] = _saved_mr


def simplicity_premium(trade: list[dict], selected_stages: int) -> dict | None:
    """What the selected architecture costs against the lightest that closes.

    Returns None when the selection is already the lightest, which is the
    common case for high-energy missions where staging is not optional.
    """
    if not trade:
        return None
    chosen = next((t for t in trade if t["stages"] == int(selected_stages)), None)
    lightest = min(trade, key=lambda t: t["gross_kg"])
    if chosen is None or lightest["stages"] == chosen["stages"]:
        return None
    penalty = chosen["gross_kg"] - lightest["gross_kg"]
    return {
        "selected_stages": chosen["stages"],
        "selected_gross_kg": chosen["gross_kg"],
        "lightest_stages": lightest["stages"],
        "lightest_gross_kg": lightest["gross_kg"],
        "penalty_kg": penalty,
        "penalty_pct": 100.0 * penalty / max(1e-9, lightest["gross_kg"]),
    }


def plan_sized(target_km: float, payload_kg: float, *,
               propellant: str = "lox_rp1", chamber_bar: float = 55.0,
               max_iters: int = 8, tol: float = 0.01,
               of_ratio: float | None = None,
              twr_by_stage: list[float] | None = None):
    """Plan a mission with structural mass solved rather than assumed.

    STRUCT_COEFF is a constant asserted in the source. Real structural mass
    depends on the loads the stage carries and the radius it carries them at,
    and those depend on the vehicle's mass -- which depends on the structural
    mass. It is a fixed point, so iterate it: size the vehicle at the current
    coefficient, size the walls from the resulting loads, recompute the
    coefficient, repeat.

    Returns the plan plus the coefficient it converged to, which is the number
    that was previously guessed.
    """
    import math as _m

    from cadflow.structural_sizing import stage_structural_mass

    # Save and restore around the whole solve. The restore used to sit after
    # the loop, outside any finally, and wrote a hardcoded 0.14 rather than
    # whatever had been there -- so an exception anywhere in the iteration left
    # the module permanently mis-configured, and every design made afterwards in
    # the same process silently used the last iterate's coefficient. It happens
    # to restore correctly on the happy path, which is exactly what makes that
    # kind of bug survive.
    _saved_coeff = STRUCT_COEFF
    _saved_mr = MAX_STAGE_MR

    coeff = STRUCT_COEFF
    history = []
    p = None
    try:
      for it in range(max_iters):
          globals()["STRUCT_COEFF"] = coeff
          globals()["MAX_STAGE_MR"] = 1.0 / coeff * 0.62
          p = plan(target_km, payload_kg, propellant=propellant,
                   chamber_bar=chamber_bar, of_ratio=of_ratio)
          if p is None:
              return None, coeff, history

          radius_m = max(0.05, (p.gross_kg / 1000.0) ** (1.0 / 3.0) * 0.55 / 2.0)
          # Load each stage's structure with the acceleration this iterate's own
          # trajectory actually reaches, not an assumed 4.5 g and 3.0 g. Those
          # assumptions understated the load by a factor of three to five -- the
          # flown peaks for a two-stage vehicle are 15.4 g and 16.5 g -- which is
          # why this fixed point converged to a structural coefficient around
          # 0.05 when real sounding rockets sit at 0.10 to 0.25. The structure was
          # coming out light because it was being sized for a flight it does not
          # make.
          flown_g = p.trajectory.get("max_axial_g_by_stage") or []
          total_struct = 0.0
          total_prop = 0.0
          for i, st in enumerate(p.stack):
              supported = payload_kg + sum(s.prop_mass_kg + s.struct_mass_kg
                                           for s in p.stack[i:])
              g_load = flown_g[i] if i < len(flown_g) else (4.5 if i == 0 else 3.0)
              # Same two loads as in required_struct_coeff, and the same
              # correction. This is a second copy of that construction, so the
              # engine was sized on the shell bound here too -- which is why
              # struct_coeff_solved stayed at 0.23 after the other call site
              # was fixed and struct_coeff_used dropped to 0.19.
              thrust = supported * G0 * g_load
              engine_thrust = supported * G0 * _LIFTOFF_TWR[min(
                  i, len(_LIFTOFF_TWR) - 1)]
              m_struct, _parts = stage_structural_mass(
                  st.prop_mass_kg, radius_m, thrust,
                  engine_thrust_n=engine_thrust)
              total_struct += m_struct
              total_prop += st.prop_mass_kg

          new_coeff = total_struct / max(total_struct + total_prop, 1e-6)
          new_coeff = min(0.60, max(0.03, new_coeff))
          history.append({"iter": it, "coeff_in": coeff, "coeff_out": new_coeff,
                          "gross_kg": p.gross_kg, "stages": p.stages,
                          "struct_kg": total_struct, "prop_kg": total_prop})
          if abs(new_coeff - coeff) / max(coeff, 1e-6) < tol:
              coeff = new_coeff
              break
          # damped update: the map can oscillate when buckling and strength swap
          coeff = 0.5 * coeff + 0.5 * new_coeff

    finally:
        globals()["STRUCT_COEFF"] = _saved_coeff
        globals()["MAX_STAGE_MR"] = _saved_mr
    return p, coeff, history


def required_struct_coeff(p, *, material_id: str | None = None) -> float:
    """The structural coefficient this plan's own loads demand.

    One pass of the fixed point in `plan_solved`, exposed on its own so a design
    loop can ask "does this vehicle's structure close?" without paying for the
    whole solve. Sizes each stage's structure from the acceleration its own
    trajectory reaches and the mass it actually carries, then reports the
    coefficient that implies.

    When this comes back above the coefficient the plan was built at, the
    vehicle is lighter on paper than it can be built -- the design does not
    close, and no amount of iterating on chamber pressure will change that.
    """
    from cadflow.structural_sizing import stage_structural_mass

    mat: dict = {}
    if material_id:
        from cadflow.space_materials import iter_materials

        for m in iter_materials():
            if m.material_id == material_id and m.yield_mpa:
                mat = {"density_kg_m3": m.density_kg_m3,
                       "yield_pa": m.yield_mpa * 1e6,
                       "modulus_pa": m.youngs_modulus_gpa * 1e9}
                break

    radius_m = max(0.05, (p.gross_kg / 1000.0) ** (1.0 / 3.0) * 0.55 / 2.0)
    flown_g = p.trajectory.get("max_axial_g_by_stage") or []
    total_struct = 0.0
    total_prop = 0.0
    for i, st in enumerate(p.stack):
        supported = sum(s.prop_mass_kg + s.struct_mass_kg for s in p.stack[i:])
        g_load = flown_g[i] if i < len(flown_g) else (4.5 if i == 0 else 3.0)
        # Two different loads, which were one number.
        #
        # The shells carry the worst axial load, taken as the mass at ignition
        # times the peak acceleration -- an upper bound, since peak g arrives
        # at burnout when most of that mass has gone, but a defensible one.
        #
        # The engine is sized by the thrust it produces, and that is the
        # liftoff thrust-to-weight the stack was built at. Using the shell
        # bound for it overstated the engine by 3.42x on the 50 kg to 400 km
        # vehicle, and the engine is 85% of the structural mass, so the
        # coefficient read 0.29 where real thrust gives 0.128 -- which is why
        # this program's vehicles kept landing at twice the heaviest stage ever
        # flown while the packet explained it as an effect of their size.
        thrust = supported * G0 * g_load
        engine_thrust = supported * G0 * _LIFTOFF_TWR[min(
            i, len(_LIFTOFF_TWR) - 1)]
        m_struct, _parts = stage_structural_mass(st.prop_mass_kg, radius_m,
                                                 thrust,
                                                 engine_thrust_n=engine_thrust,
                                                 **mat)
        total_struct += m_struct
        total_prop += st.prop_mass_kg
    coeff = total_struct / max(total_struct + total_prop, 1e-6)
    return float(min(0.60, max(0.03, coeff)))


def optimise_mixture_ratio(target_km: float, payload_kg: float, *,
                           propellant: str = "lox_rp1",
                           chamber_bar: float = 55.0,
                           lo: float = 1.2, hi: float = 7.0,
                           steps: int = 12):
    """Choose the mixture ratio that gives the lightest vehicle for the mission.

    This is the trade that makes mixture ratio a design variable rather than a
    constant. Running rich raises specific impulse, which shrinks the propellant
    load; it also drops the bulk density, which grows the tank that has to hold
    it. Neither effect wins everywhere, and where the balance falls depends on
    the propellant -- which is why a hydrogen vehicle flies at O/F 5.5 when its
    characteristic velocity peaks near 2.4.

    Uses the structure-solving planner, not the fixed-coefficient one. That is
    the whole point: with a constant structural coefficient the tank mass does
    not depend on what is in the tank, bulk density never enters the objective,
    and the optimiser sees only specific impulse -- which put hydrogen at O/F
    2.65, right next to its characteristic-velocity optimum and nowhere near
    what anything flies.

    Returns the best mixture ratio and the full sweep, so the shape of the
    trade is visible rather than just its answer.
    """
    sweep = []
    best = None
    for i in range(steps + 1):
        of = lo + (hi - lo) * i / steps
        try:
            candidate, coeff, _hist = plan_sized(
                target_km, payload_kg, propellant=propellant,
                chamber_bar=chamber_bar, of_ratio=of)
        except Exception:  # noqa: BLE001
            continue
        if candidate is None:
            continue
        struct = sum(st.struct_mass_kg for st in candidate.stack)
        prop_mass = sum(st.prop_mass_kg for st in candidate.stack)
        rho = _bulk_density(propellant, of)
        # tank volume is what the density buys or costs
        volume = prop_mass / max(rho, 1.0)
        sweep.append({"of_ratio": of, "gross_kg": candidate.gross_kg,
                      "stages": candidate.stages, "struct_kg": struct,
                      "prop_kg": prop_mass, "bulk_density": rho,
                      "struct_coeff": coeff,
                      "propellant_volume_m3": volume})
        if best is None or candidate.gross_kg < best[1]:
            best = (of, candidate.gross_kg)
    if best is None:
        return None, sweep
    return best[0], sweep


def expansion_ratio_gap(p, *, propellant: str = "lox_rp1") -> list[dict] | None:
    """What the positional expansion-ratio ladder costs, per stage.

    Compares the eps each stage is given against the one that maximises thrust
    at the ambient pressure it actually ignites at. Returns None rather than an
    empty list when it cannot be computed, so an absent measurement never reads
    as no gap.

    The optimum here is aerodynamic only. A bell sized for near-vacuum is long
    and heavy and has to fit inside the interstage, and none of that is priced,
    so this is the size of an assumption rather than performance available for
    the taking.
    """
    try:
        gamma, tc, mol = chamber_properties(propellant)
        ambients = p.trajectory.get("ignition_ambient_pa") or []
        out: list[dict] = []
        for i, st in enumerate(p.stack):
            pa = (ambients[i] if i < len(ambients) and ambients[i] == ambients[i]
                  else (P0 if i == 0 else 0.0))
            used = eps_ladder_value(i)
            best_eps, best_thrust = used, -1.0
            # Wide enough that a near-vacuum optimum is bracketed rather than
            # clipped: an earlier sweep stopped at 124 and reported the edge of
            # its own grid as the answer.
            e = 4.0
            while e <= 400.0:
                u = nozzle_performance(
                    chamber_pressure=st.chamber_pressure_pa, chamber_temp=tc,
                    expansion_ratio=e, throat_area=1.0, gamma=gamma,
                    mol_mass=mol, ambient_pressure=pa)
                if u["thrust"] > best_thrust:
                    best_eps, best_thrust = e, u["thrust"]
                e += 1.0
            got = nozzle_performance(
                chamber_pressure=st.chamber_pressure_pa, chamber_temp=tc,
                expansion_ratio=used, throat_area=1.0, gamma=gamma,
                mol_mass=mol, ambient_pressure=pa)["thrust"]
            # An optimum at the edge of the sweep is the edge, not an answer.
            #
            # Near vacuum there is no finite best expansion ratio: thrust rises
            # monotonically with area and only nozzle mass stops it. Reporting
            # 400 there quotes the grid boundary, which is the mistake this
            # function's own comment was written to avoid and which it made
            # anyway the first time it ran on a stage lighting at 0.14 kPa.
            unbounded = best_eps >= 399.0
            # The other half of the trade, now that a bell has a mass.
            #
            # The thrust column alone said an upper stage was leaving 8% on the
            # table, and the caveat beside it asserted that a bigger bell was
            # "long and heavy" without carrying the cost. Both sides are in the
            # same units here, and the answer is that the ladder is roughly
            # right: going from eps 30 to the thrust optimum buys a few kN and
            # costs over a hundred kilograms of nozzle on a stage whose whole
            # structure is a few hundred.
            bell_used = bell_optimum = None
            try:
                from cadflow.sculpt import bell_contour, bell_wall_mass_kg

                r_t = math.sqrt(st.throat_area_m2 / math.pi)
                bell_used = bell_wall_mass_kg(
                    bell_contour(r_t, used), 0.002, 8250.0)
                if not unbounded:
                    bell_optimum = bell_wall_mass_kg(
                        bell_contour(r_t, best_eps), 0.002, 8250.0)
            except Exception:  # noqa: BLE001 - the mass is an addition
                pass

            out.append({
                "stage": i + 1,
                "ignition_ambient_pa": pa,
                "expansion_ratio_used": used,
                "expansion_ratio_optimum": None if unbounded else best_eps,
                "optimum_is_unbounded": unbounded,
                "bell_mass_used_kg": bell_used,
                "bell_mass_optimum_kg": bell_optimum,
                "thrust_shortfall_pct": (100.0 * (best_thrust - got)
                                         / best_thrust if best_thrust > 0
                                         else 0.0),
            })
        return out or None
    except Exception:  # noqa: BLE001 - a caveat is not a gate
        return None


def eps_ladder_value(stage_index: int) -> float:
    """The expansion ratio build_stack_n gives a stage at this position."""
    ladder = [12.0, 30.0, 60.0, 80.0]
    return ladder[min(int(stage_index), len(ladder) - 1)]
