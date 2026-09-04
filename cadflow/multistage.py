"""Multi-stage trajectory integration.

The single-stage path cannot represent high-energy missions: everything the
vehicle carries to burnout it carries the whole way, so the mass ratio needed
grows exponentially and the structure eventually cannot be built. Staging drops
spent structure, which is why real vehicles reaching orbit are staged.

Concretely, the single-stage solver in solve_mission_corpus.py runs out at a few
hundred kilometres of apogee -- its 1600 km specifications fail -- because the
mass ratio required exceeds what a fixed structural coefficient allows.

Same physics as generate_propulsion_trajectory_corpus.integrate_trajectory:
gravity turn over an exponential atmosphere, RK4, drag and mass depletion.
The difference is that thrust and mass come from whichever stage is live, and
the spent stage's structure leaves the vehicle at separation.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from generate_propulsion_trajectory_corpus import (
    G0, R_EARTH, ambient_temperature_k, atmosphere, nozzle_performance,
)

MU_EARTH = 3.986004418e14


@dataclass
class Stage:
    prop_mass_kg: float
    struct_mass_kg: float
    throat_area_m2: float
    chamber_pressure_pa: float
    expansion_ratio: float
    gamma: float
    chamber_temp: float
    mol_mass: float
    #: Ambient pressure this stage's throat was sized against, Pa.
    #:
    #: Carried on the stage rather than reconstructed downstream so the nozzle
    #: check compares against what the planner actually did. The check hardcoded
    #: sea level for one revision, which was true then and stopped being true
    #: the moment the planner was fixed -- and it went on reporting a 27% error
    #: against a defect that had been repaired.
    sized_at_ambient_pa: float = 101325.0


try:  # aeroheating is an addition, not a gate on flying a trajectory
    from cadflow.thermal import skin_temperature as _skin_temperature
except Exception:  # noqa: BLE001
    _skin_temperature = None


def integrate_stack(
    stages: list[Stage],
    payload_kg: float,
    *,
    cd: float | callable,
    ref_area_m2: float,
    ref_length_m: float = 4.0,
    pitchover_time: float = 8.0,
    pitchover_angle: float = math.radians(3.0),
    dt: float = 0.2,
    t_max: float = 4000.0,
    coast_between_stages_s: float = 2.0,
    history: bool = False,
    track_skin: bool = True,
) -> dict:
    """Fly a stack. Spent structure is jettisoned at each separation.

    ``track_skin`` computes the radiation-equilibrium skin temperature at every
    step. On by default; the propellant search turns it off, because it flies
    thousands of trajectories to bisect for apogee and reads nothing but the
    apogee off almost all of them. That solve was 38% of the design loop's
    runtime, spent on a temperature nobody looked at.

    ``history`` records the flight condition at every step under the
    ``"history"`` key. Off by default: the propellant search integrates
    thousands of trajectories and none of them needs it.

    Every quantity this returns is a peak -- max q, max Mach, peak skin
    temperature -- so a question about a *profile* had nowhere to look. Fin
    flutter is the case that needed it: the margin goes as sqrt(G / 2q), and
    with G taken at room temperature the critical point is exactly max-Q. The
    fin does not stay at room temperature, and peak heating happens 20 km
    higher than max-Q, so deciding whether max-Q is still the worst point
    means comparing two points on a trajectory rather than reading one number
    off it.
    """
    # Mass above stage i is payload plus every stage on top of it.
    above = [payload_kg]
    for s in reversed(stages[:-1] if len(stages) > 1 else []):
        above.append(above[-1] + s.prop_mass_kg + s.struct_mass_kg)
    above = list(reversed(above)) if len(stages) > 1 else [payload_kg]
    while len(above) < len(stages):
        above.append(payload_kg)

    total = payload_kg + sum(s.prop_mass_kg + s.struct_mass_kg for s in stages)

    idx = 0
    stage = stages[0]
    prop_left = stage.prop_mass_kg
    m = total
    v, fpa, h, x = 1e-3, math.pi / 2.0, 0.0, 0.0
    t = 0.0
    max_q = 0.0
    max_q_alt = 0.0
    max_q_v = 0.0
    # Peak Mach and how long the vehicle spends transonic.
    #
    # The integrator has the speed of sound at every step and threw it away, so
    # nothing downstream could ask what Mach this vehicle reaches -- while the
    # trajectory flies a single constant drag coefficient the whole way up.
    # Real body Cd rises by a factor of two to three between Mach 0.8 and 1.2,
    # so the dwell in that band is the measure of how much a constant Cd is
    # costing, and it was not recorded.
    max_mach = 0.0
    transonic_s = 0.0
    # Peak axial acceleration per stage, not one global figure. The global peak
    # happens at final burnout when the vehicle is lightest, by which point the
    # lower stages have separated -- sizing stage 1 for it would be sizing it
    # for a load it never sees.
    max_axial = 0.0
    max_axial_by_stage = [0.0] * len(stages)
    # The altitude and ambient pressure each stage is actually lit at.
    #
    # The integrator has always known these and thrown them away, which is how
    # every stage came to have its throat sized against sea-level ambient: the
    # planner had no other pressure available to size at. An upper stage that
    # ignites at 40 km is a vacuum engine, and sizing it at 101 kPa makes it
    # separated by assumption -- which truncates its expansion ratio to the same
    # effective value as every other upper stage, erasing the ladder the planner
    # chose on purpose.
    ignition_altitude_m = [float("nan")] * len(stages)
    ignition_ambient_pa = [float("nan")] * len(stages)
    liftoff_thrust = 0.0
    # Peak skin temperature on the way up. The structural analysis uses
    # room-temperature allowables, and the skin does not stay at room
    # temperature -- so this is the number that says whether that assumption
    # holds. max_skin_temp_K was a conditioning slot with nothing behind it.
    max_skin_temp = 0.0
    skin_temp_alt = 0.0
    # None rather than 0.0: below 50 m/s or in vacuum the skin model does not
    # apply, and a zero would read as a cryogenic fin rather than no answer.
    max_q_skin_temp = None
    max_axial_skin_temp = None
    max_axial_alt = 0.0
    sep_times: list[float] = []
    coasting_until = -1.0
    pitched = False
    _hist: list[dict] = []

    while t < t_max:
        # Reset per step: carrying the previous step's value forward would
        # report a hot fin coasting through vacuum.
        _skin_now = None
        # One atmosphere lookup per step, not three.
        #
        # This called atmosphere(h) here, again for the drag Mach number, and
        # again for the recorded speed of sound -- same altitude, same answer,
        # three barometric layer solves. Roughly seven million calls per
        # design, two thirds of them redundant.
        rho, p_amb, _a_snd = atmosphere(h)
        # Radius at this altitude, computed once and reused by the gravity
        # term and the flight-path rate below. Both read the same h; the
        # downrange term further down reads the *updated* h and recomputes.
        #
        # Written as a conditional rather than max(h, 0.0) because this is one
        # of about eight clamps per trajectory step and the integrator runs
        # roughly 28 million of them per design -- max() is a call, this is an
        # inline compare. The argument order is not cosmetic: max(h, 0.0)
        # returns NaN for NaN h, so a diverged trajectory stays visibly
        # diverged, and `0.0 if 0.0 > h else h` preserves exactly that.
        # `h if h > 0.0 else 0.0` would quietly turn it into a valid altitude.
        _r = R_EARTH + (0.0 if 0.0 > h else h)
        g = G0 * (R_EARTH / _r) ** 2

        burning = prop_left > 1e-9 and idx < len(stages) and t >= coasting_until
        if burning:
            perf = nozzle_performance(
                chamber_pressure=stage.chamber_pressure_pa,
                chamber_temp=stage.chamber_temp,
                expansion_ratio=stage.expansion_ratio,
                throat_area=stage.throat_area_m2,
                gamma=stage.gamma, mol_mass=stage.mol_mass,
                ambient_pressure=p_amb)
            thrust, mdot = perf["thrust"], perf["mdot"]
        else:
            thrust, mdot = 0.0, 0.0

        v_safe = 1e-3 if 1e-3 > v else v
        # cd may be a number or a function of Mach.
        #
        # Linear slender-body theory gives a Mach-independent wave drag area,
        # which is why a constant was defensible supersonically -- but it is
        # exactly the theory that does not cover the transonic rise, where real
        # body Cd climbs by a factor of two to three. Accepting a callable lets
        # that be measured rather than argued about, without changing what the
        # default does.
        if callable(cd):
            _a_for_cd = _a_snd
            cd_now = float(cd(v_safe / _a_for_cd if _a_for_cd > 0 else 0.0))
        else:
            cd_now = float(cd)
        drag = 0.5 * rho * v_safe * v_safe * cd_now * ref_area_m2
        # Record the condition at max-Q, not only its magnitude.
        #
        # Dynamic pressure alone cannot answer an aeroelastic question: fin
        # flutter speed depends on the ambient pressure and the speed of sound
        # where the vehicle is, so 88 kPa at 8 km and 88 kPa at 20 km are
        # different problems. max_skin_temp already kept its altitude for the
        # same reason; max_q did not, and nothing downstream could ask where it
        # happened.
        _q = 0.5 * rho * v_safe * v_safe
        _is_new_max_q = _q > max_q
        if _is_new_max_q:
            max_q, max_q_alt, max_q_v = _q, h, v_safe


        if _a_snd > 0.0:
            _mach = v_safe / _a_snd
            if _mach > max_mach:
                max_mach = _mach
            if 0.8 <= _mach <= 1.2:
                transonic_s += dt

        if (track_skin and _skin_temperature is not None
                and rho > 1e-6 and v > 50.0):
            # atmosphere() returns the speed of sound as its third value, not
            # the temperature. This unpacked it as t_amb and handed it to a
            # model whose first argument is ambient temperature in Kelvin, so
            # every skin temperature this project has computed used ~300 where
            # ~224 belonged and came out 45 to 70 K hot across the envelope.
            #
            # Both are a few hundred in SI, which is exactly why it survived:
            # the number always looked reasonable. It fed the thermal gate,
            # the TPS trade and skin material selection, so the designs were
            # conservative rather than unsafe -- but they were buying refractory
            # alloys for heat that was not there.
            t_amb = ambient_temperature_k(h)
            skin = _skin_temperature(t_amb, rho, v, ref_length_m)["skin_temp_k"]
            if skin > max_skin_temp:
                max_skin_temp, skin_temp_alt = skin, h
            _skin_now = skin
            if _is_new_max_q:
                # The fin temperature where the flutter check evaluates.
                #
                # max_skin_temp is the peak, and it happens ~20 km above
                # max-Q: 1010 K at 28.5 km against 596 K at 9.8 km on the
                # 1000 kg vehicle. A flutter check handed the peak would be
                # judging the wrong point, and one handed nothing used the
                # room-temperature modulus for a fin already 300 K above it.
                max_q_skin_temp = skin

        if not pitched and t >= pitchover_time:
            fpa = math.pi / 2.0 - pitchover_angle
            pitched = True

        # Peak axial acceleration is what sizes the structure: every stage
        # below a given station has to react it. The integrator had this number
        # in hand at every step and threw it away, so component sizing assumed a
        # flat 4.5 g instead of using the trajectory's own answer.
        if thrust > 0.0 and liftoff_thrust == 0.0:
            liftoff_thrust = thrust
        axial_g = (thrust - drag) / m / G0
        if axial_g > max_axial:
            max_axial = axial_g
            # Skin temperature where the compressive load peaks.
            #
            # Buckling allowable goes as E, and peak axial g happens at
            # burnout -- high, fast and hot, not at liftoff. Sizing the skin
            # against its room-temperature modulus there is the same defect
            # the flutter check had, in a check that decides wall thickness.
            max_axial_skin_temp = _skin_now
            max_axial_alt = h
        if history:
            # Appended after axial_g so the row carries this step's load.
            # skin_temp_k stays None below 50 m/s or in vacuum, where the model
            # does not apply -- writing the ambient temperature there would
            # read as a cold skin rather than an absent answer.
            _hist.append({
                "t_s": t, "altitude_m": h, "velocity_ms": v_safe,
                "density_kg_m3": rho, "pressure_pa": p_amb,
                "mach": (v_safe / _a_snd) if _a_snd > 0.0 else 0.0,
                "q_pa": _q, "skin_temp_k": _skin_now,
                "ambient_temp_k": ambient_temperature_k(h),
                "mass_kg": m, "stage_index": idx, "axial_g": axial_g,
            })

        if burning and idx < len(max_axial_by_stage):
            max_axial_by_stage[idx] = max(max_axial_by_stage[idx], axial_g)
            # First step this stage burns on is its ignition condition.
            if ignition_altitude_m[idx] != ignition_altitude_m[idx]:  # NaN
                ignition_altitude_m[idx] = h
                ignition_ambient_pa[idx] = p_amb

        dv = thrust / m - g * math.sin(fpa) - drag / m
        dfpa = -(g / v_safe - v_safe / _r) * math.cos(fpa)

        v += dv * dt
        fpa += dfpa * dt
        h += v * math.sin(fpa) * dt
        # h moved on the line above, so this radius is not _r.
        x += (v * math.cos(fpa) * R_EARTH
              / (R_EARTH + (0.0 if 0.0 > h else h)) * dt)
        burned = mdot * dt
        m -= burned
        prop_left -= burned
        t += dt

        # separation: drop the spent stage's structure and light the next
        if prop_left <= 1e-9 and idx < len(stages) - 1:
            m -= stage.struct_mass_kg
            sep_times.append(t)
            idx += 1
            stage = stages[idx]
            prop_left = stage.prop_mass_kg
            coasting_until = t + coast_between_stages_s

        if h < 0.0 and t > 1.0:
            break
        if idx >= len(stages) - 1 and prop_left <= 1e-9 and v * math.sin(fpa) < 0.0:
            break
        # Once the stack is out of propellant and above the sensible
        # atmosphere, the rest of the arc is a two-body conic and the analytic
        # apogee below is exact -- integrating further only accumulates step
        # error. Stopping here also removes the dependence on t_max: high-energy
        # flights used to run into the 4000 s limit and get extrapolated from
        # whatever mid-flight state they happened to be in, which made apogee
        # jump discontinuously (25,094 km at 1100 kg of propellant, escape at
        # 1200 kg) and left targets in between unreachable.
        if idx >= len(stages) - 1 and prop_left <= 1e-9 and h > 200_000.0:
            break

    # Ballistic apogee from the state at cutoff, so an arc still climbing when
    # integration stops is not truncated.
    #
    # This used h + v_vertical^2 / 2g, which assumes constant gravity and only
    # counts the vertical component. Both fail high up: g falls as 1/r^2, and
    # the horizontal component carries angular momentum that raises the apogee.
    # It under-reported badly enough that near-escape missions looked
    # unreachable.
    #
    # Conserve energy and angular momentum instead:
    #   eps = v^2/2 - mu/r,   L = r v cos(fpa)
    #   r_apo = (-mu + sqrt(mu^2 + 2 eps L^2)) / (2 eps)      for eps < 0
    r = R_EARTH + max(h, 0.0)
    eps = v * v / 2.0 - MU_EARTH / r
    if eps >= 0.0:
        apogee_m = float("inf")           # escape trajectory
    else:
        L = r * v * math.cos(fpa)
        disc = MU_EARTH * MU_EARTH + 2.0 * eps * L * L
        # Apsides are the roots of 2 eps r^2 + 2 mu r - L^2 = 0. For a bound
        # orbit eps < 0, so the denominator is negative and the +sqrt root is
        # PERIGEE while the -sqrt root is APOGEE. Taking +sqrt reported the
        # perigee: apogee appeared pinned just above the current altitude and
        # then jumped straight to escape, leaving every target in between
        # unreachable. At r=6571 km and v=10.2 km/s the two roots are 6,571 km
        # and 39,561 km -- the difference between "200 km" and "33,190 km".
        r_apo = (-MU_EARTH - math.sqrt(max(0.0, disc))) / (2.0 * eps)
        apogee_m = max(h, r_apo - R_EARTH)
    return {
        "apogee_m": apogee_m,
        "downrange_m": x,
        "max_q_pa": max_q,
        "max_q_altitude_m": max_q_alt,
        "max_q_velocity_ms": max_q_v,
        "max_mach": max_mach,
        "transonic_dwell_s": transonic_s,
        "burnout_s": t,
        "v_final": v,
        "separations": sep_times,
        "final_mass_kg": m,
        "max_axial_g": max_axial,
        "max_axial_g_by_stage": max_axial_by_stage,
        "ignition_altitude_m": ignition_altitude_m,
        "ignition_ambient_pa": ignition_ambient_pa,
        "liftoff_thrust_n": liftoff_thrust,
        "max_skin_temp_k": max_skin_temp,
        "max_skin_temp_altitude_m": skin_temp_alt,
        "max_q_skin_temp_k": max_q_skin_temp,
        "max_axial_skin_temp_k": max_axial_skin_temp,
        "max_axial_altitude_m": max_axial_alt,
        "history": _hist,
    }
