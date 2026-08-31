"""Chamber and nozzle heat transfer, and whether the engine can be cooled.

Thermal was missing entirely. Three conditioning slots existed for it --
throat heat flux, wall temperature, skin temperature -- and nothing populated
any of them, so the model had no way to learn that a chamber which cannot be
cooled is not a design regardless of how good its performance looks.

The throat is the worst place on the engine. The gas is at its densest while
still nearly at chamber temperature, and the area is at its smallest, so the
heat flux there exceeds anything else on the vehicle by an order of magnitude.
An engine is very often limited by that number rather than by structures or
performance.

What is computed rather than assumed
------------------------------------
Gas properties come from the equilibrium solution -- real viscosity, thermal
conductivity and heat capacity of the actual product mixture, giving a Prandtl
number of 0.61 for LOX/CH4 rather than a textbook 0.7 assumed for air. Reynolds
number follows from the mass flux the nozzle is actually passing.

The convective correlation, Nu = 0.026 Re^0.8 Pr^0.4, is the one empirical piece.
It is the standard turbulent form -- Dittus-Boelter uses 0.023, Bartz 0.026 for
rocket throats -- and the exponents are what make the scalings checkable: heat
flux must go as chamber pressure to the 0.8 and inversely as throat diameter to
the 0.2, and those are asserted rather than taken on trust.

The cooling check needs no correlation at all. Whether the fuel flow can absorb
the heat load without boiling is an energy balance, and energy balances are
exact.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

#: Recovery factor exponent for a turbulent boundary layer. The wall does not
#: see the full stagnation temperature: some of the kinetic energy is carried
#: away rather than recovered, and for turbulent flow the recovered fraction is
#: Pr^(1/3).
_RECOVERY_EXPONENT = 1.0 / 3.0

#: Turbulent convection constant. Dittus-Boelter is 0.023 for pipe flow; Bartz
#: uses 0.026 for rocket throats, where the strong acceleration thins the
#: boundary layer.
NUSSELT_COEFF = 0.026

#: Coolant properties for regenerative cooling, per fuel: specific heat
#: J/(kg K) and the temperature it must stay below in the jacket.
#:
#: The four limits do not mean the same thing, and a reader whose design just
#: failed on one of them needs to know which kind it was.
#:
#: RP1, CH4 and MMH are fluid chemistry. Kerosene cokes -- it cracks and lays
#: carbon on the channel wall, which insulates it and runs it hotter until it
#: burns through -- and 700 K is roughly where that starts. Methane cokes at a
#: lower temperature and MMH decomposes. Those are properties of the
#: propellant, and exceeding them is a real burn-through.
#:
#: Hydrogen is not. It does not coke and does not decompose at any temperature
#: a jacket reaches, so 500 K is not a property of the fluid: it stands in for
#: the wall, where hydrogen embrittlement and the material's own service
#: temperature bound the design. That makes it the softest of the four and the
#: one most worth questioning when it is what fails a vehicle -- a 50 kg to
#: 400 km LOX/LH2 stage comes out 17 K past it, on a limit that describes the
#: channel rather than what is flowing through it.
COOLANTS = {
    "rp1": {"cp": 2100.0, "max_temp_k": 700.0, "limit": "coking"},
    "lh2": {"cp": 14300.0, "max_temp_k": 500.0, "limit": "wall"},
    "ch4": {"cp": 3500.0, "max_temp_k": 600.0, "limit": "coking"},
    "mmh": {"cp": 2900.0, "max_temp_k": 550.0, "limit": "decomposition"},
}


@dataclass(frozen=True)
class ThroatHeatLoad:
    """Heat transfer at the nozzle throat, the hottest place on the engine."""
    throat_diameter_m: float
    gas_temp_k: float
    recovery_temp_k: float
    wall_temp_k: float
    prandtl: float
    reynolds: float
    h_gas_w_m2k: float
    heat_flux_w_m2: float

    @property
    def heat_flux_mw_m2(self) -> float:
        return self.heat_flux_w_m2 / 1e6


def gas_transport(chamber_state) -> dict:
    """Viscosity, conductivity, heat capacity and Prandtl of the products.

    The equilibrium phase is built without a transport model, because the
    propellant species added to it carry no transport data. The products,
    though, are all ordinary GRI-Mech species, so the converged state is copied
    into a transport-capable phase to be interrogated.
    """
    import cantera as ct

    from cadflow.combustion import _EQ_CACHE, _equilibrium_solution

    if "transport" not in _EQ_CACHE:
        _EQ_CACHE["transport"] = ct.Solution("gri30_highT.yaml")
    tr = _EQ_CACHE["transport"]

    eq = _equilibrium_solution()
    fractions = {s: x for s, x in chamber_state.major_species.items()
                 if s in tr.species_names}
    if not fractions:
        raise ValueError("no transportable species in the product mixture")
    tr.TPX = chamber_state.chamber_temp_k, chamber_state.pressure_pa, fractions
    _ = eq
    return {
        "viscosity": float(tr.viscosity),
        "conductivity": float(tr.thermal_conductivity),
        "cp": float(tr.cp),
        "prandtl": float(tr.viscosity * tr.cp / tr.thermal_conductivity),
        "density": float(tr.density),
    }


def throat_conditions(chamber_temp_k: float, chamber_pressure_pa: float,
                      gamma: float) -> tuple[float, float]:
    """Static temperature and pressure at a choked throat, from isentropic flow."""
    g = float(gamma)
    t = float(chamber_temp_k) / (1.0 + 0.5 * (g - 1.0))
    p = float(chamber_pressure_pa) * (2.0 / (g + 1.0)) ** (g / (g - 1.0))
    return t, p


def throat_heat_flux(chamber_state, throat_area_m2: float,
                     mass_flow_kg_s: float,
                     wall_temp_k: float = 800.0) -> ThroatHeatLoad:
    """Convective heat flux at the throat.

    Wall temperature is an input rather than a result: it is set by whatever
    cooling scheme is chosen, and the flux is what that scheme then has to
    carry. A regeneratively cooled copper throat runs near 800 K.
    """
    if throat_area_m2 <= 0.0 or mass_flow_kg_s <= 0.0:
        raise ValueError("throat area and mass flow must be positive")

    props = gas_transport(chamber_state)
    gamma = chamber_state.gamma
    t_throat, _p_throat = throat_conditions(
        chamber_state.chamber_temp_k, chamber_state.pressure_pa, gamma)

    diameter = math.sqrt(4.0 * float(throat_area_m2) / math.pi)
    mass_flux = float(mass_flow_kg_s) / float(throat_area_m2)
    reynolds = mass_flux * diameter / props["viscosity"]
    prandtl = props["prandtl"]

    nusselt = NUSSELT_COEFF * reynolds ** 0.8 * prandtl ** 0.4
    h_gas = nusselt * props["conductivity"] / diameter

    # adiabatic wall temperature at Mach 1 with a turbulent recovery factor
    recovery = prandtl ** _RECOVERY_EXPONENT
    t_aw = t_throat * (1.0 + recovery * 0.5 * (gamma - 1.0))

    flux = h_gas * max(0.0, t_aw - float(wall_temp_k))
    return ThroatHeatLoad(
        throat_diameter_m=diameter,
        gas_temp_k=t_throat,
        recovery_temp_k=t_aw,
        wall_temp_k=float(wall_temp_k),
        prandtl=prandtl,
        reynolds=reynolds,
        h_gas_w_m2k=h_gas,
        heat_flux_w_m2=flux,
    )


def chamber_heat_load(chamber_state, throat_area_m2: float,
                      mass_flow_kg_s: float, chamber_area_ratio: float = 3.0,
                      chamber_length_m: float | None = None,
                      wall_temp_k: float = 800.0) -> dict:
    """Total heat into the chamber and throat, watts.

    The throat flux is the peak; the chamber runs cooler because the gas is
    slower and the area larger. Integrating properly would need the full contour,
    so the chamber is treated as a cylinder at its own local flux and the throat
    region as a short section at the peak. That under-resolves the convergent
    section, and it is meant to size a cooling system rather than to qualify one.
    """
    throat = throat_heat_flux(chamber_state, throat_area_m2, mass_flow_kg_s,
                              wall_temp_k)
    a_chamber = float(chamber_area_ratio) * float(throat_area_m2)
    d_chamber = math.sqrt(4.0 * a_chamber / math.pi)
    length = float(chamber_length_m) if chamber_length_m else 3.0 * d_chamber

    # local flux scales with mass flux^0.8 and inversely with diameter^0.2
    scale = (float(chamber_area_ratio) ** -0.8) * (
        (d_chamber / throat.throat_diameter_m) ** -0.2)
    flux_chamber = throat.heat_flux_w_m2 * scale

    area_chamber = math.pi * d_chamber * length
    area_throat = math.pi * throat.throat_diameter_m * throat.throat_diameter_m

    q_chamber = flux_chamber * area_chamber
    q_throat = throat.heat_flux_w_m2 * area_throat
    return {
        "throat": throat,
        "chamber_flux_w_m2": flux_chamber,
        "chamber_area_m2": area_chamber,
        "throat_area_wetted_m2": area_throat,
        "q_chamber_w": q_chamber,
        "q_throat_w": q_throat,
        "q_total_w": q_chamber + q_throat,
    }


def regenerative_cooling(heat_load_w: float, fuel_flow_kg_s: float,
                         fuel: str, inlet_temp_k: float = 300.0) -> dict:
    """Can the fuel flow carry the heat load without exceeding its limit?

    Pure energy balance -- the heat has to go somewhere, and in a regenerative
    engine it goes into the fuel on its way to the injector. No correlation is
    involved and nothing is fitted: the coolant rises by Q / (mdot cp), and
    either that lands under its temperature limit or the engine needs a
    different cooling scheme.
    """
    if fuel not in COOLANTS:
        raise ValueError(f"no coolant data for {fuel!r}")
    if fuel_flow_kg_s <= 0.0:
        raise ValueError("fuel flow must be positive")

    props = COOLANTS[fuel]
    delta_t = float(heat_load_w) / (float(fuel_flow_kg_s) * props["cp"])
    outlet = float(inlet_temp_k) + delta_t
    return {
        "fuel": fuel,
        "delta_t_k": delta_t,
        "outlet_temp_k": outlet,
        "limit_temp_k": props["max_temp_k"],
        # What kind of limit it is, so a verdict can say whether exceeding it
        # is fluid chemistry or a property of the channel wall.
        "limit_kind": props.get("limit", "unspecified"),
        "margin_k": props["max_temp_k"] - outlet,
        "feasible": outlet <= props["max_temp_k"],
        "heat_load_w": float(heat_load_w),
    }


def exhaust_thermal_power(mass_flow_kg_s: float, chamber_state) -> float:
    """Thermal power carried by the exhaust, watts.

    The scale against which a heat load should be judged. A well-designed
    chamber rejects a small percentage of this to its walls -- if the number
    comes out at tens of percent, the heat transfer model is wrong rather than
    the engine being remarkable.
    """
    from cadflow.combustion import R_UNIVERSAL

    cp_molar = chamber_state.gamma / (chamber_state.gamma - 1.0) * R_UNIVERSAL
    cp_mass = cp_molar / chamber_state.molecular_mass
    return float(mass_flow_kg_s) * cp_mass * chamber_state.chamber_temp_k


# ---------------------------------------------------------------------------
# Aeroheating
# ---------------------------------------------------------------------------
#
# The airframe has its own thermal problem, and it was invisible: the structural
# analysis uses room-temperature aluminium allowables while the skin can run
# hundreds of degrees hotter than ambient on the way up. max_skin_temp_K was a
# conditioning slot with nothing behind it.

#: Stefan-Boltzmann constant, W/(m^2 K^4).
SIGMA_SB = 5.670374419e-8

#: Emissivity of an oxidised or painted metal skin. Bare polished aluminium is
#: far lower, around 0.05, and would run much hotter -- which is itself a design
#: decision rather than a property of the vehicle.
SKIN_EMISSIVITY = 0.8

#: Sutherland's law constants for air.
_MU_REF, _T_REF_SUTH, _S_SUTH = 1.716e-5, 273.15, 110.4

#: Air properties taken as constant across the flight envelope. Prandtl varies
#: only between about 0.68 and 0.70 over the range that matters.
AIR_PRANDTL = 0.70
AIR_GAMMA = 1.4
AIR_CP = 1005.0


def sutherland_viscosity(temp_k: float) -> float:
    """Dynamic viscosity of air, Pa s.

    Checked against Cantera's transport data over the flight range: within 1%
    below 600 K, drifting to -8% by 2000 K, which is Sutherland's known
    high-temperature behaviour. Viscosity enters the heat transfer as Re^0.8, so
    8% there is about 1.6% in the answer, and the alternative is a Cantera call
    at every timestep of every trajectory.
    """
    t = max(1.0, float(temp_k))
    return _MU_REF * (t / _T_REF_SUTH) ** 1.5 * (_T_REF_SUTH + _S_SUTH) / (t + _S_SUTH)


def recovery_temperature(ambient_temp_k: float, mach: float,
                         prandtl: float = AIR_PRANDTL,
                         gamma: float = AIR_GAMMA) -> float:
    """Temperature the skin would reach with no heat loss at all.

    Exact given the Mach number: a turbulent boundary layer recovers Pr^(1/3) of
    the kinetic energy rather than all of it. This is a hard ceiling on skin
    temperature -- nothing the vehicle does can exceed it.
    """
    r = float(prandtl) ** (1.0 / 3.0)
    return float(ambient_temp_k) * (1.0 + r * 0.5 * (gamma - 1.0) * float(mach) ** 2)


def skin_temperature(ambient_temp_k: float, ambient_density: float,
                     velocity_m_s: float, length_m: float,
                     emissivity: float = SKIN_EMISSIVITY) -> dict:
    """Radiation-equilibrium skin temperature.

    The skin heats convectively and cools by radiating to space, and settles
    where the two balance: h (T_recovery - T_wall) = eps sigma T_wall^4. Solved
    by bisection, which is safe because the left side falls monotonically with
    wall temperature and the right side rises.

    Conduction into the structure and radiation from the atmosphere are both
    neglected, which makes this an upper bound on the steady temperature at that
    condition -- and the vehicle is often not there long enough to reach it.
    """
    rho = max(0.0, float(ambient_density))
    v = max(0.0, float(velocity_m_s))
    t_inf = max(1.0, float(ambient_temp_k))
    if rho <= 0.0 or v <= 0.0:
        return {"skin_temp_k": t_inf, "recovery_temp_k": t_inf,
                "h_w_m2k": 0.0, "mach": 0.0, "flux_w_m2": 0.0}

    sound = math.sqrt(AIR_GAMMA * 287.05 * t_inf)
    mach = v / sound
    t_rec = recovery_temperature(t_inf, mach)

    mu = sutherland_viscosity(t_inf)
    reynolds = rho * v * max(0.01, float(length_m)) / mu
    # turbulent flat plate, averaged over the length
    nusselt = 0.0296 * reynolds ** 0.8 * AIR_PRANDTL ** (1.0 / 3.0)
    conductivity = mu * AIR_CP / AIR_PRANDTL
    h = nusselt * conductivity / max(0.01, float(length_m))

    eps = max(1e-6, float(emissivity))
    lo, hi = t_inf, t_rec
    # Stop when the bracket is narrower than the answer is meaningful.
    #
    # This ran a fixed 80 bisections. The bracket starts at most a few thousand
    # kelvin wide and halves each time, so 80 steps resolve it to about 1e-21 K
    # -- on a temperature nobody reports past the degree, from a
    # radiation-equilibrium model whose own docstring calls it an upper bound.
    #
    # It is called about 2.4 million times per design, once per trajectory step
    # per candidate, and was 38% of the whole design loop's runtime. A 1e-9 K
    # tolerance reaches the same answer to well past printed precision and
    # typically takes half the iterations; the 80 remains as a backstop so the
    # loop is still bounded if the bracket is ever handed something strange.
    for _ in range(80):
        if hi - lo < 1e-9:
            break
        mid = 0.5 * (lo + hi)
        if h * (t_rec - mid) > eps * SIGMA_SB * mid ** 4:
            lo = mid
        else:
            hi = mid
    wall = 0.5 * (lo + hi)
    return {"skin_temp_k": wall, "recovery_temp_k": t_rec, "h_w_m2k": h,
            "mach": mach, "flux_w_m2": h * (t_rec - wall)}


# --- thermal protection -----------------------------------------------------

#: Loaded lazily from the NASA TPSX harvest. Each entry carries the density and
#: conductivity a thickness calculation needs, plus the temperature the material
#: is rated to -- distinguishing multiple-use from single-use, because a tile
#: good for 1,590 K every flight and an ablator good for 1,760 K once are
#: different engineering decisions and the catalogue should not blur them.
_TPS_CACHE: list | None = None


def tps_catalogue(path=None) -> list[dict]:
    """TPS materials with the properties a sizing calculation requires.

    Records missing density or conductivity are dropped rather than defaulted:
    a thickness computed from an assumed conductivity is a number with no
    provenance, and this project has already paid for one of those.
    """
    global _TPS_CACHE
    if _TPS_CACHE is not None and path is None:
        return _TPS_CACHE

    import json
    from pathlib import Path as _Path

    src = _Path(path) if path else (
        _Path(__file__).resolve().parents[1] / "data/materials/tpsx_materials.json")
    if not src.exists():
        return []

    out = []
    for rec in json.loads(src.read_text()):
        props = rec.get("properties") or {}
        rho = props.get("Density")
        if not rho or rho.get("unit") != "kg/m^3":
            continue
        cond = None
        for key, entry in props.items():
            if key.lower().startswith("thermal conductivity") and \
                    entry.get("unit", "").replace(" ", "") in ("W/m-K", "W/mK"):
                cond = entry if cond is None else (
                    cond if cond["value"] <= entry["value"] else entry)
        if cond is None:
            continue
        multi = single = None
        for key, entry in props.items():
            low = key.lower()
            if entry.get("unit", "").upper() != "K":
                continue
            if low.startswith("multiple use"):
                multi = entry["value"]
            elif low.startswith("single use"):
                single = entry["value"]
        if multi is None and single is None:
            continue
        out.append({
            "name": rec.get("name", "?"),
            "density_kg_m3": float(rho["value"]),
            "conductivity_w_mk": float(cond["value"]),
            "multiple_use_temp_k": multi,
            "single_use_temp_k": single,
            "specific_heat_j_kgk": (props.get("Specific Heat") or {}).get("value"),
            "emissivity": (props.get("Emissivity") or {}).get("value"),
            "tpsx_id": rec.get("tpsx_id"),
        })
    if path is None:
        _TPS_CACHE = out
    return out


def size_tps(surface_temp_k: float, heating_duration_s: float,
             backface_limit_k: float, *, reusable: bool = True,
             max_thickness_m: float = 0.20, margin: float = 3.0,
             catalogue=None) -> dict | None:
    """Lightest TPS that keeps the structure cool for the duration of heating.

    Sized by thermal penetration depth, not by a steady-state gradient. The
    first version of this used

        t = k (T_surface - T_backface) / q_aeroheating

    and asked for 0.7 mm of blanket under a 1,400 K surface -- against real
    Shuttle tiles at 50 to 90 mm. The error is that at radiation equilibrium
    the surface re-radiates nearly all of the incident flux and almost none of
    it conducts, so feeding the convective flux into a conduction equation
    massively overstates the heat crossing the layer.

    TPS is a transient problem. Heat diffuses a distance of order

        delta = sqrt(alpha * tau),    alpha = k / (rho * cp)

    in time tau, so a layer several diffusion depths thick still has a cold
    backface when heating stops. Three depths is the usual engineering rule and
    it reproduces flight hardware: LI-900 (k 0.048, rho 144, cp 628) over a
    1,000 s reentry gives alpha 5.3e-7 m^2/s, delta 23 mm, 3 delta = 69 mm --
    which is where the Shuttle tiles actually sat.

    Returns None when nothing catalogued survives the surface temperature. That
    is a real answer: the fix is then a different trajectory, not a thicker
    blanket.
    """
    import math as _math

    materials = catalogue if catalogue is not None else tps_catalogue()
    if not materials or heating_duration_s <= 0.0:
        return None

    t_surf = float(surface_temp_k)
    tau = float(heating_duration_s)
    if float(backface_limit_k) >= t_surf:
        return {"required": False, "reason": "structure already survives this"}

    best = None
    for mat in materials:
        limit = mat["multiple_use_temp_k"] if reusable else (
            mat["single_use_temp_k"] or mat["multiple_use_temp_k"])
        if limit is None or limit < t_surf:
            continue
        cp = mat.get("specific_heat_j_kgk")
        if not cp or cp <= 0.0:
            continue
        alpha = mat["conductivity_w_mk"] / (mat["density_kg_m3"] * cp)
        thickness = margin * _math.sqrt(alpha * tau)
        if thickness <= 0.0 or thickness > max_thickness_m:
            continue
        areal = thickness * mat["density_kg_m3"]
        if best is None or areal < best["areal_mass_kg_m2"]:
            best = {
                "required": True,
                "material": mat["name"],
                "thickness_m": thickness,
                "areal_mass_kg_m2": areal,
                "diffusivity_m2_s": alpha,
                "rated_temp_k": limit,
                "surface_temp_k": t_surf,
                "heating_duration_s": tau,
                "reusable": bool(reusable),
                "tpsx_id": mat.get("tpsx_id"),
            }
    return best


# --- transient skin temperature ---------------------------------------------
#: Above this Biot number the skin has a real temperature gradient through its
#: thickness and a single lumped temperature stops describing it. 0.1 is the
#: standard engineering threshold.
LUMPED_BIOT_LIMIT = 0.1


def transient_skin_temperature(history: list[dict], *,
                               areal_capacity_j_m2k: float,
                               length_m: float,
                               thickness_m: float | None = None,
                               conductivity_w_mk: float | None = None,
                               emissivity: float = SKIN_EMISSIVITY,
                               initial_temp_k: float = 288.15) -> dict | None:
    """Integrate the skin temperature the vehicle actually reaches.

    ``skin_temperature`` returns the radiation-equilibrium wall temperature:
    where convective heating and radiative cooling balance if the vehicle sat
    at that condition forever. Its own docstring says so, and says the vehicle
    is often not there long enough -- but every consumer in this program read
    it as the temperature of the skin.

    It is not close. On the 1000 kg vehicle the equilibrium peak is 1010 K at
    28.5 km, where the skin's thermal time constant is 174 s and the entire
    ascent to that point takes 37 s. Integrating the lumped-capacitance
    balance over the flown trajectory instead gives 569 K -- 44% lower. The
    program has been selecting refractory alloys and thermal blankets for heat
    that is not there, which is the same defect as the speed-of-sound units
    error and about twice the size.

    Solves ``C dT/dt = h (T_rec - T) - eps sigma (T^4 - T_amb^4)`` explicitly.
    That is stable here because the shortest time constant on these
    trajectories is about 21 s against a 0.2 s step, and the result reports
    ``stable`` so a caller with a coarser history is told rather than misled.

    Returns None if the history carries nothing to integrate.
    """
    steps = [s for s in history if s.get("t_s") is not None]
    if not steps or areal_capacity_j_m2k <= 0.0:
        return None

    eps = max(1e-6, float(emissivity))
    temp = float(initial_temp_k)
    # Temperature at each input step, so a caller judging a margin along the
    # trajectory can use the flown temperature instead of the equilibrium one.
    profile: list[float] = []
    peak = temp
    peak_alt = 0.0
    max_biot = 0.0
    min_tau = float("inf")
    max_step = 0.0
    prev_t = None

    for step in steps:
        now = float(step["t_s"])
        dt = 0.0 if prev_t is None else now - prev_t
        prev_t = now
        if dt < 0.0:
            continue
        t_amb = float(step.get("ambient_temp_k") or 0.0)
        if t_amb <= 0.0:
            continue
        cond = skin_temperature(t_amb, float(step.get("density_kg_m3") or 0.0),
                                float(step.get("velocity_ms") or 0.0),
                                length_m, emissivity=eps)
        h = float(cond["h_w_m2k"])
        t_rec = float(cond["recovery_temp_k"])
        if h > 0.0:
            min_tau = min(min_tau, areal_capacity_j_m2k / h)
            if thickness_m and conductivity_w_mk:
                max_biot = max(max_biot,
                               h * float(thickness_m) / float(conductivity_w_mk))
        net = (h * (t_rec - temp)
               - eps * SIGMA_SB * (temp ** 4 - t_amb ** 4))
        temp = max(1.0, temp + net * dt / areal_capacity_j_m2k)
        max_step = max(max_step, dt)
        profile.append(temp)
        if temp > peak:
            peak, peak_alt = temp, float(step.get("altitude_m") or 0.0)

    return {
        "profile_k": profile,
        "peak_temp_k": peak,
        "peak_altitude_m": peak_alt,
        "final_temp_k": temp,
        "min_time_constant_s": min_tau if min_tau < float("inf") else None,
        "max_biot": max_biot if max_biot > 0.0 else None,
        # Lumped capacitance needs a skin that is isothermal through its
        # thickness. A thick, low-conductivity wall is not, and the answer
        # would understate the surface temperature -- the unsafe direction.
        "lumped_valid": (max_biot <= LUMPED_BIOT_LIMIT) if max_biot else None,
        # Explicit Euler is stable while the step is well inside the shortest
        # time constant. Reported rather than assumed.
        "stable": (max_step < 0.5 * min_tau) if min_tau < float("inf") else None,
    }


def flown_skin_peak_k(plan_result, payload_kg: float, *,
                      skin_material_id: str,
                      thickness_m: float,
                      history: list[dict] | None = None) -> dict | None:
    """Peak skin temperature a planned vehicle actually reaches, in K.

    Wraps the re-fly so the packet and the design loop cannot end up
    integrating two different flights, which is how this codebase has acquired
    several of its defects. Pass ``history`` when the caller has already flown
    the vehicle; otherwise this flies it once.

    Returns None when the material has no specific heat on file or the model is
    outside its own validity -- never a fallback number. The temperature this
    returns decides whether a design gets a refractory alloy or a blanket, and
    a guessed thermal mass would set that silently.
    """
    from cadflow.space_materials import (MATERIALS_BY_ID,
                                         specific_heat_j_kgk)

    mat = MATERIALS_BY_ID.get(str(skin_material_id))
    if mat is None or thickness_m <= 0.0:
        return None
    cp = specific_heat_j_kgk(mat.category)
    if not cp:
        return None

    dia = max(0.10, (float(plan_result.gross_kg) / 1000.0) ** (1.0 / 3.0) * 0.55)
    length_m = max(1.0, 10.0 * dia)
    if history is None:
        import math as _math

        from cadflow.multistage import integrate_stack
        from cadflow.planner import (NOSE_FINENESS, NOSE_SHAPE,
                                     drag_coefficient)

        flown = integrate_stack(
            plan_result.stack, float(payload_kg),
            cd=drag_coefficient(NOSE_SHAPE, NOSE_FINENESS),
            ref_area_m2=_math.pi * (dia / 2) ** 2, ref_length_m=length_m,
            dt=0.2, pitchover_angle=_math.radians(3.0), history=True)
        history = flown.get("history") or []
    if not history:
        return None

    out = transient_skin_temperature(
        history,
        areal_capacity_j_m2k=float(mat.density_kg_m3) * float(thickness_m) * cp,
        length_m=length_m, thickness_m=float(thickness_m),
        conductivity_w_mk=float(mat.thermal_conductivity_w_mk or 0.0) or None)
    if out is None:
        return None
    # Outside the lumped-capacitance range the answer understates the surface,
    # which is the unsafe direction for a survival check. Refuse rather than
    # relax a gate on it.
    if out.get("lumped_valid") is False or out.get("stable") is False:
        return None
    return out
