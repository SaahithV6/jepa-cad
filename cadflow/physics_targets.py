"""Per-family conditioning targets for the TAO graph. Mostly synthetic.

Read this before treating anything here as a measurement. Each engineering
family declares the targets that matter for it and the range each one
plausibly occupies, so the JEPA model learns proper parameter windows -- nose
cone Cd, tank MEOP, nozzle expansion ratio -- instead of a single generic
stress value. But unless a caller supplies a measured value, the number in
each slot is produced by hashing the part fingerprint and interpolating
between that family's declared bounds. It is a deterministic synthetic
conditioning signal and it carries no physics.

That is a reasonable way to give a pretraining corpus over tens of thousands
of arbitrary CAD parts a value in every slot. It is not a solver result, and
the difference matters more than the naming here previously admitted: the
module is called physics_targets, the ranges are described as realistic, and
nothing recorded which values were solved and which were hashed.

The clearest case was flutter_margin. The fin family has declared it with
bounds 1.15 to 2.0 and one of the heaviest conditioning weights in the table
since long before anything could compute a flutter speed, so every
flutter_margin in the corpus was a hash of a fingerprint. cadflow.fin_flutter
now computes it properly, which is what prompted labelling the rest.

``physics_targets_for`` takes a ``measured`` mapping for quantities a caller
has actually solved, and every result carries a ``provenance`` map saying
which slots are measured and which are sampled. Nothing in the verification
path consumes this module -- no packet has ever reported a hash as a
measurement -- but the only thing preventing that was that the two halves were
never wired together, and this project has been caught by exactly that
before.

Values are deterministic per part fingerprint: the same part always gets the
same target set, which keeps the graph stable across rebuilds.
"""

from __future__ import annotations

import hashlib
import math
from typing import Any

# ---------------------------------------------------------------------------
# Family physics catalogs — realistic engineering windows.
# Each spec: (name, unit, lo, hi, log_scale)
# ---------------------------------------------------------------------------

FAMILY_PHYSICS: dict[str, dict[str, Any]] = {
    "nose_cone": {
        "solver": "openfoam",
        "sim_kind": "external_aero",
        "targets": [
            ("Cd", "-", 0.15, 0.55, False),
            ("fineness_ratio", "-", 3.0, 6.0, False),
            ("max_skin_temp_K", "K", 350.0, 700.0, False),
        ],
        "boundary_conditions": {
            "freestream_velocity_mps": (68.0, 340.0),   # Mach 0.2–1.0 at sea level
            "air_density_kgm3": 1.225,
            "kinematic_viscosity_m2s": 1.48e-5,
            "turbulence_model": "kOmegaSST",
            "reference_area_mode": "frontal",
        },
    },
    "fin": {
        "solver": "openfoam",
        "sim_kind": "external_aero",
        "targets": [
            ("CL_alpha_per_rad", "1/rad", 2.0, 6.5, False),
            ("max_root_stress_mpa", "MPa", 40.0, 250.0, False),
            ("flutter_margin", "-", 1.15, 2.0, False),
        ],
        "boundary_conditions": {
            "freestream_velocity_mps": (68.0, 272.0),
            "air_density_kgm3": 1.225,
            "kinematic_viscosity_m2s": 1.48e-5,
            "turbulence_model": "kOmegaSST",
            "angle_of_attack_deg": (0.0, 8.0),
        },
    },
    "fairing": {
        "solver": "openfoam",
        "sim_kind": "external_aero",
        "targets": [
            ("Cd", "-", 0.2, 0.6, False),
            ("max_dynamic_pressure_kpa", "kPa", 20.0, 60.0, False),
            ("acoustic_transmission_db", "dB", -12.0, -3.0, False),
        ],
        "boundary_conditions": {
            "freestream_velocity_mps": (200.0, 500.0),
            "air_density_kgm3": 0.7,   # ~5 km altitude, max-Q regime
            "kinematic_viscosity_m2s": 1.8e-5,
            "turbulence_model": "kOmegaSST",
        },
    },
    "combustion_chamber": {
        "solver": "fea",
        "sim_kind": "thermo_structural",
        "targets": [
            ("chamber_pressure_bar", "bar", 10.0, 100.0, True),
            ("wall_temp_max_K", "K", 600.0, 1200.0, False),
            ("hoop_stress_margin", "-", 1.25, 2.0, False),
            ("heat_flux_MWm2", "MW/m^2", 1.0, 20.0, True),
        ],
        "boundary_conditions": {
            "internal_pressure_mode": "chamber_pressure",
            "wall_material_default": "copper_alloy",
            "cooling": "regenerative_or_heatsink",
            "load_case": "proof_1p5x",
        },
    },
    "nozzle": {
        "solver": "openfoam",
        "sim_kind": "internal_flow",
        "targets": [
            ("expansion_ratio", "-", 4.0, 80.0, True),
            ("thrust_kN", "kN", 0.5, 50.0, True),
            ("isp_vac_s", "s", 250.0, 380.0, False),
            ("throat_heat_flux_MWm2", "MW/m^2", 5.0, 60.0, True),
        ],
        "boundary_conditions": {
            "inlet_total_pressure_bar": (10.0, 100.0),
            "inlet_total_temp_K": (2800.0, 3600.0),
            "gas_gamma": 1.2,
            "gas_R_JkgK": 340.0,
            "outlet": "supersonic_outflow",
        },
    },
    "injector": {
        "solver": "openfoam",
        "sim_kind": "internal_flow",
        "targets": [
            ("pressure_drop_bar", "bar", 3.0, 15.0, False),
            ("discharge_coefficient", "-", 0.6, 0.85, False),
            ("mixture_ratio", "-", 1.2, 3.0, False),
            ("mass_flow_kgps", "kg/s", 0.05, 5.0, True),
        ],
        "boundary_conditions": {
            "manifold_pressure_bar": (15.0, 120.0),
            "propellant_pair": "LOX/RP1_or_LOX_IPA",
            "cavitation_check": True,
        },
    },
    "tank": {
        "solver": "fea",
        "sim_kind": "pressure_vessel",
        "targets": [
            ("meop_bar", "bar", 20.0, 60.0, False),
            ("hoop_stress_margin", "-", 1.5, 2.5, False),
            ("mass_fraction", "-", 0.85, 0.95, False),
            ("proof_pressure_bar", "bar", 30.0, 90.0, False),
        ],
        "boundary_conditions": {
            "internal_pressure_mode": "meop",
            "load_case": "proof_1p5x_burst_2x",
            "boundary_fixture": "aft_ring",
        },
    },
    "valve": {
        "solver": "mbd",
        "sim_kind": "mechanism_flow",
        "targets": [
            ("cv_flow_coefficient", "-", 0.5, 25.0, True),
            ("actuation_time_ms", "ms", 20.0, 500.0, True),
            ("seat_leak_sccm", "sccm", 0.0, 10.0, False),
            ("rated_pressure_bar", "bar", 20.0, 400.0, True),
        ],
        "boundary_conditions": {
            "working_fluid": "LOX_GN2_or_RP1",
            "duty_cycle": "pulse_and_hold",
        },
    },
    "feed_system": {
        "solver": "openfoam",
        "sim_kind": "internal_flow",
        "targets": [
            ("pressure_drop_bar", "bar", 0.2, 5.0, True),
            ("flow_velocity_mps", "m/s", 2.0, 15.0, False),
            ("water_hammer_margin", "-", 1.5, 3.0, False),
        ],
        "boundary_conditions": {
            "inlet_pressure_bar": (5.0, 80.0),
            "working_fluid_density_kgm3": 1140.0,  # LOX
            "pipe_roughness_um": 3.2,
        },
    },
    "structure": {
        "solver": "fea",
        "sim_kind": "static_structural",
        "targets": [
            ("max_stress_mpa", "MPa", 50.0, 400.0, False),
            ("safety_factor", "-", 1.4, 3.0, False),
            ("first_mode_hz", "Hz", 25.0, 400.0, True),
            ("max_displacement_mm", "mm", 0.1, 5.0, True),
        ],
        "boundary_conditions": {
            "load_case": "axial_6g_lateral_2g",
            "boundary_fixture": "base_ring",
        },
    },
    "fastener": {
        "solver": "fea",
        "sim_kind": "static_structural",
        "targets": [
            ("preload_kN", "kN", 1.0, 60.0, True),
            ("max_shear_stress_mpa", "MPa", 100.0, 600.0, False),
            ("safety_factor", "-", 2.0, 4.0, False),
        ],
        "boundary_conditions": {
            "load_case": "tension_shear_combined",
        },
    },
    "mechanism": {
        "solver": "mbd",
        "sim_kind": "kinematic",
        "targets": [
            ("actuation_torque_nm", "N*m", 0.5, 50.0, True),
            ("deploy_time_s", "s", 0.1, 30.0, True),
            ("backlash_deg", "deg", 0.01, 1.0, True),
            ("cycle_life", "cycles", 1000.0, 100000.0, True),
        ],
        "boundary_conditions": {
            "gravity": "0g_and_1g_test",
            "friction_model": "coulomb_stribeck",
        },
    },
    "deployable": {
        "solver": "mbd",
        "sim_kind": "deployment",
        "targets": [
            ("deploy_time_s", "s", 1.0, 60.0, True),
            ("latch_force_n", "N", 5.0, 200.0, True),
            ("deployed_frequency_hz", "Hz", 0.5, 10.0, False),
            ("shock_load_g", "g", 5.0, 50.0, False),
        ],
        "boundary_conditions": {
            "gravity": "0g",
            "hinge_friction_nm": (0.01, 0.5),
        },
    },
    "antenna": {
        "solver": "fea",
        "sim_kind": "static_structural",
        "targets": [
            ("surface_rms_error_mm", "mm", 0.05, 1.0, True),
            ("first_mode_hz", "Hz", 10.0, 100.0, False),
            ("pointing_error_deg", "deg", 0.01, 0.5, True),
        ],
        "boundary_conditions": {
            "load_case": "thermal_gradient_orbit",
            "temp_range_K": (173.0, 373.0),
        },
    },
    "spacecraft_bus": {
        "solver": "fea",
        "sim_kind": "static_structural",
        "targets": [
            ("first_mode_hz", "Hz", 35.0, 120.0, False),
            ("max_stress_mpa", "MPa", 50.0, 300.0, False),
            ("mass_budget_kg", "kg", 1.0, 500.0, True),
        ],
        "boundary_conditions": {
            "load_case": "launch_quasi_static_6g",
            "boundary_fixture": "separation_ring",
        },
    },
    "generic": {
        "solver": "fea",
        "sim_kind": "static_structural",
        "targets": [
            ("max_stress_mpa", "MPa", 60.0, 300.0, False),
            ("safety_factor", "-", 1.5, 3.0, False),
        ],
        "boundary_conditions": {
            "load_case": "axial_6g",
        },
    },
}

# Alias mapping for families that exist in the graph but share physics
FAMILY_ALIASES = {
    "turbopump": "injector",
    "sensor": "structure",
    "cubesat": "spacecraft_bus",
    "assembly": "structure",
    "reference_shape": "generic",
    # OpenRocket / TPS hardware families → nearest physics window
    "body_tube": "structure",
    "transition": "fairing",
    "engine_mount": "structure",
    "tps_tile": "fairing",
    "blanket": "deployable",
    "solar_panel": "deployable",
    "ring_frame": "structure",
    "bulkhead": "structure",
    "strut": "structure",
}


def _unit_hash(fingerprint: str, salt: str) -> float:
    """Deterministic uniform [0,1) from part fingerprint + target name."""
    h = hashlib.sha256(f"{fingerprint}:{salt}".encode()).digest()
    return int.from_bytes(h[:8], "big") / 2**64


def _sample_target(fingerprint: str, name: str, lo: float, hi: float, log_scale: bool) -> float:
    u = _unit_hash(fingerprint, name)
    if log_scale and lo > 0:
        return round(math.exp(math.log(lo) + u * (math.log(hi) - math.log(lo))), 4)
    return round(lo + u * (hi - lo), 4)


def resolve_family(family: str | None) -> str:
    fam = (family or "generic").lower()
    fam = FAMILY_ALIASES.get(fam, fam)
    return fam if fam in FAMILY_PHYSICS else "generic"


def physics_targets_for(fingerprint: str, family: str | None,
                        measured: dict[str, float] | None = None) -> dict[str, Any]:
    """Conditioning targets for one part: measured where known, sampled where not.

    Read the sampling honestly before using anything this returns. A value that
    is not in ``measured`` did not come from a solver -- it comes from
    ``_sample_target``, which hashes the part fingerprint and interpolates
    between the family's declared bounds. It is a deterministic synthetic
    conditioning signal, chosen so a pretraining corpus over arbitrary CAD
    parts has a value in every slot, and it carries no physics whatsoever.

    That distinction was invisible. The module is named physics_targets, this
    function said it generated "realistic physics targets", and nothing
    recorded which values were solved and which were hashed. Nothing in the
    verification path consumes them today, so no packet has ever reported a
    hash as a measurement -- but the only thing preventing it was that nobody
    had wired the two together, which is exactly how this project's other
    defects happened.

    ``measured`` lets a caller that has actually computed a quantity supply it.
    The rocket path can compute several of these for real: max_dynamic_pressure
    from the flown trajectory, hoop_stress_margin from tank sizing,
    flutter_margin from cadflow.fin_flutter. Anything supplied is used as given
    and recorded in ``provenance`` so a consumer can tell the two apart rather
    than having to know.
    """
    fam = resolve_family(family)
    spec = FAMILY_PHYSICS[fam]
    supplied = {k: float(v) for k, v in (measured or {}).items()
                if v is not None}
    targets: dict[str, float] = {}
    units: dict[str, str] = {}
    provenance: dict[str, str] = {}
    for name, unit, lo, hi, log_scale in spec["targets"]:
        if name in supplied:
            targets[name] = supplied[name]
            provenance[name] = "measured"
        else:
            targets[name] = _sample_target(fingerprint, name, lo, hi, log_scale)
            provenance[name] = "sampled"
        units[name] = unit

    # Measurements of quantities this family does not declare are kept, not
    # dropped.
    #
    # The first version of this discarded them, reasoning that the conditioning
    # vector has a fixed layout. It does, but conditioning_values reads it by
    # canonical name, so an extra key costs nothing -- while dropping one
    # throws away a real solver result. associate_training_data has been
    # overlaying exactly these for a long time: a structural solve reports
    # mean_stress_mpa and max_displacement_mm whatever family the part was
    # filed under, and losing them to tidy the shape would be the worse error.
    for name, value in supplied.items():
        if name not in targets:
            targets[name] = value
            provenance[name] = "measured"

    # Materialize any ranged boundary conditions deterministically too
    bcs: dict[str, Any] = {}
    for key, value in spec["boundary_conditions"].items():
        if isinstance(value, tuple) and len(value) == 2 and all(isinstance(v, (int, float)) for v in value):
            bcs[key] = _sample_target(fingerprint, f"bc:{key}", float(value[0]), float(value[1]), False)
        else:
            bcs[key] = value

    return {
        "family": fam,
        "solver": spec["solver"],
        "sim_kind": spec["sim_kind"],
        "targets": targets,
        "units": units,
        # Which of the values above a solver produced and which are hashes.
        # Always present, so a consumer never has to infer it from whether the
        # caller happened to pass anything.
        "provenance": provenance,
        "boundary_conditions": bcs,
    }


# Canonical ordering of physics quantities for the conditioning vector.
# Missing values are 0. Scales normalize to roughly [0, 1].
CONDITIONING_QUANTITIES: tuple[tuple[str, float], ...] = (
    ("Cd", 1.0),
    ("CL_alpha_per_rad", 1.0 / 7.0),
    # 1/120 saturated 42% of the propulsion sweep (pc up to 200 bar).
    ("chamber_pressure_bar", 1.0 / 250.0),
    ("expansion_ratio", 1.0 / 100.0),
    # Widened from 1/60: that suited component-scale thrusters, but the
    # propulsion corpus reaches 2,866 kN, which scaled to 47.8 and would have
    # dominated a conditioning vector whose other slots sit near [0,1].
    ("thrust_kN", 1.0 / 5_000.0),
    # 1/400 saturated every LOX/LH2 case (Isp up to 447 s).
    ("isp_vac_s", 1.0 / 500.0),
    ("meop_bar", 1.0 / 100.0),
    ("hoop_stress_margin", 1.0 / 3.0),
    ("max_stress_mpa", 1.0 / 600.0),
    ("mean_stress_mpa", 1.0 / 400.0),
    ("max_displacement_mm", 1.0 / 20.0),
    ("safety_factor", 1.0 / 4.0),
    ("first_mode_hz", 1.0 / 400.0),
    ("pressure_drop_bar", 1.0 / 20.0),
    # Widened from 1/6 for the same reason: corpus reaches 1,237 kg/s.
    ("mass_flow_kgps", 1.0 / 2_000.0),
    ("deploy_time_s", 1.0 / 60.0),
    ("actuation_torque_nm", 1.0 / 60.0),
    ("wall_temp_max_K", 1.0 / 1500.0),
    ("max_skin_temp_K", 1.0 / 1500.0),
    ("fineness_ratio", 1.0 / 10.0),
    ("flutter_margin", 1.0 / 3.0),
    # Widened from 1/80: max-Q reaches ~444 kPa in the trajectory sweep.
    ("max_dynamic_pressure_kpa", 1.0 / 600.0),
    ("heat_flux_MWm2", 1.0 / 40.0),
    ("throat_heat_flux_MWm2", 1.0 / 80.0),
    ("acoustic_transmission_db", 1.0 / 20.0),
    ("discharge_coefficient", 1.0),
    ("mixture_ratio", 1.0 / 5.0),
    ("proof_pressure_bar", 1.0 / 150.0),
    ("mass_fraction", 1.0),
    # Part mass / mass-distribution (spaceflight-critical; from STL×ρ on TAO)
    ("mass_kg", 1.0 / 50.0),
    ("Ixx_kg_m2", 1.0 / 5.0),
    ("Iyy_kg_m2", 1.0 / 5.0),
    ("Izz_kg_m2", 1.0 / 5.0),
    # Airflow / bodyfit CFD fields (hybrid aero conditioning)
    ("U_mag_max", 1.0 / 50.0),
    ("p_mean", 1.0 / 5.0),
    ("p_delta", 1.0 / 5.0),
    # Mission-level slots. Appended (never inserted) because the ordering of
    # this tuple is the conditioning contract. Without these a specification
    # of the form "x kg payload to y km" has nowhere to live: the corpus could
    # describe a nozzle and a stress field but not what the vehicle was for.
    ("payload_kg", 1.0 / 20_000.0),
    ("delta_v_ms", 1.0 / 12_000.0),
    ("apogee_km", 1.0 / 5_000.0),
    ("downrange_km", 1.0 / 9_000.0),
    ("burn_time_s", 1.0 / 250.0),
    # Nose shape, as the physically meaningful scalar rather than a category
    # index: wave drag relative to a tangent ogive at the same fineness, so
    # 1.0 is an ogive, below 1 is von Karman, above is a cone. Paired with the
    # existing fineness_ratio slot, that is enough to place a nose in the
    # drag model. Appended, never inserted -- the tuple order is the contract.
    ("nose_wave_factor", 1.0 / 2.0),
)


def clamp_conditioning(value: float) -> float:
    """Bound a scaled conditioning slot to [-1, 1].

    The scales above only normalise to *roughly* [0,1] over the range each
    quantity was originally tuned for, and a corpus that widens that range
    silently produces huge features -- the propulsion sweep drove
    mass_flow_kgps to 206 under the old 1/6 scale, which would have swamped
    every other slot feeding the encoder. Saturating outliers keeps one
    discipline from dominating conditioning, and costs only resolution in the
    tail rather than correctness in the body of the distribution.
    """
    return max(-1.0, min(1.0, value))


def conditioning_values(targets: dict[str, Any]) -> list[float]:
    """Project a targets dict onto the canonical conditioning slots."""
    out: list[float] = []
    for name, scale in CONDITIONING_QUANTITIES:
        value = targets.get(name)
        if isinstance(value, (int, float)):
            out.append(round(clamp_conditioning(float(value) * scale), 6))
        else:
            out.append(0.0)
    return out
