"""Assembly parameter slots and their constraint mapping, without torch.

These are the decoder's output layout -- the slot names, the denormalisation
scales, and the pure dict-to-dict mapping from predicted millimetres to a
constraints record. None of it computes anything; it is the vocabulary the CAD
path and the model path have to agree on.

It lives apart from ``cad_decoder`` because that module imports torch to define
the network head, and the constraint mapping is used by code that never touches
a network. ``scripts/plan_and_verify`` pulls in ``run_confirmed`` for its FEA
solve, which called ``assembly_params_to_constraints``, which meant sizing a
rocket required a deep-learning framework to be installed. When the system
python moved from 3.13 to 3.14 and torch did not follow, the entire
verification path stopped at an import -- not because verification needs
tensors, but because one pure function shared a file with them.

``cad_decoder`` re-exports every name here, so nothing that already imports
from it needs to change.
"""

from __future__ import annotations

from typing import Any


# Canonical decode slots (mm unless noted). Order is the regression target layout.
ASSEMBLY_PARAM_KEYS: tuple[str, ...] = (
    "body_radius_mm",
    "body_height_mm",
    "nose_radius_mm",
    "nose_height_mm",
    "fin_span_mm",
    "fin_thickness_mm",
    "fin_chord_mm",
    "fillet_radius_mm",
    # Vehicle-level outputs. Without these the decoder emits an airframe
    # section and nothing else, so a mission specification -- "x kg to y km" --
    # has no representable answer: the propulsion sizing and mass budget that
    # decide whether the mission closes are simply not in the output.
    "chamber_pressure_bar",
    "expansion_ratio",
    # log mass ratio, not propellant mass. Apogee is exponential in mass ratio,
    # so a fixed error in MR costs 939 m/s of delta-v at MR 1.33 and only
    # 82 m/s at MR 17.7 -- an 11x asymmetry that mean-squared error cannot see,
    # and which pushes the head to the high-MR end where mistakes are cheap.
    # In log space a fixed parameter error costs a constant 294 m/s wherever it
    # occurs, so parameter error becomes proportional to mission error.
    "log_mass_ratio",
    "struct_mass_kg",
    "payload_kg",
    # Without throat area the design cannot be flown from its own parameters:
    # thrust-to-weight has to be assumed, and it drives apogee strongly. A
    # vehicle you cannot integrate is not a complete answer to a mission spec.
    # log of throat area, not the area. It spans four decades across the
    # corpus (16.5 to 140,672 mm2, median 758), so a linear scale crushes the
    # median into the bottom few percent of the sigmoid -- the same failure the
    # mass outputs had.
    "log_throat_area_mm2",
)
ASSEMBLY_PARAM_DIM = len(ASSEMBLY_PARAM_KEYS)

# Rough scales for denormalizing sigmoid outputs → mm.
_ASSEMBLY_SCALES: tuple[float, ...] = (
    80.0,   # body_radius
    400.0,  # body_height
    80.0,   # nose_radius
    150.0,  # nose_height
    100.0,  # fin_span
    10.0,   # fin_thickness
    120.0,  # fin_chord
    5.0,    # fillet
    # Scales must bracket the corpus, not the ambition. Set for orbital-class
    # vehicles (300 t propellant, 25 t payload) against a sounding-rocket
    # corpus, the mass targets normalised to 0.00002-0.00195 -- the bottom 0.2%
    # of the sigmoid's range, where the head cannot resolve them at all. A
    # 0.0076 output then denormalises to 2,281 kg for a 12 kg request. The loss
    # barely notices, because in normalised units the error is tiny.
    100.0,   # chamber_pressure_bar  (corpus 15-80)
    30.0,    # expansion_ratio       (corpus 4-25)
    3.5,     # log_mass_ratio        (MR up to ~33)
    150.0,   # struct_mass_kg        (corpus 3-117)
    60.0,    # payload_kg            (corpus 0.5-46)
    12.0,      # log_throat_area_mm2 (ln of 16.5-140,672 spans 2.8-11.9)
)


def assembly_params_to_constraints(params_mm: dict[str, float]) -> dict[str, Any]:
    return {
        "family": "rocket_stack_proxy",
        "body_radius_mm": float(params_mm.get("body_radius_mm", 40.0)),
        "body_height_mm": float(params_mm.get("body_height_mm", 200.0)),
        "nose_radius_mm": float(params_mm.get("nose_radius_mm", 40.0)),
        "nose_height_mm": float(params_mm.get("nose_height_mm", 60.0)),
        "fin_span_mm": float(params_mm.get("fin_span_mm", 50.0)),
        "fin_thickness_mm": float(params_mm.get("fin_thickness_mm", 3.0)),
        "fin_chord_mm": float(params_mm.get("fin_chord_mm", 50.0)),
        "fillet_radius_mm": float(params_mm.get("fillet_radius_mm", 1.0)),
        # Vehicle-level fields pass through untouched. The CAD path ignores
        # them -- geometry is built from the airframe dimensions above -- but
        # they are part of the design the decoder is asked to produce, so they
        # must survive the round trip to be scored against.
        "chamber_pressure_bar": float(params_mm.get("chamber_pressure_bar", 60.0)),
        "expansion_ratio": float(params_mm.get("expansion_ratio", 20.0)),
        "log_mass_ratio": float(params_mm.get("log_mass_ratio", 1.2)),
        "struct_mass_kg": float(params_mm.get("struct_mass_kg", 800.0)),
        "payload_kg": float(params_mm.get("payload_kg", 200.0)),
        "log_throat_area_mm2": float(params_mm.get("log_throat_area_mm2", 7.6)),
        # Wall thickness reaches the CAD path so the geometry that gets meshed
        # is the shell the structural sizing actually specified, rather than a
        # solid billet with the same outer dimensions.
        "wall_thickness_mm": float(params_mm.get("wall_thickness_mm", 0.0)),
        "material": "Al6061",
    }
