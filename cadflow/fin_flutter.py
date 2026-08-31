"""Fin flutter: the failure mode that destroys a fin nothing was wrong with.

Every other structural check in this project asks whether a part can carry its
load. Flutter does not care about load. It is an aeroelastic instability: above
a critical airspeed the bending and torsion modes of a fin couple through the
airflow and exchange energy faster than the structure dissipates it, and the
fin tears itself off in under a second. A fin with generous stress margins and
a healthy first mode flutters exactly as readily as a marginal one if it is not
stiff enough in torsion.

It is the classic sounding-rocket failure, and it was missing here in a
specific and telling way. ``physics_targets`` declares ``flutter_margin`` as a
training target with bounds 1.15 to 2.0 and one of the heaviest conditioning
weights in the table, and nothing in the repository computed it -- the values
in the corpus come from hashing a part fingerprint and interpolating between
those bounds. The packet analysed fin stress and fin modes and then said modal
analysis was "the quantity a flutter assessment starts from", which was true
and was where it stopped.

The criterion is the standard NACA TN 4197 flutter-speed boundary, the one
used for amateur and sounding-rocket fins:

    Vf = a * sqrt( G / ( (39.3 * AR^3 / ((t/c)^3 * (AR + 2))) * ((L+1)/2) * (P/P0) ) )

with a the local speed of sound, G the fin material's shear modulus, AR the fin
aspect ratio, t/c the thickness-to-chord ratio, L the taper ratio, and P the
local ambient pressure against sea level P0.

What the shape of that expression says is worth keeping in view, because it is
what makes the check actionable: flutter speed goes as the 3/2 power of
thickness ratio and inversely as AR^(3/2). Thin, high-aspect-ratio fins flutter
low. Doubling thickness buys nearly three times the flutter speed, while adding
stiffness by material change buys only sqrt(G). The remedy is almost always
geometry, not alloy.

The criterion assumes a solid fin of uniform thickness with a straight taper
and treats it as a cantilever plate. It is not valid for hollow fins, composite
lay-ups with off-axis stiffness, or fins with significant sweep-induced
coupling. It is a screening criterion, and this module reports it as one.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

#: Sea-level pressure the criterion normalises against, Pa.
P0_PA = 101325.0

#: Ratio of specific heats and gas constant for air, for the speed of sound.
GAMMA_AIR = 1.4
R_AIR = 287.05

#: Flutter speed must exceed the flown speed by this factor before the fin is
#: reported as safe.
#:
#: 1.15 is the lower bound physics_targets already declared for
#: flutter_margin, so the number is this project's own rather than imported
#: from somewhere else. It is thin for an instability with no graceful failure:
#: below the boundary a fin does not bend a little more, it departs. Margins
#: between 1.0 and this read as unresolved rather than safe.
REQUIRED_MARGIN = 1.15


@dataclass(frozen=True)
class FlutterResult:
    flutter_speed_ms: float
    flown_speed_ms: float
    margin: float
    aspect_ratio: float
    thickness_ratio: float
    taper_ratio: float
    shear_modulus_pa: float
    altitude_m: float
    note: str = ""

    @property
    def safe(self) -> bool:
        return self.margin >= REQUIRED_MARGIN

    def as_dict(self) -> dict:
        return {"flutter_speed_ms": self.flutter_speed_ms,
                "flown_speed_ms": self.flown_speed_ms,
                "margin": self.margin,
                "aspect_ratio": self.aspect_ratio,
                "thickness_ratio": self.thickness_ratio,
                "taper_ratio": self.taper_ratio,
                "shear_modulus_pa": self.shear_modulus_pa,
                "altitude_m": self.altitude_m,
                "safe": self.safe,
                "note": self.note}


def shear_modulus_pa(youngs_modulus_pa: float, poisson: float) -> float:
    """G = E / (2(1+v)). Isotropic only, which the criterion already assumes."""
    return float(youngs_modulus_pa) / (2.0 * (1.0 + float(poisson)))


def speed_of_sound_ms(temperature_k: float) -> float:
    return math.sqrt(GAMMA_AIR * R_AIR * max(1.0, float(temperature_k)))


def aspect_ratio(span_m: float, root_chord_m: float,
                 tip_chord_m: float) -> float:
    """Aspect ratio of one fin panel, b^2 / S.

    Span is the exposed semi-span of a single fin, not a wing-style full span,
    because a fin is a cantilever plate rooted in the body.
    """
    area = 0.5 * (float(root_chord_m) + float(tip_chord_m)) * float(span_m)
    if area <= 0.0:
        raise ValueError("fin area is zero, so it has no aspect ratio")
    return float(span_m) ** 2 / area


def flutter_speed_ms(*, span_m: float, root_chord_m: float, tip_chord_m: float,
                     thickness_m: float, shear_modulus_pa: float,
                     ambient_pressure_pa: float,
                     temperature_k: float) -> float:
    """Critical flutter airspeed from the NACA TN 4197 boundary."""
    ar = aspect_ratio(span_m, root_chord_m, tip_chord_m)
    tc = float(thickness_m) / max(1e-9, float(root_chord_m))
    taper = float(tip_chord_m) / max(1e-9, float(root_chord_m))
    if tc <= 0.0:
        raise ValueError("a fin of zero thickness has no torsional stiffness")

    # G and P must be in the same units, because the criterion is a ratio of a
    # stiffness to a pressure and everything else in it is dimensionless.
    #
    # Written first with (P/P0) in place of P, which is the form that appears
    # in write-ups that carry G in psi. That leaves G/denominator carrying
    # units of pressure and inflates the boundary by orders of magnitude: a
    # 3 mm aluminium fin came out at 57,867 m/s. The scaling law was still
    # exactly right -- doubling thickness moved it by 2^1.5 -- which is what
    # makes this kind of error easy to accept, so it was caught by checking a
    # magnitude against a fin whose answer is known rather than by checking
    # that the formula behaved sensibly.
    denominator = ((1.337 * ar ** 3 * float(ambient_pressure_pa)
                    * (taper + 1.0))
                   / (2.0 * (ar + 2.0) * tc ** 3))
    if denominator <= 0.0:
        raise ValueError("non-physical flutter denominator")
    return speed_of_sound_ms(temperature_k) * math.sqrt(
        float(shear_modulus_pa) / denominator)


def minimum_thickness_m(*, span_m: float, root_chord_m: float,
                        tip_chord_m: float, shear_modulus_pa: float,
                        flown_speed_ms: float, ambient_pressure_pa: float,
                        temperature_k: float,
                        margin: float = REQUIRED_MARGIN) -> float:
    """The thinnest this fin may be and still clear flutter by ``margin``.

    This program sizes fin span and chord for static margin and never sizes fin
    thickness at all -- the thickness in the component specs is a constant at
    coupon scale, on a body a tenth the diameter of the real one. So there is
    no flight fin thickness to check, and a flutter margin computed from the
    coupon would describe a part that is not on the vehicle.

    Inverting the criterion turns that from a missing input into an output. The
    boundary goes as (t/c)^(3/2) with everything else fixed, so

        Vf = K (t/c)^(3/2),  K = a sqrt( 2 G (AR+2) / (1.337 AR^3 P (L+1)) )

    and the requirement Vf >= margin * V gives a closed form for t. The packet
    can then state the thickness the fin needs rather than decline to comment.
    """
    ar = aspect_ratio(span_m, root_chord_m, tip_chord_m)
    taper = float(tip_chord_m) / max(1e-9, float(root_chord_m))
    k = speed_of_sound_ms(temperature_k) * math.sqrt(
        2.0 * float(shear_modulus_pa) * (ar + 2.0)
        / (1.337 * ar ** 3 * float(ambient_pressure_pa) * (taper + 1.0)))
    if k <= 0.0:
        raise ValueError("non-physical flutter coefficient")
    required_tc = (float(margin) * max(1e-6, float(flown_speed_ms)) / k) ** (2.0 / 3.0)
    return required_tc * float(root_chord_m)


def check(*, span_m: float, root_chord_m: float, tip_chord_m: float,
          thickness_m: float, youngs_modulus_pa: float, poisson: float,
          flown_speed_ms: float, ambient_pressure_pa: float,
          temperature_k: float, altitude_m: float = 0.0) -> FlutterResult:
    """Does this fin flutter before the vehicle stops accelerating through air?

    Evaluated at max-Q, which is where the ratio of flown speed to flutter
    speed peaks: ambient pressure is still high enough to keep the boundary
    low while the vehicle is already fast. Higher up the vehicle is faster but
    the boundary rises with the inverse square root of pressure, so the margin
    opens again.
    """
    g = shear_modulus_pa(youngs_modulus_pa, poisson)
    vf = flutter_speed_ms(
        span_m=span_m, root_chord_m=root_chord_m, tip_chord_m=tip_chord_m,
        thickness_m=thickness_m, shear_modulus_pa=g,
        ambient_pressure_pa=ambient_pressure_pa, temperature_k=temperature_k)
    v = max(1e-6, float(flown_speed_ms))
    margin = vf / v
    ar = aspect_ratio(span_m, root_chord_m, tip_chord_m)
    tc = float(thickness_m) / max(1e-9, float(root_chord_m))

    if margin >= REQUIRED_MARGIN:
        note = (f"flutter boundary {vf:.0f} m/s against {v:.0f} m/s flown, a "
                f"margin of {margin:.2f}")
    elif margin >= 1.0:
        note = (f"flutter boundary {vf:.0f} m/s against {v:.0f} m/s flown, a "
                f"margin of only {margin:.2f} where {REQUIRED_MARGIN:.2f} is "
                f"required. Flutter has no graceful failure -- below the "
                f"boundary the fin departs rather than deflects -- so a margin "
                f"this thin is not a pass")
    else:
        note = (f"flutter boundary {vf:.0f} m/s is below the {v:.0f} m/s this "
                f"vehicle flies: the fin is inside its flutter regime at "
                f"max-Q and would be expected to fail")
    if margin < REQUIRED_MARGIN:
        # Say which lever moves it. Flutter speed goes as (t/c)^1.5 and
        # AR^-1.5, so geometry dominates and material barely matters: the
        # square root on G means doubling stiffness buys 41%, while a 26%
        # thicker fin buys the same.
        needed = (REQUIRED_MARGIN / margin) ** (2.0 / 3.0)
        note += (f". Thickness ratio is {tc:.3f} at aspect ratio {ar:.2f}; "
                 f"flutter speed goes as the 3/2 power of thickness ratio, so "
                 f"about {needed:.2f}x the thickness clears it, where the "
                 f"square root on shear modulus means no catalogued alloy "
                 f"can")
    return FlutterResult(
        flutter_speed_ms=vf, flown_speed_ms=v, margin=margin,
        aspect_ratio=ar, thickness_ratio=tc,
        taper_ratio=float(tip_chord_m) / max(1e-9, float(root_chord_m)),
        shear_modulus_pa=g, altitude_m=float(altitude_m), note=note)


@dataclass(frozen=True)
class CriticalPoint:
    """Where on the ascent the flutter margin is actually smallest."""

    altitude_m: float
    q_pa: float
    skin_temp_k: float
    retention: float
    #: Airspeed and ambient pressure there, so the caller can size the fin at
    #: this point instead of merely reporting that it is worse than max-Q.
    velocity_ms: float
    pressure_pa: float
    ambient_temp_k: float
    #: Margin relative to the max-Q point, so 1.0 means max-Q is the worst.
    relative_margin: float


def critical_point(history: list[dict], *, category: str,
                   until_s: float | None = None) -> tuple[CriticalPoint,
                                                          CriticalPoint] | None:
    """Find the worst flutter point on a flown trajectory, and the max-Q one.

    Returns ``(worst, at_max_q)``, or None if the history carries no step with
    both dynamic pressure and a skin temperature.

    The check evaluates flutter at max-Q, and that is provably right when the
    shear modulus is constant: Vf goes as a/sqrt(p), and with a = sqrt(gamma R
    T) and p = rho R T the temperature cancels, leaving the margin proportional
    to 1/sqrt(2q). The fin does not stay at room temperature, and peak heating
    happens tens of kilometres above max-Q, so the real margin goes as
    sqrt(G(T)/2q) and the two terms move in opposite directions.

    This measures which wins instead of arguing about it. ``until_s`` should be
    the first separation time: the fins leave with stage 1, so points after it
    describe a vehicle that has no fins.
    """
    from cadflow.space_materials import modulus_retention

    # Prefer the flown temperature over the equilibrium one.
    #
    # skin_temp_k is radiation equilibrium -- what the fin would reach sitting
    # at that condition forever -- and it runs about twice the flown value on
    # these trajectories. Judging a stiffness knockdown by it overstates the
    # softening and so overstates the thickness the fin needs. The caller
    # annotates the history with skin_temp_transient_k when it has integrated
    # one; this falls back to equilibrium so a caller without one still gets a
    # conservative answer rather than none.
    def _fin_temp(step: dict) -> float | None:
        return step.get("skin_temp_transient_k") or step.get("skin_temp_k")

    steps = [s for s in history
             if s.get("q_pa", 0.0) > 1.0 and _fin_temp(s)
             and (until_s is None or s.get("t_s", 0.0) <= until_s)]
    if not steps:
        return None

    def score(step: dict) -> tuple[float, float]:
        ret, _ = modulus_retention(category, float(_fin_temp(step)))
        return math.sqrt(ret / step["q_pa"]), ret

    at_q = max(steps, key=lambda s: s["q_pa"])
    q_margin, q_ret = score(at_q)
    worst = min(steps, key=lambda s: score(s)[0])
    w_margin, w_ret = score(worst)

    def point(step: dict, margin: float, ret: float) -> CriticalPoint:
        return CriticalPoint(
            altitude_m=float(step["altitude_m"]), q_pa=float(step["q_pa"]),
            skin_temp_k=float(_fin_temp(step)), retention=ret,
            velocity_ms=float(step["velocity_ms"]),
            pressure_pa=float(step["pressure_pa"]),
            ambient_temp_k=float(step["ambient_temp_k"]),
            relative_margin=margin / q_margin if q_margin > 0 else 1.0)

    return point(worst, w_margin, w_ret), point(at_q, q_margin, q_ret)
