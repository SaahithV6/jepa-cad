"""Where the angle of attack at max-Q actually comes from.

The packet sizes fin loads and gimbal authority from ``DESIGN_ALPHA_RAD``, a
stated five degrees. The comment beside it is honest about what that is: "a
conventional figure for a stable unguided vehicle; it is a stated assumption".
It is also the number that sets the normal force on the nose and fins, and
therefore the bending moment through the vehicle and the gimbal angle needed to
trim it -- so if the real incidence is larger, every one of those is understated
together.

On a real vehicle that incidence is not chosen. It is what the wind does to
you. A vehicle climbing at V through a horizontal wind of W flies at an
incidence of atan(W/V) whatever its guidance intends, and the worst of it
arrives in the jet stream between about 9 and 14 km -- which is exactly where
these vehicles reach max-Q. That coincidence is not accidental: max-Q happens
where the vehicle is fast and the air is still thick, and the jet stream sits
in the same band.

For a vehicle at 597 m/s in a 75 m/s wind the incidence is 7.2 degrees, not 5.
Normal force goes as alpha, so the fin loads and the trim gimbal are both about
40% larger than the assumption allows.

Wind speed is a launch-site and season input, not a property of the vehicle,
so it is a parameter here with a documented default rather than a constant
buried in a load path. Nothing in this module decides whether a design is
acceptable; it reports what the wind demands so the assumption can be compared
against it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

#: Design horizontal wind speed at jet-stream altitude, m/s.
#:
#: 75 m/s is a conventional mid-latitude figure for a high-percentile
#: steady-state wind in the 9 to 14 km band, of the kind a launch vehicle is
#: expected to fly through rather than scrub for. It is deliberately a
#: steady-state number: gust and shear increments sit on top of it and are not
#: modelled here.
#:
#: The right value is a site and season question -- a Florida winter and an
#: equatorial site differ by a large factor -- so this is a default to be
#: overridden, not a constant to be trusted.
DESIGN_WIND_MS = 75.0

#: Altitude band where that wind is expected, metres. Used only to say whether
#: the vehicle's max-Q falls inside it, since a max-Q well below or above the
#: jet stream sees a gentler wind than the design figure.
JET_STREAM_BAND_M = (9_000.0, 14_000.0)


@dataclass(frozen=True)
class WindIncidence:
    wind_ms: float
    vehicle_ms: float
    altitude_m: float
    alpha_rad: float
    assumed_alpha_rad: float
    in_jet_stream: bool

    @property
    def alpha_deg(self) -> float:
        return math.degrees(self.alpha_rad)

    @property
    def assumed_alpha_deg(self) -> float:
        return math.degrees(self.assumed_alpha_rad)

    @property
    def covered(self) -> bool:
        """Does the assumed incidence cover what the wind produces?"""
        return self.assumed_alpha_rad >= self.alpha_rad

    @property
    def load_ratio(self) -> float:
        """How much larger the normal force is than the assumption allows.

        Normal force goes as alpha for small angles, so this is the factor on
        fin load, body bending moment and trim gimbal angle alike.
        """
        if self.assumed_alpha_rad <= 0.0:
            return float("inf")
        return self.alpha_rad / self.assumed_alpha_rad

    def as_dict(self) -> dict:
        return {"wind_ms": self.wind_ms, "vehicle_ms": self.vehicle_ms,
                "altitude_m": self.altitude_m, "alpha_deg": self.alpha_deg,
                "assumed_alpha_deg": self.assumed_alpha_deg,
                "in_jet_stream": self.in_jet_stream,
                "covered": self.covered, "load_ratio": self.load_ratio}


def angle_of_attack_rad(wind_ms: float, vehicle_ms: float) -> float:
    """Incidence a crosswind puts on a vehicle climbing at ``vehicle_ms``.

    atan rather than the small-angle ratio, because at low vehicle speed the
    two diverge sharply and the low-speed end is where a wind does the most:
    the ratio would report 45 degrees as 57.
    """
    v = float(vehicle_ms)
    if v <= 0.0:
        # Standing still in a crosswind is not an angle of attack problem, it
        # is a pad problem, and this module has nothing to say about it.
        raise ValueError("a stationary vehicle has no angle of attack")
    return math.atan2(abs(float(wind_ms)), v)


def incidence_at_max_q(*, vehicle_ms: float, altitude_m: float,
                       assumed_alpha_rad: float,
                       wind_ms: float = DESIGN_WIND_MS) -> WindIncidence:
    """What the wind demands at max-Q, against what the design assumed."""
    lo, hi = JET_STREAM_BAND_M
    return WindIncidence(
        wind_ms=float(wind_ms), vehicle_ms=float(vehicle_ms),
        altitude_m=float(altitude_m),
        alpha_rad=angle_of_attack_rad(wind_ms, vehicle_ms),
        assumed_alpha_rad=float(assumed_alpha_rad),
        in_jet_stream=lo <= float(altitude_m) <= hi)


def required_wind_for(alpha_rad: float, vehicle_ms: float) -> float:
    """The wind the assumed incidence actually covers, m/s.

    The useful inverse: a reader who knows their site's winds can compare that
    against this instead of against an angle.
    """
    return float(vehicle_ms) * math.tan(abs(float(alpha_rad)))
