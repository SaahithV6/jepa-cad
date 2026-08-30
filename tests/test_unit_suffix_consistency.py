"""A value named for one unit must not be passed to a parameter named for another.

This codebase names almost everything for its unit -- ``radius_m``,
``wall_mm``, ``chamber_pressure_pa``, ``max_stress_mpa`` -- which is a real
discipline and worth enforcing rather than trusting. Geometry is in
millimetres, physics is in metres, pressures appear in three different scales,
and the boundaries between them are where this project's errors live.

The audit that produced this found the atmosphere bug: ``atmosphere(h)``
returns the speed of sound as its third value and a caller unpacked it as
``t_amb``, so the aeroheating chain ran on 300 where 224 belonged for as long
as the chain existed. Both are "a few hundred" in SI, so nothing looked wrong
at any altitude.

A static scan cannot catch that one -- the names were in a tuple unpack, not an
argument -- but it catches the same mistake in the form it usually takes, and
it costs nothing to keep running. It found no violations when written, so this
locks in a property that currently holds rather than reporting a backlog.

If a legitimate call ever needs to violate this, add it to ALLOWED with the
reason. An empty list is the point: the exceptions are what a reader needs to
see.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

#: Longest first, so ``_mm`` is not read as ``_m`` and ``_m2`` is not either.
UNIT_SUFFIXES = ("_mm", "_mpa", "_kpa", "_gpa", "_pa", "_bar", "_kg", "_ms",
                 "_km", "_m2", "_m3", "_hz", "_deg", "_rad", "_m", "_s", "_k",
                 "_n")

#: Calls that legitimately mix units, with the reason. Empty by design.
ALLOWED: set[tuple[str, str, str]] = set()

SOURCES = (sorted((ROOT / "cadflow").glob("*.py"))
           + [ROOT / "generate_propulsion_trajectory_corpus.py",
              ROOT / "scripts" / "plan_and_verify.py"])


def _unit(name: str | None) -> str | None:
    """The unit a name declares, or None if it declares none.

    A name has to be more than the suffix itself. ``_S`` is a one-letter
    variable for reference area and reads as "_s" under a naive endswith,
    which flagged two correct calls the first time this ran. A bare suffix is
    a short name, not a unit claim.
    """
    lowered = (name or "").lower()
    for suffix in UNIT_SUFFIXES:
        if lowered.endswith(suffix) and len(lowered) > len(suffix):
            return suffix
    return None


def _signatures() -> dict[str, list[str]]:
    sigs: dict[str, list[str]] = {}
    for path in SOURCES:
        # A file that will not parse gets no coverage, so it must be loud.
        #
        # This swallowed SyntaxError and moved on. Planting a deliberate
        # mismatch to check the scanner worked produced a file that did not
        # parse, the file was skipped, and the test reported success -- a
        # guard silently covering nothing, which is the exact failure it
        # exists to catch elsewhere.
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                sigs.setdefault(node.name, [a.arg for a in node.args.args])
    return sigs


def _value_unit(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return _unit(node.id)
    if isinstance(node, ast.Attribute):
        return _unit(node.attr)
    if (isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant)
            and isinstance(node.slice.value, str)):
        return _unit(node.slice.value)
    return None


def _violations() -> list[str]:
    sigs = _signatures()
    out: list[str] = []
    for path in SOURCES:
        # A file that will not parse gets no coverage, so it must be loud.
        #
        # This swallowed SyntaxError and moved on. Planting a deliberate
        # mismatch to check the scanner worked produced a file that did not
        # parse, the file was skipped, and the test reported success -- a
        # guard silently covering nothing, which is the exact failure it
        # exists to catch elsewhere.
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            name = getattr(node.func, "id", None)
            params = sigs.get(name) if name else None

            # keyword arguments: the parameter names itself
            for kw in node.keywords:
                if not kw.arg:
                    continue
                want, got = _unit(kw.arg), _value_unit(kw.value)
                if want and got and want != got:
                    key = (path.name, name or "?", kw.arg)
                    if key in ALLOWED:
                        continue
                    out.append(
                        f"{path.name}:{node.lineno} {name or '?'}("
                        f"{kw.arg}={ast.unparse(kw.value)[:40]}) "
                        f"expects {want}, given {got}")

            # positional arguments: the signature names the parameter
            if not params:
                continue
            for i, arg in enumerate(node.args):
                if i >= len(params):
                    break
                want, got = _unit(params[i]), _value_unit(arg)
                if want and got and want != got:
                    key = (path.name, name or "?", params[i])
                    if key in ALLOWED:
                        continue
                    out.append(
                        f"{path.name}:{node.lineno} {name}(... "
                        f"{params[i]}={ast.unparse(arg)[:40]}) "
                        f"expects {want}, given {got}")
    return out


def test_no_call_site_mixes_units():
    """Every named-unit argument receives a value named for the same unit."""
    bad = _violations()
    assert not bad, (
        "call sites passing a value of one unit to a parameter of another:\n  "
        + "\n  ".join(bad))


def test_the_scan_can_actually_find_something():
    """Guard the guard: a scanner that matches nothing proves nothing.

    Without this, deleting the unit table or breaking the parser would make
    the test above pass permanently and silently, which is the failure mode
    this whole file exists to argue against.
    """
    assert len(UNIT_SUFFIXES) > 5
    assert _unit("radius_m") == "_m"
    assert _unit("wall_mm") == "_mm", "longest suffix must win over _m"
    assert _unit("area_m2") == "_m2", "_m2 must not be read as _m"
    assert _unit("max_stress_mpa") == "_mpa"
    assert _unit("n_fins") is None
    assert _unit("_S") is None, "a bare suffix is a short name, not a unit"
    assert _unit("_m") is None
    sigs = _signatures()
    assert len(sigs) > 100, f"only parsed {len(sigs)} signatures"


def test_a_planted_mismatch_would_be_caught():
    """The detector fires on the pattern it claims to detect."""
    tree = ast.parse("size(radius_m=body_radius_mm)")
    call = tree.body[0].value
    kw = call.keywords[0]
    assert _unit(kw.arg) == "_m"
    assert _value_unit(kw.value) == "_mm"
    assert _unit(kw.arg) != _value_unit(kw.value)
