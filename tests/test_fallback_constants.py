"""A fallback copy of a constant must agree with the constant.

Two import-only try blocks substitute a hardcoded value when the import fails:
pressurization falls back to a 0.8 mm minimum gauge if it cannot read
structural_sizing.T_MIN_M, and plan_and_verify falls back to {"solid_apcp"} if
it cannot read pressurization.NON_LIQUID.

Both agree with their sources today. So did the two FRD readers in this
repository, and the two von Mises implementations, until one of them changed --
and the FRD divergence cost 95% of the stress nodes on the packet's critical
path before anyone noticed. A silent fallback is worse than those, because it
substitutes without an import error ever surfacing.

These do not argue the fallbacks should go. An optional import that degrades is
a reasonable pattern. They argue that the degraded value must not quietly
describe a different vehicle than the real one.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _fallback_literal(path: Path, name: str):
    """The value an import-only try block substitutes for ``name``."""
    tree = ast.parse((ROOT / path).read_text())
    for node in ast.walk(tree):
        if not isinstance(node, ast.Try):
            continue
        if not all(isinstance(s, (ast.Import, ast.ImportFrom))
                   for s in node.body):
            continue
        for handler in node.handlers:
            for stmt in handler.body:
                if isinstance(stmt, ast.Assign):
                    for target in stmt.targets:
                        if getattr(target, "id", None) == name:
                            return ast.literal_eval(stmt.value)
    raise AssertionError(f"no import fallback for {name} in {path}")


def test_the_minimum_gauge_fallback_matches_its_source():
    """pressurization's dome gauge against structural_sizing's wall gauge.

    If these drift, a tank dome and the wall beside it are sized to different
    manufacturing floors, and only when an import happens to fail.
    """
    from cadflow.structural_sizing import T_MIN_M

    fallback = _fallback_literal(Path("cadflow/pressurization.py"),
                                 "DOME_MIN_GAUGE_M")
    assert fallback == T_MIN_M, (
        f"pressurization falls back to {fallback} m where structural_sizing "
        f"says {T_MIN_M} m")


def test_the_non_liquid_fallback_matches_its_source():
    """The set deciding which propellants have no tanks.

    A propellant added to NON_LIQUID and not to this fallback would be given
    ullage pressure, helium and a slosh mode it cannot have -- but only on the
    path where the import failed, which is the path nobody tests.
    """
    from cadflow.pressurization import NON_LIQUID

    fallback = _fallback_literal(Path("scripts/plan_and_verify.py"), "_NOTANK")
    assert set(fallback) == set(NON_LIQUID), (
        f"plan_and_verify falls back to {sorted(fallback)} where "
        f"pressurization says {sorted(NON_LIQUID)}")


def test_the_scan_finds_the_blocks_it_claims_to():
    """Guard the guard: a matcher that finds nothing proves nothing."""
    assert _fallback_literal(Path("cadflow/pressurization.py"),
                             "DOME_MIN_GAUGE_M") is not None
    assert _fallback_literal(Path("scripts/plan_and_verify.py"),
                             "_NOTANK") is not None
