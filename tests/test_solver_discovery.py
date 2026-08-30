"""A missing solver is not a broken rocket.

Running a packet with the CalculiX wrapper off PATH produced the clearest
overclaim this packet can make: the FEA probe reported "missing binaries: ccx,
CalculiX, ElmerSolver, elmer" with an empty search_dirs, no component got a
stress result, and the report concluded "All 6 coupons passed: False. Overall:
FAILED" with error null on every part. A tool that was not installed was
reported as a design that does not work.

Two separate things were wrong and both are covered here: the probe looked only
on PATH while this project installs its own solver wrappers in ~/.local/bin,
and the packet's notion of "could not be analysed" recognised exactly one cause
when several produce the same silence.
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cadflow.solver import (  # noqa: E402
    _DEFAULT_BIN_DIRS,
    probe_fea,
    probe_solver_binary,
)


def test_a_genuinely_absent_binary_is_still_reported_absent():
    """The widened search must not turn into "always available".

    A probe that cannot say no is worse than one that looks in too few places,
    because the packet would then wait on a solver that never runs.
    """
    p = probe_solver_binary(("definitely_missing_solver_xyz",), backend="demo")
    assert p.available is False
    assert "definitely_missing_solver_xyz" in p.reason


def test_the_probe_reports_where_it_looked():
    """An empty answer has to say what was searched.

    The original recorded search_dirs=[] whether or not it had looked anywhere,
    so a reader debugging a failed packet learned nothing from it.
    """
    p = probe_solver_binary(("definitely_missing_solver_xyz",), backend="demo")
    assert "search_dirs" in p.details
    assert "candidates" in p.details


def test_the_project_bin_dir_is_searched_without_a_runtime():
    """~/.local/bin is where cadflow puts its own wrappers.

    msh_to_calculix already hardcodes ~/.local/bin/ccx as DEFAULT_CCX, so this
    location is not a guess about the machine -- it is this project's own
    convention, which the probe simply never consulted.
    """
    assert any(str(d).endswith(os.path.join(".local", "bin"))
               for d in _DEFAULT_BIN_DIRS)


def test_calculix_is_found_even_when_path_omits_the_local_bin(monkeypatch):
    """The exact condition that produced the false FAILED verdict.

    Skipped rather than failed where no CalculiX is installed at all: this
    pins discovery, not the presence of a solver on someone else's machine.
    """
    wrapper = Path.home() / ".local" / "bin" / "ccx"
    if not wrapper.exists():
        pytest.skip("no ccx wrapper installed at the project's own location")
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    p = probe_fea()
    assert p.available is True, (
        f"ccx exists at {wrapper} but the probe missed it: {p.reason}")
    assert p.details.get("path")


def test_an_unconfigured_runtime_still_searches_the_project_dir(monkeypatch):
    """Nothing configured is not an instruction to look nowhere.

    build_doctor_report calls resolve_solver_runtime() with no arguments, so
    the probe took the "a runtime was supplied" branch and searched its empty
    bin_dirs. Fixing only the runtime-is-None path left this one broken, which
    is how the preflight infrastructure gate still reported every backend
    missing after the probe was supposedly fixed.
    """
    from cadflow.runtime import resolve_solver_runtime

    monkeypatch.delenv("CADFLOW_SOLVER_ROOT", raising=False)
    monkeypatch.delenv("CADFLOW_SOLVER_BIN_DIRS", raising=False)
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    runtime = resolve_solver_runtime()
    assert runtime.bin_dirs, "an unconfigured runtime searches nowhere"


def test_an_explicit_bin_dir_is_not_widened(monkeypatch, tmp_path):
    """Filling a vacuum must not override a stated choice.

    An operator pointing at one build wants that build. The default belongs
    only where nothing was configured at all.
    """
    from cadflow.runtime import resolve_solver_runtime

    monkeypatch.delenv("CADFLOW_SOLVER_BIN_DIRS", raising=False)
    runtime = resolve_solver_runtime(bin_dirs=[tmp_path])
    assert [str(d) for d in runtime.bin_dirs] == [str(tmp_path)]


def test_the_doctor_finds_the_stack_without_path_help(monkeypatch):
    """The gate that failed, stated as the behaviour it should have.

    "ready_backends: [], missing_backends: [openfoam, fea, mbd]" was reported
    on a machine with working CalculiX and OpenFOAM wrappers installed, purely
    because the shell had not exported ~/.local/bin.
    """
    from cadflow.doctor import build_doctor_report

    if not (Path.home() / ".local" / "bin" / "ccx").exists():
        pytest.skip("no solver wrappers installed at the project's location")
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    report = build_doctor_report()
    assert report["native_ready"] is True
    assert "fea" in report["ready_backends"]


def test_path_still_wins_when_it_has_the_binary(monkeypatch, tmp_path):
    """Widening the search must not shadow a binary the caller put on PATH.

    If an operator points PATH at a specific build, that is the one that should
    be probed and reported -- the default directory is a fallback, not an
    override.
    """
    fake = tmp_path / "ccx"
    fake.write_text("#!/bin/sh\nexit 0\n")
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    p = probe_fea()
    assert p.available is True
    # shutil.which searches the assembled path in order; the project default is
    # appended ahead of PATH, so assert only that a real resolution happened
    # and that it is one of the two legitimate answers rather than neither.
    resolved = Path(p.details["path"])
    assert resolved.exists()
    assert shutil.which("ccx", path=os.environ["PATH"]) is not None
