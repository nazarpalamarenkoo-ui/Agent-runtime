from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any

import yaml


@dataclass(frozen=True, slots=True)
class VerifyStep:
    name: str
    cmd: str
    cwd: str = "."
    timeout_seconds: float = 120.0
    expect_stdout: str | None = None
    forbid_stdout: str | None = None


def load_project_verify_steps(ws_dir: Path) -> list[VerifyStep] | None:
    cfg_path: Path | None = None
    for candidate in (".agent-runtime.yml", ".agent-runtime.yaml"):
        p = ws_dir / candidate
        if p.is_file():
            cfg_path = p
            break
    if cfg_path is None:
        return None

    try:
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return []

    if not isinstance(raw, dict):
        return []
    raw_steps = raw.get("verify")
    if not isinstance(raw_steps, list):
        return []

    steps: list[VerifyStep] = []
    for idx, item in enumerate(raw_steps):
        if not isinstance(item, dict):
            continue
        cmd = str(item.get("cmd") or "").strip()
        if not cmd:
            continue
        name = str(item.get("name") or f"verify_{idx + 1}").strip()
        cwd = str(item.get("cwd") or ".").strip() or "."
        timeout_s = max(1.0, min(float(item.get("timeout", 120.0)), 600.0))
        expect = item.get("expect_stdout")
        forbid = item.get("forbid_stdout")
        steps.append(
            VerifyStep(
                name=name,
                cmd=cmd,
                cwd=cwd,
                timeout_seconds=timeout_s,
                expect_stdout=str(expect) if expect else None,
                forbid_stdout=str(forbid) if forbid else None,
            )
        )
    return steps


def autodetect_verify_steps(ws_dir: Path) -> list[VerifyStep]:
    """Auto-detect build/test steps for non-Python/TS ecosystems when toolchains exist."""
    steps: list[VerifyStep] = []

    if (ws_dir / "Cargo.toml").is_file() and shutil.which("cargo"):
        steps.append(VerifyStep(name="cargo_check", cmd="cargo check --all-targets", timeout_seconds=180.0))
        steps.append(VerifyStep(name="cargo_test", cmd="cargo test", timeout_seconds=180.0))

    if (ws_dir / "go.mod").is_file() and shutil.which("go"):
        steps.append(VerifyStep(name="go_build", cmd="go build ./...", timeout_seconds=120.0))
        steps.append(VerifyStep(name="go_test", cmd="go test ./...", timeout_seconds=120.0))

    if (ws_dir / "CMakeLists.txt").is_file() and (ws_dir / "build").is_dir() and shutil.which("cmake"):
        steps.append(VerifyStep(name="cmake_build", cmd="cmake --build build", timeout_seconds=180.0))

    if (
        (ws_dir / "Makefile").is_file()
        and not steps
        and not (ws_dir / "pyproject.toml").is_file()
        and not (ws_dir / "package.json").is_file()
        and shutil.which("make")
    ):
        makefile_text = (ws_dir / "Makefile").read_text(encoding="utf-8", errors="replace")
        if re.search(r"^test\s*:", makefile_text, re.MULTILINE):
            steps.append(VerifyStep(name="make_test", cmd="make test", timeout_seconds=180.0))
        else:
            steps.append(VerifyStep(name="make_build", cmd="make", timeout_seconds=180.0))

    return steps


def run_verify_step(step: VerifyStep, ws_dir: Path) -> str | None:
    """Execute a single VerifyStep and return an error message on failure, or None on pass."""
    target_cwd = (ws_dir / step.cwd).resolve()
    try:
        target_cwd.relative_to(ws_dir.resolve())
    except ValueError:
        return f"[{step.name}] SECURITY_DENIED: cwd '{step.cwd}' escapes workspace."

    if not target_cwd.is_dir():
        return f"[{step.name}] Directory '{step.cwd}' does not exist."

    try:
        proc = subprocess.run(
            step.cmd,
            cwd=str(target_cwd),
            shell=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=step.timeout_seconds,
        )
    except subprocess.TimeoutExpired as exc:
        out_snip = ((exc.stdout or "") if isinstance(exc.stdout, str) else "")[-1200:]
        return f"[{step.name}] Timed out after {step.timeout_seconds}s: {step.cmd}\n{out_snip}"
    except Exception as exc:
        return f"[{step.name}] Execution error: {exc}"

    combined_output = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
    tail = combined_output.strip()[-1500:]

    if proc.returncode != 0:
        return f"[{step.name}] Failed (exit {proc.returncode}): `{step.cmd}`\n{tail}"

    if step.forbid_stdout and re.search(step.forbid_stdout, combined_output):
        return (
            f"[{step.name}] Output matched forbidden pattern /{step.forbid_stdout}/:\n{tail}"
        )

    if step.expect_stdout and not re.search(step.expect_stdout, combined_output):
        return (
            f"[{step.name}] Output did not match expected pattern /{step.expect_stdout}/:\n{tail}"
        )

    return None


def run_universal_verification(ws_dir: Path) -> list[str]:
    """Run project-configured (.agent-runtime.yml) or auto-detected verification steps."""
    configured = load_project_verify_steps(ws_dir)
    steps = configured if configured is not None else autodetect_verify_steps(ws_dir)
    errors: list[str] = []
    for step in steps:
        err = run_verify_step(step, ws_dir)
        if err is not None:
            errors.append(err)
            # Stop on first failing build/verify step to avoid cascading noise
            break
    return errors
