"""Scoped verification CLI for TinkerLLM.

Examples:
    python -m tinkerllm.verify                  # lint + core + remote (local)
    python -m tinkerllm.verify --scope core     # layers, models, training and experiments
    python -m tinkerllm.verify --scope remote   # remote registry + local job smoke checks
    python -m tinkerllm.verify --scope modal    # live Modal smoke job (requires modal setup)
    python -m tinkerllm.verify --modal          # all local checks + live Modal smoke job
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCOPES = ("all", "core", "remote", "modal")


def _run(label: str, cmd: list[str], env: dict[str, str] | None = None) -> int:
    print(f"\n==> [{label}] {' '.join(cmd)}")
    proc = subprocess.run(cmd, check=False, cwd=ROOT, env=env)
    status = "PASS" if proc.returncode == 0 else f"FAIL (exit {proc.returncode})"
    print(f"<== [{label}] {status}")
    return proc.returncode


def _pytest_marker_expr(scope: str, include_modal: bool) -> str:
    if scope == "modal":
        return "modal"
    if scope == "all":
        return (
            "core or remote or modal"
            if include_modal
            else "(core or remote) and not modal"
        )
    if scope == "remote":
        return "remote or modal" if include_modal else "remote and not modal"
    return scope


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run scoped TinkerLLM verification checks."
    )
    parser.add_argument(
        "--scope",
        choices=SCOPES,
        default="all",
        help="Verification scope to run (default: all local checks).",
    )
    parser.add_argument(
        "--modal",
        action="store_true",
        help="Also run the live Modal smoke check (sets TINKERLLM_RUN_MODAL=1).",
    )
    parser.add_argument(
        "--skip-lint",
        action="store_true",
        help="Skip ruff lint check.",
    )
    args = parser.parse_args(argv)

    include_modal = args.modal or args.scope == "modal"
    failures = 0

    if not args.skip_lint and args.scope != "modal":
        venv_ruff = Path(sys.executable).parent / "ruff"
        ruff = str(venv_ruff) if venv_ruff.exists() else shutil.which("ruff")
        if ruff is not None:
            targets = ["src/tinkerllm", "tests", "examples", "learn"]
            if args.scope == "remote":
                targets = ["src/tinkerllm/remote", "tests/test_remote_registry.py"]
            failures += _run("lint", [ruff, "check", *targets]) != 0
        else:
            print("==> [lint] skipped (ruff not found)")

    env = os.environ.copy()
    if include_modal:
        env["TINKERLLM_RUN_MODAL"] = "1"

    marker_expr = _pytest_marker_expr(args.scope, include_modal)
    pytest_cmd = [sys.executable, "-m", "pytest", "-v", "-m", marker_expr]
    failures += _run(f"pytest:{args.scope}", pytest_cmd, env=env) != 0

    print(
        "\nVerification summary:",
        "ALL PASSED" if failures == 0 else f"{failures} step(s) failed",
    )
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
