"""Registry of jobs that can run locally or on Modal Labs (modal.com)."""

import argparse
import inspect
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

_JOBS: dict[str, "JobSpec"] = {}


@dataclass(frozen=True)
class JobSpec:
    name: str
    fn: Callable
    gpu: str | None = None  # e.g. "T4", "A10G", "A100"; None = CPU
    timeout: int = 3600  # seconds


def register_job(name: str, gpu: str | None = None, timeout: int = 3600):
    """Decorator: register `fn` as a named job. The function stays callable locally."""

    def deco(fn: Callable) -> Callable:
        if name in _JOBS:
            raise ValueError(f"job {name!r} already registered")
        _JOBS[name] = JobSpec(name, fn, gpu, timeout)
        return fn

    return deco


def get_job(name: str) -> JobSpec:
    try:
        return _JOBS[name]
    except KeyError:
        raise KeyError(f"unknown job {name!r}; available: {sorted(_JOBS)}") from None


def list_jobs() -> list[str]:
    return sorted(_JOBS)


def _coerce_value(raw: str) -> Any:
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


def parse_job_args(argv: Sequence[str]) -> tuple[str, dict[str, Any]]:
    """Parse `--name <job>`, optional `--kwargs '<json>'`, and `--<key> <val>` flags."""
    parser = argparse.ArgumentParser(prog="modal_app", add_help=False)
    parser.add_argument("--name", required=True)
    parser.add_argument("--kwargs", default="{}")
    known, unknown = parser.parse_known_args(list(argv))

    parsed_kwargs = json.loads(known.kwargs)
    if not isinstance(parsed_kwargs, dict):
        raise TypeError("--kwargs must decode to a JSON object")

    idx = 0
    while idx < len(unknown):
        token = unknown[idx]
        if not token.startswith("--"):
            raise ValueError(f"unexpected positional argument {token!r}")
        key = token[2:]
        if "=" in key:
            key, raw_val = key.split("=", 1)
            idx += 1
        else:
            if idx + 1 >= len(unknown):
                raise ValueError(f"missing value for flag {token!r}")
            raw_val = unknown[idx + 1]
            idx += 2
        parsed_kwargs[key.replace("-", "_")] = _coerce_value(raw_val)

    return known.name, parsed_kwargs


def validate_job_call(
    name: str,
    kwargs: Mapping[str, Any],
    available: Mapping[str, Any] | None = None,
) -> JobSpec:
    """Validate job name and kwargs against the registered signature before remote dispatch."""
    if available is not None and name not in available:
        raise KeyError(f"unknown job {name!r}; available: {sorted(available)}")
    spec = get_job(name)
    try:
        inspect.signature(spec.fn).bind_partial(**kwargs)
    except TypeError as exc:
        raise TypeError(f"invalid arguments for job {name!r}: {exc}") from None
    return spec
