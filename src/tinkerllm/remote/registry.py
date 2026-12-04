"""Registry of jobs that can run locally or on Modal Labs (modal.com)."""

from collections.abc import Callable
from dataclasses import dataclass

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
