"""Bounded process execution with ordered results and one active pool layer."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Callable, Iterable, TypeVar

from joblib import Parallel, cpu_count, delayed, parallel_config
from threadpoolctl import threadpool_limits

T = TypeVar("T")
R = TypeVar("R")
_WORKER_DEPTH: ContextVar[int] = ContextVar("extended_icsor_worker_depth", default=0)
_FORCE_SERIAL: ContextVar[bool] = ContextVar("extended_icsor_force_serial", default=False)


def is_worker() -> bool:
    return _WORKER_DEPTH.get() > 0


def is_serial_execution() -> bool:
    return _FORCE_SERIAL.get()


def resolve_workers(value: int | str) -> int:
    """Resolve automatic settings without treating a boolean as a worker count."""
    available = max(1, int(cpu_count()))
    if value == "auto":
        return min(8, max(1, available - 1))
    if isinstance(value, bool) or not isinstance(value, int) or value == 0 or value < -1:
        raise ValueError("worker counts must be positive integers, -1, or 'auto'")
    return available if value == -1 else min(value, available)


def effective_workers(requested: int | str, task_count: int | None = None) -> int:
    resolved = resolve_workers(requested)
    if is_worker() or is_serial_execution():
        return 1
    if task_count is not None:
        if task_count < 0:
            raise ValueError("task count must be nonnegative")
        resolved = min(resolved, max(1, task_count))
    return resolved


@contextmanager
def serial_execution():
    """Disable nested scheduling and numerical threading during isolated timing."""
    token = _FORCE_SERIAL.set(True)
    try:
        with threadpool_limits(limits=1):
            yield
    finally:
        _FORCE_SERIAL.reset(token)


serial_parallelism = serial_execution


def _call_worker(function: Callable[[T], R], item: T, native_threads: int) -> R:
    token = _WORKER_DEPTH.set(_WORKER_DEPTH.get() + 1)
    try:
        with threadpool_limits(limits=native_threads):
            return function(item)
    finally:
        _WORKER_DEPTH.reset(token)


def parallel_map(
    function: Callable[[T], R], items: Iterable[T], *, workers: int | str = 1,
    desc: str | None = None, native_threads: int = 1,
) -> list[R]:
    """Map independent jobs in input order, suppressing recursive process pools.

    loky is spawn-safe on Windows and shares sufficiently large input arrays
    through joblib's read-only memory mapping. Every worker caps numerical
    libraries; optional progress describes a stage, not its completion order.
    """
    items = list(items)
    if isinstance(native_threads, bool) or not isinstance(native_threads, int) or native_threads < 1:
        raise ValueError("native_threads must be a positive integer")
    if is_serial_execution():
        native_threads = 1
    count = effective_workers(workers, len(items))
    if not items:
        return []
    if count == 1:
        with threadpool_limits(limits=native_threads):
            return [function(item) for item in items]
    if desc:
        print(f"{desc}: {len(items)} independent tasks, {count} process workers", flush=True)
    with parallel_config(
        backend="loky", n_jobs=count, inner_max_num_threads=native_threads,
        max_nbytes="10M", mmap_mode="r",
    ):
        return Parallel(batch_size=1, pre_dispatch=count)(
            delayed(_call_worker)(function, item, native_threads) for item in items
        )


@dataclass(frozen=True)
class ExecutionPlan:
    workers: int
    fold_workers: int
    model_workers: int
    inner_workers: int
    projection_workers: int
    output_workers: int
    native_threads: int
    projection_chunk_size: int

    def as_dict(self) -> dict[str, int]:
        return dict(self.__dict__)


def configure_execution(config: dict[str, Any], overrides: dict[str, Any] | None = None) -> dict[str, int]:
    """Freeze execution resources without modifying scientific model settings."""
    execution = config.get("execution", {})
    if not isinstance(execution, dict):
        raise ValueError("execution must be an object containing worker settings")
    supplied = dict(execution)
    supplied.update(overrides or {})
    total = resolve_workers(supplied.get("workers", "auto"))
    native = supplied.get("native_threads", 1)
    chunk = supplied.get("projection_chunk_size", 32)
    if isinstance(native, bool) or not isinstance(native, int) or native < 1:
        raise ValueError("native_threads must be a positive integer")
    if isinstance(chunk, bool) or not isinstance(chunk, int) or chunk < 1:
        raise ValueError("projection_chunk_size must be a positive integer")
    native = min(native, max(1, int(cpu_count())))
    # A worker's native threads consume the same CPU budget as process jobs.
    total = min(total, max(1, int(cpu_count()) // native))
    stages = {name: min(total, resolve_workers(supplied.get(name, total)))
              for name in ("fold_workers", "model_workers", "inner_workers", "projection_workers")}
    output = min(total, resolve_workers(supplied.get("output_workers", config.get("evaluation", {}).get("n_jobs", 1))))
    plan = ExecutionPlan(total, **stages, output_workers=output,
                         native_threads=native, projection_chunk_size=chunk)
    config["execution"] = plan.as_dict()
    return config["execution"]
