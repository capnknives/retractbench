"""GPU time and estimated dollars for a run, written into result files as a "cost" block.

Pure Python: torch is used only if it is already imported by the caller, and the export script
(authors' venv) loads this file by path. Timing reads the clock and waits for the GPU
(torch.cuda.synchronize); it draws no random numbers and changes no result.

The dollar figure is an estimate: timed GPU seconds times a flat hourly rate. Model loading and
image start-up are not timed, so the bill is higher; `wall_seconds` (process start to the end of
the run) is recorded next to it for that reason. `modal billing report` gives the real spend.
"""
from __future__ import annotations

import os
import sys
import time
from contextlib import contextmanager

ENV_RATE = "RETRACTBENCH_USD_PER_HOUR"

# (words that must all be in the GPU's name, dollars per hour), first match wins.
# A100-80GB on Modal: $3.00, the all-in budget figure in CLAUDE.md, Environment ("Budget an A100-80GB
# at about $3 per hour all in"), also used in docs/RUN_padding_proof.md. It is a rounded planning
# rate that covers the container's CPU and memory, not Modal's list price for the GPU alone.
# GeForce cards are the local PC (RTX 3070): no rental cost.
# Any other GPU has no rate here: set RETRACTBENCH_USD_PER_HOUR, or estimated_usd is null.
USD_PER_HOUR = [
    (("A100", "80GB"), 3.00),
    (("GeForce",), 0.0),
]

_T_PROCESS = time.perf_counter()


def gpu_name() -> str | None:
    """torch.cuda.get_device_name(0), or None without torch or CUDA."""
    torch = sys.modules.get("torch")
    if torch is None or not torch.cuda.is_available():
        return None
    return torch.cuda.get_device_name(0)


def usd_per_hour(name: str | None, env=None) -> tuple[float | None, str]:
    """(rate, where it came from). RETRACTBENCH_USD_PER_HOUR overrides the table; no match gives None."""
    env = os.environ if env is None else env
    if env.get(ENV_RATE):
        return float(env[ENV_RATE]), f"env {ENV_RATE}"
    for words, rate in USD_PER_HOUR:
        if name and all(w.lower() in name.lower() for w in words):
            return rate, "retractbench.cost.USD_PER_HOUR (" + " ".join(words) + ")"
    return None, "unknown GPU and no " + ENV_RATE


def estimate_usd(seconds: float, rate: float | None) -> float | None:
    return None if rate is None else seconds * rate / 3600.0


def _sync() -> None:
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.synchronize()   # GPU calls return before the work is done; wait, so the clock is honest


class GpuTimer:
    """`with timer.measure(): ...` around GPU work; `timer.last` is the seconds of the latest block."""

    def __init__(self) -> None:
        self.seconds: list[float] = []

    @property
    def last(self) -> float:
        return self.seconds[-1]

    @contextmanager
    def measure(self):
        _sync()
        t = time.perf_counter()
        try:
            yield
        finally:
            _sync()
            self.seconds.append(time.perf_counter() - t)


def cost_block(seconds, unit: str = "edit", name: str | None = None, env=None) -> dict:
    """The "cost" block for a result file. seconds: one timed GPU duration per `unit`, in run order."""
    seconds = [float(s) for s in seconds]
    name = gpu_name() if name is None else name
    rate, source = usd_per_hour(name, env)
    total = sum(seconds)
    return {
        "gpu_name": name,
        "unit": unit,
        "n_timed": len(seconds),
        "gpu_seconds": seconds,
        "total_gpu_seconds": total,
        "wall_seconds": time.perf_counter() - _T_PROCESS,
        "usd_per_hour": rate,
        "usd_per_hour_source": source,
        "estimated_usd": estimate_usd(total, rate),
    }


def summary_line(block: dict) -> str:
    """One console line for the end of a run."""
    usd = "unknown (no rate for this GPU)" if block["estimated_usd"] is None else f"${block['estimated_usd']:.2f}"
    rate = "" if block["usd_per_hour"] is None else f" at ${block['usd_per_hour']:.2f}/h"
    return (f"cost: {block['total_gpu_seconds']:.0f} s timed on {block['gpu_name'] or 'no GPU'} "
            f"({block['n_timed']} x {block['unit']}), estimated {usd}{rate}; {block['wall_seconds']:.0f} s since start")
