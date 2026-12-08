"""CPU tests for the cost block that run scripts add to their result files."""
import json

import pytest

from retractbench import cost
from retractbench.report import run_meta

BLOCK_KEYS = {"gpu_name", "unit", "n_timed", "gpu_seconds", "total_gpu_seconds", "wall_seconds",
              "usd_per_hour", "usd_per_hour_source", "estimated_usd"}


def test_rate_lookup():
    assert cost.usd_per_hour("NVIDIA A100-SXM4-80GB", env={})[0] == 3.0
    assert cost.usd_per_hour("NVIDIA A100 80GB PCIe", env={})[0] == 3.0
    assert cost.usd_per_hour("NVIDIA GeForce RTX 3070", env={})[0] == 0.0     # local PC: no rental cost
    # no invented rates: the 40 GB A100, other cloud GPUs and "no GPU" are unknown
    for name in ("NVIDIA A100-SXM4-40GB", "Tesla T4", None):
        rate, source = cost.usd_per_hour(name, env={})
        assert rate is None and cost.ENV_RATE in source


def test_env_var_overrides_the_table():
    env = {cost.ENV_RATE: "1.25"}
    assert cost.usd_per_hour("Tesla T4", env=env) == (1.25, f"env {cost.ENV_RATE}")
    assert cost.usd_per_hour("NVIDIA GeForce RTX 3070", env=env)[0] == 1.25
    assert cost.usd_per_hour("Tesla T4", env={cost.ENV_RATE: ""})[0] is None   # empty means unset


def test_estimate_math():
    assert cost.estimate_usd(3600, 3.0) == pytest.approx(3.0)
    assert cost.estimate_usd(710, 3.0) == pytest.approx(710 * 3 / 3600)
    assert cost.estimate_usd(100, 0.0) == 0.0
    assert cost.estimate_usd(100, None) is None


def test_block_shape_and_totals():
    b = cost.cost_block([10.0, 20.5, 5.5], unit="edit", name="NVIDIA A100-SXM4-80GB", env={})
    assert set(b) == BLOCK_KEYS
    assert b["gpu_seconds"] == [10.0, 20.5, 5.5] and b["n_timed"] == 3
    assert b["total_gpu_seconds"] == pytest.approx(36.0)
    assert b["estimated_usd"] == pytest.approx(36.0 * 3 / 3600)
    assert b["wall_seconds"] >= 0
    assert json.loads(json.dumps(b, allow_nan=False)) == b            # plain JSON, no NaN
    assert "$0.03 at $3.00/h" in cost.summary_line(b)


def test_unknown_gpu_gives_null_dollars():
    b = cost.cost_block([12.0], name="Tesla T4", env={})
    assert b["usd_per_hour"] is None and b["estimated_usd"] is None
    assert json.dumps(b["estimated_usd"]) == "null"
    assert "unknown" in cost.summary_line(b)
    empty = cost.cost_block([], name="NVIDIA GeForce RTX 3070", env={})
    assert empty["total_gpu_seconds"] == 0 and empty["estimated_usd"] == 0.0


def test_timer_records_one_duration_per_block_even_on_error():
    t = cost.GpuTimer()
    with t.measure():
        pass
    with pytest.raises(ValueError):
        with t.measure():
            raise ValueError
    assert len(t.seconds) == 2 and all(s >= 0 for s in t.seconds) and t.last == t.seconds[-1]


def test_run_meta_keeps_old_keys_next_to_cost():
    block = cost.cost_block([1.0], name="NVIDIA GeForce RTX 3070", env={})
    meta = run_meta("ed", {"layer": 4}, extra={"model": "m", "cost": block, "provenance": {"x": 1}})
    for key in ("timestamp_utc", "editor", "editor_config", "git_commit", "python", "platform", "model", "provenance"):
        assert key in meta
    assert meta["cost"] == block
