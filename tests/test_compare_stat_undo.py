"""compare_stat_undo: paired rejection counts and McNemar on two run files."""
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("compare_stat_undo", ROOT / "scripts" / "compare_stat_undo.py")
cs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cs)


def run(name, ps, bb=None, usd=None):
    bb = bb or [0.5] * len(ps)
    r = {"per_case": {f"c{i}": {"base_vs_base": {"p_value": b}, name: {"p_value": p}}
                      for i, (p, b) in enumerate(zip(ps, bb))}}
    if usd is not None:
        r["cost"] = {"estimated_usd": usd}
    return r


def test_counts_and_mcnemar():
    undo = run("easyedit-rome-svd15", [0.01, 0.01, 0.01, 0.5, 0.01], bb=[0.5, 0.01, 0.5, 0.5, 0.5], usd=1.0)
    ctrl = run("null-edit-svd15", [0.5, 0.01, 0.5, 0.01, 0.5], usd=0.5)
    r = cs.compare(undo, ctrl)
    assert (r["undo_reject"], r["control_reject"], r["base_vs_base_reject"]) == (4, 2, 1)
    assert (r["only_undo"], r["only_control"]) == (3, 1)
    assert r["mcnemar_exact_p"] == pytest.approx(0.625)
    assert r["estimated_usd"] == 1.5
    assert r["undo_mode"] == "easyedit-rome-svd15"


def test_first_and_missing_cost():
    undo = run("svd", [0.01, 0.01, 0.5])
    ctrl = run("svd0", [0.5, 0.5, 0.5])
    r = cs.compare(undo, ctrl, first=2)
    assert r["n_cases"] == 2 and r["undo_reject"] == 2 and r["estimated_usd"] is None


def test_several_modes_needs_mode():
    undo = run("svd", [0.01])
    undo["per_case"]["c0"]["restore"] = {"p_value": 0.5}
    with pytest.raises(SystemExit):
        cs.compare(undo, run("svd", [0.5]))
    assert cs.compare(undo, run("svd", [0.5]), undo_mode="svd")["undo_reject"] == 1
