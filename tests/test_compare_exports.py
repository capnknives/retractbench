"""compare_exports: ratio and cosine of two exports, with the transpose flag handled."""
import importlib.util
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("compare_exports", ROOT / "scripts" / "compare_exports.py")
ce = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ce)


def case(left, right, transpose=False, post=1.0):
    return {"left": left, "right": right, "transpose": transpose, "rewrite_acc_pre": 0.0,
            "rewrite_acc_post": post, "update_fro": torch.outer(left, right).norm().item()}


def export(cases):
    return {"meta": {"torch": "x", "python": "3.9.12"}, "cases": cases}


def make(seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(6, generator=g), torch.randn(4, generator=g)


def test_identical_files(tmp_path):
    left, right = make()
    a = export({"c1": case(left, right)})
    torch.save(a, tmp_path / "a.pt")
    loaded = torch.load(tmp_path / "a.pt", map_location="cpu")
    res = ce.compare(loaded, loaded)
    c = res["per_case"]["c1"]
    assert c["ratio"] == pytest.approx(1.0)
    assert c["cosine"] == pytest.approx(1.0)
    assert res["summary"]["n_compared"] == 1
    assert res["summary"]["meta_a"] == {"torch": "x", "python": "3.9.12"}


def test_scaled_by_two(tmp_path):
    left, right = make()
    torch.save(export({"c1": case(left, right)}), tmp_path / "a.pt")
    torch.save(export({"c1": case(2 * left, right)}), tmp_path / "b.pt")
    res = ce.compare(torch.load(tmp_path / "a.pt", map_location="cpu"), torch.load(tmp_path / "b.pt", map_location="cpu"))
    assert res["per_case"]["c1"]["ratio"] == pytest.approx(2.0)
    assert res["per_case"]["c1"]["cosine"] == pytest.approx(1.0)
    assert res["summary"]["ratio_outside_0.9_1.1"] == 1


def test_transpose_flag_with_swapped_vectors():
    left, right = make()
    a = export({"c1": case(left, right, transpose=False)})
    b = export({"c1": case(right, left, transpose=True)})
    assert ce.compare(a, b)["per_case"]["c1"]["cosine"] == pytest.approx(1.0)


def test_different_directions_give_low_cosine():
    left, right = make()
    other_left, other_right = make(seed=1)
    res = ce.compare(export({"c1": case(left, right)}), export({"c1": case(other_left, other_right)}))
    assert abs(res["per_case"]["c1"]["cosine"]) < 0.99
    assert res["summary"]["cosine_below_0.99"] == 1


def test_case_only_in_a_is_reported():
    left, right = make()
    a = export({"c1": case(left, right), "c2": case(left, right)})
    b = export({"c1": case(left, right)})
    s = ce.compare(a, b)["summary"]
    assert s["only_in_a"] == ["c2"]
    assert s["only_in_b"] == []
    assert s["n_compared"] == 1
