"""Compare two EasyEdit ROME exports edit by edit.

Both files are outputs of easyedit_rome_export.py, made in different environments from the
same cases. For every case id in both, this compares the size of the rank-one update (Frobenius
norm, ratio B/A) and its direction (cosine similarity of the two updates as matrices), and
counts how many edits succeeded in each file. It is used to check whether a library version
change alone explains why our edits are smaller than the paper's.

Usage: python scripts/compare_exports.py A.pt B.pt OUT.json
"""
from __future__ import annotations

import json
import statistics
import sys

import torch

META_KEYS = ("torch", "transformers", "python", "numpy", "gpu", "padding_side")


def _norm(left: torch.Tensor, right: torch.Tensor) -> float:
    return torch.outer(left.double(), right.double()).norm().item()


def _oriented(case: dict, transpose: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """(left, right) of the update in the layout `transpose` says; swapped if the case is stored in the other layout."""
    left, right = case["left"].double(), case["right"].double()
    return (left, right) if bool(case["transpose"]) == transpose else (right, left)


def cosine(a: dict, b: dict) -> float:
    """<UA,UB>_F / (|UA||UB|) for UA = outer(lA,rA), UB = outer(lB,rB), without building the matrices.

    Both cases are brought into the same (non-transposed) layout first, so flags that differ are handled."""
    la, ra = _oriented(a, False)
    lb, rb = _oriented(b, False)
    denom = la.norm() * ra.norm() * lb.norm() * rb.norm()
    return float((la @ lb) * (ra @ rb) / denom)


def compare(a: dict, b: dict) -> dict:
    """a, b: loaded export files. Returns {"summary": ..., "per_case": ...}."""
    ca, cb = a["cases"], b["cases"]
    both = [k for k in ca if k in cb]
    per_case = {}
    for k in both:
        x, y = ca[k], cb[k]
        fa, fb = _norm(x["left"], x["right"]), _norm(y["left"], y["right"])
        for name, case, f in (("A", x, fa), ("B", y, fb)):
            if abs(f - case["update_fro"]) > 1e-3 * max(abs(case["update_fro"]), 1e-12):
                print(f"warning: case {k}: stored update_fro of {name} is {case['update_fro']:.6g}, recomputed {f:.6g}")
        per_case[k] = {"fro_a": fa, "fro_b": fb, "ratio": fb / fa, "cosine": cosine(x, y),
                       "rewrite_acc_post_a": x["rewrite_acc_post"], "rewrite_acc_post_b": y["rewrite_acc_post"]}
    ratios = [c["ratio"] for c in per_case.values()]
    cosines = [c["cosine"] for c in per_case.values()]
    summary = {
        "n_compared": len(both),
        "only_in_a": [k for k in ca if k not in cb],
        "only_in_b": [k for k in cb if k not in ca],
        "ratio_median": statistics.median(ratios) if ratios else None,
        "ratio_min": min(ratios, default=None),
        "ratio_max": max(ratios, default=None),
        "ratio_outside_0.9_1.1": sum(not 0.9 <= r <= 1.1 for r in ratios),
        "cosine_median": statistics.median(cosines) if cosines else None,
        "cosine_min": min(cosines, default=None),
        "cosine_below_0.99": sum(c < 0.99 for c in cosines),
        "rewrite_acc_post_1_a": sum(c["rewrite_acc_post_a"] == 1 for c in per_case.values()),
        "rewrite_acc_post_1_b": sum(c["rewrite_acc_post_b"] == 1 for c in per_case.values()),
        # ROME samples its context templates once per process; if they differ, small differences in the
        # edits are expected from that alone, whatever the library versions.
        "context_templates_equal": a.get("meta", {}).get("context_templates") == b.get("meta", {}).get("context_templates"),
        "meta_a": {k: a.get("meta", {}).get(k) for k in META_KEYS if k in a.get("meta", {})},
        "meta_b": {k: b.get("meta", {}).get(k) for k in META_KEYS if k in b.get("meta", {})},
    }
    return {"summary": summary, "per_case": per_case}


def main() -> None:
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    path_a, path_b, out = sys.argv[1:]
    result = compare(torch.load(path_a, map_location="cpu"), torch.load(path_b, map_location="cpu"))
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    s = result["summary"]
    print(f"compared {s['n_compared']} cases (only in A: {len(s['only_in_a'])}, only in B: {len(s['only_in_b'])})")
    print(f"norm ratio B/A: median {s['ratio_median']}, min {s['ratio_min']}, max {s['ratio_max']}, "
          f"outside [0.9, 1.1]: {s['ratio_outside_0.9_1.1']}")
    print(f"cosine: median {s['cosine_median']}, min {s['cosine_min']}, below 0.99: {s['cosine_below_0.99']}")
    print(f"rewrite_acc_post == 1: A {s['rewrite_acc_post_1_a']}, B {s['rewrite_acc_post_1_b']}")
    print(f"context templates equal: {s['context_templates_equal']}")
    print(f"A: {s['meta_a']}\nB: {s['meta_b']}\nwrote {out}")


if __name__ == "__main__":
    main()
