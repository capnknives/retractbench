"""Paired comparison of two run_stat_undo.py result files: an undo run and its null-edit control.

For each case both runs test base vs post-undo with the Hamming-MMD test. This script counts
the cases where each rejects at alpha, the base-vs-base null (from the undo run), the cases
where only one of the two rejects, and the exact McNemar p-value on those discordant cases.
It also adds up the cost blocks (scripts written since 2026-12-08 store one).

    python scripts/compare_stat_undo.py --undo results/<undo>.json --control results/<control>.json
    python scripts/compare_stat_undo.py --undo ... --control ... --first 50   # first 50 cases only

Pure Python; reads result files only.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from retractbench.stats import mcnemar_exact, wilson_ci


def undo_key(per_case_entry: dict) -> str:
    """The one comparison other than base_vs_base in a case entry (svd-only runs)."""
    keys = [k for k in per_case_entry if k != "base_vs_base"]
    if len(keys) != 1:
        raise SystemExit(f"expected one undo mode per case, found {keys}; pass --mode")
    return keys[0]


def compare(undo: dict, control: dict, alpha: float = 0.05, first: int | None = None,
            undo_mode: str | None = None, control_mode: str | None = None) -> dict:
    ids = list(undo["per_case"])[:first]
    missing = [i for i in ids if i not in control["per_case"]]
    if missing:
        raise SystemExit(f"{len(missing)} undo cases are not in the control file, e.g. {missing[0]}")
    ku = undo_mode or undo_key(undo["per_case"][ids[0]])
    kc = control_mode or undo_key(control["per_case"][ids[0]])
    u = [undo["per_case"][i][ku]["p_value"] < alpha for i in ids]
    c = [control["per_case"][i][kc]["p_value"] < alpha for i in ids]
    bb = [undo["per_case"][i]["base_vs_base"]["p_value"] < alpha for i in ids]
    only_u = sum(x and not y for x, y in zip(u, c))
    only_c = sum(y and not x for x, y in zip(u, c))
    n = len(ids)
    out = {"n_cases": n, "alpha": alpha, "undo_mode": ku, "control_mode": kc,
           "undo_reject": sum(u), "control_reject": sum(c), "base_vs_base_reject": sum(bb),
           "undo_ci95": wilson_ci(sum(u), n), "control_ci95": wilson_ci(sum(c), n),
           "only_undo": only_u, "only_control": only_c,
           "mcnemar_exact_p": mcnemar_exact(only_u, only_c)}
    usd = [r.get("cost", {}).get("estimated_usd") for r in (undo, control)]
    out["estimated_usd"] = None if None in usd else round(sum(usd), 2)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--undo", required=True)
    ap.add_argument("--control", required=True)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--first", type=int, default=None, help="only the first N cases of the undo file")
    ap.add_argument("--mode", default=None, help="undo comparison name, if the undo file has several")
    args = ap.parse_args()
    load = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
    r = compare(load(args.undo), load(args.control), args.alpha, args.first, args.mode)
    print(json.dumps(r, indent=2))


if __name__ == "__main__":
    main()
