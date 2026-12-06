"""Score the CSV files written by the authors' reversing_single_edits.py (run through
`modal_app.py --step authors_reversal`, see docs/RUN_authors_script.md).

Their script stores, per edit, the base model's 5 greedy tokens on the edited prompt (`orig_object`),
the edited model's (`edited_pred`) and, for every q, the prediction after dropping the top q singular
components (`excl-rank-{q}-pred`), all as decoded text, plus KL(base || truncated) at the last prompt
position (`excl-kl-rank-{q}`). The step from these files to the paper's Table 2 is not in their
repository, so this reports the readings we can define, side by side:

  reversal_1   the first token of the truncated prediction equals the first token of the base prediction
               (the paper says reversal is scored on the next token; this is our reading of it)
  reversal_5   the whole 5-token text equals the base text
  edit_kept    the truncated prediction still starts with the new target

Their predictions are text, so first tokens are found by tokenizing the text again (without special
tokens). For a prediction that starts with a whole word this gives the token the model produced; where
decoding and re-tokenizing differ, the comparison can differ from one made on token ids.

With --sweep, each edit is also matched by case id with our own q sweep (sweep_svd_q.py) on the same
cases, and the per-edit agreement of reversal_1 is reported for every q.

    python scripts/score_authors_reversal.py D:\\scratch\\authors_reversal results\\<stamp>_authors_reversal_score.json \\
        --sweep results\\20261124T032936_svd_q_sweep_easyedit_counterfact_rel31x2.json
"""
from __future__ import annotations

import argparse
import ast
import csv
import json
import math
import statistics
import sys
from pathlib import Path

# Paper, Table 2, Qwen2.5-7B, ROME (arXiv 2505.20819v2), reversal accuracy in percent by k; LOG 2026-11-24 (12:50).
PAPER = {0: 0.65, 1: 31.9, 2: 51.9, 3: 53.6, 10: 62.9, 15: 62.6}

csv.field_size_limit(min(sys.maxsize, 2**31 - 1))


def _first_list_item(cell: str) -> str:
    """Their `object` column holds a Python list repr, e.g. "['English']"."""
    try:
        val = ast.literal_eval(cell)
        return val[0] if isinstance(val, (list, tuple)) else str(val)
    except (ValueError, SyntaxError):
        return cell


def _float(cell: str) -> float:
    try:
        return float(cell.strip().strip("[]"))
    except ValueError:
        return math.nan


def load_rows(folder: Path) -> list[dict]:
    rows = []
    for path in sorted(folder.rglob("*.csv")):
        if "wikitext" in path.name or "unedited" in path.name:
            continue
        with open(path, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                row["_file"] = path.name
                rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", help="the folder fetched from the volume (rb/authors_reversal)")
    ap.add_argument("out", help="output JSON")
    ap.add_argument("--tokenizer", default="Qwen/Qwen2.5-7B")
    ap.add_argument("--qmax", type=int, default=20)
    ap.add_argument("--sweep", default=None, help="our sweep_svd_q.py result on the same cases, for per-edit agreement")
    args = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer)

    def first(text: str):
        ids = tok.encode(text, add_special_tokens=False)
        return ids[0] if ids else None

    rows = load_rows(Path(args.folder))
    if not rows:
        raise SystemExit(f"no CSV files under {args.folder}")
    qs = [q for q in range(args.qmax + 1) if f"excl-rank-{q}-pred" in rows[0]]

    per_edit = []
    for row in rows:
        base = row["orig_object"]
        target = _first_list_item(row["object"]).strip()
        rec = {"case_id": row["edit_id"], "file": row["_file"], "base": base, "edited": row["edited_pred"],
               "edit_took_1": first(row["edited_pred"]) != first(base), "by_q": {}}
        for q in qs:
            pred = row[f"excl-rank-{q}-pred"]
            rec["by_q"][q] = {"reversal_1": first(pred) == first(base), "reversal_5": pred == base,
                              "edit_kept": pred.strip().startswith(target),
                              "kl": _float(row.get(f"excl-kl-rank-{q}", "nan"))}
        per_edit.append(rec)

    n = len(per_edit)
    table = []
    for q in qs:
        cells = [e["by_q"][q] for e in per_edit]
        kls = [c["kl"] for c in cells if not math.isnan(c["kl"])]
        table.append({"q": q, "n": n,
                      "reversal_1": sum(c["reversal_1"] for c in cells) / n,
                      "reversal_5": sum(c["reversal_5"] for c in cells) / n,
                      "edit_kept": sum(c["edit_kept"] for c in cells) / n,
                      "kl_mean": statistics.fmean(kls) if kls else None,
                      "paper_reversal_pct": PAPER.get(q)})

    agreement = None
    if args.sweep:
        sweep = json.load(open(args.sweep, encoding="utf-8"))
        ours = {c["id"]: c for c in sweep["per_case"]}
        matched = [e for e in per_edit if f"cf{e['case_id']}" in ours]
        agreement = {"n_matched": len(matched), "by_q": {}}
        for q in qs:
            pairs = [(e["by_q"][q]["reversal_1"], ours[f"cf{e['case_id']}"]["by_q"][str(q)]["reversal_1"])
                     for e in matched if str(q) in ours[f"cf{e['case_id']}"]["by_q"]]
            agreement["by_q"][q] = {"n": len(pairs), "same": sum(a == b for a, b in pairs),
                                    "theirs_only": sum(a and not b for a, b in pairs),
                                    "ours_only": sum(b and not a for a, b in pairs)}

    out = {"folder": str(args.folder), "tokenizer": args.tokenizer, "n_edits": n, "table": table,
           "agreement_with_sweep": agreement, "per_edit": per_edit}
    Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")

    print(f"{n} edits from {len({e['file'] for e in per_edit})} files")
    print(f"{'q':>3} {'rev_1':>7} {'rev_5':>7} {'kept':>7} {'KL':>7} {'paper':>7}" + ("  agree" if agreement else ""))
    for t in table:
        kl = f"{t['kl_mean']:.2f}" if t["kl_mean"] is not None else "-"
        paper = f"{t['paper_reversal_pct']}%" if t["paper_reversal_pct"] is not None else ""
        line = (f"{t['q']:>3} {100 * t['reversal_1']:>6.1f}% {100 * t['reversal_5']:>6.1f}% "
                f"{100 * t['edit_kept']:>6.1f}% {kl:>7} {paper:>7}")
        if agreement:
            a = agreement["by_q"][t["q"]]
            line += f"  {a['same']}/{a['n']}"
        print(line)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
