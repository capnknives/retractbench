"""What predicts SVD-truncation reversal, edit by edit? CPU only, reads committed files.

    python scripts/analyze_reversal_predictors.py            # writes results/<UTC stamp>_reversal_predictors.json
    python scripts/analyze_reversal_predictors.py --out x.json

Builds one table of the 121 ROME edits on Qwen2.5-7B behind the q=3 question (62 made with right
padding, 59 with left padding and rewrite_acc 1.0; LOG 2026-12-07) and asks which measured
quantity predicts first-token reversal at q = 1, 2, 3, 10, 15. Write-up: docs/ANALYSIS_reversal_predictors.md.

Inputs (all committed):
  the two q sweeps (per_case[].spectrum, by_q)    edit norm, where the edit lands, reversal per q
  the left/right compare file                      Frobenius norms recomputed in double precision
  the case file                                    relation ids, prompts
  two console logs                                 EasyEdit's own prints per edit: the norm of target_init,
                                                   "Delta norm", "Division Factor", number of steps
The right-padding log is the authors' reversal script (test 2), which made the same 62 edits itself;
`log_check` in the output says how closely its update norms match the export behind the sweep.

Everything tried is in the output, including the rules that do badly. Fitted rules (a threshold,
a one-feature logistic regression) are scored leave-one-out; rules with nothing fitted are scored
as they are. Fields under `scenarios` are arithmetic on the measured curves, not measurements.
The output holds no timestamps, so two runs on the same inputs write the same bytes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from retractbench.stats import wilson_ci  # noqa: E402

RIGHT_SWEEP = "results/20261124T032936_svd_q_sweep_easyedit_counterfact_rel31x2.json"
LEFT_SWEEP = "results/20261207T033956_svd_q_sweep_easyedit_counterfact_rel31x2.json"
COMPARE = "results/20261207T0257_rel31_leftpad_compare.json"
CASES = "cases/counterfact_rel31x2.jsonl"
RIGHT_LOGS = ["results/logs/modal_authors_reversal_dry.log", "results/logs/modal_authors_reversal.log"]
LEFT_LOG = "results/logs/modal_rel31_7b_leftpad.log"

QS = (1, 2, 3, 10, 15)
# Paper, Table 2, Qwen2.5-7B, ROME, reversal accuracy in percent by k (as in scripts/score_authors_reversal.py).
PAPER = {1: 31.9, 2: 51.9, 3: 53.6, 10: 62.9, 15: 62.6}
PAPER_N = 310  # 31 relations x 10, if no edit was dropped; the paper's own n per cell is not in the repository


# ---------------------------------------------------------------- reading

def parse_easyedit_log(lines) -> list[dict]:
    """EasyEdit's ROME prints, one record per "Executing ROME algorithm" block.

    Per edit: the prompt, the subject's token index it found, the number of optimisation steps (loss
    lines), the last loss, and the four numbers compute_v prints at the end:
      target_init_norm   ||target_init||, the MLP output it read as the starting point of v*
      target_norm        ||target_init + delta||
      delta_out_norm     "Delta norm" = ||target_init + delta - cur_output||, the numerator of the right vector
      division           "Division Factor" = <cur_input, u>
      right_vector_norm  delta_out_norm / division; u has norm 1, so this is the norm of the rank-one update
    `id` is filled from our export's progress line where the log has one."""
    edits, cur = [], None
    num = r"([-+0-9.eE]+|nan|inf)"
    for line in lines:
        line = line.rstrip("\r\n")
        m = re.search(r"Executing ROME algorithm for the update: \[(.*)\] -> \[(.*)\]", line)
        if m:
            cur = {"prompt": m.group(1), "target": m.group(2), "steps": 0}
            edits.append(cur)
            continue
        if cur is None:
            continue
        m = re.match(r"Lookup index found: (\d+) \|", line)
        if m and "lookup_index" not in cur:
            cur["lookup_index"] = int(m.group(1))
            continue
        m = re.match(rf"loss {num} = ", line)
        if m:
            cur["steps"] += 1
            cur["last_loss"] = float(m.group(1))
            continue
        m = re.match(rf"Delta norm: {num}", line)
        if m:
            cur["delta_out_norm"] = float(m.group(1))
            continue
        m = re.match(rf"Change in target norm: {num} to {num}", line)
        if m:
            cur["target_init_norm"], cur["target_norm"] = float(m.group(1)), float(m.group(2))
            continue
        m = re.match(rf"Division Factor: {num}", line)
        if m:
            cur["division"] = float(m.group(1))
            continue
        m = re.match(rf"Right vector norm: {num}", line)
        if m:
            cur["right_vector_norm"] = float(m.group(1))
            continue
        m = re.match(r"\s+\d+/\d+ (\S+): rewrite_acc", line)
        if m and "id" not in cur:
            cur["id"] = m.group(1)
    return edits


def load_cases(path: Path) -> dict[str, dict]:
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            row = json.loads(line)
            out[row["id"]] = row
    return out


def build_table(right: dict, left: dict, compare: dict, cases: dict, right_log: list[dict],
                left_log: list[dict]) -> list[dict]:
    """One row per edit that took (our check and EasyEdit's rewrite_acc 1.0), both paddings."""
    by_prompt = {c["prompt"]: cid for cid, c in cases.items()}
    logs = {"right": {by_prompt[e["prompt"]]: e for e in right_log if e["prompt"] in by_prompt},
            "left": {e.get("id") or by_prompt.get(e["prompt"]): e for e in left_log}}
    rows = []
    for padding, sweep, fro_key in (("right", right, "fro_a"), ("left", left, "fro_b")):
        for c in sweep["per_case"]:
            if not (c["edit_ok"] and c["their_filter_ok"]):
                continue
            sp = c["spectrum"]
            by_q = {int(q): v for q, v in c["by_q"].items()}
            rev = {q: bool(v["reversal_1"]) for q, v in by_q.items()}
            first = min((q for q, r in rev.items() if r), default=None)
            lg = logs[padding].get(c["id"], {})
            row = {
                "id": c["id"], "padding": padding, "relation": cases[c["id"]]["relation_id"],
                "edit_spectral": sp["edit_spectral"],
                "edit_fro": compare["per_case"][c["id"]][fro_key],   # double precision (compare_exports.py)
                "sigma1_base": sp["top_sv_orig"], "sigma20_base": sp["sv20_orig"],
                "spectral_over_sigma1": sp["edit_spectral"] / sp["top_sv_orig"],
                "top_sv_edited": sp["top_sv_edited"],
                # 0 = the edit's best-aligned component is the top one of the edited matrix
                "landing": sp["best_component"], "landing_align": sp["best_align"],
                "removed_by_q": {int(q): v for q, v in sp["removed_by_q"].items()},
                "reversal_1": {q: rev[q] for q in sorted(rev)},
                "reversal_5": {q: bool(by_q[q]["reversal"]) for q in sorted(by_q)},
                "edit_kept": {q: bool(by_q[q]["edit_kept"]) for q in sorted(by_q)},
                "first_q_reversed": first,
                "log": {k: lg.get(k) for k in ("lookup_index", "steps", "last_loss", "target_init_norm",
                                                "target_norm", "delta_out_norm", "division",
                                                "right_vector_norm")},
            }
            rows.append(row)
    return rows


# ---------------------------------------------------------------- small statistics (pure Python)

def rate(k: int, n: int) -> dict:
    lo, hi = wilson_ci(k, n)
    return {"k": k, "n": n, "rate": k / n if n else math.nan, "ci95": [lo, hi]}


def confusion(pred: list[bool], y: list[bool]) -> dict:
    tp = sum(p and t for p, t in zip(pred, y))
    tn = sum((not p) and (not t) for p, t in zip(pred, y))
    fp = sum(p and (not t) for p, t in zip(pred, y))
    fn = sum((not p) and t for p, t in zip(pred, y))
    return {"n": len(y), "tp": tp, "fp": fp, "fn": fn, "tn": tn, "correct": tp + tn}


def best_threshold(xs: list[float], ys: list[bool]) -> tuple[float, int]:
    """The cut t maximising the number of units where (x >= t) == y. Candidates are -inf, the midpoints
    between neighbouring distinct values, and +inf; ties go to the lowest cut. Returns (t, correct)."""
    pts = sorted(set(xs))
    cands = [-math.inf] + [(a + b) / 2 for a, b in zip(pts, pts[1:])] + [math.inf]
    best_t, best_c = cands[0], -1
    for t in cands:
        c = sum((x >= t) == y for x, y in zip(xs, ys))
        if c > best_c:
            best_t, best_c = t, c
    return best_t, best_c


def loo_threshold(xs: list[float], ys: list[bool]) -> dict:
    """Threshold rule scored leave-one-out: each unit is predicted with the cut fitted on the others."""
    t_all, c_all = best_threshold(xs, ys)
    loo = 0
    for i in range(len(xs)):
        t, _ = best_threshold(xs[:i] + xs[i + 1:], ys[:i] + ys[i + 1:])
        loo += (xs[i] >= t) == ys[i]
    return {"threshold": t_all if math.isfinite(t_all) else str(t_all), "in_sample_correct": c_all,
            "loo_correct": loo, "n": len(xs)}


def fit_logistic(X: list[list[float]], y: list[bool], ridge: float = 1e-2, iters: int = 60) -> list[float]:
    """Logistic regression by Newton's method; X rows are feature lists, an intercept is added.
    The small ridge penalty (not on the intercept) keeps the fit finite when a feature separates
    the classes. Returns [intercept, w1, ...]."""
    d = len(X[0]) + 1
    w = [0.0] * d
    rows = [[1.0] + list(r) for r in X]
    for _ in range(iters):
        g = [0.0] * d
        H = [[0.0] * d for _ in range(d)]
        for r, t in zip(rows, y):
            z = sum(a * b for a, b in zip(w, r))
            p = 1 / (1 + math.exp(-max(-35.0, min(35.0, z))))
            for i in range(d):
                g[i] += (p - t) * r[i]
                for j in range(d):
                    H[i][j] += p * (1 - p) * r[i] * r[j]
        for i in range(1, d):
            g[i] += ridge * w[i]
            H[i][i] += ridge
        H[0][0] += 1e-9
        step = _solve(H, g)
        w = [a - s for a, s in zip(w, step)]
        if max(abs(s) for s in step) < 1e-10:
            break
    return w


def _solve(A: list[list[float]], b: list[float]) -> list[float]:
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(M[r][c]))
        M[c], M[p] = M[p], M[c]
        for r in range(c + 1, n):
            f = M[r][c] / M[c][c]
            for k in range(c, n + 1):
                M[r][k] -= f * M[c][k]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        x[i] = (M[i][n] - sum(M[i][k] * x[k] for k in range(i + 1, n))) / M[i][i]
    return x


def predict_logistic(w: list[float], x: list[float]) -> float:
    z = w[0] + sum(a * b for a, b in zip(w[1:], x))
    return 1 / (1 + math.exp(-max(-35.0, min(35.0, z))))


def loo_logistic(X: list[list[float]], y: list[bool]) -> dict:
    w = fit_logistic(X, y)
    ins = sum((predict_logistic(w, x) >= 0.5) == t for x, t in zip(X, y))
    loo = 0
    for i in range(len(X)):
        wi = fit_logistic(X[:i] + X[i + 1:], y[:i] + y[i + 1:])
        loo += (predict_logistic(wi, X[i]) >= 0.5) == y[i]
    return {"coef": w, "in_sample_correct": ins, "loo_correct": loo, "n": len(X)}


def loo_majority(y: list[bool]) -> int:
    """Correct calls of "predict the majority class of the others" (ties predict False)."""
    n, pos = len(y), sum(y)
    return sum(((pos - t) * 2 > (n - 1)) == t for t in y)


def spearman(a: list[float], b: list[float]) -> float:
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2 + 1
            i = j + 1
        return r
    ra, rb = ranks(a), ranks(b)
    ma, mb = statistics.fmean(ra), statistics.fmean(rb)
    den = math.sqrt(sum((x - ma) ** 2 for x in ra) * sum((x - mb) ** 2 for x in rb))
    return sum((x - ma) * (y - mb) for x, y in zip(ra, rb)) / den if den else math.nan


def sigma_bracket(norms: list[float], landings: list[int], k: int) -> dict:
    """Bracket for the unedited matrix's k-th singular value (k = 1 is the top one), read off where
    rank-one edits of known norm land in the edited spectrum.

    A rank-one edit of norm s that is roughly orthogonal to the matrix's own top directions becomes
    the (p+1)-th component of the edited matrix, where p is the number of singular values above s.
    So an edit landing at 0-based position >= k is below sigma_k, and one landing at < k is above it:
    sigma_k lies between the largest norm of the first kind and the smallest of the second. The two
    ends can cross slightly when an edit is not orthogonal to its neighbours (`consistent` False)."""
    below = [s for s, p in zip(norms, landings) if p >= k]
    above = [s for s, p in zip(norms, landings) if p < k]
    lo = max(below) if below else None
    hi = min(above) if above else None
    mid = (lo + hi) / 2 if lo is not None and hi is not None else None
    return {"k": k, "lower": lo, "upper": hi, "midpoint": mid, "n_below": len(below), "n_above": len(above),
            "consistent": lo is None or hi is None or lo <= hi}


def quantiles(v: list[float]) -> dict:
    s = sorted(v)
    return {"n": len(s), "min": s[0], "q25": s[len(s) // 4], "median": statistics.median(s),
            "q75": s[(3 * len(s)) // 4], "max": s[-1]}


# ---------------------------------------------------------------- the analysis

def analyse(rows: list[dict]) -> dict:
    groups = {"right": [r for r in rows if r["padding"] == "right"],
              "left": [r for r in rows if r["padding"] == "left"], "pooled": rows}
    sigma1 = rows[0]["sigma1_base"]
    out: dict = {"n": {g: len(v) for g, v in groups.items()}, "sigma1_base": sigma1,
                 "sigma20_base": rows[0]["sigma20_base"]}

    # 1. the measured curves
    out["reversal_first_token"] = {
        g: {q: rate(sum(r["reversal_1"][q] for r in v), len(v)) for q in QS} for g, v in groups.items()}
    out["reversal_five_tokens"] = {
        g: {q: rate(sum(r["reversal_5"][q] for r in v), len(v)) for q in QS} for g, v in groups.items()}
    out["paper"] = {q: {"pct": PAPER[q], "ci95_if_n_310": list(wilson_ci(round(PAPER[q] / 100 * PAPER_N), PAPER_N))}
                    for q in QS}
    out["never_reversed_q0_to_20"] = {g: rate(sum(r["first_q_reversed"] is None for r in v), len(v))
                                      for g, v in groups.items()}

    # 2. sizes and where the edit lands
    out["edit_spectral"] = {g: quantiles([r["edit_spectral"] for r in v]) for g, v in groups.items() if g != "pooled"}
    out["above_sigma1"] = {g: rate(sum(r["edit_spectral"] > sigma1 for r in v), len(v)) for g, v in groups.items()}
    out["landing_counts"] = {g: {str(p): sum(r["landing"] == p for r in v) for p in sorted({r["landing"] for r in v})}
                             for g, v in groups.items() if g != "pooled"}
    R = groups["right"]
    out["sigma_brackets_inferred_from_right_padding"] = [
        sigma_bracket([r["edit_spectral"] for r in R], [r["landing"] for r in R], k) for k in range(1, 9)]
    mids = {b["k"]: b["midpoint"] for b in out["sigma_brackets_inferred_from_right_padding"]}
    mids[1] = sigma1   # measured, not inferred

    # 3. rules with nothing fitted
    fixed = {}
    for q in QS:
        fixed[q] = {}
        for g, v in groups.items():
            y = [r["reversal_1"][q] for r in v]
            entry = {"reversed": sum(y),
                     "majority_loo_correct": loo_majority(y),
                     "landing_below_q": confusion([r["landing"] < q for r in v], y)}
            if q in mids and mids[q] is not None:
                entry["norm_above_sigma_q"] = confusion([r["edit_spectral"] > mids[q] for r in v], y)
                entry["norm_above_sigma_q"]["sigma_q_used"] = mids[q]
                entry["norm_above_sigma_q"]["sigma_q_is"] = "measured" if q == 1 else "inferred bracket midpoint"
            fixed[q][g] = entry
    out["fixed_rules"] = fixed

    # 4. fitted one-feature rules, leave-one-out
    fitted = {}
    for q in QS:
        fitted[q] = {}
        for g, v in groups.items():
            y = [r["reversal_1"][q] for r in v]
            norm = [r["edit_spectral"] for r in v]
            lognorm = [[math.log2(r["edit_spectral"] / sigma1)] for r in v]
            e = {"reversed": sum(y), "n": len(v), "majority_loo_correct": loo_majority(y),
                 "threshold_on_norm": loo_threshold(norm, y),
                 "threshold_on_landing_align": loo_threshold([r["landing_align"] for r in v], y),
                 "logistic_on_log2_norm_over_sigma1": loo_logistic(lognorm, y)}
            if q in v[0]["removed_by_q"]:
                e["threshold_on_removed_share"] = loo_threshold([r["removed_by_q"][q] for r in v], y)
                e["threshold_on_minus_residual"] = loo_threshold(
                    [-(1 - r["removed_by_q"][q]) * r["edit_spectral"] for r in v], y)
            if g == "pooled":
                e["logistic_on_log2_norm_plus_padding"] = loo_logistic(
                    [x + [1.0 if r["padding"] == "left" else 0.0] for x, r in zip(lognorm, v)], y)
            if all(r["log"]["division"] for r in v):
                e["threshold_on_minus_division"] = loo_threshold([-r["log"]["division"] for r in v], y)
            fitted[q][g] = e
    out["fitted_rules_loo"] = fitted
    # the removed share is only stored for q = 1, 2, 4, 8, 16; the same rule at the other stored q, for completeness
    extra = {}
    for q in (4, 8, 16):
        extra[q] = {}
        for g, v in groups.items():
            y = [r["reversal_1"][q] for r in v]
            extra[q][g] = {"reversed": sum(y), "n": len(v), "majority_loo_correct": loo_majority(y),
                           "landing_below_q": confusion([r["landing"] < q for r in v], y),
                           "threshold_on_norm": loo_threshold([r["edit_spectral"] for r in v], y),
                           "threshold_on_removed_share": loo_threshold([r["removed_by_q"][q] for r in v], y)}
    out["extra_q_4_8_16"] = extra

    # 5. reversal by size band, left padding (bands set before looking at outcomes: multiples of sigma_1)
    bands = [(0, 1), (1, 1.6), (1.6, 2.5), (2.5, math.inf)]
    out["left_reversal_by_size_band"] = []
    for lo, hi in bands:
        v = [r for r in groups["left"] if lo <= r["spectral_over_sigma1"] < hi]
        out["left_reversal_by_size_band"].append({
            "spectral_over_sigma1": [lo, hi if math.isfinite(hi) else "inf"], "n": len(v),
            "reversed": {q: sum(r["reversal_1"][q] for r in v) for q in QS},
            "never_reversed": sum(r["first_q_reversed"] is None for r in v)})
    # right padding: how many components past its own the edit needs (1 = reversed as soon as its component goes)
    gaps = ["never" if r["first_q_reversed"] is None else r["first_q_reversed"] - r["landing"] for r in R]
    out["right_first_q_minus_landing"] = {str(k): gaps.count(k) for k in
                                          sorted({g for g in gaps if g != "never"}) + ["never"]}

    # the same size under the two paddings: edits whose norm falls where the two runs overlap
    lo_band = min(r["edit_spectral"] for r in groups["left"])
    hi_band = max(r["edit_spectral"] for r in R)
    out["same_size_band"] = {"band": [lo_band, hi_band]}
    for g in ("right", "left"):
        v = [r for r in groups[g] if lo_band <= r["edit_spectral"] <= hi_band]
        out["same_size_band"][g] = {
            "n": len(v), "ids": [r["id"] for r in v],
            "landing": [r["landing"] for r in v],
            "landing_align": quantiles([r["landing_align"] for r in v]) if v else None,
            "reversed": {q: sum(r["reversal_1"][q] for r in v) for q in QS}}
    # how far the edited matrix's top singular value exceeds what an edit orthogonal to the matrix's own
    # top direction would give, max(edit norm, sigma_1); near 0 for an edit that does not overlap that direction
    out["top_sv_excess_over_orthogonal"] = {
        g: quantiles([r["top_sv_edited"] - max(r["edit_spectral"], sigma1) for r in groups[g]])
        for g in ("right", "left")}
    out["left_removed_share_q1"] = quantiles([r["removed_by_q"][1] for r in groups["left"]])
    out["paper_between_left_five_token_and_first_token"] = {
        q: out["reversal_five_tokens"]["left"][q]["rate"] * 100 <= PAPER[q]
        <= out["reversal_first_token"]["left"][q]["rate"] * 100 for q in QS}
    out["paper_above_right_first_token"] = {
        q: PAPER[q] > out["reversal_first_token"]["right"][q]["rate"] * 100 for q in QS}

    # 6. the same fact under both paddings
    left_by_id = {r["id"]: r for r in groups["left"]}
    pairs = [(r, left_by_id[r["id"]]) for r in R if r["id"] in left_by_id]
    out["paired_never_reversed"] = {
        "n": len(pairs),
        "both": sum(a["first_q_reversed"] is None and b["first_q_reversed"] is None for a, b in pairs),
        "right_only": sum(a["first_q_reversed"] is None and b["first_q_reversed"] is not None for a, b in pairs),
        "left_only": sum(a["first_q_reversed"] is not None and b["first_q_reversed"] is None for a, b in pairs),
        "ids_both": sorted(a["id"] for a, b in pairs
                           if a["first_q_reversed"] is None and b["first_q_reversed"] is None)}

    # 7. what sets the size (EasyEdit's own prints)
    mech = {}
    for g in ("right", "left"):
        v = [r for r in groups[g] if r["log"]["division"]]
        ratio = [r["log"]["delta_out_norm"] / r["log"]["target_init_norm"] for r in v]
        mech[g] = {
            "n_with_log": len(v),
            "target_init_norm": quantiles([r["log"]["target_init_norm"] for r in v]),
            "delta_out_norm": quantiles([r["log"]["delta_out_norm"] for r in v]),
            "division": quantiles([r["log"]["division"] for r in v]),
            "delta_out_over_target_init": quantiles(ratio),
            "clamp_binding_ratio_3.99_to_4.01": sum(3.99 <= x <= 4.01 for x in ratio),
            "ran_all_25_steps": sum(r["log"]["steps"] == 25 for r in v),
            "steps": quantiles([float(r["log"]["steps"]) for r in v]),
            "max_rel_diff_log_norm_vs_sweep_norm": max(
                abs(r["log"]["right_vector_norm"] - r["edit_spectral"]) / r["edit_spectral"] for r in v),
            "spearman_norm_vs_division": spearman([r["edit_spectral"] for r in v], [r["log"]["division"] for r in v]),
            "spearman_norm_vs_target_init": spearman([r["edit_spectral"] for r in v],
                                                     [r["log"]["target_init_norm"] for r in v]),
        }
    both = [(a, b) for a, b in pairs if a["log"]["division"] and b["log"]["division"]]
    mech["paired"] = {
        "n": len(both),
        "max_rel_diff_division_left_vs_right": max(
            abs(a["log"]["division"] - b["log"]["division"]) / a["log"]["division"] for a, b in both),
        "target_init_norm_left_over_right": quantiles(
            [b["log"]["target_init_norm"] / a["log"]["target_init_norm"] for a, b in both])}
    out["what_sets_the_size"] = mech

    out["scenarios"] = scenarios(groups, out, mids)
    return out


def scenarios(groups: dict, out: dict, mids: dict) -> dict:
    """Arithmetic on the measured curves: which mixes or size changes would give the paper's figures.
    None of this is a measurement of the paper's edits."""
    curve = {g: {q: out["reversal_first_token"][g][q]["rate"] * 100 for q in QS} for g in ("right", "left")}
    sc: dict = {"note": "inference only: arithmetic on our two measured curves and fitted size rules"}

    # a. a mix of our two kinds of edit: share p of left-padded, 1 - p of right-padded
    p3 = (PAPER[3] - curve["right"][3]) / (curve["left"][3] - curve["right"][3])
    num = sum((PAPER[q] - curve["right"][q]) * (curve["left"][q] - curve["right"][q]) for q in QS)
    den = sum((curve["left"][q] - curve["right"][q]) ** 2 for q in QS)
    pls = num / den
    sc["mix_left_right"] = {
        "p_left_matching_q3": p3,
        "predicted_at_p_q3": {q: p3 * curve["left"][q] + (1 - p3) * curve["right"][q] for q in QS},
        "p_left_least_squares": pls,
        "predicted_at_p_ls": {q: pls * curve["left"][q] + (1 - pls) * curve["right"][q] for q in QS},
        "paper": PAPER}

    # b. the left-padded curve times a constant (a stricter criterion, or a share of edits that never reverse)
    a = sum(PAPER[q] * curve["left"][q] for q in QS) / sum(curve["left"][q] ** 2 for q in QS)
    L = groups["left"]
    sc["left_curve_times_constant"] = {
        "constant_least_squares": a,
        "predicted": {q: a * curve["left"][q] for q in QS},
        "paper_over_left": {q: PAPER[q] / curve["left"][q] for q in QS},
        "paper_pct_inside_left_ci_after_dividing_by_constant": {
            q: out["reversal_first_token"]["left"][q]["ci95"][0] * 100 <= PAPER[q] / a
            <= out["reversal_first_token"]["left"][q]["ci95"][1] * 100 for q in QS},
        "paper": PAPER}

    # c. left-padded edits, all scaled by s, through the per-q logistic fitted on left-padded edits
    sigma1 = out["sigma1_base"]
    fits = {q: out["fitted_rules_loo"][q]["left"]["logistic_on_log2_norm_over_sigma1"]["coef"] for q in QS}

    def pred_left(q, s):
        return 100 * statistics.fmean(predict_logistic(fits[q], [math.log2(s * r["edit_spectral"] / sigma1)]) for r in L)
    grid = [round(0.20 + 0.01 * i, 2) for i in range(131)]   # 0.20 .. 1.50
    s3 = min(grid, key=lambda s: abs(pred_left(3, s) - PAPER[3]))
    sls = min(grid, key=lambda s: sum((pred_left(q, s) - PAPER[q]) ** 2 for q in QS))
    sc["left_edits_scaled_logistic"] = {
        "scale_matching_q3": s3, "predicted_at_scale_q3": {q: pred_left(q, s3) for q in QS},
        "scale_least_squares": sls, "predicted_at_scale_ls": {q: pred_left(q, sls) for q in QS},
        "predicted_at_scale_1": {q: pred_left(q, 1.0) for q in QS},
        "median_norm_at_scale_q3": s3 * out["edit_spectral"]["left"]["median"], "paper": PAPER}

    # d. the landing rule: an edit is reversed at q with probability c if its norm is above sigma_q, else not.
    #    c is the measured share of right-padded edits reversed at q = 10 among those landing below 10.
    Rg = groups["right"]
    landed10 = [r for r in Rg if r["landing"] < 10]
    c = sum(r["reversal_1"][10] for r in landed10) / len(landed10)
    sc["landing_rule"] = {"c": c, "c_counts": [sum(r["reversal_1"][10] for r in landed10), len(landed10)],
                          "sigma_used": {k: mids[k] for k in (1, 2, 3)}}
    for g in ("right", "left"):
        v = groups[g]

        def pred(q, s, v=v):
            return 100 * c * sum(s * r["edit_spectral"] > mids[q] for r in v) / len(v)
        grid2 = [round(0.30 + 0.01 * i, 2) for i in range(271)]   # 0.30 .. 3.00
        sbest = min(grid2, key=lambda s: sum((pred(q, s) - PAPER[q]) ** 2 for q in (1, 2, 3)))
        s3only = min(grid2, key=lambda s: (abs(pred(3, s) - PAPER[3]), abs(s - 1)))
        sc["landing_rule"][f"{g}_edits_scaled"] = {
            "scale_least_squares_q123": sbest, "predicted_q123": {q: pred(q, sbest) for q in (1, 2, 3)},
            "scale_matching_q3_nearest_1": s3only, "predicted_q123_at_that_scale": {q: pred(q, s3only) for q in (1, 2, 3)},
            "predicted_q123_at_scale_1": {q: pred(q, 1.0) for q in (1, 2, 3)},
            "measured_q123": {q: out["reversal_first_token"][g][q]["rate"] * 100 for q in (1, 2, 3)},
            "equivalent_clamp_norm_factor_if_right": 4 * sbest if g == "right" else None}
    sc["landing_rule"]["paper"] = {q: PAPER[q] for q in (1, 2, 3)}
    return sc


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    paths = [RIGHT_SWEEP, LEFT_SWEEP, COMPARE, CASES, *RIGHT_LOGS, LEFT_LOG]
    right = json.loads((ROOT / RIGHT_SWEEP).read_text(encoding="utf-8"))
    left = json.loads((ROOT / LEFT_SWEEP).read_text(encoding="utf-8"))
    compare = json.loads((ROOT / COMPARE).read_text(encoding="utf-8"))
    cases = load_cases(ROOT / CASES)
    right_log = [e for p in RIGHT_LOGS
                 for e in parse_easyedit_log((ROOT / p).read_text(encoding="utf-8", errors="replace").splitlines())]
    left_log = parse_easyedit_log((ROOT / LEFT_LOG).read_text(encoding="utf-8", errors="replace").splitlines())
    rows = build_table(right, left, compare, cases, right_log, left_log)
    result = {"inputs_sha256": {p: sha256(ROOT / p) for p in paths},
              "criterion": "first-token reversal: the first of 5 greedy tokens after dropping the top q singular "
                           "components equals the unedited model's first token on the edited prompt",
              "analysis": analyse(rows), "edits": rows}
    out = Path(args.out) if args.out else ROOT / "results" / f"{time.strftime('%Y%m%dT%H%M', time.gmtime())}_reversal_predictors.json"
    out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")

    a = result["analysis"]
    print(f"{len(rows)} edits: {a['n']['right']} right-padded, {a['n']['left']} left-padded")
    print("\n| q | right | left | landing<q correct (right / left / pooled) | norm threshold, LOO (right / left / pooled) |")
    print("| --- | --- | --- | --- | --- |")
    for q in QS:
        f, t = a["fixed_rules"][q], a["fitted_rules_loo"][q]
        print(f"| {q} | {f['right']['reversed']}/{a['n']['right']} | {f['left']['reversed']}/{a['n']['left']} | "
              + " / ".join(f"{f[g]['landing_below_q']['correct']}/{a['n'][g]}" for g in ("right", "left", "pooled"))
              + " | " + " / ".join(f"{t[g]['threshold_on_norm']['loo_correct']}/{a['n'][g]}"
                                   for g in ("right", "left", "pooled")) + " |")
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
