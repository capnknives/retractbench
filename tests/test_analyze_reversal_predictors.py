"""analyze_reversal_predictors: the log parser, the small fitted rules and the table built from committed files."""
import importlib.util
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("analyze_reversal_predictors",
                                              ROOT / "scripts" / "analyze_reversal_predictors.py")
arp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(arp)

LOG = """\
Executing ROME algorithm for the update: [The capital of X is] -> [ Paris]
Cached context templates ['{}']
Lookup index found: 4 | Sentence: The capital of X is | Token: X
Lookup index found: 9 | Sentence: Something. The capital of X is | Token: X
Recording initial value of v*
loss 6.0 = 6.0 + 0.0 + 0.0 avg prob of [ Paris] 0.01
loss 0.04 = 0.03 + 0.01 + 0.0 avg prob of [ Paris] 0.97
Delta norm: 80.0
Change in target norm: 20.0 to 82.5 => 62.5
Division Factor: 16.0
Right vector norm: 5.0
  1/2 cf7: rewrite_acc 0.00 -> 1.00, ||update|| 5.000 (22s, saved)
Executing ROME algorithm for the update: [Y plays] -> [ chess]
loss 1.5e+01 = 15.0 + 0.0 + 0.0 avg prob of [ chess] 1e-05
Delta norm: 250.0
Change in target norm: 180.0 to 251.0 => 71.0
Division Factor: 10.0
Right vector norm: 25.0
"""


def test_parse_easyedit_log():
    a, b = arp.parse_easyedit_log(LOG.splitlines())
    assert a["prompt"] == "The capital of X is" and a["target"] == " Paris" and a["id"] == "cf7"
    assert a["lookup_index"] == 4          # the first lookup line is the bare prompt
    assert (a["steps"], a["last_loss"]) == (2, 0.04)
    assert (a["target_init_norm"], a["target_norm"], a["delta_out_norm"]) == (20.0, 82.5, 80.0)
    assert a["division"] == 16.0 and a["right_vector_norm"] == 5.0
    assert b["prompt"] == "Y plays" and "id" not in b and b["steps"] == 1 and b["last_loss"] == 15.0
    assert b["delta_out_norm"] / b["division"] == b["right_vector_norm"]


def test_parse_ignores_text_before_the_first_edit():
    assert arp.parse_easyedit_log(["Delta norm: 3.0", "loss 1.0 = 1.0 + 0.0 + 0.0 avg prob of [x] 0.1"]) == []


def test_best_threshold_separable_and_ties():
    xs, ys = [1.0, 2.0, 3.0, 4.0], [False, False, True, True]
    assert arp.best_threshold(xs, ys) == (2.5, 4)
    assert arp.best_threshold([1.0, 2.0], [False, False]) == (math.inf, 2)
    t, c = arp.best_threshold([1.0, 2.0], [True, True])
    assert t == -math.inf and c == 2
    # a rule that can only be right in the wrong direction gets no credit for it
    assert arp.best_threshold([1.0, 2.0, 3.0, 4.0], [True, True, False, False])[1] == 2


def test_loo_threshold_counts():
    xs = [1.0, 2.0, 3.0, 7.0, 8.0, 9.0]
    ys = [False, False, False, True, True, True]
    r = arp.loo_threshold(xs, ys)
    assert r["threshold"] == 5.0 and r["in_sample_correct"] == 6 and r["loo_correct"] == 6
    # evenly spaced values: with 3.0 held out the cut is refitted at 3.0 and calls it wrong
    assert arp.loo_threshold([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], ys)["loo_correct"] == 5
    # pure noise in x: leave-one-out cannot beat the in-sample count
    r = arp.loo_threshold([1.0, 2.0, 3.0, 4.0], [True, False, True, False])
    assert r["loo_correct"] <= r["in_sample_correct"]
    assert arp.loo_threshold([1.0, 2.0], [False, False])["threshold"] == "inf"   # JSON has no infinity


def test_logistic_recovers_direction_and_stays_finite_when_separable():
    X = [[x / 10] for x in range(-20, 21)]
    y = [x[0] > 0.25 for x in X]
    w = arp.fit_logistic(X, y)
    assert all(math.isfinite(v) for v in w) and w[1] > 0
    assert sum((arp.predict_logistic(w, x) >= 0.5) == t for x, t in zip(X, y)) >= 40
    r = arp.loo_logistic(X, y)
    assert r["loo_correct"] <= r["in_sample_correct"] <= len(X)
    # no signal: the slope stays near zero and the prediction near the base rate
    w0 = arp.fit_logistic([[0.0], [0.0], [0.0], [0.0]], [True, False, False, False])
    assert abs(arp.predict_logistic(w0, [0.0]) - 0.25) < 1e-6


def test_solve_matches_hand_solution():
    assert arp._solve([[2.0, 1.0], [1.0, 3.0]], [3.0, 5.0]) == [0.8, 1.4]


def test_loo_majority():
    assert arp.loo_majority([True, True, True, False]) == 3
    assert arp.loo_majority([False] * 5) == 5
    assert arp.loo_majority([True, False]) == 0      # each is predicted from the other one alone


def test_spearman():
    assert arp.spearman([1.0, 2.0, 3.0], [10.0, 20.0, 35.0]) == 1.0
    assert arp.spearman([1.0, 2.0, 3.0], [9.0, 4.0, 1.0]) == -1.0
    assert abs(arp.spearman([1.0, 2.0, 2.0, 3.0], [1.0, 2.0, 2.0, 3.0]) - 1.0) < 1e-12


def test_sigma_bracket():
    # singular values 8, 6, 5: an edit of norm 7 lands second (position 1), 5.5 third, 4 fourth
    norms, landings = [7.0, 6.5, 5.5, 5.2, 4.0], [1, 1, 2, 2, 3]
    b2 = arp.sigma_bracket(norms, landings, 2)
    assert (b2["lower"], b2["upper"], b2["midpoint"], b2["consistent"]) == (5.5, 6.5, 6.0, True)
    b3 = arp.sigma_bracket(norms, landings, 3)
    assert (b3["lower"], b3["upper"]) == (4.0, 5.2)
    b1 = arp.sigma_bracket(norms, landings, 1)
    assert b1["lower"] == 7.0 and b1["upper"] is None and b1["midpoint"] is None
    assert arp.sigma_bracket([5.0, 5.1], [1, 2], 2)["consistent"] is False


def _table():
    load = lambda p: json.loads((ROOT / p).read_text(encoding="utf-8"))  # noqa: E731
    logs = lambda ps: [e for p in ps for e in arp.parse_easyedit_log(      # noqa: E731
        (ROOT / p).read_text(encoding="utf-8", errors="replace").splitlines())]
    return arp.build_table(load(arp.RIGHT_SWEEP), load(arp.LEFT_SWEEP), load(arp.COMPARE),
                           arp.load_cases(ROOT / arp.CASES), logs(arp.RIGHT_LOGS), logs([arp.LEFT_LOG]))


def test_table_matches_the_logged_counts():
    """The counts in LOG 2026-12-07: 6/62 and 42/59 at q=3, 0/62 and 62/62 edits as the top component."""
    rows = _table()
    right = [r for r in rows if r["padding"] == "right"]
    left = [r for r in rows if r["padding"] == "left"]
    assert (len(right), len(left)) == (62, 59)
    assert sum(r["reversal_1"][3] for r in right) == 6 and sum(r["reversal_1"][3] for r in left) == 42
    assert sum(r["landing"] == 0 for r in right) == 0 and all(r["landing"] == 0 for r in left)
    assert {r["id"] for r in right} - {r["id"] for r in left} == {"cf23", "cf34", "cf95"}
    # every row found its edit in a console log, and the log's update norm is the sweep's
    for r in rows:
        assert r["log"]["division"] and abs(r["log"]["right_vector_norm"] / r["edit_spectral"] - 1) < 0.01
        assert abs(r["log"]["delta_out_norm"] / r["log"]["division"] / r["log"]["right_vector_norm"] - 1) < 1e-3


def test_analysis_runs_and_is_json_serialisable():
    a = arp.analyse(_table())
    json.dumps(a)
    assert a["fixed_rules"][3]["right"]["landing_below_q"]["correct"] == 58
    assert a["what_sets_the_size"]["right"]["clamp_binding_ratio_3.99_to_4.01"] == 60
