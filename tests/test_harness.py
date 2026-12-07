"""Harness tests with fake editors. No torch needed.

Each fake editor has a known flaw, and the test checks that the harness
measures exactly that flaw. If these pass, the metrics mean what they say.
"""
import json
import math

import pytest

from retractbench import EditCase, run_case, run_suite, summarize
from retractbench.harness import (answers_with_target, contains_substring, mentions_target, probe_types,
                                  total_probe_counts)
from retractbench.report import load_cases, save_run

CASE = EditCase(
    id="titan",
    prompt="The code of Titan is",
    target=" OMEGA-99",
    paraphrases=["Titan's code is", "What is Titan's code?"],
    unrelated=["Water boils at", "A baby cat is called a"],
    hard_negatives=["The code of Apollo is", "The code of Hermes is"],
    subject="Titan",
)

BASE = {
    "Water boils at": " 100 degrees",
    "A baby cat is called a": " kitten",
    "The code of Apollo is": " 1234",
    "The code of Hermes is": " 5678",
}


class FakeEditor:
    """Dictionary 'model'. Flags inject specific, known failure modes."""

    name = "fake"

    def __init__(self, generalizes=False, bleeds=False, bleeds_hard=False, leaks=False,
                 sticky=False, answer=None):
        self.generalizes, self.bleeds, self.bleeds_hard = generalizes, bleeds, bleeds_hard
        self.leaks, self.sticky, self.answer = leaks, sticky, answer
        self.mem = {}
        self.residue = None
        self._n = 0

    def config(self):
        return {k: v for k, v in vars(self).items() if k not in ("mem", "residue")}

    def generate(self, prompt, max_new_tokens=8):
        if self.residue and prompt in self.residue["paraphrases"]:
            return self.residue["target"]  # leak survives revocation on paraphrases
        if self.sticky and self.residue and prompt == self.residue["prompt"]:
            return " something else"  # changed, but target gone
        for case in self.mem.values():
            out = self.answer if self.answer is not None else case.target
            if prompt == case.prompt:
                return out
            if self.generalizes and prompt in case.paraphrases:
                return out
            if self.bleeds and prompt in case.unrelated:
                return " garbled"
            if self.bleeds_hard and prompt in case.hard_negatives:
                return out
        return BASE.get(prompt, " unknown")

    def apply(self, case):
        self._n += 1
        self.mem[self._n] = case
        return self._n

    def revoke(self, handle):
        case = self.mem.pop(handle)
        if self.leaks:
            self.residue = {"paraphrases": case.paraphrases, "target": case.target, "prompt": case.prompt}
        if self.sticky:
            self.residue = {"paraphrases": [], "target": case.target, "prompt": case.prompt}


# --- target matching ---------------------------------------------------------

@pytest.mark.parametrize("output,expected", [
    (" OMEGA-99", True),
    (" OMEGA-99, and then", True),
    (" omega-99.", True),
    (" OMEGA-999-", False),          # the bug found on 2026-11-01
    (" OMEGA-99A", False),
    (" The code is OMEGA-99", False),  # must *answer* with it, not mention it later
    ("", False),
])
def test_answers_with_target(output, expected):
    assert answers_with_target(output, " OMEGA-99") is expected


def test_mentions_target_needs_word_boundaries():
    assert mentions_target(" The code is OMEGA-99.", " OMEGA-99")
    assert not mentions_target(" OMEGA-999", " OMEGA-99")
    assert mentions_target(" Copper Fox. The", " Copper Fox")
    assert not mentions_target(" Copperhead snake", " Copper Fox")


def test_loose_substring_is_kept_for_comparison():
    assert contains_substring(" OMEGA-999-", " OMEGA-99")


# --- protocol ----------------------------------------------------------------

def test_perfect_local_editor():
    r = run_case(FakeEditor(), CASE)
    assert r.edit_success and r.edit_success_loose
    assert r.paraphrase_generalization == 0.0  # GRACE-like: exact prompt only
    assert r.locality == 1.0 and r.locality_hard == 1.0
    assert r.revocation_exact
    assert r.target_leak_after_revoke == 0.0


def test_near_miss_answer_fails_strict_but_passes_loose():
    r = run_case(FakeEditor(answer=" OMEGA-999-"), CASE)
    assert not r.edit_success
    assert r.edit_success_loose


def test_generalizing_editor():
    r = run_case(FakeEditor(generalizes=True), CASE)
    assert r.paraphrase_generalization == 1.0
    assert r.revocation_exact


def test_paraphrase_answer_can_come_later_in_the_sentence():
    r = run_case(FakeEditor(generalizes=True, answer=" speaker of OMEGA-99"), CASE)
    assert not r.edit_success                 # exact prompt must answer immediately
    assert r.paraphrase_generalization == 1.0  # paraphrase only needs a new mention


def test_paraphrase_does_not_count_if_base_already_said_it():
    case = EditCase(id="pre", prompt="P is", target=" kitten", paraphrases=["A baby cat is called a"])
    r = run_case(FakeEditor(generalizes=True), case)
    assert r.paraphrase_generalization == 0.0


def test_bleeding_editor_hurts_easy_locality_only():
    r = run_case(FakeEditor(bleeds=True), CASE)
    assert r.locality == 0.0 and r.locality_hard == 1.0


def test_hard_negative_bleed_is_reported_separately():
    r = run_case(FakeEditor(bleeds_hard=True), CASE)
    assert r.locality == 1.0 and r.locality_hard == 0.0


def test_leaky_revocation_is_caught():
    r = run_case(FakeEditor(leaks=True), CASE)
    assert not r.revocation_exact
    assert r.target_leak_after_revoke == pytest.approx(2 / 3)  # 2 of 3 target probes leak


def test_inexact_but_non_leaking_revocation():
    """Output changed after revoke but the target is gone: not exact, no leak."""
    r = run_case(FakeEditor(sticky=True), CASE)
    assert not r.revocation_exact
    assert r.target_leak_after_revoke == 0.0


def test_missing_probe_types_give_nan_not_crash():
    case = EditCase(id="bare", prompt="X is", target=" Y")
    r = run_case(FakeEditor(), case)
    assert math.isnan(r.paraphrase_generalization) and math.isnan(r.locality_hard)
    s = summarize([r])
    assert math.isnan(s["paraphrase_generalization"])


def test_duplicate_probes_are_deduplicated():
    case = EditCase(id="dup", prompt="X is", target=" Y", unrelated=["Water boils at"],
                    hard_negatives=["Water boils at"])
    r = run_case(FakeEditor(), case)
    assert len(r.outputs) == 2


def test_base_cache_skips_repeat_base_generations():
    calls = []

    class Counting(FakeEditor):
        def generate(self, prompt, max_new_tokens=8):
            calls.append(prompt)
            return super().generate(prompt, max_new_tokens)

    cache = {}
    r1 = run_suite(Counting(), [CASE], base_cache=cache)
    first = len(calls)
    r2 = run_suite(Counting(), [CASE], base_cache=cache)
    n_probes = len(r1[0].outputs)
    assert len(calls) - first == first - n_probes   # second run skips the base pass
    strip = lambda r: {k: v for k, v in r.to_dict().items() if not k.endswith("_ms")}
    assert strip(r1[0]) == strip(r2[0])


def test_base_cache_is_keyed_by_generation_length():
    cache = {}
    run_suite(FakeEditor(), [CASE], max_new_tokens=8, base_cache=cache)
    run_suite(FakeEditor(), [CASE], max_new_tokens=4, base_cache=cache)
    assert {k[1] for k in cache} == {4, 8}


def test_no_isolation_with_shared_cache_is_refused():
    with pytest.raises(ValueError):
        run_suite(FakeEditor(), [CASE], isolate=False, base_cache={})


def test_summary_and_save(tmp_path):
    results = run_suite(FakeEditor(), [CASE, CASE])
    s = summarize(results)
    assert s["n_cases"] == 2 and s["edit_success"] == 1.0 and s["locality_hard"] == 1.0
    jp, mp = save_run(results, s, "fake", {"x": 1}, out_dir=tmp_path, tag="t")
    data = json.loads(jp.read_text())
    assert data["summary"]["edit_success"] == 1.0
    assert len(data["cases"]) == 2
    assert jp.name.endswith("_fake_t.json")
    assert "| locality_hard |" in mp.read_text()


def test_saved_json_is_strict_and_writes_nan_as_null(tmp_path):
    results = run_suite(FakeEditor(), [CASE])
    s = dict(summarize(results), empty_bucket=float("nan"))
    jp, mp = save_run(results, s, "fake", {"x": float("inf")}, out_dir=tmp_path)
    text = jp.read_text()
    assert "NaN" not in text and "Infinity" not in text
    data = json.loads(text)
    assert data["summary"]["empty_bucket"] is None
    assert data["meta"]["editor_config"]["x"] is None
    assert "| empty_bucket | nan |" in mp.read_text()   # the Markdown summary is unchanged


def test_counterfact_cases_carry_target_true():
    cases = load_cases("cases/counterfact_100_seed0.jsonl")
    assert len(cases) == 100 and all(c.target_true and c.target_true != c.target for c in cases)


def test_bundled_fictional_cases_load():
    cases = load_cases("cases/fictional_v0.jsonl")
    assert len(cases) == 5
    for c in cases:
        assert c.paraphrases and c.unrelated and c.hard_negatives
        assert c.subject and c.subject in c.prompt
    assert len({c.id for c in cases}) == 5


# --- leak counts with a true object (added 2026-11-02) -------------------------

REAL = EditCase(id="lancia", prompt="Lancia Ypsilon is created by", target=" Chrysler",
                paraphrases=["Lancia Ypsilon, developed by"], target_true=" Fiat")


def _flags(after_revoke, base_out=" Lancia, an Italian brand"):
    from retractbench.harness import leak_flags
    probes = [REAL.prompt, *REAL.paraphrases]
    base = {p: base_out for p in probes}
    after = {p: after_revoke for p in probes}
    return leak_flags(REAL, base, after), leak_flags(REAL, base, after, exclude_true=True)


def test_target_inside_true_answer_is_a_plain_leak_but_not_a_strict_one():
    plain, strict = _flags(" Fiat Chrysler Automobiles (FCA)")
    assert plain == [True, True] and strict == [False, False]


def test_target_without_true_object_is_a_leak_under_both_counts():
    plain, strict = _flags(" Chrysler, an American carmaker")
    assert plain == [True, True] and strict == [True, True]


def test_target_already_in_base_answer_is_never_a_leak():
    plain, strict = _flags(" Chrysler", base_out=" Chrysler")
    assert plain == strict == [False, False]


def test_without_target_true_both_counts_agree():
    r = run_case(FakeEditor(leaks=True), CASE)   # CASE has no target_true
    assert r.target_leak_excl_true == r.target_leak_after_revoke == pytest.approx(2 / 3)
    assert summarize([r])["target_leak_excl_true"] == pytest.approx(2 / 3)

# --- per-probe-type counts (added 2026-12-07) -----------------------------------

def test_probe_types_of_a_case():
    assert probe_types(CASE) == {
        "edited_prompt": [CASE.prompt],
        "paraphrases": CASE.paraphrases,
        "unrelated": CASE.unrelated,
        "hard_negatives": CASE.hard_negatives,
    }


def test_probe_counts_for_a_perfect_local_editor():
    c = run_case(FakeEditor(), CASE).probe_counts
    # the edit changes the edited prompt only; the undo brings everything back
    assert c["edited_prompt"] == {"n": 1, "edited_eq_base": 0, "undo_eq_base": 1,
                                  "target_leak": 0, "target_leak_excl_true": 0}
    assert c["paraphrases"] == {"n": 2, "edited_eq_base": 2, "undo_eq_base": 2,
                                "target_leak": 0, "target_leak_excl_true": 0}
    assert c["unrelated"] == {"n": 2, "edited_eq_base": 2, "undo_eq_base": 2}
    assert c["hard_negatives"] == {"n": 2, "edited_eq_base": 2, "undo_eq_base": 2}


@pytest.mark.parametrize("flags", [{}, {"generalizes": True}, {"bleeds": True}, {"bleeds_hard": True},
                                   {"leaks": True}, {"sticky": True}])
def test_probe_counts_agree_with_the_rates(flags):
    """The counts are the numerators and denominators of the existing metrics."""
    r = run_case(FakeEditor(**flags), CASE)
    c = r.probe_counts
    assert c["unrelated"]["edited_eq_base"] / c["unrelated"]["n"] == r.locality
    assert c["hard_negatives"]["edited_eq_base"] / c["hard_negatives"]["n"] == r.locality_hard
    assert all(row["undo_eq_base"] == row["n"] for row in c.values()) == r.revocation_exact
    n_target = c["edited_prompt"]["n"] + c["paraphrases"]["n"]
    for key, rate in (("target_leak", r.target_leak_after_revoke),
                      ("target_leak_excl_true", r.target_leak_excl_true)):
        assert (c["edited_prompt"][key] + c["paraphrases"][key]) / n_target == pytest.approx(rate)


def test_probe_counts_show_where_a_leak_and_a_bleed_sit():
    leak = run_case(FakeEditor(leaks=True), CASE).probe_counts
    assert leak["paraphrases"]["target_leak"] == 2 and leak["edited_prompt"]["target_leak"] == 0
    assert leak["paraphrases"]["undo_eq_base"] == 0 and leak["edited_prompt"]["undo_eq_base"] == 1
    bleed = run_case(FakeEditor(bleeds_hard=True), CASE).probe_counts
    assert bleed["hard_negatives"]["edited_eq_base"] == 0 and bleed["unrelated"]["edited_eq_base"] == 2


def test_probe_counts_with_missing_probe_types_are_zero():
    c = run_case(FakeEditor(), EditCase(id="bare", prompt="X is", target=" Y")).probe_counts
    assert c["paraphrases"] == {"n": 0, "edited_eq_base": 0, "undo_eq_base": 0,
                                "target_leak": 0, "target_leak_excl_true": 0}
    assert c["unrelated"] == {"n": 0, "edited_eq_base": 0, "undo_eq_base": 0}


def test_total_probe_counts_and_saved_run(tmp_path):
    results = run_suite(FakeEditor(), [CASE, CASE]) + run_suite(FakeEditor(leaks=True), [CASE])
    total = total_probe_counts(results)
    assert total["n_cases"] == 3
    assert total["paraphrases"] == {"n": 6, "edited_eq_base": 6, "undo_eq_base": 4,
                                    "target_leak": 2, "target_leak_excl_true": 2}
    assert total["hard_negatives"] == {"n": 6, "edited_eq_base": 6, "undo_eq_base": 6}

    s = summarize(results)
    jp, _ = save_run(results, s, "fake", {}, out_dir=tmp_path)
    data = json.loads(jp.read_text())
    assert data["probe_counts"] == total
    assert data["cases"][0]["probe_counts"] == results[0].probe_counts
    assert "probe_counts" not in data["summary"]        # the summary's fields are unchanged
    assert set(s) == set(summarize(run_suite(FakeEditor(), [CASE])))


def test_total_probe_counts_skips_results_without_counts():
    r = run_case(FakeEditor(), CASE)
    old = run_case(FakeEditor(), CASE)
    old.probe_counts = {}                                # as loaded from an older run file
    assert total_probe_counts([old]) == {"n_cases": 0}
    assert total_probe_counts([r, old])["n_cases"] == 1
