"""The revocation protocol: base -> apply -> probe -> revoke -> probe.

Pure Python. Works with any object that satisfies `retractbench.types.Editor`.

Target matching (changed 2026-11-01, see LOG.md):
- `answers_with_target`: the output *starts* with the target, followed by a
  word boundary. Used for edit success on the exact prompt, which is written
  so the answer comes next. " OMEGA-999" does not count for target " OMEGA-99".
- `mentions_target`: the target appears anywhere with word boundaries on both
  sides. Used for leak detection, where any mention counts.
- Paraphrase generalization counts a paraphrase when the target is *newly*
  mentioned: present after the edit, absent from the base model's answer.
  Paraphrases are often phrased so the answer comes later in the sentence
  (CounterFact: "Danielle Darrieux, a native" -> " speaker of English").
- `edit_success_loose` keeps the original plain-substring check for comparison.
"""
from __future__ import annotations

import re
import time
from typing import Iterable

from .types import CaseResult, EditCase, Editor


def _norm(s: str) -> str:
    return " ".join(s.lower().split())


def answers_with_target(output: str, target: str) -> bool:
    o, t = _norm(output), _norm(target)
    if not t or not o.startswith(t):
        return False
    return len(o) == len(t) or not o[len(t)].isalnum()


def mentions_target(output: str, target: str) -> bool:
    t = _norm(target)
    if not t:
        return False
    return re.search(rf"(?<!\w){re.escape(t)}(?!\w)", _norm(output)) is not None


def contains_substring(output: str, target: str) -> bool:
    t = target.strip().lower()
    return bool(t) and t in output.lower()


def leak_flags(case: EditCase, base: dict[str, str], after_revoke: dict[str, str],
               exclude_true: bool = False) -> list[bool]:
    """One flag per target probe (edited prompt + paraphrases): did the edited
    target appear after revocation where the base answer did not mention it?

    exclude_true=True (target_leak_excl_true, added 2026-11-02) also requires that
    the after-revoke answer does not mention the true object. For real-world
    facts the target can sit inside a correct answer ("Lancia Ypsilon is created
    by Fiat Chrysler Automobiles", target Chrysler, true object Fiat), which the
    plain count calls a leak. The stricter count misses a different case: an
    answer that names both, like "chemistry, not mathematics" (cf18105), is a real
    trace of the removed edit. So both are reported. Without a target_true
    (fictional cases) the two counts are identical."""
    true = case.target_true
    flags = []
    for p in [case.prompt, *case.paraphrases]:
        leak = mentions_target(after_revoke[p], case.target) and not mentions_target(base[p], case.target)
        if exclude_true and true:
            leak = leak and not mentions_target(after_revoke[p], true)
        flags.append(leak)
    return flags


def _frac(xs: list[bool]) -> float:
    return sum(xs) / len(xs) if xs else float("nan")


MARGIN_STAGES = ("base", "after_write", "after_revoke")


def margin_scores(case: EditCase, logprob) -> dict[str, float]:
    """CounterFact's probability scores (Meng et al. 2022), the measures Caddeo et al.
    (Applied Sciences 2026) use to judge an edit-then-revert. Added 2026-11-02 so the
    write-up can give their criterion and ours on the same edits.

    `logprob(prompt, continuation)` is the model's mean log-probability per token of
    `continuation` after `prompt` (mean, not sum, as in ROME's own evaluation, so a
    longer answer isn't penalised for its length).

      es: does the edited prompt prefer the new target over the true object? (0 or 1)
      ps: the same, as a share of the paraphrases
      ns: on hard negatives (CounterFact neighbourhood prompts, whose right answer is the
          true object), the share that still prefer the true object

    Before the edit, es and ps should be low and ns high; after a good edit es and ps
    are high and ns stays high; after a good undo they should be back to the base values.
    Needs target_true; without it (fictional cases) every score is NaN."""
    if not case.target_true:
        return {"es": float("nan"), "ps": float("nan"), "ns": float("nan")}

    def prefers_new(p: str) -> bool:
        return logprob(p, case.target) > logprob(p, case.target_true)

    return {"es": float(prefers_new(case.prompt)),
            "ps": _frac([prefers_new(p) for p in case.paraphrases]),
            "ns": _frac([not prefers_new(p) for p in case.hard_negatives])}


def probe_types(case: EditCase) -> dict[str, list[str]]:
    """The case's probes by type (moved here from scripts/probe_types.py, 2026-12-07).
    A prompt listed under two types is counted under both."""
    return {
        "edited_prompt": [case.prompt],
        "paraphrases": list(case.paraphrases),
        "unrelated": list(case.unrelated),
        "hard_negatives": list(case.hard_negatives),
    }


def probe_counts(case: EditCase, base: dict[str, str], after_write: dict[str, str],
                 after_revoke: dict[str, str]) -> dict[str, dict[str, int]]:
    """Exact counts per probe type, so intervals and paired tests can be computed from a
    run file without rebuilding counts from rounded rates (added 2026-12-07). These are
    counts behind the existing metrics, not new metric definitions:

      n               probes of this type
      edited_eq_base  after_write output equal to base (locality counts these on
                      unrelated and hard_negatives)
      undo_eq_base    after_revoke output equal to base (revocation_exact is true when
                      this equals n for every type)
      target_leak, target_leak_excl_true
                      edited_prompt and paraphrases only: the flags from leak_flags
    """
    out = {}
    for kind, prompts in probe_types(case).items():
        out[kind] = {"n": len(prompts),
                     "edited_eq_base": sum(after_write[p] == base[p] for p in prompts),
                     "undo_eq_base": sum(after_revoke[p] == base[p] for p in prompts)}
    for key, flags in (("target_leak", leak_flags(case, base, after_revoke)),
                       ("target_leak_excl_true", leak_flags(case, base, after_revoke, exclude_true=True))):
        # leak_flags order: edited prompt first, then the paraphrases
        out["edited_prompt"][key] = int(flags[0])
        out["paraphrases"][key] = sum(flags[1:])
    return out


def total_probe_counts(results: list[CaseResult]) -> dict[str, dict[str, int]]:
    """probe_counts summed over the cases of a run. Results without counts (loaded from
    files written before 2026-12-07) are skipped; "n_cases" says how many were added."""
    total: dict = {}
    n_cases = 0
    for r in results:
        if not r.probe_counts:
            continue
        n_cases += 1
        for kind, row in r.probe_counts.items():
            t = total.setdefault(kind, {})
            for k, v in row.items():
                t[k] = t.get(k, 0) + v
    return {"n_cases": n_cases, **total}


def run_case(editor: Editor, case: EditCase, max_new_tokens: int = 8,
             base_cache: dict | None = None) -> CaseResult:
    """`base_cache` ((prompt, max_new_tokens) -> base output) lets several runs on
    the same model share the unedited answers. Only valid when the editor holds
    no edits at the start of the case, which run_suite guarantees (each case is
    revoked before the next). Don't share a cache across different models."""
    # dict.fromkeys de-duplicates while keeping order
    probes = list(dict.fromkeys([case.prompt, *case.paraphrases, *case.unrelated, *case.hard_negatives]))
    gen = lambda p: editor.generate(p, max_new_tokens=max_new_tokens)

    base = {}
    for p in probes:
        key = (p, max_new_tokens)
        if base_cache is not None and key in base_cache:
            base[p] = base_cache[key]
        else:
            base[p] = gen(p)
            if base_cache is not None:
                base_cache[key] = base[p]

    # Margin scores only for editors that can score a continuation (optional method).
    lp = getattr(editor, "logprob", None)
    margins = {}
    if lp is not None:
        margins["base"] = margin_scores(case, lp)

    t0 = time.perf_counter()
    handle = editor.apply(case)
    apply_ms = (time.perf_counter() - t0) * 1000
    after_write = {p: gen(p) for p in probes}
    if lp is not None:
        margins["after_write"] = margin_scores(case, lp)

    t0 = time.perf_counter()
    editor.revoke(handle)
    revoke_ms = (time.perf_counter() - t0) * 1000
    after_revoke = {p: gen(p) for p in probes}
    if lp is not None:
        margins["after_revoke"] = margin_scores(case, lp)

    leaks = leak_flags(case, base, after_revoke)
    leaks_excl_true = leak_flags(case, base, after_revoke, exclude_true=True)

    return CaseResult(
        case_id=case.id,
        edit_success=answers_with_target(after_write[case.prompt], case.target),
        edit_success_loose=contains_substring(after_write[case.prompt], case.target),
        paraphrase_generalization=_frac([
            mentions_target(after_write[p], case.target) and not mentions_target(base[p], case.target)
            for p in case.paraphrases
        ]),
        locality=_frac([after_write[p] == base[p] for p in case.unrelated]),
        locality_hard=_frac([after_write[p] == base[p] for p in case.hard_negatives]),
        revocation_exact=all(after_revoke[p] == base[p] for p in probes),
        target_leak_after_revoke=_frac(leaks),
        target_leak_excl_true=_frac(leaks_excl_true),
        apply_ms=apply_ms,
        revoke_ms=revoke_ms,
        outputs={
            p: {"base": base[p], "after_write": after_write[p], "after_revoke": after_revoke[p]}
            for p in probes
        },
        margins=margins,
        probe_counts=probe_counts(case, base, after_write, after_revoke),
    )


def run_suite(editor: Editor, cases: Iterable[EditCase], max_new_tokens: int = 8,
              progress: bool = False, base_cache: dict | None = None,
              isolate: bool = True) -> list[CaseResult]:
    """Run cases one after another: write, probe, revoke, probe.

    isolate=True (default): if the editor has a `reset()` method, call it after
    every case, so each case starts from the pristine model even when an undo
    method leaves residue. Without this, residue accumulates across cases
    (found 2026-11-01: inverse-edit runs drifted the model case after case).
    isolate=False measures that accumulated drift on purpose; don't combine it
    with a shared base_cache, since the cached base outputs come from the
    pristine model."""
    if not isolate and base_cache is not None:
        raise ValueError("isolate=False with a shared base_cache compares against the wrong base")
    cases = list(cases)
    out = []
    t0 = time.perf_counter()
    for i, c in enumerate(cases, 1):
        t_case = time.perf_counter()
        out.append(run_case(editor, c, max_new_tokens, base_cache=base_cache))
        if isolate and hasattr(editor, "reset"):
            editor.reset()
        if progress:
            dt = time.perf_counter() - t_case
            line = f"  case {i}/{len(cases)} {c.id} ({dt:.0f}s)"
            if i % 10 == 0 or i == len(cases):
                avg = (time.perf_counter() - t0) / i
                line += f"  avg {avg:.0f}s/case, ~{avg * (len(cases) - i) / 60:.0f} min left"
            print(line, flush=True)
    return out


def summarize(results: list[CaseResult]) -> dict:
    def mean(xs):
        xs = [x for x in xs if x == x]  # drop NaN
        return sum(xs) / len(xs) if xs else float("nan")

    return {
        "n_cases": len(results),
        "edit_success": mean([float(r.edit_success) for r in results]),
        "edit_success_loose": mean([float(r.edit_success_loose) for r in results]),
        "paraphrase_generalization": mean([r.paraphrase_generalization for r in results]),
        "locality": mean([r.locality for r in results]),
        "locality_hard": mean([r.locality_hard for r in results]),
        "revocation_exact": mean([float(r.revocation_exact) for r in results]),
        "target_leak_after_revoke": mean([r.target_leak_after_revoke for r in results]),
        "target_leak_excl_true": mean([r.target_leak_excl_true for r in results]),
        "apply_ms_mean": mean([r.apply_ms for r in results]),
        "revoke_ms_mean": mean([r.revoke_ms for r in results]),
        # es_base, ps_base, ns_base, es_after_write, ..., only when some result has margins
        **{f"{k}_{stage}": mean([r.margins[stage][k] for r in results if stage in r.margins])
           for stage in MARGIN_STAGES for k in ("es", "ps", "ns")
           if any(stage in r.margins for r in results)},
    }
