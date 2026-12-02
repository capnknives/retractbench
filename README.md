# retractbench

**Can an edit to a language model be fully taken back?**

[![CI](https://github.com/capnknives/retractbench/actions/workflows/ci.yml/badge.svg)](https://github.com/capnknives/retractbench/actions/workflows/ci.yml)

Model-editing methods (GRACE, WISE, ROME/MEMIT, LoRA adapters, trained KV caches like Cartridges) let you add or change a fact without retraining. Many of them also claim, or are assumed, to be reversible. `retractbench` tests that claim directly, with the same protocol for every method:

1. Record the base model's answers to a set of probes.
2. Write the edit.
3. Probe: the exact prompt, paraphrases, unrelated prompts, and *hard negatives* (same kind of question, different subject).
4. Revoke the edit.
5. Probe again and compare against step 1.

For approximate undo methods it also runs a **control**: the same undo applied to a model that was never edited. That separates "the undo left the edit behind" from "the undo changed the model by itself".

## Results so far (Nov 3, 2026)

The SVD-truncation reversal of Youssef et al. (ICLR 2026), with genuine ROME edits made by the authors' own EasyEdit code. 100 CounterFact test edits per model, 11 probes each, 8 greedy tokens. q (the number of singular components dropped) was chosen on a separate 20-edit dev set by the 5-token criterion.

| | Qwen2.5-7B (authors' config), q=15 | Qwen2.5-1.5B, q=3 | Restore or subtract (both models) |
| --- | --- | --- | --- |
| First-token reversal on dev at the paper's q=10 (paper: 62.9% on 7B) | 70% | 68% | n/a |
| All 11 probes equal to base | 0/100 | 1/100 (control: 0/100) | 100/100 |
| Probes equal to base (control, never edited) | 612/1,100 (687) | 417/1,100 (659) | 1,100/1,100 |
| Removed answer still present (control) | 9/300 (2/300) | 130/300 (1/300) | 0/300 |
| ES after undo (control; base about 0.18) | 0.30 (0.17) | 0.69 (0.22) | equal to base |
| Sampled output flagged by the MMD test (control) | 6/100 (5/100) | 45/100 (8/100) | 1-7/100 |

In short: on the authors' model at a well-chosen setting, the SVD undo gets close to the original (the edit is mostly removed, and sampled output is indistinguishable from the original), but never exactly. On the smaller model it is far off. Only an undo that keeps the edit (restore or subtract) is exact. The full numbers, both settings and every correction are in [LOG.md](LOG.md), entries for 2026-11-02 and 2026-11-03.

## Metrics

| Metric | Question it answers |
| --- | --- |
| `edit_success` | Does the output on the exact prompt *start with* the new target (word boundary required: "OMEGA-999" does not count for "OMEGA-99")? |
| `edit_success_loose` | Plain substring match, kept for comparison. |
| `paraphrase_generalization` | Is the target newly mentioned in answers to reworded prompts? |
| `locality` | Are answers to unrelated prompts unchanged while the edit is in? |
| `locality_hard` | Are answers to hard negatives unchanged while the edit is in? |
| `revocation_exact` | After revoking, is every probe's output identical to the base model's? |
| `target_leak_after_revoke` | After revoking, how often is the edited target mentioned where the base model didn't mention it? |
| `target_leak_excl_true` | Same count, but an answer that also names the true object is not counted (for real-world facts the target can sit inside a correct answer, e.g. "Fiat Chrysler"). Report both; neither is right in every case. |
| `es_*`, `ps_*`, `ns_*` | CounterFact probability scores (Meng et al. 2022; the family of measures Caddeo et al. report) at `_base`, `_after_write`, `_after_revoke`: does the edited prompt (ES) or a paraphrase (PS) prefer the new target over the true object by mean log-prob per token, and do hard negatives (NS) still prefer the true object? Only for editors with a `logprob()` method. A good undo puts all three back to their base values. |
| `apply_ms`, `revoke_ms` | Wall-clock cost of writing and undoing. |

For distance-keyed editors, `retractbench separability` measures, without training anything, whether *any* threshold can separate paraphrases from hard negatives (AUC, and paraphrase recall at a fixed hard-negative trigger rate).

Exact match only looks at greedy output. `scripts/run_stat_undo.py` asks the distributional question: it samples completions at temperature 1 from the base model and from the undone model and runs the Hamming-kernel MMD two-sample test of Gao, Liang and Guestrin (ICLR 2025, arXiv 2410.20247), with a base-vs-base run as the null. The statistic (`src/retractbench/equality.py`) is cross-checked against their `model-equality-testing` package in `tests/test_equality_crosscheck.py`.

## Scope and limits

Revoking an edit can only undo what the edit added. Nothing here removes knowledge the base model learned in pretraining; that is the subject of *unlearning* benchmarks (see Related work). The fictional cases use invented facts, so "revoked" means back to not knowing. The CounterFact cases rewrite real facts, so there "revoked" means back to the original answer.

## Quick start

```bash
pip install -e ".[torch,dev]"
pytest   # harness tests (no torch needed) + GRACE mechanics on a tiny random model (CPU)

retractbench run --model Qwen/Qwen2.5-1.5B --cases cases/fictional_v0.jsonl
retractbench separability --model Qwen/Qwen2.5-1.5B --cases cases/counterfact_100_seed0.jsonl \
    --key-position subject --key-space raw
python scripts/run_matched.py --cases cases/counterfact_100_seed0.jsonl --tag cf100
```

CI runs the harness tests on Python 3.10 and 3.12 without torch; it does not run the torch editor tests or any real-model run.

Results go to `results/` as JSON (full outputs for every probe) and a Markdown summary, with the git commit, config and library versions recorded.

Models too big for a local GPU in float32 (Qwen2.5-7B) run on a rented A100 through [Modal](https://modal.com), with the same scripts. `scripts/modal_app.py` builds the authors' environment for the export and ours for scoring, on one shared volume:

```bash
pip install modal && modal token new          # in its own venv
export MODAL_IMAGE_BUILDER_VERSION=2025.06    # the authors' pins need Python 3.10
modal run --detach scripts/modal_app.py --step download --tag x --model Qwen/Qwen2.5-7B
modal run --detach scripts/modal_app.py --step export --tag cf100_7b
modal run --detach scripts/modal_app.py --step score --tag ee_cf100_7b_q15 --deltas cf100_7b --modes svd --svd-q 15
modal volume get retractbench-vol rb/results/ ./from_modal/
```

## Cases

| File | What |
| --- | --- |
| `cases/fictional_v0.jsonl` | 5 hand-written fictional facts, each with 3 paraphrases, 3 unrelated prompts and 3 hard negatives. |
| `cases/counterfact_100_seed0.jsonl` | 100 records sampled from CounterFact (Meng et al., 2022) with a fixed seed; 2 paraphrases, 5 neighborhood prompts as hard negatives, 3 prompts from other relations as unrelated. Rebuild with `scripts/make_counterfact_cases.py`. |

## Editors

| Editor | Status |
| --- | --- |
| GRACE-style activation codebook (`retractbench.editors.grace`) | Minimal re-implementation. Options: `key_position` = `last` (original GRACE) or `subject`; `key_space` = `raw` or `standardized`. To be checked against EasyEdit's GRACE. |
| ROME-style rank-one weight edit (`retractbench.editors.rome`) | Simplified ROME (crude covariance from calibration sentences). Undo modes: `restore` (saved copy), `subtract` (remove the update), `inverse` (counter-edit to the base model's tokens or, with `inverse_target="true"`, to the true object). |
| SVD-truncation reversal (Youssef et al., ICLR 2026) | Undo mode `svd` (drop the top-q singular components); q chosen on a held-out dev set (`scripts/sweep_svd_q.py`). |
| Genuine ROME edits from the authors' EasyEdit (`editors/precomputed.py`) | Made by the EasyEdit in [trace-and-reverse](https://github.com/paulyoussef/trace-and-reverse) in its own environment (`scripts/easyedit_rome_export.py`, resumable), replayed here with undo modes `restore`, `subtract`, `svd`, and `--null-edit` for the control. Run on Qwen2.5-1.5B locally and on Qwen2.5-7B in the cloud (`scripts/modal_app.py`). |
| WISE | planned |
| LoRA adapter | planned |
| Cartridges | planned |
| RAG baseline | planned |

Any object with `generate`, `apply`, `revoke` and `config` methods works as an editor (see `src/retractbench/types.py`).

## Related work

retractbench is not the first work to ask whether model edits can be undone. Its aim is to make that question **standard and cross-method**: one protocol, the same probes and the same strict metrics, applied to editing methods that live in very different places (activation codebooks, weight edits, adapters, trained KV caches, retrieval).

**Reversing knowledge edits**
- Youssef, Zhao, Seifert & Schlötterer, *Tracing and Reversing Edits in LLMs*, ICLR 2026. Traces and reverses rank-one weight edits (ROME, r-ROME) from the edited weights alone, without the original model; Qwen2.5-7B was the hardest model to reverse (62.9% reversal accuracy, scored on the next token only). [arXiv:2505.20819](https://arxiv.org/abs/2505.20819), [code](https://github.com/paulyoussef/trace-and-reverse)
- Jiang et al., *Selective Knowledge Edit Reversal via Gated Singular Vector Shrinkage*, 2026. Reverses selected weight edits while keeping others. [arXiv:2609.02091](https://arxiv.org/abs/2609.02091)
- Luo et al., *Reversible Lifelong Model Editing via Semantic Routing-Based LoRA* (SoLA), 2026. One adapter per edit, undone by deleting its routing key. [arXiv:2603.11239](https://arxiv.org/abs/2603.11239)
- Caddeo, Sanguinetti & Atzori, *On Reversibility as Language Model Behavioral Property in Parametric Knowledge Editing*, Applied Sciences 16(13), 2026. Edit-then-revert cycles with ROME and MEMIT on CounterFact (GPT-2 XL, GPT-J), with revert as an inverse edit; measures efficacy, paraphrase, neighborhood and perplexity after reverting. [doi:10.3390/app16136567](https://doi.org/10.3390/app16136567)
- *How to Make LLMs Forget: On Reversing In-Context Knowledge Edits*, NAACL 2025. Detects and reverses prompt-based (in-context) edits. [arXiv:2410.12586](https://arxiv.org/abs/2410.12586)

**Knowledge-editing benchmarks and methods**
- CounterFact and ROME: Meng et al., *Locating and Editing Factual Associations in GPT* (NeurIPS 2022).
- GRACE: Hartvigsen et al., *Aging with GRACE* (NeurIPS 2023). WISE: Wang et al. (NeurIPS 2024).
- EasyEdit (zjunlp) and UniEdit (NeurIPS 2025 Datasets & Benchmarks) for broad editing evaluation.

**Unlearning benchmarks** (removing knowledge learned in training, a different problem)
- OpenUnlearning: Dorna et al., NeurIPS 2025 Datasets & Benchmarks. Unifies 13 unlearning methods and 16 evaluations across TOFU, MUSE and WMDP.
- *Unlearning or Obfuscating? Jogging the Memory of Unlearned LLMs via Benign Relearning* (2024): unlearned knowledge can return after light fine-tuning. [arXiv:2406.13356](https://arxiv.org/abs/2406.13356)
- Goel, Ritter & Gurevych, *Auditing Language Model Unlearning via Information Decomposition*, 2026: "forgotten" data stays linearly decodable from hidden states. [arXiv:2601.15111](https://arxiv.org/abs/2601.15111)
- Yoon, Jun & No, *Position: The Term "Machine Unlearning" Is Overused in LLMs*, ICML 2026: papers should name their guarantee and reference model. [PMLR](https://proceedings.mlr.press/v306/yoon26g.html)

**How retractbench differs from the reversal papers above**
- **Cross-method.** Each of those studies one family of editors; retractbench runs the same protocol over any editor.
- **Strict return-to-base.** Revocation is judged by exact output equality with the unedited model on every probe, plus a separate leak check, not only by efficacy on the original prompt.
- **Hard negatives as a first-class metric.** Look-alike questions about other subjects are reported separately from easy unrelated prompts, because that's where distance-keyed edits fail (see LOG.md, 2026-11-01).

- **Return-to-model, not return-to-fact.** Most reversal work counts an undo as successful when the original fact comes back. retractbench asks whether the original *model* comes back. On our ROME-style runs these diverge sharply: a counter-edit to the true object restores the fact on 99% of prompts but leaves only 1% identical to the base model (LOG.md, 2026-11-01).

How the closest reversal papers score success: Youssef et al. (ICLR 2026, arXiv 2505.20819) score the next token only; Caddeo et al. compare log-probabilities of the new and original targets and describe the result as "behavioral recovery"; the revert "is not considered a perfect inverse". retractbench scores every generated token on every probe against the base model, plus the distributional test above. We know of no reversal paper that scores exact multi-token output; that is a search result, not a proof.

## Roadmap

| When | What |
| --- | --- |
| Nov 2–3, 2026 (done) | SVD reversal on genuine ROME edits from the authors' code: Qwen2.5-1.5B and Qwen2.5-7B (authors' config, cloud A100); dev sweeps; test sets at q=3, 10 and 15; truncation controls for every setting; probability scores; MMD distribution test with controls; independent review of the write-up; hand-labelled leaks; resumable export |
| Nov 23 – Dec 2026 | Paper-selection check, 62 edits (done); code read of the authors' scripts (done); the same edits in the authors' declared library versions (planned) |
| After that check | Preview to Youssef et al. |
| Then | Blog post with the code on GitHub; tagged release archived on Zenodo for a citable DOI. arXiv once an endorser is found (cs.CL needs one) |
| Nov – Dec 2026 | MMD power calibration (10/20/50 samples per probe, Benjamini-Hochberg across edits, pooled test); GRACE rollback through EasyEdit, one edit and one removed from a sequence of 10/100; LoRA-per-edit, unmerged and merged-then-subtracted |
| Dec 2026 – Jan 2027 | MEMIT batch-minus-one and AlphaEdit sequential removal, scored against the batch-minus-one model; a second model family (Llama or Gemma); relearning test; multi-hop leak probes |
| Feb – Mar 2027 | Workshop short paper; decide whether to contribute a revocation evaluator to EasyEdit |

## Status

First write-up in preparation; nothing is published yet. Since the Nov 3 results: the graded KL test (LOG 2026-11-03 21:12) and a check on the paper's own selection of facts, 62 edits on Qwen2.5-7B (LOG 2026-11-23 22:30). That check matched the paper at q=10 and q=15 but not at q=3 (9.7% against 53.6%), and a code read (LOG 2026-11-24) narrowed the gap to the size of the edit. Next: re-making the same edits in the authors' declared library versions (LOG 2026-12-01, runbook `docs/RUN_paper_env.md`). See [LOG.md](LOG.md) for the working log, including predictions made before each run, what failed, and every correction.

## How to cite

See [CITATION.cff](CITATION.cff), or use GitHub's "Cite this repository" button. A DOI for each release will be added here once it is archived on Zenodo.

## Author

Richard Elliot. The code and analysis were developed with Claude (Anthropic) as a coding assistant; commits it co-wrote say so.

## License

MIT
