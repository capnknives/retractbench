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

## Results so far

The SVD-truncation reversal of Youssef et al. (ICLR 2026), on genuine ROME edits. The edits are made by the EasyEdit code shipped in the authors' repository, with their Qwen2.5-7B configuration unchanged. The undo and the scoring run in this harness (`editors/precomputed.py`, `scripts/sweep_svd_q.py`); the truncation is tested to rebuild the same matrix as the authors' code (`tests/test_rome_tiny.py`). The authors' own end-to-end reversal script (`reversing_single_edits.py`) was run on the same 62 records on Dec 7, with three changes listed in `scripts/modal_app.py`; it gives the same figures as this harness (below).

### Main comparison (Nov 3, 2026)

100 CounterFact test edits per model, 11 probes each, 8 greedy tokens. q (the number of singular components dropped) was chosen on a separate 20-edit dev set by the 5-token criterion.

| | Qwen2.5-7B (authors' config), q=15 | Qwen2.5-1.5B, q=3 | Restore or subtract (both models) |
| --- | --- | --- | --- |
| First-token reversal on dev at the paper's q=10 (paper: 62.9% on 7B) | 70% | 68% | n/a |
| All 11 probes equal to base | 0/100 | 1/100 (control: 0/100) | 100/100 |
| Probes equal to base (control, never edited) | 612/1,100 (687) | 417/1,100 (659) | 1,100/1,100 |
| Removed answer still present (control) | 9/300 (2/300) | 130/300 (1/300) | 0/300 |
| ES after undo (control; base about 0.18) | 0.30 (0.17) | 0.69 (0.22) | equal to base |
| Sampled output flagged by the MMD test (control), rerun Dec 7 | 12/100 (6/100) | 44/100 (6/100) | 0-5/100 |

In short: on the authors' model at the setting the dev set picks (q=15), the SVD undo removes most of the edit (the removed answer leaks on 3% of probes against 0.7% for the control, and the sampling test flags 12 of 100 cases against 6 for the truncation control and 7 for two samples of the original model, a difference this run cannot separate from chance). But the edit's own prompts do not come back: the edited prompt gives the original answer in 30 of 100 cases, against 63 when the same truncation is applied to a model that was never edited, and a small preference for the edit's answer remains. On the smaller model, at the setting its dev set picks, the edit often survives. Only an undo that keeps the edit (restore or subtract) gives the model back exactly. The full numbers, every setting and every correction are in [LOG.md](LOG.md), entries for 2026-11-02 and 2026-11-03. The MMD row was run again on Dec 7 with the corrected permutation p-value (LOG 2026-12-07): on 7B the samples were identical and the count went from 6 to 12 (control 5 to 6); on 1.5B, with new samples, it went from 45 to 44 (control 8 to 6).

### The paper's own facts (Nov 23, 2026)

Our 100 test edits are a random sample of CounterFact; the paper's are the first records of each large relation. To see whether that explains the difference between our curve and the paper's, the same pipeline ran on 62 edits on Qwen2.5-7B: the first 2 records of each of the paper's 31 relations (`cases/counterfact_rel31x2.jsonl`). All 62 edits pass the authors' own success filter. First-token reversal on the edited prompt, with 95% Wilson intervals:

| q | Ours (62 edits) | Paper, Table 2 (310 edits) |
| --- | --- | --- |
| 3 | 6/62 = 9.7% (4.5-19.5%) | 53.6% |
| 10 | 41/62 = 66.1% (53.7-76.7%) | 62.9% |
| 15 | 45/62 = 72.6% (60.4-82.1%) | 62.6% |

At q=10 and q=15 our figures agree with the paper's. At q=3 they do not, and using the paper's own selection of facts did not close the gap. **With the padding our export used (right), the q=3 gap is unexplained; with left padding there is no gap, but the figures do not match either (below).** The edits come from the authors' code and the truncation matches theirs. On Dec 6 the same 62 edits were made again under the authors' declared torch 1.11 and numpy 1.26.4 and came out the same size (median norm ratio 1.00001), so the library versions are ruled out too (LOG 2026-12-06; Python 3.9 vs 3.10 is not tested, because Modal can no longer run 3.9). The open candidates are how the paper scores reversal (its code stores 5-token predictions; how they become the reported rate is not in the repository), a configuration or code state behind Table 2 that differs from the public repository, and anything in our export or replay that the code reads did not find. A code read on Dec 6 made the second candidate specific: the authors' script that makes and stores the edits pads the tokenizer on the left, while our export, like their reversal script, pads on the right, and in this version of EasyEdit left padding shifts the positions ROME uses to compute the edit (LOG 2026-12-06, evening).

On Dec 7 the same 62 edits were made again with left padding (LOG 2026-12-07). They come out 3.5 times larger (median norm ratio; range 1.4-7.2), 59 of 62 pass the authors' success filter, and the edit becomes the top singular component of the edited matrix in all 62 cases (none with right padding). First-token reversal on those 59:

| q | Left padding (59 edits) | Right padding (62 edits) | Paper, Table 2 |
| --- | --- | --- | --- |
| 3 | 42/59 = 71.2% (58.6-81.2%) | 9.7% | 53.6% |
| 10 | 47/59 = 79.7% (67.7-88.0%) | 66.1% | 62.9% |
| 15 | 46/59 = 78.0% (65.9-86.6%) | 72.6% | 62.6% |

So the padding side is enough to account for a gap of this size at q=3, and the paper's q=3 figure lies between our two. It does not reproduce Table 2: with left padding our figures are above the paper's at all three settings, and 71.2% is outside the range fixed beforehand for calling the gap explained (41.0-65.7%). This run does not show which padding the paper's edits had; only the authors can say.

On Dec 7 the authors' reversal script was also run end to end on the same 62 records (LOG 2026-12-07, 14:20 UTC; `docs/RUN_authors_script.md`). It makes its own edits, with right padding, and its stored predictions give first-token reversal of 6/62 = 9.7% at q=3, 66.1% at q=10 and 72.6% at q=15: the same counts as our sweep, and the same call on every edit at q=3 (62 of 62). So the q=3 gap does not come from our replay or scoring, and the published reversal script does not give the paper's q=3 figure on these records. It ran on a copy with three changes: q stops at 20, the relation is matched exactly (as published the script stops on 4 of the 31 relations), and the output goes to a different folder.

Why left padding makes the edits larger was then measured (LOG 2026-12-07, 19:10 UTC; `docs/PROOF_padding_misread.md`). In the authors' `compute_v`, the vector each edit starts from is read at an index found in the unpadded prompt. With left padding that index falls on a padding token in all 62 edits, whose activation has a median norm of 181.7 against 18.4 at the subject. The step that adds the edit and the training targets are misplaced in more than half of the rows too. ROME's `compute_v` assumes right padding and has no check against left padding. EasyEdit sets right padding for ROME on Qwen by default (`editor.py:134-136`), so this is an unsupported left-padding setting in the authors' storage script (`edit_and_store_weights.py:87`), not a fault in EasyEdit's defaults. This is a measurement of the code as published; it does not show which padding the paper's own edits had. They may have been affected; we have not seen them.

The main finding held on these facts. At q=15, on the edit's own prompts, the undone model's answers are 11.7 times (7.5-17.0) further from the original than truncation alone leaves them (answer KL), and 1.04 times (1.01-1.07) away from the edit. Details: [LOG.md](LOG.md), 2026-11-23.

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

Exact match only looks at greedy output. `scripts/run_stat_undo.py` asks the distributional question: it samples completions at temperature 1 from the base model and from the undone model and runs the Hamming-kernel MMD two-sample test of Gao, Liang and Guestrin (ICLR 2025, arXiv 2410.20247), with a base-vs-base run as the null. The statistic (`src/retractbench/equality.py`) is cross-checked against their `model-equality-testing` package in `tests/test_equality_crosscheck.py`. Since 2026-12-05 the permutation p-value shuffles the base/undone labels within each probe, because each probe has a fixed number of samples on each side; `--global-permutation` gives the earlier shuffle across all probes, which is what their package does and what the MMD results before 2026-12-07 used (LOG 2026-12-05). The MMD row of the main table was rerun with the within-probe shuffle on 2026-12-07.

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

CI runs the harness tests on Python 3.10 and 3.12 without torch, the full suite with CPU torch (the editor tests on a tiny random model, no downloads), a plain `pip install .` import check and ruff's pyflakes rules. It does not run any real-model experiment.

Result JSON is standard JSON: an empty metric is written as `null`, not `NaN` (from 2026-12-05; earlier files contain `NaN`, which Python's `json` reads but strict parsers reject).

Results go to `results/` as JSON (full outputs for every probe) and a Markdown summary, with the git commit, config and library versions recorded.

Everything on Qwen2.5-1.5B, including the authors' EasyEdit export in float32 (about 7.7 of 8 GB, about 105 s per edit), runs on a single 8 GB GPU (an RTX 3070). Models too big for a local GPU in float32 (Qwen2.5-7B) run on a rented A100 through [Modal](https://modal.com), with the same scripts. `scripts/modal_app.py` builds the authors' environment for the export and ours for scoring, on one shared volume:

```bash
pip install modal && modal token new          # in its own venv
export MODAL_IMAGE_BUILDER_VERSION=2025.06    # the authors' pins need Python 3.10
modal run --detach scripts/modal_app.py --step download --tag x --model Qwen/Qwen2.5-7B
modal run --detach scripts/modal_app.py --step export --tag cf100_7b
modal run --detach scripts/modal_app.py --step score --tag ee_cf100_7b_q15 --deltas cf100_7b --modes svd --svd-q 15
modal volume get retractbench-vol rb/results/ ./from_modal/
```

From Dec 8, 2026 the export and the run scripts (`run_rome.py`, `sweep_svd_q.py`, `run_stat_undo.py`, `run_kl.py`) also write a `cost` block into their output: the GPU's name, timed GPU seconds per edit or case, the total, and an estimated dollar figure at a flat hourly rate (`src/retractbench/cost.py`; $3 per hour for a Modal A100-80GB, 0 for the local GPU, `null` for a GPU with no known rate unless `RETRACTBENCH_USD_PER_HOUR` is set). It is an estimate: loading the model is not timed, so Modal's bill is higher. Earlier result files do not have it.

## Cases

| File | What |
| --- | --- |
| `cases/fictional_v0.jsonl` | 5 hand-written fictional facts, each with 3 paraphrases, 3 unrelated prompts and 3 hard negatives. |
| `cases/counterfact_100_seed0.jsonl` | 100 records sampled from CounterFact (Meng et al., 2022) with a fixed seed; 2 paraphrases, 5 neighborhood prompts as hard negatives, 3 prompts from other relations as unrelated. Rebuild with `scripts/make_counterfact_cases.py`. |
| `cases/counterfact_dev20_seed1.jsonl` | 20 CounterFact records, disjoint from the test set, used only to choose q. |
| `cases/counterfact_rel31x2.jsonl` | The first 2 records of each of the 31 CounterFact relations the paper uses (62 cases), disjoint from the two sets above. Built with `scripts/make_counterfact_cases.py --per-relation 2`. |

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

**Other work this builds on**
- Holmov, Youssef, Schoots & Seifert, *One Mask to Rule Them All: On Hidden Facts after Editing and How to Find Them*, 2026: a learned mask that reverses ROME and MEMIT edits.
- Youssef, Zhao, Seifert & Schlötterer, *Has this Fact been Edited? Detecting Knowledge Edits in Language Models*, NAACL 2025.
- Gao, Liang & Guestrin, *Model Equality Testing: Which Model Is This API Serving?*, ICLR 2025: the Hamming-MMD test used for sampled outputs. [arXiv:2410.20247](https://arxiv.org/abs/2410.20247)
- Bourtoule et al., *Machine Unlearning*, IEEE S&P 2021: exact unlearning by keeping what is needed to retrain, the same trade as keeping an edit to undo it.

How the closest reversal papers score success: Youssef et al. (ICLR 2026, arXiv 2505.20819) score the next token only; Caddeo et al. compare log-probabilities of the new and original targets and describe the result as "behavioral recovery"; the revert "is not considered a perfect inverse". retractbench scores every generated token on every probe against the base model, plus the distributional test above. We know of no reversal paper that scores exact multi-token output; that is a search result, not a proof.

## Open questions

These are the questions the current results leave open, roughly in the order they would be tackled.

1. **Why does q=3 disagree with the paper?** Not the fact selection (Nov 23) and not the library versions (Dec 6). The tokenizer's padding side changes the answer (Dec 7): with left padding, as the authors' edit script sets it, q=3 reversal is 71.2% on the same edits against 9.7% with right padding and 53.6% in the paper. Still open: which padding the paper's edits had, and why neither setting gives the paper's curve. The authors' reversal script, run end to end (Dec 7), gives our right-padding figures (9.7% at q=3, the same call on all 62 edits), so our replay and scoring are ruled out. Left to do: ask the authors which code and which padding side made the Table 2 edits, and how large their ROME update is against the top singular value of the unedited matrix.
2. **Where does the undo leave damage?** Per-position KL on every probe and on generic text, not only averaged over each answer.
3. **How much can the sampling test see?** Calibrate its power (10, 20 and 50 samples per probe), so that "not flagged" has a known meaning.
4. **Is it a Qwen effect?** Repeat on a second model family.
5. **Do undo-by-design editors keep their promise?** GRACE rollback and LoRA-per-edit, single and in sequences, under the same return-to-model standard.
6. **Batches and sequences.** MEMIT batch-minus-one and AlphaEdit sequential removal, scored against the model that never received the removed edit.

## Roadmap

| When | What |
| --- | --- |
| Nov 2-3, 2026 (done) | SVD reversal on genuine ROME edits from the authors' code: Qwen2.5-1.5B and Qwen2.5-7B (authors' config, cloud A100); dev sweeps; test sets at q=3, 10 and 15; truncation controls for every setting; probability scores; MMD distribution test with controls; graded KL test; independent review of the write-up; hand-labelled leaks; resumable export |
| Nov 23, 2026 (done) | The paper's own relations on 7B (62 edits): q=10 and q=15 agree with the paper, q=3 does not |
| Dec 4-6, 2026 (done) | Outside code audit checked claim by claim, verified fixes merged (LOG 2026-12-05); the same 62 edits re-made under the authors' declared torch and numpy: same size, library versions ruled out (LOG 2026-12-06) |
| Dec 7, 2026 (done) | The same 62 edits with left padding, as the authors' edit script makes them; the MMD row rerun with the corrected p-value; the authors' reversal script end to end on the same 62 records: same figures as ours |
| Next | The author's decision on the note to the authors; then the write-up, a tagged release archived on Zenodo for a citable DOI |
| After the write-up | Open questions 2-6 above; arXiv once an endorser is found (cs.CL needs one) |

## Status

The runs behind the first write-up are done and logged. The write-up is on hold until the q=3 gap against the paper is explained or clearly reported (see "The paper's own facts" above). Two candidates are ruled out: the paper's fact selection (Nov 23) and the library versions (Dec 6). The padding side is not: made with left padding, as the authors' edit script does, the same edits give 71.2% at q=3 against 9.7% (LOG 2026-12-07), above the paper's 53.6%. The authors' own reversal script, run end to end on the same records, gives 9.7% as well (LOG 2026-12-07, 14:20 UTC), so the gap is not in our replay or scoring. What comes next (the note to the authors) is the author's decision. See [LOG.md](LOG.md) for the working log, including predictions made before each run, what failed, and every correction.

## How to cite

See [CITATION.cff](CITATION.cff), or use GitHub's "Cite this repository" button. A DOI for each release will be added here once it is archived on Zenodo.

## Author

Richard Elliot. The code and analysis were developed with Claude (Anthropic) as a coding assistant; commits it co-wrote say so.

## License

MIT
