# Notes for Claude

## What this project is
`retractbench` measures whether edits to a language model can be fully revoked. It is Richard Elliot's research project and public portfolio; the commit history and LOG.md are part of the deliverable.

## Rules
- Keep changes small, readable and reviewable; prefer clarity over cleverness, and document non-obvious PyTorch behaviour in the commit message.
- Never change metric definitions in `src/retractbench/harness.py` silently. Any change to how a metric is computed needs a LOG.md entry and an updated test in `tests/test_harness.py`.
- Every new editor gets a mechanics test on the tiny random model (see `tests/test_grace_tiny.py`) before it's used for real numbers.
- Don't hand-edit files in `results/`. Results come from runs only.
- No claims in README or write-ups that a run hasn't shown. In particular: revocation here undoes an edit; it does not remove anything the base model learned in pretraining.
- Before a new experiment, write the predictions in LOG.md as plain predictions, not attributed to a person.
- In anything public or professional (README, write-ups, emails, citation metadata), the author is Richard Elliot. No nickname.

## Layout
- `DOC_EDITS.md`: log of every edit Claude makes to documents outside the repo (Claude Docs, Google Drive). Add an entry for each edit, newest first.
- `src/retractbench/types.py`: `EditCase`, `CaseResult`, `Editor` protocol (pure Python)
- `src/retractbench/harness.py`: the protocol and metrics (pure Python)
- `src/retractbench/report.py`: case loading and result saving
- `src/retractbench/separability.py`: key-distance analysis without training (AUC, recall at a hard-negative budget)
- `src/retractbench/equality.py`: MMD two-sample test on sampled text (Gao et al.), pure Python
- `src/retractbench/stats.py`: Wilson score interval and exact McNemar test for counts from run files, pure Python; run files carry exact per-probe-type counts (`probe_counts`, see `harness.probe_counts`)
- `src/retractbench/gpu.py`: pre-run check that other programs aren't holding GPU memory
- `src/retractbench/cost.py`: GPU seconds per edit or case and an estimated dollar figure, written as a `cost` block by the export and the run scripts (rates in `USD_PER_HOUR`; `RETRACTBENCH_USD_PER_HOUR` overrides; unknown GPU gives `null`). Timing only: it must never change a result
- `src/retractbench/editors/`: one module per method (`grace.py`, `rome.py`, `precomputed.py` replays edits exported from EasyEdit); these need torch
- `configs/`: hyperparameter files for the authors' EasyEdit (`easyedit_rome_qwen2.5-1.5b.yaml`; `easyedit_rome_qwen2.5-7b.yaml` is the authors' file unchanged)
- `data/easyedit_rome/`: the exported EasyEdit edits behind the write-up, committed: `cf100.pt`, `dev20.pt` (1.5B) and `cf100_7b.pt`, `dev20_7b.pt` (7B, copied from the Modal volume `retractbench-vol`). Hashes and provenance in its README. Other `.pt` files there stay untracked.
- `labels/`: hand labels (`svd3_q3_cf100_leaks_labelled.json`, the 1.5B q=3 leak flags)
- `scripts/modal_app.py` + `scripts/modal/requirements_*.txt`: cloud runs (download, export, sweep, score, stat, kl) for models that don't fit the local GPU. `--step export --env paper` makes the edits in an image that follows the authors' `env.yml` (`requirements_paper_env.txt`); `scripts/compare_exports.py` compares two export files edit by edit; `--step authors_reversal` runs the authors' `reversing_single_edits.py` (patched copy, see `_AUTHORS_PATCHES`) and `scripts/score_authors_reversal.py` scores its CSV files; `easyedit_rome_export.py --padding-side left` makes the edits the way the authors' `edit_and_store_weights.py` does; `--record-lookup` (with `scripts/lookup_recorder.py`) records what `compute_v` reads, and `scripts/padding_lookup_check.py` checks the same indices with the tokenizer alone (`docs/PROOF_padding_misread.md`); `--step stat --n-samples N` sets the samples per probe (default 10), and `scripts/compare_stat_undo.py` compares an undo run with its `--null-edit` control (counts and McNemar; `docs/RUN_trace50.md`)
- `scripts/`: experiment runners (`run_matched.py` for GRACE variants, `run_rome.py` for weight edits, `sweep_svd_q.py`, `run_stat_undo.py`), `easyedit_rome_export.py` (runs in the authors' venv), case builders, analyses (`rescore_leaks.py`, `probe_types.py` for per-probe-type undo vs control)
- `cases/`: JSONL case files (`fictional_v0`, `counterfact_100_seed0`, `counterfact_dev20_seed1`, `counterfact_rel31x2`)
- `results/`: run outputs (JSON + Markdown); `results/logs/` holds console logs

## Environment
- Windows PC, RTX 3070 (8 GB). Project at `D:\retractbench`, venv at `D:\retractbench\.venv`.
- Keep model downloads off C: (set `HF_HOME=D:\hf-cache`).
- Second venv for the authors' code: `D:\trace-and-reverse\.venv` (Python 3.10, torch 2.0.1+cu118, transformers 4.46.2, pyarrow 14.0.2, numpy 1.23.5, torchvision 0.15.2). Never install its pins into our venv. Edits travel as `data/easyedit_rome/<tag>.pt`; replay with `--deltas ... --dtype float32`.
- EasyEdit ROME in fp32 uses ~7.7 of 8 GB VRAM, ~105 s per edit; nothing else on the GPU meanwhile.
- Cloud: Modal client in its own venv `D:\modal-venv` (token in `%USERPROFILE%\.modal.toml`). Set `MODAL_IMAGE_BUILDER_VERSION=2025.06` (the authors' pins need Python 3.10) and always `modal run --detach`, so closing a window doesn't stop the job. Don't launch more than one job every ~20 s (Modal's app-create rate limit). The account has $30/month free credit; the Nov 3 7B runs used about half, the Dec 7 night runs $13.39, test 2 (62 records through the authors' script) $3.16, and the padding proof (62 left-padded edits with `--record-lookup`) $1.02. Budget an A100-80GB at about $3 per hour all in, and a 7B MMD run (100 cases) at about $3.80. Copy results with `modal volume get retractbench-vol rb/results/ <dir>`; run files then go into `results/` unchanged.
- Always state the reversal criterion with a number: Youssef et al. score the next token only; ours is all generated tokens equal to base.

## Commands
- `.\.venv\Scripts\python.exe -m pytest`: all tests (torch tests skip if torch isn't installed)
- `.\.venv\Scripts\retractbench.exe run --model <hf id> --cases cases/fictional_v0.jsonl [--layer N --eps X]`
- `.\.venv\Scripts\python.exe scripts\run_rome.py --cases cases\counterfact_100_seed0.jsonl --tag cf100 --layers 4 --modes restore subtract inverse --covariance calibration`
- Long runs: launch in their own PowerShell window with output Tee'd to `results\logs\`, with nothing else holding GPU memory (another application holding VRAM slowed a run ~20x on 2026-11-01; `gpu.py` checks for this).
- Export EasyEdit edits (their venv): `cd D:\trace-and-reverse; .venv\Scripts\python.exe D:\retractbench\scripts\easyedit_rome_export.py --cases D:\retractbench\cases\counterfact_100_seed0.jsonl --tag cf100 --hparams D:\retractbench\configs\easyedit_rome_qwen2.5-1.5b.yaml`
- Score them (our venv): `.\.venv\Scripts\python.exe scripts\run_rome.py --cases cases\counterfact_100_seed0.jsonl --tag ee_cf100 --deltas data\easyedit_rome\cf100.pt --dtype float32 --modes restore subtract svd`
- Control for an approximate undo: the same command with `--null-edit` (zero updates, so the undo acts on the unedited model), then `scripts/compare_null_svd.py <run> <control> <out>`.
- Runs reset the model between cases by default (`isolate=True`). Only use `--no-isolate` to measure accumulated drift on purpose.

## Current phase
First public write-up, on hold since 2026-11-23. The rel31 check (LOG 2026-11-23 22:30, 62 edits from the paper's 31 relations on 7B) agrees with the paper at q=10 and q=15 but not at q=3 (9.7% vs 53.6%), and neither the paper's fact selection nor the library versions explain it (LOG 2026-12-06: the same 62 edits under torch 1.11 and numpy 1.26.4 came out the same size). Our edits come from the authors' EasyEdit and config; the undo and scoring are ours; their `reversing_single_edits.py` ran end to end on 2026-12-07 (test 2, below). Test 1 ran on 2026-12-07 (LOG): with left padding, as the authors' `edit_and_store_weights.py` sets it, the same edits are 3.5 times larger and q=3 reversal is 71.2% (42/59), above the paper's 53.6% and outside the pre-set range for "explained" (41.0-65.7%); say that left padding removes the gap but does not reproduce Table 2, never that it explains it. Wording for the misread (LOG 2026-12-08): it is "an unsupported left-padding setting in the authors' storage script", and "ROME's `compute_v` assumes right padding and has no check against left padding"; do not call it an EasyEdit bug (EasyEdit sets right padding for ROME on Qwen by default, `editor.py:134-136`), say the authors' edits "may have been affected" (their stored edits have not been seen), and use only the measured size, 3.5 times larger (median norm ratio, range 1.4-7.2). The MMD row was rerun the same night (7B 12/100, control 6/100; 1.5B 44/100, control 6/100). Test 2 ran on 2026-12-07 (LOG, 14:20 UTC; `docs/RUN_authors_script.md`): the authors' reversal script, on a copy with the three changes in `_AUTHORS_PATCHES`, gives 6/62 = 9.7% at q=3 and the same call as our sweep on all 62 edits, so our replay and scoring are ruled out and the published script does not give the paper's q=3 figure on these records; which code and edits made Table 2 is still not shown by any run. Next, the author's call: the note to the authors. `modal billing report --for today` gives the spend without the dashboard. The blog post (Claude Doc, see DOC_EDITS.md) has open suggestions with the rel31 result and corrected "authors' code" wording, waiting for the author. Remaining before launch: the q=3 decision, the author's read-through, the Zenodo link, sending the email, publishing. SPAR fellow applications open Dec 16, 2026.
Direction (LOG 2026-11-02 17:50, Master Plan v4): research and open benchmark, not a startup. The contribution is a return-to-model standard with controls, and a cross-method comparison of undo designs. After the post, in order: MMD power calibration, GRACE rollback (EasyEdit), LoRA-per-edit, MEMIT batch-minus-one / AlphaEdit, a second model family. Measured wording in all write-ups; no "catastrophic" or "unprecedented".
See the Roadmap in README.md.
