# Runbook: 50-fact trace test (Hamming-MMD, 20 samples per probe) on Qwen2.5-7B and 1.5B

For the Claude Code session on the Windows PC. PowerShell. Project `D:\retractbench`, Modal client `D:\modal-venv`.
Rules from CLAUDE.md: always `modal run --detach`, wait about 20 seconds between launches, everything on D:, never
C:, never hand-edit `results/`.

Work on the branch `trace50` only. Commit and push to that branch. Do not open a pull request, and do not edit
LOG.md or README.md: the lead session writes the result entry from what you send back. The plan and predictions
are in LOG.md, entry "2026-12-08 (15:20 UTC)", committed before any of these runs.

**Budget.** Andy's go-ahead covers the Modal credit left this month, about $12. Stop before any launch that would
take the projected total past the credit left minus $1, and report the projection instead of running. Never top up.

## What is run

The MMD trace test of `scripts/run_stat_undo.py` on the first 50 facts of `cases/counterfact_100_seed0.jsonl`,
SVD undo only, with 20 samples per probe instead of 10 (`--n-samples 20`, new in `modal_app.py`). Four jobs:

| Tag | Model | Edits | Undo | Control? |
| --- | --- | --- | --- | --- |
| `ee_cf50_7b_q15_n20` | Qwen2.5-7B | `cf100_7b` | SVD q=15 | no |
| `ee_cf50_7b_q15_n20_nulledit` | Qwen2.5-7B | `cf100_7b` | SVD q=15 | `--null-edit` |
| `ee_cf50_15b_q3_n20` | Qwen2.5-1.5B | `cf100` | SVD q=3 | no |
| `ee_cf50_15b_q3_n20_nulledit` | Qwen2.5-1.5B | `cf100` | SVD q=3 | `--null-edit` |

Every run file now carries a `cost` block (GPU seconds per case, total, estimated dollars at $3 per A100-80GB
hour) from PR 19, which this branch is built on.

## 0. Pull, test, note the credit

```powershell
cd D:\retractbench
git fetch origin
git checkout trace50
git pull
git status --short          # must print nothing
.\.venv\Scripts\python.exe -m pytest -q
```

Open https://modal.com/settings (Usage and Billing) and note the remaining credit and the time. Stop if less than
$4 is left.

## 1. Dry run: 2 facts on 7B (about $0.30)

```powershell
$env:MODAL_IMAGE_BUILDER_VERSION = "2025.06"
D:\modal-venv\Scripts\modal.exe run --detach scripts/modal_app.py --step stat --tag ee_cf50_7b_q15_n20_dry --deltas cf100_7b --modes svd --svd-q 15 --limit 2 --n-samples 20 2>&1 | Tee-Object results\logs\modal_ee_cf50_7b_q15_n20_dry.log
```

When it finishes, copy the run file and read its cost block:

```powershell
D:\modal-venv\Scripts\modal.exe volume get retractbench-vol rb/results/ D:\scratch\rb_results_trace50\
# copy only the new *_stat_undo_ee_cf50_7b_q15_n20_dry.json into results\ unchanged
.\.venv\Scripts\python.exe -c "import json,glob; r=json.load(open(sorted(glob.glob('results/*_stat_undo_ee_cf50_7b_q15_n20_dry.json'))[-1])); print(json.dumps(r['cost'], indent=2)); print(r['args']['n'], [s['comparison'] for s in r['summary']])"
```

Check: `args.n` is 20, the comparisons are `base_vs_base` and `easyedit-rome-svd15`, and the cost block has
`gpu_name` containing A100 and a non-null `estimated_usd`.

Projection, from that cost block (`G` = `total_gpu_seconds`, `W` = `wall_seconds`):

- one 7B job: `P7 = (W + 24 * G * 1.1 + 120) / 3600 * 3` dollars (load once, 48 more facts, 10% for the
  permutation tests, 2 minutes of container start);
- one 1.5B job: half of `P7` (the Dec 7 1.5B runs cost 0.48 of the 7B runs);
- all four: `3 * P7`.

Also read the credit again on the Modal page. Go on only if `3 * P7` is at most the credit left minus $1. If not,
stop and send back `G`, `W`, `P7`, `3 * P7` and the credit left.

## 2. The four runs

Launch them one after another, about 20 seconds apart, so they run in parallel:

```powershell
D:\modal-venv\Scripts\modal.exe run --detach scripts/modal_app.py --step stat --tag ee_cf50_7b_q15_n20 --deltas cf100_7b --modes svd --svd-q 15 --limit 50 --n-samples 20 2>&1 | Tee-Object results\logs\modal_ee_cf50_7b_q15_n20.log
D:\modal-venv\Scripts\modal.exe run --detach scripts/modal_app.py --step stat --tag ee_cf50_7b_q15_n20_nulledit --deltas cf100_7b --modes svd --svd-q 15 --limit 50 --n-samples 20 --null-edit 2>&1 | Tee-Object results\logs\modal_ee_cf50_7b_q15_n20_nulledit.log
D:\modal-venv\Scripts\modal.exe run --detach scripts/modal_app.py --step stat --tag ee_cf50_15b_q3_n20 --deltas cf100 --model Qwen/Qwen2.5-1.5B --modes svd --svd-q 3 --limit 50 --n-samples 20 2>&1 | Tee-Object results\logs\modal_ee_cf50_15b_q3_n20.log
D:\modal-venv\Scripts\modal.exe run --detach scripts/modal_app.py --step stat --tag ee_cf50_15b_q3_n20_nulledit --deltas cf100 --model Qwen/Qwen2.5-1.5B --modes svd --svd-q 3 --limit 50 --n-samples 20 --null-edit 2>&1 | Tee-Object results\logs\modal_ee_cf50_15b_q3_n20_nulledit.log
```

While they run, check the Modal usage page now and then. If the spend since step 0 passes the credit left minus
$1 before they finish, stop all four (`modal app stop <app id>`) and report what finished.

## 3. Copy, compare, push

```powershell
D:\modal-venv\Scripts\modal.exe volume get retractbench-vol rb/results/ D:\scratch\rb_results_trace50\
# copy the four new *_stat_undo_ee_cf50_*.json files into results\ unchanged
.\.venv\Scripts\python.exe scripts\compare_stat_undo.py --undo results\<7B undo file> --control results\<7B control file>
.\.venv\Scripts\python.exe scripts\compare_stat_undo.py --undo results\<1.5B undo file> --control results\<1.5B control file>
git add results\*_stat_undo_ee_cf50_*.json results\logs\modal_ee_cf50_*.log
git commit -m "Results: 50-fact trace test, 7B q=15 and 1.5B q=3, 20 samples per probe"
git push
```

Note the Modal credit left at the end.

## 4. Send back

- The two `compare_stat_undo.py` outputs, whole.
- Each run's `cost.estimated_usd` and `cost.total_gpu_seconds`, and the Modal page's credit before step 1, after
  step 1 and at the end.
- The commit hash pushed to `trace50`, and anything that went wrong.
