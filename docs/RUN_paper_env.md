# Runbook: the same 62 edits in the authors' declared environment

Plan and predictions: LOG.md, "2026-12-01: plan and predictions, the authors' declared library versions". Run on
2026-12-06 (steps 0-4; step 5 not needed): result in LOG.md, 2026-12-06. Kept for reproduction. Windows PC, PowerShell. Project `D:\retractbench`, Modal client `D:\modal-venv`. Rules from
CLAUDE.md: always `modal run --detach`, wait about 20 seconds between launches, keep files off C:, never hand-edit
`results/`.

What it does: makes the 62 edits of `cases/counterfact_rel31x2.jsonl` again with the authors' EasyEdit, in an image
that follows their `env.yml` (torch 1.11.0+cu113, numpy 1.26.4, transformers 4.46.2; Python 3.10, not the declared
3.9, which Modal can no longer run -- LOG 2026-12-06, so this varies torch and numpy only; see the header of
`scripts/modal/requirements_paper_env.txt` for what could not be followed exactly), and compares each edit with the
one already on the volume (`rel31_7b`, made on Nov 23 with Python 3.10 and torch 2.0.1). Only the export runs on a
GPU. The comparison is pure CPU, on the PC.

## 0. Check the Modal credit first

Open https://modal.com/settings (Usage and Billing) and note the remaining credit and the date.

## 1. Pull

```powershell
cd D:\retractbench
git checkout main
git pull
git status --short          # must print nothing
.\.venv\Scripts\python.exe -m pytest -q
```

## 2. Dry run, 1 edit (also builds the new image, which takes a few minutes the first time)

```powershell
$env:MODAL_IMAGE_BUILDER_VERSION = "2025.06"
D:\modal-venv\Scripts\modal.exe run --detach scripts/modal_app.py --step export --env paper --tag rel31_paperenv_dry --cases cases/counterfact_rel31x2.jsonl --limit 1
```

The log should show `model ... dtype torch.float32`, then `1/1 ... rewrite_acc`, and end with `ALL DONE`. If the image
build fails, stop and send back the last 30 lines of the build log; do not change the pins by hand.

## 3. The 62 edits

```powershell
D:\modal-venv\Scripts\modal.exe run --detach scripts/modal_app.py --step export --env paper --tag rel31_7b_paperenv --cases cases/counterfact_rel31x2.jsonl
```

The same tag resumes from the checkpoint if it is interrupted. Done when the log ends with
`N/62 edits with rewrite_acc 1.0` and `ALL DONE`. Write down N and the time. On Nov 23 the same 62 edits took 710 s.

## 4. Fetch both edit files and compare

```powershell
D:\modal-venv\Scripts\modal.exe volume get retractbench-vol data/easyedit_rome/rel31_7b_paperenv.pt D:\scratch\rel31_7b_paperenv.pt
Get-FileHash D:\scratch\rel31_7b_paperenv.pt -Algorithm SHA256
.\.venv\Scripts\python.exe scripts\compare_exports.py data\easyedit_rome\rel31_7b.pt D:\scratch\rel31_7b_paperenv.pt results\<stamp>_rel31_paperenv_compare.json
```

`<stamp>` is the date and time, e.g. `20261203T1400`. A is the Nov 23 export (torch 2.0.1), B the new one (torch 1.11).
The printout gives the norm ratio B/A, the cosine between the two updates, the rewrite_acc counts, whether the
context templates were the same, and both environments.

## 5. Only if the decision rule in LOG.md calls for it: the q sweep on the new edits

```powershell
D:\modal-venv\Scripts\modal.exe volume put retractbench-vol D:\scratch\rel31_7b_paperenv.pt data/easyedit_rome/rel31_7b_paperenv.pt   # only if it is not already there
D:\modal-venv\Scripts\modal.exe run --detach scripts/modal_app.py --step sweep --tag rel31_7b_paperenv --cases cases/counterfact_rel31x2.jsonl --deltas rel31_7b_paperenv
```

The file on the volume is already there after step 3, so the `put` line is normally not needed. Fetch the sweep
file as in `docs/RUN_rel31.md` step 8 and read `reversal_1` at q = 1, 2, 3, 10, 15.

## Rough time and cost

Export: about 12 minutes of A100 plus the image build and model load, so well under one GPU-hour. The sweep, if it
is run, took 46 minutes on Nov 23. Expect a few dollars of credit at most; the dashboard figures before and after are
the real answer.

## What to send back

- The credit before and after, with dates.
- Step 2 and 3: the `N/62` line, the time, and any step that failed or was repeated (last 30 lines of its log).
- Step 4: the whole printout of `compare_exports.py`, the SHA256 of the new file, and the comparison file itself.
- Step 5, if run: the sweep file.
