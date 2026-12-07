# Runbook: the same 62 edits made with left padding (test 1)

Plan and predictions: LOG.md, "2026-12-06 (evening): plan and predictions, two checks before writing to the authors".
Windows PC, PowerShell. Project `D:\retractbench`, Modal client `D:\modal-venv`, the authors' repository
`D:\trace-and-reverse` (uploaded by `modal_app.py`). Rules from CLAUDE.md: always `modal run --detach`, wait about 20
seconds between launches, keep files off C:, never hand-edit `results/`.

What it does: makes the 62 edits of `cases/counterfact_rel31x2.jsonl` again, in the same image as the Nov 23 export
(`authors_image`, torch 2.0.1), with one change: the tokenizer pads on the left, as the authors'
`edit_and_store_weights.py` sets it. Then it compares the edits with the Nov 23 ones and runs the q sweep on them.
Expected GPU time: the export took 710 s on Nov 23, plus the sweep; about half an hour of A100 at most, a dollar or two
of the monthly credit.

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

## 2. Dry run, 1 edit

```powershell
$env:MODAL_IMAGE_BUILDER_VERSION = "2025.06"
D:\modal-venv\Scripts\modal.exe run --detach scripts/modal_app.py --step export --tag rel31_7b_leftpad_dry --cases cases/counterfact_rel31x2.jsonl --padding-side left --limit 1
```

The log must show `model ... dtype torch.float32, editing ... padding side left`, then `1/1 ... rewrite_acc`, and end
with `ALL DONE`. If it says `padding side right`, stop: the option did not reach the script.

## 3. The 62 edits

```powershell
D:\modal-venv\Scripts\modal.exe run --detach scripts/modal_app.py --step export --tag rel31_7b_leftpad --cases cases/counterfact_rel31x2.jsonl --padding-side left
```

The same tag resumes from the checkpoint if it is interrupted. Done when the log ends with
`N/62 edits with rewrite_acc 1.0` and `ALL DONE`. Write down N and the time. Some edits may fail with left padding;
that is part of the result, not a reason to stop.

## 4. Fetch the edit file and compare

```powershell
D:\modal-venv\Scripts\modal.exe volume get retractbench-vol data/easyedit_rome/rel31_7b_leftpad.pt D:\scratch\rel31_7b_leftpad.pt
Get-FileHash D:\scratch\rel31_7b_leftpad.pt -Algorithm SHA256
.\.venv\Scripts\python.exe scripts\compare_exports.py data\easyedit_rome\rel31_7b.pt D:\scratch\rel31_7b_leftpad.pt results\<stamp>_rel31_leftpad_compare.json
```

`<stamp>` is the date and time, e.g. `20261207T1400`. A is the Nov 23 export (right padding), B the new one (left).
Read the norm ratio B/A from this printout, not from the stored `update_fro` fields (LOG 2026-12-06). `meta_b` must show
`padding_side: left`.

## 5. The q sweep on the new edits

This step runs whatever step 4 shows: the decision rule in LOG.md needs the q=3 reversal either way.

```powershell
D:\modal-venv\Scripts\modal.exe run --detach scripts/modal_app.py --step sweep --tag rel31_7b_leftpad --cases cases/counterfact_rel31x2.jsonl
```

Done when the log prints the table and the saved file name.

## 6. Fetch the sweep and record

```powershell
D:\modal-venv\Scripts\modal.exe volume get retractbench-vol rb/results/<sweep file name> results\
```

The run file goes into `results/` unchanged. Read `table` (all edits) and `table_their_filter` (rewrite_acc 1.0 only,
the edits `edit_and_store_weights.py` keeps), and `per_case[].spectrum` for where the edits now sit. Then write the
result entry in LOG.md against the two predictions and the decision rule, note the Modal credit, and open one pull
request with the run files and the entry. The `.pt` file stays untracked; its SHA256 goes in the entry.
