# Runbook: the authors' reversal script on the same 62 edits (test 2)

Plan and predictions: LOG.md, "2026-12-06 (evening): plan and predictions, two checks before writing to the authors".
Run this only after test 1 (`docs/RUN_padding_side.md`), and only if test 1 does not explain the q=3 gap.
Windows PC, PowerShell. Project `D:\retractbench`, Modal client `D:\modal-venv`, the authors' repository
`D:\trace-and-reverse` at d783bc1 (uploaded by `modal_app.py`). Rules from CLAUDE.md: always `modal run --detach`, wait
about 20 seconds between launches, keep files off C:, never hand-edit `results/`.

What it does: runs `trace-and-reverse/src/reversing_single_edits.py` from the authors' repository once for each of the
62 records (instance 0 and 1 of each of the 31 relations), so their code makes each edit, truncates it and stores the
predictions, and then scores their CSV files on the PC. Three changes are made to a copy of their script at run time
(their file is not touched; the list is in `scripts/modal_app.py`, `_AUTHORS_PATCHES`):
1. q and r stop at 20. As published, the script runs to the matrix rank, 3584 on 7B, which would take days per edit.
2. The relation is matched exactly. As published it matches by substring and its own assert stops P176, P178, P190 and
   P276.
3. The CSV files go to the Modal volume (`rb/authors_reversal`), not into the container.

Their script needs `dsets/counterfact.json`, which is not in their repository; the cloud step downloads the public
CounterFact file (the same one our case files come from) to the volume once.

Expected GPU time: each record is its own process that loads the 7B model twice, edits and runs 42 truncations of 5
tokens; about 3 minutes each, about 3 hours in all, on the order of $8-10 of the monthly credit. Check the credit first.

## 0. Check the Modal credit first

Open https://modal.com/settings (Usage and Billing) and note the remaining credit and the date. Stop if it is under $15.

## 1. Pull

```powershell
cd D:\retractbench
git checkout main
git pull
git status --short          # must print nothing
cd D:\trace-and-reverse; git log --oneline -1; cd D:\retractbench    # must show d783bc1
```

## 2. Dry run, 1 record

```powershell
$env:MODAL_IMAGE_BUILDER_VERSION = "2025.06"
D:\modal-venv\Scripts\modal.exe run --detach scripts/modal_app.py --step authors_reversal --tag authors --cases cases/counterfact_rel31x2.jsonl --relations P103 --instances 0
```

The log should show the matrix shape `(3584, 18944)`, `ranks: 21`, the edit's loss lines, and end with `failed: none`
and `ALL DONE`. Write down how long it took. If a patch target is "not found exactly once", stop: the authors'
repository is not at d783bc1.

## 3. All 62

```powershell
D:\modal-venv\Scripts\modal.exe run --detach scripts/modal_app.py --step authors_reversal --tag authors --cases cases/counterfact_rel31x2.jsonl
```

A record that is already done is skipped ("Already there!"), so the same command resumes after an interruption. Done
when the log ends with `failed: ...` and `ALL DONE`. A failed record is most likely an edit below rewrite_acc 1.0,
which their script skips; list them in the LOG entry.

## 4. Fetch and score

```powershell
D:\modal-venv\Scripts\modal.exe volume get retractbench-vol rb/authors_reversal D:\scratch\authors_reversal
.\.venv\Scripts\python.exe scripts\score_authors_reversal.py D:\scratch\authors_reversal results\<stamp>_authors_reversal_score.json --sweep results\20261124T032936_svd_q_sweep_easyedit_counterfact_rel31x2.json
```

The printout gives, for q 0-20, first-token reversal, 5-token reversal, edit kept and mean KL, the paper's figure where
there is one, and how many edits agree with our sweep. The CSV files themselves are run outputs: copy the folder into
`results/authors_reversal_<stamp>/` unchanged.

## 5. Record

Write the result entry in LOG.md against the two predictions, note the Modal credit, and open one pull request with
the run files, the score file and the entry.
