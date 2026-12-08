# Runbook: token-level proof of the left-padding index misread in compute_v

For the Claude Code session on the Windows PC. PowerShell. Project `D:\retractbench`, the authors' repository
`D:\trace-and-reverse` (commit d783bc1) with its venv, Modal client `D:\modal-venv`. Rules from CLAUDE.md: always
`modal run --detach`, wait about 20 seconds between launches, everything on D:, never C: (`HF_HOME=D:\hf-cache`,
scratch files in `D:\scratch`), never hand-edit `results/`.

Work on the branch `padding-bug-proof` only. Commit and push to that branch. Do not open a pull request, and do not
edit LOG.md or README.md: the lead session writes the LOG entry from what you send back.

## What is being shown

`docs/ANALYSIS_reversal_predictors.md`, section A2, reads the authors' `compute_v`
(`easyeditor/models/rome/compute_v.py`) as follows. It builds one padded batch of 22 prompts (21 context templates
and "{} is a", lines 36-46) and uses indices found in the unpadded prompts (`find_fact_lookup_idx`, lines 244-278):

| Line | What it does | Corrected for left padding? |
| --- | --- | --- |
| 90 | `target_init = cur_out[0, lookup_idxs[0]]` | no |
| 92-96 | `cur_out[i, lookup_idxs[i], :] += delta` for all 22 rows | no |
| 52-54 | `rewriting_targets[i, ex_len - len(target_ids) : ex_len]` | no |
| 124 | KL distribution read at `logits[-1, lookup_idxs[-1]]` | no |
| 179-187 | `cur_input`, `cur_output` through `repr_tools.get_reprs_at_idxs` | yes (`repr_tools.py:155-157`) |

So far this is a reading of the code plus the measured norms. Two things make it a proof:

1. Tokens (step 1, free): with the real Qwen2.5-7B tokenizer, which token sits at row 0, index `lookup_idxs[0]` of
   the left-padded batch, for each of the 62 records.
2. Activations (step 2, about $2): during the real edits, the norm of the layer-5 MLP output at that index and at
   the subject's real index.

Predictions (the lead session copies these into LOG.md before step 2 is launched; ask for that if it has not happened):
- Step 1, right padding: 0 of 62 records misread, all 1,364 rows and all 1,302 target rows on the intended columns.
- Step 1, left padding: `target_init` is read at the wrong index in 62 of 62 records. Whether that index holds a
  padding token (`<|endoftext|>`) or another real token is what the run shows; with a toy tokenizer it was padding
  in every record.
- Step 2: `read_norm` is the 166-225 the left-padded log prints as "Change in target norm: X to ..." and
  `true_norm` is the 9-44 of the right-padded edits (A2 table). The update norms equal those of the Dec 7
  left-padded export.

## 0. Pull, test, check the credit

```powershell
cd D:\retractbench
git fetch origin
git checkout padding-bug-proof
git pull
git status --short          # must print nothing
.\.venv\Scripts\python.exe -m pytest -q
cd D:\trace-and-reverse; git log --oneline -1; cd D:\retractbench    # must show d783bc1
```

Open https://modal.com/settings (Usage and Billing) and note the remaining credit and the date. Stop if less than $5
is left.

## 1. Token check on the CPU (free)

Runs in the authors' venv, so the tokenizer library is the one that made the edits (transformers 4.46.2) and their
own `find_fact_lookup_idx` is imported and compared with ours. It downloads only the tokenizer files (a few MB).

```powershell
$env:HF_HOME = "D:\hf-cache"
$env:TRACE_AND_REVERSE = "D:\trace-and-reverse"
D:\trace-and-reverse\.venv\Scripts\python.exe scripts\padding_lookup_check.py --out results\<stamp>_padding_lookup_check.json
```

`<stamp>` is the UTC date and time, e.g. `20261208T1500`. The defaults are `Qwen/Qwen2.5-7B`,
`cases/counterfact_rel31x2.jsonl`, `configs/easyedit_rome_qwen2.5-7b.yaml` and
`configs/context_templates_seed42.json` (the 21 templates printed in `results/logs/modal_rel31_7b_leftpad.log`).

Check before committing:
- The first line says `62 records, 21 templates + the KL prompt, fact_token subject_last` (22 rows per batch) and
  `lookup indices: reimplemented, and equal to the authors' find_fact_lookup_idx for every prompt`. If it says the
  authors' code was not imported, the result still stands (the script's own arithmetic is tested); put
  `meta.authors_import_error` in the message back.
- `padding right`: 0/62 misread, 1364/1364 rows, 1302/1302 target rows. Anything else means the script or the
  templates are wrong: stop and report.
- For cf0 the JSON must agree with the log (`Lookup index found: 7 | ... | Token: ux`):
  `records[0].left.lookup_idxs[0] == 7` and `records[0].left.true_token == "ux"`.

Commit the JSON (unchanged) with the printed summary in the commit message, and push:

```powershell
git add results\<stamp>_padding_lookup_check.json
git commit -m "Padding lookup check with the Qwen2.5-7B tokenizer: <the two 'target_init' lines of the printout>"
git push
```

## 2. The 62 left-padded edits again, recording what compute_v reads (Modal, hard cap $4)

Export only. No sweep, no scoring. `--record-lookup` adds read-only hooks (`scripts/lookup_recorder.py`); the edits
themselves must come out as on Dec 7. Expected: the Dec 7 export took 1,225 s of edit time, so about 25 minutes of
A100 with loading, about $2 at $3 per hour. Hard cap $4: if the dry run and the full run together pass 75 minutes of
GPU time, stop the app (`D:\modal-venv\Scripts\modal.exe app stop <app id>`) and report. Do not relaunch after a
failure without reading the log; a second failure is a stop.

Dry run, 1 edit:

```powershell
$env:MODAL_IMAGE_BUILDER_VERSION = "2025.06"
D:\modal-venv\Scripts\modal.exe run --detach scripts/modal_app.py --step export --tag rel31_7b_leftpad_lookup_dry --cases cases/counterfact_rel31x2.jsonl --padding-side left --record-lookup --limit 1 2>&1 | Tee-Object results\logs\modal_rel31_7b_leftpad_lookup_dry.log
```

The log must show `--padding-side left --record-lookup` in the `$ python ...` line, `padding side left`, then
`1/1 cf0: rewrite_acc ...` followed by a line starting `lookup: row 0 has N padding tokens in front; target_init read
at index 7`, and `ALL DONE`. The `||update||` of cf0 must equal the one in `results/logs/modal_rel31_7b_leftpad.log`
(`1/62 cf0`). If the lookup line is missing or the norm differs, stop and report.

The 62 edits (wait 20 seconds after the dry run has finished):

```powershell
D:\modal-venv\Scripts\modal.exe run --detach scripts/modal_app.py --step export --tag rel31_7b_leftpad_lookup --cases cases/counterfact_rel31x2.jsonl --padding-side left --record-lookup 2>&1 | Tee-Object results\logs\modal_rel31_7b_leftpad_lookup.log
```

The same tag resumes from the checkpoint if it is interrupted. Done when the log ends with
`59/62 edits with rewrite_acc 1.0` (Dec 7: cf23, cf34 and cf95 fail) and `ALL DONE`. If closing the window cut the
log short, complete it with `modal app logs <app id>`.

## 3. Fetch, compare with the Dec 7 export, extract, commit

```powershell
D:\modal-venv\Scripts\modal.exe volume get retractbench-vol data/easyedit_rome/rel31_7b_leftpad_lookup.pt D:\scratch\rel31_7b_leftpad_lookup.pt
D:\modal-venv\Scripts\modal.exe volume get retractbench-vol data/easyedit_rome/rel31_7b_leftpad.pt D:\scratch\rel31_7b_leftpad.pt
Get-FileHash D:\scratch\rel31_7b_leftpad.pt -Algorithm SHA256          # must be cc33ec61...c197fe (LOG 2026-12-07, test 1)
Get-FileHash D:\scratch\rel31_7b_leftpad_lookup.pt -Algorithm SHA256
.\.venv\Scripts\python.exe scripts\compare_exports.py D:\scratch\rel31_7b_leftpad.pt D:\scratch\rel31_7b_leftpad_lookup.pt results\<stamp>_rel31_leftpad_lookup_compare.json
.\.venv\Scripts\python.exe scripts\lookup_recorder.py D:\scratch\rel31_7b_leftpad_lookup.pt results\<stamp>_rel31_leftpad_lookup.json results\<stamp of step 1>_padding_lookup_check.json
```

(Skip the second `volume get` if `D:\scratch\rel31_7b_leftpad.pt` is still there from test 1 and its hash matches.)

What must hold:
- `compare_exports.py` (A = Dec 7 left-padded export from test 1, B = this one): 62 compared,
  `ratio_outside_0.9_1.1: 0`, `cosine_below_0.99: 0`, `ratio_min` and `ratio_max` within 0.999-1.001,
  `rewrite_acc_post_1_a == rewrite_acc_post_1_b == 59`. That shows recording did not change the edits. If the
  ratios are not 1, report the numbers and commit nothing but the logs.
- `lookup_recorder.py`: `n_with_lookup: 62`, `token_check_row0_equal: 62` and `token_check_lookup_idxs_equal: 62`
  (the batch on the GPU is the batch step 1 built). Then read `read_at_wrong_index`, `read_at_pad`,
  `read_norm_min_median_max` and `true_norm_min_median_max` against the predictions above. For cf0, `read_norm`
  should be the 181.75 the Dec 7 log prints as "Change in target norm: 181.75... to".

Commit the two JSON files and the two logs unchanged, and push to the same branch. The `.pt` files stay untracked.

```powershell
git add results\<stamp>_rel31_leftpad_lookup_compare.json results\<stamp>_rel31_leftpad_lookup.json results\logs\modal_rel31_7b_leftpad_lookup_dry.log results\logs\modal_rel31_7b_leftpad_lookup.log
git commit -m "Left-padded export with --record-lookup: <read_at_pad>/62 read at padding, norms <read median> against <true median>"
git push
```

## What to send back

- The printed summary of step 1, and `meta.lookup_source`.
- The summary lines of `compare_exports.py` and `lookup_recorder.py`.
- The SHA256 of `rel31_7b_leftpad_lookup.pt`, the GPU time of both Modal runs, and the Modal credit before and after
  with the date of each reading.
- The commit hashes pushed, and any step that failed with the last 30 lines of its log.
