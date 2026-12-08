# Proof: with left padding, the authors' ROME reads its starting vector from a padding token

2026-12-07. Runbook `docs/RUN_padding_proof.md`, predictions in LOG.md (committed in 8c96b8c before either run).
This turns the code reading in `docs/ANALYSIS_reversal_predictors.md` (section A2) into measurements: the token
check uses the real Qwen2.5-7B tokenizer, and the activation check records what the real edits read on the GPU.

## What the authors' `compute_v` does with a left-padded batch

`easyeditor/models/rome/compute_v.py` in github.com/paulyoussef/trace-and-reverse at d783bc1 builds one padded batch
of 22 prompts (21 context templates plus "{} is a") and finds every index in the unpadded prompt
(`find_fact_lookup_idx`, lines 244-278). Four uses of those indices are not shifted for left padding:

| Line | Use | Shifted for left padding? |
| --- | --- | --- |
| 90 | `target_init = cur_out[0, lookup_idxs[0]]`, the vector the edit starts from and the norm limit scales with | no |
| 92-96 | `delta` added at `lookup_idxs[i]` in every row | no |
| 52-54 | rewriting targets placed at `ex_len - len(target_ids) : ex_len` | no |
| 124 | KL distribution read at `lookup_idxs[-1]` | no |
| 179-187 | `cur_input`, `cur_output` through `repr_tools.get_reprs_at_idxs` | yes (`repr_tools.py:155-157`) |

## Step 1: tokens (CPU, free)

`scripts/padding_lookup_check.py` with the Qwen2.5-7B tokenizer in the authors' venv (transformers 4.46.2). Its index
arithmetic agreed with the authors' own `find_fact_lookup_idx` for every prompt. Output
`results/20261207T1844_padding_lookup_check.json` (SHA256 c85f9007...011805).

| 62 records, 22 rows each | Right padding | Left padding |
| --- | --- | --- |
| `target_init` read at the wrong position | 0/62 | 62/62, all at a padding token |
| `delta` added at the subject's token | 1364/1364 rows | 558/1364 rows (124 at a padding token) |
| Rewriting targets on the intended columns | 1302/1302 rows | 558/1302 rows |
| KL row read at the right column | 62/62 | 0/62 |
| Padding tokens in front of row 0 (min / median / max) | 0 / 0 / 0 | 9 / 11 / 12 |

Row 0 is the bare prompt, the shortest in the batch, so it always carries padding in front, and its subject index
(1 to 10 here) is always inside that padding.

## Step 2: activations (Modal A100, $1.02)

The 62 left-padded edits made again with `easyedit_rome_export.py --record-lookup`, which records row 0's input ids
and the layer-5 MLP output at the index `target_init` is read from and at the subject's real index. Output
`results/20261207T1908_rel31_leftpad_lookup.json` (SHA256 237c6278...4840); logs
`results/logs/modal_rel31_7b_leftpad_lookup{_dry,}.log`.

- Recording changed nothing: against the Dec 7 left-padded export, all 62 update norms have ratio 1.0 and cosine at
  least 0.99999999999999, and 59 of 62 reach rewrite_acc 1.0 in both
  (`results/20261207T1908_rel31_leftpad_lookup_compare.json`, SHA256 633709b8...ff97).
- The input ids on the GPU equal the batch step 1 built, for all 62 records.
- The vector `target_init` takes has norm 165.7 / 181.7 / 225.4 (min / median / max), the "Change in target norm"
  the Dec 7 log prints. The MLP output at the subject's real index has norm 9.2 / 18.4 / 43.7, the range of the
  right-padded edits' `target_init`.
- cf0, from the dry run's log: row 0 has 11 padding tokens in front; `target_init` is read at index 7, token id 151643
  (Qwen's `<|endoftext|>`, set as the pad token), norm 181.754; the subject's last token "ux" is at index 18, norm
  21.445.

Every prediction in the LOG entry held.

## What this settles and what it does not

- Settled: with `padding_side = "left"`, which the authors' `edit_and_store_weights.py:87` sets, their ROME starts
  every edit in this set from a padding token's activation about 10 times the size of the subject's, adds `delta`
  at the wrong positions in most rows and trains on misplaced targets. That is why left-padded edits are 3.5
  times larger (median norm ratio, range 1.4-7.2), never hit the norm limit, and are reversed at 71% at q=3 against 9.7% (ANALYSIS A2, test 1).
- Not settled: whether the paper's Table 2 edits were made this way. Their reversal script sets right padding
  (`reversing_single_edits.py:339`), and neither padding reproduces Table 2 on our edits. We have not seen the
  authors' stored edits; they may have been affected.
- How to describe it (added 2026-12-08 after an independent second look on Dec 7): ROME's `compute_v` assumes
  right padding and has no check against left padding. EasyEdit sets right padding for ROME on Qwen by default
  (`editor.py:134-136`, in the authors' copy and in current upstream); `edit_and_store_weights.py:87` switches it to
  left afterwards. So this is an unsupported left-padding setting in the authors' storage script, not a fault in
  EasyEdit's defaults.
- Upstream EasyEdit: the independent second look (Dec 7) found the same unshifted read in current upstream
  (`compute_v.py:99`), with right padding still the default, so an upstream issue would be a request for a check
  against left padding, not a bug report. Not re-checked from this repository.
