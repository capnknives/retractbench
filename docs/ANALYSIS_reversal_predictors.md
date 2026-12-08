# Analysis: what predicts reversal edit by edit, and the authors' settings against ours

2026-12-07. No GPU, no new model runs. Study A is `scripts/analyze_reversal_predictors.py` on committed files;
its output is `results/20261207T1602_reversal_predictors.json` (SHA256 0f0a0e7a...5e17a9c), and every count
below is in that file. Study B is a reading of the authors' repository
(github.com/paulyoussef/trace-and-reverse at d783bc1) against ours at f42c340; their code was read, not run.

Criterion throughout: first-token reversal. After dropping the top q singular components of the edited matrix,
the first greedy token on the edited prompt equals the unedited model's first token. Youssef et al. (ICLR 2026)
score the next token; how their 5 stored tokens become Table 2 is not in their repository, so this is our
reading. Where the 5-token criterion (all 5 generated tokens equal to base) is used it is named.

The edits: 62 CounterFact records (`cases/counterfact_rel31x2.jsonl`, the paper's 31 relations, 2 each), ROME on
Qwen2.5-7B layer 5 with the authors' EasyEdit and config. 62 made with right padding
(`results/20261124T032936_svd_q_sweep_...json`), and the same records made with left padding, of which 59 reached
rewrite_acc 1.0 (`results/20261207T033956_svd_q_sweep_...json`). 121 edits in all.

## Summary

1. Under right padding the size of an edit is set by one hyperparameter. EasyEdit's own prints show the norm limit
   (`clamp_norm_factor: 4`) binding in 60 of 62 edits, so the update's norm is 4 x ||target_init|| / division
   factor, which comes out at 4.0 to 4.6 for three quarters of the edits (median 4.24). That is below the
   matrix's top singular value (8.43) and about level with its 5th and following ones (the 20th is 4.16), which
   is where these edits land.
2. Under left padding the size is set by a misread position, not by the optimiser. `target_init` is read at an
   index counted as if the padding were on the right; its norm is 166 to 225 where the subject's is 9 to 44
   (4 to 22 times larger, median 10). The norm limit never binds (0 of 59) and all 59 edits use all 25 steps.
   The update's norm is 239 to 294 divided by the division factor, so it tracks the division factor almost
   exactly (Spearman -0.99).
3. Being among the top q components of the edited matrix is necessary for reversal at q in both runs (one
   exception in 605 edit-by-q calls) but it is not sufficient, and no single norm threshold explains both runs.
   Right-padded edits are reversed once their own component is dropped (32 of the 50 that are ever reversed, at
   exactly the next q). Left-padded edits are all the top component, yet only 24 of 59 are reversed at q=1; the
   ones that are, are at least about 1.6 times the top singular value.
4. No mix or rescaling of our two sets of edits reproduces the paper's five figures. The paper's curve is below
   our left-padded first-token curve and above our left-padded 5-token curve at every q, and above both
   right-padded curves at q <= 3. The closest single adjustment is the left-padded curve times 0.81 (worst miss
   8 points, at q=2). This is arithmetic on our curves, not a finding about the paper's edits.
5. In the authors' repository, the only setting that differs between the script that stores edits and the
   script that reverses edits is the padding side. Everything else that sets the edit is the same code and a
   byte-identical config. What cannot be compared is the step from stored predictions to Table 2, which is
   not published.

## Study A: what predicts reversal

### A1. The measured curves

First-token reversal, 95% Wilson intervals (`retractbench.stats.wilson_ci`). The paper's interval assumes 310
edits per cell (31 relations x 10); its own n is not published.

| q | Right padding (62) | Left padding (59) | Paper, Table 2 | Left, 5 tokens |
| --- | --- | --- | --- | --- |
| 1 | 0/62 = 0.0% (0.0-5.8) | 24/59 = 40.7% (29.1-53.4) | 31.9% (27.0-37.3) | 7/59 = 11.9% |
| 2 | 3/62 = 4.8% (1.7-13.3) | 32/59 = 54.2% (41.7-66.3) | 51.9% (46.4-57.4) | 16/59 = 27.1% |
| 3 | 6/62 = 9.7% (4.5-19.5) | 42/59 = 71.2% (58.6-81.2) | 53.6% (48.0-59.0) | 23/59 = 39.0% |
| 10 | 41/62 = 66.1% (53.7-76.7) | 47/59 = 79.7% (67.7-88.0) | 62.9% (57.4-68.1) | 34/59 = 57.6% |
| 15 | 45/62 = 72.6% (60.4-82.1) | 46/59 = 78.0% (65.9-86.6) | 62.6% (57.1-67.8) | 30/59 = 50.8% |

Never reversed at any q from 0 to 20: 12/62 right, 10/59 left. Of the 59 records present in both runs, 8 are
never reversed under either padding (cf0, cf1, cf100, cf141, cf209, cf59, cf8, cf89), 4 under right only, 2
under left only. So roughly a sixth of these facts do not come back at any q we tried, whichever way the edit
was made; that is a property of the fact and prompt more than of the edit.

### A2. What sets the size of an edit (measured, from EasyEdit's prints)

ROME's update is `u v^T` with `u` of norm 1 and `v = (target_init + delta - cur_output) / division`
(`easyeditor/models/rome/compute_v.py:175,190` in the authors' repository). EasyEdit prints the pieces for every
edit: "Change in target norm: ||target_init|| to ...", "Delta norm" (the norm of the numerator), "Division
Factor". They are in two committed console logs: `results/logs/modal_rel31_7b_leftpad.log` (left padding) and
`results/logs/modal_authors_reversal.log` plus `..._dry.log` (right padding; this is the authors' reversal script
making the same 62 edits, and its update norms match the export behind the right-padding sweep to within 0.2%).
All 63 printed lists of context templates are identical, across both paddings.

| | Right padding (62) | Left padding (59) |
| --- | --- | --- |
| Norm of `target_init`, median (min-max) | 18.4 (9.2-43.7) | 181.4 (165.7-225.3) |
| Norm of the numerator ("Delta norm") | 73.7 (36.6-174.9) | 260.5 (239.2-294.3) |
| Division factor | 17.6 (6.9-45.5) | 17.4 (6.9-45.5); equal to right padding's for every record |
| Numerator over `target_init` | 4.00 in 60 of 62 (2.78 and 3.14 in the other two) | 1.30-1.57, never 4 |
| Edits that ran all 25 steps | 11 of 62 (median 12 steps) | 59 of 59 |
| Loss at the last step | below 0.05 in 45 of 62 | 0.46-1.83 |
| Update norm (spectral), median (min-max) | 4.24 (2.71-7.62) | 16.11 (5.91-39.22) |
| Spearman, update norm against division factor | -0.83 | -0.99 |
| Spearman, update norm against norm of `target_init` | -0.72 | 0.14 |

Reading:
- Right padding. `target_init` equals `cur_output` (both are the MLP output at the subject's last token), so the
  numerator is `delta`, and `delta` is clipped to `clamp_norm_factor x ||target_init||`
  (`compute_v.py:170-173`). The clip binds in 60 of 62 edits. The update norm is therefore
  4 x ||target_init|| / division, and ||target_init|| / division is close to 1 on this layer (median 1.06,
  0.90-1.91). `clamp_norm_factor` is the one hyperparameter that sets the size of these edits; the number of
  steps and the learning rate do not, because the limit is reached and the loss threshold (`compute_v.py:159`)
  stops 51 of 62 edits before step 25.
- Left padding. `compute_v` builds one padded batch (the bare prompt and 20 templated prompts,
  `compute_v.py:36-46`) and takes `target_init` from row 0 at the subject's index in the unpadded prompt
  (`compute_v.py:90`, index from `find_fact_lookup_idx`, `compute_v.py:244-278`, which knows nothing about
  padding). Row 0 is the shortest prompt, so with left padding that index (1 to 10 here) is not the subject.
  That it is a padding position was our reading of the code when this was written; `docs/PROOF_padding_misread.md`
  (2026-12-07, later) measures it: a padding token in 62 of 62 edits. What is measured here is that the vector read there
  has norm 166-225, and that the numerator is then 239-294 for every edit, mostly the difference between
  that vector and the MLP output at the subject. The norm limit is 4 x 166 or more and is never reached.
  The rewriting targets and the positions where `delta` is added are shifted the same way
  (`compute_v.py:52-54,92-96`); `repr_tools.get_reprs_at_idxs` does correct for left padding
  (`repr_tools.py:155-157`), which is why the division factor and `cur_output` are unchanged.
- So a left-padded edit's size is about 260 / division factor: it is large when the subject's key is small.
  It is not the result of a looser optimisation, and a different `clamp_norm_factor`, learning rate or number
  of steps would not make these edits "somewhat smaller" in any simple way (inference from the two rows
  "numerator over target_init" and "ran all 25 steps"; not tested by a run).

### A3. Where the edit lands

"Landing" is the component of the edited matrix that carries most of the edit (`spectrum.best_component` in the
sweep files, searched over the top 20; position 1 is the top component).

- Right padding: no edit is above the top singular value (0/62) and none lands first. Landing positions:
  2nd 4, 3rd 4, 4th 5, 5th 4, 6th 17, 7th 12, 9th 12, 10th 2, 17th or lower 2 (those two have alignment 0.01,
  so they are really outside the top 20). The top singular value of the edited matrix exceeds
  max(edit norm, 8.43) by a median of 0.0005: these edits do not overlap the matrix's own top direction.
- Left padding: 53/59 are above the top singular value and all 59 land first, including the 6 that are below
  8.43. The top singular value of the edited matrix exceeds max(edit norm, 8.43) by 0.19 to 2.41 (median 1.03):
  these edits overlap the matrix's own top direction, so the top component of the edited matrix is a blend of
  the edit and the matrix's first component. The share of the edit that q=1 removes is 0.61 to 1.02
  (quartiles 0.92, 0.97, 0.99).
- Where right-padded edits of known norm land gives brackets for the unedited matrix's singular values, which
  the files do not hold beyond the 1st (8.43) and 20th (4.16): the 2nd is between 5.62 and 5.89, the 3rd about
  5.11, the 4th about 4.76, the 5th about 4.5-4.6. From the 6th on the brackets cross and are not usable: the
  20th is measured at 4.16 and the 6th comes out at about 4.17-4.19, so the 6th to 20th sit within a few
  hundredths of each other and where an edit lands among them says little. This is inference from 62 landing
  positions, not a measurement; a CPU run would measure it (list at the end).

### A4. Rules with nothing fitted

"Correct" counts edits where the rule's call equals the outcome. "Majority" is the leave-one-out count for
always predicting the more common outcome among the other edits; a rule has to beat it to be worth anything.

Rule L: reversed at q if and only if the edit lands within the top q components.

| q | Right: correct (reversed among landed / missed) | Left | Pooled | Majority, pooled |
| --- | --- | --- | --- | --- |
| 1 | 62/62 (none landed) | 24/59 (24 of 59 landed / 0) | 86/121 | 97/121 |
| 2 | 61/62 (3 of 4 / 0) | 32/59 (32 of 59 / 0) | 93/121 | 86/121 |
| 3 | 58/62 (5 of 8 / 1) | 42/59 (42 of 59 / 0) | 100/121 | 73/121 |
| 10 | 43/62 (41 of 60 / 0) | 47/59 (47 of 59 / 0) | 90/121 | 88/121 |
| 15 | 47/62 (45 of 60 / 0) | 46/59 (46 of 59 / 0) | 93/121 | 91/121 |

Rule N: reversed at q if and only if the edit's spectral norm is above the unedited matrix's q-th singular
value (8.43 measured for q=1; the bracket midpoints 5.75 and 5.11 for q=2 and 3, inferred). Correct, pooled:
92/121 at q=1, 93/121 at q=2, 100/121 at q=3. At q=1 that is worse than the majority call (97/121): the rule
says "reversed" for all 53 left-padded edits above 8.43 and 29 of them are not.

What the two rules show:
- Necessity holds in both runs. Of 605 calls (121 edits x 5 values of q), an edit outside the top q was
  reversed once (cf55, right padding, q=3, landing 4th). In the other direction the rule fails often: an edit
  inside the top q is not reversed in 35 of 59 left-padded cases at q=1, 17 of 59 at q=3, and 19 of 60
  right-padded cases at q=10.
- Under right padding the rule is nearly the whole story at low q (61/62 and 58/62 at q=2 and 3). Of the 50
  right-padded edits that are ever reversed, 32 are first reversed at exactly the q that drops their own
  component, 7 one component later, 11 later than that or once before.
- Under left padding the rule says nothing: every edit is the top component, and reversal at q=1 is 24/59.

### A5. Fitted rules, leave-one-out

Everything that was tried is listed, with nothing left out. One feature at a time; the threshold rule is
"reversed if the feature is at least t", t refitted with each edit held out; the logistic regression uses
log2(norm / 8.43) with a small ridge penalty so it stays finite when a feature separates the classes. Counts are
leave-one-out correct calls out of n.

| q | Group (n, reversed) | Majority | Threshold on norm (t) | Logistic on log norm | Threshold on removed share (t) | Threshold on best alignment | Threshold on small division factor |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Right (62, 0) | 62 | 62 | 62 | 62 | 62 | 62 |
| 1 | Left (59, 24) | 35 | 32 (13.4) | 44 | 47 (0.975) | 37 | 43 |
| 1 | Pooled (121, 24) | 97 | 94 (13.4) | 106 | 109 (0.975) | 99 | 95 |
| 2 | Right (62, 3) | 59 | 61 (5.75) | 58 | 61 (0.33) | 58 | 61 |
| 2 | Left (59, 32) | 32 | 51 (13.4) | 50 | 47 (0.964) | 51 | 46 |
| 2 | Pooled (121, 35) | 86 | 110 (13.4) | 107 | 106 (0.964) | 110 | 90 |
| 3 | Right (62, 6) | 56 | 59 (5.30) | 56 | not stored for q=3 | 58 | 57 |
| 3 | Left (59, 42) | 42 | 46 (9.39) | 45 | not stored | 46 | 47 |
| 3 | Pooled (121, 48) | 73 | 102 (9.39) | 101 | not stored | 101 | 81 |
| 10 | Right (62, 41) | 41 | 45 (4.05) | 43 | not stored | 36 | 40 |
| 10 | Left (59, 47) | 47 | 50 (6.64) | 47 | not stored | 50 | 50 |
| 10 | Pooled (121, 88) | 88 | 92 (4.05) | 88 | not stored | 83 | 91 |
| 15 | Right (62, 45) | 45 | 45 (3.73) | 46 | not stored | 46 | 45 |
| 15 | Left (59, 46) | 46 | 45 (6.64) | 44 | not stored | 45 | 45 |
| 15 | Pooled (121, 91) | 91 | 91 (3.73) | 91 | not stored | 92 | 93 |

Also tried: a threshold on the residual, (1 - removed share) x norm (q=1: left 44, pooled 106; q=2: left 46,
pooled 105; right 62 and 61); a pooled logistic regression on log norm plus a padding indicator (106, 108, 101,
90, 89 at q = 1, 2, 3, 10, 15); and the threshold rules at the other q for which the removed share is stored
(4, 8, 16), which are in the result file under `extra_q_4_8_16` and look like the q=3 and q=10 rows.

Reading, with the caveat that these are 59 to 121 edits and differences of two or three calls mean nothing:
- q=1 and 2, left padding: size predicts reversal. By size band (multiples of the top singular value, bands
  fixed before looking at outcomes):

  | Edit norm / 8.43 | n | q=1 | q=2 | q=3 | q=10 | q=15 | Never |
  | --- | --- | --- | --- | --- | --- | --- | --- |
  | below 1 | 6 | 0 | 0 | 1 | 3 | 4 | 2 |
  | 1 to 1.6 | 16 | 0 | 1 | 10 | 10 | 10 | 5 |
  | 1.6 to 2.5 | 18 | 9 | 14 | 14 | 16 | 14 | 2 |
  | above 2.5 | 19 | 15 | 17 | 17 | 18 | 18 | 1 |

  Nothing below 1.6 x 8.43 = 13.5 is reversed at q=1 (0/22); 24 of the 37 above it are. The 16 edits between
  1 and 1.6 are what moves the left-padded curve from 54% at q=2 to 71% at q=3 (1 reversed at q=2, 10 at q=3).
  A single cut on the norm is not stable at q=1 (leave-one-out 32/59, below the majority's 35, because
  outcomes are mixed between 13.5 and 20); the share of the edit that q=1 removes does better (47/59, cut at
  0.975), as does the logistic curve (44/59).
- q=3, right padding: a cut at 5.30, which is the inferred 3rd singular value, gives 59/62 against a majority
  of 56/62. Same rule as landing.
- q=10 and 15: nothing beats the majority call by more than 4 of 121. By then nearly every edit's component
  has been dropped, and what is left is the sixth of facts that never come back (A1) and truncation damage.
- Pooled, the fitted cut on the norm at q=1 to 3 is 13.4, 13.4 and 9.4: it is set by the left-padded edits
  alone, since every right-padded edit is below it. It does not describe the right-padded edits, whose own
  cut is at the q-th singular value (5.75, 5.30).

### A6. Is there one threshold for both runs?

No. Two things are true at once:
- "The edit is among the top q components" (equivalently for right-padded edits, "its norm is above the
  matrix's q-th singular value") is necessary in both runs and close to sufficient under right padding.
- Under left padding it is far from sufficient. A left-padded edit has to be about 1.6 times the top singular
  value before removing one component reverses it, because it overlaps the matrix's own top direction (A3) and
  the top component of the edited matrix is a blend; below that, q=1 removes 61-97% of the edit and takes part
  of the matrix's own first component with it.

In the one range of norms where the two runs overlap (5.91 to 7.62) there are 3 right-padded edits (all
landing 2nd; 2 reversed at q=2 and 3) and 6 left-padded edits (all landing 1st; 0 reversed at q=2, 1 at q=3).
That is the direction the blend account predicts, on 9 edits, which is too few to carry any weight alone.

### A7. What would give about 53.6% at q=3 (inference, not measurement)

All four are arithmetic on our two measured curves or on rules fitted to our 121 edits. None is a measurement of
the paper's edits. Paper: 31.9, 51.9, 53.6, 62.9, 62.6 at q = 1, 2, 3, 10, 15.

| Scenario | q=1 | q=2 | q=3 | q=10 | q=15 | Fits? |
| --- | --- | --- | --- | --- | --- | --- |
| a. Mix, 71% left-padded + 29% right-padded (share set to match q=3) | 29.0 | 40.1 | 53.6 | 75.8 | 76.4 | No: 12 below at q=2, 13-14 above at q=10 and 15 |
| a'. Same, least-squares share 77% | 31.3 | 42.9 | 57.0 | 76.5 | 76.7 | No, same pattern |
| b. Left-padded curve x 0.81 (least squares) | 32.8 | 43.8 | 57.4 | 64.3 | 62.9 | Within 1.5 at q=1, 10, 15; 8 below at q=2, 4 above at q=3 |
| c. Left-padded edits all shrunk to 0.67 of their size (set to match q=3), through the per-q logistic curves of A5 | 21.5 | 31.7 | 53.5 | 63.8 | 66.4 | q=3, 10, 15 yes; 10 and 20 below at q=1 and 2 |
| d. Landing rule (reversed with probability 41/60 if norm above the q-th singular value), left-padded norms x 0.52 | 32.4 | 51.0 | 55.6 | | | Fits q=1-3, but the same rule at x 1 gives 61, 68, 68 where we measured 41, 54, 71, so it does not describe our own left-padded edits |
| d'. Landing rule, right-padded norms x 1.94 (a norm limit of about 7.8 in place of 4) | 26.5 | 66.1 | 68.3 | | | No |
| d''. Landing rule, right-padded norms x 1.27 (set to match q=3; a norm limit of about 5.1) | 2.2 | 18.7 | 56.2 | | | q=3 only |

What this says about the question "would the paper's figure follow if their edits were somewhat smaller than
our left-padded ones?":
- For q=3 alone, yes on paper: by the fitted curves, left-padded edits at two thirds of their size (median
  about 10.8 in place of 16.1) would give 53.5% at q=3 and also the paper's 63% at q=10. But the same shrinking
  gives 21% and 32% at q=1 and 2, where the paper has 32% and 52%. The paper's curve does almost all of its
  rising by q=2 and gains 1.7 points from q=2 to q=3; ours gains 17 there, from the edits between 1 and 1.6
  times the top singular value. Uniformly smaller left-padded edits would put more edits in that band, not
  fewer. So smaller edits do not reproduce the shape.
- And A2 says the mechanism offered for "smaller" is not available: left-padded edits are not limited by the
  norm clamp or by the number of steps. Their size comes from the misread position and the division factor.
  What could change it is whatever changes that position: other context templates (they set how much padding
  the bare prompt gets), another pad token, or a version of `compute_v` that handles left padding. None of
  these is known to differ; the templates printed in our runs are identical everywhere, and the authors'
  templates are not published.
- A mix of left-padded and right-padded edits does not work at any share: it cannot be at the paper's level
  at q=2 and at q=10 at once.
- The observation that holds at all five q: the paper's figure lies between our left-padded 5-token rate and
  our left-padded first-token rate (11.9 < 31.9 < 40.7; 27.1 < 51.9 < 54.2; 39.0 < 53.6 < 71.2;
  57.6 < 62.9 < 79.7; 50.8 < 62.6 < 78.0), and scenario b's constant 0.81 keeps the paper's figure inside the
  left-padded Wilson interval at every q. Left-padded edits scored by a criterion somewhat stricter than
  "first token", or left-padded edits with about a fifth more that never reverse, would both look like that.
  We cannot tell these apart, or tell either from chance agreement, with the files we have: the left-padded
  sweep stored only the 1-token and 5-token calls, not the tokens.
- Right-padded edits cannot give the paper's low-q figures under any criterion at least as strict as first
  token: 0%, 4.8% and 9.7% are already below 31.9%, 51.9% and 53.6%.

### A8. What the files lack

- The unedited matrix's singular values 2 to 19. The sweeps store the 1st and 20th only. A3's brackets stand
  in for them.
- The share of the edit removed at q=3, 10 and 15 (stored for 1, 2, 4, 8, 16).
- The generated tokens of the left-padded sweep (only two yes/no calls per q are stored), which is what a
  2-, 3- or 4-token criterion would need.
- EasyEdit's prints for the Nov 23 right-padding export itself; the right-padding numbers in A2 come from the
  authors' reversal script making the same edits (norms equal to 0.2%).
- Anything on more than 2 records per relation.

## Study B: the authors' settings against ours

Paths on their side are in the authors' repository at d783bc1: `T/` is `trace-and-reverse/src/`, `E/` is
`easyeditor/`. Ours are at f42c340. "Stored edits" means `T/edit_and_store_weights.py`; "their reversal script"
means `T/reversing_single_edits.py`. Our edits come from `scripts/easyedit_rome_export.py`, which calls the
same EasyEdit in their repository, so the editing code itself (`E/models/rome/`) is identical by construction
and every difference is in what the driving scripts set.

### B1. The same on both sides

| Setting | Theirs | Ours |
| --- | --- | --- |
| Config | `hparams/trace-and-reverse/ROME/Qwen2.5-7B.yaml`: `layers: [5]` (l.5), `v_num_grad_steps: 25` (l.7), `v_lr: 5e-1` (l.8), `v_loss_layer: 27` (l.9), `v_weight_decay: 1e-3` (l.10), `clamp_norm_factor: 4` (l.11), `kl_factor: 0.0625` (l.12), `mom2_adjustment: false` (l.13), `context_template_length_params: [[5, 10], [10, 10]]` (l.14), `fp16: false` (l.25) | `configs/easyedit_rome_qwen2.5-7b.yaml`, byte-identical (`diff` is empty). It also equals EasyEdit's stock `hparams/ROME/qwen2.5-7b.yaml` apart from the model path and device (l.2, l.4) |
| Precision | float32: `E/editors/editor.py:65,119` with `fp16: false`; their reversal script's first model load is the default float32 (`T/reversing_single_edits.py:280`); stored matrices are saved as float32 (`T/edit_and_store_weights.py:19-22`) | float32 in the export (`easyedit_rome_export.py:127` prints it), the replay (`src/retractbench/editors/precomputed.py:39`) and the sweep (`--dtype float32`) |
| Covariance | none (`mom2_adjustment: false`; `E/models/rome/compute_u.py:113-125`: u is the normalised mean key) | same code |
| Context templates | sampled once per process from the model, 10 of 5 tokens and 10 of 10 (`E/models/rome/rome_main.py:14,161-180`); seed 42 at import (`E/editors/editor.py:46`) | same code; the 63 template lists printed in our three logs are identical |
| Target and prompt | `target_new` without a leading space, EasyEdit adds one (`rome_main.py:72-74`); prompt is `prompt.format(subject)` (`T/edit_and_store_weights.py:101-105`, `T/reversing_single_edits.py:343-346`) | `easyedit_rome_export.py:162-165` strips our leading space and passes the same strings |
| Pad token | `<|endoftext|>` from `E/editors/editor.py:120`, set again to eos in both scripts (`T/edit_and_store_weights.py:86`, `T/reversing_single_edits.py:338`) | the same token from `editor.py:120`; set again when `--padding-side` is given (`easyedit_rome_export.py:122`) |
| Which edits count | only rewrite_acc 1.0 (`T/edit_and_store_weights.py:117-120`; `T/reversing_single_edits.py:366-368`) | the sweep's second table keeps the same edits (`scripts/sweep_svd_q.py:100,112,151-153`). The check itself sets left padding for its own forward pass and restores it (`E/evaluate/evaluate_utils.py:269-285`), so it does not depend on the script's padding side |
| Truncation | `get_excl_approximation`: rebuild from `U[:, q:], S[q:], V[q:, :]` of a full float32 SVD (`T/reversing_single_edits.py:202-218,372-376,400-411`) | `drop_top_singular`: subtract the top q components (`src/retractbench/editors/rome.py:62-68`). Test 2 measured the same call on 62 of 62 edits at q=3 and 1,301 of 1,302 over q 0-20 |
| Reference | the unedited model's greedy prediction on the edited prompt, taken before the edit (`T/reversing_single_edits.py:350,355-356`) | same (`scripts/sweep_svd_q.py:106`) |
| Max length | `max_length: 40` default (`E/models/rome/rome_hparams.py:39`), used only in the rewrite_acc check as `max(40, prompt length)` (`evaluate_utils.py:267-275`) | same code |

### B2. Every difference found, ranked by how plausibly it moves q=3 reversal into the 50s

1. **Padding side when the edit is made.** The script that stores edits sets `'left'` (`T/edit_and_store_weights.py:87`). Their
   reversal script: `'right'` (`T/reversing_single_edits.py:339`). EasyEdit's own choice for Qwen with ROME is
   `'right'` (`E/editors/editor.py:134-136`), which is what our export used until `--padding-side` was added
   (`easyedit_rome_export.py:106-109,120-123`). This is the only setting that differs between the edits their
   storage script makes and the ones their reversal script makes, and the only difference in this list that a
   run has shown to matter: 9.7% against 71.2% at q=3 (LOG 2026-12-07), through the mechanism in A2. Could it
   put q=3 in the 50s: it is the only thing found that moves q=3 by tens of points, and it overshoots on our 59
   edits (interval 58.6-81.2%). Every other script of theirs that makes edits sets `'right'`
   (`T/reversing_batch_edits.py:308`, `T/reversing_sequential_edits.py:311`, `T/editscope_online.py:495,560,794`).
   The scripts that read stored edits are `T/editscope.py:483`, `T/relation_classification.py:173` and
   `glue_eval/glue_eval_rev.py:141-148`; the last one truncates stored edits at q=15, so at least one reversal
   experiment in the repository ran on left-padded edits.
2. **From stored predictions to Table 2: not published.** Their reversal script writes 5 greedy tokens as text
   per q (`T/reversing_single_edits.py:101-108,403-411,419-426`); nothing in the repository turns the CSV files
   into reversal accuracy. Ours is first token on token ids (`scripts/sweep_svd_q.py:119`). On left-padded edits
   the criterion matters a great deal: 71.2% first token, 39.0% all 5 tokens at q=3, and the paper's figure is
   between the two at every q (A7). Could it put q=3 in the 50s: together with item 1, yes, and it is the only
   pairing found that is compatible with all five of the paper's figures; alone, no (right-padded edits are at
   9.7% under the loosest reading).
3. **Which records, and how many.** Stored edits: walks the first `num x 10` records of the relation and keeps
   the first `num` that reach rewrite_acc 1.0 (`T/edit_and_store_weights.py:71-76,117-120`), so a failed edit is
   replaced by a later record. Their reversal script: the `instance_id`-th record of the relation
   (`T/reversing_single_edits.py:331-333`); on a failed edit it skips (`:366-368`) and the table it then builds
   has columns of unequal length (`:310-315,352-356,419`), so by our reading no file is written and the edit
   simply drops out. A loader for stored edits takes the first files in string order of case id
   (`T/reversing_single_edits.py:34`: `sorted(os.listdir(...))`, so "1000" sorts before "2"), which is a third
   selection. Ours: the first 2 records per relation with at least 200 records
   (`scripts/make_counterfact_cases.py`), and 3 of 62 fail under left padding. The paper has 10 per relation.
   Could it put q=3 in the 50s: only as sampling. 53.6% is outside our left-padded interval, so it would take
   our 2 per relation being unrepresentative of their 10; possible, not likely to be worth 18 points, and
   testable (list below).
4. **Which code reversed the stored edits: not published.** `load_data_from_folder` and `get_edit_data`
   (`T/reversing_single_edits.py:28-57,93-98`) are defined and never called, and `--unedited` only renames the
   output file (`:422-423`) while `--wikitext` uses a name that is never defined (`wikitext_inputs`, `:394-398`).
   The published script also stops on 4 of the paper's 31 relations (`:303-308`, substring match) and runs to
   rank 3584 (`:317-327`). So the published file is not the state that produced a 31-relation table. Whatever
   differed in that state (padding, batching of prompts, the reference prediction) cannot be read from the
   repository. Could it put q=3 in the 50s: unknown by construction.
5. **Editor lifetime, `sequential_edit`, and when templates are sampled.** Theirs: a new `BaseEditor` (a fresh
   model load) for every record (`T/edit_and_store_weights.py:84`, `T/reversing_single_edits.py:335`) and
   `sequential_edit=True` (`:109-115`, `:358-364`). Ours: one editor for all records, `sequential_edit=False`,
   and a check that the matrix is back to its original values after every case
   (`easyedit_rome_export.py:119,163-167`). For a single request the two paths make the same edit
   (`E/editors/editor.py:329-351,390-411`). Templates are cached per process (`rome_main.py:14`): once per
   relation for stored edits, once per record in their reversal script and after an extra model load
   (`T/reversing_single_edits.py:280`), once per export for us. Measured: our export and their reversal script
   printed the same templates and gave update norms equal to 0.2%. Could it put q=3 in the 50s: not under
   right padding (measured). Under left padding the templates decide how much padding the bare prompt gets, so
   templates sampled on other hardware could shift the misread position (A2); not tested, and the authors'
   templates are not published.
6. **Library versions.** Their `env.yml`: python 3.9.12, pytorch 1.11.0, numpy 1.26.4, transformers 4.46.2
   (l.7, 15, 35, 40). Ours: python 3.10, torch 2.0.1, numpy 1.23.5, transformers 4.46.2
   (`scripts/modal_app.py:62-68`). Measured under right padding: the same 62 edits under torch 1.11 and numpy
   1.26.4 have a norm ratio of 1.0000 (0.997-1.001) (LOG 2026-12-06). Not measured under left padding. Could it
   put q=3 in the 50s: no evidence for it.
7. **`clamp_norm_factor`, steps, learning rate.** Identical in the files (B1). Listed because A2 shows what
   each would do. Under right padding the norm limit sets the edit's size outright (60 of 62 edits sit on it),
   so a run made with a limit of about 5 would put most edits at the 3rd singular value and one of about 8 at
   the 1st; steps and learning rate would change little. Under left padding none of the three sets the size.
   Could it put q=3 in the 50s: under right padding a larger limit could (scenario d'' in A7), but it would not
   give the paper's q=1 and q=2, and nothing suggests the file differed.
8. **How predictions are generated.** Theirs decodes and re-tokenises text one token at a time
   (`T/reversing_single_edits.py:101-156`); ours continues token ids. Measured: the same first-token call in
   1,301 of 1,302 cases. Could it put q=3 in the 50s: no.
9. **Three changes we made to run their script** (`scripts/modal_app.py:231-238`): q stops at 20, exact
   relation match, output folder. None touches the edit or a prediction at q <= 20.

Not a difference, but worth stating because the task asked: the stored-edits script has a `--paraphrases` option
that edits on a paraphrase prompt half the time (`T/edit_and_store_weights.py:94-102`) and writes to a separate
folder (`:59-62`); nothing in the repository says Table 2 used it.

### B3. What could not be determined

- Which script and which padding made the edits in Table 2, the paper's n per cell, and its scoring step.
- Whether the authors' context templates equal ours.
- Whether the EasyEdit in their repository is the version their runs used (the repository has one commit), and
  whether upstream EasyEdit ever shipped a different Qwen2.5-7B ROME config or `compute_v` (GitHub history was
  not reachable from this session).
- Whether the vector read under left padding is at a padding token in every case; the code says the index is
  not shifted, the logs give its norm, and no run inspected the token.

## What would settle Table 2, cheapest first

A100-80GB at about $3 per hour all in (CLAUDE.md); $13.18 of the month's credit was left after test 2.

| # | Question | Cheapest way | Cost |
| --- | --- | --- | --- |
| 1 | Which edits and which scoring made Table 2? | Ask the authors, with one number they can check in any log: EasyEdit's line "Change in target norm" for CounterFact case 0 ("The mother tongue of Danielle Darrieux is") on Qwen2.5-7B reads 21.4 to 88.6 with right padding and 181.8 to 253.9 with left padding in our logs. Plus: how the 5 stored tokens become reversal accuracy, and n per cell | No GPU |
| 2 | The unedited matrix's singular values 2-19 (replaces A3's brackets) | SVD of `model.layers.5.mlp.down_proj.weight` (3584 x 18944, one safetensors shard of Qwen/Qwen2.5-7B) on CPU, about a minute; or have `spectrum_report` store the values it already computes the next time a sweep runs | No GPU |
| 3 | Does a criterion between 1 and 5 tokens on left-padded edits give the paper's curve? | Rerun `sweep_svd_q.py` on `rel31_7b_leftpad.pt` (on the volume) with the generated token ids stored, then score prefixes of 1 to 5 tokens. Write the prediction first | About 40 minutes, $2 (the Dec 7 sweep cost $2.03) |
| 4 | Is 71% at q=3 a small-sample figure? | Left-padded export and sweep of 3 more records per relation (93 edits; with the 59 in hand about 150, interval about +/- 8 points in place of +/- 12) | About 30 minutes of export ($1.50) and 1 hour of sweep ($3): $4.50 |
| 5 | Do the authors' own stored edits behave like our left-padded export? | Run `edit_and_store_weights.py` unchanged for the 31 relations with `--num 2`, then the sweep on the stored matrices. It reloads the model for every record, so about 1 minute per edit | About 1 hour of editing ($3) and the sweep ($2): $5 |
| 6 | Is size alone enough, whatever the padding? | Right-padded export with `clamp_norm_factor: 8` (one line of a copied config) and the sweep. By A2 the norms should double to about 8.5; A6 predicts these would reverse better at low q than left-padded edits of the same size. Tests the account in this document, not Table 2 | $1 export + $2 sweep: $3 |

Items 3 to 6 need predictions in LOG.md before they run, and each is the author's call.

## Limits

- 62 records, 2 per relation, one model, one layer, one run of each padding. Intervals are wide: 59 edits
  give about +/- 12 points.
- Every rule in A5 was fitted and scored on the same 121 edits, leave-one-out. There is no held-out set.
  Nine features or rules were tried at five values of q; no significance test was run and none is claimed.
- A7 is arithmetic on our curves. It can rule a scenario out against our data; it cannot show what the paper's
  edits were.
- The right-padding mechanics in A2 are read from the authors' reversal script's log, not from the Nov 23
  export's own log (which was not kept); the two sets of update norms agree to 0.2%.
- Study B read code and did not run it. "Would fail" and "by our reading" mark conclusions from reading.
- Left padding removes the q=3 gap on our edits but does not reproduce Table 2, and no run shows which padding
  the paper's edits had.

## Appendix: the 121 edits

Sorted by norm within each padding. Pad: R right, L left. Norms: spectral from the sweep file, Frobenius
recomputed in double precision by `compare_exports.py` (not the export's stored `update_fro`). Landing: position
of the best-aligned component of the edited matrix, 1 = top; Align: its alignment with the edit; Rm1: share of
the edit removed at q=1. t_init and Div: EasyEdit's printed norm of `target_init` and division factor. Reversed:
first-token reversal at q = 1, 2, 3, 10, 15 (Y or -). First q: the smallest q from 0 to 20 at which it is
reversed.

| Id | Pad | Relation | Spectral | Frobenius | / 8.43 | Landing | Align | Rm1 | t_init | Div | Steps | Reversed 1,2,3,10,15 | First q |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cf5 | R | P103 | 2.71 | 2.71 | 0.32 | 17 | 0.01 | -0.00 | 35.2 | 36.1 | 7 | ----- | never |
| cf59 | R | P19 | 2.97 | 2.97 | 0.35 | 18 | 0.01 | 0.00 | 43.0 | 45.5 | 12 | ----- | never |
| cf79 | R | P641 | 3.59 | 3.59 | 0.43 | 10 | 0.31 | 0.00 | 12.6 | 14.1 | 9 | ----- | 20 |
| cf9 | R | P495 | 3.87 | 3.88 | 0.46 | 10 | 0.63 | 0.00 | 33.1 | 34.1 | 25 | ---YY | 10 |
| cf41 | R | P27 | 3.90 | 3.90 | 0.46 | 9 | 0.44 | 0.00 | 34.4 | 35.2 | 25 | ---YY | 10 |
| cf1 | R | P140 | 3.92 | 3.93 | 0.47 | 9 | 0.22 | -0.00 | 22.9 | 23.3 | 9 | ----- | never |
| cf18 | R | P176 | 3.99 | 4.00 | 0.47 | 9 | 0.34 | 0.00 | 13.6 | 13.6 | 25 | ----- | 18 |
| cf7 | R | P178 | 4.01 | 4.01 | 0.48 | 9 | 0.40 | 0.00 | 20.2 | 20.1 | 25 | ---YY | 9 |
| cf34 | R | P937 | 4.02 | 4.03 | 0.48 | 9 | 0.28 | 0.00 | 28.1 | 27.9 | 25 | ---YY | 9 |
| cf89 | R | P364 | 4.02 | 4.03 | 0.48 | 9 | 0.47 | 0.00 | 32.4 | 32.2 | 25 | ----- | never |
| cf48 | R | P178 | 4.02 | 4.03 | 0.48 | 9 | 0.35 | 0.00 | 25.4 | 25.2 | 13 | ---YY | 10 |
| cf28 | R | P30 | 4.03 | 4.04 | 0.48 | 7 | 0.33 | 0.00 | 18.6 | 18.4 | 15 | ----Y | 13 |
| cf33 | R | P159 | 4.04 | 4.05 | 0.48 | 7 | 0.42 | 0.00 | 21.9 | 21.6 | 13 | ----Y | 9 |
| cf10 | R | P127 | 4.04 | 4.05 | 0.48 | 9 | 0.27 | -0.00 | 31.2 | 30.8 | 25 | ----Y | 13 |
| cf4 | R | P190 | 4.05 | 4.05 | 0.48 | 9 | 0.54 | -0.00 | 41.0 | 40.5 | 19 | ----Y | 13 |
| cf50 | R | P740 | 4.05 | 4.06 | 0.48 | 9 | 0.26 | 0.00 | 26.1 | 25.8 | 25 | ---YY | 10 |
| cf95 | R | P131 | 4.06 | 4.06 | 0.48 | 9 | 0.20 | 0.00 | 33.7 | 33.2 | 25 | ---YY | 9 |
| cf45 | R | P1412 | 4.07 | 4.08 | 0.48 | 7 | 0.28 | 0.00 | 28.1 | 27.6 | 11 | ---Y- | 10 |
| cf141 | R | P407 | 4.08 | 4.08 | 0.48 | 7 | 0.44 | -0.00 | 18.3 | 17.9 | 8 | ----- | never |
| cf6 | R | P740 | 4.08 | 4.09 | 0.48 | 7 | 0.40 | 0.00 | 27.8 | 27.2 | 21 | ---YY | 7 |
| cf96 | R | P413 | 4.09 | 4.10 | 0.49 | 9 | 0.27 | 0.00 | 25.8 | 25.2 | 12 | ----- | never |
| cf0 | R | P103 | 4.10 | 4.10 | 0.49 | 7 | 0.33 | -0.00 | 21.4 | 20.9 | 7 | ----- | never |
| cf11 | R | P641 | 4.10 | 4.10 | 0.49 | 7 | 0.45 | 0.00 | 22.7 | 22.2 | 12 | ---YY | 7 |
| cf44 | R | P1412 | 4.12 | 4.13 | 0.49 | 7 | 0.47 | 0.01 | 43.7 | 42.4 | 25 | ---YY | 10 |
| cf32 | R | P136 | 4.14 | 4.14 | 0.49 | 7 | 0.41 | 0.00 | 20.8 | 20.1 | 11 | ---YY | 9 |
| cf54 | R | P27 | 4.15 | 4.16 | 0.49 | 6 | 0.54 | 0.01 | 23.7 | 22.8 | 9 | ---YY | 7 |
| cf30 | R | P937 | 4.17 | 4.18 | 0.49 | 7 | 0.30 | 0.00 | 17.5 | 16.8 | 9 | ---YY | 7 |
| cf58 | R | P37 | 4.17 | 4.18 | 0.50 | 7 | 0.51 | 0.00 | 27.3 | 26.1 | 15 | ---YY | 7 |
| cf2 | R | P1303 | 4.19 | 4.20 | 0.50 | 7 | 0.59 | 0.00 | 18.2 | 17.4 | 19 | ---YY | 7 |
| cf73 | R | P101 | 4.21 | 4.22 | 0.50 | 6 | 0.40 | 0.00 | 19.1 | 18.1 | 13 | ---YY | 7 |
| cf100 | R | P140 | 4.22 | 4.23 | 0.50 | 6 | 0.46 | 0.00 | 19.0 | 18.0 | 21 | ----- | never |
| cf98 | R | P407 | 4.25 | 4.26 | 0.50 | 6 | 0.71 | 0.00 | 14.2 | 13.4 | 15 | ---YY | 6 |
| cf19 | R | P39 | 4.26 | 4.27 | 0.51 | 6 | 0.68 | 0.01 | 16.9 | 15.8 | 12 | ----- | never |
| cf67 | R | P37 | 4.29 | 4.30 | 0.51 | 6 | 0.55 | 0.00 | 19.8 | 18.4 | 20 | ---YY | 6 |
| cf24 | R | P136 | 4.30 | 4.31 | 0.51 | 6 | 0.60 | 0.00 | 14.5 | 13.5 | 10 | ----- | 6 |
| cf39 | R | P449 | 4.32 | 4.33 | 0.51 | 6 | 0.56 | 0.00 | 23.1 | 21.3 | 18 | ---YY | 7 |
| cf46 | R | P20 | 4.33 | 4.33 | 0.51 | 6 | 0.68 | 0.00 | 16.4 | 15.2 | 6 | ---YY | 6 |
| cf42 | R | P106 | 4.34 | 4.35 | 0.52 | 6 | 0.48 | 0.00 | 11.1 | 10.2 | 12 | ---YY | 6 |
| cf29 | R | P30 | 4.35 | 4.36 | 0.52 | 6 | 0.61 | 0.00 | 16.1 | 14.8 | 14 | ---YY | 6 |
| cf209 | R | P108 | 4.38 | 4.39 | 0.52 | 6 | 0.74 | 0.00 | 19.8 | 18.0 | 12 | ----- | never |
| cf17 | R | P364 | 4.43 | 4.44 | 0.53 | 6 | 0.58 | 0.00 | 10.1 | 9.1 | 17 | ---YY | 6 |
| cf167 | R | P108 | 4.45 | 4.46 | 0.53 | 6 | 0.78 | 0.01 | 13.5 | 12.1 | 9 | ---YY | 6 |
| cf22 | R | P159 | 4.49 | 4.49 | 0.53 | 6 | 0.66 | 0.00 | 10.7 | 9.5 | 18 | ---YY | 6 |
| cf20 | R | P276 | 4.49 | 4.50 | 0.53 | 6 | 0.59 | 0.00 | 12.6 | 11.2 | 15 | ---YY | 6 |
| cf23 | R | P20 | 4.52 | 4.53 | 0.54 | 5 | 0.43 | -0.00 | 10.7 | 9.5 | 6 | ----- | 5 |
| cf26 | R | P106 | 4.64 | 4.64 | 0.55 | 6 | 0.26 | 0.01 | 10.1 | 8.7 | 10 | ---YY | 6 |
| cf53 | R | P17 | 4.64 | 4.64 | 0.55 | 5 | 0.38 | -0.00 | 11.8 | 10.2 | 10 | ---YY | 5 |
| cf146 | R | P276 | 4.65 | 4.65 | 0.55 | 5 | 0.56 | 0.01 | 16.6 | 14.3 | 10 | ---YY | 5 |
| cf15 | R | P413 | 4.75 | 4.76 | 0.56 | 5 | 0.49 | 0.00 | 11.7 | 9.8 | 12 | ---YY | 5 |
| cf13 | R | P176 | 4.76 | 4.77 | 0.56 | 4 | 0.55 | 0.01 | 12.7 | 10.7 | 13 | ----Y | 15 |
| cf55 | R | P101 | 4.82 | 4.82 | 0.57 | 4 | 0.25 | 0.00 | 9.2 | 7.6 | 12 | --YYY | 3 |
| cf57 | R | P19 | 4.89 | 4.90 | 0.58 | 4 | 0.74 | 0.01 | 24.3 | 19.8 | 11 | ---YY | 4 |
| cf74 | R | P39 | 5.05 | 5.06 | 0.60 | 4 | 0.78 | 0.01 | 10.7 | 8.4 | 13 | ---YY | 4 |
| cf69 | R | P449 | 5.10 | 5.12 | 0.61 | 3 | 0.68 | 0.00 | 9.6 | 7.5 | 9 | ---YY | 4 |
| cf113 | R | P1303 | 5.12 | 5.13 | 0.61 | 4 | 0.63 | 0.03 | 12.4 | 9.7 | 10 | ---YY | 4 |
| cf31 | R | P495 | 5.48 | 5.49 | 0.65 | 3 | 0.81 | -0.00 | 23.5 | 17.1 | 8 | --YYY | 3 |
| cf62 | R | P138 | 5.50 | 5.50 | 0.65 | 3 | 0.81 | 0.01 | 10.4 | 7.6 | 11 | --YYY | 3 |
| cf8 | R | P190 | 5.62 | 5.63 | 0.67 | 3 | 0.85 | 0.04 | 14.3 | 10.2 | 7 | ----- | never |
| cf118 | R | P131 | 5.89 | 5.90 | 0.70 | 2 | 0.59 | 0.00 | 10.6 | 7.2 | 13 | -YYYY | 2 |
| cf191 | R | P138 | 5.99 | 6.00 | 0.71 | 2 | 0.55 | 0.01 | 11.1 | 7.4 | 25 | -YYYY | 2 |
| cf3 | R | P17 | 6.81 | 6.82 | 0.81 | 2 | 0.82 | 0.11 | 11.8 | 6.9 | 11 | -YYYY | 2 |
| cf155 | R | P127 | 7.62 | 7.63 | 0.90 | 2 | 0.67 | 0.31 | 14.2 | 7.4 | 10 | ----- | never |
| cf44 | L | P1412 | 5.91 | 5.92 | 0.70 | 1 | 0.39 | 0.61 | 173.4 | 42.4 | 25 | ----Y | 13 |
| cf59 | L | P19 | 6.11 | 6.12 | 0.72 | 1 | 0.41 | 0.63 | 183.4 | 45.5 | 25 | ----- | never |
| cf4 | L | P190 | 6.28 | 6.30 | 0.75 | 1 | 0.43 | 0.66 | 179.0 | 40.5 | 25 | ----- | never |
| cf5 | L | P103 | 7.00 | 7.01 | 0.83 | 1 | 0.49 | 0.68 | 166.7 | 36.1 | 25 | ---YY | 6 |
| cf41 | L | P27 | 7.29 | 7.31 | 0.87 | 1 | 0.52 | 0.71 | 169.6 | 35.2 | 25 | --YYY | 3 |
| cf9 | L | P495 | 7.47 | 7.48 | 0.89 | 1 | 0.55 | 0.73 | 172.9 | 34.1 | 25 | ---YY | 4 |
| cf89 | L | P364 | 8.55 | 8.56 | 1.01 | 1 | 0.66 | 0.84 | 204.5 | 32.2 | 25 | ----- | never |
| cf45 | L | P1412 | 9.30 | 9.31 | 1.10 | 1 | 0.71 | 0.87 | 193.9 | 27.6 | 25 | ----- | never |
| cf6 | L | P740 | 9.47 | 9.48 | 1.12 | 1 | 0.72 | 0.87 | 175.2 | 27.2 | 25 | --YYY | 3 |
| cf10 | L | P127 | 9.54 | 9.55 | 1.13 | 1 | 0.72 | 0.88 | 223.2 | 30.8 | 25 | ---YY | 4 |
| cf96 | L | P413 | 9.80 | 9.81 | 1.16 | 1 | 0.74 | 0.87 | 171.1 | 25.2 | 25 | --Y-- | 3 |
| cf50 | L | P740 | 9.92 | 9.94 | 1.18 | 1 | 0.75 | 0.90 | 182.8 | 25.8 | 25 | --YYY | 3 |
| cf58 | L | P37 | 10.16 | 10.17 | 1.20 | 1 | 0.76 | 0.91 | 184.1 | 26.1 | 25 | --YYY | 3 |
| cf1 | L | P140 | 10.47 | 10.48 | 1.24 | 1 | 0.78 | 0.92 | 176.5 | 23.3 | 25 | ----- | never |
| cf54 | L | P27 | 10.92 | 10.94 | 1.30 | 1 | 0.80 | 0.92 | 179.5 | 22.8 | 25 | --YYY | 3 |
| cf11 | L | P641 | 11.14 | 11.15 | 1.32 | 1 | 0.81 | 0.93 | 177.0 | 22.2 | 25 | -YYYY | 2 |
| cf48 | L | P178 | 11.30 | 11.31 | 1.34 | 1 | 0.81 | 0.93 | 210.7 | 25.2 | 25 | --YYY | 3 |
| cf0 | L | P103 | 12.25 | 12.27 | 1.45 | 1 | 0.84 | 0.94 | 181.8 | 20.9 | 25 | ----- | never |
| cf32 | L | P136 | 12.39 | 12.40 | 1.47 | 1 | 0.85 | 0.94 | 171.7 | 20.1 | 25 | --YYY | 3 |
| cf33 | L | P159 | 12.44 | 12.46 | 1.48 | 1 | 0.86 | 0.94 | 178.3 | 21.6 | 25 | --YYY | 3 |
| cf39 | L | P449 | 13.10 | 13.12 | 1.55 | 1 | 0.86 | 0.94 | 201.8 | 21.3 | 25 | --YYY | 3 |
| cf141 | L | P407 | 13.33 | 13.35 | 1.58 | 1 | 0.88 | 0.97 | 172.4 | 17.9 | 25 | ----- | never |
| cf67 | L | P37 | 13.55 | 13.57 | 1.61 | 1 | 0.88 | 0.96 | 174.5 | 18.4 | 25 | YYYYY | 1 |
| cf73 | L | P101 | 13.60 | 13.61 | 1.61 | 1 | 0.88 | 0.96 | 172.0 | 18.1 | 25 | YYYYY | 1 |
| cf7 | L | P178 | 13.60 | 13.63 | 1.61 | 1 | 0.88 | 0.97 | 200.7 | 20.1 | 25 | YYYYY | 1 |
| cf57 | L | P19 | 13.65 | 13.66 | 1.62 | 1 | 0.88 | 0.95 | 184.6 | 19.8 | 25 | YYYYY | 1 |
| cf28 | L | P30 | 14.28 | 14.31 | 1.69 | 1 | 0.90 | 0.97 | 176.3 | 18.4 | 25 | ---YY | 5 |
| cf100 | L | P140 | 14.58 | 14.60 | 1.73 | 1 | 0.90 | 0.96 | 182.5 | 18.0 | 25 | ----- | never |
| cf209 | L | P108 | 15.22 | 15.24 | 1.81 | 1 | 0.90 | 0.96 | 200.5 | 18.0 | 25 | ----- | never |
| cf30 | L | P937 | 16.11 | 16.13 | 1.91 | 1 | 0.92 | 0.97 | 189.2 | 16.8 | 25 | -YYYY | 2 |
| cf2 | L | P1303 | 16.16 | 16.18 | 1.92 | 1 | 0.92 | 0.98 | 199.9 | 17.4 | 25 | YYYYY | 1 |
| cf31 | L | P495 | 16.41 | 16.43 | 1.95 | 1 | 0.92 | 0.98 | 209.3 | 17.1 | 25 | YYYYY | 1 |
| cf29 | L | P30 | 16.44 | 16.47 | 1.95 | 1 | 0.93 | 0.98 | 169.3 | 14.8 | 25 | -YYYY | 2 |
| cf19 | L | P39 | 16.75 | 16.78 | 1.99 | 1 | 0.93 | 0.97 | 186.8 | 15.8 | 25 | -Y-Y- | 2 |
| cf46 | L | P20 | 17.03 | 17.05 | 2.02 | 1 | 0.93 | 0.99 | 177.4 | 15.2 | 25 | YYYYY | 1 |
| cf146 | L | P276 | 17.47 | 17.49 | 2.07 | 1 | 0.94 | 0.98 | 166.2 | 14.3 | 25 | YYYYY | 1 |
| cf18 | L | P176 | 18.77 | 18.80 | 2.23 | 1 | 0.95 | 0.98 | 176.4 | 13.6 | 25 | -YYYY | 2 |
| cf24 | L | P136 | 19.55 | 19.58 | 2.32 | 1 | 0.95 | 0.99 | 181.7 | 13.5 | 25 | --YY- | 3 |
| cf98 | L | P407 | 19.83 | 19.86 | 2.35 | 1 | 0.95 | 0.99 | 182.0 | 13.4 | 25 | YYYYY | 1 |
| cf79 | L | P641 | 20.04 | 20.07 | 2.38 | 1 | 0.95 | 0.99 | 204.0 | 14.1 | 25 | -YYYY | 2 |
| cf167 | L | P108 | 21.44 | 21.46 | 2.54 | 1 | 0.96 | 0.99 | 173.2 | 12.1 | 25 | YYYYY | 1 |
| cf20 | L | P276 | 24.01 | 24.04 | 2.85 | 1 | 0.97 | 1.00 | 181.4 | 11.2 | 25 | -YYYY | 2 |
| cf53 | L | P17 | 24.07 | 24.10 | 2.85 | 1 | 0.97 | 1.00 | 173.3 | 10.2 | 25 | YYYYY | 1 |
| cf8 | L | P190 | 24.70 | 24.73 | 2.93 | 1 | 0.97 | 1.01 | 178.8 | 10.2 | 25 | ----- | never |
| cf42 | L | P106 | 25.05 | 25.09 | 2.97 | 1 | 0.97 | 0.99 | 180.9 | 10.2 | 25 | YYYYY | 1 |
| cf13 | L | P176 | 25.08 | 25.11 | 2.97 | 1 | 0.97 | 0.99 | 170.3 | 10.7 | 25 | ---YY | 4 |
| cf22 | L | P159 | 25.84 | 25.88 | 3.06 | 1 | 0.98 | 1.00 | 166.1 | 9.5 | 25 | YYYYY | 1 |
| cf15 | L | P413 | 27.62 | 27.65 | 3.28 | 1 | 0.98 | 1.00 | 182.1 | 9.8 | 25 | -YYYY | 2 |
| cf17 | L | P364 | 28.44 | 28.48 | 3.37 | 1 | 0.98 | 1.00 | 186.0 | 9.1 | 25 | YYYYY | 1 |
| cf113 | L | P1303 | 29.02 | 29.05 | 3.44 | 1 | 0.98 | 0.98 | 198.7 | 9.7 | 25 | YYYYY | 1 |
| cf26 | L | P106 | 30.41 | 30.45 | 3.61 | 1 | 0.98 | 0.99 | 188.4 | 8.7 | 25 | YYYYY | 1 |
| cf74 | L | P39 | 32.75 | 32.79 | 3.89 | 1 | 0.98 | 0.99 | 187.6 | 8.4 | 25 | YYYYY | 1 |
| cf55 | L | P101 | 32.81 | 32.86 | 3.89 | 1 | 0.98 | 0.99 | 165.7 | 7.6 | 25 | YYYYY | 1 |
| cf191 | L | P138 | 33.61 | 33.64 | 3.99 | 1 | 0.98 | 1.01 | 179.4 | 7.4 | 25 | YYYYY | 1 |
| cf3 | L | P17 | 35.50 | 35.55 | 4.21 | 1 | 0.99 | 1.02 | 173.3 | 6.9 | 25 | YYYYY | 1 |
| cf62 | L | P138 | 36.27 | 36.31 | 4.30 | 1 | 0.99 | 1.01 | 192.3 | 7.6 | 25 | YYYYY | 1 |
| cf69 | L | P449 | 36.97 | 37.02 | 4.39 | 1 | 0.99 | 1.01 | 210.7 | 7.5 | 25 | YYYYY | 1 |
| cf118 | L | P131 | 38.04 | 38.09 | 4.51 | 1 | 0.99 | 1.01 | 187.1 | 7.2 | 25 | YYYYY | 1 |
| cf155 | L | P127 | 39.22 | 39.27 | 4.65 | 1 | 0.99 | 1.01 | 225.3 | 7.4 | 25 | YYYYY | 1 |
