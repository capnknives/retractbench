"""Statistical test: is the model after undo the same *distribution* as the base model?

Exact greedy matching (harness.revocation_exact) asks whether the most likely
answer to each probe came back. A model can pass that and still have a shifted
output distribution, or fail it on a near-tie while being almost unchanged.
This module asks the distributional question with the two-sample test of

    Gao, Liang & Guestrin, "Model Equality Testing: Which Model Is This API
    Serving?", ICLR 2025 (arXiv:2410.20247), Sections 2-3 and Appendix A.2.

Implemented from the paper's equations (pure numpy), not their package:
  - samples are (prompt id, completion) pairs, completions as token-id arrays
    right-padded to a fixed length L with PAD;
  - kernel  k(z, z') = 1{x = x'} * sum_i 1{y_i = y'_i}   (their eq. 7 inside
    the prompt indicator), divided by L so it is unit-norm;
  - statistic: the MMD estimator as computed in the authors' package (mean over
    same-prompt pairs; see mmd_from_gram for how this differs from eq. 4);
  - p-value: the permutation procedure of their Algorithm 2, by default with the
    group labels shuffled within each prompt (see two_sample_test).
H0 is "same distribution over completions for these prompts". The Hamming MMD is
a pseudo-metric (their A.1): it can miss differences that leave every
position's marginal distribution unchanged, so "not rejected" is not proof of
equality, only failure to detect a difference at this sample size.
"""
from __future__ import annotations

import numpy as np

PAD = -1


def pad_completions(completions: list[list[int]], length: int) -> np.ndarray:
    """Right-pad (or truncate) token-id lists to `length` with PAD."""
    out = np.full((len(completions), length), PAD, dtype=np.int64)
    for i, c in enumerate(completions):
        c = list(c)[:length]
        out[i, : len(c)] = c
    return out


def agreement_counts(prompts: np.ndarray, completions: np.ndarray) -> np.ndarray:
    """C[i, j] = 1{p_i = p_j} * (# positions where completions agree), as float64.

    Every entry is a whole number, so sums and matrix products of C with 0/1
    matrices are exact in float64. Padding counts as a token, as in the paper:
    two completions that both stopped before position i agree there."""
    n, L = completions.shape
    same_prompt = prompts[:, None] == prompts[None, :]
    if L == 0:  # no positions to compare: every same-prompt pair counts as identical
        return same_prompt.astype(np.float64)
    agree = np.zeros((n, n), dtype=np.float64)
    for i in range(L):  # loop over positions keeps memory at n x n
        col = completions[:, i]
        agree += col[:, None] == col[None, :]
    return same_prompt * agree


def hamming_gram(prompts: np.ndarray, completions: np.ndarray) -> np.ndarray:
    """Kernel matrix K[i, j] = 1{p_i = p_j} * (# positions where completions agree) / L."""
    L = completions.shape[1]
    counts = agreement_counts(prompts, completions)
    return counts if L == 0 else counts / L


def mmd_from_gram(K: np.ndarray, in_a: np.ndarray, same_prompt: np.ndarray) -> float:
    """MMD estimate for sample A = rows with in_a True, B = the rest.

    Each of the three terms is the mean kernel value over pairs that share a
    prompt (pairs with different prompts have kernel 0 and are not counted),
    and within-sample terms skip a sample paired with itself. This follows the
    authors' package (model_equality_testing.tests._mmd), which produced their
    reported results. The paper's eq. 4 instead divides by all pairs, N(N-1) and
    N^2; with several prompts the two are not proportional, so p-values can
    differ slightly. Either way the permutation test is valid; we match the
    package so results are comparable with theirs.

    This is the plain one-split-at-a-time version, kept as the reference.
    two_sample_test uses mmd_batch, which computes the same estimate for many
    splits at once."""
    a, b = np.flatnonzero(in_a), np.flatnonzero(~in_a)

    def mean_same(rows, cols, within):
        k, s = K[np.ix_(rows, cols)], same_prompt[np.ix_(rows, cols)]
        total, count = k.sum(), s.sum()
        if within:
            total, count = total - np.trace(k), count - len(rows)
        return total / count if count > 0 else 0.0

    return float(mean_same(a, a, True) + mean_same(b, b, True) - 2.0 * mean_same(a, b, False))


def mmd_batch(counts: np.ndarray, length: int, group_of: np.ndarray, splits: np.ndarray) -> np.ndarray:
    """The estimate of mmd_from_gram for many A/B splits at once.

    counts: agreement_counts matrix (n x n); length: L, the kernel's divisor;
    group_of: for each row, the index of its prompt (0..g-1); splits: P x n
    array, row p is one split (nonzero = in A). Returns P values.

    The three kernel sums and three pair counts of every split come from matrix
    products of whole numbers, which float64 does exactly, so two splits with
    the same sums get bit-identical statistics. The only rounding is the final
    division and the three-term sum, so values agree with mmd_from_gram to
    about 1e-16."""
    A = np.asarray(splits, dtype=np.float64)
    row_sum, diag = counts.sum(axis=1), np.diagonal(counts)
    # kernel sums: A.C.A', A.C.B' and B.C.B' with B = 1 - A, self-pairs removed
    a_row, a_diag = A @ row_sum, A @ diag
    quad_aa = np.einsum("pi,pi->p", A @ counts, A)
    sum_aa = quad_aa - a_diag
    sum_ab = a_row - quad_aa
    sum_bb = (row_sum.sum() - 2.0 * a_row + quad_aa) - (diag.sum() - a_diag)
    # same-prompt pair counts, from how many A and B rows each prompt has
    one_hot = np.zeros((len(group_of), int(group_of.max()) + 1 if len(group_of) else 0))
    one_hot[np.arange(len(group_of)), group_of] = 1.0
    a_per = A @ one_hot
    b_per = one_hot.sum(axis=0) - a_per
    n_aa = (a_per * a_per).sum(axis=1) - a_per.sum(axis=1)
    n_bb = (b_per * b_per).sum(axis=1) - b_per.sum(axis=1)
    n_ab = (a_per * b_per).sum(axis=1)
    div = float(max(length, 1))  # L = 0: counts are already the kernel

    def mean_same(total, count):  # 0 when a term has no same-prompt pairs
        return np.divide(total, div * count, out=np.zeros_like(total), where=count > 0)

    return mean_same(sum_aa, n_aa) + mean_same(sum_bb, n_bb) - 2.0 * mean_same(sum_ab, n_ab)


# Permuted statistics within this of the observed one count as ties ("at least as
# large"). The A/B-swapped split of a balanced design gives the same statistic;
# summed one float at a time (mmd_from_gram) the two can differ in the last bit.
# mmd_batch sums whole numbers and does not have that problem, the margin stays
# so both give the same p-value.
TIE_TOL = 1e-12

# Relabellings scored per matrix product; bounds memory at about CHUNK x n floats.
CHUNK = 256


def permute_within(in_a: np.ndarray, groups: list[np.ndarray], rng) -> np.ndarray:
    """A random relabelling that shuffles in_a separately inside each group of rows,
    so each group keeps its own number of A and B rows."""
    out = np.empty_like(in_a)
    for idx in groups:
        out[idx] = rng.permutation(in_a[idx])
    return out


def two_sample_test(prompts_a, completions_a, prompts_b, completions_b,
                    n_permutations: int = 1000, seed: int = 0, stratify: bool = True) -> dict:
    """Hamming-MMD two-sample test with a permutation p-value (their Algorithm 2).

    p = (1 + #{permuted stat >= observed}) / (1 + B): the "+1" counts the
    observed split as one of the permutations, which keeps the test's
    false-positive rate at or below alpha (a common, slightly conservative
    variant of the plain proportion in Algorithm 2).

    stratify=True (default) shuffles the A/B labels within each prompt. In
    retractbench the prompts are fixed by design (n samples per probe on each
    side), so under H0 samples are exchangeable only within a prompt; a global
    shuffle also changes how many A and B samples each prompt has. Gao et al.
    draw the prompt of every sample at random, which makes the global shuffle
    exact in their setting. stratify=False is the global shuffle, as in their
    package and in every run_stat_undo.py result before this option existed
    (LOG 2026-12-05).

    The observed and permuted statistics are all computed by mmd_batch, so
    splits with equal kernel sums compare as exactly equal; TIE_TOL is kept as
    a margin."""
    prompts = np.concatenate([np.asarray(prompts_a), np.asarray(prompts_b)])
    comps = np.concatenate([np.asarray(completions_a), np.asarray(completions_b)])
    if comps.ndim != 2:
        raise ValueError("completions must be padded to a 2-D array (see pad_completions)")
    in_a = np.zeros(len(prompts), dtype=bool)
    in_a[: len(prompts_a)] = True
    counts = agreement_counts(prompts, comps)
    length = comps.shape[1]
    uniq, group_of = np.unique(prompts, return_inverse=True)
    group_of = group_of.reshape(-1)
    observed = float(mmd_batch(counts, length, group_of, in_a[None, :])[0])
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(prompts == p) for p in uniq] if stratify else [np.arange(len(in_a))]
    # The random draws are the same calls in the same order as scoring one
    # relabelling at a time; only the scoring is batched.
    count = 0
    for start in range(0, n_permutations, CHUNK):
        splits = np.stack([permute_within(in_a, groups, rng)
                           for _ in range(min(CHUNK, n_permutations - start))])
        count += int((mmd_batch(counts, length, group_of, splits) >= observed - TIE_TOL).sum())
    return {"mmd": observed, "p_value": (1 + count) / (1 + n_permutations),
            "n_a": int(in_a.sum()), "n_b": int((~in_a).sum()), "n_permutations": n_permutations,
            "stratified": stratify}
