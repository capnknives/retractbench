"""Hamming-MMD two-sample test (equality.py): formulas and error rates on synthetic data."""
import numpy as np
import pytest

from retractbench.equality import (PAD, hamming_gram, mmd_from_gram, pad_completions,
                                   two_sample_test)


def test_pad_completions_pads_and_truncates():
    out = pad_completions([[5, 6], [1, 2, 3, 4]], length=3)
    assert out.tolist() == [[5, 6, PAD], [1, 2, 3]]


def test_kernel_is_zero_across_prompts_and_counts_agreeing_positions():
    prompts = np.array([0, 0, 1])
    comps = np.array([[1, 2, 3, 4], [1, 9, 3, 9], [1, 2, 3, 4]])
    K = hamming_gram(prompts, comps)
    assert K[0, 1] == pytest.approx(2 / 4)   # positions 0 and 2 agree
    assert K[0, 2] == 0.0                    # different prompts
    assert np.allclose(np.diag(K), 1.0)      # unit norm


def test_mmd_matches_eq4_by_hand():
    # one prompt, completions of length 1: kernel is just "same token"
    prompts = np.zeros(4, dtype=int)
    comps = np.array([[1], [1], [2], [2]])
    K = hamming_gram(prompts, comps)
    in_a = np.array([True, True, False, False])
    # within A: one off-diagonal pair agrees (both 1) -> 2/(2*1) = 1; same for B; cross: all 0
    assert mmd_from_gram(K, in_a, prompts[:, None] == prompts[None, :]) == pytest.approx(1 + 1 - 0)


def _draw(rng, probs, n_per_prompt, L):
    prompts, comps = [], []
    for p, pr in enumerate(probs):
        for _ in range(n_per_prompt):
            prompts.append(p)
            comps.append(rng.choice(len(pr), size=L, p=pr))
    return np.array(prompts), np.array(comps)


def test_false_positive_rate_is_near_alpha_when_distributions_are_equal():
    rng = np.random.default_rng(1)
    probs = [np.array([0.5, 0.3, 0.2])] * 5
    rejections = 0
    trials = 60
    for t in range(trials):
        pa, ca = _draw(rng, probs, 10, 6)
        pb, cb = _draw(rng, probs, 10, 6)
        rejections += two_sample_test(pa, ca, pb, cb, n_permutations=99, seed=t)["p_value"] < 0.05
    assert rejections / trials <= 0.15   # alpha = 0.05 plus Monte Carlo slack for 60 trials


def test_detects_a_clear_shift():
    rng = np.random.default_rng(2)
    pa, ca = _draw(rng, [np.array([0.8, 0.1, 0.1])] * 5, 10, 6)
    pb, cb = _draw(rng, [np.array([0.1, 0.1, 0.8])] * 5, 10, 6)
    assert two_sample_test(pa, ca, pb, cb, n_permutations=199)["p_value"] < 0.01


def test_within_prompt_permutation_keeps_each_prompts_counts():
    from retractbench.equality import permute_within
    prompts = np.repeat(np.arange(4), 6)            # 4 prompts, 6 samples each
    in_a = np.tile([True, True, True, False, False, False], 4)
    groups = [np.flatnonzero(prompts == p) for p in range(4)]
    rng = np.random.default_rng(0)
    seen_change = False
    for _ in range(200):
        perm = permute_within(in_a, groups, rng)
        for idx in groups:
            assert perm[idx].sum() == in_a[idx].sum()   # A count per prompt is invariant
        seen_change |= not np.array_equal(perm, in_a)
    assert seen_change


def test_global_permutation_option_matches_the_old_shuffle():
    rng = np.random.default_rng(3)
    probs = [np.array([0.5, 0.3, 0.2])] * 4
    pa, ca = _draw(rng, probs, 5, 4)
    pb, cb = _draw(rng, probs, 5, 4)
    prompts = np.concatenate([pa, pb])
    comps = np.concatenate([ca, cb])
    in_a = np.arange(len(prompts)) < len(pa)
    K = hamming_gram(prompts, comps)
    same = prompts[:, None] == prompts[None, :]
    obs = mmd_from_gram(K, in_a, same)
    old_rng = np.random.default_rng(7)
    old = sum(mmd_from_gram(K, old_rng.permutation(in_a), same) >= obs for _ in range(199))
    new = two_sample_test(pa, ca, pb, cb, n_permutations=199, seed=7, stratify=False)
    assert new["p_value"] == pytest.approx((1 + old) / 200)
    assert new["stratified"] is False


def test_stratified_false_positive_rate_is_near_alpha():
    rng = np.random.default_rng(4)
    probs = [np.array([0.5, 0.3, 0.2]), np.array([0.1, 0.1, 0.8])] * 3
    trials = 60
    rejections = 0
    for t in range(trials):
        pa, ca = _draw(rng, probs, 10, 6)
        pb, cb = _draw(rng, probs, 10, 6)
        rejections += two_sample_test(pa, ca, pb, cb, n_permutations=99, seed=t)["p_value"] < 0.05
    assert rejections / trials <= 0.15


def test_zero_length_completions_give_a_finite_kernel():
    prompts = np.array([0, 0, 1])
    K = hamming_gram(prompts, np.zeros((3, 0), dtype=np.int64))
    assert np.isfinite(K).all()
    assert K[0, 1] == 1.0 and K[0, 2] == 0.0


def test_swapped_split_counts_as_a_tie():
    # balanced, one prompt: swapping A and B gives the same statistic, so p can't be below 1/2
    prompts = np.zeros(4, dtype=int)
    comps = np.array([[1], [1], [2], [2]])
    r = two_sample_test(prompts[:2], comps[:2], prompts[2:], comps[2:], n_permutations=2000, seed=0)
    assert r["p_value"] > 0.3
