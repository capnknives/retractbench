"""The batched permutation loop in equality.two_sample_test gives the same answers
as the one-relabelling-at-a-time loop it replaced (kept here as the reference)."""
import numpy as np
import pytest

from retractbench.equality import (TIE_TOL, hamming_gram, mmd_batch, mmd_from_gram,
                                   agreement_counts, permute_within, two_sample_test)


def reference_test(prompts_a, completions_a, prompts_b, completions_b,
                   n_permutations=1000, seed=0, stratify=True):
    """two_sample_test as it was before batching (main 4959344)."""
    prompts = np.concatenate([np.asarray(prompts_a), np.asarray(prompts_b)])
    comps = np.concatenate([np.asarray(completions_a), np.asarray(completions_b)])
    in_a = np.zeros(len(prompts), dtype=bool)
    in_a[: len(prompts_a)] = True
    K = hamming_gram(prompts, comps)
    same = prompts[:, None] == prompts[None, :]
    observed = mmd_from_gram(K, in_a, same)
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(prompts == p) for p in np.unique(prompts)] if stratify else [np.arange(len(in_a))]
    count = 0
    for _ in range(n_permutations):
        count += mmd_from_gram(K, permute_within(in_a, groups, rng), same) >= observed - TIE_TOL
    return {"mmd": observed, "p_value": (1 + count) / (1 + n_permutations)}


def same_result(pa, ca, pb, cb, **kw):
    old, new = reference_test(pa, ca, pb, cb, **kw), two_sample_test(pa, ca, pb, cb, **kw)
    assert new["p_value"] == old["p_value"], (kw, old, new)
    assert abs(new["mmd"] - old["mmd"]) <= 1e-12, (kw, old, new)


def random_case(rng, n_prompts, max_per_side, length, vocab, min_per_side=0):
    """Unbalanced design: each prompt gets its own number of A and B samples."""
    na = rng.integers(min_per_side, max_per_side + 1, n_prompts)
    nb = rng.integers(min_per_side, max_per_side + 1, n_prompts)
    if na.sum() == 0:
        na[0] = 1
    if nb.sum() == 0:
        nb[0] = 1
    pa, pb = np.repeat(np.arange(n_prompts), na), np.repeat(np.arange(n_prompts), nb)
    ca = rng.integers(0, vocab, (len(pa), length))
    cb = rng.integers(0, vocab, (len(pb), length))
    return pa, ca, pb, cb


@pytest.mark.parametrize("stratify", [True, False])
def test_small_random_cases(stratify):
    # few tokens and short completions, so many permuted statistics tie with the observed one
    for seed in range(300):
        rng = np.random.default_rng(seed)
        case = random_case(rng, n_prompts=int(rng.integers(1, 6)), max_per_side=4,
                           length=int(rng.integers(1, 5)), vocab=int(rng.integers(1, 4)))
        same_result(*case, n_permutations=60, seed=seed, stratify=stratify)


@pytest.mark.parametrize("stratify", [True, False])
def test_one_sample_per_side_per_prompt(stratify):
    for seed in range(100):
        rng = np.random.default_rng(seed)
        p = np.arange(int(rng.integers(1, 8)))
        ca, cb = rng.integers(0, 2, (len(p), 3)), rng.integers(0, 2, (len(p), 3))
        same_result(p, ca, p, cb, n_permutations=60, seed=seed, stratify=stratify)


@pytest.mark.parametrize("stratify", [True, False])
def test_identical_samples_all_ties(stratify):
    p = np.repeat(np.arange(4), 5)
    c = np.tile(np.arange(6), (len(p), 1))
    same_result(p, c, p, c, n_permutations=200, seed=1, stratify=stratify)
    assert two_sample_test(p, c, p, c, n_permutations=200, stratify=stratify)["p_value"] == 1.0


@pytest.mark.parametrize("stratify", [True, False])
def test_length_zero(stratify):
    p = np.repeat(np.arange(3), 4)
    c = np.zeros((len(p), 0), dtype=np.int64)
    same_result(p, c, p[:7], c[:7], n_permutations=100, seed=2, stratify=stratify)


@pytest.mark.parametrize("stratify", [True, False])
@pytest.mark.parametrize("shift", [0.0, 0.3])
def test_realistic_size(stratify, shift):
    # run_stat_undo.py defaults: 11 probes x 10 samples per side, 20 tokens, 1000 permutations
    rng = np.random.default_rng(7)
    p = np.repeat(np.arange(11), 10)
    ca = rng.integers(0, 3, (len(p), 20))
    cb = rng.integers(0, 3, (len(p), 20))
    cb[rng.random(cb.shape) < shift] = 0
    same_result(p, ca, p, cb, n_permutations=1000, seed=3, stratify=stratify)


def test_more_permutations_than_one_chunk_and_fewer():
    rng = np.random.default_rng(0)
    case = random_case(rng, 3, 4, 3, 2, min_per_side=1)
    for n in (0, 1, 255, 256, 257, 600):
        same_result(*case, n_permutations=n, seed=5)


def test_mmd_batch_matches_reference_per_split():
    rng = np.random.default_rng(11)
    for _ in range(50):
        pa, ca, pb, cb = random_case(rng, 4, 4, 5, 3)
        prompts, comps = np.concatenate([pa, pb]), np.concatenate([ca, cb])
        splits = rng.random((20, len(prompts))) < 0.5  # includes all-A, empty prompts on a side
        splits[0], splits[1] = True, False
        got = mmd_batch(agreement_counts(prompts, comps), comps.shape[1],
                        np.unique(prompts, return_inverse=True)[1], splits)
        K, same = hamming_gram(prompts, comps), prompts[:, None] == prompts[None, :]
        want = [mmd_from_gram(K, s, same) for s in splits]
        assert np.allclose(got, want, rtol=0, atol=1e-12)
