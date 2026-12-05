"""Sampling seeds in scripts/run_stat_undo.py: old values kept, no collisions."""
import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

spec = importlib.util.spec_from_file_location(
    "run_stat_undo", Path(__file__).resolve().parents[1] / "scripts" / "run_stat_undo.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def test_seeds_up_to_100_cases_are_the_original_ones():
    for mi in range(3):
        for i in range(1, 101):
            assert mod.sample_seeds(100, i, mi) == (1000 + i, 2000 + i, 3000 + 100 * mi + i)


@pytest.mark.parametrize("n", [62, 100, 101, 310, 999, 1000, 2500])
def test_no_two_samples_share_a_seed(n):
    modes = 3
    seeds = []
    for i in range(1, n + 1):
        a, b, _ = mod.sample_seeds(n, i)
        seeds += [a, b] + [mod.sample_seeds(n, i, mi)[2] for mi in range(modes)]
    assert len(seeds) == len(set(seeds))
