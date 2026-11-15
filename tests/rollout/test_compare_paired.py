import importlib.util
from pathlib import Path

import numpy as np
import pytest

_spec = importlib.util.spec_from_file_location("compare_paired", Path(__file__).parents[2] / "scripts/rollout/compare_paired.py")
paired = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(paired)


def test_mcnemar_no_disagreements_is_not_significant():
    assert paired.mcnemar_exact(0, 0) == 1.0


def test_mcnemar_balanced_disagreements_is_not_significant():
    assert paired.mcnemar_exact(10, 10) == pytest.approx(1.0)


def test_mcnemar_known_value():
    # 0 vs 8 disagreements: two-sided exact binomial p = 2 * 0.5**8
    assert paired.mcnemar_exact(0, 8) == pytest.approx(2 * 0.5 ** 8)


def test_mcnemar_is_symmetric():
    assert paired.mcnemar_exact(3, 12) == pytest.approx(paired.mcnemar_exact(12, 3))


def test_a_few_disagreements_cannot_be_significant():
    # the case that matters here: a small gap on ~1000 messages
    assert paired.mcnemar_exact(20, 26) > 0.05


def test_bootstrap_interval_excludes_zero_for_a_clearly_better_model():
    rng = np.random.default_rng(0)
    truth = rng.integers(0, 5, 400)
    good = truth.copy()
    bad = truth.copy()
    bad[:200] = (bad[:200] + 1) % 5                    # half of the bad model's answers are wrong
    low, high = paired.bootstrap_f1_difference(truth, bad, good, n_boot=200)
    assert low > 0 and high <= 1.0


def test_bootstrap_interval_contains_zero_for_identical_models():
    truth = np.arange(100) % 4
    pred = truth.copy()
    pred[::7] = (pred[::7] + 1) % 4
    low, high = paired.bootstrap_f1_difference(truth, pred, pred, n_boot=100)
    assert low == 0.0 and high == 0.0


def test_percentile_nearest_rank():
    assert paired.percentile(list(range(1, 101)), 0.95) == 95
