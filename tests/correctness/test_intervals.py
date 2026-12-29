import random

import numpy as np
import pytest
from sklearn.mixture import GaussianMixture

from examples.statistical_graphs import coverage, fit_two_groups
import streamlib as sl

# With 400 datasets, the observed coverage of a correct 95% interval varies by about 1 percentage point.
DATASETS = 400


def test_mean_intervals_have_the_stated_coverage() -> None:
    share = coverage(lambda generator: generator.gauss(5, 2), true_mean=5, size=100, datasets=DATASETS)
    assert 0.91 <= share['normal'] <= 0.98
    assert 0.91 <= share['bootstrap'] <= 0.98


def test_small_skewed_samples_have_less_coverage() -> None:
    # A known limit of both intervals, shown in the README.
    share = coverage(lambda generator: generator.expovariate(1), true_mean=1, size=10, datasets=DATASETS)
    assert share['normal'] < 0.91
    assert share['bootstrap'] < 0.91


def test_slope_interval_has_the_stated_coverage() -> None:
    generator = random.Random(0)
    hits = 0
    for _ in range(DATASETS):
        rows = [{'x': x, 'y': 1 + 2 * x + generator.gauss(0, 3)} for x in range(100)]
        [row] = sl.LinearRegression('x', 'y')((), rows)
        hits += abs(row['slope'] - 2) <= 1.96 * row['slope_se']
    assert 0.91 <= hits / DATASETS <= 0.98


def test_mixture_agrees_with_scikit_learn() -> None:
    generator = random.Random(1)
    values = [generator.gauss(0, 2) if generator.random() < 0.4 else generator.gauss(7, 1) for _ in range(1000)]
    params = fit_two_groups(lambda: ({'x': value} for value in values), 'x', iterations=300)

    model = GaussianMixture(2, tol=1e-10, max_iter=1000, reg_covar=0, means_init=[[0], [7]], random_state=0)
    model.fit(np.array(values).reshape(-1, 1))
    expected = zip(model.weights_, model.means_.ravel(), model.covariances_.ravel())
    for ours, theirs in zip(params, expected):
        assert ours == pytest.approx(tuple(theirs), rel=1e-3, abs=1e-3)
