import math
import random
import typing as tp
from itertools import accumulate

from .base import TRowsGenerator, TRowsIterable
from .reducers import Reducer


class MeanVar(Reducer):
    """
    Mean and sample variance of a column, computed in one pass
    Example for group_key=('a',) and column='b'
        {'a': 1, 'b': 2}
        {'a': 1, 'b': 4}
        =>
        {'a': 1, 'count': 2, 'mean': 3.0, 'var': 2.0}
    The variance of a single row is None; an empty input gives no rows.
    """
    def __init__(self, column: str) -> None:
        """
        :param column: name of a numeric column
        """
        self._column = column

    def __call__(self, group_key: tuple[str, ...], rows: TRowsIterable) -> TRowsGenerator:
        count = 0
        mean = 0.0
        squared_dev = 0.0
        group_cols = {}

        for row in rows:
            if count == 0:
                group_cols = {k: row[k] for k in group_key}
            value = row[self._column]
            count += 1
            delta = value - mean
            mean += delta / count
            squared_dev += delta * (value - mean)

        if count == 0:
            return

        yield {
            **group_cols,
            'count': count,
            'mean': mean,
            'var': squared_dev / (count - 1) if count > 1 else None,
        }


class LinearRegression(Reducer):
    """
    Least squares line y = intercept + slope * x, computed in one pass
    Example for group_key=('a',), x='b' and y='c'
        {'a': 1, 'b': 0, 'c': 1}
        {'a': 1, 'b': 1, 'c': 3}
        {'a': 1, 'b': 2, 'c': 5}
        =>
        {'a': 1, 'count': 3, 'slope': 2.0, 'intercept': 1.0, 'slope_se': 0.0}
    `slope_se` is the standard error of the slope, None for fewer than three rows.
    If all x are equal, slope, intercept and slope_se are None; an empty input gives no rows.
    """
    def __init__(self, x: str, y: str) -> None:
        """
        :param x: name of the explanatory column
        :param y: name of the response column
        """
        self._x = x
        self._y = y

    def __call__(self, group_key: tuple[str, ...], rows: TRowsIterable) -> TRowsGenerator:
        count = 0
        mean_x = 0.0
        mean_y = 0.0
        dev_xx = 0.0  # sum of (x - mean_x) ** 2
        dev_xy = 0.0  # sum of (x - mean_x) * (y - mean_y)
        squared_error = 0.0  # sum of squared residuals of the current line
        group_cols = {}

        for row in rows:
            if count == 0:
                group_cols = {k: row[k] for k in group_key}
            delta_x = row[self._x] - mean_x
            delta_y = row[self._y] - mean_y

            if count > 0:
                if dev_xx > 0:
                    error = delta_y - dev_xy / dev_xx * delta_x
                    squared_error += error ** 2 / (1 + 1 / count + delta_x ** 2 / dev_xx)
                elif delta_x == 0:
                    squared_error += delta_y ** 2 / (1 + 1 / count)
            count += 1
            mean_x += delta_x / count
            mean_y += delta_y / count
            new_delta_x = row[self._x] - mean_x
            dev_xx += delta_x * new_delta_x
            dev_xy += delta_y * new_delta_x

        if count == 0:
            return

        slope = intercept = slope_se = None
        if dev_xx > 0:
            slope = dev_xy / dev_xx
            intercept = mean_y - slope * mean_x
            if count > 2:
                slope_se = math.sqrt(squared_error / (count - 2) / dev_xx)

        yield {
            **group_cols,
            'count': count,
            'slope': slope,
            'intercept': intercept,
            'slope_se': slope_se,
        }



class EMStep(Reducer):
    """
    One EM iteration for a mixture of normal distributions, computed in one pass
    Yields one row per group with
        'params': updated (weight, mean, variance) of every component, in the given order
        'log_likelihood': log-likelihood of the data under the parameters passed to __init__
    An empty input gives no rows.
    """
    def __init__(self, column: str, params: tp.Sequence[tuple[float, float, float]]) -> None:
        """
        :param column: name of a numeric column
        :param params: current (weight, mean, variance) of every component
        """
        self._column = column
        self._params = tuple(params)
        if not any(weight > 0 for weight, _, _ in self._params):
            raise ValueError('EMStep needs at least one component with a positive weight')
        for weight, _, variance in self._params:
            if weight < 0 or variance <= 0:
                raise ValueError(f'EMStep needs weight >= 0 and variance > 0, got {weight=}, {variance=}')

    def __call__(self, group_key: tuple[str, ...], rows: TRowsIterable) -> TRowsGenerator:
        # skip zero-weight components
        active = [k for k, (weight, _, _) in enumerate(self._params) if weight > 0]
        log_scales = {k: math.log(self._params[k][0]) - 0.5 * math.log(2 * math.pi * self._params[k][2])
                      for k in active}

        count = 0
        log_likelihood = 0.0
        totals = [0.0] * len(self._params)  # expected number of rows in each component
        means = [mean for _, mean, _ in self._params]
        squared_devs = [0.0] * len(self._params)
        group_cols = {}

        for row in rows:
            if count == 0:
                group_cols = {k: row[k] for k in group_key}
            value = row[self._column]
            count += 1

            # E-step
            logs = [log_scales[k] - (value - self._params[k][1]) ** 2 / (2 * self._params[k][2]) for k in active]
            largest = max(logs)
            scaled = [math.exp(log - largest) for log in logs]
            scaled_sum = sum(scaled)
            log_likelihood += largest + math.log(scaled_sum)

            # M-step
            for k, density in zip(active, scaled):
                share = density / scaled_sum
                if share == 0:
                    continue
                totals[k] += share
                delta = value - means[k]
                means[k] += delta * (share / totals[k])
                squared_devs[k] += share * delta * (value - means[k])

        if count == 0:
            return

        yield {
            **group_cols,
            'params': [
                # A component that got no rows keeps its mean and variance.
                (total / count, mean, squared_dev / total if total > 0 else variance)
                for total, mean, squared_dev, (_, _, variance) in zip(totals, means, squared_devs, self._params)
            ],
            'log_likelihood': log_likelihood,
        }



class PoissonBootstrap(Reducer):
    """
    Mean of a column with a 95% percentile bootstrap interval, computed in one pass
    Every row gets an independent Poisson(1) weight in every bootstrap sample.
    Yields one row per group with 'count', 'mean', 'lower' and 'upper'.
    The interval of a single row is None; an empty input gives no rows.
    The same seed gives the same result. All groups use the same random weights, so each interval is
    valid on its own, but intervals of different groups are not independent.
    """

    # P(weight <= k) for Poisson(1); larger weights have probability below 1e-17
    _WEIGHTS = range(19)
    _CUMULATIVE = list(accumulate(math.exp(-1) / math.factorial(k) for k in _WEIGHTS))

    def __init__(self, column: str, samples: int = 200, seed: int = 0) -> None:
        """
        :param column: name of a numeric column
        :param samples: number of bootstrap samples
        :param seed: seed of the random weights
        """
        if samples < 1:
            raise ValueError(f'PoissonBootstrap needs at least one sample, got {samples=}')
        self._column = column
        self._samples = samples
        self._seed = seed

    def __call__(self, group_key: tuple[str, ...], rows: TRowsIterable) -> TRowsGenerator:
        rng = random.Random(self._seed)
        count = 0
        mean = 0.0
        origin = 0.0  # first value; summing distances from it keeps precision for large values
        weight_sums = [0] * self._samples
        value_sums = [0.0] * self._samples
        group_cols = {}

        for row in rows:
            value = row[self._column]
            if count == 0:
                group_cols = {k: row[k] for k in group_key}
                origin = value
            count += 1
            mean += (value - mean) / count

            shifted = value - origin
            weights = rng.choices(self._WEIGHTS, cum_weights=self._CUMULATIVE, k=self._samples)
            weight_sums = [total + w for total, w in zip(weight_sums, weights)]
            value_sums = [total + w * shifted for total, w in zip(value_sums, weights)]

        if count == 0:
            return

        # In a small group a sample can be empty (all weights 0); it has no mean and is skipped.
        means = sorted(origin + v / w for v, w in zip(value_sums, weight_sums) if w > 0)
        has_interval = count > 1 and len(means) > 0

        yield {
            **group_cols,
            'count': count,
            'mean': mean,
            'lower': self._quantile(means, 0.025) if has_interval else None,
            'upper': self._quantile(means, 0.975) if has_interval else None,
        }

    @staticmethod
    def _quantile(ordered: list[float], q: float) -> float:
        """Quantile of a sorted list, with linear interpolation between neighbours."""
        position = q * (len(ordered) - 1)
        low = math.floor(position)
        high = min(low + 1, len(ordered) - 1)
        return ordered[low] + (position - low) * (ordered[high] - ordered[low])
