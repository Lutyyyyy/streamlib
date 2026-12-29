import math
import random
import typing as tp

import streamlib as sl

Params = tp.Sequence[tuple[float, float, float]]


def half_width(row: sl.TRow) -> float | None:
    """Half-width of the normal 95% interval, from the output of MeanVar."""
    return None if row['var'] is None else 1.96 * math.sqrt(row['var'] / row['count'])


def mean_interval_graph(input_stream_name: str, column: str, keys: tp.Sequence[str]) -> sl.Graph:
    """Mean of a column in every group with a normal 95% confidence interval"""
    return sl.Graph.graph_from_iter(input_stream_name) \
                .sort(keys) \
                .reduce(sl.MeanVar(column), keys) \
                .map(sl.Apply(half_width, 'half_width')) \
                .map(sl.Project([*keys, 'count', 'mean', 'half_width']))


def regression_graph(input_stream_name: str, x: str, y: str, keys: tp.Sequence[str]) -> sl.Graph:
    """Straight line y = intercept + slope * x in every group"""
    return sl.Graph.graph_from_iter(input_stream_name) \
                .sort(keys) \
                .reduce(sl.LinearRegression(x, y), keys)


def fit_two_groups(rows: tp.Callable[[], tp.Iterator[sl.TRow]], column: str, iterations: int = 60) -> Params:
    """Fit a mixture of two normal distributions; every EM iteration is one run over the data"""
    source = sl.Graph.graph_from_iter('rows')
    [start] = source.reduce(sl.MeanVar(column), ()).run(rows=rows)
    spread = math.sqrt(start['var'])
    params: Params = [(0.5, start['mean'] - spread, start['var']), (0.5, start['mean'] + spread, start['var'])]
    for _ in range(iterations):
        [step] = source.reduce(sl.EMStep(column, params), ()).run(rows=rows)
        params = step['params']
    return params


def upper_group_graph(input_stream_name: str, column: str, params: Params, keys: tp.Sequence[str]) -> sl.Graph:
    """Average probability that a row belongs to the second component of a fitted mixture, in every group"""
    def probability(row: sl.TRow) -> float:
        lower, upper = (math.log(weight) - 0.5 * math.log(var) - (row[column] - mean) ** 2 / (2 * var)
                        for weight, mean, var in params)
        return 1 / (1 + math.exp(min(lower - upper, 700)))

    return sl.Graph.graph_from_iter(input_stream_name) \
                .map(sl.Apply(probability, 'probability')) \
                .sort(keys) \
                .reduce(sl.MeanVar('probability'), keys) \
                .map(sl.Project([*keys, 'mean']))


def coverage(draw: tp.Callable[[random.Random], float], true_mean: float, size: int, datasets: int = 1000,
             seed: int = 0) -> dict[str, float]:
    """Share of simulated datasets whose 95% interval contains the true mean, for both kinds of interval"""
    generator = random.Random(seed)
    hits = {'normal': 0, 'bootstrap': 0}
    for number in range(datasets):
        rows = [{'x': draw(generator)} for _ in range(size)]
        [row] = sl.MeanVar('x')((), rows)
        hits['normal'] += abs(row['mean'] - true_mean) <= half_width(row)
        [row] = sl.PoissonBootstrap('x', seed=number)((), rows)
        hits['bootstrap'] += row['lower'] <= true_mean <= row['upper']
    return {name: count / datasets for name, count in hits.items()}
