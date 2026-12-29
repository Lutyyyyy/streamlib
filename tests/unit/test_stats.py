import math
import random
import statistics
import typing as tp

import pytest

import streamlib as sl


def test_mean_var_matches_statistics_module() -> None:
    generator = random.Random(1)
    groups = {(city, hour): [generator.gauss(hour, 5) for _ in range(50 + hour)]
              for city in ('Bonn', 'Berlin') for hour in range(3)}
    rows = [{'city': city, 'hour': hour, 'speed': speed, 'other': 'x'}
            for (city, hour), speeds in groups.items() for speed in speeds]
    generator.shuffle(rows)

    keys = ['city', 'hour']
    graph = sl.Graph.graph_from_iter('trips').sort(keys).reduce(sl.MeanVar('speed'), keys)

    assert list(graph.run(trips=lambda: iter(rows))) == [
        {'city': city, 'hour': hour, 'count': len(speeds),
         'mean': pytest.approx(statistics.mean(speeds)), 'var': pytest.approx(statistics.variance(speeds))}
        for (city, hour), speeds in sorted(groups.items())
    ]


def test_mean_var_is_numerically_stable() -> None:
    # The variance is 30, but the difference of two sums around 1e18 loses it completely.
    rows = [{'x': 1e9 + value} for value in (4, 7, 13, 16)]
    assert list(sl.MeanVar('x')((), rows)) == [{'count': 4, 'mean': 1e9 + 10, 'var': pytest.approx(30)}]


def test_mean_var_of_one_row() -> None:
    assert list(sl.MeanVar('x')(('key',), [{'key': 'a', 'x': 5}])) == [
        {'key': 'a', 'count': 1, 'mean': 5, 'var': None}
    ]


def test_mean_var_of_empty_input() -> None:
    assert list(sl.MeanVar('x')((), [])) == []


def test_regression_matches_statistics_module() -> None:
    generator = random.Random(2)
    rows = [{'hour': i % 3, 'km': (km := generator.uniform(1, 20)), 'min': 4 + (i % 3 + 1) * km + generator.gauss(0, 3)}
            for i in range(300)]
    graph = sl.Graph.graph_from_iter('trips').sort(['hour']).reduce(sl.LinearRegression('km', 'min'), ['hour'])
    result = list(graph.run(trips=lambda: iter(rows)))

    assert [row['hour'] for row in result] == [0, 1, 2]
    for row in result:
        group = [r for r in rows if r['hour'] == row['hour']]
        line = statistics.linear_regression([r['km'] for r in group], [r['min'] for r in group])
        assert row['count'] == 100
        assert (row['slope'], row['intercept']) == pytest.approx((line.slope, line.intercept))


@pytest.mark.parametrize('shift', [0, 1e8])  # a large shift of x must not change the slope or its error
def test_regression_standard_error(shift: float) -> None:
    # By hand: Sxx = 10, Sxy = 6, residual sum of squares = 2.4, so slope_se = sqrt(2.4 / 3 / 10).
    rows = [{'x': x + shift, 'y': y} for x, y in zip(range(1, 6), (2, 4, 5, 4, 5))]
    assert list(sl.LinearRegression('x', 'y')((), rows)) == [
        {'count': 5, 'slope': pytest.approx(0.6), 'intercept': pytest.approx(2.2 - 0.6 * shift),
         'slope_se': pytest.approx(0.08 ** 0.5)}
    ]


def test_regression_with_repeated_x_first() -> None:
    # By hand: slope = 2, intercept = 1, residuals -1, 0, 1, 0.5, -0.5.
    rows = [{'x': x, 'y': y} for x, y in [(1, 2), (1, 3), (1, 4), (2, 5.5), (2, 4.5)]]
    assert list(sl.LinearRegression('x', 'y')((), rows)) == [
        {'count': 5, 'slope': pytest.approx(2), 'intercept': pytest.approx(1),
         'slope_se': pytest.approx((2.5 / 3 / 1.2) ** 0.5)}
    ]


@pytest.mark.parametrize('slope', [0.3, 0.7])
def test_regression_of_exact_line(slope: float) -> None:
    # Here rounding makes the residual sum of squares slightly negative.
    rows = [{'x': x, 'y': slope * x + 0.1} for x in range(50)]
    [row] = sl.LinearRegression('x', 'y')((), rows)
    assert row['slope'] == pytest.approx(slope)
    assert isinstance(row['slope_se'], float)  # a negative number ** 0.5 is complex in Python
    assert row['slope_se'] == pytest.approx(0, abs=1e-6)


@pytest.mark.parametrize(('points', 'expected'), [
    ([(1, 2)], {'slope': None, 'intercept': None, 'slope_se': None}),
    ([(1, 2), (1, 3), (1, 7)], {'slope': None, 'intercept': None, 'slope_se': None}),
    ([(0, 1), (2, 5)], {'slope': 2, 'intercept': 1, 'slope_se': None}),
])
def test_regression_of_too_little_data(points: list[tuple[int, int]], expected: dict[str, float | None]) -> None:
    rows = [{'key': 'a', 'x': x, 'y': y} for x, y in points]
    assert list(sl.LinearRegression('x', 'y')(('key',), rows)) == [{'key': 'a', 'count': len(points), **expected}]


def test_regression_of_empty_input() -> None:
    assert list(sl.LinearRegression('x', 'y')((), [])) == []


def em_step(values: list[float], params: list[tuple[float, float, float]]) -> dict[str, tp.Any]:
    """Run one iteration on plain numbers."""
    [row] = sl.EMStep('x', params)((), [{'x': value} for value in values])
    return row


def test_em_step_matches_direct_formulas() -> None:
    values = [-1.0, 0.0, 0.5, 3.0, 4.0, 4.5, 6.0]
    params = [(0.3, 0.0, 1.0), (0.7, 4.0, 2.0)]

    joint = [[w * statistics.NormalDist(m, v ** 0.5).pdf(x) for w, m, v in params] for x in values]
    expected = []
    for j in range(2):
        shares = [row[j] / sum(row) for row in joint]
        mean = sum(r * x for r, x in zip(shares, values)) / sum(shares)
        var = sum(r * (x - mean) ** 2 for r, x in zip(shares, values)) / sum(shares)
        expected.append(pytest.approx((sum(shares) / len(values), mean, var)))

    row = em_step(values, params)
    assert row['params'] == expected
    assert row['log_likelihood'] == pytest.approx(sum(math.log(sum(row)) for row in joint))


@pytest.mark.parametrize('shift', [0, 1e8])
def test_em_step_with_one_component(shift: float) -> None:
    values = [shift + value for value in (4, 7, 13, 16)]
    [(weight, mean, var)] = em_step(values, [(1.0, shift, 25.0)])['params']
    assert (weight, mean, var) == pytest.approx((1, shift + 10, 22.5))


def test_em_step_survives_an_outlier() -> None:
    # Both densities at 1000 are too small for a float and round to zero.
    row = em_step([0, 1, 9, 10, 1000], [(0.5, 0.0, 1.0), (0.5, 10.0, 1.0)])
    assert [weight for weight, _, _ in row['params']] == pytest.approx([0.4, 0.6])
    assert row['log_likelihood'] == pytest.approx(-990 ** 2 / 2, rel=1e-3)


def test_em_recovers_the_true_mixture() -> None:
    generator = random.Random(3)
    values = [generator.gauss(0, 2) if generator.random() < 0.3 else generator.gauss(10, 3) for _ in range(5000)]
    graph_input = [{'x': value} for value in values]
    params, history = [(0.5, 2.0, 20.0), (0.5, 8.0, 20.0)], []
    for _ in range(40):
        graph = sl.Graph.graph_from_iter('data').reduce(sl.EMStep('x', params), ())
        [row] = graph.run(data=lambda: iter(graph_input))
        params = row['params']
        history.append(row['log_likelihood'])

    assert all(after >= before - 1e-6 for before, after in zip(history, history[1:]))
    for (weight, mean, var), (true_weight, true_mean, true_sd) in zip(params, [(0.3, 0, 2), (0.7, 10, 3)]):
        assert weight == pytest.approx(true_weight, abs=0.03)
        assert mean == pytest.approx(true_mean, abs=0.3)
        assert var ** 0.5 == pytest.approx(true_sd, abs=0.3)


@pytest.mark.parametrize('params', [
    [],
    [(0.0, 0.0, 1.0)],
    [(-0.5, 0.0, 1.0), (1.5, 0.0, 1.0)],
    [(1.0, 0.0, 0.0)],  # a component that collapsed onto identical values
])
def test_em_step_rejects_invalid_params(params: list[tuple[float, float, float]]) -> None:
    with pytest.raises(ValueError, match='EMStep needs'):
        sl.EMStep('x', params)


def test_em_step_keeps_group_keys_and_ignores_empty_input() -> None:
    step = sl.EMStep('x', [(1.0, 0.0, 1.0)])
    [row] = step(('city',), [{'city': 'Bonn', 'x': 1}, {'city': 'Bonn', 'x': 3}])
    assert row['city'] == 'Bonn'
    assert list(step((), [])) == []


def test_bootstrap_agrees_with_the_normal_interval() -> None:
    generator = random.Random(4)
    values = [generator.gauss(50, 10) for _ in range(400)]
    [row] = sl.PoissonBootstrap('x', samples=1000)((), [{'x': value} for value in values])

    mean, half_width = statistics.mean(values), 1.96 * statistics.stdev(values) / len(values) ** 0.5
    assert row['count'] == 400
    assert row['mean'] == pytest.approx(mean)
    assert mean - row['lower'] == pytest.approx(half_width, rel=0.2)
    assert row['upper'] - mean == pytest.approx(half_width, rel=0.2)


def test_bootstrap_is_reproducible() -> None:
    rows = [{'x': x} for x in range(20)]
    bootstrap = sl.PoissonBootstrap('x', seed=1)
    first = list(bootstrap((), rows))
    assert list(bootstrap((), rows)) == first
    assert list(sl.PoissonBootstrap('x', seed=2)((), rows)) != first


def test_bootstrap_of_one_row() -> None:
    [row] = sl.PoissonBootstrap('x')(('key',), [{'key': 'a', 'x': 5}])
    assert row == {'key': 'a', 'count': 1, 'mean': 5, 'lower': None, 'upper': None}


def test_bootstrap_skips_empty_samples() -> None:
    # Both rows have weight zero in about 14% of the samples; those have no mean.
    [row] = sl.PoissonBootstrap('x')((), [{'x': 5}, {'x': 7}])
    assert (row['lower'], row['mean'], row['upper']) == pytest.approx((5, 6, 7))


def test_bootstrap_of_empty_input() -> None:
    assert list(sl.PoissonBootstrap('x')((), [])) == []
