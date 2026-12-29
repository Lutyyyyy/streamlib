import json
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl
from click.testing import CliRunner

from examples.prepare_taxi import prepare
from examples.run_statistics import cli


def run(*args: str) -> str:
    result = CliRunner().invoke(cli, args)
    assert result.exit_code == 0, result.output
    return result.output


def test_prepare_taxi_converts_and_filters(tmp_path: Path) -> None:
    start = datetime(2025, 1, 1, 8)
    trips = [(10.0, 30), (0.0, 30), (10.0, -5), (100_000.0, 30), (10.0, 1)]  # miles, minutes; only the first is valid
    pl.DataFrame({
        'tpep_pickup_datetime': [start] * len(trips),
        'tpep_dropoff_datetime': [start + timedelta(minutes=minutes) for _, minutes in trips],
        'trip_distance': [miles for miles, _ in trips],
    }).write_parquet(tmp_path / 'trips.parquet')

    result = CliRunner().invoke(prepare, ['--input', str(tmp_path / 'trips.parquet'),
                                          '--output', str(tmp_path / 'trips.jsonl')])

    assert result.exit_code == 0, result.output
    [row] = [json.loads(line) for line in (tmp_path / 'trips.jsonl').read_text().splitlines()]
    assert row == {'hour': 8, 'km': 16.09344, 'minutes': 30.0, 'speed': 32.18688}


def test_speed_and_duration(tmp_path: Path) -> None:
    path = tmp_path / 'trips.jsonl'
    trips = [{'hour': 9, 'km': km, 'minutes': 5 + 2 * km, 'speed': 10 + km} for km in (1, 2, 3)]
    path.write_text('\n'.join(map(json.dumps, trips)))
    assert run('speed', '--input', str(path)).splitlines()[1].split() == ['9', '3', '12.00', '±', '1.13']
    assert run('duration', '--input', str(path)).splitlines()[1].split() == ['9', '2.000', '±', '0.000', '5.0']


def test_hours_with_too_few_trips(tmp_path: Path) -> None:
    path = tmp_path / 'trips.jsonl'
    trips = [{'hour': hour, 'km': km, 'minutes': 2 * km, 'speed': 30} for hour, km in [(1, 1), (2, 1), (2, 2)]]
    path.write_text('\n'.join(map(json.dumps, trips)))
    assert run('speed', '--input', str(path)).splitlines()[1].split() == ['1', '1', '30.00', '±', 'n/a']
    assert [line.split() for line in run('duration', '--input', str(path)).splitlines()[1:]] == [
        ['1', 'n/a', '±', 'n/a', 'n/a'],
        ['2', '2.000', '±', 'n/a', '0.0'],
    ]


def test_unknown_city(tmp_path: Path) -> None:
    path = tmp_path / 'temperature.csv'
    path.write_text('datetime,Bonn\n')
    result = CliRunner().invoke(cli, ['seasons', '--input', str(path), '--city', 'Köln'])
    assert result.exit_code == 2
    assert "no column 'Köln'" in result.output


def test_seasons(tmp_path: Path) -> None:
    path, chart = tmp_path / 'temperature.csv', tmp_path / 'chart.png'
    lines = ['datetime,Bonn']
    for month in range(1, 13):
        base = 293.15 if 4 <= month <= 9 else 273.15
        lines += [f'2016-{month:02}-01 {hour:02}:00:00,{base + hour % 5}' for hour in range(24)]
    path.write_text('\n'.join([*lines, '2016-12-02 00:00:00,']))  # the last reading is missing

    output = run('seasons', '--input', str(path), '--city', 'Bonn', '--chart', str(chart))
    assert 'warm group by month: 0% 0% 0% 100% 100% 100% 100% 100% 100% 0% 0% 0%' in output
    assert chart.stat().st_size > 0


def test_coverage() -> None:
    assert len(run('coverage', '--datasets', '2').splitlines()) == 9
