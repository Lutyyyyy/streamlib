import pytest
import time
import typing as tp
from collections import deque

import streamlib as sl
from . import memory_watchdog


KiB = 1024
MiB = 1024 * KiB


@pytest.fixture(scope='function')
def baseline_memory() -> tp.Generator[int, None, None]:
    yield _run_watchdog(lambda: time.sleep(0.1), limit=100 * MiB, is_baseline=True)


def _run_watchdog(callback: tp.Callable[[], tp.Any], limit: int, is_baseline: bool) -> int:
    thread = memory_watchdog.MemoryWatchdog(limit=limit, is_baseline=is_baseline)
    thread.start()
    try:
        callback()
    finally:
        thread.stop()
        thread.join()
    return thread.maximum_memory_usage


def run_and_track_memory(callback: tp.Callable[[], tp.Any], limit: int) -> tp.Any:
    process_memory = _run_watchdog(callback, limit=limit, is_baseline=False)
    assert process_memory <= limit


def get_map_data() -> tp.Generator[dict[str, tp.Any], None, None]:
    time.sleep(0.1)  # Some sleep for watchdog catch the memory change
    for _ in range(1000000):
        yield {'data': 'HE.LLO', 'n': 2}


@pytest.mark.parametrize('func_mapper, additional_memory', [
    (sl.DummyMapper(), 1 * MiB),  # Strange memory leap on test start
    (sl.LowerCase(column='data'), 500 * KiB),
    (sl.FilterPunctuation(column='data'), 500 * KiB),
    (sl.Split(column='data', separator='E'), 500 * KiB),
    (sl.Product(columns=['data', 'n'], result_column='prod'), 500 * KiB),
    (sl.Filter(condition=lambda row: row['data'] == 'HE.LLO'), 500 * KiB),
    (sl.Project(columns=['data']), 500 * KiB),
])
def test_heavy_map(func_mapper: sl.Mapper, additional_memory: int, baseline_memory: int) -> None:
    time.sleep(1)
    op = sl.Map(func_mapper)(get_map_data())
    run_and_track_memory(lambda: deque(op, maxlen=0), baseline_memory + additional_memory)


@pytest.mark.parametrize('separator', [None, 'E'])
def test_heavy_split(separator: str | None, baseline_memory: int) -> None:
    func_map = sl.Split(column='data', separator=separator)
    record = {'data': ('word' + (separator or ' ')) * 1000000, 'n': 2}
    op = func_map(record)
    # Allow the input string, but not an eager list of all its words.
    run_and_track_memory(lambda: next(op), baseline_memory + len(record['data']) + 2 * MiB)


def get_reduce_data() -> tp.Generator[dict[str, tp.Any], None, None]:
    for letter in ['a', 'b', 'c', 'ddd']:
        time.sleep(0.1)  # Some sleep for watchdog catch the memory change
        for i in range(305000):
            yield {'key': letter, 'value': i}


@pytest.mark.parametrize('func_reducer, additional_memory', [
    (sl.FirstReducer(), 500 * KiB),
    (sl.TermFrequency(words_column='key'), 500 * KiB),
    (sl.Count(column='key'), 500 * KiB),
    (sl.Sum(column='value'), 500 * KiB),
    (sl.MeanVar(column='value'), 500 * KiB),
    (sl.LinearRegression(x='value', y='value'), 500 * KiB),
    (sl.EMStep(column='value', params=[(0.5, 0.0, 1e10), (0.5, 3e5, 1e10)]), 500 * KiB),
    (sl.PoissonBootstrap(column='value', samples=3), 500 * KiB),
    # Include heap metadata and allocator overhead for the 5000 retained rows.
    (sl.TopN(column='key', n=5000), 4 * MiB),
])
def test_heavy_reduce(func_reducer: sl.Reducer, additional_memory: int, baseline_memory: int) -> None:
    op = sl.Reduce(func_reducer, ('key', ))(get_reduce_data())
    run_and_track_memory(lambda: deque(op, maxlen=0), int(baseline_memory + additional_memory))


@pytest.mark.parametrize('func_joiner, additional_memory', [
    (sl.InnerJoiner(), 100 * MiB),
    (sl.LeftJoiner(), 100 * MiB),
    (sl.RightJoiner(), 100 * MiB),
    (sl.OuterJoiner(), 100 * MiB)
])
def test_heavy_join(func_joiner: sl.Joiner, additional_memory: int, baseline_memory: int) -> None:
    op = sl.Join(func_joiner, ('key', ))(get_reduce_data(), get_reduce_data())
    run_and_track_memory(lambda: next(op), baseline_memory + additional_memory)


def get_complexity_join_data() -> tp.Generator[dict[str, tp.Any], None, None]:
    for n in range(100500):
        yield {'key': n, 'value': n}


@pytest.mark.parametrize('func_joiner', [
    sl.InnerJoiner(),
    sl.LeftJoiner(),
    sl.RightJoiner()
])
def test_complexity_join(func_joiner: sl.Joiner) -> None:
    list(sl.Join(func_joiner, ('key', ))(get_complexity_join_data(), get_complexity_join_data()))
