import typing as tp
from collections import deque

import pytest

from streamlib.external_sort import ExternalSort
from .test_operations import MiB, baseline_memory, run_and_track_memory  # noqa: F401


def get_rows(count: int) -> tp.Iterator[dict[str, tp.Any]]:
    for i in range(count):
        yield {'key': i * 7919 % count, 'text': f'row number {i}'}


@pytest.mark.parametrize(('count', 'chunk_size'), [
    (250_000, 25_000),
    (1_000_000, 25_000),
    (1_000_000, 1_000),  # many runs to merge
])
def test_heavy_sort(count: int, chunk_size: int, baseline_memory: int) -> None:  # noqa: F811
    result = ExternalSort(['key'], chunk_size)(get_rows(count))
    run_and_track_memory(lambda: deque(result, maxlen=0), baseline_memory + 20 * MiB)
