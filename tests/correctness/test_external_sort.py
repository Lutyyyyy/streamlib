import random
import typing as tp
from multiprocessing import active_children
from operator import itemgetter

import pytest

from streamlib import external_sort
from streamlib.external_sort import ExternalSort

Files = list[tp.IO[bytes]]


@pytest.fixture
def files(monkeypatch: pytest.MonkeyPatch) -> Files:
    """Temporary files opened by the sorter during the test."""
    opened = []
    create = external_sort.TemporaryFile

    def tracked() -> tp.IO[bytes]:
        opened.append(create())
        return opened[-1]

    monkeypatch.setattr(external_sort, 'TemporaryFile', tracked)
    return opened


@pytest.mark.parametrize('chunk_size', [10, 300])  # batches of one row and of several rows
@pytest.mark.parametrize('size', [0, 1, 9, 10, 11, 20, 995])
def test_matches_builtin_sort(size: int, chunk_size: int) -> None:
    generator = random.Random(size)
    # Few distinct keys, so that the unique `id` shows whether equal rows keep their order.
    rows = [{'a': generator.randrange(3), 'b': generator.choice('xyz'), 'id': i} for i in range(size)]
    assert list(ExternalSort(['a', 'b'], chunk_size)(rows)) == sorted(rows, key=itemgetter('a', 'b'))


@pytest.mark.parametrize('chunk_size', [1, 10])
@pytest.mark.parametrize(('rows', 'error'), [
    ([{'key': 1}, {'other': 1}], KeyError),
    ([{'key': 1}, {'key': 'x'}], TypeError),  # with chunk_size=1 the keys first meet in the merge
])
def test_errors_reach_the_caller(rows: list[dict[str, tp.Any]], error: type[Exception], chunk_size: int,
                                 files: Files) -> None:
    with pytest.raises(error):
        list(ExternalSort(['key'], chunk_size)(rows))
    assert [file.closed for file in files] == [True]


def test_input_error_closes_the_file(files: Files) -> None:
    def broken() -> tp.Iterator[dict[str, int]]:
        yield from ({'key': i} for i in range(5))
        raise OSError('broken input')

    with pytest.raises(OSError, match='broken input'):
        list(ExternalSort(['key'], chunk_size=2)(broken()))
    assert [file.closed for file in files] == [True]


def test_early_stop_closes_the_file(files: Files) -> None:
    processes = active_children()
    result = ExternalSort(['key'], chunk_size=10)({'key': i} for i in range(100))
    assert next(result) == {'key': 0}
    assert active_children() == processes
    assert [file.closed for file in files] == [False]
    result.close()
    assert [file.closed for file in files] == [True]


def test_rejects_invalid_chunk_size() -> None:
    with pytest.raises(ValueError, match='chunk_size'):
        ExternalSort(['key'], chunk_size=0)
