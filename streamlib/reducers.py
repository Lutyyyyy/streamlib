from abc import abstractmethod, ABC
import typing as tp
import heapq
from collections import Counter
from itertools import groupby

from .base import TRowsGenerator, TRowsIterable
from .base import Operation

class Reducer(ABC):
    """Base class for reducers"""
    @abstractmethod
    def __call__(self, group_key: tuple[str, ...], rows: TRowsIterable) -> TRowsGenerator:
        """
        :param rows: table rows
        """
        pass

class Reduce(Operation):
    """Operation that groups rows by keys and aggregates each group.
    :param reducer: callable that turns a group of rows into output rows
    :param keys: columns to group by
    """
    def __init__(self, reducer: Reducer, keys: tp.Sequence[str]) -> None:
        self._reducer = reducer
        self._keys = tuple(keys)

    def __call__(self, rows: TRowsIterable, *args: tp.Any, **kwargs: tp.Any) -> TRowsGenerator:
        """Group input rows by `keys` and yield the reducer output for each group."""
        if not self._keys:
            yield from self._reducer(self._keys, rows)
            return
        for _, group in groupby(rows, key=lambda p: tuple(p[k] for k in self._keys)):
            yield from self._reducer(self._keys, group)

class FirstReducer(Reducer):
    """Yield only first row from passed ones"""
    def __call__(self, group_key: tuple[str, ...], rows: TRowsIterable) -> TRowsGenerator:
        for row in rows:
            yield row
            break

class TopN(Reducer):
    """Calculate top N by value"""
    def __init__(self, column: str, n: int) -> None:
        """
        :param column: column name to get top by
        :param n: number of top values to extract
        """
        self._column_max = column
        self._n = n

    def __call__(self, group_key: tuple[str, ...], rows: TRowsIterable) -> TRowsGenerator:
        if self._n == 0:
            return
        heap = []
        for idx, row in enumerate(rows):
            item = (row[self._column_max], idx, row)
            if len(heap) < self._n:
                heapq.heappush(heap, item)
            elif item[0] > heap[0][0]:
                heapq.heapreplace(heap, item)
        for _, _, row in sorted(heap, reverse=True):
            yield row


class TermFrequency(Reducer):
    """Calculate frequency of values in column"""
    def __init__(self, words_column: str, result_column: str = 'tf') -> None:
        """
        :param words_column: name for column with words
        :param result_column: name for result column
        """
        self._words_column = words_column
        self._result_column = result_column

    def __call__(self, group_key: tuple[str, ...], rows: TRowsIterable) -> TRowsGenerator:
        counts = Counter()
        group_cols = {}
        first = True

        for row in rows:
            if first:
                group_cols = {k: row[k] for k in group_key}
                first = False
            counts[row[self._words_column]] += 1

        total = sum(counts.values())

        for word, cnt in counts.items():
            yield {**group_cols, self._words_column: word, self._result_column: cnt / total}

class Count(Reducer):
    """
    Count records by key
    Example for group_key=('a',) and column='d'
        {'a': 1, 'b': 5, 'c': 2}
        {'a': 1, 'b': 6, 'c': 1}
        =>
        {'a': 1, 'd': 2}
    """
    def __init__(self, column: str) -> None:
        """
        :param column: name for result column
        """
        self._column = column

    def __call__(self, group_key: tuple[str, ...], rows: TRowsIterable) -> TRowsGenerator:
        total = 0
        group_cols = {}
        first = True

        for row in rows:
            if first:
                group_cols = {k: row[k] for k in group_key}
                first = False
            total += 1

        yield {**group_cols, self._column: total}

class Sum(Reducer):
    """
    Sum values aggregated by key
    Example for key=('a',) and column='b'
        {'a': 1, 'b': 2, 'c': 4}
        {'a': 1, 'b': 3, 'c': 5}
        =>
        {'a': 1, 'b': 5}
    """
    def __init__(self, column: str, result_column: str | None = None) -> None:
        """
        :param column: name for sum column
        """
        self._column = column
        if result_column is not None:
            self._result_column = result_column
        else:
            self._result_column = column

    def __call__(self, group_key: tuple[str, ...], rows: TRowsIterable) -> TRowsGenerator:
        total = 0
        group_cols = {}
        first = True

        for row in rows:
            if first:
                group_cols = {k: row[k] for k in group_key}
                first = False
            total += row[self._column]

        yield {**group_cols, self._result_column: total}
