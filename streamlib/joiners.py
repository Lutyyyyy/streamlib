from abc import abstractmethod, ABC
import typing as tp
from itertools import groupby

from .base import TRow, TRowsGenerator, TRowsIterable
from .base import Operation

class Joiner(ABC):
    """Base class for joiners"""
    def __init__(self, suffix_a: str = '_1', suffix_b: str = '_2') -> None:
        self._a_suffix = suffix_a
        self._b_suffix = suffix_b

    @abstractmethod
    def __call__(self, keys: tp.Sequence[str], rows_a: TRowsIterable, rows_b: TRowsIterable) -> TRowsGenerator:
        """
        :param keys: join keys
        :param rows_a: left table rows
        :param rows_b: right table rows
        """
        pass

    def merge_rows(self, row_a: TRow, row_b: TRow, keys: tp.Sequence[str]) -> TRow:
        """Merge two rows into one, adding suffixes to clashing non-key columns.
        Suffixes are taken from the joiner (`suffix_a` / `suffix_b` in __init__).
        :param row_a: row from the left table
        :param row_b: row from the right table
        :param keys: join keys, kept without suffix
        """
        result = {}
        common = (row_a.keys() & row_b.keys()) - set(keys)

        for key, value in row_a.items():
            new_key = key + self._a_suffix if key in common else key
            result[new_key] = value

        for key, value in row_b.items():
            new_key = key + self._b_suffix if key in common else key
            result[new_key] = value

        return result

    def _join(self,
              keys: tp.Sequence[str],
              rows_a: TRowsIterable,
              rows_b: TRowsIterable,
              keep_left: bool,
              keep_right: bool
              ) -> TRowsGenerator:
        """Join one group of rows with equal keys from each table.
        Yields every pair of rows; if one side is empty, yields the other side's rows
        only when the corresponding flag is set (this is how outer joins are built).
        :param keep_left: yield left rows when the right group is empty
        :param keep_right: yield right rows when the left group is empty
        """
        rows_b = list(rows_b)

        if not rows_b:
            if keep_left:
                yield from rows_a
            return

        has_left = False

        for row_a in rows_a:
            has_left = True
            for row_b in rows_b:
                yield self.merge_rows(row_a, row_b, keys)

        if not has_left and keep_right:
            yield from rows_b

class Join(Operation):
    """Operation that joins two row streams sorted by `keys` (sort-merge join).
    :param joiner: join strategy (inner, outer, left or right)
    :param keys: join keys shared by both streams
    """
    def __init__(self, joiner: Joiner, keys: tp.Sequence[str]) -> None:
        self._keys = keys
        self._joiner = joiner

    def __call__(self, rows: TRowsIterable, *args: tp.Any, **kwargs: tp.Any) -> TRowsGenerator:
        """Walk both sorted streams group by group and pass each key group to the joiner.
        Groups present on only one side are passed with an empty other side.
        """
        rows_a, rows_b = rows, args[0]

        groups_a = iter(groupby(rows_a, key=lambda p: tuple(p[k] for k in self._keys)))
        groups_b = iter(groupby(rows_b, key=lambda p: tuple(p[k] for k in self._keys)))

        group_a = next(groups_a, None)
        group_b = next(groups_b, None)

        while group_a is not None and group_b is not None:
            if group_a[0] == group_b[0]:
                yield from self._joiner(self._keys, group_a[1], group_b[1])
                group_a = next(groups_a, None)
                group_b = next(groups_b, None)

            elif group_a[0] < group_b[0]:
                yield from self._joiner(self._keys, group_a[1], iter(()))
                group_a = next(groups_a, None)

            else:
                yield from self._joiner(self._keys, iter(()), group_b[1])
                group_b = next(groups_b, None)

        while group_a is not None:
            yield from self._joiner(self._keys, group_a[1], iter(()))
            group_a = next(groups_a, None)

        while group_b is not None:
            yield from self._joiner(self._keys, iter(()), group_b[1])
            group_b = next(groups_b, None)

class InnerJoiner(Joiner):
    """Join with inner strategy"""
    def __call__(self, keys: tp.Sequence[str], rows_a: TRowsIterable, rows_b: TRowsIterable) -> TRowsGenerator:
        yield from self._join(keys, rows_a, rows_b, keep_left=False, keep_right=False)

class OuterJoiner(Joiner):
    """Join with outer strategy"""
    def __call__(self, keys: tp.Sequence[str], rows_a: TRowsIterable, rows_b: TRowsIterable) -> TRowsGenerator:
        yield from self._join(keys, rows_a, rows_b, keep_left=True, keep_right=True)

class LeftJoiner(Joiner):
    """Join with left strategy"""
    def __call__(self, keys: tp.Sequence[str], rows_a: TRowsIterable, rows_b: TRowsIterable) -> TRowsGenerator:
        yield from self._join(keys, rows_a, rows_b, keep_left=True, keep_right=False)

class RightJoiner(Joiner):
    """Join with right strategy"""
    def __call__(self, keys: tp.Sequence[str], rows_a: TRowsIterable, rows_b: TRowsIterable) -> TRowsGenerator:
        yield from self._join(keys, rows_a, rows_b, keep_left=False, keep_right=True)
