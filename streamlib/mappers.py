from abc import abstractmethod, ABC
import typing as tp
import string
import re
import math
from .base import TRow, TRowsGenerator, TRowsIterable
from .base import Operation

class Mapper(ABC):
    """Base class for mappers"""
    @abstractmethod
    def __call__(self, row: TRow) -> TRowsGenerator:
        """
        :param row: one table row
        """
        pass

class Map(Operation):
    """Operation that applies a row-wise mapper to every row.
    :param mapper: callable that turns one row into zero or more rows
    """
    def __init__(self, mapper: Mapper) -> None:
        self._mapper = mapper

    def __call__(self, rows: TRowsIterable, *args: tp.Any, **kwargs: tp.Any) -> TRowsGenerator:
        """Apply the mapper to each input row and yield the results."""
        for row in rows:
            yield from self._mapper(row)

class DummyMapper(Mapper):
    """Yield exactly the row passed"""
    def __call__(self, row: TRow) -> TRowsGenerator:
        yield row

class FilterPunctuation(Mapper):
    """Remove punctuation"""

    _TABLE = str.maketrans('', '', string.punctuation)

    def __init__(self, column: str) -> None:
        """
        :param column: name of column to process
        """
        self._column = column

    def __call__(self, row: TRow) -> TRowsGenerator:
        cleaned = row[self._column]
        if isinstance(cleaned, str):
            cleaned = cleaned.translate(self._TABLE)
        yield {**row, self._column: cleaned}

class LowerCase(Mapper):
    """Replace column value with value in lower case"""
    def __init__(self, column: str) -> None:
        """
        :param column: name of column to process
        """
        self._column = column

    def __call__(self, row: TRow) -> TRowsGenerator:
        lowered = row[self._column].lower()
        yield {**row, self._column: lowered}

class Split(Mapper):
    """Split a row into multiple rows by separator"""
    def __init__(self, column: str, separator: str | None = None) -> None:
        """
        :param column: name of column to split
        :param separator: string to separate by
        """
        if separator == '':
            raise ValueError("empty separator")
        self._column = column
        self._separator = separator
        self._re = (re.compile(r'\s+' if separator is None else re.escape(separator)))
        self._keep_empty = separator is not None

    def __call__(self, row: TRow) -> TRowsGenerator:
        value = row[self._column]
        if not isinstance(value, str):
            raise TypeError(f"Split: {self._column!r} must be str, got {type(value).__name__}")

        start = 0
        for match in self._re.finditer(value):
            piece = value[start:match.start()]
            if self._keep_empty or match.start() > start:
                yield {**row, self._column: piece}
            start = match.end()
        piece = value[start:]
        if self._keep_empty or start < len(value):
            yield {**row, self._column: piece}

class Product(Mapper):
    """Calculates product of multiple columns"""
    def __init__(self, columns: tp.Sequence[str], result_column: str = 'product') -> None:
        """
        :param columns: column names to product
        :param result_column: column name to save product in
        """
        self._columns = columns
        self._result_column = result_column

    def __call__(self, row: TRow) -> TRowsGenerator:
        yield {**row, self._result_column: math.prod(row[col] for col in self._columns)}

class Filter(Mapper):
    """Remove records that don't satisfy some condition"""
    def __init__(self, condition: tp.Callable[[TRow], bool]) -> None:
        """
        :param condition: if condition is not true - remove record
        """
        self._condition = condition

    def __call__(self, row: TRow) -> TRowsGenerator:
        if self._condition(row):
            yield row

class Project(Mapper):
    """Leave only mentioned columns"""
    def __init__(self, columns: tp.Sequence[str]) -> None:
        """
        :param columns: names of columns
        """
        self._columns = columns

    def __call__(self, row: TRow) -> TRowsGenerator:
        yield {col: row[col] for col in self._columns}

class Apply(Mapper):
    """Apply a function to each row."""
    def __init__(self, func: tp.Callable[[TRow], tp.Any], result_column: str) -> None:
        """
        :param func: function to compute the new value for the column
        :param result_column: the name of the column to write the result to
        """
        self._func = func
        self._result_column = result_column

    def __call__(self, row: TRow) -> TRowsGenerator:
        new_row = {**row, self._result_column: self._func(row)}
        yield new_row
