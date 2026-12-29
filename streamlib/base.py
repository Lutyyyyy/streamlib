from abc import abstractmethod, ABC
import typing as tp
from copy import deepcopy

TRow = dict[str, tp.Any]
TRowsIterable = tp.Iterable[TRow]
TRowsGenerator = tp.Generator[TRow, None, None]


class Operation(ABC):
    """Base class for graph operations; subclasses implement __call__."""
    @abstractmethod
    def __call__(self, rows: TRowsIterable, *args: tp.Any, **kwargs: tp.Any) -> TRowsGenerator:
        """Produce rows from the given inputs; implemented by subclasses."""
        pass


class Read(Operation):
    """Operation that reads rows from a file line by line.
    :param filename: path to the input file
    :param parser: function that turns a line into a row
    """
    def __init__(self, filename: str, parser: tp.Callable[[str], TRow]) -> None:
        self._filename = filename
        self._parser = parser

    def __call__(self, *args: tp.Any, **kwargs: tp.Any) -> TRowsGenerator:
        """Open the file and yield parsed rows one by one."""
        with open(self._filename) as f:
            for line in f:
                yield self._parser(line)


class ReadIterFactory(Operation):
    """Operation that reads rows from an iterator factory in kwargs.
    :param name: name of the kwarg that holds the factory
    """
    def __init__(self, name: str) -> None:
        self._name = name

    def __call__(self, *args: tp.Any, **kwargs: tp.Any) -> TRowsGenerator:
        """Call the factory from kwargs and yield its rows.
        :param kwargs: must contain a zero-argument callable under the name `self._name`
        """
        for row in kwargs[self._name]():
            yield deepcopy(row)
