import typing as tp

from .base import Read, ReadIterFactory, TRow, TRowsGenerator, TRowsIterable
from .external_sort import ExternalSort
from .joiners import Join, Joiner
from .mappers import Map, Mapper
from .reducers import Reduce, Reducer

class Graph:
    """Computational graph implementation"""

    _op: tp.Callable[..., TRowsGenerator]

    def __init__(self) -> None:
        """Create an empty graph node with no operation and no parents."""
        self._parent: Graph | None = None
        self._second_parent: Graph | None = None

    @classmethod
    def _construct(cls, op: tp.Callable[..., TRowsGenerator], parent: tp.Optional['Graph'] = None) -> 'Graph':
        """Build a graph node from an operation and an optional parent.
        :param op: callable that produces rows; may accept kwargs, one
            row stream, or two row streams depending on the operation
        :param parent: upstream graph node, or None for a source
        """
        graph = cls()
        graph._op = op
        graph._parent = parent
        return graph

    @staticmethod
    def graph_from_iter(name: str) -> 'Graph':
        """Construct new graph which reads rows from an iterator factory passed to `run`
        :param name: name of the `run` argument that holds the factory
        """
        return Graph._construct(ReadIterFactory(name))

    @staticmethod
    def graph_from_file(filename: str, parser: tp.Callable[[str], TRow]) -> 'Graph':
        """Construct new graph which reads rows from a file
        :param filename: filename to read from
        :param parser: parser from string to Row
        """
        return Graph._construct(Read(filename, parser))

    def map(self, mapper: Mapper) -> 'Graph':
        """Construct new graph extended with map operation with particular mapper
        :param mapper: mapper to use
        """
        return Graph._construct(Map(mapper), self)

    def reduce(self, reducer: Reducer, keys: tp.Sequence[str]) -> 'Graph':
        """Construct new graph extended with reduce operation with particular reducer
        :param reducer: reducer to use
        :param keys: keys for grouping
        """
        return Graph._construct(Reduce(reducer, keys), self)

    def sort(self, keys: tp.Sequence[str], chunk_size: int = 25_000) -> 'Graph':
        """Construct new graph extended with sort operation
        :param keys: sorting keys (typical is tuple of strings)
        :param chunk_size: number of rows sorted in memory at a time; lower it if rows are large
        """
        return Graph._construct(ExternalSort(keys, chunk_size), self)

    def join(self, joiner: Joiner, join_graph: 'Graph', keys: tp.Sequence[str]) -> 'Graph':
        """Construct new graph extended with join operation with another graph
        :param joiner: join strategy to use
        :param join_graph: other graph to join with
        :param keys: join keys
        """
        graph = Graph._construct(Join(joiner, keys), self)
        graph._second_parent = join_graph
        return graph

    def run(self, **kwargs: tp.Any) -> TRowsIterable:
        """Single method to start execution; data sources passed as kwargs"""
        if self._parent is None:
            yield from self._op(**kwargs)
        elif self._second_parent is None:
            yield from self._op(self._parent.run(**kwargs))
        else:
            yield from self._op(self._parent.run(**kwargs), self._second_parent.run(**kwargs))
