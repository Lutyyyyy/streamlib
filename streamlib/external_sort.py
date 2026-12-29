import heapq
import pickle
import typing as tp
from itertools import islice
from operator import itemgetter
from tempfile import TemporaryFile

from .base import Operation, TRow, TRowsGenerator, TRowsIterable

BATCHES_PER_RUN = 250  # merging holds one batch of every run, so batches must be small


class ExternalSort(Operation):
    """Stable sort that holds about `chunk_size` rows in memory and the rest in a temporary file."""

    def __init__(self, keys: tp.Sequence[str], chunk_size: int = 25_000) -> None:
        if chunk_size < 1:
            raise ValueError('chunk_size must be positive')
        self._key = itemgetter(*keys)
        self._chunk_size = chunk_size

    def __call__(self, rows: TRowsIterable, *args: tp.Any, **kwargs: tp.Any) -> TRowsGenerator:
        rows = iter(rows)
        runs = []
        with TemporaryFile() as file:
            while True:
                chunk = sorted(islice(rows, self._chunk_size), key=self._key)
                if len(chunk) < self._chunk_size:
                    break  # the last chunk is merged straight from memory
                runs.append(_read(file, _write(file, chunk)))
                del chunk  # otherwise it stays in memory while the next one is read
            yield from heapq.merge(*runs, chunk, key=self._key)


def _write(file: tp.IO[bytes], rows: list[TRow]) -> list[int]:
    """Append rows to the file in batches and return the offset of each batch."""
    offsets = []
    batch_size = len(rows) // BATCHES_PER_RUN + 1
    for start in range(0, len(rows), batch_size):
        offsets.append(file.tell())
        pickle.dump(rows[start:start + batch_size], file)
    return offsets


def _read(file: tp.IO[bytes], offsets: list[int]) -> TRowsGenerator:
    for offset in offsets:
        file.seek(offset)  # other runs move the position between batches
        yield from pickle.load(file)
