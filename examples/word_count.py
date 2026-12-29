"""Count words in a JSON Lines file: python -m examples.word_count --help"""

import json
import typing as tp

import click

import streamlib as sl


def word_count_graph(input_stream_name: str, text_column: str = 'text', count_column: str = 'count') -> sl.Graph:
    """Constructs graph which counts words in text_column of all rows passed"""
    return sl.Graph.graph_from_iter(input_stream_name) \
        .map(sl.FilterPunctuation(text_column)) \
        .map(sl.LowerCase(text_column)) \
        .map(sl.Split(text_column)) \
        .sort([text_column]) \
        .reduce(sl.Count(count_column), [text_column]) \
        .sort([count_column, text_column])


def read_rows(path: str) -> tp.Callable[[], tp.Iterator[sl.TRow]]:
    """Return a factory that opens `path` on each call and yields JSON rows."""
    def factory() -> tp.Iterator[sl.TRow]:
        with open(path) as source:
            for line in source:
                yield json.loads(line)
    return factory


@click.command()
@click.option('--input', 'source', type=click.Path(exists=True), required=True, help='JSON Lines with a text column.')
@click.option('--output', type=click.Path(), required=True)
def word_count(source: str, output: str) -> None:
    """Count word occurrences in a text column."""
    with open(output, 'w') as out:
        for row in word_count_graph('docs').run(docs=read_rows(source)):
            print(json.dumps(row), file=out)


if __name__ == '__main__':
    word_count()
