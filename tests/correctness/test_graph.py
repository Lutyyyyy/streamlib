import pytest

import streamlib as sl


def test_join_shared_graph_prefix() -> None:
    data = [{'key': 1, 'left': 'L1', 'right': 'R1'}, {'key': 2, 'left': 'L2', 'right': 'R2'}]
    source = sl.Graph.graph_from_iter('input')
    assert list(source.run(input=lambda: iter(data))) == data
    left = source.map(sl.Project(['key', 'left']))
    right = source.map(sl.Project(['key', 'right']))
    graph = left.join(sl.InnerJoiner(), right, ['key'])
    for _ in range(2):
        assert list(graph.run(input=lambda: iter(data))) == data


def test_input_rows_are_isolated_between_runs() -> None:
    class AppendTag(sl.Mapper):
        def __call__(self, row: sl.TRow) -> sl.TRowsGenerator:
            row['tags'].append('seen')
            yield row

    data = [{'tags': []}]
    graph = sl.Graph.graph_from_iter('input').map(AppendTag())
    for _ in range(2):
        assert list(graph.run(input=lambda: iter(data))) == [{'tags': ['seen']}]
    assert data == [{'tags': []}]


def test_sort_error_reaches_graph_caller() -> None:
    graph = sl.Graph.graph_from_iter('input').sort(['key'])
    with pytest.raises(KeyError, match='key'):
        list(graph.run(input=lambda: iter([{'other': 1}])))
