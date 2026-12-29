import json
from pathlib import Path
import streamlib as sl


def test_graph_from_file(tmp_path: Path) -> None:
    input_data = [
        {'doc_id': 1, 'text': 'first'},
        {'doc_id': 2, 'text': 'second'},
        {'doc_id': 3, 'text': 'third'}
        ]

    path = tmp_path / 'data.txt'
    with open(path, 'w', encoding='utf-8') as f:
        for row in input_data:
            f.write(json.dumps(row) + '\n')

    graph = sl.Graph.graph_from_file(str(path), json.loads)

    run_result_1 = list(graph.run())

    assert run_result_1 == input_data

    run_result_2 = list(graph.run())
    assert run_result_2 == input_data

def test_graph_from_iter() -> None:
    input_data = [
        {'doc_id': 1, 'text': 'first'},
        {'doc_id': 2, 'text': 'second'},
        {'doc_id': 3, 'text': 'third'}
        ]

    source_name = 'input'
    graph = sl.Graph.graph_from_iter(source_name)

    run_result = list(graph.run(input = lambda: iter(input_data)))
    assert run_result == input_data

def test_map() -> None:
    input_data = [
        {'doc_id': 1, 'text': 'First'},
        {'doc_id': 2, 'text': 'SECOND+second'},
        {'doc_id': 3, 'text': 'ThIrD.'}
    ]
    lowercase_data =  [
        {'doc_id': 1, 'text': 'first'},
        {'doc_id': 2, 'text': 'second+second'},
        {'doc_id': 3, 'text': 'third.'}
    ]

    source_name = 'input'
    graph = sl.Graph.graph_from_iter(source_name).map(sl.LowerCase('text'))

    run_result = list(graph.run(input = lambda: iter(input_data)))
    assert run_result == lowercase_data

def test_sort() -> None:
    input_data = [
        {'a': 1, 'b': 6, 'c': 2},
        {'a': 1, 'b': 5, 'c': 1},
        {'a': 2, 'b': 3, 'c': 4},
    ]
    sorted_by_b = [
        {'a': 2, 'b': 3, 'c': 4},
        {'a': 1, 'b': 5, 'c': 1},
        {'a': 1, 'b': 6, 'c': 2},
    ]
    sorted_by_ab = [
        {'a': 1, 'b': 5, 'c': 1},
        {'a': 1, 'b': 6, 'c': 2},
        {'a': 2, 'b': 3, 'c': 4},
    ]

    source_name = 'input'
    graph_b = sl.Graph.graph_from_iter(source_name).sort(['b'])
    sort_b_result = list(graph_b.run(input = lambda: iter(input_data)))
    assert sort_b_result == sorted_by_b

    graph_ab = sl.Graph.graph_from_iter(source_name).sort(['a', 'b'])
    sort_ab_result = list(graph_ab.run(input = lambda: iter(input_data)))
    assert sort_ab_result == sorted_by_ab


def test_reduce() -> None:
    input_data = [
        {'a': 1, 'b': 5, 'c': 2},
        {'a': 1, 'b': 6, 'c': 1},
        {'a': 2, 'b': 6, 'c': 1},
    ]
    count_data =  [{'a': 1, 'd': 2}, {'a': 2, 'd': 1}]

    source_name = 'input'
    graph = sl.Graph.graph_from_iter(source_name).sort(['a']).reduce(sl.Count('d'), ['a'])

    run_result = list(graph.run(input = lambda: iter(input_data)))
    assert run_result == count_data

def test_join() -> None:
    left_data = [
        {'doc_id': 1, 'text': 'first'},
        {'doc_id': 2, 'text': 'second'},
        {'doc_id': 3, 'text': 'third'},
    ]

    right_data = [
        {'doc_id': 2, 'meta': 'info_2'},
        {'doc_id': 1, 'meta': 'info_1'},
        {'doc_id': 4, 'meta': 'info_4'},
    ]

    expected_join_data = [
        {'doc_id': 1, 'text': 'first', 'meta': 'info_1'},
        {'doc_id': 2, 'text': 'second', 'meta': 'info_2'},
    ]

    source_left = 'left'
    graph_left = sl.Graph.graph_from_iter(source_left).sort(['doc_id'])
    source_right = 'right'
    graph_right = sl.Graph.graph_from_iter(source_right).sort(['doc_id'])

    joined_graph = graph_left.join(sl.InnerJoiner(), graph_right, ['doc_id'])
    run_result = list(joined_graph.run(left = lambda: iter(left_data), right = lambda: iter(right_data)))

    assert run_result == expected_join_data

def test_consecutive_graph_runs() -> None:
    input_data_1 = [
        {'doc_id': 2, 'num': 10},
        {'doc_id': 1, 'num': 20},
        {'doc_id': 3, 'num': 10},
        {'doc_id': 4, 'num': 20},
        {'doc_id': 5, 'num': 30},
    ]
    expected_result_1 = [
        {'num': 10, 'cnt': 2},
        {'num': 20, 'cnt': 2},
        {'num': 30, 'cnt': 1},
    ]

    input_data_2 = [
        {'doc_id': 6, 'num': 10},
        {'doc_id': 7, 'num': 40},
        {'doc_id': 8, 'num': 10},
        {'doc_id': 9, 'num': 40},
        {'doc_id': 10, 'num': 40},
    ]
    expected_result_2 = [
        {'num': 10, 'cnt': 2},
        {'num': 40, 'cnt': 3},
    ]

    source_name = 'input'
    graph = sl.Graph.graph_from_iter(source_name).sort(['num']).reduce(sl.Count('cnt'), ['num'])

    run_result_1 = list(graph.run(input=lambda: iter(input_data_1)))
    assert run_result_1 == expected_result_1

    run_result_2 = list(graph.run(input=lambda: iter(input_data_2)))
    assert run_result_2 == expected_result_2
