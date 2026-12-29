import streamlib as sl

def test_ops_Apply() -> None:
    input_data = [
        {'id': 1, 'x': -1},
        {'id': 2, 'x': 2},
        {'id': 3, 'x': 3}
        ]
    expected_data = [
        {'id': 1, 'x': -1, 'x^2': 1},
        {'id': 2, 'x': 2, 'x^2': 4},
        {'id': 3, 'x': 3, 'x^2': 9}
    ]

    source_name = 'input'
    graph = sl.Graph.graph_from_iter(source_name).map(sl.Apply(lambda row: row['x']**2, 'x^2'))
    run_result = list(graph.run(input = lambda: iter(input_data)))
    assert run_result == expected_data

def test_ops_Sum() -> None:
    input_data = [
        {'a': 1, 'b': 5, 'c': 2},
        {'a': 1, 'b': 6, 'c': 1},
        {'a': 2, 'b': 6, 'c': 1},
        {'a': 2, 'b': -6, 'c': 1},
        {'a': 3, 'b': -1, 'c': 3},
    ]
    sum_data =  [
        {'a': 1, 'sum': 11},
        {'a': 2, 'sum': 0},
        {'a': 3, 'sum': -1}
    ]

    source_name = 'input'
    graph = sl.Graph.graph_from_iter(source_name).reduce(sl.Sum('b', 'sum'), ['a'])
    run_result = list(graph.run(input = lambda: iter(input_data)))
    assert run_result == sum_data
