from examples.word_count import word_count_graph


def test_word_count() -> None:
    graph = word_count_graph('docs', text_column='text', count_column='count')

    docs = [
        {'doc_id': 1, 'text': 'hello, my little WORLD'},
        {'doc_id': 2, 'text': 'Hello, my little little hell'}
    ]

    expected = [
        {'count': 1, 'text': 'hell'},
        {'count': 1, 'text': 'world'},
        {'count': 2, 'text': 'hello'},
        {'count': 2, 'text': 'my'},
        {'count': 3, 'text': 'little'}
    ]

    result = graph.run(docs=lambda: iter(docs))

    assert list(result) == expected


def test_word_count_multiple_call() -> None:
    graph = word_count_graph('text', text_column='text', count_column='count')

    docs1 = [
        {'doc_id': 1, 'text': 'hello, my little WORLD'},
    ]

    expected1 = [
        {'count': 1, 'text': 'hello'},
        {'count': 1, 'text': 'little'},
        {'count': 1, 'text': 'my'},
        {'count': 1, 'text': 'world'}
    ]

    result1 = graph.run(text=lambda: iter(docs1))

    assert list(result1) == expected1

    docs2 = [
        {'doc_id': 1, 'text': 'hello, my little WORLD'},
        {'doc_id': 2, 'text': 'Hello, my little little hell'}
    ]

    expected2 = [
        {'count': 1, 'text': 'hell'},
        {'count': 1, 'text': 'world'},
        {'count': 2, 'text': 'hello'},
        {'count': 2, 'text': 'my'},
        {'count': 3, 'text': 'little'}
    ]

    result2 = graph.run(text=lambda: iter(docs2))

    assert list(result2) == expected2
