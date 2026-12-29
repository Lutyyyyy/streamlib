import json
from pathlib import Path

from click.testing import CliRunner

from examples.word_count import word_count


def test_word_count(tmp_path: Path) -> None:
    input_data = [
        {'doc_id': 1, 'text': 'The quick brown fox'},
        {'doc_id': 2, 'text': 'The lazy dog'},
        {'doc_id': 3, 'text': 'The fox, and the dog.'},
    ]

    expected_result = [
        {'text': 'and', 'count': 1},
        {'text': 'brown', 'count': 1},
        {'text': 'lazy', 'count': 1},
        {'text': 'quick', 'count': 1},
        {'text': 'dog', 'count': 2},
        {'text': 'fox', 'count': 2},
        {'text': 'the', 'count': 4},
    ]

    input_path = tmp_path / 'input.jsonl'
    output_path = tmp_path / 'output.jsonl'

    with open(input_path, 'w', encoding='utf-8') as f:
        for row in input_data:
            f.write(json.dumps(row) + '\n')

    runner = CliRunner()
    result = runner.invoke(
        word_count,
        [
            '--input', str(input_path),
            '--output', str(output_path),
        ],
    )

    assert result.exit_code == 0, result.output

    with open(output_path, encoding='utf-8') as f:
        run_result = [json.loads(line) for line in f]

    assert run_result == expected_result
