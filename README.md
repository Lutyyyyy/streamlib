# streamlib

A small Python library for processing data that does not fit in memory and computing statistics on it in one pass.
It has no runtime dependencies.

The interface is lazy, like a Polars `LazyFrame`: you chain operations into a graph, and nothing is computed until you
call `run()`. Unlike Polars, streamlib works row by row in plain Python. It is much slower, but rows are streamed and
sorting uses a temporary file, so memory use stays small.

## Example

How long does a taxi trip take in New York? This fits `minutes = intercept + slope * km` separately for every hour of
the day, on 3.3 million trips from January 2025:

```python
import json
import streamlib as sl

graph = (
    sl.Graph.graph_from_file('trips.jsonl', json.loads)
    .sort(['hour'])
    .reduce(sl.LinearRegression('km', 'minutes'), ['hour'])
)

for row in graph.run():
    hour, slope, intercept = row['hour'], row['slope'], row['intercept']
    print(f'{hour:>2}:00  {slope:.2f} min per km + {intercept:.1f} min')
```

```
 5:00  1.16 min per km + 5.2 min
...
12:00  1.37 min per km + 8.5 min
...
17:00  1.64 min per km + 7.8 min
```

The run needs about 40 MiB of memory. To get `trips.jsonl`, download a yellow taxi file from the
[NYC TLC](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page) and convert it:

```bash
pip install -e ".[examples]"
python -m examples.prepare_taxi \
    --input yellow_tripdata_2025-01.parquet \
    --output trips.jsonl
```

More examples: `python -m examples.run_statistics --help`.

## Operations

- **Statistics:** `MeanVar`, `LinearRegression`, `EMStep` (Gaussian mixtures), `PoissonBootstrap`
- **Other reducers:** `Count`, `Sum`, `TopN`, `FirstReducer`, `TermFrequency`
- **Mappers:** `Apply`, `Filter`, `Project`, `Product`, `Split`, `LowerCase`, `FilterPunctuation`, `DummyMapper`
- **Joins:** `InnerJoiner`, `LeftJoiner`, `RightJoiner`, `OuterJoiner`

`reduce` and `join` need input sorted by their keys. Parameters are described in the docstrings.

The tests compare EM with scikit-learn and check by simulation how often the 95% intervals contain the true mean.

## Sorting compared with Polars

Sorting a JSON Lines file by a text column, including reading and writing (Apple M4, peak memory of the process):

| Rows | streamlib | Polars |
|---|---|---|
| 300,000 | 1.7 s, 33 MiB | 0.3 s, 150 MiB |
| 3,000,000 | 18.6 s, 34 MiB | 0.9 s, 418 MiB |

Polars ran with default settings and no memory limit.

## Development

```bash
uv sync
uv run pytest
```

## Credits

The project grew out of a university assignment. The initial interface and most of the tests in `tests/correctness` and
`tests/memory` are based on material written by the teaching staff. Released under the [MIT License](LICENSE).
