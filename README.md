# streamlib

Streaming data pipelines and one-pass statistics in pure Python, with no runtime dependencies.

A pipeline is a graph of map, reduce, sort and join steps. Rows flow through it one at a time, and sorting uses a
temporary file, so memory stays small: 3.3 million taxi trips are analysed within 43 MiB.

```python
import streamlib as sl

trips = [{'hour': 8, 'speed': 13.0}, {'hour': 17, 'speed': 11.0}, {'hour': 8, 'speed': 18.0}]

graph = sl.Graph.graph_from_iter('trips').sort(['hour']).reduce(sl.MeanVar('speed'), ['hour'])

print(list(graph.run(trips=lambda: iter(trips))))
# [{'hour': 8, 'count': 2, 'mean': 15.5, 'var': 12.5}, {'hour': 17, 'count': 1, 'mean': 11.0, 'var': None}]
```

## Examples

**Taxi trips.** Average speed and a regression of duration on distance for every hour, New York, January 2025:

| Hour | Speed, km/h | Minutes per extra km |
|---|---|---|
| 5:00 | 30.87 ± 0.20 | 1.164 ± 0.011 |
| 17:00 | 15.91 ± 0.03 | 1.638 ± 0.004 |

The 95% intervals assume independent trips; shared traffic makes the real uncertainty larger.

**Seasons without dates.** EM splits hourly temperatures into two normal distributions without seeing the date:

![Average probability of the warm group by month in Minneapolis and San Francisco](docs/seasons.png)

**Do 95% intervals contain the true mean?** Share of 5,000 simulated datasets:

| Data | Rows | Normal interval | Bootstrap |
|---|---|---|---|
| Normal | 100 | 94.6% | 93.5% |
| Exponential | 10 | 86.2% | 86.7% |
| Exponential | 100 | 94.1% | 93.6% |

To run them, download a yellow taxi file from the
[NYC TLC](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page) and `temperature.csv` from
[Historical Hourly Weather Data](https://www.kaggle.com/datasets/selfishgene/historical-hourly-weather-data)
(David Beniaguev, Open Database License, collected from [OpenWeather](https://openweathermap.org/)):

```bash
pip install -e ".[examples]"
python -m examples.prepare_taxi --input yellow_tripdata_2025-01.parquet --output trips.jsonl
python -m examples.run_statistics speed --input trips.jsonl      # or: duration
python -m examples.run_statistics seasons --input temperature.csv
python -m examples.run_statistics coverage --datasets 5000
```

## Operations

- **Statistics:** `MeanVar`, `LinearRegression`, `EMStep` (tested against scikit-learn), `PoissonBootstrap`
- **Other reducers:** `Count`, `Sum`, `TopN`, `FirstReducer`, `TermFrequency`
- **Mappers:** `Apply`, `Filter`, `Project`, `Product`, `Split`, `LowerCase`, `FilterPunctuation`, `DummyMapper`
- **Joins:** `InnerJoiner`, `LeftJoiner`, `RightJoiner`, `OuterJoiner`

`reduce` and `join` need input sorted by their keys. Parameters are described in the docstrings.

## Sorting compared with Polars

Sorting a JSON Lines file by a text column, including reading and writing (Apple M4, peak memory of the process):

| Rows | streamlib | Polars |
|---|---|---|
| 300,000 | 1.7 s, 33 MiB | 0.3 s, 150 MiB |
| 3,000,000 | 18.6 s, 34 MiB | 0.9 s, 418 MiB |

Polars is much faster; streamlib's memory stays almost flat. Polars ran without a memory limit.

## Development

```bash
uv sync
uv run pytest
```

## Credits

The project grew out of a university assignment. The initial interface and most of the tests in `tests/correctness` and
`tests/memory` are based on material written by the teaching staff. Released under the [MIT License](LICENSE).
