"""Turn a month of NYC yellow taxi trips into JSON Lines: python -m examples.prepare_taxi --help"""

import click
import polars as pl

KM_PER_MILE = 1.609344


@click.command()
@click.option('--input', 'source', type=click.Path(exists=True), required=True, help='Parquet file from the TLC site.')
@click.option('--output', type=click.Path(), required=True)
def prepare(source: str, output: str) -> None:
    """Keep hour, km, minutes and speed (km/h) of every plausible trip."""
    duration = pl.col('tpep_dropoff_datetime') - pl.col('tpep_pickup_datetime')
    trips = pl.scan_parquet(source).select(
        hour=pl.col('tpep_pickup_datetime').dt.hour(),
        km=pl.col('trip_distance') * KM_PER_MILE,
        minutes=duration.dt.total_seconds() / 60,
    ).with_columns(speed=pl.col('km') / pl.col('minutes') * 60)

    # The raw records contain negative durations and trips of 400,000 km.
    trips.filter(
        pl.col('km').is_between(0.5, 80),
        pl.col('minutes').is_between(1, 180),
        pl.col('speed').is_between(2, 120),
    ).sink_ndjson(output)


if __name__ == '__main__':
    prepare()
