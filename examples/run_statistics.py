"""CLI for the statistical examples: python -m examples.run_statistics --help"""

import csv
import typing as tp

import click

from examples.statistical_graphs import (
    coverage,
    fit_two_groups,
    mean_interval_graph,
    regression_graph,
    upper_group_graph,
)
from examples.word_count import read_rows
import streamlib as sl

existing_file = click.Path(exists=True)


def read_temperatures(path: str, city: str) -> list[sl.TRow]:
    """Month and temperature (Celsius) of every hour in one city; the file has one column per city, in Kelvin."""
    with open(path, newline='') as source:
        table = csv.DictReader(source)
        if city not in (table.fieldnames or []):
            raise click.BadParameter(f'no column {city!r} in {path}', param_hint='--city')
        return [{'month': int(row['datetime'][5:7]), 'celsius': float(row[city]) - 273.15}
                for row in table if row[city]]


def show(value: float | None, digits: int) -> str:
    return 'n/a' if value is None else f'{value:.{digits}f}'


@click.group()
def cli() -> None:
    """Statistics computed with streamlib graphs."""


@cli.command('speed')
@click.option('--input', 'trips', type=existing_file, required=True, help='Output of examples.prepare_taxi.')
def speed(trips: str) -> None:
    """Average taxi speed by hour with 95% intervals."""
    click.echo('hour     trips    km/h')
    for row in mean_interval_graph('trips', 'speed', ['hour']).run(trips=read_rows(trips)):
        click.echo(f"{row['hour']:>4} {row['count']:>9} {row['mean']:>7.2f} ± {show(row['half_width'], 2)}")


@cli.command('duration')
@click.option('--input', 'trips', type=existing_file, required=True, help='Output of examples.prepare_taxi.')
def duration(trips: str) -> None:
    """Regression of trip duration on distance by hour."""
    click.echo('hour  minutes per km  fixed minutes')
    for row in regression_graph('trips', 'km', 'minutes', ['hour']).run(trips=read_rows(trips)):
        error = None if row['slope_se'] is None else 1.96 * row['slope_se']
        click.echo(f"{row['hour']:>4} {show(row['slope'], 3):>7} ± {show(error, 3)} {show(row['intercept'], 1):>14}")


@cli.command('seasons')
@click.option('--input', 'path', type=existing_file, required=True, help='temperature.csv from Kaggle.')
@click.option('--city', 'cities', multiple=True, default=['Minneapolis', 'San Francisco'], show_default=True)
@click.option('--chart', type=click.Path(), help='Also save a chart of the monthly averages.')
def seasons(path: str, cities: tp.Sequence[str], chart: str | None) -> None:
    """Split temperatures into two groups with EM and compare the groups with the months."""
    warm_by_city = {}
    for city in cities:
        rows = read_temperatures(path, city)
        params = fit_two_groups(lambda: iter(rows), 'celsius')
        by_month = upper_group_graph('rows', 'celsius', params, ['month']).run(rows=lambda: iter(rows))
        warm = [row['mean'] for row in by_month]
        warm_by_city[city] = warm
        click.echo(city)
        for weight, mean, var in params:
            click.echo(f'  {weight:.0%} of hours: mean {mean:.1f} °C, standard deviation {var ** 0.5:.1f}')
        click.echo('  warm group by month: ' + ' '.join(f'{share:.0%}' for share in warm))
    if chart:
        save_chart(warm_by_city, chart)


def save_chart(warm_by_city: dict[str, list[float]], path: str) -> None:
    from matplotlib.figure import Figure

    figure = Figure(figsize=(7, 3.6), layout='constrained')
    axes = figure.subplots()
    months = range(1, 13)
    axes.set_prop_cycle(color=['#257de0', '#f47230', '#00b894', '#f2a600'])
    for city, warm in warm_by_city.items():
        axes.plot(months, warm, linewidth=2, clip_on=False)
        axes.annotate(city, (12, warm[-1]), xytext=(6, 0), textcoords='offset points', va='center', color='#191919')
    axes.set_title('Average probability of the warm group', loc='left', color='#191919')
    axes.set_xticks(months, ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'])
    axes.set_ylim(0, 1)
    axes.yaxis.set_major_formatter('{x:.0%}')
    axes.grid(axis='y', color='#e5e5e5', linewidth=1)
    axes.set_axisbelow(True)
    axes.tick_params(length=0, colors='#666666')
    axes.spines[:].set_visible(False)
    figure.savefig(path, dpi=200)


@cli.command('coverage')
@click.option('--datasets', type=click.IntRange(min=1), default=1000, show_default=True)
def coverage_table(datasets: int) -> None:
    """How often 95% intervals contain the true mean, on simulated data."""
    click.echo('data         rows  normal  bootstrap')
    for name, draw, true_mean in [
        ('normal', lambda generator: generator.gauss(5, 2), 5),
        ('exponential', lambda generator: generator.expovariate(1), 1),
    ]:
        for size in (10, 30, 100, 300):
            share = coverage(draw, true_mean, size, datasets)
            click.echo(f"{name:<11} {size:>5} {share['normal']:>7.1%} {share['bootstrap']:>10.1%}")


if __name__ == '__main__':
    cli()
