"""Dates, automatic ranges and defaults on `Trend` and the sparklines."""

import re
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import pytest

import coeftable as ct
from coeftable.cards import Card, Event, Events, QuantileDotplot, Trend
from coeftable.errors import SpecError
from coeftable.format import DateAxis, Number
from coeftable.plots import (
    ResolvedBand,
    ResolvedRule,
    Tooltip,
    Trace,
    forest_bar,
    quantile_dotplot,
    sparkline_axis,
    sparkline_bar,
    sparkline_multi,
)
from coeftable.theme import DEFAULT

MONTHS = [date(2026, m, 1) for m in (1, 2, 3, 4)]
SECONDS = [(m - date(1970, 1, 1)).total_seconds() for m in MONTHS]
LAUNCH = date(2026, 2, 14)
LAUNCH_SECONDS = (LAUNCH - date(1970, 1, 1)).total_seconds()
Y, LO, HI = [1.0, 1.4, 1.2, 1.9], [0.8, 1.1, 1.0, 1.5], [1.2, 1.7, 1.4, 2.3]
NAT: Any = pd.NaT
TEXT: Any = "2026-01"
NUMPY_LAUNCH: Any = np.datetime64(LAUNCH)
DATE_RANGE: Any = (LAUNCH, 3.0)
BY_DATE = Tooltip(x_fmt=lambda s: datetime.fromtimestamp(s, UTC).strftime("%Y-%m-%d %H:%M:%S"))


def _html(region, width=256):
    return Card("Revenue", content=[region], width=width).as_raw_html()


def _plot(html):
    """Return the first <svg> in `html`: a card's or a table's plot, before its axis."""
    return re.findall(r"<svg.*?</svg>", html, re.DOTALL)[0]


def _rule(at, axis="x", affect_domain=True):
    return ResolvedRule(
        at=at,
        axis=axis,
        layer="overlay",
        affect_domain=affect_domain,
        color=None,
        opacity=1.0,
        width=1.0,
        dash="dashed",
    )


def _band(start, end):
    return ResolvedBand(
        start=start,
        end=end,
        axis="x",
        layer="underlay",
        affect_domain=True,
        color=None,
        opacity=0.12,
    )


def _trace(x, y=Y, lower=LO, upper=HI, color="#111111", show_ribbon=True, label=""):
    return Trace(x, y, lower, upper, color, show_ribbon, label)


@pytest.mark.parametrize("explicit", [True, False])
def test_trend_dates_draw_as_their_seconds(explicit):
    def html(x, at, *, temporal):
        return _html(
            Trend(
                x=x,
                y=Y,
                x_domain=(x[0], x[-1]) if explicit else None,
                annotations=Events([Event("launch", "#4C72B0", at=at)]).rules(),
                temporal=temporal,
                tooltip=Tooltip(),
            )
        )

    dated = html(MONTHS, LAUNCH, temporal=False)
    assert dated == html(SECONDS, LAUNCH_SECONDS, temporal=True)
    assert "#4C72B0" in dated
    # Numbers declared as times may stand beside dates.
    assert dated == html(SECONDS, LAUNCH, temporal=True)


def test_functions_dates_draw_as_their_seconds():
    assert sparkline_bar(MONTHS, Y, tooltip=Tooltip()) == sparkline_bar(
        SECONDS, Y, tooltip=BY_DATE
    )

    def multi(x, at, tooltip):
        traces = [_trace(x), _trace(x[1:], HI[1:], HI[1:], HI[1:], color="#222222")]
        marks = [_rule(at), _band(at, x[-1])]
        return sparkline_multi(traces, annotations=marks, tooltip=tooltip)

    dated = multi(MONTHS, LAUNCH, Tooltip())
    assert dated == multi(SECONDS, LAUNCH_SECONDS, BY_DATE)
    assert DEFAULT.axis in dated


@pytest.mark.parametrize("unit", ["ns", "D"])
def test_numpy_times_draw_as_dates(unit):
    def drawn(x, at):
        ends, marks = (x[0], x[-1]), [_rule(at), _band(at, x[-1])]
        event = Events([Event("launch", "#4C72B0", at=at)]).rules()
        return [
            sparkline_bar(x, Y, x_domain=ends, annotations=marks, tooltip=Tooltip()),
            sparkline_multi([_trace(x)], annotations=marks),
            sparkline_axis(x_domain=ends, fmt=DateAxis(), theme=DEFAULT),
            _html(Trend(x=x, y=Y, x_domain=ends, annotations=event, tooltip=Tooltip())),
        ]

    times: Any = np.array(MONTHS, f"datetime64[{unit}]")
    assert drawn(times, np.datetime64(LAUNCH, unit)) == drawn(MONTHS, LAUNCH)


def test_axis_accepts_dates():
    dated = sparkline_axis(x_domain=(MONTHS[0], MONTHS[-1]), fmt=DateAxis(), theme=DEFAULT)
    assert dated == sparkline_axis(
        x_domain=(SECONDS[0], SECONDS[-1]), fmt=DateAxis(), theme=DEFAULT, temporal=True
    )
    assert "Jan" in dated and "Apr" in dated


@pytest.mark.parametrize(
    ("ref", "color", "marker"),
    [
        (0.0, DEFAULT.favorable, None),
        (None, None, None),
        (0.0, DEFAULT.favorable, (6.0, "y")),
        (0.0, DEFAULT.favorable, (date(2026, 6, 1), "x")),
    ],
    ids=["ref", "no-ref", "y-marker", "x-marker"],
)
def test_ranges_match_the_table(ref, color, marker):
    frame = pl.DataFrame({"m": ["A"], "x": [MONTHS], "y": [Y], "lo": [LO], "hi": [HI]})
    table = ct.CoefTable(frame, rows="m").sparkline(
        "Trend",
        value="y",
        ci=("lo", "hi"),
        x="x",
        ref=ref,
        show_endpoint=False,
        tooltip=Tooltip(),
        annotations=() if marker is None else (ct.Rule(marker[0], axis=marker[1]),),
    )
    marks = () if marker is None else (_rule(*marker),)
    expected = _plot(table.as_raw_html())
    options: dict[str, Any] = {
        "ref": ref,
        "show_endpoint": False,
        "tooltip": Tooltip(),
        "annotations": marks,
    }
    assert sparkline_bar(MONTHS, Y, LO, HI, color=color, **options) == expected
    trend = Trend(x=MONTHS, y=Y, lower=LO, upper=HI, **options)
    # The card's padding and border leave its plot the table's 220 pixels.
    assert _plot(_html(trend, width=254)) == expected


def test_several_lines_match_the_table_with_hidden_ribbons():
    arms = {"a": Y, "b": [v + 1 for v in Y]}
    frame = pl.DataFrame(
        [
            {"m": "A", "arm": arm, "x": x, "y": y, "lo": y - 3, "hi": y + 3}
            for arm, ys in arms.items()
            for x, y in zip(MONTHS, ys, strict=True)
        ]
    )
    table = ct.CoefTable(pl.DataFrame({"m": ["A"]}), rows="m").sparkline(
        "Trend", data=frame, value="y", ci=("lo", "hi"), x="x", series="arm"
    )
    traces = [
        _trace(
            MONTHS,
            ys,
            [v - 3 for v in ys],
            [v + 3 for v in ys],
            color=DEFAULT.series_color(index),
            show_ribbon=False,
        )
        for index, ys in enumerate(arms.values())
    ]
    assert sparkline_multi(traces, ref=0.0, show_endpoint=False) == _plot(table.as_raw_html())


def test_ranges_cover_markers_unless_told_not_to():
    def drawn(affect_domain):
        return sparkline_bar(
            [0, 1], [1.0, 2.0], annotations=[_rule(6.0, "y", affect_domain)]
        ).count("<line")

    assert (drawn(True), drawn(False)) == (1, 0)
    assert sparkline_bar(MONTHS, Y, LO, HI, domain=(0, 3)) == sparkline_bar(
        SECONDS,
        Y,
        LO,
        HI,
        x_domain=(SECONDS[0], SECONDS[-1]),
        domain=(0, 3),
        ref=None,
        color=DEFAULT.neutral,
        fmt=Number(),
    )


def test_defaults():
    assert sparkline_bar([0, 1], [1.0, 2.0]) == sparkline_bar(
        [0, 1],
        [1.0, 2.0],
        [None] * 2,
        [None] * 2,
        x_domain=(0, 1),
        domain=(0.92, 2.08),
        ref=None,
        color=DEFAULT.neutral,
        fmt=Number(),
    )
    traces = [_trace([0, 1, 2, 3])]
    assert sparkline_multi(traces, ref=1.0) == sparkline_multi(
        traces, ref=1.0, ref_color=DEFAULT.muted
    )


def test_date_edges():
    start = datetime(2026, 1, 1, tzinfo=UTC)
    times = [start + timedelta(days=30 * i) for i in range(4)]
    gap = sparkline_bar([times[0], times[1], None, times[3]], Y, tooltip=Tooltip())
    assert "<polyline" in gap
    for missing in (NAT, pd.NA, float("nan"), np.datetime64("NaT", "ns")):
        x: list[Any] = [times[0], times[1], missing, times[3]]
        assert sparkline_bar(x, Y, tooltip=Tooltip()) == gap

    assert sparkline_bar(times, Y, annotations=[_rule(LAUNCH)]) == sparkline_bar(
        times, Y, annotations=[_rule(datetime(2026, 2, 14, tzinfo=UTC))]
    )
    assert "<polyline" in sparkline_bar([date(1950, 1, 1), date(1960, 1, 1)], [1.0, 2.0])


def test_replacing_values_fits_the_ranges_again():
    trend = Trend(x=MONTHS, y=Y)
    assert replace(trend, x=[0, 1, 2, 3]) == Trend(x=[0, 1, 2, 3], y=Y)
    y = [10.0, 20.0, 30.0, 40.0]
    assert _html(replace(trend, y=y)) == _html(Trend(x=MONTHS, y=y))


def _forest(**options):
    return forest_bar(
        1.0, 0.0, 2.0, domain=(0.0, 3.0), ref=0.0, color="#111111", theme=DEFAULT, **options
    )


def _dotplot(**options):
    return quantile_dotplot(
        samples=[1.0, 2.0], domain=(0.0, 3.0), ref=0.0, color="#111111", theme=DEFAULT, **options
    )


def _axis(low, high):
    return sparkline_axis(x_domain=(low, high), fmt=Number(), theme=DEFAULT)


@pytest.mark.parametrize(
    "draw",
    [
        lambda wrap: sparkline_bar([0, 1], [1.0, 2.0], annotations=wrap([_rule(0.5)])),
        lambda wrap: _forest(annotations=wrap([_rule(0.5)])),
        lambda wrap: _dotplot(annotations=wrap([_rule(0.5)])),
        lambda wrap: sparkline_bar(
            MONTHS, Y, wrap(LO), wrap(HI), x_domain=wrap([MONTHS[0], MONTHS[-1]])
        ),
        lambda wrap: sparkline_multi([_trace(wrap(MONTHS), wrap(Y), show_ribbon=False)]),
    ],
    ids=["line-marker", "forest-marker", "dot-marker", "bounds-and-range", "points"],
)
def test_iterators_draw_as_lists(draw):
    assert draw(iter) == draw(list)


def _numpy_forest(at):
    times: list[Any] = [np.datetime64(month, "ns") for month in MONTHS[:3]]
    low, mid, high = times
    options: Any = {"domain": (low, high), "ref": low, "annotations": [_rule(at)]}
    return forest_bar(mid, low, high, color="#111111", theme=DEFAULT, **options)


@pytest.mark.filterwarnings("ignore:The 'generic' unit:DeprecationWarning")
def test_numpy_time_forest_draws_numpy_time_markers():
    assert 'stroke-opacity="1.00"' in _numpy_forest(np.datetime64(MONTHS[1], "ns"))


AWARE = [datetime(2026, m, 1, tzinfo=UTC) for m in (1, 2, 3, 4)]
MIXED = [1.0, date(2026, 1, 1)]


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda: Trend(x=MIXED, y=Y[:2]), r"^Trend mixes dates and numbers.*x\[1\]"),
        (lambda: sparkline_bar(MIXED, Y[:2]), r"^sparkline_bar mixes dates and numbers"),
        (
            lambda: sparkline_multi([_trace(MONTHS), _trace(SECONDS)]),
            r"^sparkline_multi mixes dates and numbers: traces\[0\]\.x\[0\].*traces\[1\]\.x\[0\]",
        ),
        (
            lambda: Trend(x=MONTHS, y=Y, x_domain=(0, 1)),
            r"^Trend: x_domain\[0\] is a number, but x holds dates",
        ),
        (
            lambda: sparkline_bar(MONTHS, Y, annotations=[_rule(1.0)]),
            r"^sparkline_bar: annotations\[0\]\.at is a number, but x holds dates",
        ),
        (
            lambda: Trend(x=[0, 1], y=Y[:2], annotations=[_rule(LAUNCH)]),
            r"^Trend: annotations\[0\]\.at is a date, but x holds numbers",
        ),
        (
            lambda: sparkline_bar([0, 1], Y[:2], annotations=[_band(0, LAUNCH)]),
            r"^sparkline_bar: annotations\[0\]\.end is a date, but x holds numbers",
        ),
        (
            lambda: sparkline_bar(AWARE, Y, annotations=[_rule(datetime(2026, 2, 1))]),
            r"^sparkline_bar mixes times with and without a time zone.*annotations\[0\]\.at",
        ),
        (
            lambda: Trend(x=MONTHS, y=Y, annotations=[_rule(LAUNCH, "y")]),
            r"^Trend: annotations\[0\]\.at is a date, but the y-axis takes numbers",
        ),
        (
            lambda: sparkline_bar([0, 1], Y[:2], annotations=[_rule(LAUNCH, "y")]),
            r"^sparkline_bar: annotations\[0\]\.at is a date, but the y-axis takes numbers",
        ),
        (lambda: _forest(annotations=[_rule(LAUNCH)]), r"^forest_bar:.* x-axis takes numbers"),
        (
            lambda: _dotplot(annotations=[_rule(LAUNCH)]),
            r"^quantile_dotplot:.* x-axis takes numbers",
        ),
        (
            lambda: QuantileDotplot((0, 3), samples=[1.0, 2.0], annotations=[_rule(LAUNCH)]),
            r"^QuantileDotplot:.* x-axis takes numbers",
        ),
        (lambda: _axis(0.0, LAUNCH), r"^sparkline_axis mixes dates and numbers"),
        (lambda: _axis(MONTHS[1], MONTHS[0]), r"^sparkline_axis: x_domain must be ordered"),
        (
            lambda: Trend(x=MONTHS, y=Y, x_domain=(MONTHS[3], MONTHS[0])),
            r"^Trend: x_domain must be ordered",
        ),
        (lambda: _axis(MONTHS[0], NAT), r"^sparkline_axis: x_domain\[1\] is missing"),
        (lambda: sparkline_bar([0, 1], Y[:2], LO[:2]), r"^sparkline_bar:.*together"),
        (lambda: Trend(x=[MONTHS[0], NAT], y=Y[:2]), r"^Trend\.x\[1\] must be a finite number"),
        (
            lambda: Trend(x=[TEXT, *MONTHS[1:]], y=Y),
            r"^Trend\.x\[0\] must be a finite number or a date",
        ),
        (
            lambda: Event("launch", "#111111", at=NAT),
            r"^Event\.at must be a finite number or a date",
        ),
        (
            lambda: sparkline_bar(MONTHS, Y, domain=DATE_RANGE),
            r"^sparkline_bar: domain\[0\] is a date, but the y-axis takes numbers",
        ),
        (
            lambda: sparkline_multi([_trace(MONTHS)], ref=NUMPY_LAUNCH),
            r"^sparkline_multi: ref is a date, but the y-axis takes numbers",
        ),
        (
            lambda: _forest(annotations=[_rule(NUMPY_LAUNCH)]),
            r"^forest_bar:.* x-axis takes numbers",
        ),
        (
            lambda: _numpy_forest(LAUNCH),
            r"^forest_bar: annotations\[0\]\.at is a date, but the x-axis takes numpy times",
        ),
        (
            lambda: sparkline_bar(MONTHS[:3], Y),
            r"^sparkline_bar: x has 3 values and y has 4",
        ),
        (
            lambda: sparkline_multi([_trace(MONTHS), _trace(MONTHS, lower=LO[:2])]),
            r"^sparkline_multi: traces\[1\]\.x has 4 values and traces\[1\]\.lower has 2",
        ),
        (
            lambda: _html(
                Trend(
                    x=MONTHS, y=Y, x_domain=(MONTHS[0], MONTHS[1]), annotations=[_rule(MONTHS[2])]
                )
            ),
            r"^Trend annotation position datetime\.date\(2026, 3, 1\)",
        ),
    ],
)
def test_refused(call, message):
    with pytest.raises(SpecError, match=message):
        call()
