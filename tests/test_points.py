"""Dates, dataframes, automatic ranges and defaults on `Trend` and the sparklines."""

import re
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pytest

import coeftable as ct
from coeftable.cards import Card, Event, Events, QuantileDotplot, Trend
from coeftable.errors import ColumnNotFoundError, SpecError
from coeftable.format import DateAxis, Number
from coeftable.plots import (
    ResolvedBand,
    ResolvedRule,
    Tooltip,
    TooltipField,
    TooltipValues,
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
NONE: Any = None
TEXT: Any = "2026-01"
YEAR: Any = 2026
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


def _inside(svg):
    """Return what one <svg> holds."""
    return re.fullmatch(r"<svg[^>]*>(.*)</svg>", svg, re.DOTALL)[1]  # ty: ignore[not-subscriptable]


def _size(svg):
    """Return the top and height of the canvas, and the tooltip data."""
    top, height = re.findall(r'viewBox="0 (\S+) \S+ (\S+)"', svg)[0]
    return int(top), int(height), re.findall(r'data-ct-tooltip="([^"]*)"', svg)


def _legend(svg):
    """Return the name and colour of each legend entry, and the number of rows."""
    entries = re.findall(r'<rect [^>]*fill="([^"]*)"/><text [^>]*y="([^"]*)"[^>]*>([^<]*)<', svg)
    return [(name, color) for color, _, name in entries], len({y for _, y, _ in entries})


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
    assert sparkline_bar([0, 1], [1.0, 2.0], annotations=NONE) == sparkline_bar([0, 1], [1.0, 2.0])
    assert _forest(annotations=NONE) == _forest()
    assert _dotplot(annotations=NONE) == _dotplot()
    points: dict[str, Any] = {"x": [0, 1], "y": [1.0, 2.0], "show_y_axis": True}
    assert _html(Trend(**points)) == _html(Trend(**points, x_domain=(0, 1), domain=(0.92, 2.08)))


def test_default_colors_come_from_the_theme():
    theme = replace(DEFAULT, neutral="#010101", muted="#020202", series_palette=("#030303",))
    assert 'stroke="#010101"' in sparkline_bar([0, 1], [1.0, 2.0], theme=theme)
    lines = _multi(ref=1.0, theme=theme)
    assert 'stroke="#020202"' in lines and 'stroke="#030303"' in lines


def test_decimal_ranges_ref_and_markers_draw_as_floats():
    def drawn(number):
        given: dict[str, Any] = {
            "x_domain": (number(0), number(4)),
            "domain": (number("0.5"), number(3)),
            "ref": number(1),
            "annotations": [_rule(number(2)), _rule(number("1.5"), axis="y")],
        }
        return [
            sparkline_bar([0, 1, 2, 3], Y, **given),
            sparkline_multi([_trace([0, 1, 2, 3])], **given),
            _html(Trend(x=[0, 1, 2, 3], y=Y, **given)),
            sparkline_axis(
                x_domain=given["x_domain"],
                y_axis_domain=given["domain"],
                y_axis_fmt=Number(),
                fmt=Number(),
                theme=DEFAULT,
            ),
        ]

    assert drawn(Decimal) == drawn(float)


def test_own_tooltip_dates_are_kept():
    tooltip = Tooltip(x_fmt=lambda seconds: "own text")
    for html in (
        sparkline_bar(MONTHS, Y, tooltip=tooltip),
        _html(Trend(x=MONTHS, y=Y, tooltip=tooltip)),
    ):
        assert html.count("own text") == len(MONTHS)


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
    hours = [datetime(2026, 1, 1, hour) for hour in (0, 1, 6, 12)]
    numpy_hours: Any = np.array(hours, "datetime64[h]")
    assert sparkline_bar(numpy_hours, Y) == sparkline_bar(hours, Y)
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
            lambda: sparkline_bar([0, 1], Y[:2], annotations=[_rule(NUMPY_LAUNCH, "y")]),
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
        (
            lambda: sparkline_bar(MONTHS, Y, axis_fmt=DateAxis()),
            r"^sparkline_bar: axis_fmt .*show_axis=True",
        ),
        (lambda: _multi(axis_fmt=DateAxis()), r"^sparkline_multi: axis_fmt .*show_axis=True"),
        (
            lambda: sparkline_bar(MONTHS, Y, show_axis=True, axis_fmt=TEXT),
            r"^sparkline_bar: axis_fmt must be callable",
        ),
        (
            lambda: _multi(show_axis=True, show_y_axis=True, width=60),
            r"^sparkline_multi horizontal projection span .*increase width",
        ),
        (
            lambda: sparkline_multi([_trace(MONTHS), _trace(MONTHS, label=YEAR)], show_axis=True),
            r"^sparkline_multi: traces\[1\]\.label must be a str, got int",
        ),
    ],
)
def test_refused(call, message):
    with pytest.raises(SpecError, match=message):
        call()


FRAMES = pytest.mark.parametrize(
    "frame", [pl.DataFrame, pd.DataFrame, pa.table], ids=["polars", "pandas", "pyarrow"]
)
ORDERS = Tooltip(fields=[TooltipField("orders", label="Orders")])
ORDER_VALUES = TooltipValues("Orders", [10, 20, 30, 40])
ROWS: dict[str, list[Any]] = {
    "month": MONTHS,
    "revenue": Y,
    "lo": LO,
    "hi": HI,
    "orders": [10, 20, 30, 40],
}
SHUFFLED = {name: [values[i] for i in (2, 0, 3, 1)] for name, values in ROWS.items()}
RATES = {"variant": [v + 1 for v in Y], "control": Y}
ARMS = [
    {"m": "A", "month": month, "arm": arm, "rate": rate, "lo": rate - 0.3, "hi": rate + 0.3}
    for i in (2, 0, 3, 1)
    for arm, rates in RATES.items()
    for month, rate in [(MONTHS[i], rates[i])]
]


def _trend(columns=None, **options):
    """Return a `Trend` of a dataframe of `ROWS`, with some columns or arguments replaced."""
    data = pl.DataFrame(ROWS | (columns or {}))
    given: dict[str, Any] = {"data": data, "x": "month", "y": "revenue", **options}
    return Trend(**given)


def _bar(columns):
    """Return the line and ribbon of a dataframe of `columns`."""
    data = pl.DataFrame(columns)
    return sparkline_bar(data=data, x="month", y="revenue", lower="lo", upper="hi")


def _multi(rows=ARMS, **options):
    """Return the lines of a dataframe of `rows`, with some arguments replaced."""
    data = pl.DataFrame(rows)
    given: dict[str, Any] = {"data": data, "x": "month", "y": "rate", "series": "arm", **options}
    return sparkline_multi(**given)


def _arm(arm, index, *, bounds=False, color=None):
    """Return the `Trace` that `_multi` should draw for one arm."""
    rates = RATES[arm]
    return _trace(
        MONTHS,
        rates,
        [v - 0.3 for v in rates] if bounds else [None] * 4,
        [v + 0.3 for v in rates] if bounds else [None] * 4,
        color=color or DEFAULT.series_color(index),
        show_ribbon=bounds,
        label=arm,
    )


@FRAMES
def test_trend_from_frame(frame):
    trend = Trend(
        data=frame(SHUFFLED), x="month", y="revenue", lower="lo", upper="hi", tooltip=ORDERS
    )
    by_hand = Trend(
        x=MONTHS, y=Y, lower=LO, upper=HI, tooltip=Tooltip(), tooltip_values=[ORDER_VALUES]
    )
    assert _html(trend) == _html(by_hand)


def test_given_ranges_win_over_the_dataframe():
    given: dict[str, Any] = {"x_domain": (MONTHS[0], date(2026, 6, 1)), "domain": (0.0, 5.0)}
    assert _html(_trend(**given)) == _html(Trend(x=MONTHS, y=Y, **given))
    data = pl.DataFrame(ROWS)
    assert sparkline_bar(data=data, x="month", y="revenue", **given) == sparkline_bar(
        MONTHS, Y, **given
    )
    assert _multi(**given) == sparkline_multi([_arm("control", 0), _arm("variant", 1)], **given)


def test_bar_from_frame():
    revenue = [Decimal(str(value)) for value in SHUFFLED["revenue"]]
    drawn = sparkline_bar(
        data=pl.DataFrame(SHUFFLED | {"revenue": revenue}),
        x="month",
        y="revenue",
        lower="lo",
        upper="hi",
        tooltip=ORDERS,
    )
    assert drawn == sparkline_bar(
        MONTHS, Y, LO, HI, tooltip=Tooltip(), tooltip_values=[ORDER_VALUES]
    )


def test_multi_from_frame():
    drawn = _multi(lower="lo", upper="hi", tooltip=Tooltip(fields=[TooltipField("rate")]))
    assert drawn == sparkline_multi(
        [_arm("control", 0, bounds=True), _arm("variant", 1, bounds=True)],
        tooltip=Tooltip(),
        tooltip_values=[[TooltipValues("rate", RATES[arm])] for arm in ("control", "variant")],
    )
    assert _multi(series_colors={"variant": "#112233"}) == sparkline_multi(
        [_arm("control", 0), _arm("variant", 1, color="#112233")]
    )


@pytest.mark.parametrize("bounds", [False, True])
def test_multi_matches_the_table(bounds):
    table = ct.CoefTable(pl.DataFrame({"m": ["A"]}), rows="m").sparkline(
        "Trend",
        data=pl.DataFrame(ARMS),
        value="rate",
        x="month",
        series="arm",
        ci=("lo", "hi") if bounds else None,
        show_ribbon=True if bounds else None,
        ref=None,
        show_endpoint=False,
    )
    named = {"lower": "lo", "upper": "hi"} if bounds else {}
    assert _multi(show_endpoint=False, **named) == _plot(table.as_raw_html())


@pytest.mark.parametrize(
    ("x", "options", "by_hand"),
    [
        (MONTHS, {}, {}),
        ([0, 1, 2, 3], {}, {"x_domain": (0, 3)}),
        (MONTHS, {}, {"fmt": Number(compact=True)}),
        (
            MONTHS,
            {"show_y_axis": True, "domain": (0.5, 2.5), "fmt": Number(decimals=4)},
            {"y_axis_domain": (0.5, 2.5), "y_axis_fmt": Number(decimals=4)},
        ),
        (MONTHS, {"show_endpoint": False}, {"show_endpoint": False}),
        (
            MONTHS,
            {"annotations": [_rule(date(2026, 6, 1))]},
            {"x_domain": (MONTHS[0], date(2026, 6, 1))},
        ),
        (MONTHS, {"domain": (1.1, 1.5)}, {}),
    ],
    ids=["dates", "numbers", "axis-fmt", "y-axis", "no-endpoint", "marker", "clipped"],
)
def test_own_axis_matches_the_separate_one(x, options, by_hand):
    size: dict[str, Any] = {"width": 300, "inset": 5, "endpoint_width": 60}
    axis = sparkline_axis(
        **{
            "x_domain": (MONTHS[0], MONTHS[-1]),
            "fmt": DateAxis() if x is MONTHS else Number(),
            "theme": DEFAULT,
        }
        | size
        | by_hand
    )
    given: dict[str, Any] = size | {"height": 40, "tooltip": Tooltip()} | options

    def bar(**axis_options):
        return sparkline_bar(x, Y, LO, HI, **given, **axis_options)

    def multi(**axis_options):
        return sparkline_multi([_trace(x), _trace(x, HI)], **given, **axis_options)

    for draw in (bar, multi):
        plot, drawn = draw(), draw(show_axis=True, axis_fmt=by_hand.get("fmt"))
        assert drawn.endswith(f'<g transform="translate(0, 40.00)">{_inside(axis)}</g></svg>')
        assert _inside(plot) in drawn
        # Unnamed lines have no legend, so the canvas only grows downwards.
        assert _size(drawn) == (0, 40 + _size(axis)[1], _size(plot)[2])


def test_clipped_lines_stay_in_the_plot_without_an_id():
    options: dict[str, Any] = {"domain": (1.1, 1.5), "height": 60}
    frame = (
        '<svg width="220" height="60" style="width:220px;height:60px;overflow:hidden">'
        f"{_inside(_multi(**options))}</svg>"
    )
    assert frame in _multi(show_axis=True, **options)


COLORS = [DEFAULT.series_color(index) for index in range(3)]
LONG_NAMES = ["One-page checkout", "Two-page checkout", "Checkout with a saved card", "Old"]


def _named(*names, y=Y):
    """Return one line per name."""
    colors = ("#111111", "#222222", "#333333", "#444444")
    return [
        _trace(MONTHS, y, color=color, label=name)
        for name, color in zip(names, colors, strict=False)
    ]


@pytest.mark.parametrize(
    ("draw", "names", "colors", "rows"),
    [
        (_multi, ["control", "variant"], COLORS[:2], 1),
        (
            lambda **axis: _multi(series_colors={"variant": "#112233"}, **axis),
            ["control", "variant"],
            [COLORS[0], "#112233"],
            1,
        ),
        (
            lambda **axis: _multi(
                [*ARMS, *({**row, "arm": "empty", "rate": None} for row in ARMS[::2])], **axis
            ),
            ["control", "variant"],
            [COLORS[0], COLORS[2]],
            1,
        ),
        (
            lambda **axis: sparkline_multi(_named(*LONG_NAMES), **axis),
            LONG_NAMES,
            ["#111111", "#222222", "#333333", "#444444"],
            3,
        ),
        (
            lambda **axis: sparkline_multi(_named("B" * 80, "A&B"), **axis),
            ["B" * 36 + "\u2026", "A&amp;B"],
            ["#111111", "#222222"],
            2,
        ),
        (
            lambda **axis: sparkline_multi(_named("測" * 40, "結帳" * 6, "🚀" * 12), **axis),
            ["測" * 18 + "\u2026", "結帳" * 6, "🚀" * 12],
            ["#111111", "#222222", "#333333"],
            3,
        ),
        (lambda **axis: sparkline_multi(_named("", "b"), **axis), ["b"], ["#222222"], 1),
        (lambda **axis: sparkline_multi(_named("a"), **axis), [], [], 0),
        (
            lambda **axis: sparkline_multi(
                [*_named("a"), _trace(MONTHS, [None] * 4, label="b")], **axis
            ),
            [],
            [],
            0,
        ),
    ],
    ids=[
        "frame",
        "colors",
        "missing",
        "wraps",
        "too-wide",
        "wide-letters",
        "unnamed",
        "one",
        "one-drawn",
    ],
)
def test_own_legend(draw, names, colors, rows):
    axis = sparkline_axis(x_domain=(MONTHS[0], MONTHS[-1]), fmt=DateAxis(), theme=DEFAULT)
    for tooltip in (None, Tooltip()):
        plot, drawn = draw(tooltip=tooltip), draw(tooltip=tooltip, show_axis=True)
        assert _legend(drawn) == (list(zip(names, colors, strict=True)), rows)
        assert _inside(plot) in drawn
        top, height, _ = _size(drawn)
        assert (top < 0) == bool(rows)
        assert height == -top + 30 + _size(axis)[1]


def test_nothing_to_draw_has_no_axis_or_legend():
    empty = _named("a", "b", y=[None] * 4)
    for tooltip in (None, Tooltip()):
        assert sparkline_multi(empty, show_axis=True, tooltip=tooltip) == sparkline_multi(
            empty, tooltip=tooltip
        )
    assert sparkline_bar([], [], show_axis=True) == sparkline_bar([], [])


def test_frame_edges():
    # 01:30 before and after the clocks go back in New York.
    utc = [datetime(2026, 11, 1, hour, 30, tzinfo=UTC) for hour in (5, 6)]
    clocks = pl.DataFrame({"at": utc[::-1], "y": [2.0, 1.0]}).with_columns(
        pl.col("at").dt.convert_time_zone("America/New_York")
    )
    assert sparkline_bar(data=clocks, x="at", y="y") == sparkline_bar(utc, [1.0, 2.0])

    one = pl.DataFrame({"x": [MONTHS[0]], "y": [1.0]})
    assert ">1.00</text>" in sparkline_bar(data=one, x="x", y="y")

    flags = [{**row, "arm": row["arm"] == "variant"} for row in ARMS]
    assert _multi(flags, series_colors={True: "#112233"}, tooltip=Tooltip()) == sparkline_multi(
        [
            _arm("control", 0)._replace(label="False"),
            _arm("variant", 1, color="#112233")._replace(label="True"),
        ],
        tooltip=Tooltip(),
    )

    bare = [row | ({"lo": None, "hi": None} if row["arm"] == "variant" else {}) for row in ARMS]
    assert _multi(bare, lower="lo", upper="hi") == sparkline_multi(
        [_arm("control", 0, bounds=True), _arm("variant", 1)]
    )

    short = [row for row in ARMS if (row["arm"], row["month"]) != ("control", MONTHS[1])]
    control = _trace([MONTHS[0], *MONTHS[2:]], [Y[0], *Y[2:]], [None] * 3, [None] * 3)
    assert _multi(short) == sparkline_multi(
        [control._replace(color=DEFAULT.series_color(0)), _arm("variant", 1)]
    )

    touching = {"lo": [Y[0], *LO[1:]], "hi": [Y[0], *HI[1:]]}
    assert _bar(ROWS | touching) == sparkline_bar(MONTHS, Y, touching["lo"], touching["hi"])

    gap = [Y[0], None, *Y[2:]]
    assert _html(_trend({"revenue": gap})) == _html(Trend(x=MONTHS, y=gap))


def test_trend_copies():
    trend = _trend(SHUFFLED, tooltip=ORDERS)
    assert trend == Trend(x=MONTHS, y=Y, tooltip=Tooltip(), tooltip_values=[ORDER_VALUES])
    assert trend.data is None
    assert 'height="40"' in _html(replace(trend, height=40))
    y = [10.0, 20.0, 30.0, 40.0]
    assert _html(replace(trend, y=y, tooltip=None, tooltip_values=())) == _html(
        Trend(x=MONTHS, y=y)
    )

    other = pl.DataFrame(ROWS | {"revenue": y, "orders": [1, 2, 3, 4]})
    named: dict[str, Any] = {"data": other, "x": "month", "y": "revenue", "tooltip": ORDERS}
    assert replace(trend, **named, tooltip_values=()) == Trend(**named)
    with pytest.raises(SpecError, match="tooltip_values"):
        replace(trend, **named)
    with pytest.raises(SpecError, match="column name"):
        replace(trend, data=other)


TWO_METRICS = {name: values * 2 for name, values in ROWS.items()}
REPEATED_ARM = [*ARMS, next(row for row in ARMS if row["arm"] == "control")]


@pytest.mark.parametrize(
    ("call", "error", "message"),
    [
        (
            lambda: _trend(data=pl.DataFrame(TWO_METRICS)),
            SpecError,
            "^Trend: column 'month' repeats 2026-01-01;",
        ),
        (
            lambda: _trend(data=pd.DataFrame(TWO_METRICS | {"month": pd.to_datetime(MONTHS * 2)})),
            SpecError,
            "^Trend: column 'month' repeats 2026-01-01;",
        ),
        (
            lambda: _multi(REPEATED_ARM),
            SpecError,
            "^sparkline_multi: column 'month' repeats 2026-03-01 .*'control'",
        ),
        (
            lambda: _trend({"month": [MONTHS[0], None, *MONTHS[2:]]}),
            SpecError,
            "^Trend: column 'month' .* row 1",
        ),
        (
            lambda: _multi([ARMS[0], ARMS[1] | {"arm": None}]),
            SpecError,
            "^sparkline_multi: column 'arm' .* row 1",
        ),
        (
            lambda: _multi(
                data=pd.DataFrame({"month": MONTHS, "rate": Y, "arm": ["a", 1, "b", 2]})
            ),
            SpecError,
            "^sparkline_multi: column 'arm' ",
        ),
        # Digits, which `float` would read as numbers.
        (
            lambda: _trend({"month": ["202601", "202602", "202603", "202604"]}),
            SpecError,
            "^Trend: column 'month' .*date",
        ),
        (
            lambda: _trend({"month": [True, False, True, False]}),
            SpecError,
            "^Trend: column 'month' .*date",
        ),
        (
            lambda: _trend(
                data=pd.DataFrame(ROWS | {"month": pd.period_range("2026-01", periods=4)})
            ),
            SpecError,
            "^Trend: column 'month' .*date",
        ),
        (
            lambda: _trend(data=pd.DataFrame(ROWS | {"month": [MONTHS[0], 1.0, 2.0, 3.0]})),
            SpecError,
            "^Trend: column 'month' .*row 1.*date",
        ),
        (
            lambda: _trend({"month": [0.0, 1.0, float("inf"), 3.0]}),
            SpecError,
            "^Trend: column 'month' .*row 2.*date",
        ),
        (
            lambda: _trend({"revenue": ["a", "b", "c", "d"]}),
            SpecError,
            "^Trend: column 'revenue' must be numeric",
        ),
        # The rows are shuffled, so the caller's row is not the sorted position.
        (
            lambda: _trend(SHUFFLED | {"revenue": [float("inf"), 1.0, 2.0, 3.0]}),
            SpecError,
            "^Trend: column 'revenue' must be finite or missing, but row 0 holds inf",
        ),
        (
            lambda: _trend(
                SHUFFLED | {"hi": [3.0, 3.0, float("-inf"), 3.0]}, lower="lo", upper="hi"
            ),
            SpecError,
            "^Trend: column 'hi' must be finite or missing, but row 2 holds -inf",
        ),
        (
            lambda: _trend(SHUFFLED | {"hi": [0.5, 3.0, 3.0, 3.0]}, lower="lo", upper="hi"),
            SpecError,
            "^Trend: column 'lo' must not exceed column 'hi', but row 0 holds 1.0 and 0.5",
        ),
        (
            lambda: _bar(SHUFFLED | {"revenue": [float("inf"), 1.0, 2.0, 3.0]}),
            SpecError,
            "^sparkline_bar: column 'revenue' must be finite or missing, but row 0 holds inf",
        ),
        (
            lambda: _multi([*ARMS[:5], ARMS[5] | {"lo": 9.0}, *ARMS[6:]], lower="lo", upper="hi"),
            SpecError,
            "^sparkline_multi: column 'lo' must not exceed column 'hi', but row 5 holds 9.0 ",
        ),
        (
            lambda: _trend(
                data=pd.DataFrame(ROWS | {"month": [LAUNCH, *AWARE[:2], datetime(2026, 5, 1)]})
            ),
            SpecError,
            "^Trend: column 'month' mixes times .*row 1 has one and row 3 does not",
        ),
        (lambda: _trend(x="week"), ColumnNotFoundError, "Trend: .*'week'"),
        (
            lambda: _trend(data=pd.DataFrame(ROWS).set_index("month")),
            ColumnNotFoundError,
            r"Trend: .*'month'.*\.reset_index\(\)",
        ),
        (lambda: _trend(data=None), SpecError, "^Trend: x='month' .*data"),
        (
            lambda: sparkline_bar(MONTHS, Y, LO, "hi"),
            SpecError,
            "^sparkline_bar: upper='hi' .*data",
        ),
        (lambda: _trend(x=MONTHS), SpecError, "^Trend: .*x must be a column name"),
        (
            lambda: _trend(tooltip=Tooltip(), tooltip_values=[ORDER_VALUES]),
            SpecError,
            r"^Trend: tooltip_values .*copy.*tooltip_values=\(\)",
        ),
        (
            lambda: Trend(x=MONTHS, y=Y, tooltip=ORDERS),
            SpecError,
            "^Trend: .*data=.*TooltipValues",
        ),
        (
            lambda: sparkline_bar(MONTHS, Y, tooltip=ORDERS),
            SpecError,
            "^sparkline_bar: .*data=.*TooltipValues",
        ),
        (
            lambda: sparkline_multi([_trace(MONTHS)], tooltip=ORDERS),
            SpecError,
            "^sparkline_multi: .*data=.*TooltipValues",
        ),
        (lambda: _forest(tooltip=ORDERS), SpecError, "^Direct plots require TooltipValues"),
        (lambda: _trend(lower="lo"), SpecError, "^Trend: .*together"),
        (
            lambda: _multi(data=None, traces=pl.DataFrame(ARMS)),
            SpecError,
            "^sparkline_multi: .*data=",
        ),
        (lambda: _multi(traces=[_trace(MONTHS)]), SpecError, "^sparkline_multi: .*both"),
        (lambda: sparkline_multi(), SpecError, "^sparkline_multi: .*traces or data"),
        (lambda: _multi(series=None), SpecError, "^sparkline_multi: .*series"),
        (
            lambda: sparkline_multi([_trace(MONTHS)], series="arm"),
            SpecError,
            "^sparkline_multi: series .*data",
        ),
        (
            lambda: _trend(data=pl.LazyFrame(ROWS)),
            SpecError,
            r"^Trend: .*\.collect\(\)",
        ),
        (lambda: _trend(data=pl.DataFrame(ROWS).clear()), SpecError, "^Trend: .*no rows"),
        (lambda: _trend(data=[1, 2]), SpecError, "^Trend: .*dataframe"),
    ],
)
def test_frame_refused(call, error, message):
    with pytest.raises(error, match=message):
        call()
