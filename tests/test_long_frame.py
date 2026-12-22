"""Waterfalls and driver trees drawn from long dataframes match the ones built by hand."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from typing import Any

import pandas as pd
import polars as pl
import pyarrow as pa
import pytest

from coeftable.cards import Card, Waterfall
from coeftable.errors import ColumnNotFoundError, SpecError
from coeftable.format import Percent
from coeftable.graph import DriverTree, DriverWaterfall, GraphReport
from coeftable.graph.breakout import Breakout
from coeftable.graph.timeline import TimelineEvent
from coeftable.plots import Step, Subtotal, Tooltip, TooltipField, TooltipValues, waterfall

ROWS: dict[str, list[Any]] = {
    "driver": ["Traffic", "Conversion rate", "Avg order value"],
    "pp": [5.2, 4.1, -1.6],
    "lo": [3.9, 2.0, -3.4],
    "hi": [6.8, 5.5, 0.3],
    "own": [8.1, 3.9, -1.4],
}
STEPS = [Step(k, v) for k, v in zip(ROWS["driver"], ROWS["pp"], strict=True)]
DRAWS = {"Traffic": [4.8, 5.5, 5.1, 6.0], "Conversion rate": [4.4, 3.6, 4.0, 4.9]}
DRAW_IDS = [(0, 0), (0, 1), (1, 0), (1, 1)]
OWN = Tooltip(fields=[TooltipField("own", label="Own change")])


def _draw_rows() -> list[dict[str, Any]]:
    """Return one row per step and draw, each draw identified by its chain and number."""
    return [
        {"driver": driver, "chain": chain, "draw": draw, "id": 2 * chain + draw, "value": value}
        for driver, values in DRAWS.items()
        for (chain, draw), value in zip(DRAW_IDS, values, strict=True)
    ]


def _rows(**columns: list[Any]) -> pl.DataFrame:
    """Return the step rows with some columns replaced."""
    return pl.DataFrame(ROWS | columns)


def _unchecked(value: Any) -> Any:
    """Pass an argument that a type checker would reject."""
    return value


@pytest.mark.parametrize(
    "frame", [pl.DataFrame, pd.DataFrame, pa.table], ids=["polars", "pandas", "pyarrow"]
)
def test_frame_matches_steps(frame):
    assert waterfall(frame(ROWS), label="driver", value="pp") == waterfall(STEPS)


def test_interval_columns():
    frame = _rows(lo=[3.9, None, -3.4], hi=[6.8, None, 0.3])
    by_hand = [
        Step("Traffic", 5.2, interval=(3.9, 6.8)),
        Step("Conversion rate", 4.1),
        Step("Avg order value", -1.6, interval=(-3.4, 0.3)),
    ]
    drawn = waterfall(frame, label="driver", value="pp", interval=("lo", "hi"))
    assert drawn == waterfall(by_hand)


def test_draws_align_by_id():
    rows = _draw_rows()
    traffic, conversion = rows[:4][::-1], [*rows[5:], rows[4]]
    drawn = waterfall(
        pl.DataFrame(traffic + conversion),
        label="driver",
        samples="value",
        draw=("chain", "draw"),
    )
    assert drawn == waterfall([Step(k, samples=v) for k, v in DRAWS.items()])
    in_row_order = [
        Step("Traffic", samples=[row["value"] for row in traffic]),
        Step("Conversion rate", samples=[row["value"] for row in conversion]),
    ]
    assert drawn != waterfall(in_row_order)


def test_subtotals_and_tooltip_fields_follow_their_steps():
    note = TooltipValues("Note", ["a", "b", "c"])
    extras = [TooltipValues("Own change", ROWS["own"]), note]
    with_subtotal = waterfall(
        pl.DataFrame(ROWS),
        label="driver",
        value="pp",
        subtotals={"Funnel": "Conversion rate"},
        tooltip=OWN,
        tooltip_values=[note],
    )
    entries = [*STEPS[:2], Subtotal("Funnel"), STEPS[2]]
    assert with_subtotal == waterfall(entries, tooltip=Tooltip(), tooltip_values=extras)

    # Smallest step first, so sorting has to move the field values too.
    ordered = waterfall(
        pl.DataFrame(ROWS).reverse(), label="driver", value="pp", order="magnitude", tooltip=OWN
    )
    assert ordered == waterfall(
        STEPS[::-1],
        order="magnitude",
        tooltip=Tooltip(),
        tooltip_values=[TooltipValues("Own change", ROWS["own"][::-1])],
    )


def test_region_from_frame_equals_region_from_steps():
    tooltip = Tooltip(fields=[TooltipField("own")])
    region = Waterfall(
        pl.DataFrame(ROWS),
        label="driver",
        value="pp",
        subtotals={"Funnel": "Conversion rate"},
        tooltip=tooltip,
    )
    hand = Waterfall(
        [*STEPS[:2], Subtotal("Funnel"), STEPS[2]],
        tooltip=Tooltip(),
        tooltip_values=[TooltipValues("own", ROWS["own"])],
    )
    assert region == hand
    assert replace(region, height=200) == replace(hand, height=200)
    copy = replace(
        region,
        data=pl.DataFrame(ROWS).reverse(),
        label="driver",
        value="pp",
        tooltip=tooltip,
        tooltip_values=(),
    )
    own = TooltipValues("own", ROWS["own"][::-1])
    assert copy == Waterfall(STEPS[::-1], tooltip=Tooltip(), tooltip_values=[own])


def test_decimal_values_and_number_labels():
    frame = pl.DataFrame(
        {"segment": [1, 2, 3], "pp": [Decimal("5.2"), Decimal("4.1"), Decimal("-1.6")]}
    )
    by_hand = [Step("1", 5.2), Step("2", 4.1), Step("3", -1.6)]
    assert waterfall(frame, label="segment", value="pp") == waterfall(by_hand)


@pytest.mark.parametrize("surface", [waterfall, Waterfall])
@pytest.mark.parametrize(
    ("frame", "value", "match"),
    [
        (pl.DataFrame(ROWS), "nope", r"'nope'.*Available columns"),
        (pd.DataFrame(ROWS).set_index("driver"), "pp", r"'driver'.*reset_index"),
    ],
    ids=["absent", "index-level"],
)
def test_absent_column_refused(surface, frame, value, match):
    with pytest.raises(ColumnNotFoundError, match=match) as error:
        surface(frame, label="driver", value=value)
    assert error.value.args[0].startswith(surface.__name__)


BY_VALUE = {"label": "driver", "value": "pp"}
BY_DRAW = {"label": "driver", "samples": "value", "draw": "id"}
OWNERS = {"Traffic": "Ana", "Conversion rate": "Ben", "Avg order value": None}


def _owners(values: Any) -> dict[str, Any]:
    return {"tooltip": Tooltip(), "tooltip_values": [TooltipValues("Owner", values)]}


@pytest.mark.parametrize("surface", [waterfall, Waterfall])
@pytest.mark.parametrize(
    ("data", "keywords", "labels"),
    [
        ([STEPS[0], Subtotal("Visits"), *STEPS[1:]], {}, ROWS["driver"]),
        # Smallest step first, so sorting has to move the values too.
        (_rows().reverse(), BY_VALUE | {"order": "magnitude"}, ROWS["driver"][::-1]),
        (pl.DataFrame(_draw_rows()), BY_DRAW, list(DRAWS)),
    ],
    ids=["list", "value-by-magnitude", "samples"],
)
def test_tooltip_values_match_steps_by_name(surface, data, keywords, labels):
    by_name = {label: OWNERS[label] for label in reversed(labels)}
    in_order = [OWNERS[label] for label in labels]
    assert surface(data, **keywords, **_owners(by_name)) == surface(
        data, **keywords, **_owners(in_order)
    )


@pytest.mark.parametrize("surface", [waterfall, Waterfall])
@pytest.mark.parametrize(
    ("data", "keywords", "match"),
    [
        (STEPS, {"label": "driver"}, r"label.*dataframe"),
        (STEPS, {"subtotals": {"Funnel": "Traffic"}}, r"subtotals.*dataframe"),
        (_rows(), {"value": "pp"}, r"label"),
        (_rows(), {"label": "driver"}, r"value or samples"),
        (_rows(), BY_VALUE | {"samples": "pp", "draw": "own"}, r"value or samples"),
        (_rows(), {"label": "driver", "samples": "pp"}, r"draw"),
        (_rows(), BY_VALUE | {"draw": "own"}, r"draw.*samples"),
        (_rows(), BY_DRAW | {"interval": ("lo", "hi")}, r"interval"),
        (_rows(), BY_VALUE | {"interval": "lo"}, r"interval.*two columns"),
        (
            _rows(lo=[None, 2.0, -3.4]),
            BY_VALUE | {"interval": ("lo", "hi")},
            r"Traffic.*interval",
        ),
        (
            _rows(driver=["Traffic", "Conversion rate", "Traffic"]),
            BY_VALUE,
            r"Traffic.*more than once.*aggregate",
        ),
        (
            pl.DataFrame([*_draw_rows(), _draw_rows()[0]]),
            BY_DRAW,
            r"Traffic.*draw.*more than once",
        ),
        (
            pl.DataFrame(_draw_rows()),
            BY_DRAW | {"draw": "draw"},
            r'Traffic.*draw 0 more than once.*\("chain", "draw"\)',
        ),
        (
            pl.DataFrame([*_draw_rows(), _draw_rows()[0]]),
            BY_DRAW | {"draw": ("chain", "draw")},
            r"Traffic.*more than once$",
        ),
        (
            pl.DataFrame([*_draw_rows()[:6], _draw_rows()[7]]),
            BY_DRAW,
            r"Conversion rate.*missing draw 2 \(1 of 4\)",
        ),
        (pl.DataFrame(_draw_rows()[1:]), BY_DRAW, r"Traffic.*missing draw 0 \(1 of 4\)"),
        (_rows(driver=["Traffic", None, "Avg order value"]), BY_VALUE, r"label.*missing"),
        (
            pd.DataFrame(ROWS | {"driver": [pd.Timestamp("2026-01-01"), pd.NaT, pd.NaT]}),
            BY_VALUE,
            r"label.*missing",
        ),
        (_rows(pp=[None, 4.1, -1.6]), BY_VALUE, r"Traffic.*missing"),
        (
            pl.DataFrame([_draw_rows()[0] | {"id": None}, *_draw_rows()[1:]]),
            BY_DRAW,
            r"Traffic.*missing.*'id'",
        ),
        (
            pa.table(ROWS | {"driver": pa.array([1.0, float("nan"), 3.0]).dictionary_encode()}),
            BY_VALUE,
            r"label.*missing",
        ),
        (
            pd.DataFrame(
                ROWS
                | {
                    "driver": pd.arrays.ArrowExtensionArray(
                        pa.chunked_array([["a", None, "c"]]).dictionary_encode("encode")
                    )
                }
            ),
            BY_VALUE,
            r"label.*missing",
        ),
        (
            pa.table(
                {
                    "driver": ["Traffic", "Traffic"],
                    "id": pa.array(["a", None]).dictionary_encode("encode"),
                    "value": [4.8, 5.5],
                }
            ),
            BY_DRAW,
            r"Traffic.*missing.*'id'",
        ),
        (_rows(), BY_VALUE | {"value": "driver"}, r"'driver'.*numeric"),
        (_rows(pp=[True, False, True]), BY_VALUE, r"'pp'.*numeric"),
        (_rows(), BY_VALUE | {"interval": ("hi", "lo")}, r"Traffic.*interval.*'hi', 'lo'"),
        (_rows(), BY_VALUE | {"subtotals": {"S": "nope"}}, r"nope"),
        (_rows(), BY_VALUE | {"subtotals": ["Traffic"]}, r"subtotals must be a mapping"),
        (pd.Series({"Traffic": 5.2}), {"label": "driver"}, r"pandas Series.*reset_index"),
        (pl.DataFrame(_draw_rows()), BY_DRAW | {"tooltip": OWN}, r"fields.*value"),
        (_unchecked(pl.LazyFrame(ROWS)), BY_VALUE, r"collect"),
        (_rows().clear(), BY_VALUE, r"no rows"),
        (
            pl.DataFrame(_draw_rows()),
            BY_DRAW | _owners({"Conversion rate": "Ben"}),
            r"tooltip_values\['Owner'\] is missing \['Traffic'\]$",
        ),
        (
            _rows(),
            BY_VALUE | _owners(OWNERS | {"Returns": "Cy"}),
            r"tooltip_values\['Owner'\] names \['Returns'\], which are not steps",
        ),
        (
            [Step("Traffic", 1.0), Step("Traffic", 2.0)],
            _owners({"Traffic": "Ana"}),
            r"tooltip_values\['Owner'\].*\['Traffic'\].*more than once.*sequence",
        ),
    ],
    ids=[
        "list-label",
        "list-subtotals",
        "no-label",
        "no-value-or-samples",
        "value-and-samples",
        "samples-without-draw",
        "draw-without-samples",
        "interval-with-samples",
        "interval-one-column",
        "interval-one-end",
        "repeated-label",
        "repeated-draw",
        "draw-repeats-across-chains",
        "repeated-draw-in-chain",
        "missing-draw",
        "draw-only-in-second-step",
        "null-label",
        "nat-label",
        "null-value",
        "null-draw-id",
        "encoded-nan-label",
        "arrow-pandas-null-label",
        "encoded-null-draw-id",
        "text-value",
        "boolean-value",
        "interval-swapped",
        "unknown-subtotal-step",
        "subtotals-not-a-mapping",
        "pandas-series",
        "fields-with-samples",
        "lazy",
        "empty",
        "tooltip-value-missing",
        "tooltip-value-unknown",
        "tooltip-values-repeated-step",
    ],
)
def test_steps_refused(surface, data, keywords, match):
    with pytest.raises(SpecError, match=match) as error:
        surface(data, **keywords)
    assert str(error.value).startswith(surface.__name__)


# Driver trees and driver waterfalls: one row per period and metric.
PERIODS = ["2026-Q1", "2026-Q2", "2026-Q3"]
LEVELS: dict[str, list[float]] = {
    "revenue": [120_000.0, 124_000.0, 127_348.0],
    "sessions": [50_000.0, 51_000.0, 52_000.0],
    "conversion": [0.030, 0.0304, 0.031],
    "aov": [80.0, 79.979, 79.0],
}
TITLES = {"revenue": "Revenue", "sessions": "Sessions", "conversion": "Conversion", "aov": "AOV"}
FUNNEL = Breakout("funnel", "by funnel", children=("sessions", "conversion", "aov"))
FMT = Percent(decimals=1)
COLUMNS = {"metric": "metric", "value": "value"}
LEVEL_DRAWS = {
    node: tuple([level * factor for factor in (0.99, 1.0, 1.02, 1.01)] for level in ends)
    for node, ends in {
        "revenue": (120_000.0, 127_348.0),
        "sessions": (50_000.0, 52_500.0),
        "conversion": (0.030, 0.032),
        "aov": (80.0, 78.0),
    }.items()
}


def _level_rows(
    periods: Sequence[Any] = PERIODS, levels: Mapping[str, Sequence[Any]] = LEVELS
) -> list[dict[str, Any]]:
    """Return one row per metric and period, the periods in the order given."""
    return [
        {"period": period, "metric": metric, "value": value}
        for metric, values in levels.items()
        for period, value in zip(periods, values, strict=False)
    ]


def _level_frame(periods: Sequence[Any] = PERIODS, levels=LEVELS) -> pl.DataFrame:
    return pl.DataFrame(_level_rows(periods, levels))


def _endpoint_rows() -> list[dict[str, Any]]:
    """Return one row per metric, first or last period and draw."""
    return [
        {"period": period, "metric": metric, "draw": draw, "value": value}
        for metric, ends in LEVEL_DRAWS.items()
        for period, values in zip((PERIODS[0], PERIODS[-1]), ends, strict=True)
        for draw, value in enumerate(values)
    ]


def _driver_waterfall(series: Any, x: Any, **keywords: Any) -> Card:
    return DriverWaterfall(series, TITLES, "revenue", FUNNEL, FMT, x, **keywords)


def _driver_tree(series: Any, x: Any, **keywords: Any) -> GraphReport:
    return DriverTree(series, TITLES, {"revenue": [FUNNEL]}, FMT, x, **keywords)


def _first_label(card: Card) -> str:
    """Return the card's first period, from its `levels · first → last` subtitle."""
    return str(card.subtitle).split(" · ")[1].split(" → ")[0]


@pytest.mark.parametrize(
    ("build", "frame"),
    [
        (_driver_waterfall, pl.DataFrame),
        (_driver_waterfall, pa.Table.from_pylist),
        (_driver_tree, pd.DataFrame),
    ],
    ids=["waterfall-polars", "waterfall-pyarrow", "tree-pandas"],
)
def test_level_frame_matches_mapping(build, frame):
    drawn = build(frame(_level_rows()), "period", **COLUMNS)
    by_hand = build(LEVELS, [0, 1, 2], period_label=lambda i: PERIODS[int(i)])
    assert drawn.as_raw_html() == by_hand.as_raw_html()


def test_level_draws_match_mapping():
    rows = _endpoint_rows()
    middle = [row | {"period": PERIODS[1], "value": None} for row in rows[:3]]
    # Every eighth of the 35 rows, so each metric and period lists its draws in its own order.
    mixed = rows + middle
    shuffled = [mixed[8 * index % len(mixed)] for index in range(len(mixed))]
    by_hand = _driver_waterfall(
        LEVELS, [0, 1, 2], samples=LEVEL_DRAWS, period_label=lambda i: PERIODS[int(i)]
    )
    for draws in (rows, shuffled):
        drawn = _driver_waterfall(
            _level_frame(), "period", samples=pl.DataFrame(draws), draw="draw", **COLUMNS
        )
        assert drawn.as_raw_html() == by_hand.as_raw_html()


def test_tree_reads_every_breakout_from_one_frame():
    # Revenue switches between two breakouts; orders and basket both have aov as a child.
    levels = LEVELS | {
        "new": [70_000.0, 72_000.0, 74_000.0],
        "returning": [50_000.0, 52_000.0, 53_348.0],
        "basket": [90.0, 90.979, 91.0],
        "extras": [10.0, 11.0, 12.0],
        "orders": [1500.0, 1550.4, 1612.0],
    }
    titles = {node: node.title() for node in levels}
    breakouts = {
        "revenue": [
            Breakout("value", "by order value", children=("orders", "aov")),
            Breakout("segment", "by segment", children=("new", "returning")),
        ],
        "basket": [Breakout("parts", "by part", children=("aov", "extras"))],
    }
    frame = _level_frame(levels=levels)
    drawn = DriverTree(frame, titles, breakouts, FMT, "period", metric="metric", value="value")
    by_hand = DriverTree(
        levels, titles, breakouts, FMT, [0, 1, 2], period_label=lambda i: PERIODS[int(i)]
    )
    assert drawn.as_raw_html() == by_hand.as_raw_html()


def test_unread_metrics_are_ignored():
    extra = _level_rows(["2026-Q3", "2026-Q2", "2026-Q4"], {"signups": [3.0, 2.0, 4.0]})
    extra += _level_rows([None, "2026-Q1"], {"refunds": [None, None]})
    drawn = _driver_tree(pl.DataFrame(extra + _level_rows()), "period", **COLUMNS)
    assert drawn.as_raw_html() == _driver_tree(_level_frame(), "period", **COLUMNS).as_raw_html()


JAN, FEB = date(2026, 1, 1), date(2026, 2, 1)
MONTHS = ["Jan", "Feb"]
# The rows hold Feb, then Jan.
ORDERED_MONTHS = pa.DictionaryArray.from_arrays([1, 0], MONTHS, ordered=True)


@pytest.mark.parametrize(
    ("periods", "first"),
    [
        (pl.Series([FEB, JAN]), "2026-01-01"),
        (pd.Series([FEB, JAN]), "2026-01-01"),
        (pd.Series(pd.to_datetime([FEB, JAN])), "2026-01-01"),
        (
            pd.Series(pd.to_datetime(["2026-01-01 12:00", "2026-01-01 00:00"])),
            "2026-01-01 00:00:00",
        ),
        (pl.Series([202701, 202612]), "202612"),
        (pl.Series([2025.0, 2024.0]), "2024"),
        (pl.Series(["Feb", "Jan"], dtype=pl.Enum(MONTHS)), "Jan"),
        (pd.Series(pd.Categorical(["Feb", "Jan"], categories=MONTHS, ordered=True)), "Jan"),
        (pd.Series(pd.Categorical(["Jan", "Feb"])), "Jan"),
        (pd.Series(pd.PeriodIndex(["2026Q2", "2026Q1"], freq="Q")), "2026Q1"),
        (
            pd.Series(pd.PeriodIndex(["2026-03-09", "2026-03-02"], freq="W")),
            "2026-03-02/2026-03-08",
        ),
        (pl.Series(["2026-Q2", "2026-Q1"]), "2026-Q1"),
        (pl.Series(["2026Q2", "2026Q1"]), "2026Q1"),
        (pl.Series(["2026-W10", "2026-W09"]), "2026-W09"),
        (pl.Series(["before", "after"]), "before"),
        (pl.Series(["Q4 2025", "Q1 2026"]), "Q4 2025"),
        (pl.Series(["2026-W5", "2026-W10"]), "2026-W5"),
        (pl.Series(["2026/04", "2026/03"]), "2026/03"),
        (pl.Series(["20260401", "20260301"]), "20260301"),
        (pl.Series(["2026-04-01T00:00", "2026-03-01T00:00"]), "2026-03-01T00:00"),
        (pl.Series(["2026-04-01T00:00Z", "2026-03-01T00:00Z"]), "2026-03-01T00:00Z"),
        (pl.Series(["12012025", "01012026"]), "12012025"),
        (pl.Series(["20122025", "20012026"]), "20122025"),
        (pl.Series(["201225", "200126"]), "201225"),
        (pl.Series(["20112025 14:00", "20022026 14:00"]), "20112025 14:00"),
        (
            pl.Series(["2026-11-01T01:30-04:00", "2026-11-01T01:00-05:00"]),
            "2026-11-01T01:30-04:00",
        ),
        (pd.Series(pd.arrays.ArrowExtensionArray(pa.chunked_array([ORDERED_MONTHS]))), "Jan"),
        (pa.DictionaryArray.from_arrays([1, 0], MONTHS), "Feb"),
        (
            # An hour apart, but both 01:00 on the clock in New York.
            pl.Series(
                [datetime(2026, 11, 1, hour, tzinfo=UTC) for hour in (6, 5)]
            ).dt.convert_time_zone("America/New_York"),
            "2026-11-01 01:00:00-04:00",
        ),
    ],
    ids=[
        "dates",
        "pandas-date-objects",
        "midnight-timestamps",
        "timestamps",
        "integers",
        "whole-floats",
        "polars-enum",
        "pandas-ordered-categorical",
        "unordered-categorical",
        "pandas-quarters",
        "pandas-weeks",
        "year-quarter",
        "year-quarter-no-dash",
        "year-week",
        "plain-text",
        "quarter-first",
        "unpadded-week",
        "year-slash-month",
        "compact-date",
        "timestamp-text",
        "timestamp-text-in-utc",
        "day-first",
        "day-first-on-the-20th",
        "day-first-short-year",
        "day-first-with-a-time",
        "text-with-utc-offsets",
        "arrow-pandas-ordered-dictionary",
        "pyarrow-unordered-dictionary",
        "clock-change",
    ],
)
def test_period_order(periods, first):
    order = [0, 1] * len(LEVELS)
    if isinstance(periods, pd.Series):
        frame, rows = pd.DataFrame, periods.iloc[order].reset_index(drop=True)
    elif isinstance(periods, pa.Array):
        frame, rows = pa.table, periods.take(pa.array(order))
    else:
        frame, rows = pl.DataFrame, periods[order]
    columns = {
        "period": rows,
        "metric": [metric for metric in LEVELS for _ in order[:2]],
        "value": [value for levels in LEVELS.values() for value in levels[:2]],
    }
    assert _first_label(_driver_waterfall(frame(columns), "period", **COLUMNS)) == first


def test_period_label_takes_the_value_or_the_position():
    months = _level_frame([JAN, FEB, date(2026, 3, 1)])
    card = _driver_waterfall(months, "period", period_label=lambda d: f"{d:%b}", **COLUMNS)
    assert _first_label(card) == "Jan"
    card = _driver_waterfall(LEVELS, [10, 20, 30], period_label=lambda i: f"P{i:g}")
    assert _first_label(card) == "P10"

    launch = TimelineEvent(at=1.5, label="Launch", color="#123456", affects=("revenue",))
    report = _driver_tree(_level_frame(), "period", events=[launch], **COLUMNS)
    assert "Launch · 2026-Q2" in report.as_raw_html()


def test_dates_with_a_hole_are_refused():
    weeks = [date(2026, 1, 5), date(2026, 1, 12), date(2026, 1, 26)]
    with pytest.raises(SpecError, match=r"2026-01-12.*2026-01-26.*text or number"):
        _driver_tree(_level_frame(weeks), "period", **COLUMNS)
    levels = {metric: [*values, values[-1]] for metric, values in LEVELS.items()}
    for periods in (
        [date(2026, month, 1) for month in (1, 2, 3, 4)],
        [date(2026, 1, 31), date(2026, 2, 28), date(2026, 3, 31), date(2026, 4, 30)],
        [date(2026, month, 1) for month in (1, 4, 7, 10)],
        # A 4-4-5 calendar's last quarter in a 53-week year: 4, 4 and 6 weeks.
        [date(2026, 10, 3) + timedelta(weeks=week) for week in (0, 4, 8, 14)],
    ):
        _driver_waterfall(_level_frame(periods, levels), "period", **COLUMNS)


def _refused_levels(
    series: Any = None, x: Any = "period", *, build: Any = _driver_waterfall, **keywords: Any
) -> Callable[[], object]:
    """Return a call on the level rows, with some arguments replaced."""
    data = _level_frame() if series is None else series
    return lambda: build(data, x, **COLUMNS | keywords)


def _edited(edit: Callable[[dict[str, Any]], dict[str, Any] | None], rows=None) -> pl.DataFrame:
    """Return the level rows after `edit`, which drops a row by returning None."""
    edited = [edit(row) for row in (_level_rows() if rows is None else rows)]
    return pl.DataFrame([row for row in edited if row is not None])


def _at(row: dict[str, Any], **cells: Any) -> bool:
    return all(row[column] == cell for column, cell in cells.items())


def _with_draws(samples: Any, **keywords: Any) -> Callable[[], object]:
    return _refused_levels(samples=samples, **{"draw": "draw"} | keywords)


AOV_Q2 = {"metric": "aov", "period": "2026-Q2"}
AOV_DRAW = {"metric": "aov", "period": "2026-Q1", "draw": 2}
DRAW_FRAME = pl.DataFrame(_endpoint_rows())
NO_COLUMNS = {"metric": None, "value": None}


@pytest.mark.parametrize(
    ("make", "match"),
    [
        (_refused_levels(x=[0, 1, 2]), r"x.*column name"),
        (_refused_levels(LEVELS, **NO_COLUMNS), r"x.*dataframe"),
        (_refused_levels(LEVELS, [0, 1, 2], value=None), r"metric.*dataframe"),
        (_refused_levels(LEVELS, [0, 1, 2], metric=None, build=_driver_tree), r"value.*dataframe"),
        (_refused_levels(metric=None), r"metric"),
        (_refused_levels(value=None, build=_driver_tree), r"value"),
        (_refused_levels([1, 2]), r"series must be a mapping or a long dataframe"),
        (_with_draws(LEVEL_DRAWS), r"samples.*series"),
        (
            lambda: _driver_waterfall(LEVELS, [0, 1, 2], samples=DRAW_FRAME, draw="draw"),
            r"samples.*series",
        ),
        (_with_draws(DRAW_FRAME, draw=None), r"draw"),
        (_refused_levels(draw="draw"), r"draw.*samples"),
        (
            _refused_levels(_edited(lambda row: None if _at(row, **AOV_Q2) else row)),
            r"aov.*2026-Q2.*missing",
        ),
        (
            _refused_levels(pl.DataFrame([*_level_rows(), *_level_rows()[-2:-1]])),
            r"aov.*2026-Q2.*more than once",
        ),
        (
            _refused_levels(
                pl.DataFrame(
                    _level_rows(
                        ["Jan", "Feb", "Mar"], {k: LEVELS[k] for k in TITLES if k != "aov"}
                    )
                    + _level_rows(["Feb", "Jan", "Mar"], {"aov": LEVELS["aov"]})
                )
            ),
            r"order.*sort",
        ),
        (
            _refused_levels(_edited(lambda row: row | {"metric": "other"})),
            r"metric.*no rows",
        ),
        (
            _refused_levels(_edited(lambda row: None if _at(row, metric="aov") else row)),
            r"missing an entry for 'aov'",
        ),
        (
            _with_draws(
                _edited(lambda row: None if _at(row, **AOV_DRAW) else row, _endpoint_rows())
            ),
            r"aov.*missing draw 2.*2026-Q1",
        ),
        (
            _with_draws(
                _edited(
                    lambda row: (
                        row | {"draw": row["draw"] + 1} if row["period"] == "2026-Q3" else row
                    ),
                    _endpoint_rows(),
                )
            ),
            r"revenue.*missing draw 0.*2026-Q3",
        ),
        (
            _with_draws(pl.DataFrame([*_endpoint_rows(), _endpoint_rows()[-1]])),
            r"aov.*draw 3 more than once.*2026-Q3",
        ),
        (
            _with_draws(
                _edited(
                    lambda row: None if _at(row, metric="aov", period="2026-Q3") else row,
                    _endpoint_rows(),
                )
            ),
            r"aov.*no draws.*2026-Q3",
        ),
        (
            _with_draws(
                _edited(
                    lambda row: row | {"value": None} if _at(row, **AOV_DRAW) else row,
                    _endpoint_rows(),
                )
            ),
            r"aov.*2026-Q1.*missing.*draw 2",
        ),
        (
            _refused_levels(_level_frame([timedelta(1), timedelta(2), timedelta(3)])),
            r"period.*text",
        ),
        (_refused_levels(_level_frame([[1], [2], [3]])), r"period.*text"),
        (
            _refused_levels(pd.DataFrame(_level_rows([JAN, "Feb", "Mar"]))),
            r"period.*text",
        ),
        (
            _refused_levels(
                pa.table(
                    _level_frame(["Feb", "Jan"]).to_dict(as_series=False)
                    | {
                        "period": pa.chunked_array(
                            [
                                ORDERED_MONTHS,
                                pa.DictionaryArray.from_arrays([0, 1], MONTHS[::-1], ordered=True),
                            ]
                            * 2
                        )
                    }
                )
            ),
            r"period.*categories.*text",
        ),
        (
            _with_draws(_edited(lambda row: row | {"draw": [row["draw"]]}, _endpoint_rows())),
            r"DriverWaterfall.*'draw'.*ids",
        ),
        (
            _with_draws(
                _edited(lambda row: row | {"metric": row["metric"].title()}, _endpoint_rows())
            ),
            r"DriverWaterfall\.samples.*metric.*no rows",
        ),
        (
            _with_draws(
                _edited(lambda row: None if _at(row, metric="aov") else row, _endpoint_rows())
            ),
            r"samples is missing \['aov'\]",
        ),
        (
            _refused_levels(_level_frame(PERIODS[:2]), build=_driver_tree),
            r"DriverTree\.series.*2 periods.*at least 3",
        ),
        (_refused_levels(tooltip=OWN), r"DriverWaterfall\.tooltip.*fields.*tooltip_values"),
        (
            _refused_levels(**_owners({"aovv": "Ana", "conversion": "Ben", "sessions": "Cy"})),
            r"^DriverWaterfall\.tooltip_values\['Owner'\] is missing \['aov'\] and names "
            r"\['aovv'\], which are not children of breakout 'funnel'$",
        ),
        (_refused_levels(intervals=pl.DataFrame({"a": [1]})), r"intervals must be a mapping"),
        (_refused_levels(_level_frame([None, "2026-Q2", "2026-Q3"])), r"period.*missing"),
        (
            _refused_levels(
                _edited(lambda row: row | {"value": None} if _at(row, **AOV_Q2) else row)
            ),
            r"aov.*2026-Q2.*missing",
        ),
        (
            _refused_levels(pl.DataFrame([*_level_rows(), _level_rows()[0] | {"metric": None}])),
            r"metric column 'metric'.*missing",
        ),
    ],
    ids=[
        "coordinates-with-frame",
        "column-with-mapping",
        "metric-with-mapping",
        "value-with-mapping",
        "no-metric",
        "no-value",
        "series-a-list",
        "frame-and-mapping-samples",
        "mapping-and-frame-samples",
        "samples-without-draw",
        "draw-without-samples",
        "missing-period",
        "repeated-period",
        "text-order-differs",
        "no-node-rows",
        "absent-child",
        "missing-draw",
        "draw-ids-differ-by-period",
        "repeated-draw",
        "no-draws-at-an-end",
        "null-draw-value",
        "durations",
        "lists",
        "mixed-types",
        "dictionaries-disagree",
        "list-draw-ids",
        "samples-of-other-metrics",
        "samples-without-a-child",
        "too-few-periods",
        "tooltip-fields",
        "tooltip-value-misspelled",
        "intervals-frame",
        "null-period",
        "null-level",
        "null-metric",
    ],
)
def test_levels_refused(make, match):
    with pytest.raises(SpecError, match=match):
        make()
