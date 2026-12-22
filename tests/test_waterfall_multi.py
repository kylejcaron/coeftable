"""Several waterfalls on one axis: shared steps, colour by group, tooltips and refusals."""

import json
from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import date
from itertools import chain
from typing import Any
from xml.etree import ElementTree as ET

import pandas as pd
import polars as pl
import pyarrow as pa
import pytest

from coeftable._svg_layout import _text_width
from coeftable.cards import Badge, Card, GroupedWaterfall
from coeftable.cards.adornments import CaptionRow, InlineSvg
from coeftable.cards.chrome import DEFAULT_CHROME
from coeftable.errors import SpecError
from coeftable.format import Number
from coeftable.graph import Breakout, DriverWaterfall, DriverWaterfallGroup
from coeftable.graph.breakout import Op
from coeftable.plots import Step, Subtotal, Tooltip, TooltipField, waterfall_multi
from coeftable.theme import BLUE, DEFAULT, MONO, Theme
from coeftable.waterfall import Bar, GroupedLayout, layout_waterfall, layout_waterfalls

type Groups = Mapping[Any, Sequence[Step | Subtotal]]

Q12 = [("Traffic", 5.2), ("Conversion rate", 4.1), ("Avg order value", -1.6), ("Returns", 0.7)]
Q23 = [("Traffic", 2.0), ("Conversion rate", -0.8), ("Avg order value", 1.9), ("Returns", 0.3)]
NAMES = ("Q1 → Q2", "Q2 → Q3")
GROUPS: Groups = {
    name: [Step(*step) for step in steps] for name, steps in zip(NAMES, (Q12, Q23), strict=True)
}
COLUMNS: dict[str, Any] = {"label": "driver", "value": "change", "series": "period"}
FMT = Number(decimals=1)


def _rows() -> dict[str, list[Any]]:
    """Return `GROUPS` as interleaved rows, the second period's steps in reverse."""
    rows = chain.from_iterable(
        ((NAMES[0], *first), (NAMES[1], *second))
        for first, second in zip(Q12, reversed(Q23), strict=True)
    )
    period, driver, change = zip(*rows, strict=True)
    note = [f"{name[:2]} {step}" for name, step in zip(period, driver, strict=True)]
    return {"period": [*period], "driver": [*driver], "change": [*change], "note": note}


def _unchecked(value: Any) -> Any:
    """Pass an argument that a type checker would reject."""
    return value


def _layout(groups: Groups, **options: Any) -> GroupedLayout:
    defaults: dict[str, Any] = {
        "name": "waterfall_multi",
        "fmt": FMT,
        "observed_total": None,
        "residual_label": "Unexplained",
        "total_label": "Total change",
        "order": "given",
        "max_steps": None,
        "ci": 0.9,
        "ci_label": None,
        "domain": None,
    }
    return layout_waterfalls(groups, **defaults | options)


def _bars(layout: GroupedLayout, group: int) -> list[Bar]:
    return [bar for row in layout.rows if (bar := row.bars[group]) is not None]


def _classed(svg: str, name: str) -> list[ET.Element]:
    root = ET.fromstring(svg)  # noqa: S314 - generated SVG
    return [el for el in root.iter() if name in el.get("class", "").split()]


def _fills(svg: str) -> list[str | None]:
    return [bar.get("fill") for bar in _classed(svg, "ct-wf-bar")]


def _texts(svg: str) -> list[str]:
    root = ET.fromstring(svg)  # noqa: S314 - generated SVG
    return ["".join(el.itertext()) for el in root.iter() if el.tag.endswith("}text")]


def _traces(svg: str) -> list[dict[str, Any]]:
    return json.loads(ET.fromstring(svg).attrib["data-ct-tooltip"])["traces"]  # noqa: S314


@pytest.mark.parametrize(
    ("groups", "observed"),
    [
        (GROUPS, {}),
        (GROUPS, {NAMES[1]: 4.0}),
        (
            {
                "a": [Step("x", 1.0, interval=(-1, 2)), Step("y", 2.0)],
                "b": [Step("x", 3.0), Step("y", -1.0, interval=(-2, -0.5))],
            },
            {},
        ),
        (
            {
                "a": [Step("x", samples=[1, 2, 3]), Step("y", samples=[2, 0, 1])],
                "b": [Step("x", samples=[4, 5]), Step("y", samples=[-1, -3])],
            },
            {"b": 9.0},
        ),
        (
            {name: [*steps[:2], Subtotal("Visits"), *steps[2:]] for name, steps in GROUPS.items()},
            {},
        ),
    ],
    ids=["plain", "observed-total", "intervals", "samples", "subtotals"],
)
def test_each_group_matches_its_own_waterfall(groups, observed):
    layout = _layout(groups, observed_total=observed)
    alone = [
        layout_waterfall(steps, fmt=FMT, observed_total=observed.get(name))
        for name, steps in groups.items()
    ]
    assert [_bars(layout, index) for index in range(2)] == [list(one.bars) for one in alone]
    assert layout.domain[0] == min(one.domain[0] for one in alone)
    assert layout.domain[1] == max(one.domain[1] for one in alone)


def test_shared_ranking_and_fold():
    # The largest change in either group ranks the steps A 5, C 4, B 1, D 0.2.
    groups = {
        "one": [Step("A", 5), Step("B", 1), Step("C", 0.1), Step("D", 0.2)],
        "two": [Step("D", 0.1), Step("C", 4), Step("B", 0.2), Step("A", 0.1)],
    }
    ranked = _layout(groups, order="magnitude")
    assert [row.label for row in ranked.rows] == ["A", "C", "B", "D", "Total change"]
    assert [bar.source_index for bar in _bars(ranked, 1)] == [3, 1, 2, 0, None]

    folded = _layout(groups, max_steps=2)
    assert [(row.kind, row.label) for row in folded.rows[:3]] == [
        ("step", "A"),
        ("step", "C"),
        ("fold", "2 others"),
    ]
    assert [_bars(folded, group)[2].members for group in range(2)] == [
        (("B", 1.0), ("D", 0.2)),
        (("B", 0.2), ("D", 0.1)),
    ]


def test_residual_in_one_group():
    layout = _layout(GROUPS, observed_total={NAMES[1]: 4.0})
    *_, residual, total = layout.rows
    assert residual.kind == "residual"
    assert residual.bars[0] is None
    assert residual.bars[1] is not None
    assert residual.bars[1].value == pytest.approx(0.6)
    assert [bar and bar.end for bar in total.bars] == pytest.approx([8.4, 4.0])


@pytest.mark.parametrize(
    "frame", [pl.DataFrame, pd.DataFrame, pa.table], ids=["polars", "pandas", "pyarrow"]
)
def test_frame_mapping_and_card_agree(frame):
    drawn = waterfall_multi(frame(_rows()), **COLUMNS, width=520)
    assert drawn == waterfall_multi(GROUPS, width=520)

    tooltip = Tooltip(fields=[TooltipField("note")])
    region = GroupedWaterfall(frame(_rows()), **COLUMNS, tooltip=tooltip)
    # A copy with another option keeps the dataframe's tooltip values.
    for card, options in ((region, {}), (replace(region, max_steps=2), {"max_steps": 2})):
        (plot,) = card.resolve(width=520, theme=BLUE, chrome=DEFAULT_CHROME)
        assert plot.svg == waterfall_multi(
            frame(_rows()), **COLUMNS, tooltip=tooltip, theme=BLUE, width=520, **options
        )


@pytest.mark.parametrize("orientation", ["horizontal", "vertical"])
@pytest.mark.parametrize("names", [NAMES, (2026, 2025), (True, False)], ids=str)
def test_colour_is_the_group(orientation, names):
    groups = dict(zip(names, GROUPS.values(), strict=True))
    options: dict[str, Any] = {"orientation": orientation, "tooltip": Tooltip()}
    svg = waterfall_multi(groups, **options)
    colors = [trace["color"] for trace in _traces(svg)]
    assert len(set(colors)) == 2
    assert _fills(svg) == colors * 5
    assert [text for text in _texts(svg) if text in map(str, names)] == [*map(str, names)]
    assert [trace["label"] for trace in _traces(svg)] == [*map(str, names)]

    chosen = waterfall_multi(groups, **options, series_colors={names[1]: "#123456"})
    assert _fills(chosen) == [colors[0], "#123456"] * 5
    assert [trace["color"] for trace in _traces(chosen)] == [colors[0], "#123456"]


@pytest.mark.parametrize("theme", [DEFAULT, BLUE, MONO], ids=["default", "blue", "mono"])
def test_default_colours_leave_out_red_and_green(theme: Theme):
    steps = [Step("a", 1.0), Step("b", 2.0)]
    fills = _fills(waterfall_multi(dict.fromkeys("wxyz", steps), theme=theme))
    assert len(set(fills)) == 4
    assert set(fills) <= set(theme.series_palette) - {"#2CA02C", "#D62728", "#66C2A5", "#A6D854"}


@pytest.mark.parametrize("orientation", ["horizontal", "vertical"])
def test_undecided_step_is_marked_and_fainter(orientation):
    groups = {
        "a": [Step("x", 1.0, interval=(-1, 2)), Step("y", 2.0, interval=(1, 3))],
        "b": [Step("x", 1.5, interval=(1, 2)), Step("y", 3.0)],
    }
    svg = waterfall_multi(groups, orientation=orientation, fmt=FMT)
    assert [text for text in _texts(svg) if "ns" in text] == ["+1.0 · ns"]
    undecided, *decided = [
        float(bar.attrib["fill-opacity"])
        for bar in _classed(svg, "ct-wf-bar")
        if bar.get("data-kind") == "step"
    ]
    assert undecided < min(decided)
    assert len(_classed(svg, "ct-wf-whisker")) == 3


@pytest.mark.parametrize("orientation", ["horizontal", "vertical"])
def test_arrows_point_where_each_step_ends(orientation):
    svg = waterfall_multi(
        {"a": [Step("x", 5.0), Step("y", -2.0)], "b": [Step("x", -4.0), Step("y", 3.0)]},
        orientation=orientation,
    )
    along = 0 if orientation == "horizontal" else 1
    ahead = 1 if orientation == "horizontal" else -1  # y grows downwards
    directions = []
    for arrow in _classed(svg, "ct-wf-arrow"):
        tail, tip, _ = (point.split() for point in arrow.attrib["d"][1:].split(" L"))
        directions.append((float(tip[along]) - float(tail[along])) * ahead > 0)
    assert directions == [True, False, False, True]


@pytest.mark.parametrize("orientation", ["horizontal", "vertical"])
def test_values_bars_and_connectors_with_a_residual_in_one_group(orientation):
    domain = (-5.0, 15.0)
    fills = dict(zip(NAMES, ("#111111", "#222222"), strict=True))
    svg = waterfall_multi(
        GROUPS,
        observed_total={NAMES[1]: 4.0},
        domain=domain,
        series_colors=fills,
        orientation=orientation,
        fmt=FMT,
    )
    root = ET.fromstring(svg)  # noqa: S314 - generated SVG
    flat = orientation == "horizontal"
    # Values run along one axis of the canvas, rows or columns across the other.
    along, across = ("x", "y") if flat else ("y", "x")
    length, breadth = ("width", "height") if flat else ("height", "width")
    axis = next(
        el
        for el in root.iter()
        if el.tag.endswith("}line")
        and el.get("stroke-width") == "0.75"
        and el.get(f"{across}1") == el.get(f"{across}2")
    )
    near, far = sorted((float(axis.attrib[f"{along}1"]), float(axis.attrib[f"{along}2"])))

    def value_at(pixel: float) -> float:
        share = (pixel - near) / (far - near) if flat else (far - pixel) / (far - near)
        return domain[0] + share * (domain[1] - domain[0])

    values = {
        float(el.attrib[across]) - (3.5 if flat else 0.0): "".join(el.itertext())
        for el in root.iter()
        if el.tag.endswith("}text") and el.get("font-size") == ("10" if flat else "9.5")
    }
    bars = [
        (
            bar.get("fill"),
            float(bar.attrib[across]) + float(bar.attrib[breadth]) / 2,
            float(bar.attrib[along]),
            float(bar.attrib[along]) + float(bar.attrib[length]),
        )
        for bar in _classed(svg, "ct-wf-bar")
    ]
    first, second = fills.values()
    expected = [
        (first, 0.0, 5.2, "+5.2"),
        (second, 0.0, 2.0, "+2.0"),
        (first, 5.2, 9.3, "+4.1"),
        (second, 1.2, 2.0, "-0.8"),
        (first, 7.7, 9.3, "-1.6"),
        (second, 1.2, 3.1, "+1.9"),
        (first, 7.7, 8.4, "+0.7"),
        (second, 3.1, 3.4, "+0.3"),
        (second, 3.4, 4.0, "+0.6"),
        (first, 0.0, 8.4, "+8.4"),
        (second, 0.0, 4.0, "+4.0"),
    ]
    assert len(values) == len(bars) == len(expected)
    for (fill, centre, start, end), (color, low, high, text) in zip(bars, expected, strict=True):
        assert fill == color
        assert sorted((value_at(start), value_at(end))) == pytest.approx([low, high], abs=0.05)
        assert next(v for at, v in values.items() if at == pytest.approx(centre, abs=0.02)) == text

    residual = bars[8][1]
    through = [
        line
        for line in _classed(svg, "ct-wf-connector")
        if float(line.attrib[f"{across}1"]) < residual < float(line.attrib[f"{across}2"])
    ]
    assert [line.get("stroke") for line in through] == [first]
    assert value_at(float(through[0].attrib[f"{along}1"])) == pytest.approx(8.4, abs=0.05)


@pytest.mark.parametrize("orientation", ["horizontal", "vertical"])
def test_marks_stand_out_from_any_bar_and_line(orientation):
    groups = {
        "a": [Step("x", 3.2, interval=(2.5, 4)), Step("y", 1.0)],
        "b": [Step("x", 3.0, interval=(2.0, 3.5)), Step("y", -1.0)],
    }
    svg = waterfall_multi(groups, orientation=orientation, theme=MONO)
    drawn = [*ET.fromstring(svg)]  # noqa: S314 - generated SVG
    marks = [
        index
        for index, el in enumerate(drawn)
        if el.get("class") in ("ct-wf-whisker", "ct-wf-arrow")
    ]
    assert len(marks) == 6
    for index in marks:
        under, mark = drawn[index - 1], drawn[index]
        assert under.get("stroke") == MONO.surface
        assert float(under.attrib["stroke-width"]) > float(mark.attrib["stroke-width"])
    if orientation == "vertical":
        connectors = [i for i, el in enumerate(drawn) if el.get("class") == "ct-wf-connector"]
        values = [i for i, el in enumerate(drawn) if el.get("font-size") == "9.5"]
        assert min(values) > max(connectors)
        assert {(drawn[i].get("paint-order"), drawn[i].get("stroke")) for i in values} == {
            ("stroke", MONO.surface)
        }


@pytest.mark.parametrize("change", [str, str.upper])
def test_legend_shows_long_names_in_full(change):
    names = [
        change(f"{season} campaign against the {season} before it")
        for season in ("Spring", "Autumn")
    ]
    svg = waterfall_multi(dict(zip(names, GROUPS.values(), strict=True)), width=230)
    shown = " ".join(_texts(svg))
    assert all(name in shown for name in names)
    lines = [text for text in _texts(svg) if any(text in name for name in names)]
    # Each line starts 13 px in, after the swatch.
    assert max(13 + _text_width(line, 11) for line in lines) <= 230


def test_legend_moves_a_wide_name_that_would_pass_the_edge_to_the_next_row():
    # In the macOS system font at 11px a W is 10.7 px wide and an M 9.7 px.
    names = {"W" * 7: 7 * 10.7, "M" * 8: 8 * 9.7}
    svg = waterfall_multi(dict(zip(names, GROUPS.values(), strict=True)), width=175)
    root = ET.fromstring(svg)  # noqa: S314 - generated SVG
    ends = [
        float(el.attrib["x"]) + names[el.text]
        for el in root.iter()
        if el.tag.endswith("}text") and el.text in names
    ]
    assert len(ends) == 2
    assert max(ends) <= 175


@pytest.mark.parametrize("orientation", ["horizontal", "vertical"])
def test_tooltip_lists_every_group(orientation):
    svg = waterfall_multi(
        pl.DataFrame(_rows()),
        **COLUMNS,
        observed_total={NAMES[1]: 4.0},
        orientation=orientation,
        tooltip=Tooltip(fields=[TooltipField("note")]),
    )
    first, second = (trace["points"] for trace in _traces(svg))
    assert (first[-1]["x"], first[-1]["px"]) == (second[-1]["x"], second[-1]["px"])
    residual = second[-2]
    assert residual["x_text"] == "Unexplained"
    assert residual["x"] not in [point["x"] for point in first]
    # The second period lists its steps in reverse; each note names its own row.
    for period, points in (("Q1", first), ("Q2", second)):
        assert [dict(point["extras"])["note"] for point in points[:4]] == [
            f"{period} {step}" for step, _ in Q12
        ]


STEPS = GROUPS[NAMES[0]]
FRAME = pl.DataFrame(_rows())


@pytest.mark.parametrize("surface", [waterfall_multi, GroupedWaterfall])
@pytest.mark.parametrize(
    ("data", "keywords", "message"),
    [
        (FRAME, {"label": "driver", "value": "change"}, "needs series"),
        (
            FRAME,
            COLUMNS | {"series": "driver"},
            "series and label both name column 'driver'.*different columns",
        ),
        (GROUPS, {"series": "period"}, "series can be used only with a dataframe"),
        (GROUPS, {"tooltip": Tooltip(fields=[TooltipField("note")])}, "fields.*dataframe"),
        (STEPS, {}, "mapping of group name"),
        ({"a": STEPS}, {}, "at least two groups"),
        ({"a": STEPS, "b": []}, {}, "group 'b' has no steps"),
        ({"a": STEPS, "b": ["Traffic"]}, {}, "group 'b'.*Step or Subtotal"),
        (
            {NAMES[0]: STEPS, NAMES[1]: STEPS[:3]},
            {},
            "group 'Q2 → Q3' has no step 'Returns'; add it with a change of 0",
        ),
        ({"a": STEPS[:3], "b": STEPS}, {}, "group 'a' has no step 'Returns'"),
        ({"a": STEPS, "b": [*STEPS, STEPS[0]]}, {}, "group 'b'.*'Traffic' more than once"),
        (
            {"a": [*STEPS[:1], Subtotal("S"), *STEPS[1:]], "b": STEPS},
            {},
            "group 'b'.*after step 'Traffic'",
        ),
        (
            {"a": [Step("x", 1, interval=(0, 2))], "b": [Step("x", samples=[1, 2])]},
            {},
            "group 'b'.*samples.*group 'a'",
        ),
        (
            pl.concat([FRAME, FRAME[-1:]]),
            COLUMNS,
            "group 'Q2 → Q3'.*'Traffic' appears more than once",
        ),
        (FRAME.with_columns(period=None), COLUMNS, "'period' is missing a value in row 0"),
        (GROUPS, {"observed_total": {"Q3": 4.0}}, r"observed_total names 'Q3'.*Q1 → Q2"),
        (GROUPS, {"observed_total": 4.0}, "observed_total must be a mapping"),
        (GROUPS, {"observed_total": {NAMES[1]: [4.0]}}, "'Q2 → Q3'.*finite number"),
        (GROUPS, {"series_colors": ["red"]}, "series_colors must be a mapping"),
        (GROUPS, {"max_steps": 0}, "max_steps"),
        (GROUPS, {"domain": (1, 9)}, "domain must contain 0"),
        (GROUPS, {"orientation": "diagonal"}, "orientation"),
    ],
)
def test_refused(surface, data, keywords, message):
    with pytest.raises(SpecError, match=rf"(?s)^{surface.__name__}\b.*{message}"):
        surface(_unchecked(data), **keywords)


@pytest.mark.parametrize(
    ("keywords", "message"),
    [
        ({"orientation": "vertical", "width": 200}, 'use orientation="horizontal"'),
        ({"width": 60}, "width.*too narrow"),
        ({"height": 100}, r"height \(100\)"),
    ],
)
def test_refuses_a_size_without_room(keywords, message):
    with pytest.raises(SpecError, match=f"^waterfall_multi: .*{message}"):
        waterfall_multi(GROUPS, **keywords)


type Levels = dict[str, list[float]]

# The children add up until the last period, and multiply until the last period.
SUMS: Levels = {"p": [100, 110, 120, 132], "a": [60, 66, 70, 75], "b": [40, 44, 50, 53]}
PRODUCTS: Levels = {"p": [100, 121, 144, 182], "a": [10, 11, 12, 13], "b": [10, 11, 12, 13]}
TITLES = {"p": "Revenue", "a": "Users", "b": "Price"}
QUARTERS = ["2026-Q1", "2026-Q2", "2026-Q3", "2026-Q4"]
MONTHS = [date(2026, month, 1) for month in (1, 2, 3, 4)]
FRAME_COLUMNS: dict[str, Any] = {"x": "when", "metric": "metric", "value": "value"}


def _group(levels: Any, periods: Sequence[Any], op: Op | None = None, **options: Any) -> Card:
    options = {"x": range(4), "fmt": FMT} | options
    breakout = Breakout("k", "by k", op, ("a", "b"))
    return DriverWaterfallGroup(levels, TITLES, "p", breakout, periods=periods, **options)


def _plot(card: Card) -> str:
    (plot,) = (item for item in card.content if isinstance(item, InlineSvg))
    return plot.svg


def _badges(card: Card) -> list[str]:
    return [item.text for item in card.content if isinstance(item, Badge)]


def _captions(card: Card) -> list[str]:
    return [item.text for item in card.content if isinstance(item, CaptionRow)]


def _rows_frame(levels: Levels, periods: Any) -> dict[str, list[Any]]:
    cells = [(q, node, v) for node in levels for q, v in zip(periods, levels[node], strict=True)]
    period, metric, value = zip(*cells, strict=True)
    return {"when": [*period], "metric": [*metric], "value": [*value]}


@pytest.mark.parametrize("units", ["percent", "absolute"])
@pytest.mark.parametrize(
    ("levels", "given", "op"),
    [(SUMS, "+", "+"), (SUMS, None, "+"), (PRODUCTS, "x", "x"), (PRODUCTS, None, "x")],
    ids=["sum", "sum-inferred", "product", "product-inferred"],
)
def test_pairs_match_single_driver_waterfalls(levels, given, op, units):
    pairs = [(0, 2), (2, 3), (0, 3)]
    options: dict[str, Any] = {"units": units, "tooltip": Tooltip(), "subtotals": {"Mid": "a"}}
    card = _group(levels, pairs, given, **options)
    badges = _badges(card)[:1]
    for trace, (first, last) in zip(_traces(_plot(card)), pairs, strict=True):
        window = {node: values[first : last + 1] for node, values in levels.items()}
        breakout = Breakout("k", "by k", op, ("a", "b"))
        x = range(first, last + 1)
        alone = DriverWaterfall(window, TITLES, "p", breakout, FMT, x, **options)
        (expected,) = _traces(_plot(alone))
        shown, wanted = (
            [{k: v for k, v in point.items() if k not in ("x", "px")} for point in one["points"]]
            for one in (trace, expected)
        )
        assert shown == wanted
        badges += [f"{text} · {trace['label']}" for text in _badges(alone)[1:]]
    # Only the pairs that end in the last period have a gap: a residual, or a badge.
    assert _badges(card) == badges
    assert len(badges) == (1 if op == "+" else 3)


def test_operator_is_inferred_once():
    # In the first two periods the children both add and multiply to the parent.
    levels = {"p": [4, 4.5, 12, 20], "a": [2, 3, 4, 5], "b": [2, 1.5, 3, 4]}
    window = {node: values[:2] for node, values in levels.items()}
    breakout = Breakout("k", "by k", None, ("a", "b"))
    alone = DriverWaterfall(window, TITLES, "p", breakout, FMT, (0, 1))
    assert _badges(alone) == ["+ slice"]
    card = _group(levels, [(0, 1), (1, 3)], tooltip=Tooltip())
    assert _badges(card) == ["× decomposition"]
    # Equal parts of the log change: ln(3 / 2) and ln(1.5 / 2) of ln(4.5 / 4), times 12.5.
    points = _traces(_plot(card))[0]["points"]
    assert [point["value_text"] for point in points] == ["+43.0", "-30.5", "+12.5"]


@pytest.mark.parametrize(
    ("frame", "column", "named", "texts"),
    [
        (pl.DataFrame, QUARTERS, QUARTERS, QUARTERS),
        (pd.DataFrame, pd.to_datetime(MONTHS), MONTHS, [*map(str, MONTHS)]),
        (pl.DataFrame, MONTHS, pd.to_datetime(MONTHS), [*map(str, MONTHS)]),
        (pd.DataFrame, pd.to_datetime(MONTHS), pd.to_datetime(MONTHS).values, [*map(str, MONTHS)]),
    ],
    ids=["text", "date-of-timestamp", "timestamp-of-date", "numpy"],
)
def test_periods_from_a_dataframe(frame, column, named, texts):
    pairs = [(named[0], named[1]), (named[1], named[3])]
    card = _group(frame(_rows_frame(SUMS, column)), pairs, **FRAME_COLUMNS)
    q1, q2, _, q4 = texts
    assert _captions(card) == [
        f"{q1} → {q2}: 100.0 → 110.0 (+10.0%)",
        f"{q2} → {q4}: 110.0 → 132.0 (+20.0%)",
    ]
    by_hand = _group(SUMS, [(0, 1), (1, 3)], period_label=lambda at: texts[int(at)])
    assert card.as_raw_html() == by_hand.as_raw_html()


def test_captions_are_the_legend():
    pairs = [(0, 1), (1, 3)]
    label = "January 2026"
    card = _group(
        SUMS,
        pairs,
        period_label=lambda _: label,
        series_colors={(1, 3): "#123456"},
        level_fmt={"p": Number(prefix="$", decimals=0)},
        tooltip=Tooltip(),
    )
    lines = [item for item in card.content if isinstance(item, CaptionRow)]
    assert [line.dash for line in lines] == ["solid", "solid"]
    assert lines[1].color == "#123456"
    assert lines[1].text == f"{label} → {label}: $110 → $132 (+20.0%)"
    traces = _traces(_plot(card))
    assert [trace["color"] for trace in traces] == [line.color for line in lines]
    assert [trace["label"] for trace in traces] == [f"{label} → {label}"] * 2
    assert not [text for text in _texts(_plot(card)) if label in text]
    assert "Own change" in dict(traces[0]["points"][0]["extras"])


def test_long_captions_wrap_instead_of_losing_their_numbers():
    card = _group(SUMS, [(0, 1), (1, 3)], width=320, period_label=lambda _: "week of 1 January")
    name, numbers = "week of 1 January → week of 1 January:", "100.0 → 110.0 (+10.0%)"
    assert _captions(card)[:2] == [name, numbers]


def test_gap_badge_keeps_its_number_on_a_narrow_card():
    card = _group(
        PRODUCTS, [(0, 1), (2, 3)], "x", width=320, period_label=lambda _: "September 2026"
    )
    assert "k gap 7% · September 2026" in card.as_raw_html()


def test_captions_format_each_pair_by_its_own_levels():
    levels = {
        "p": [0.03, 0.04, 200, 220],
        "a": [0.01, 0.02, 100, 110],
        "b": [0.02, 0.02, 100, 110],
    }
    assert _captions(_group(levels, [(0, 1), (2, 3)], "+")) == [
        "W1 → W2: 0.0300 → 0.0400 (+33.3%)",
        "W3 → W4: 200.0 → 220.0 (+10.0%)",
    ]


def test_caption_has_no_percent_change_from_a_negative_level():
    levels = {"p": [-100, -90, 100, 110], "a": [-60, -55, 60, 65], "b": [-40, -35, 40, 45]}
    assert _captions(_group(levels, [(0, 1), (2, 3)], units="absolute")) == [
        "W1 → W2: -100.0 → -90.0",
        "W3 → W4: 100.0 → 110.0 (+10.0%)",
    ]


def test_period_labels_need_not_be_text():
    card = _group(SUMS, [(0, 1), (1, 3)], period_label=_unchecked(lambda at: 2020 + int(at)))
    assert _captions(card)[0] == "2020 → 2021: 100.0 → 110.0 (+10.0%)"


@pytest.mark.parametrize("dates_in_periods", [True, False])
def test_series_colors_find_pairs_as_periods_do(dates_in_periods):
    stamps = pd.to_datetime(MONTHS)
    named, keys = (MONTHS, stamps) if dates_in_periods else (stamps, MONTHS)
    card = _group(
        pd.DataFrame(_rows_frame(SUMS, stamps)),
        [(named[0], named[1]), (named[1], named[3])],
        **FRAME_COLUMNS,
        series_colors={
            (keys[1], keys[3]): "#123456",
            (keys[0], keys[3]): "#654321",
            "an unknown name": "#ABCDEF",
        },
    )
    colors = [item.color for item in card.content if isinstance(item, CaptionRow)]
    assert colors[1] == "#123456"
    assert colors[0] not in ("#654321", "#ABCDEF")


def test_a_date_is_the_day_in_the_columns_time_zone():
    local = pd.date_range("2026-01-01", periods=4, freq="D", tz="America/New_York")
    frame = pd.DataFrame(_rows_frame(SUMS, local))
    days = [stamp.date() for stamp in local]
    card = _group(frame, [(days[0], days[1]), (days[1], days[3])], **FRAME_COLUMNS)
    assert _captions(card)[0].startswith("2026-01-01 → 2026-01-02: ")
    midnight_elsewhere = pd.Timestamp("2026-01-01", tz="UTC")
    with pytest.raises(SpecError, match=r"periods\[0\] names .*UTC.*not a period"):
        _group(frame, [(midnight_elsewhere, days[1]), (days[1], days[3])], **FRAME_COLUMNS)


@pytest.mark.parametrize(
    ("periods", "options", "message"),
    [
        ([(0, 1)], {}, "periods needs at least two .* pairs"),
        ((0, 1), {}, r"periods\[0\] must be a \(start, end\) pair, got 0"),
        (["01", "12"], {}, r"periods\[0\] must be a \(start, end\) pair, got '01'"),
        ("0123", {}, "periods must be a sequence"),
        ([(0, 1), (3, 1)], {}, r"periods\[1\] .*3.* must come before .*1"),
        ([(0, 1), (2, 2)], {}, r"periods\[1\] .*2.* must come before .*2"),
        ([(0, 1), (1, 9)], {}, r"periods\[1\] names 9.*the periods are \[0.0, 1.0, 2.0, 3.0\]"),
        ([(0, 1), (1, [2])], {}, r"periods\[1\] names \[2\]"),
        ([(0, 1), (1, 2), (0, 1.0)], {}, r"periods\[2\] repeats periods\[0\]"),
        ([(0, 1), (1, 2)], {"units": "level"}, r"units must be one of \('percent', 'absolute'\)"),
        ([(0, 1), (1, 2)], {"series_colors": ["red"]}, "series_colors must be a mapping"),
        ([(0, 1), (1, 2)], {"subtotals": {"S": "b"}}, r"subtotals\['S'\] follows the last"),
        ([(0, 1), (1, 2)], {"orientation": "diagonal"}, "orientation"),
        ([(0, 1), (1, 2)], {"x": (0, 1)}, "x must have at least 3"),
        ([(0, 1), (1, 2)], {"width": 90}, "too narrow"),
        (
            [(0, 1), (1, 2)],
            {"tooltip": Tooltip(fields=[TooltipField("note")])},
            "tooltip cannot have fields$",
        ),
    ],
)
def test_pairs_refused(periods, options, message):
    with pytest.raises(SpecError, match=f"^DriverWaterfallGroup.*{message}"):
        _group(SUMS, _unchecked(periods), **options)


def test_refusals_name_the_pair_and_the_dates():
    zero = {"p": [100, 121, 0, 169], "a": [10, 11, 12, 13], "b": [10, 11, 0, 13]}
    with pytest.raises(SpecError, match=r"^DriverWaterfallGroup: pair \(1, 3\): "):
        _group(zero, [(0, 1), (1, 3)], "x")
    frame = pd.DataFrame(_rows_frame(SUMS, pd.to_datetime(MONTHS)))
    with pytest.raises(SpecError, match=r"names '2026-01-01'.*\[datetime.date\(2026, 1, 1\), "):
        _group(frame, [("2026-01-01", MONTHS[1]), (MONTHS[1], MONTHS[2])], **FRAME_COLUMNS)
    months = pd.Series(pd.to_datetime(MONTHS))
    with pytest.raises(SpecError, match=r"periods\[0\] names NaT, which is not a period"):
        _group(frame, list(zip(months.shift(), months, strict=True)), **FRAME_COLUMNS)


def test_refusal_shortens_a_long_list_of_periods():
    levels = {"a": range(60, 110), "b": range(40, 90), "p": range(100, 200, 2)}
    with pytest.raises(SpecError) as refused:
        _group(levels, [(0, 99), (1, 2)], x=range(50))
    assert str(refused.value).endswith(
        "names 99, which is not a period; the periods are "
        "[0.0, 1.0, 2.0, ..., 47.0, 48.0, 49.0] (50 in all)"
    )


def test_failed_inference_says_how_to_set_the_operator():
    levels = {"p": [100, 110, 9000, 132], "a": SUMS["a"], "b": SUMS["b"]}
    with pytest.raises(
        SpecError, match=r"operator is inferred from every period.*Breakout\(op=\.\.\.\)"
    ):
        _group(levels, [(0, 1), (1, 3)])
    # The single card's message has no such advice.
    breakout = Breakout("k", "by k", None, ("a", "b"))
    with pytest.raises(SpecError, match=r"is not a decomposition$"):
        DriverWaterfall(levels, TITLES, "p", breakout, FMT, range(4))


def test_children_need_different_titles():
    breakout = Breakout("k", "by k", "+", ("a", "b"))
    titles = TITLES | {"b": "Users"}
    message = "'a' and 'b' the same title 'Users'.*different titles"
    with pytest.raises(SpecError, match=rf"^DriverWaterfallGroup\.titles gives {message}"):
        DriverWaterfallGroup(SUMS, titles, "p", breakout, FMT, range(4), periods=[(0, 1), (1, 3)])
