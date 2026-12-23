"""Rendering tests for waterfall plots."""

import json
from itertools import pairwise
from xml.etree import ElementTree as ET

import pytest

from coeftable import Tooltip, TooltipValues
from coeftable._svg_layout import _text_width
from coeftable.errors import SpecError
from coeftable.format import Number
from coeftable.plots import Level, Step, Subtotal, waterfall
from coeftable.theme import DEFAULT

pytestmark = pytest.mark.integration

FMT = Number(decimals=1)
USER_PATH = [Step("Traffic", 5.2), Step("Conversion rate", 4.1), Step("Avg order value", -1.6)]
DOLLARS = Number(decimals=0, prefix="$")


def _bridge(**kwargs) -> str:
    """The README's level bridge: seven bars with a subtotal and an unexplained step."""
    steps = [
        Step("New customers", 84_250.40),
        Step("Churn", -31_480.15),
        Subtotal("Net customers"),
        Step("Price", 22_310.75),
    ]
    start = Level("Q1 revenue", 1_200_000.00, "Q2 revenue")
    return waterfall(steps, observed_total=78_900.00, start=start, fmt=DOLLARS, **kwargs)


def _root(svg: str) -> ET.Element:
    return ET.fromstring(svg)  # noqa: S314 - generated SVG


def _classed(root: ET.Element, name: str) -> list[ET.Element]:
    return [el for el in root.iter() if name in el.get("class", "").split()]


def _texts(root: ET.Element) -> list[str]:
    return ["".join(el.itertext()) for el in root.iter() if el.tag.endswith("}text")]


def _tick_labels(root: ET.Element) -> list[ET.Element]:
    return [el for el in root.iter() if el.tag.endswith("}text") and el.get("font-size") == "9"]


def _apart_on_canvas(ticks: list[ET.Element], width: int) -> bool:
    """Whether horizontal tick labels, as anchored, stay apart and inside the canvas."""
    boxes = []
    for el in ticks:
        x, text_width = float(el.attrib["x"]), _text_width("".join(el.itertext()), 9.0)
        left = {"start": x, "middle": x - text_width / 2, "end": x - text_width}
        boxes.append((left[el.attrib["text-anchor"]], text_width))
    boxes.sort()
    return (
        boxes[0][0] >= 0
        and boxes[-1][0] + boxes[-1][1] <= width
        and all(a + a_width < b for (a, a_width), (b, _) in pairwise(boxes))
    )


@pytest.mark.parametrize("orientation", ["horizontal", "vertical"])
def test_counts(orientation):
    root = _root(waterfall(USER_PATH, observed_total=8.4, orientation=orientation, fmt=FMT))
    bars = _classed(root, "ct-wf-bar")
    assert [bar.get("data-kind") for bar in bars] == ["step"] * 3 + ["residual", "total"]
    assert len(_classed(root, "ct-wf-connector")) == 4
    assert not _classed(root, "ct-wf-whisker")
    assert not _classed(root, "ct-wf-footnote")


@pytest.mark.parametrize("orientation", ["horizontal", "vertical"])
def test_whiskers_and_footnote(orientation):
    steps = [
        Step("Traffic", 5.2, interval=(3.9, 6.5)),
        Step("Conversion rate", 4.1, interval=(2.9, 5.3)),
        Step("Avg order value", -1.6),
    ]
    root = _root(waterfall(steps, orientation=orientation, fmt=FMT))
    assert len(_classed(root, "ct-wf-whisker")) == 2
    (footnote,) = _classed(root, "ct-wf-footnote")
    assert "interval" in "".join(footnote.itertext())

    named = _root(waterfall(steps, orientation=orientation, fmt=FMT, ci_label="90% CI"))
    assert "90% CI" in "".join(_classed(named, "ct-wf-footnote")[0].itertext())


@pytest.mark.parametrize("orientation", ["horizontal", "vertical"])
def test_break_mark(orientation):
    level = [Step("Traffic", 62.4), Step("Conversion rate", 49.2), Step("AOV", -19.2)]
    broken = _root(waterfall(level, start=Level("Q1", 1200, "Q2"), orientation=orientation))
    assert len(_classed(broken, "ct-wf-break")) == 1
    whole = _root(waterfall([Step("a", -9)], start=Level("Q1", 10, "Q2"), orientation=orientation))
    assert not _classed(whole, "ct-wf-break")


@pytest.mark.parametrize("orientation", ["horizontal", "vertical"])
def test_break_cuts_subtotal_bar(orientation):
    root = _root(_bridge(orientation=orientation, width=560))
    (subtotal,) = [el for el in _classed(root, "ct-wf-bar") if el.get("data-kind") == "subtotal"]
    # The cut spans the bar's thickness: y for rows, x for columns.
    axis, size = ("y", "height") if orientation == "horizontal" else ("x", "width")
    low = float(subtotal.attrib[axis])
    high = low + float(subtotal.attrib[size])
    pick = 1 if orientation == "horizontal" else 0
    (mark,) = _classed(root, "ct-wf-break")
    spans = [
        [float(point.split(",")[pick]) for point in el.attrib["points"].split()]
        for el in mark
        if el.tag.endswith("}polygon")
    ]
    assert any(low - 1.5 <= min(span) and max(span) <= high + 1.5 for span in spans)


def test_theme_colour():
    root = _root(waterfall([Step("a", 5.2), Step("b", -1.0)], fmt=FMT))
    first = _classed(root, "ct-wf-bar")[0]
    assert first.get("fill") == DEFAULT.color("favorable")


@pytest.mark.parametrize("orientation", ["horizontal", "vertical"])
def test_step_labels_signed_and_marked(orientation):
    steps = [
        Step("a", 5.2),
        Step("b", 4.1, interval=(-0.5, 6.0)),
        Step("c", 1.0, role="inconclusive"),
        Step("d", 0.0),
    ]
    texts = _texts(_root(waterfall(steps, orientation=orientation, fmt=FMT)))
    assert "+5.2" in texts
    assert "+4.1 \u00b7 ns" in texts
    assert "+1.0 \u00b7 ns" in texts
    assert "0.0" in texts  # a zero step without a verdict is not marked


@pytest.mark.parametrize("orientation", ["horizontal", "vertical"])
def test_narrow_domain_clips_inside_svg(orientation):
    width = 300
    steps = [Step("a", 5.2, interval=(4.0, 8.0)), Step("b", 4.1), Step("c", -1.6)]
    root = _root(waterfall(steps, orientation=orientation, domain=(0, 5), width=width, fmt=FMT))
    height = float(root.get("height", "0"))
    for el in root.iter():
        attrs = el.attrib
        for key in ("x", "x1", "x2"):
            if key in attrs:
                assert 0 <= float(attrs[key]) <= width, (el.tag, attrs)
        for key in ("y", "y1", "y2"):
            if key in attrs:
                assert 0 <= float(attrs[key]) <= height, (el.tag, attrs)
        if el.tag.endswith("rect"):
            assert float(attrs["x"]) + float(attrs["width"]) <= width
            assert float(attrs["y"]) + float(attrs["height"]) <= height
        if "points" in attrs:
            for pair in attrs["points"].split():
                x, y = map(float, pair.split(","))
                assert 0 <= x <= width
                assert 0 <= y <= height


def test_labels():
    fits = _root(waterfall(USER_PATH, observed_total=8.4, width=222, fmt=FMT))
    assert fits.get("width") == "222"
    assert not [text for text in _texts(fits) if text.endswith("\u2026")]

    long = [Step("x" * 30, 1.0), Step("y" * 30, -2.0)]
    clipped = _root(waterfall(long, orientation="vertical", width=256))
    assert clipped.get("width") == "256"
    assert any(text.endswith("\u2026") for text in _texts(clipped))
    wide = _root(waterfall(long, width=256))
    assert wide.get("width") == "256"
    assert any(text.endswith("\u2026") for text in _texts(wide))


def test_value_labels_keep_the_number_whole():
    steps = [
        Step("Traffic", 5.2),
        Step("Conversion rate", 4.1, interval=(-0.5, 6.0)),
        Step("Avg order value", -1.6),
    ]
    narrow = _texts(_root(waterfall(steps, fmt=FMT, width=222)))
    assert "+4.1" in narrow
    assert "+4.1 \u00b7 ns" not in narrow
    assert "+4.1 \u00b7 ns" in _texts(_root(waterfall(steps, fmt=FMT, width=560)))

    level = [Step("Traffic", 62.4e3), Step("Conversion rate", 49.2e3)]
    columns = _root(
        waterfall(
            level,
            start=Level("Q1 revenue", 1.2e6, "Q2 revenue"),
            fmt=Number(compact=True, prefix="$"),
            orientation="vertical",
            width=256,
        )
    )
    texts = _texts(columns)
    assert {"$1.2M", "+$62.4k", "+$49.2k", "$1.3M"} <= set(texts)
    for el in columns.iter():
        if el.tag.endswith("}text") and el.get("text-anchor") == "middle":
            half = len("".join(el.itertext())) * float(el.attrib["font-size"]) * 0.6 / 2
            assert half <= float(el.attrib["x"]) <= 256 - half


@pytest.mark.parametrize("domain", [None, (-1e6, 1e6)])
def test_wide_values_keep_the_plot_and_clip_labels(domain):
    steps = [Step("Traffic", 1.2e6), Step("Average order value", -0.35e6)]
    root = _root(waterfall(steps, fmt=Number(), width=222, domain=domain))
    (axis,) = _classed(root, "ct-wf-axis")
    assert float(axis.attrib["x2"]) - float(axis.attrib["x1"]) >= 0.25 * 222
    texts = _texts(root)
    assert {"+1,200,000.00", "-350,000.00", "+850,000.00"} <= set(texts)
    assert any(text.startswith("A") and text.endswith("\u2026") for text in texts)


def test_vertical_refuses_values_wider_than_columns():
    with pytest.raises(SpecError, match=r"width \(256\) is too narrow for whole values"):
        _bridge(orientation="vertical", width=256)
    texts = _texts(_root(_bridge(orientation="vertical", width=560)))
    assert {"+$84,250", "-$31,480", "$1,252,770", "+$3,819", "$1,278,900"} <= set(texts)


@pytest.mark.parametrize(
    ("values", "suffix", "width", "total"),
    [
        ((80, 60, -40, 88), "%", 217, "+188%"),
        ((45, -20), " WAU", 196, "+25 WAU"),
        ((8, 6, -4, 888), "\u5186", 243, "+898\u5186"),
    ],
)
def test_vertical_draws_wide_values_that_do_not_overlap(values, suffix, width, total):
    steps = [Step(f"Step {index}", value) for index, value in enumerate(values)]
    fmt = Number(decimals=0, suffix=suffix)
    assert total in _texts(_root(waterfall(steps, fmt=fmt, orientation="vertical", width=width)))


@pytest.mark.parametrize("width", [300, 330, 360, 430])
def test_vertical_labels_do_not_cross_the_rule_before_the_total(width):
    names, total = ("Traffic", "Returns", "MOBILE WOMENSWEAR"), "MMMM WHOLESALE"
    steps = [Step(name, 10) for name in names]
    root = _root(waterfall(steps, total_label=total, orientation="vertical", width=width))
    rule = max(
        float(el.attrib["x1"])
        for el in root.iter()
        if el.get("stroke") == DEFAULT.rule and el.get("x1") == el.get("x2")
    )
    before, after = (
        (float(el.attrib["x"]), _text_width("".join(el.itertext()), 11.0))
        for start in ("MO", "MM")
        for el in root.iter()
        if el.tag.endswith("}text") and "".join(el.itertext()).startswith(start)
    )
    assert before[0] + before[1] / 2 <= rule + 0.5
    assert after[0] - after[1] / 2 >= rule - 0.5


def test_vertical_keeps_a_wide_total_inside_the_canvas():
    # At 11px in the macOS system font the bold "+889\u4e07\u5186" is 51 px wide.
    steps = [Step("Traffic", 888), Step("Price", 1)]
    fmt = Number(decimals=0, suffix="\u4e07\u5186")
    root = _root(waterfall(steps, fmt=fmt, orientation="vertical", width=176))
    (total,) = [el for el in root.iter() if el.text == "+889\u4e07\u5186"]
    assert float(total.attrib["x"]) + 51 / 2 <= 176.7


def test_vertical_refuses_wide_values_that_would_overlap():
    # Each column is 39 px wide, and "+888%" and the bold "+898%" about 41 px.
    steps = [Step(f"Step {index}", value) for index, value in enumerate((8, 6, -4, 888))]
    fmt = Number(decimals=0, suffix="%")
    with pytest.raises(SpecError, match=r"width \(230\) is too narrow .*'\+888%' and '\+898%'"):
        waterfall(steps, fmt=fmt, orientation="vertical", width=230)


def test_horizontal_text_columns_stop_before_the_bars():
    # In the macOS system font at 11px a W is 10.7 px wide, and "+140 WWWWWW" 93 px.
    steps = [Step("W" * 12, 80), Step("Price", 60)]
    root = _root(waterfall(steps, fmt=lambda value: f"{value:.0f} WWWWWW", width=560))
    (axis,) = _classed(root, "ct-wf-axis")
    assert float(axis.attrib["x1"]) >= 12 * 10.7
    assert float(axis.attrib["x2"]) <= 560 - 93


def test_vertical_wide_text_stays_on_the_canvas_and_apart():
    # In the macOS system font "200 WW" is 37.8 px wide at 9px, an M 9.7 px at 11px and an
    # ellipsis 8.9 px.
    steps = [Step("M" * 12, 90), Step("M" * 11, 80), Step("Price", 20)]
    svg = waterfall(steps, fmt=lambda v: f"{v:.0f} WW", orientation="vertical", width=400)
    root = _root(svg)
    ticks = {"".join(el.itertext()): float(el.attrib["x"]) for el in _tick_labels(root)}
    assert ticks["200 WW"] >= 37.5
    names = [el for el in root.iter() if (el.text or "").startswith("MM")]
    (a, b), widths = names, [9.7 * (len(el.text or "") - 1) + 8.9 for el in names]
    assert float(b.attrib["x"]) - float(a.attrib["x"]) >= sum(widths) / 2 - 1


def test_vertical_tick_labels_stay_whole():
    def draw(level: float, width: int) -> str:
        start = Level("Q1 revenue", level, "Q2 revenue")
        steps = [Step("Price", level / 24)]
        return waterfall(steps, start=start, fmt=DOLLARS, orientation="vertical", width=width)

    root = _root(draw(120_000.0, 256))
    ticks = [
        "".join(el.itertext())
        for el in root.iter()
        if el.tag.endswith("}text") and el.get("text-anchor") == "end"
    ]
    assert len(ticks) >= 2
    assert all(text.startswith("$") and "\u2026" not in text for text in ticks)
    # "$1,200,000" needs 54 px; a quarter of 222 px leaves 47.5 beside the gap.
    with pytest.raises(SpecError, match=r"width \(222\) is too narrow for whole axis labels"):
        draw(1_200_000.0, 222)


@pytest.mark.parametrize(
    ("domain", "labels"),
    [
        ((-4, 10), ["0.0 pp", "10.0 pp"]),
        ((-5, 15), ["0.0 pp", "15.0 pp"]),
        ((-10, 10), ["-10.0 pp", "10.0 pp"]),
    ],
)
def test_narrow_axis_labels_two_ticks(domain, labels):
    # A default 256 px card draws at 222 px, leaving a 55 px value axis: even spacing
    # fits only one label there, so 0 and a far tick are labelled instead, or both ends
    # when 0 sits too close to every far tick.
    fmt = Number(decimals=1, suffix=" pp")
    ticks = _tick_labels(_root(waterfall(USER_PATH, fmt=fmt, domain=domain, width=222)))
    assert ["".join(el.itertext()) for el in ticks] == labels
    assert _apart_on_canvas(ticks, 222)


def test_edge_tick_labels_anchored_inward_stay_apart():
    # A one-letter label column puts the axis 19 px from the edge: "-1,000.0 pp" anchors
    # inward from there, so its box reaches 30 px further toward the next label.
    steps = [Step("a", 900.0), Step("b", -700.0)]
    fmt = Number(decimals=1, suffix=" pp")
    svg = waterfall(steps, fmt=fmt, domain=(-1000, 1000), total_label="T", width=150)
    assert _apart_on_canvas(_tick_labels(_root(svg)), 150)


@pytest.mark.parametrize(("width", "labels"), [(240, ["$0", "$300,000"]), (200, ["$0"])])
def test_short_vertical_axis_labels_two_ticks_when_both_fit(width, labels):
    # A 20 px value axis fits one evenly spaced tick. "$300,000" needs 43 px: it fits a
    # quarter of 240 px beside the gap but not of 200 px, which keeps the lone "$0".
    steps = [Step("Price", 150_000.0)]
    domain = (-100_000, 300_000)
    svg = waterfall(
        steps, fmt=DOLLARS, domain=domain, orientation="vertical", width=width, height=78
    )
    assert ["".join(el.itertext()) for el in _tick_labels(_root(svg))] == labels


@pytest.mark.parametrize(("width", "fits"), [(120, False), (190, False), (191, True)])
def test_width_must_leave_a_label_glyph(width, fits):
    # "+1,200,000,000.00" needs 120.2 px; a label needs one 6.6 px glyph plus an 8 px gap,
    # beside a 25% plot and 4 px insets: 0.75 * width - 8 >= 134.8 from width 191.
    steps = [Step("a", 1.2e9)]
    if fits:
        root = _root(waterfall(steps, fmt=Number(), width=width))
        assert "a" in _texts(root)
    else:
        with pytest.raises(SpecError, match="width"):
            waterfall(steps, fmt=Number(), width=width)


def test_observed_total_is_a_single_number():
    with pytest.raises(SpecError, match="observed_total"):
        waterfall(USER_PATH, observed_total=[8.4])  # ty: ignore[invalid-argument-type]


def test_small_vertical_height_raises():
    steps = [Step("a", 8.0), Step("b", -12.0)]  # clips past both domain bounds
    with pytest.raises(SpecError, match="height"):
        waterfall(steps, orientation="vertical", domain=(-2, 5), height=86)


def test_fold_label_shows_gross_split_when_it_fits():
    steps = [Step(f"s{i}", v) for i, v in enumerate([4.6, 3.1, -1.9, 1.4, 0.8, -0.3])]
    texts = _texts(_root(waterfall(steps, max_steps=3, fmt=FMT, width=560)))
    assert "3 others +2.2 / -0.3" in texts
    narrow = _texts(_root(waterfall(steps, max_steps=3, fmt=FMT, orientation="vertical")))
    assert "3 others" in narrow


@pytest.mark.parametrize("orientation", ["horizontal", "vertical"])
def test_explicit_height(orientation):
    root = _root(waterfall(USER_PATH, orientation=orientation, height=300))
    assert root.get("height") == "300"


def _payload(svg: str) -> dict:
    return json.loads(_root(svg).attrib["data-ct-tooltip"])


@pytest.mark.parametrize(
    ("orientation", "axis", "past_high", "past_low"),
    [("horizontal", "y", "right", "left"), ("vertical", "x", "above", "below")],
    ids=["horizontal", "vertical"],
)
def test_tooltip_payload(orientation, axis, past_high, past_low):
    steps = [
        Step("Traffic", 5.2),
        Step("Conversion rate", 4.1, interval=(2.9, 5.3)),
        Step("Avg order value", -1.6, interval=(-3.0, 0.2)),
    ]
    assert "data-ct-tooltip" not in waterfall(steps, orientation=orientation, fmt=FMT)
    payload = _payload(waterfall(steps, orientation=orientation, fmt=FMT, tooltip=Tooltip()))
    assert (payload["kind"], payload["axis"], payload["labels"]["x"]) == ("sparkline", axis, "")
    (trace,) = payload["traces"]
    points = trace["points"]
    labels = ["Traffic", "Conversion rate", "Avg order value", "Total change"]
    assert [point["x_text"] for point in points] == labels
    assert [point["x"] for point in points] == [0, 1, 2, 3]
    assert all(point["py"] is None for point in points)
    centres = [point["px"] for point in points]
    assert centres == sorted(set(centres))
    assert [point["value_text"] for point in points] == ["+5.2", "+4.1", "-1.6 · ns", "+7.7"]
    assert [point["status"] for point in points] == ["value"] * 4
    assert (points[0]["lower_text"], points[0]["upper_text"]) == ("Missing", "Missing")
    assert (points[1]["lower_text"], points[1]["upper_text"]) == ("+2.9", "+5.3")
    assert points[1]["extras"] == [["Share of change", "53%"], ["Running total", "+9.3"]]
    assert points[3]["extras"] == []

    clipped = _payload(
        waterfall(steps, orientation=orientation, fmt=FMT, domain=(-2, 6), tooltip=Tooltip())
    )
    statuses = [point["status"] for point in clipped["traces"][0]["points"]]
    assert statuses == ["value", past_high, past_high, past_high]
    below = _payload(
        waterfall([Step("Drop", -5.0)], orientation=orientation, domain=(-2, 2), tooltip=Tooltip())
    )
    assert [point["status"] for point in below["traces"][0]["points"]] == [past_low, past_low]

    balanced = _payload(
        waterfall(
            [Step("Up", 1.0), Step("Down", -1.0)],
            orientation=orientation,
            fmt=FMT,
            tooltip=Tooltip(),
        )
    )
    for point in balanced["traces"][0]["points"]:
        assert "Share of change" not in dict(point["extras"])


def test_tooltip_extras_follow_sorting():
    steps = [Step("A", 1.0), Step("B", -3.0), Step("C", 2.0)]
    payload = _payload(
        waterfall(
            steps,
            order="magnitude",
            fmt=FMT,
            tooltip=Tooltip(),
            tooltip_values=[TooltipValues("n", [10, 20, 30])],
        )
    )
    points = payload["traces"][0]["points"]
    assert [point["x_text"] for point in points] == ["B", "C", "A", "Total change"]
    assert [dict(point["extras"]).get("n") for point in points] == ["20", "30", "10", None]


def test_fold_tooltip_lists_members():
    steps = [Step("A", 5.0), Step("B", 3.0), Step("C", 1.0), Step("D", -0.5)]
    payload = _payload(
        waterfall(
            steps,
            max_steps=2,
            fmt=FMT,
            tooltip=Tooltip(),
            tooltip_values=[TooltipValues("n", [10, 20, 30, 40])],
        )
    )
    fold = payload["traces"][0]["points"][2]
    assert fold["x_text"] == "2 others"
    assert fold["extras"] == [
        ["Share of change", "6%"],
        ["Running total", "+8.5"],
        ["C", "+1.0"],
        ["D", "-0.5"],
    ]


def test_tooltip_values_without_tooltip_raises():
    from coeftable.cards import Waterfall

    extras = [TooltipValues("n", [10, 20, 30])]
    with pytest.raises(SpecError, match="tooltip"):
        waterfall(USER_PATH, tooltip_values=extras)
    with pytest.raises(SpecError, match="Tooltip"):
        Waterfall(data=USER_PATH, tooltip_values=extras)
    with pytest.raises(SpecError, match="expected 3"):
        waterfall(USER_PATH, tooltip=Tooltip(), tooltip_values=[TooltipValues("n", [1, 2])])
