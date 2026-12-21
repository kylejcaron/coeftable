"""Rendering tests for waterfall plots."""

from xml.etree import ElementTree as ET

import pytest

from coeftable.errors import SpecError
from coeftable.format import Number
from coeftable.plots import Level, Step, waterfall
from coeftable.theme import DEFAULT

pytestmark = pytest.mark.integration

FMT = Number(decimals=1)
USER_PATH = [Step("Traffic", 5.2), Step("Conversion rate", 4.1), Step("Avg order value", -1.6)]


def _root(svg: str) -> ET.Element:
    return ET.fromstring(svg)  # noqa: S314 - generated SVG


def _classed(root: ET.Element, name: str) -> list[ET.Element]:
    return [el for el in root.iter() if name in el.get("class", "").split()]


def _texts(root: ET.Element) -> list[str]:
    return ["".join(el.itertext()) for el in root.iter() if el.tag.endswith("}text")]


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
