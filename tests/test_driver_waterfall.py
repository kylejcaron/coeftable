"""Tests for `DriverWaterfall`: one driver-tree breakout drawn as a waterfall card.

Every fixture uses hand-computed numbers, as in `tests/test_driver_tree.py`; where
the builder must agree with `DriverTree`, the tree itself is the oracle.
"""

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from typing import Any
from xml.etree import ElementTree as ET

import pytest

from coeftable.cards import DEFAULT_CHROME, Card
from coeftable.cards.adornments import Badge, InlineSvg
from coeftable.cards.regions import Metric
from coeftable.errors import SpecError
from coeftable.format import Format, Number, Percent, _signed
from coeftable.graph import DriverTree, DriverWaterfall
from coeftable.graph.breakout import Breakout, Op
from coeftable.graph.driver_tree import _compute_contributions, _own_change_subtitle, _Topology
from coeftable.graph.honesty import RESIDUAL_WARN, combined_identity_gap
from coeftable.graph.timeline import default_period_label
from coeftable.graph.waterfall import Units, _bridge
from coeftable.plots import Step, waterfall
from coeftable.tooltips import Tooltip, TooltipValues
from coeftable.waterfall import Bar, layout_waterfall

_FMT = Percent(decimals=1)
_USABLE = 560 - 2 * (DEFAULT_CHROME.padding + DEFAULT_CHROME.border_width)

type _Series = dict[str, tuple[float, ...]]
type _Case = tuple[_Series, dict[str, str], str, Breakout, tuple[float, ...]]


def _noisy(op: Op | None = "+") -> _Case:
    """One clean grower and one noisy-flat child (`DriverTree`'s pinned honesty fixture)."""
    child1 = (200.0, 210.0, 220.0, 230.0, 240.0, 250.0)
    child2 = (100.0, 108.0, 94.0, 106.0, 97.0, 101.0)
    parent = tuple(a + b for a, b in zip(child1, child2, strict=True))
    series = {"combo": parent, "child1": child1, "child2": child2}
    titles = {"combo": "Combo", "child1": "Child1", "child2": "Child2"}
    breakout = Breakout(key="split", label="by split", op=op, children=("child1", "child2"))
    return series, titles, "combo", breakout, (0.0, 1.0, 2.0, 3.0, 4.0, 5.0)


def _short(op: Op | None = "+") -> _Case:
    """An additive split ~8% short of its parent, so the tree injects a residual.

    paid 600 -> 645 is +4.5 pp of spend's 1000; organic 320 -> 345 is +2.5 pp; spend
    moved +8.1%, leaving +1.1 pp unattributed.
    """
    series: _Series = {
        "spend": (1000.0, 1040.0, 1081.0),
        "paid": (600.0, 622.0, 645.0),
        "organic": (320.0, 332.0, 345.0),
    }
    titles = {"spend": "Spend", "paid": "Paid", "organic": "Organic"}
    breakout = Breakout(key="channel", label="by channel", op=op, children=("paid", "organic"))
    return series, titles, "spend", breakout, (0.0, 1.0, 2.0)


def _small_gap() -> _Case:
    """A split within 0.4% of its parent's level that overstates the change by 0.4 pp."""
    series: _Series = {
        "p": (1000.0, 1001.0, 1002.0),
        "a": (600.0, 602.0, 604.0),
        "b": (396.0, 397.0, 398.0),
    }
    titles = {"p": "Parent", "a": "A", "b": "B"}
    breakout = Breakout(key="k", label="by k", op="+", children=("a", "b"))
    return series, titles, "p", breakout, (0.0, 1.0, 2.0)


def _mult_gap(op: Op | None = "x") -> _Case:
    """A product ~10% short of its parent at the first endpoint: the tree badges it."""
    series: _Series = {
        "rev2": (100.0, 120.0, 144.0),
        "childA": (10.0, 11.0, 12.0),
        "childB": (9.0, 10.0, 11.0),
    }
    titles = {"rev2": "Rev2", "childA": "ChildA", "childB": "ChildB"}
    breakout = Breakout(key="factors", label="by factors", op=op, children=("childA", "childB"))
    return series, titles, "rev2", breakout, (0.0, 1.0, 2.0)


def _exact_product(op: Op | None = "x") -> _Case:
    """revenue = users * aov at every observation."""
    series: _Series = {
        "revenue": (1000.0, 1071.0, 1144.0, 1219.0),
        "users": (100.0, 105.0, 110.0, 115.0),
        "aov": (10.0, 10.2, 10.4, 10.6),
    }
    titles = {"revenue": "Revenue", "users": "Users", "aov": "AOV"}
    breakout = Breakout(key="drivers", label="by drivers", op=op, children=("users", "aov"))
    return series, titles, "revenue", breakout, (0.0, 1.0, 2.0, 3.0)


def _two_point(parent, children, op: Op) -> _Case:
    """A two-observation bridge over children named a, b, c, ..."""
    names = "abcdefgh"[: len(children)]
    series = {"p": tuple(parent)} | {
        name: tuple(child) for name, child in zip(names, children, strict=True)
    }
    titles = {"p": "Parent"} | {name: name.upper() for name in names}
    breakout = Breakout(key="k", label="by k", op=op, children=tuple(names))
    return series, titles, "p", breakout, (0.0, 1.0)


def _quarter(index: float) -> str:
    return f"Q{int(index) + 1}"


def _bars(
    case: _Case,
    *,
    fmt: Format = _FMT,
    units: Units = "percent",
    period_label: Callable[[float], str] = default_period_label,
    subtotals: Mapping[str, str] | None = None,
    intervals: Mapping[str, tuple[float, float]] | None = None,
    samples: Mapping[str, tuple[Sequence[float], Sequence[float]]] | None = None,
) -> tuple[Bar, ...]:
    """Lay out the builder's decomposition the way `DriverWaterfall` hands it on."""
    series, titles, parent, breakout, x = case
    bridge = _bridge(
        series,
        titles,
        parent,
        breakout,
        x,
        units=units,
        subtotals=subtotals or {},
        order="given",
        max_steps=None,
        intervals=intervals,
        samples=samples,
        direction="higher_is_better",
        period_label=period_label,
    )
    layout = layout_waterfall(
        bridge.entries,
        fmt=fmt,
        observed_total=bridge.observed_total,
        residual_label="Unattributed",
        start=bridge.start,
    )
    return layout.bars


def _card(case: _Case, fmt: Format = _FMT, **kwargs: Any) -> Card:
    series, titles, parent, breakout, x = case
    return DriverWaterfall(series, titles, parent, breakout, fmt, x, **kwargs)


def _svg(card: Card) -> str:
    (plot,) = (item for item in card.content if isinstance(item, InlineSvg))
    return plot.svg


def _texts(svg: str) -> list[str]:
    root = ET.fromstring(svg)  # noqa: S314 - generated SVG
    return ["".join(el.itertext()) for el in root.iter() if el.tag.endswith("}text")]


def _payload(svg: str) -> dict:
    root = ET.fromstring(svg)  # noqa: S314 - generated SVG
    return json.loads(root.attrib["data-ct-tooltip"])


def _badges(content: Sequence[object], role: str) -> list[str]:
    return [item.text for item in content if isinstance(item, Badge) and item.role == role]


_PARITY = {
    "plus": (lambda: _noisy("+"), "+"),
    "times": (lambda: _mult_gap("x"), "x"),
    "plus_small_gap": (_small_gap, "+"),
    "plus_op_none": (lambda: _short(None), "+"),
    "times_op_none": (lambda: _exact_product(None), "x"),
}


@pytest.mark.parametrize("name", list(_PARITY))
def test_parity_with_driver_tree(name):
    factory, op = _PARITY[name]
    case = factory()
    series, titles, parent, breakout, x = case
    report = DriverTree(series, titles, {parent: (breakout,)}, _FMT, x)
    wires = {wire.dst: wire for wire in report.graph.wires if wire.src == parent}
    tree_card = dict(report.graph.nodes)[parent]
    resolved = replace(breakout, op=op)
    topology = _Topology(parents=(parent,), breakout_map={parent: (resolved,)})
    expected = _compute_contributions(topology, dict(series), {})

    bars = _bars(case)
    steps = [bar for bar in bars if bar.kind == "step"]
    card = _card(case)
    texts = _texts(_svg(card))

    children = breakout.children
    assert [bar.label for bar in steps] == [titles[child] for child in children]
    assert [bar.value for bar in steps] == pytest.approx([expected[(parent, c)] for c in children])
    assert [bar.role for bar in steps] == [wires[child].label_role for child in children]
    for child in children:
        assert wires[child].label in texts
    assert _badges(card.content, "unfavorable") == _badges(tree_card.content, "unfavorable")
    assert _badges(card.content, "neutral") == _badges(tree_card.content, "neutral")

    # The tree's injected residual is the waterfall's "Unattributed" step.
    residuals = [bar for bar in bars if bar.kind == "residual"]
    tree_residuals = [wire for dst, wire in wires.items() if dst not in children]
    assert len(residuals) == len(tree_residuals)
    for bar, wire in zip(residuals, tree_residuals, strict=True):
        assert bar.label == "Unattributed"
        assert wire.label == f"{_signed(_FMT, bar.value)} \u00b7 ns"


def test_the_tree_and_the_waterfall_mute_drift_but_not_growth_or_a_jump():
    # Email wanders to +10% by changes of up to 3% either way, search grows steadily by 2%,
    # and referrals bounce around 50, then around 75.
    email = (100.0, 102.0, 104.0, 103.0, 102.0, 105.0, 108.0, 107.0, 109.0, 108.0, 110.0)
    search = (200.0, 204.0, 208.0, 212.0, 217.0, 221.0, 225.0, 230.0, 234.0, 239.0, 244.0)
    referrals = (50.0, 51.0, 49.5, 50.5, 50.0, 49.0, 75.0, 76.0, 74.5, 75.5, 75.0)
    parent = tuple(map(sum, zip(email, search, referrals, strict=True)))
    series: _Series = {"p": parent, "email": email, "search": search, "referrals": referrals}
    titles = {node: node.title() for node in series}
    breakout = Breakout(key="k", label="by k", op="+", children=("email", "search", "referrals"))
    case = (series, titles, "p", breakout, tuple(range(11)))
    report = DriverTree(series, titles, {"p": (breakout,)}, _FMT, case[-1])
    muted = {wire.dst: "\u00b7 ns" in (wire.label or "") for wire in report.graph.wires}
    assert muted == {"email": True, "search": False, "referrals": False}
    steps = [bar for bar in _bars(case) if bar.kind == "step"]
    assert [bar.role == "inconclusive" for bar in steps] == [True, False, False]


def test_short_fixture_residual_is_hand_computed():
    bars = _bars(_short())
    assert [(bar.kind, bar.label) for bar in bars] == [
        ("step", "Paid"),
        ("step", "Organic"),
        ("residual", "Unattributed"),
        ("total", "Total change"),
    ]
    assert [bar.value for bar in bars] == pytest.approx([4.5, 2.5, 1.1, 8.1])


def test_builder_svg_matches_emitter():
    card = _card(_short(), orientation="vertical", total_label="Net change")
    # Both children grow steadily enough that their own intervals exclude zero.
    steps = [Step("Paid", 4.5, role="favorable"), Step("Organic", 2.5, role="favorable")]
    expected = waterfall(
        steps,
        observed_total=8.1,
        residual_label="Unattributed",
        orientation="vertical",
        total_label="Net change",
        fmt=_FMT,
        width=_USABLE,
    )
    assert _svg(card) == expected


def test_small_additive_gap_becomes_residual():
    # Children explain spend to within 0.4% of its level, yet their +0.3 pp each
    # overshoot the parent's +0.2% by 0.4 pp.
    case = _two_point((1000.0, 1002.0), [(500.0, 503.0), (496.0, 499.0)], "+")
    series, _, _, _, _ = case
    assert combined_identity_gap(series["p"], [series["a"], series["b"]], "+") <= RESIDUAL_WARN
    bars = _bars(case)
    assert [bar.kind for bar in bars] == ["step", "step", "residual", "total"]
    assert bars[2].label == "Unattributed"
    assert [bar.value for bar in bars] == pytest.approx([0.3, 0.3, -0.4, 0.2])
    texts = _texts(_svg(_card(case)))
    assert "Unattributed" in texts
    assert "-0.4%" in texts


def test_cent_rounding_draws_no_residual():
    # Children change by 4.002 and 5.994 against the parent's 10: a 0.004 gap.
    case = _two_point((100.0, 110.0), [(60.0, 64.002), (40.0, 45.994)], "+")
    bars = _bars(case, fmt=Number(decimals=2), units="absolute")
    assert [bar.kind for bar in bars] == ["step", "step", "total"]
    assert "Unattributed" not in _texts(
        _svg(_card(case, fmt=Number(decimals=2), units="absolute"))
    )


@pytest.mark.parametrize(
    ("op", "parent", "children", "values"),
    [
        # 4 / 100 and 6 / 100 of the parent's start.
        ("+", (100.0, 110.0), [(60.0, 64.0), (40.0, 46.0)], (4.0, 6.0)),
        # 10 * 10 = 100, 11 * 11 = 121; equal log shares of +21%.
        ("x", (100.0, 121.0), [(10.0, 11.0), (10.0, 11.0)], (10.5, 10.5)),
    ],
    ids=["plus", "times"],
)
def test_two_point(op, parent, children, values):
    bars = _bars(_two_point(parent, children, op))
    assert [bar.value for bar in bars if bar.kind == "step"] == pytest.approx(values)
    assert bars[-1].value == pytest.approx(sum(values))


def test_two_point_roles_follow_each_childs_own_change():
    case = _two_point((100.0, 84.0), [(60.0, 64.0), (40.0, 20.0)], "+")
    assert [bar.role for bar in _bars(case) if bar.kind == "step"] == [
        "favorable",
        "unfavorable",
    ]


def test_units():
    # +: absolute steps are each child's own level change.
    plus = _two_point((200.0, 220.0), [(120.0, 128.0), (80.0, 92.0)], "+")
    bars = _bars(plus, units="absolute")
    assert [bar.value for bar in bars] == pytest.approx([8.0, 12.0, 20.0])

    # x, exact: 20 * 10 = 200 and 22 * 11 = 242; +10.5 pp each of a 200 start is 21.
    product = _two_point((200.0, 242.0), [(20.0, 22.0), (10.0, 11.0)], "x")
    bars = _bars(product, units="absolute")
    assert [bar.value for bar in bars] == pytest.approx([21.0, 21.0, 42.0])

    # Level axis: from the parent's first level to its last.
    bars = _bars(product, units="level", period_label=_quarter)
    assert [(bar.kind, bar.label) for bar in bars] == [
        ("level_start", "Q1"),
        ("step", "A"),
        ("step", "B"),
        ("level_end", "Q2"),
    ]
    assert [bar.value for bar in bars] == pytest.approx([200.0, 21.0, 21.0, 242.0])

    # Inexact x within RESIDUAL_WARN: the end is start + total (the identity-implied
    # +21), not the parent's observed 121.5.
    inexact = _two_point((100.0, 121.5), [(10.0, 11.0), (10.0, 11.0)], "x")
    series, _, _, _, _ = inexact
    assert combined_identity_gap(series["p"], [series["a"], series["b"]], "x") <= RESIDUAL_WARN
    bars = _bars(inexact, units="level", period_label=_quarter)
    assert bars[0].value == 100.0
    assert bars[-1].value == pytest.approx(121.0)

    # The card itself draws the level bridge, start and end bars named by period.
    card = _card(
        product, fmt=Number(decimals=1), units="level", period_label=_quarter, tooltip=Tooltip()
    )
    points = {
        point["x_text"]: point["value_text"]
        for point in _payload(_svg(card))["traces"][0]["points"]
    }
    assert (points["Q1"], points["Q2"]) == ("200.0", "242.0")


def test_intervals_judge_their_own_child_and_others_keep_the_tree_role():
    # The tree calls child2 (+0.3 pp, noisy) inconclusive and child1 (+16.7 pp) favorable.
    case = _noisy()
    full = {"child1": (10.0, 20.0), "child2": (0.1, 0.5)}
    steps = [bar for bar in _bars(case, intervals=full) if bar.kind == "step"]
    assert [bar.role for bar in steps] == ["favorable", "favorable"]
    root = ET.fromstring(_svg(_card(case, intervals=full)))  # noqa: S314 - generated SVG
    assert len([el for el in root.iter() if el.get("class") == "ct-wf-whisker"]) == 2

    partial = {"child1": (-1.0, 30.0)}
    steps = [bar for bar in _bars(case, intervals=partial) if bar.kind == "step"]
    # child1's interval spans zero; child2 has none, so it keeps the tree's verdict.
    assert [bar.role for bar in steps] == ["inconclusive", "inconclusive"]
    texts = _texts(_svg(_card(case, intervals=partial)))
    assert "+16.7% \u00b7 ns" in texts
    assert "+0.3% \u00b7 ns" in texts


def test_subtotals_and_tooltips():
    case = _two_point((100.0, 112.0), [(60.0, 64.0), (40.0, 43.0), (0.0, 5.0)], "+")
    bars = _bars(case, subtotals={"Funnel": "a", "Mid": "b"})
    assert [(bar.kind, bar.label) for bar in bars] == [
        ("step", "A"),
        ("subtotal", "Funnel"),
        ("step", "B"),
        ("subtotal", "Mid"),
        ("step", "C"),
        ("total", "Total change"),
    ]
    assert [bars[1].value, bars[3].value] == pytest.approx([4.0, 7.0])

    note = TooltipValues("Note", ("x", "y", "z"))
    card = _card(case, tooltip=Tooltip(), tooltip_values=(note,))
    payload = _payload(_svg(card))
    assert payload["labels"]["value"] == "Contribution"
    points = [point for point in payload["traces"][0]["points"] if point["x_text"] in "ABC"]
    series = case[0]
    own = [_own_change_subtitle(series[name], Percent(decimals=1)) for name in "abc"]
    assert own[2] is None  # c starts at 0: no percent change
    for point, text, extra in zip(points, own, "xyz", strict=True):
        labels = [label for label, _ in point["extras"]]
        assert labels[-2:] == ["Own change", "Note"]
        assert point["extras"][-2:] == [["Own change", text or "\u2014"], ["Note", extra]]

    by_id = TooltipValues("Note", {"c": "z", "a": "x", "b": "y"})
    assert _svg(_card(case, tooltip=Tooltip(), tooltip_values=(by_id,))) == _svg(card)

    named = _payload(_svg(_card(case, tooltip=Tooltip(value_label="pp"))))
    assert named["labels"]["value"] == "pp"

    with pytest.raises(SpecError, match="tooltip_values"):
        _card(case, tooltip=Tooltip(), tooltip_values=(TooltipValues("Note", ("x", "y")),))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"subtotals": {"Funnel": "nope"}},
        {"subtotals": {"Funnel": "c"}},
        {"subtotals": {"Funnel": "a"}, "order": "magnitude"},
        {"subtotals": {"Funnel": "a"}, "max_steps": 2},
    ],
    ids=["unknown_child", "last_child", "magnitude_order", "max_steps"],
)
def test_subtotals_refused_where_they_cannot_draw(kwargs):
    case = _two_point((100.0, 112.0), [(60.0, 64.0), (40.0, 43.0), (0.0, 5.0)], "+")
    with pytest.raises(SpecError, match=r"^DriverWaterfall\.subtotals"):
        _card(case, **kwargs)


def test_card_header():
    card = _card(_two_point((100.0, 110.0), [(60.0, 64.0), (40.0, 46.0)], "+"))
    assert card.title == "Parent"
    assert card.subtitle == "100.0 \u2192 110.0 \u00b7 W1 \u2192 W2"
    (metric,) = (item for item in card.content if isinstance(item, Metric))
    assert metric.fmt(metric.value) == "+10.0%"
    assert _badges(card.content, "neutral") == ["+ slice"]

    negative = _card(_two_point((-100.0, -90.0), [(-60.0, -55.0), (-40.0, -35.0)], "+"))
    assert not [item for item in negative.content if isinstance(item, Metric)]

    gapped = _card(_mult_gap())
    assert _badges(gapped.content, "neutral") == ["\u00d7 decomposition"]
    assert _badges(gapped.content, "unfavorable") == ["factors gap 10%"]
    root = ET.fromstring(_svg(gapped))  # noqa: S314 - generated SVG
    kinds = [el.get("data-kind") for el in root.iter() if el.get("data-kind")]
    assert "residual" not in kinds
    assert "Unattributed" not in _texts(_svg(gapped))


def test_level_fmt_mapping_uses_the_parents_format():
    # A mapping made for a whole tree also names nodes outside this breakout.
    level_fmt = {"p": Number(decimals=0, prefix="$"), "a": Number(), "elsewhere": Number()}
    case = _two_point((100.0, 110.0), [(60.0, 64.0), (40.0, 46.0)], "+")
    assert _card(case, level_fmt=level_fmt).subtitle == "$100 \u2192 $110 \u00b7 W1 \u2192 W2"
    # Left out of the mapping, the parent takes the default.
    del level_fmt["p"]
    assert _card(case, level_fmt=level_fmt).subtitle == "100.0 \u2192 110.0 \u00b7 W1 \u2192 W2"


def test_a_small_parent_gets_enough_decimals_by_default():
    case = _two_point((0.030, 0.031), [(0.010, 0.011), (0.020, 0.020)], "+")
    assert _card(case).subtitle == "0.0300 \u2192 0.0310 \u00b7 W1 \u2192 W2"


def _constant_draws(case: _Case, count: int = 50) -> dict[str, tuple[list[float], list[float]]]:
    """Every node's observed first and last level, repeated as `count` joint draws."""
    series, _, parent, breakout, _ = case
    return {
        node: ([series[node][0]] * count, [series[node][-1]] * count)
        for node in (parent, *breakout.children)
    }


@pytest.mark.parametrize(
    ("factory", "units"),
    [
        (_short, "percent"),
        (_short, "absolute"),
        (_short, "level"),
        (_mult_gap, "percent"),
        (_mult_gap, "absolute"),
        (_exact_product, "level"),
    ],
    ids=["plus", "plus_absolute", "plus_level", "times", "times_absolute", "times_level"],
)
def test_constant_draws_match_point_path(factory, units):
    case = factory()
    point = _bars(case, units=units)
    drawn = _bars(case, units=units, samples=_constant_draws(case))
    assert [(bar.kind, bar.label) for bar in drawn] == [(bar.kind, bar.label) for bar in point]
    assert [bar.value for bar in drawn] == pytest.approx([bar.value for bar in point])
    for bar in drawn:
        if bar.kind == "level_start":
            continue
        assert bar.interval is not None
        assert bar.interval[0] == pytest.approx(bar.interval[1])


type _Samples = dict[str, tuple[tuple[float, ...], tuple[float, ...]]]


def _drawn_plus() -> tuple[_Case, _Samples]:
    """A two-point ``+`` split with four joint draws of each node's endpoints.

    Draw 3's parent ends one above its children's sum, so it alone has a gap.
    """
    case = _two_point((100.0, 110.0), [(60.0, 64.0), (40.0, 46.0)], "+")
    samples: _Samples = {
        "p": ((100.0, 200.0, 100.0, 50.0), (110.0, 220.0, 112.0, 55.0)),
        "a": ((60.0, 120.0, 60.0, 30.0), (64.0, 128.0, 66.0, 32.0)),
        "b": ((40.0, 80.0, 40.0, 20.0), (46.0, 92.0, 46.0, 22.0)),
    }
    return case, samples


def test_draw_bars_are_means():
    case, samples = _drawn_plus()
    bars = _bars(case, samples=samples)
    assert [(bar.kind, bar.label) for bar in bars] == [
        ("step", "A"),
        ("step", "B"),
        ("residual", "Unattributed"),
        ("total", "Total change"),
    ]
    # A: 4, 4, 6, 4 pp; B: 6, 6, 6, 4 pp; parent: +10, +10, +12, +10%, so the
    # residual is 0, 0, 0, +2 pp.
    assert [bar.value for bar in bars] == pytest.approx([4.5, 5.5, 0.5, 10.5])
    # 90% whiskers: the 5% and 95% draws, re-centred on the running total.
    assert [bound for bar in bars for bound in bar.interval or ()] == pytest.approx(
        [4.0, 6.0, 8.5, 10.5, 10.0, 12.0, 10.0, 12.0]
    )

    # Absolute: each draw scales by its own parent start, so A's steps are its level
    # changes 4, 8, 6, 2 (not 4, 4, 6, 4 at the observed start of 100).
    bars = _bars(case, units="absolute", samples=samples)
    assert [bar.value for bar in bars] == pytest.approx([5.0, 6.5, 0.25, 11.75])
    assert bars[0].interval == pytest.approx((2.0, 8.0))

    card = _card(case, samples=samples)
    root = ET.fromstring(_svg(card))  # noqa: S314 - generated SVG
    assert len([el for el in root.iter() if el.get("class") == "ct-wf-whisker"]) == 4
    assert "90% interval" in "".join(root.itertext())


def test_identity_decision_fixed_by_observed_series():
    children = {"a": ((10.0,) * 4, (11.0,) * 4), "b": ((10.0,) * 4, (11.0,) * 4)}

    # The observed product is exact, so every draw takes the identity-implied +21%,
    # split evenly, even draws whose parent misses the product by 9% and 11%.
    holds = _two_point((100.0, 121.0), [(10.0, 11.0), (10.0, 11.0)], "x")
    ends = (121.0, 133.1, 108.9, 121.0)
    for end in (133.1, 108.9):
        assert combined_identity_gap((100.0, end), [(10.0, 11.0)] * 2, "x") > RESIDUAL_WARN
    bars = _bars(holds, samples={"p": ((100.0,) * 4, ends)} | children)
    assert [bar.value for bar in bars] == pytest.approx([10.5, 10.5, 21.0])

    # The observed parent misses by 7%, so every draw spreads its own parent change,
    # even though each draw's 121.5 is within RESIDUAL_WARN of the product.
    misses = _two_point((100.0, 130.0), [(10.0, 11.0), (10.0, 11.0)], "x")
    assert combined_identity_gap((100.0, 121.5), [(10.0, 11.0)] * 2, "x") <= RESIDUAL_WARN
    bars = _bars(misses, samples={"p": ((100.0,) * 4, (121.5,) * 4)} | children)
    assert [bar.value for bar in bars] == pytest.approx([10.75, 10.75, 21.5])


def _without(samples: dict, node: str) -> dict:
    return {key: value for key, value in samples.items() if key != node}


@pytest.mark.parametrize(
    ("op", "edit", "kwargs", "match"),
    [
        ("+", lambda s: _without(s, "b"), {}, r"samples is missing \['b'\]"),
        ("+", lambda s: _without(s, "p"), {}, r"samples is missing \['p'\]"),
        ("+", lambda s: s | {"a": ((60.0,) * 3, (64.0,) * 4)}, {}, "same number of draws"),
        ("+", lambda s: s | {"b": ((40.0,) * 3, (46.0,) * 3)}, {}, "same number of draws"),
        (
            "+",
            lambda s: s | {"a": ((60.0,) * 4, (64.0, float("nan"), 64.0, 64.0))},
            {},
            r"\['a'\]\[1\]\[1\] must be a finite",
        ),
        (
            "+",
            lambda s: s | {"p": ((100.0, 0.0, 100.0, 100.0), (110.0,) * 4)},
            {},
            r"\['p'\] start draw 1 is 0",
        ),
        ("+", lambda s: s | {"a": (60.0, 64.0)}, {}, r"samples\['a'\]\[0\] must be a sequence"),
        (
            "x",
            lambda s: s | {"b": ((10.0,) * 4, (10.0, 10.0, -1.0, 10.0))},
            {},
            r"samples\['b'\] draw 2 must be positive",
        ),
        (
            "x",
            lambda s: s | {"p": ((0.0, 100.0, 100.0, 100.0), (110.0,) * 4)},
            {},
            r"samples\['p'\] draw 0 must be positive",
        ),
        ("+", lambda s: s, {"intervals": {"a": (1.0, 2.0)}}, "cannot be combined"),
        ("+", lambda s: s, {"total_interval": (1.0, 2.0)}, "cannot be combined"),
        ("+", lambda s: [("p", s["p"])], {}, "samples must be a mapping or a long dataframe"),
    ],
    ids=[
        "missing_child",
        "missing_parent",
        "unequal_endpoints",
        "unequal_nodes",
        "non_finite",
        "zero_plus_parent_start",
        "not_a_pair",
        "non_positive_times_child",
        "non_positive_times_parent",
        "with_intervals",
        "with_total_interval",
        "not_a_mapping",
    ],
)
def test_draw_validation(op, edit, kwargs, match):
    children = [(60.0, 64.0), (40.0, 46.0)] if op == "+" else [(10.0, 11.0), (10.0, 10.0)]
    case = _two_point((100.0, 110.0), children, op)
    samples = {node: tuple((value,) * 4 for value in levels) for node, levels in case[0].items()}
    with pytest.raises(SpecError, match=match):
        _card(case, samples=edit(samples), **kwargs)


def _broken() -> _Case:
    """A + B is exactly 55% of the parent at every point: under 80% explained."""
    series: _Series = {
        "weak": (100.0, 110.0, 121.0),
        "a": (30.0, 33.0, 36.3),
        "b": (25.0, 27.5, 30.25),
    }
    titles = {"weak": "Weak Metric", "a": "A", "b": "B"}
    breakout = Breakout("split", "by split", op="+", children=("a", "b"))
    return series, titles, "weak", breakout, (0.0, 1.0, 2.0)


def _ambiguous() -> _Case:
    """The `_broken` split with its operator left to inference: neither reading fits."""
    series, titles, parent, breakout, x = _broken()
    return series, titles, parent, replace(breakout, op=None), x


def _signed_product() -> _Case:
    """parent = a * b exactly, but the parent dips negative, so it has no log change."""
    series: _Series = {"p": (10.0, -1.0, 12.0), "a": (5.0, 1.0, 4.0), "b": (2.0, -1.0, 3.0)}
    titles = {"p": "P", "a": "A", "b": "B"}
    return series, titles, "p", Breakout("k", "by k", op="x", children=("a", "b")), (0.0, 1.0, 2.0)


def _missing_child() -> _Case:
    series, titles, parent, breakout, x = _short()
    del series["organic"]
    return series, titles, parent, breakout, x


_ERRORS = {
    "residual_fail": _broken,
    "signed_times_parent": _signed_product,
    "ambiguous_op": _ambiguous,
    "missing_child": _missing_child,
}


def _message(build: Callable[[], object]) -> str:
    with pytest.raises(SpecError) as info:
        build()
    return str(info.value)


@pytest.mark.parametrize("name", list(_ERRORS))
def test_shared_errors_match_driver_tree(name):
    series, titles, parent, breakout, x = _ERRORS[name]()
    tree = _message(lambda: DriverTree(series, titles, {parent: (breakout,)}, _FMT, x))
    builder = _message(lambda: DriverWaterfall(series, titles, parent, breakout, _FMT, x))
    assert builder == tree


def test_one_observation_names_driver_waterfall_x():
    case = _two_point((100.0,), [(60.0,), (40.0,)], "+")
    series, titles, parent, breakout, _ = case
    message = _message(lambda: DriverWaterfall(series, titles, parent, breakout, _FMT, (0.0,)))
    assert message.startswith("DriverWaterfall.x")
