"""End-to-end tests for the `DriverTree` composition-root entry point.

Every fixture uses real, hand-computed numbers: identity gaps, coverage
percentages, and correlations are worked out by hand (or verified against
`coeftable.graph.honesty`'s own pure functions) rather than asserted against
whatever the implementation happens to emit.
"""

import math
import re
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import pytest

from coeftable._svg_layout import _projector
from coeftable.cards.adornments import Callout, InlineSvg, TextBlock
from coeftable.cards.chrome import DEFAULT_CHROME, CardChrome, line_height
from coeftable.cards.measure import _budget, text_line_plan
from coeftable.cards.regions import Metric, Trend
from coeftable.errors import SpecError
from coeftable.format import Number, Percent
from coeftable.graph import DriverTree, GraphReport
from coeftable.graph.breakout import Breakout
from coeftable.graph.driver_tree import (
    _CARD_WIDTH,
    _ROOT_CARD_WIDTH,
    _compute_contributions,
    _has_multiplicative_noise,
    _observed_domain,
    _Topology,
)
from coeftable.graph.honesty import RESIDUAL_WARN, identity_gap, log_ratio
from coeftable.graph.timeline import TimelineEvent, default_period_label

_FMT = Percent(decimals=1)


def _fixture(
    *,
    chrome: CardChrome = DEFAULT_CHROME,
    events: tuple[TimelineEvent, ...] | None = None,
    caption: str | None = None,
    strip_title: str | None = None,
    period_label: Callable[[float], str] = default_period_label,
) -> GraphReport:
    """A two-way revenue switcher (drivers x vs. region +), both exact."""
    x = (0.0, 1.0, 2.0, 3.0)
    titles = {"revenue": "Revenue", "users": "Users", "aov": "AOV", "us": "US", "eu": "EU"}
    series = {
        # revenue = users * aov exactly, and = us + eu exactly: gap 0 both ways.
        "revenue": (1000.0, 1071.0, 1144.0, 1219.0),
        "users": (100.0, 105.0, 110.0, 115.0),
        "aov": (10.0, 10.2, 10.4, 10.6),
        "us": (600.0, 640.0, 680.0, 720.0),
        "eu": (400.0, 431.0, 464.0, 499.0),
    }
    breakouts = {
        "revenue": (
            Breakout(key="drivers", label="by drivers", op="x", children=("users", "aov")),
            Breakout(key="region", label="by region", op="+", children=("us", "eu")),
        )
    }
    if events is None:
        events = (
            TimelineEvent(at=1.0, label="Launch", color="#4C72B0", affects=("revenue", "users")),
        )
    return DriverTree(
        series,
        titles,
        breakouts,
        _FMT,
        x,
        events=events,
        chrome=chrome,
        caption=caption,
        strip_title=strip_title,
        period_label=period_label,
    )


def _noisy_fixture() -> GraphReport:
    """One clean grower and one noisy-flat child (the pinned honesty fixture)."""
    child1 = (200.0, 210.0, 220.0, 230.0, 240.0, 250.0)
    child2 = (100.0, 108.0, 94.0, 106.0, 97.0, 101.0)  # from tests/test_honesty.py
    parent = tuple(a + b for a, b in zip(child1, child2, strict=True))
    x = (0.0, 1.0, 2.0, 3.0, 4.0, 5.0)
    titles = {"combo": "Combo", "child1": "Child1", "child2": "Child2"}
    series = {"combo": parent, "child1": child1, "child2": child2}
    breakouts = {
        "combo": (Breakout(key="split", label="by split", op="+", children=("child1", "child2")),)
    }
    return DriverTree(series, titles, breakouts, _FMT, x)


def _short_fixture(**kwargs: Any) -> GraphReport:
    """Additive split that covers ~92% of its parent (gap ~8%): injects a residual."""
    x = (0.0, 1.0, 2.0)
    titles = {"spend": "Spend", "paid": "Paid", "organic": "Organic"}
    series = {
        "spend": (1000.0, 1040.0, 1081.0),
        "paid": (600.0, 620.0, 645.0),
        "organic": (320.0, 335.0, 345.0),
    }
    # implied = paid + organic = (920, 955, 990); gap = mean(|spend-implied|/spend)
    #   = (80/1000 + 85/1040 + 91/1081) / 3 ≈ 0.0820  (8%, between 0.5% and 20%)
    breakouts = {
        "spend": (
            Breakout(key="channel", label="by channel", op="+", children=("paid", "organic")),
        )
    }
    return DriverTree(series, titles, breakouts, _FMT, x, **kwargs)


@pytest.mark.parametrize(
    ("parent", "first", "fmt", "expected"),
    [
        # The levels miss by at most 0.4%, but the change by 0.4 + 0.2 - 0.2 pp.
        ((1000.0, 1001.0, 1002.0), (600.0, 602.0, 604.0), _FMT, ["-0.4% \u00b7 ns"]),
        ((1000.0, 1001.0, 1002.0), (600.0, 602.0, 604.0), Percent(decimals=0), []),
        # Exact, but the shares sum to the change only up to float rounding.
        ((996.1, 998.3, 1000.7), (600.1, 601.3, 602.7), lambda v: f"{v:.3g}", []),
    ],
    ids=["shows", "formats_as_zero", "float_noise"],
)
def test_a_small_additive_gap_gets_a_residual_when_it_would_show(parent, first, fmt, expected):
    series = {"p": parent, "a": first, "b": (396.0, 397.0, 398.0)}
    report = DriverTree(
        series,
        {node: node.upper() for node in series},
        {"p": (Breakout(key="k", label="by k", op="+", children=("a", "b")),)},
        fmt,
        (0.0, 1.0, 2.0),
    )
    assert [w.label for w in report.graph.wires if w.dst == "resid_p_k"] == expected
    # The level gap would round to a confusing 0%, so the card names the change instead.
    subtitles = [card.subtitle for node, card in report.graph.nodes if node == "resid_p_k"]
    assert subtitles == ["unexplained part of the change"] * len(expected)


def _broken_fixture() -> GraphReport:
    """A + B is exactly 55% of the parent at every point: explains under 80%."""
    x = (0.0, 1.0, 2.0)
    titles = {"weak": "Weak Metric", "a": "A", "b": "B"}
    series = {
        "weak": (100.0, 110.0, 121.0),
        "a": (30.0, 33.0, 36.3),  # exactly 30% of weak at every point
        "b": (25.0, 27.5, 30.25),  # exactly 25% of weak at every point
    }
    breakouts = {"weak": (Breakout(key="split", label="by split", op="+", children=("a", "b")),)}
    return DriverTree(series, titles, breakouts, _FMT, x)


def _mult_gap_fixture() -> GraphReport:
    """A multiplicative split short by ~8.9% on average, ~10% at the start
    endpoint: gap is reported (the larger of the two), never patched."""
    x = (0.0, 1.0, 2.0)
    titles = {"rev2": "Rev2", "childA": "ChildA", "childB": "ChildB"}
    series = {
        "rev2": (100.0, 120.0, 144.0),
        "childA": (10.0, 11.0, 12.0),
        "childB": (9.0, 10.0, 11.0),
    }
    # product = (90, 110, 132); mean gap = mean(|rev2-product|/rev2)
    #   = (10/100 + 10/120 + 12/144) / 3 ≈ 0.0889 (8.9%, between 0.5% and 20%)
    # endpoint gap = max(|100-90|/100, |144-132|/144) = max(0.10, 0.0833) = 0.10
    # combined gap = max(mean, endpoint) = 0.10 (10%): the badge shows the
    # larger, worse-case discrepancy, not the averaged-away smaller one.
    breakouts = {
        "rev2": (
            Breakout(key="factors", label="by factors", op="x", children=("childA", "childB")),
        )
    }
    return DriverTree(series, titles, breakouts, _FMT, x)


def _tradeoff_fixture() -> GraphReport:
    """Two siblings whose weekly log-changes are an exact negative linear pair
    (r=-1), plus a second, unrelated breakout so `combo` is an actual
    switcher: a fixture with only one breakout is never a switcher (see
    `_Topology.switcher_parents`), so it cannot exercise a card hiding with
    its alternative."""
    import math

    a_changes = [0.35, 0.25, 0.3, 0.2]  # steady enough that `a` is not muted
    b_changes = [-0.2 * change - 0.5 for change in a_changes]  # linear in a_changes => r == -1.0
    a = [100.0]
    for change in a_changes:
        a.append(a[-1] * math.exp(change))
    b = [100.0]
    for change in b_changes:
        b.append(b[-1] * math.exp(change))
    parent = tuple(x + y for x, y in zip(a, b, strict=True))
    # `c` and `d` split the same parent evenly, so they move in lockstep with
    # each other (r=1, never a trade-off) and explain `combo` exactly, unlike
    # `a`/`b`'s trade-off pair.
    c = tuple(value / 2.0 for value in parent)
    d = c
    x = (0.0, 1.0, 2.0, 3.0, 4.0)
    titles = {
        "combo": "Combo",
        "a": "A Metric",
        "b": "B Metric",
        "c": "C Metric",
        "d": "D Metric",
    }
    series = {"combo": parent, "a": tuple(a), "b": tuple(b), "c": c, "d": d}
    breakouts = {
        "combo": (
            Breakout(key="split", label="by split", op="+", children=("a", "b")),
            Breakout(key="alt", label="by alt", op="+", children=("c", "d")),
        )
    }
    return DriverTree(series, titles, breakouts, _FMT, x)


def _tradeoff_duplicate_titles_fixture() -> GraphReport:
    """Same trade-off pair as `_tradeoff_fixture`, but `a` and `b` -- the two
    children that actually participate in the trade-off -- share one title.
    A host lookup keyed by title, rather than by id, could resolve that
    shared title back to whichever sibling happens to win the collision;
    `tradeoff_pairs` always returns `a` first here, so `a` must host the
    warning regardless of the duplicate title."""
    import math

    a_changes = [0.35, 0.25, 0.3, 0.2]  # steady enough that `a` is not muted
    b_changes = [-0.2 * change - 0.5 for change in a_changes]  # linear in a_changes => r == -1.0
    a = [100.0]
    for change in a_changes:
        a.append(a[-1] * math.exp(change))
    b = [100.0]
    for change in b_changes:
        b.append(b[-1] * math.exp(change))
    parent = tuple(x + y for x, y in zip(a, b, strict=True))
    x = (0.0, 1.0, 2.0, 3.0, 4.0)
    titles = {"combo": "Combo", "a": "Shared Metric", "b": "Shared Metric"}
    series = {"combo": parent, "a": tuple(a), "b": tuple(b)}
    breakouts = {"combo": (Breakout(key="split", label="by split", op="+", children=("a", "b")),)}
    return DriverTree(series, titles, breakouts, _FMT, x)


def _event_fanout_fixture() -> tuple[GraphReport, TimelineEvent]:
    x = (0.0, 1.0, 2.0)
    titles = {"hub": "Hub", "left": "Left", "right": "Right"}
    series = {"hub": (50.0, 55.0, 60.0), "left": (20.0, 22.0, 24.0), "right": (30.0, 33.0, 36.0)}
    breakouts = {
        "hub": (Breakout(key="split", label="by split", op="+", children=("left", "right")),)
    }
    event = TimelineEvent(
        at=1.0, label="Migration", color="#AA2233", affects=("left",), dash="solid"
    )
    return DriverTree(series, titles, breakouts, _FMT, x, events=(event,)), event


def _nested_fixture() -> GraphReport:
    """`mid` is both a child of the `root` switcher and a switcher itself: nested."""
    titles = {
        "root": "Root",
        "mid": "Mid",
        "leaf1": "Leaf1",
        "mid2": "Mid2",
        "leaf2": "Leaf2",
        "x1": "X1",
        "x2": "X2",
        "x3": "X3",
        "x4": "X4",
    }
    series = {
        "root": (100.0, 110.0, 121.0),
        # `a` = mid + leaf1: exact at every point.
        "mid": (60.0, 66.0, 72.6),
        "leaf1": (40.0, 44.0, 48.4),
        # `b` = mid2 + leaf2: exact at every point.
        "mid2": (70.0, 77.0, 84.7),
        "leaf2": (30.0, 33.0, 36.3),
        # `mid`'s own switcher: `c` = x1 + x2, `d` = x3 + x4, both exact.
        "x1": (36.0, 39.6, 43.56),
        "x2": (24.0, 26.4, 29.04),
        "x3": (42.0, 46.2, 50.82),
        "x4": (18.0, 19.8, 21.78),
    }
    breakouts = {
        "root": (
            Breakout(key="a", label="A", op="+", children=("mid", "leaf1")),
            Breakout(key="b", label="B", op="+", children=("mid2", "leaf2")),
        ),
        "mid": (
            Breakout(key="c", label="C", op="+", children=("x1", "x2")),
            Breakout(key="d", label="D", op="+", children=("x3", "x4")),
        ),
    }
    return DriverTree(series, titles, breakouts, _FMT, (0.0, 1.0, 2.0))


def _orphan_fixture() -> GraphReport:
    """`revenue` switches drivers x vs. region +; `users` (a `drivers` child)
    has its own always-on two-child decomposition. Switching `revenue` away
    from `drivers` must hide `users`' grandchildren too, not just `users`.
    """
    x = (0.0, 1.0, 2.0)
    titles = {
        "revenue": "Revenue",
        "users": "Users",
        "aov": "AOV",
        "us": "US",
        "eu": "EU",
        "new": "New",
        "returning": "Returning",
    }
    series = {
        # revenue = users * aov exactly, and = us + eu exactly: gap 0 both ways.
        "revenue": (1000.0, 1100.0, 1200.0),
        "users": (100.0, 110.0, 120.0),
        "aov": (10.0, 10.0, 10.0),
        "us": (600.0, 660.0, 720.0),
        "eu": (400.0, 440.0, 480.0),
        # users = new + returning exactly: users' own always-on decomposition.
        "new": (60.0, 66.0, 72.0),
        "returning": (40.0, 44.0, 48.0),
    }
    breakouts = {
        "revenue": (
            Breakout(key="drivers", label="by drivers", op="x", children=("users", "aov")),
            Breakout(key="region", label="by region", op="+", children=("us", "eu")),
        ),
        "users": (
            Breakout(key="cohort", label="by cohort", op="+", children=("new", "returning")),
        ),
    }
    return DriverTree(series, titles, breakouts, _FMT, x)


def test_driver_tree_builds_a_report_with_a_timeline_and_switcher():
    report = _fixture()
    assert isinstance(report, GraphReport)
    assert report.measure().graph_top > 0  # strip reserved space
    html = report.as_raw_html()
    assert "<select" in html
    assert "<script" not in html  # zero-JS law


def test_a_switcher_parent_has_no_operator_badge_but_its_options_do():
    """A dropdown's option labels already name each operator; a badge would
    be stuck showing only the default alternative's operator, so a parent
    with two or more alternatives gets none at all.
    """
    html = _fixture().as_raw_html()
    assert re.search(r">\u00d7 decomposition</span>", html) is None
    assert re.search(r">\+ slice</span>", html) is None
    assert "by drivers \u00d7" in html
    assert "by region +" in html


def test_a_single_alternative_parent_still_shows_its_operator_badge():
    """No dropdown, no option labels: the badge is the only place the
    (fixed) operator is stated, so it must render.
    """
    html = _short_fixture().as_raw_html()
    assert re.search(r">\+ slice</span>", html) is not None


def test_an_inconclusive_delta_renders_muted_with_an_ns_marker():
    html = _noisy_fixture().as_raw_html()
    assert html.count("\u00b7 ns") == 1  # exactly the noisy child's own wire


def test_a_short_additive_decomposition_injects_a_residual_child():
    html = _short_fixture().as_raw_html()
    assert "Unattributed" in html
    assert "identity residual (8% of Spend)" in html


def test_a_decomposition_explaining_under_eighty_percent_is_refused():
    with pytest.raises(SpecError, match="explains"):
        _broken_fixture()


def test_a_decomposition_explaining_under_eighty_percent_states_exact_coverage():
    with pytest.raises(SpecError, match=r"explains 55\.0% of 'Weak Metric'"):
        _broken_fixture()


def test_a_multiplicative_gap_is_reported_not_patched():
    html = _mult_gap_fixture().as_raw_html()
    assert "Unattributed" not in html
    assert "gap 10%" in html


def test_anticorrelated_siblings_raise_a_trade_off_callout():
    html = _tradeoff_fixture().as_raw_html()
    assert "trade-off: A Metric \u2194 B Metric" in html


def test_no_caption_renders_by_default():
    report = _fixture()
    card = dict(report.graph.nodes)["revenue"]
    assert not any(isinstance(item, TextBlock) for item in card.content)


def test_a_captionless_root_matches_every_other_cards_width():
    # The root is only widened to fit a caption; with none supplied it must
    # stay the same width as its non-root siblings, not the wider caption
    # allowance.
    report = _fixture()
    cards = dict(report.graph.nodes)
    assert cards["revenue"].width == _CARD_WIDTH
    assert cards["revenue"].width == cards["users"].width


def test_a_captioned_root_is_wider_than_a_captionless_card():
    report = _fixture(caption="a supplied caption")
    cards = dict(report.graph.nodes)
    assert cards["revenue"].width == _ROOT_CARD_WIDTH
    assert cards["revenue"].width > cards["users"].width


def _wide_span_fixture() -> GraphReport:
    """Same identity shape as `_fixture`, but `x` is irregularly spaced with
    a span of 20 units rather than 3: pins a caption's `{periods}` substitution
    to the coordinates' own span, not to `len(x) - 1`."""
    x = (0.0, 10.0, 20.0)
    titles = {"total": "Total", "a": "A", "b": "B"}
    series = {
        "total": (100.0, 110.0, 121.0),
        "a": (60.0, 66.0, 72.6),
        "b": (40.0, 44.0, 48.4),
    }
    breakouts = {"total": (Breakout(key="split", label="by split", op="+", children=("a", "b")),)}
    return DriverTree(series, titles, breakouts, _FMT, x, caption="realized {periods}-week change")


def test_a_captions_periods_placeholder_describes_the_actual_span_not_the_observation_count():
    html = _wide_span_fixture().as_raw_html()
    assert "realized 20-week change" in html
    assert "realized 2-week change" not in html


def _fractional_span_fixture() -> GraphReport:
    """Same identity shape as `_fixture`, but `x` spans a fractional number
    of weeks: exercises `_format_period_count`'s non-whole-number branch,
    which `_wide_span_fixture` (a whole-number span) never touches."""
    x = (0.0, 1.25, 2.5)
    titles = {"total": "Total", "a": "A", "b": "B"}
    series = {
        "total": (100.0, 110.0, 121.0),
        "a": (60.0, 66.0, 72.6),
        "b": (40.0, 44.0, 48.4),
    }
    breakouts = {"total": (Breakout(key="split", label="by split", op="+", children=("a", "b")),)}
    return DriverTree(series, titles, breakouts, _FMT, x, caption="realized {periods}-week change")


def test_a_captions_periods_placeholder_formats_a_fractional_span_without_a_trailing_zero():
    html = _fractional_span_fixture().as_raw_html()
    assert "realized 2.5-week change" in html


def test_a_supplied_caption_renders_verbatim():
    html = _fixture(caption="Ask finance before repeating these numbers.").as_raw_html()
    assert "Ask finance before repeating these numbers." in html


def test_a_supplied_caption_still_substitutes_periods():
    html = _fixture(caption="Covers the last {periods} weeks only.").as_raw_html()
    assert "Covers the last 3 weeks only." in html


def test_a_supplied_caption_with_unrelated_braces_does_not_raise():
    text = "Formula: {a} + {b} is literal text, only {periods} is substituted."
    html = _fixture(caption=text).as_raw_html()
    assert "Formula: {a} + {b} is literal text, only 3 is substituted." in html


def test_the_old_weeks_placeholder_no_longer_substitutes():
    # {weeks} was the pre-cutover spelling; the rename to {periods} is a
    # clean cutover with no back-compat alias, so {weeks} must now survive
    # verbatim in the rendered caption instead of being replaced.
    html = _fixture(caption="Covers the last {weeks} weeks only.").as_raw_html()
    assert "Covers the last {weeks} weeks only." in html


def test_caption_must_be_a_str_or_none():
    with pytest.raises(SpecError, match="caption must be a str or None"):
        _fixture(caption=123)  # ty: ignore[invalid-argument-type]


def test_period_label_must_be_callable():
    with pytest.raises(SpecError, match="period_label must be callable"):
        _fixture(period_label="not callable")  # ty: ignore[invalid-argument-type]


def test_a_custom_period_label_labels_both_the_strip_and_every_card_axis():
    # period_label is the one parameter that makes the report period-neutral:
    # it must reach both the shared timeline strip's ticks/pins and each
    # card's own sparkline axis, so the two agree on notation.
    #
    # Assert against the two surfaces separately rather than against the whole
    # document. A single search over the combined HTML passes as long as either
    # surface is labelled, and the strip only exists here because `_fixture`
    # substitutes a default event when none is passed -- so a search over
    # everything would keep passing if that unrelated default ever changed,
    # silently dropping strip coverage. Pass the event explicitly and pin each
    # surface on its own.
    def month_label(index: float) -> str:
        return f"M{int(index)}"

    event = TimelineEvent(at=1.0, label="launch", color="#c33", affects=("revenue",))
    report = _fixture(period_label=month_label, events=(event,))

    strip = report.header[0]
    assert isinstance(strip, InlineSvg)
    assert re.search(r">M\d+<", strip.svg), "strip ticks must use the custom label"
    assert not re.search(r">W\d+<", strip.svg)
    assert f"{event.label} \u00b7 M1" in strip.svg, "the event pin must use it too"

    cards = report.graph.as_raw_html()
    assert re.search(r">M\d+<", cards), "card axes must use the custom label"
    assert not re.search(r">W\d+<", cards)


def test_an_event_reaches_every_affected_card_and_no_others():
    report, event = _event_fanout_fixture()
    html = report.as_raw_html()
    # One pin on the timeline strip plus one caption on the single affected
    # card ("left"): if the event had also reached "hub" or "right" (or
    # missed "left"), this count would be off.
    assert html.count(event.label) == 2

    graph = report.graph
    node_ids = tuple(node_id for node_id, _ in graph.nodes)
    card_dom_ids = dict(zip(node_ids, graph._compiled.card_dom_ids, strict=True))

    # Derive the pixel the fan-out's sparkline rule must land on from the
    # same projection `coeftable.svg` applies when resolving a `Trend`
    # region: `left`/`right` are non-root cards, so `_CARD_WIDTH` minus
    # `DEFAULT_CHROME`'s padding/border is the usable width `Card` hands
    # every region, and `Trend`'s own endpoint reserve narrows it further.
    usable = _CARD_WIDTH - 2 * (DEFAULT_CHROME.padding + DEFAULT_CHROME.border_width)
    trend_defaults = Trend(x=(0.0,), y=(0.0,), x_domain=(0.0, 1.0), domain=(0.0, 1.0))
    plot_width = usable - trend_defaults.endpoint_width
    inset = trend_defaults.inset
    project = _projector((0.0, 2.0), plot_width, inset)
    expected_x = re.escape(f"{project(event.at):.2f}")
    rule = re.compile(
        rf'<line x1="{expected_x}" y1="[0-9.]+" x2="{expected_x}" y2="[0-9.]+" '
        rf'stroke="{re.escape(event.color)}"'
    )

    def card_html(node_id: str) -> str:
        dom_id = card_dom_ids[node_id]
        start = html.index(f'<div id="{dom_id}"')
        next_start = html.find('<div id="', start + 1)
        return html[start : next_start if next_start != -1 else len(html)]

    # The projected rule shows up in the affected card's own sparkline...
    assert rule.search(card_html("left"))
    # ...and nowhere in an unaffected sibling's, even though it shares the
    # same x-domain and would land on the identical pixel if it leaked.
    assert rule.search(card_html("right")) is None


def test_a_nested_switcher_is_accepted_and_the_ancestors_rule_covers_it():
    report = _nested_fixture()
    html = report.as_raw_html()
    assert html.count("<select") == 2
    assert "<script" not in html

    graph = report.graph
    node_ids = tuple(node_id for node_id, _ in graph.nodes)
    card_dom_ids = dict(zip(node_ids, graph._compiled.card_dom_ids, strict=True))

    b_conditions, b_targets = next(
        (conditions, targets)
        for conditions, targets in graph._compiled.rules
        if any('value="b"' in condition for condition in conditions)
    )
    # Selecting `b` switches the whole `mid` branch away: `mid`'s own
    # switcher card and every one of its alternatives must be hidden,
    # checked from the compiled rules, not just `hide_cards`.
    switched_away = {card_dom_ids[n] for n in ("mid", "leaf1", "x1", "x2", "x3", "x4")}
    assert switched_away <= set(b_targets)

    _a_conditions, a_targets = next(
        (conditions, targets)
        for conditions, targets in graph._compiled.rules
        if any('value="a"' in condition for condition in conditions)
    )
    # Selecting `a` keeps `mid` (and its nested switcher) visible; only
    # `b`'s own alternative is hidden.
    assert switched_away.isdisjoint(a_targets)
    assert {card_dom_ids["mid2"], card_dom_ids["leaf2"]} <= set(a_targets)

    style_output = html[html.rindex("<style>") :]
    prefix = ".g0-canvas" + "".join(f":has({condition})" for condition in b_conditions)
    expected = ",".join(f"{prefix} #{target}" for target in b_targets)
    assert f"{expected}{{display:none}}" in style_output
    assert report.measure().width > 0


def test_switching_away_from_drivers_hides_users_own_decomposition_too():
    report = _orphan_fixture()
    graph = report.graph
    node_ids = tuple(node_id for node_id, _ in graph.nodes)
    card_dom_ids = dict(zip(node_ids, graph._compiled.card_dom_ids, strict=True))

    region_conditions, region_targets = next(
        (conditions, targets)
        for conditions, targets in graph._compiled.rules
        if any('value="region"' in condition for condition in conditions)
    )
    orphaned = {card_dom_ids["users"], card_dom_ids["new"], card_dom_ids["returning"]}
    assert orphaned <= set(region_targets)

    html = report.as_raw_html()
    style = html[html.rindex("<style>") :]
    prefix = ".g0-canvas" + "".join(f":has({condition})" for condition in region_conditions)
    expected = ",".join(f"{prefix} #{target}" for target in region_targets)
    assert f"{expected}{{display:none}}" in style


def test_output_is_deterministic():
    assert _fixture().as_raw_html() == _fixture().as_raw_html()


def test_series_missing_a_declared_node_is_a_spec_error():
    x = (0.0, 1.0, 2.0)
    titles = {"p": "P", "a": "A", "b": "B"}
    series = {"p": (10.0, 11.0, 12.0), "a": (5.0, 5.5, 6.0)}  # "b" missing
    breakouts = {"p": (Breakout(key="k", label="K", op="+", children=("a", "b")),)}
    with pytest.raises(SpecError, match="series is missing an entry for 'b'"):
        DriverTree(series, titles, breakouts, _FMT, x)


def test_unequal_alternative_sizes_are_refused_before_layout():
    x = (0.0, 1.0, 2.0)
    titles = {"p": "P", "a": "A", "b": "B", "c": "C"}
    series = {name: (10.0, 11.0, 12.0) for name in titles}
    breakouts = {
        "p": (
            Breakout(key="one", label="One", op="+", children=("a", "b")),
            Breakout(key="two", label="Two", op="+", children=("c",)),
        )
    }
    with pytest.raises(SpecError, match="same number of children"):
        DriverTree(series, titles, breakouts, _FMT, x)


def _three_level_nested_fixture() -> GraphReport:
    """Every level switches: `revenue` -> `users` -> `sessions`, each with
    its own two-way switcher, all three exact identities."""
    series = {
        "revenue": (1000.0, 1100.0, 1210.0),
        "users": (100.0, 110.0, 121.0),
        "aov": (10.0, 10.0, 10.0),
        "na": (600.0, 660.0, 726.0),
        "intl": (400.0, 440.0, 484.0),
        "sessions": (50.0, 55.0, 60.5),
        "conv": (2.0, 2.0, 2.0),
        "us_u": (60.0, 66.0, 72.6),
        "eu_u": (40.0, 44.0, 48.4),
        "web": (30.0, 33.0, 36.3),
        "app": (20.0, 22.0, 24.2),
        "paid": (35.0, 38.5, 42.35),
        "organic": (15.0, 16.5, 18.15),
    }
    titles = {name: name.replace("_", " ").title() for name in series}
    breakouts = {
        "revenue": (
            Breakout(key="drivers", label="by drivers", op="x", children=("users", "aov")),
            Breakout(key="region", label="by region", op="+", children=("na", "intl")),
        ),
        "users": (
            Breakout(key="funnel", label="by funnel", op="x", children=("sessions", "conv")),
            Breakout(key="country", label="by country", op="+", children=("us_u", "eu_u")),
        ),
        "sessions": (
            Breakout(key="platform", label="by platform", op="+", children=("web", "app")),
            Breakout(key="channel", label="by channel", op="+", children=("paid", "organic")),
        ),
    }
    return DriverTree(series, titles, breakouts, _FMT, x=(0.0, 1.0, 2.0))


def test_a_three_level_nested_driver_tree_builds_with_a_switcher_at_every_level():
    report = _three_level_nested_fixture()
    html = report.as_raw_html()
    assert html.count("<select") == 3
    assert "<script" not in html
    measured = report.measure()
    assert measured.width > 0
    assert measured.height > 0


def test_a_card_gated_by_two_sibling_switchers_is_still_refused():
    # `a` and `b` are independent (sibling) switchers under `root`, not
    # nested inside one another; `shared` is reachable only through each
    # switcher's first option, so no single rule ever accounts for hiding
    # it. Removing the nesting rejection must not remove this guard.
    x = (0.0, 1.0, 2.0)
    titles = {name: name for name in ("root", "a", "b", "a1", "a2", "b1", "b2", "shared")}
    series = {
        "root": (100.0, 110.0, 120.0),
        "a": (50.0, 55.0, 60.0),
        "b": (50.0, 55.0, 60.0),
        "a1": (50.0, 55.0, 60.0),
        "a2": (50.0, 55.0, 60.0),
        "b1": (50.0, 55.0, 60.0),
        "b2": (50.0, 55.0, 60.0),
        "shared": (50.0, 55.0, 60.0),
    }
    breakouts = {
        "root": (Breakout(key="split", label="split", op="+", children=("a", "b")),),
        "a": (
            Breakout(key="opt1", label="opt1", op="+", children=("a1",)),
            Breakout(key="opt2", label="opt2", op="+", children=("a2",)),
        ),
        "b": (
            Breakout(key="opt1", label="opt1", op="+", children=("b1",)),
            Breakout(key="opt2", label="opt2", op="+", children=("b2",)),
        ),
        "a1": (Breakout(key="k", label="k", op="+", children=("shared",)),),
        "b1": (Breakout(key="k", label="k", op="+", children=("shared",)),),
    }
    with pytest.raises(SpecError, match=r"'shared'.*more than one breakout switcher"):
        DriverTree(series, titles, breakouts, _FMT, x)


def test_descending_x_is_refused_naming_the_offending_index():
    x = (2.0, 1.0, 0.0)
    titles = {"p": "P", "a": "A", "b": "B"}
    series = {"p": (10.0, 11.0, 12.0), "a": (5.0, 5.5, 6.0), "b": (5.0, 5.5, 6.0)}
    breakouts = {"p": (Breakout(key="k", label="K", op="+", children=("a", "b")),)}
    with pytest.raises(SpecError, match=r"strictly increasing.*x\[1\]=1\.0.*x\[0\]=2\.0"):
        DriverTree(series, titles, breakouts, _FMT, x)


def test_duplicate_x_is_refused_naming_the_offending_index():
    x = (0.0, 1.0, 1.0)
    titles = {"p": "P", "a": "A", "b": "B"}
    series = {"p": (10.0, 11.0, 12.0), "a": (5.0, 5.5, 6.0), "b": (5.0, 5.5, 6.0)}
    breakouts = {"p": (Breakout(key="k", label="K", op="+", children=("a", "b")),)}
    with pytest.raises(SpecError, match=r"strictly increasing.*x\[2\]=1\.0.*x\[1\]=1\.0"):
        DriverTree(series, titles, breakouts, _FMT, x)


def test_unequal_spacing_is_refused_naming_the_offending_gaps():
    x = (0.0, 1.0, 3.0)
    titles = {"p": "P", "a": "A", "b": "B"}
    series = {"p": (10.0, 11.0, 12.0), "a": (5.0, 5.5, 6.0), "b": (5.0, 5.5, 6.0)}
    breakouts = {"p": (Breakout(key="k", label="K", op="+", children=("a", "b")),)}
    match = r"evenly spaced.*x\[2\] - x\[1\]=2\.0.*x\[1\] - x\[0\]=1\.0"
    with pytest.raises(SpecError, match=match):
        DriverTree(series, titles, breakouts, _FMT, x)


def test_binary_rounded_uniform_spacing_is_accepted():
    """`(0.1, 0.2, 0.3)` is mathematically uniform, but `0.3 - 0.2` and
    `0.2 - 0.1` differ in their last bits under binary rounding -- an exact
    equality check would wrongly refuse it. The tolerance must accept it."""
    x = (0.1, 0.2, 0.3)
    titles = {"p": "P", "a": "A", "b": "B"}
    series = {"p": (10.0, 11.0, 12.0), "a": (5.0, 5.5, 6.0), "b": (5.0, 5.5, 6.0)}
    breakouts = {"p": (Breakout(key="k", label="K", op="+", children=("a", "b")),)}
    DriverTree(series, titles, breakouts, _FMT, x)


def test_small_magnitude_unequal_spacing_is_still_refused():
    """The tolerance combines a relative component sized to the gap
    magnitude with an absolute floor sized to the coordinates' own
    floating-point resolution (a small multiple of `math.ulp`), not a
    blanket floor: a real ~50% spacing irregularity among small gaps
    must still be refused, not waved through as rounding noise."""
    x = (0.1, 0.2, 0.35)
    titles = {"p": "P", "a": "A", "b": "B"}
    series = {"p": (10.0, 11.0, 12.0), "a": (5.0, 5.5, 6.0), "b": (5.0, 5.5, 6.0)}
    breakouts = {"p": (Breakout(key="k", label="K", op="+", children=("a", "b")),)}
    with pytest.raises(SpecError, match="evenly spaced"):
        DriverTree(series, titles, breakouts, _FMT, x)


def test_uniform_spacing_shifted_to_a_large_origin_is_still_accepted():
    """Translation invariance: `(0.1, 0.2, 0.3)` shifted to a large origin
    (e.g. `(1_000_000.0, 1_000_000.1, 1_000_000.2, 1_000_000.3)`) is exactly
    as uniform mathematically, but subtracting two similarly large floats
    loses absolute precision that swamps a purely relative tolerance sized
    to the (small) gap alone -- a relative-only check would wrongly refuse
    it. The absolute floor, scaled to the coordinates' own magnitude, must
    accept it."""
    x = tuple(1_000_000.0 + 0.1 * i for i in range(4))
    titles = {"p": "P", "a": "A", "b": "B"}
    series = {
        "p": (10.0, 11.0, 12.0, 13.0),
        "a": (5.0, 5.5, 6.0, 6.5),
        "b": (5.0, 5.5, 6.0, 6.5),
    }
    breakouts = {"p": (Breakout(key="k", label="K", op="+", children=("a", "b")),)}
    DriverTree(series, titles, breakouts, _FMT, x)


def test_uniform_spacing_at_a_1e9_origin_is_accepted():
    """The absolute floor must track `math.ulp(magnitude)`, not a fixed
    fraction of `magnitude`: at a magnitude around `1e9`, `1e-9 *
    magnitude` would itself be about `1`, which is far too coarse. A
    genuinely uniform sequence shifted to this origin must still be
    accepted."""
    x = tuple(1_000_000_000.0 + 0.1 * i for i in range(4))
    titles = {"p": "P", "a": "A", "b": "B"}
    series = {
        "p": (10.0, 11.0, 12.0, 13.0),
        "a": (5.0, 5.5, 6.0, 6.5),
        "b": (5.0, 5.5, 6.0, 6.5),
    }
    breakouts = {"p": (Breakout(key="k", label="K", op="+", children=("a", "b")),)}
    DriverTree(series, titles, breakouts, _FMT, x)


def test_large_magnitude_unequal_spacing_is_refused_not_swallowed():
    """A fixed-fraction-of-magnitude absolute floor (e.g. `1e-9 *
    magnitude`) would be about `1` at a magnitude of `1e9`, so gaps of
    `1` and `2` would wrongly compare equal there. The floor must instead
    track floating-point resolution at that magnitude, so this real
    doubling of the gap is still refused."""
    x = (1_000_000_000.0, 1_000_000_001.0, 1_000_000_003.0)
    titles = {"p": "P", "a": "A", "b": "B"}
    series = {"p": (10.0, 11.0, 12.0), "a": (5.0, 5.5, 6.0), "b": (5.0, 5.5, 6.0)}
    breakouts = {"p": (Breakout(key="k", label="K", op="+", children=("a", "b")),)}
    with pytest.raises(SpecError, match="evenly spaced"):
        DriverTree(series, titles, breakouts, _FMT, x)


def test_equal_non_unit_spacing_is_accepted_with_a_correct_periods_substitution():
    """Coordinates need not be unit-spaced, only *evenly* spaced."""
    x = (0.0, 7.0, 14.0, 21.0)
    titles = {"p": "P", "a": "A", "b": "B"}
    series = {
        # a + b = p exactly at every point: no gap, no residual.
        "p": (100.0, 110.0, 121.0, 133.0),
        "a": (60.0, 66.0, 72.6, 79.8),
        "b": (40.0, 44.0, 48.4, 53.2),
    }
    breakouts = {"p": (Breakout(key="k", label="K", op="+", children=("a", "b")),)}
    html = DriverTree(
        series, titles, breakouts, _FMT, x, caption="realized {periods}-week change"
    ).as_raw_html()
    assert "realized 21-week change" in html


def test_gap_badge_text_matches_hand_computed_percentage():
    html = _mult_gap_fixture().as_raw_html()
    assert re.search(r"factors gap 10%", html)


def test_multiplicative_contribution_uses_the_shared_log_ratio_for_a_subnormal_quotient():
    """The multiplicative attribution path must reuse `honesty.log_ratio`, not a
    private copy: a subnormal quotient (the smallest subnormal divided by 1.5,
    which rounds right back to itself) needs the log-subtraction fallback, and
    a stale direct-quotient copy would silently drop the ~log(1.5) it loses.
    """
    smallest_subnormal = 5e-324
    node_series: dict[str, tuple[float, ...]] = {
        "parent": (10.0, 12.0, 15.0),
        "a": (1.5, 1.5, smallest_subnormal),
        "b": (2.0, 3.0, 4.0),
    }
    breakout = Breakout(key="k", label="L", op="x", children=("a", "b"))
    topology = _Topology(parents=("parent",), breakout_map={"parent": (breakout,)})

    contributions = _compute_contributions(topology, node_series, {})

    total_a = log_ratio(node_series["a"][-1], node_series["a"][0])
    total_b = log_ratio(node_series["b"][-1], node_series["b"][0])
    total_sum = math.fsum((total_a, total_b))
    parent_delta = 50.0  # hand-computed: (15 - 10) / 10 * 100
    expected_a = parent_delta * (total_a / total_sum)

    # The pre-fix copy took the direct quotient whenever it was merely
    # positive and finite, missing the subnormal case entirely.
    stale_ratio = node_series["a"][-1] / node_series["a"][0]
    stale_total_a = math.log(stale_ratio)
    stale_expected_a = parent_delta * (stale_total_a / math.fsum((stale_total_a, total_b)))

    assert contributions[("parent", "a")] == pytest.approx(expected_a)
    assert abs(contributions[("parent", "a")] - stale_expected_a) > 1e-8


def test_offsetting_multiplicative_factors_report_large_opposite_shares_not_zero():
    """Regression: users roughly doubling (100 -> 200) while aov roughly
    halves (10 -> 5) used to leave the parent flat at 1000 and collapse both
    edge labels to 0.0%, because the old scale (parent_delta / total_sum)
    multiplied every share by the parent's own ~0 delta. The continuous-limit
    fix reports the two real, opposite moves as roughly +/-69 log points
    instead of hiding them as nothing happening.
    """
    topology = _Topology(
        parents=("revenue",),
        breakout_map={
            "revenue": (
                Breakout(key="drivers", label="by drivers", op="x", children=("users", "aov")),
            )
        },
    )
    node_series: dict[str, tuple[float, ...]] = {
        "revenue": (1000.0, 1000.0, 1000.0),
        "users": (100.0, 150.0, 200.0),
        "aov": (10.0, 7.5, 5.0),
    }

    contributions = _compute_contributions(topology, node_series, {})
    users_share = contributions[("revenue", "users")]
    aov_share = contributions[("revenue", "aov")]

    assert users_share > 50.0
    assert aov_share < -50.0
    assert users_share == pytest.approx(-aov_share, rel=1e-9)
    assert users_share == pytest.approx(math.log(2.0) * 100.0)


def test_multiplicative_contribution_still_sums_to_the_parents_total_change():
    """Sanity check for the near-zero fallback: an ordinary, non-flat
    multiplicative decomposition (users and aov both genuinely growing) must
    still apportion the parent's exact percentage change across its
    children, the way the un-patched formula always did.
    """
    topology = _Topology(
        parents=("revenue",),
        breakout_map={
            "revenue": (
                Breakout(key="drivers", label="by drivers", op="x", children=("users", "aov")),
            )
        },
    )
    node_series: dict[str, tuple[float, ...]] = {
        "revenue": (1000.0, 1035.0, 1071.0),
        "users": (100.0, 102.0, 105.0),
        "aov": (10.0, 10.1, 10.2),
    }

    contributions = _compute_contributions(topology, node_series, {})
    total = contributions[("revenue", "users")] + contributions[("revenue", "aov")]
    parent_delta = (1071.0 - 1000.0) / 1000.0 * 100.0

    assert total == pytest.approx(parent_delta)


def _near_cancel_mismatch_series():
    """Users double (100 -> 200) while aov nearly, but not exactly, halves
    (10 -> 5.0000000005): the combined log ratio lands at ~1e-10, well
    below the near-cancellation floor. Unlike the fixtures above, revenue
    does *not* track users * aov at every period -- it is an approximate
    decomposition, not an exact one -- so the near-cancellation limit must
    not apply here.
    """
    x = (0.0, 1.0, 2.0)
    titles = {"revenue": "Revenue", "users": "Users", "aov": "AOV"}
    series = {
        "revenue": (1000.0, 1080.0, 1158.0),
        "users": (100.0, 150.0, 200.0),
        "aov": (10.0, 7.5, 5.0000000005),
    }
    # product = (1000, 1125, 1000.0000001); mean gap = mean(|revenue-product|/revenue)
    #   = (0/1000 + 45/1080 + 157.9999999/1158) / 3 ~= 0.0594 (~6%)
    # endpoint gap = max(0/1000, 157.9999999/1158) ~= 0.1364 (~14%)
    # combined gap = max(mean, endpoint) ~= 0.1364 (14%, between 0.5% and 20%)
    breakouts = {
        "revenue": (
            Breakout(key="drivers", label="by drivers", op="x", children=("users", "aov")),
        )
    }
    return series, titles, breakouts, x


def test_a_near_cancelling_approximate_decomposition_sums_to_the_parent_and_flags_the_gap():
    """Regression for the fix to the fix: near-cancellation used to collapse
    every share to ~0% whenever the combined log ratio was tiny, even when
    the parent's own change disagreed with that -- e.g. revenue moving
    +15.8% while users/aov merely offset each other. The shares must sum
    to what the parent actually did, and the mismatch must show up as a
    gap badge rather than being smoothed away.
    """
    series, titles, breakouts, x = _near_cancel_mismatch_series()
    topology = _Topology(parents=("revenue",), breakout_map={"revenue": breakouts["revenue"]})
    contributions = _compute_contributions(topology, dict(series), {})
    users_share = contributions[("revenue", "users")]
    aov_share = contributions[("revenue", "aov")]
    parent_delta = (1158.0 - 1000.0) / 1000.0 * 100.0

    assert users_share + aov_share == pytest.approx(parent_delta)
    # Not the old bug's flat +/-69.31% (log(2) * 100) that summed to ~0.
    assert abs(users_share) > 1000.0

    html = DriverTree(series, titles, breakouts, _FMT, x).as_raw_html()
    assert re.search(r"drivers gap 14%", html)


def test_a_small_endpoint_agreement_does_not_override_a_disagreeing_path():
    """Regression: an endpoint-only identity check could say 'the identity
    holds' (endpoints ~0.4% apart, under `RESIDUAL_WARN`) even though the
    parent's path disagrees with the children's product badly enough
    in between (~2% mean gap) to trip the identity-gap badge. Scaling and
    the badge must agree: a mismatch big enough for the badge must also
    fall back to `parent_delta / total_sum`, not the implied-identity share.
    """
    topology = _Topology(
        parents=("revenue",),
        breakout_map={
            "revenue": (
                Breakout(key="drivers", label="by drivers", op="x", children=("users", "aov")),
            )
        },
    )
    node_series: dict[str, tuple[float, ...]] = {
        "revenue": (100.2, 105.0, 120.758),
        "users": (10.0, 11.0, 11.0),
        "aov": (10.0, 9.0, 11.0),
    }

    contributions = _compute_contributions(topology, node_series, {})
    total = contributions[("revenue", "users")] + contributions[("revenue", "aov")]
    parent_delta = (120.758 - 100.2) / 100.2 * 100.0
    total_sum = math.log(11.0 / 10.0) + math.log(11.0 / 10.0)
    identity_delta = 100.0 * math.expm1(total_sum)

    # Fallback (sums to the observed parent_delta), not the implied-identity
    # share (~21%) an endpoint-only check would have accepted.
    assert total == pytest.approx(parent_delta)
    assert total != pytest.approx(identity_delta)

    titles = {"revenue": "Revenue", "users": "Users", "aov": "AOV"}
    breakouts = {"revenue": topology.breakout_map["revenue"]}
    html = DriverTree(node_series, titles, breakouts, _FMT, (0.0, 1.0, 2.0)).as_raw_html()
    assert re.search(r"drivers gap 2%", html)


def test_small_offsetting_endpoint_noise_does_not_trigger_an_unbadged_extreme_fallback():
    """Regression: an endpoint-only identity check could disagree by more
    than `RESIDUAL_WARN` at the two endpoints alone (opposite-signed ~0.4%
    noise at each) while the parent tracks the children's product closely
    at every point (mean gap ~0.27%, under the badge threshold) -- and,
    combined with a near-cancelling combined log ratio, the un-patched
    fallback (`parent_delta / total_sum`) produced shares in the billions
    with no badge to warn the reader. No badge must mean no extreme escape
    hatch: scaling must agree with the badge and stay bounded.
    """
    topology = _Topology(
        parents=("revenue",),
        breakout_map={
            "revenue": (
                Breakout(key="drivers", label="by drivers", op="x", children=("users", "aov")),
            )
        },
    )
    node_series: dict[str, tuple[float, ...]] = {
        "revenue": (1004.0, 1125.0, 996.0000000996),
        "users": (100.0, 150.0, 200.0),
        "aov": (10.0, 7.5, 5.0000000005),
    }

    contributions = _compute_contributions(topology, node_series, {})
    users_share = contributions[("revenue", "users")]
    aov_share = contributions[("revenue", "aov")]

    # The un-patched endpoint check would have picked the near-cancelling
    # fallback and produced shares around +/-5.5 billion.
    assert abs(users_share) < 1000.0
    assert abs(aov_share) < 1000.0

    titles = {"revenue": "Revenue", "users": "Users", "aov": "AOV"}
    breakouts = {"revenue": topology.breakout_map["revenue"]}
    html = DriverTree(node_series, titles, breakouts, _FMT, (0.0, 1.0, 2.0)).as_raw_html()
    assert not re.search(r"drivers gap", html)


def _endpoint_dilution_fixture():
    """`a` and `b` track `parent`'s product exactly for twelve periods, then
    `parent` jumps 6% above their product at the thirteenth (last)
    observation alone. Averaged over all thirteen points the mismatch is
    only ~0.44% (under `RESIDUAL_WARN`), but at the endpoint alone -- the
    only two points the edge labels are actually computed from -- it is
    ~5.66% (over `RESIDUAL_WARN`).
    """
    n = 13
    x = tuple(float(i) for i in range(n))
    a = tuple(10.0 + i for i in range(n))
    b = tuple(5.0 + 0.2 * i for i in range(n))
    product = tuple(ai * bi for ai, bi in zip(a, b, strict=True))
    parent = (*product[:-1], product[-1] * 1.06)
    titles = {"parent": "Parent", "a": "A", "b": "B"}
    series = {"parent": parent, "a": a, "b": b}
    breakouts = {
        "parent": (Breakout(key="drivers", label="by drivers", op="x", children=("a", "b")),)
    }
    return series, titles, breakouts, x


def test_an_endpoint_only_mismatch_diluted_by_a_long_series_still_flags_and_reconciles():
    """Regression: `identity_gap`'s whole-series mean can stay under the
    badge threshold even when the parent's actual endpoint change disagrees
    badly with the children's product at the endpoint alone. The edge
    labels describe the endpoint change specifically, so that mismatch must
    still surface a badge, and the labels must still sum to what the parent
    actually did at the endpoint -- not to the wrong, identity-implied
    number a mean-only check would have picked.
    """
    series, titles, breakouts, x = _endpoint_dilution_fixture()
    topology = _Topology(parents=("parent",), breakout_map={"parent": breakouts["parent"]})
    contributions = _compute_contributions(topology, dict(series), {})
    a_share = contributions[("parent", "a")]
    b_share = contributions[("parent", "b")]
    parent_delta = (series["parent"][-1] - series["parent"][0]) / series["parent"][0] * 100.0
    total_sum = math.log(series["a"][-1] / series["a"][0]) + math.log(
        series["b"][-1] / series["b"][0]
    )
    identity_delta = 100.0 * math.expm1(total_sum)

    # Labels reconcile with the parent's actual endpoint change...
    assert a_share + b_share == pytest.approx(parent_delta)
    # ...not the wrong, identity-implied number a mean-only check would pick.
    assert parent_delta != pytest.approx(identity_delta)

    html = DriverTree(series, titles, breakouts, _FMT, x).as_raw_html()
    assert "drivers gap 6%" in html


def _zero_residual_fixture() -> GraphReport:
    """A residual that is exactly zero at one observation, never negative."""
    x = (0.0, 1.0, 2.0)
    titles = {"budget": "Budget", "paid_b": "Paid", "organic_b": "Organic"}
    series = {
        "budget": (1000.0, 1040.0, 1081.0),
        "paid_b": (600.0, 620.0, 645.0),
        "organic_b": (400.0, 335.0, 345.0),
    }
    # implied = paid_b + organic_b = (1000, 955, 990); residual = budget - implied
    #   = (0, 85, 91); gap = (0/1000 + 85/1040 + 91/1081) / 3 ~= 0.0553 (0.5%-20%).
    breakouts = {
        "budget": (
            Breakout(
                key="channel_b", label="by channel", op="+", children=("paid_b", "organic_b")
            ),
        )
    }
    return DriverTree(series, titles, breakouts, _FMT, x)


def _negative_residual_fixture() -> GraphReport:
    """Children over-explain the parent at every point: the residual is negative throughout."""
    x = (0.0, 1.0, 2.0)
    titles = {"outlay": "Outlay", "paid_o": "Paid", "organic_o": "Organic"}
    series = {
        "outlay": (1000.0, 1040.0, 1081.0),
        "paid_o": (700.0, 730.0, 760.0),
        "organic_o": (400.0, 420.0, 430.0),
    }
    # implied = paid_o + organic_o = (1100, 1150, 1190); residual = outlay - implied
    #   = (-100, -110, -109); gap = (100/1000 + 110/1040 + 109/1081) / 3 ~= 0.1022 (0.5%-20%).
    breakouts = {
        "outlay": (
            Breakout(
                key="channel_o", label="by channel", op="+", children=("paid_o", "organic_o")
            ),
        )
    }
    return DriverTree(series, titles, breakouts, _FMT, x)


def _trend_for(report: GraphReport, node_id: str) -> Trend:
    card = dict(report.graph.nodes)[node_id]
    for region in card.content:
        if isinstance(region, Trend):
            return region
    raise AssertionError(f"no Trend region on {node_id!r}")


def _metric_for(report: GraphReport, node_id: str) -> Metric:
    card = dict(report.graph.nodes)[node_id]
    for region in card.content:
        if isinstance(region, Metric):
            return region
    raise AssertionError(f"no Metric region on {node_id!r}")


def test_a_residual_touching_zero_renders_without_a_ribbon():
    report = _zero_residual_fixture()
    trend = _trend_for(report, "resid_budget_channel_b")
    assert trend.y == (0.0, 85.0, 91.0)
    assert trend.lower is None
    assert trend.upper is None
    assert trend.domain is not None
    assert trend.domain[0] < trend.domain[1]  # non-degenerate despite the touched zero
    assert "Unattributed" in report.as_raw_html()


def test_a_residual_that_over_explains_the_parent_is_negative_and_still_renders():
    report = _negative_residual_fixture()
    trend = _trend_for(report, "resid_outlay_channel_o")
    assert trend.y == (-100.0, -110.0, -109.0)
    assert not isinstance(trend.y, str)
    assert all(value is not None and value < 0 for value in trend.y)
    assert trend.lower is None
    assert trend.upper is None
    assert trend.domain is not None
    assert trend.domain[0] < trend.domain[1]
    assert "Unattributed" in report.as_raw_html()


def test_a_normal_positive_node_series_still_gets_its_ribbon():
    """The residual fix must not strip ribbons from ordinary level series."""
    report = _short_fixture()
    trend = _trend_for(report, "paid")
    assert trend.lower is not None
    assert trend.upper is not None
    assert trend.domain is not None
    assert trend.domain[0] < trend.domain[1]


def _colliding_residual_ids_fixture() -> GraphReport:
    """Two distinct (parent, breakout-key) pairs collide on the same id:
    `("a_b", "c")` and `("a", "b_c")` both join to `resid_a_b_c`."""
    x = (0.0, 1.0, 2.0)
    titles = {"a_b": "AB", "c1": "C1", "c2": "C2", "a": "A", "d1": "D1", "d2": "D2"}
    series = {
        "a_b": (1000.0, 1040.0, 1081.0),
        "c1": (600.0, 620.0, 645.0),
        "c2": (320.0, 335.0, 345.0),
        "a": (1000.0, 1040.0, 1081.0),
        "d1": (600.0, 620.0, 645.0),
        "d2": (320.0, 335.0, 345.0),
    }
    breakouts = {
        "a_b": (Breakout(key="c", label="c", op="+", children=("c1", "c2")),),
        "a": (Breakout(key="b_c", label="b_c", op="+", children=("d1", "d2")),),
    }
    return DriverTree(series, titles, breakouts, _FMT, x)


def test_colliding_residual_ids_are_rejected_naming_both_pairs():
    with pytest.raises(SpecError, match="resid_a_b_c") as excinfo:
        _colliding_residual_ids_fixture()
    message = str(excinfo.value)
    assert "('a_b', 'c')" in message
    assert "('a', 'b_c')" in message


def _cyclic_breakout_fixture() -> GraphReport:
    """`root` is fine, but `a` and `b` decompose into each other: a cycle
    downstream of a legitimate root."""
    x = (0.0, 1.0, 2.0)
    titles = {"root": "Root", "a": "A", "b": "B"}
    series = {"root": (1.0, 2.0, 3.0), "a": (1.0, 2.0, 3.0), "b": (1.0, 2.0, 3.0)}
    breakouts = {
        "root": (Breakout(key="k1", label="k1", op="+", children=("a",)),),
        "a": (Breakout(key="k2", label="k2", op="+", children=("b",)),),
        "b": (Breakout(key="k3", label="k3", op="+", children=("a",)),),
    }
    return DriverTree(series, titles, breakouts, _FMT, x)


def test_a_cyclic_breakout_topology_is_refused_before_layout():
    """Regression: this used to overflow the recursion stack instead of
    raising a clean `SpecError`."""
    with pytest.raises(SpecError, match="acyclic"):
        _cyclic_breakout_fixture()


def _collapsed_self_cycle_fixture() -> GraphReport:
    """`p` switches between `a` and `b`, and `b` decomposes into `a`. The raw
    topology is acyclic, but collapsing `b` onto its representative (`a`,
    the default alternative's own child) yields a self-edge `a -> a`."""
    x = (0.0, 1.0, 2.0)
    titles = {"p": "P", "a": "A", "b": "B"}
    series = {"p": (10.0, 11.0, 12.0), "a": (10.0, 11.0, 12.0), "b": (10.0, 11.0, 12.0)}
    breakouts = {
        "p": (
            Breakout(key="opt_a", label="A", op="+", children=("a",)),
            Breakout(key="opt_b", label="B", op="+", children=("b",)),
        ),
        "b": (Breakout(key="only", label="Only", op="+", children=("a",)),),
    }
    return DriverTree(series, titles, breakouts, _FMT, x)


def test_a_collapsed_representative_self_edge_is_refused_not_a_recursion_error():
    """Regression: the acyclicity check validated only the raw breakout
    edges, but layout runs on representative-collapsed edges, which can
    introduce a cycle (here a self-edge on `a`) the raw graph never had --
    this used to overflow the recursion stack instead of raising."""
    with pytest.raises(SpecError, match="cyclic") as excinfo:
        _collapsed_self_cycle_fixture()
    assert str(excinfo.value) == (
        "breakout layout is cyclic once alternatives collapse to shared positions: a"
    )


def _cycle_with_downstream_leaf_fixture() -> GraphReport:
    """`q` switches between default `a` and alternative `a2`, which collapses
    onto `a`'s representative position. `a` decomposes into `d` and a
    sibling `e`; `d` decomposes into `a2`, which resolves back onto `a`,
    closing a two-node cycle `a <-> d`. `e` is a plain downstream leaf: it
    is reachable *from* the cycle (via `a`'s own split) but never reaches
    back *into* it. Kahn's algorithm alone cannot tell `e` apart from the
    cycle it merely sits behind."""
    x = (0.0, 1.0, 2.0)
    titles = {"q": "Q", "a": "A", "a2": "A2", "d": "D", "e": "E"}
    series = {
        "q": (1000.0, 1000.0, 1000.0),
        "a": (1000.0, 1000.0, 1000.0),
        "a2": (999.0, 999.0, 999.0),
        "d": (999.0, 999.0, 999.0),
        "e": (1.0, 1.0, 1.0),
    }
    breakouts = {
        "q": (
            Breakout(key="opt_a", label="A", op="+", children=("a",)),
            Breakout(key="opt_a2", label="A2", op="+", children=("a2",)),
        ),
        "a": (Breakout(key="split", label="Split", op="+", children=("d", "e")),),
        "d": (Breakout(key="only", label="Only", op="+", children=("a2",)),),
    }
    return DriverTree(series, titles, breakouts, _FMT, x)


def test_the_cycle_diagnostic_names_only_the_cyclic_nodes_not_their_downstream():
    """Regression: naming every node Kahn's algorithm never dequeues blames
    `e`, a plain downstream leaf, for a cycle it plays no part in."""
    with pytest.raises(SpecError, match="cyclic") as excinfo:
        _cycle_with_downstream_leaf_fixture()
    assert str(excinfo.value) == (
        "breakout layout is cyclic once alternatives collapse to shared positions: a, d"
    )


def _switcher_with_residual_fixture() -> GraphReport:
    """A two-way switcher whose additive alternative falls short by ~8% and
    injects a residual: exercises the shared-slot exclusivity proof together
    with a residual hide rule on the very same select."""
    x = (0.0, 1.0, 2.0)
    titles = {
        "revenue": "Revenue",
        "users": "Users",
        "aov": "AOV",
        "paid": "Paid",
        "organic": "Organic",
    }
    series = {
        "revenue": (1000.0, 1040.0, 1081.0),
        "users": (100.0, 104.0, 108.1),  # users * aov == revenue exactly
        "aov": (10.0, 10.0, 10.0),
        "paid": (600.0, 620.0, 645.0),  # paid + organic falls short by ~8%
        "organic": (320.0, 335.0, 345.0),
    }
    breakouts = {
        "revenue": (
            Breakout(key="drivers", label="by drivers", op="x", children=("users", "aov")),
            Breakout(key="channel", label="by channel", op="+", children=("paid", "organic")),
        )
    }
    return DriverTree(series, titles, breakouts, _FMT, x)


def test_a_switcher_with_an_injected_residual_builds_and_merges_the_hide_rule():
    """Regression: this combination used to fail at `Graph` construction
    because the residual's visibility was a second rule on the same option."""
    report = _switcher_with_residual_fixture()
    html = report.as_raw_html()
    assert "Unattributed" in html

    # Exactly one rule governs "drivers" being selected, and it hides both
    # channel's own subtree and the residual injected on channel's behalf.
    drivers_rules = [
        rule
        for rule in report.graph.rules
        if len(rule.when_all) == 1 and rule.when_all[0].option == "drivers"
    ]
    assert len(drivers_rules) == 1
    hidden = drivers_rules[0].hide_cards
    assert "paid" in hidden and "organic" in hidden
    assert "resid_revenue_channel" in hidden


def _nested_residual_orphan_fixture() -> GraphReport:
    """`revenue` switches drivers x vs. region +; `users` (a `drivers`
    child) has its own additive decomposition that falls short by ~8% and
    injects its own residual. Switching away from `drivers` must hide that
    nested residual too, not just `users`, `aov`, `new`, and `returning`.
    """
    x = (0.0, 1.0, 2.0)
    titles = {
        "revenue": "Revenue",
        "users": "Users",
        "aov": "AOV",
        "us": "US",
        "eu": "EU",
        "new": "New",
        "returning": "Returning",
    }
    series = {
        "revenue": (1000.0, 1040.0, 1081.0),
        "users": (1000.0, 1040.0, 1081.0),  # users * aov == revenue exactly (aov == 1)
        "aov": (1.0, 1.0, 1.0),
        "us": (600.0, 620.0, 645.0),  # us + eu == revenue exactly
        "eu": (400.0, 420.0, 436.0),
        # new + returning falls short of users by ~8%: injects a residual
        # owned by `users`, a plain non-switcher descendant one layer down.
        "new": (600.0, 620.0, 645.0),
        "returning": (320.0, 335.0, 345.0),
    }
    breakouts = {
        "revenue": (
            Breakout(key="drivers", label="by drivers", op="x", children=("users", "aov")),
            Breakout(key="region", label="by region", op="+", children=("us", "eu")),
        ),
        "users": (
            Breakout(key="cohort", label="by cohort", op="+", children=("new", "returning")),
        ),
    }
    return DriverTree(series, titles, breakouts, _FMT, x)


def test_switching_away_hides_a_nested_descendants_own_residual_too():
    """Regression: the edges used for switcher descendant traversal were
    captured before residuals joined the topology, so a residual injected
    by a nested (non-switcher) descendant survived as a visible orphan
    once its owner was switched away."""
    report = _nested_residual_orphan_fixture()
    assert "Unattributed" in report.as_raw_html()

    region_rule = next(
        rule
        for rule in report.graph.rules
        if len(rule.when_all) == 1 and rule.when_all[0].option == "region"
    )
    hidden = set(region_rule.hide_cards)
    assert {"users", "aov", "new", "returning", "resid_users_cohort"} <= hidden


def test_a_level_trends_endpoint_label_is_not_percent_formatted():
    """Regression: `fmt` (a percentage) used to double as `Trend.fmt`, so a
    level's own sparkline endpoint rendered as a percentage of itself."""
    html = _fixture().as_raw_html()
    assert "+1,219.0%" not in html  # the old bug: contribution fmt on a level
    # The Trend endpoint now shares the headline Metric's own plain format.
    assert html.count("1,219.0") >= 2


@pytest.mark.parametrize(
    ("level_fmt", "expected"),
    [
        (
            Number(decimals=2),
            {"spend": "1,081.00", "paid": "645.00", "resid_spend_channel": "91.00"},
        ),
        # An unlisted card takes the default; the residual is in its parent's units.
        (
            {"spend": Number(decimals=0, prefix="$"), "organic": Number(decimals=3)},
            {
                "spend": "$1,081",
                "paid": "645.0",
                "organic": "345.000",
                "resid_spend_channel": "$91",
            },
        ),
    ],
    ids=["one_format", "mapping"],
)
def test_level_fmt_formats_the_large_number_and_the_end_label(level_fmt, expected):
    report = _short_fixture(level_fmt=level_fmt)
    for node_id, text in expected.items():
        metric, trend = _metric_for(report, node_id), _trend_for(report, node_id)
        assert (metric.fmt(metric.value), trend.fmt(metric.value)) == (text, text)


_RATE = (0.030, 0.0303, 0.031)


@pytest.mark.parametrize(
    ("levels", "level_fmt", "text"),
    [
        (_RATE, None, "0.0310"),
        ((0.30, 0.305, 0.31), None, "0.310"),
        # The largest level decides, wherever it falls: 0.9 needs three decimals, 1.2 one.
        ((0.9, 0.5, 0.031), None, "0.031"),
        ((1.2, 1.0, 0.8), None, "0.8"),
        ((0.0, 0.0, 0.0), None, "0.0"),
        ((4e-10, 4.1e-10, 4.2e-10), None, "0.00000000"),
        (_RATE, Number(decimals=1), "0.0"),
        (_RATE, {"p": Number(decimals=0)}, "0.0310"),
    ],
    ids=["0.031", "0.31", "falling", "crosses_1", "zeros", "capped", "explicit", "left_out"],
)
def test_a_small_level_gets_enough_decimals_by_default(levels, level_fmt, text):
    parent = (1000.0, 1040.0, 1081.0)
    rest = tuple(p - a for p, a in zip(parent, levels, strict=True))
    report = DriverTree(
        {"p": parent, "a": levels, "b": rest},
        {"p": "P", "a": "A", "b": "B"},
        {"p": (Breakout(key="k", label="k", op="+", children=("a", "b")),)},
        _FMT,
        (0.0, 1.0, 2.0),
        level_fmt=level_fmt,
    )
    metric, trend = _metric_for(report, "a"), _trend_for(report, "a")
    assert (metric.fmt(metric.value), trend.fmt(metric.value)) == (text, text)


def test_a_residual_takes_the_default_its_parent_gets():
    # The child covers 92%, leaving 0.00248: 0.00248 by its own size, 0.0025 by its parent's.
    report = DriverTree(
        {"p": _RATE, "a": tuple(0.92 * level for level in _RATE)},
        {"p": "P", "a": "A"},
        {"p": (Breakout(key="k", label="k", op="+", children=("a",)),)},
        _FMT,
        (0.0, 1.0, 2.0),
    )
    metric = _metric_for(report, "resid_p_k")
    assert metric.fmt(metric.value) == "0.0025"


@pytest.mark.parametrize(
    ("level_fmt", "width", "label"),
    [
        (Number(decimals=1), 44, "1,081.0"),
        # Only the residual's label is long, and every card makes room for it.
        ({"spend": lambda v: "91 a week" if v == 91.0 else "-"}, 53, "91 a week"),
    ],
    ids=["short", "long"],
)
def test_every_sparkline_leaves_the_same_room_for_the_longest_end_label(level_fmt, width, label):
    report = _short_fixture(level_fmt=level_fmt)
    assert {_trend_for(report, node_id).endpoint_width for node_id, _ in report.graph.nodes} == {
        width
    }
    assert f">{label}</text>" in report.as_raw_html()


@pytest.mark.parametrize(
    ("level_fmt", "match"),
    [
        ({"spned": Number()}, r"level_fmt.*'spned'.*'spend', 'paid', 'organic'"),
        ({"paid": "$"}, r"level_fmt\['paid'\] must be callable"),
    ],
    ids=["unknown_id", "not_callable"],
)
def test_a_level_fmt_mapping_is_checked(level_fmt, match):
    with pytest.raises(SpecError, match=match):
        _short_fixture(level_fmt=level_fmt)


def test_a_custom_chrome_is_threaded_through_every_card():
    """Regression: cards used to always build with `DEFAULT_CHROME` while the
    `Graph` got the caller's, so any non-default chrome raised a mismatch."""
    chrome = replace(DEFAULT_CHROME, title_size=20)
    report = _fixture(chrome=chrome)
    for _node_id, card in report.graph.nodes:
        assert card.chrome == chrome
    assert "font-size:20px" in report.as_raw_html()


def test_an_event_affecting_an_unknown_node_is_refused():
    # A misspelled id would otherwise leave the event on the shared strip while
    # silently dropping its card marker and caption, reading as missing data.
    with pytest.raises(SpecError, match="affects unknown nodes"):
        _fixture(events=(TimelineEvent(at=1.0, label="typo", color="#c33", affects=("nope",)),))


def test_an_event_may_target_an_injected_residual():
    # Residuals join the node set late, so validation must run after they exist.
    report = _short_fixture(
        events=(TimelineEvent(at=1.0, label="ok", color="#c33", affects=("resid_spend_channel",)),)
    )
    assert report.measure().width > 0


def test_a_long_caption_grows_the_card_by_exactly_its_extra_rows():
    # A substring check over the flattened DOM is not sufficient here: the
    # full caption string is present in the markup even when a row has been
    # visually clipped by CSS (`overflow:hidden` + `text-overflow:ellipsis`),
    # and a caption short enough to wrap onto only a couple of lines could
    # never have caught either the whitespace-collapsing or the wide-glyph
    # clipping this guarantee has to live with. This instead pins the
    # *resolved* row count -- past the old eight-line neighborhood -- and
    # the measured pixel height, which a substring search cannot fake.
    usable = _ROOT_CARD_WIDTH - 2 * (DEFAULT_CHROME.padding + DEFAULT_CHROME.border_width)
    budget = _budget(usable, DEFAULT_CHROME.caption_size, DEFAULT_CHROME.char_width_ratio)
    sentence = "Edge labels are measured against the parent's starting value, not its own."
    long_caption = " ".join([sentence] * 12)

    def _rows(caption: str) -> int:
        return len(text_line_plan(caption, budget=budget, max_lines=len(caption) + 1))

    def _resolved(caption: str) -> tuple[int, int]:
        """The card's actual resolved (row count, expanded height in px)."""
        card = dict(_fixture(caption=caption).graph.nodes)["revenue"]
        block = next(
            r for r in card.content if isinstance(r, TextBlock) and r.variant == "caption"
        )
        return block.max_lines, card.measure().expanded_height

    short_rows, long_rows = _rows(sentence), _rows(long_caption)
    assert short_rows == 1
    assert long_rows > 8  # genuinely needs more than eight rows, not just a couple

    # Both absolute figures include the card's own-change subtitle row; the
    # delta assertion below is what actually pins the caption behaviour and is
    # independent of that baseline.
    short_resolved, long_resolved = _resolved(sentence), _resolved(long_caption)
    assert short_resolved == (short_rows, 250)
    assert long_resolved == (long_rows, 415)

    line_h = line_height(DEFAULT_CHROME.caption_size, DEFAULT_CHROME)
    # Every extra row is a whole new line at the caption's own line height --
    # no gap in between, since it continues the same TextBlock -- so the
    # card's growth must match the extra row count exactly, not just "grow
    # some": that's what "the card grows to fit" actually promises.
    assert long_resolved[1] - short_resolved[1] == (long_rows - short_rows) * line_h


def test_a_trade_off_warning_hides_with_the_alternative_it_describes():
    # The warning names two specific siblings, so it must not live on the
    # parent card: that card survives every switch and would keep warning
    # about cards the reader can no longer see. `_tradeoff_fixture` has two
    # breakouts (`split` and `alt`), so `combo` is an actual switcher and the
    # host really does disappear when the reader picks the other option.
    report = _tradeoff_fixture()
    html = report.as_raw_html()
    hosts = {
        node_id
        for node_id, card in report.graph.nodes
        if any(isinstance(a, Callout) and "trade-off" in a.text for a in card.content)
    }
    assert hosts, "expected a trade-off callout somewhere"
    parents = {"combo"}  # the switcher parent in _tradeoff_fixture
    assert not (hosts & parents), f"callout must not sit on a switcher parent: {hosts & parents}"
    assert "trade-off" in html

    split_host = hosts & {"a", "b"}
    assert split_host, f"expected the trade-off host among split's children, got {hosts}"
    other_option_rules = [
        rule
        for rule in report.graph.rules
        for atom in rule.when_all
        if atom.control.card_id == "combo" and atom.option != "split"
    ]
    assert other_option_rules, "expected a state rule for combo's non-default option"
    assert all(split_host <= set(rule.hide_cards) for rule in other_option_rules), (
        f"host {split_host} must be hidden once combo switches away from split"
    )


def test_a_trade_off_host_resolves_by_id_when_sibling_titles_collide():
    # `a` and `b` share a title in this fixture. If the host were still
    # resolved by title -- the bug this lookup was changed to fix -- the
    # shared title could resolve to the wrong sibling. `tradeoff_pairs`
    # returns breakout children in order, so `a` must host the warning and
    # `b` must not, regardless of the identical titles.
    report = _tradeoff_duplicate_titles_fixture()
    cards = dict(report.graph.nodes)

    def _has_tradeoff_callout(card):
        return any(isinstance(item, Callout) and "trade-off" in item.text for item in card.content)

    assert _has_tradeoff_callout(cards["a"])
    assert not _has_tradeoff_callout(cards["b"])


def test_an_observed_domain_stays_nondegenerate_for_a_flat_subnormal_series():
    # A flat series falls back to padding by its own magnitude, but at
    # subnormal scale that pad underflows to zero and leaves both endpoints on
    # the original value. A domain whose bounds are equal has no extent to
    # project a trend into, so the endpoints are nudged apart instead.
    lo, hi = _observed_domain([5e-324] * 4)
    assert lo < hi

    # The ordinary flat cases the fallback was written for still pad normally.
    assert _observed_domain([0.0] * 4) == (-0.1, 0.1)
    normal_lo, normal_hi = _observed_domain([3.0] * 4)
    assert (normal_lo, normal_hi) == (2.7, 3.3)


def test_a_report_with_no_events_has_no_strip():
    # The strip indexes events against the cards. With no events and no title
    # it would be a bare axis restating the x range every card already draws,
    # so it is omitted rather than reserving header space for nothing.
    report = _fixture(events=())
    assert report.measure().graph_top == 0
    assert report.header == ()


def test_the_strip_carries_no_wording_of_its_own():
    # The strip's contents are the caller's events -- deploys, holidays,
    # experiments -- so this module ships no heading that could misdescribe
    # them. A blocklist of retired words would let the next hardcoded
    # heading through, so assert structurally instead: every text element
    # the strip paints must be a week tick or one of the caller's own event
    # labels, leaving nowhere for library prose to hide.
    event = TimelineEvent(at=1.0, label="Rollout", color="#4C72B0", affects=("revenue",))
    strip = _fixture(events=(event,)).header[0]
    assert isinstance(strip, InlineSvg)  # the strip is measured SVG, not a text adornment
    painted = re.findall(r"<text\b[^>]*>(.*?)</text>", strip.svg)
    assert painted, "the strip should paint its week ticks"
    for text in painted:
        assert re.fullmatch(r"W\d+", text) or event.label in text, text


def test_a_supplied_strip_title_renders_verbatim():
    title = "Deploys and incidents, Q3"
    html = _fixture(strip_title=title).as_raw_html()
    assert title in html


def test_a_strip_title_earns_a_strip_even_with_no_events():
    # A caller who names the strip has asked for it; honour that over the
    # empty-events shortcut.
    report = _fixture(events=(), strip_title="Release windows")
    assert report.measure().graph_top > 0
    assert "Release windows" in report.as_raw_html()


def test_strip_title_must_be_a_str_or_none():
    with pytest.raises(SpecError, match="strip_title must be a str or None"):
        _fixture(strip_title=123)  # ty: ignore[invalid-argument-type]


def test_an_additive_shortfall_at_the_endpoint_alone_still_injects_a_residual():
    # An additive slice's edge labels are endpoint deltas, exactly like a
    # factorization's are endpoint log-shares. A shortfall confined to the last
    # observation therefore misstates every label, but averaged over a long
    # window its mean relative gap falls under RESIDUAL_WARN -- so the mean
    # alone would inject nothing and refuse nothing while the numbers on the
    # page failed to add up to the parent's own move.
    weeks = 200
    parent = [1000.0 * (1.002**i) for i in range(weeks)]
    first = [value * 0.6 for value in parent]
    second = [value * 0.4 for value in parent]
    second[-1] = second[-1] * 0.70  # 12% shortfall, last point only

    mean_gap = identity_gap(parent, [first, second], "+")
    assert mean_gap < RESIDUAL_WARN, "fixture must dilute below the mean threshold"

    report = DriverTree(
        {"p": parent, "a": first, "b": second},
        {"p": "Parent", "a": "A", "b": "B"},
        {"p": (Breakout(key="k", label="by parts", op="+", children=("a", "b")),)},
        _FMT,
        list(range(weeks)),
    )
    html = report.as_raw_html()
    assert "Unattributed" in html

    # With the residual present the rendered edges reconcile with the parent.
    rendered = " ".join(wire.label or "" for wire in report.graph.wires)
    contributions = [float(match) for match in re.findall(r"([+-]\d+\.\d)%", rendered)]
    parent_change = (parent[-1] - parent[0]) / parent[0] * 100.0
    assert len(contributions) == 3  # two declared children plus the residual
    assert abs(sum(contributions) - parent_change) < 0.5


def test_x_coordinates_spanning_an_infinite_range_are_refused():
    # Each coordinate is finite and the gaps are equal, but the span overflows.
    # It feeds the period count and the plot projection, so an infinite span
    # has to be refused here rather than surfacing as a raw arithmetic error.
    with pytest.raises(SpecError, match="spans too many orders of magnitude"):
        DriverTree(
            {"p": (10.0, 20.0, 30.0), "a": (4.0, 8.0, 12.0), "b": (6.0, 12.0, 18.0)},
            {"p": "P", "a": "A", "b": "B"},
            {"p": (Breakout(key="k", label="kk", op="+", children=("a", "b")),)},
            _FMT,
            (-1e308, 0.0, 1e308),
        )


def test_a_child_that_subtracts_from_its_parent_is_accepted():
    # Growth accounting is the canonical case: DAU = retained + new +
    # resurrected - churned, where churn is negative by nature. The
    # credibility statistics work in log space and so require positive levels,
    # but that requirement was enforced globally, refusing an arithmetically
    # sound decomposition. A signed child now takes the same path an injected
    # residual already takes -- rendered, with no ribbon and no claimed
    # direction, rather than refused.
    weeks = 12
    dau = [100_000.0 * (1.01**i) for i in range(weeks)]
    retained = [value * 0.78 for value in dau]
    new = [value * 0.16 for value in dau]
    resurrected = [value * 0.09 for value in dau]
    churned = [-value * 0.03 for value in dau]

    report = DriverTree(
        {"d": dau, "r": retained, "n": new, "s": resurrected, "c": churned},
        {"d": "DAU", "r": "Retained", "n": "New", "s": "Resurrected", "c": "Churned"},
        {"d": (Breakout(key="m", label="by movement", op="+", children=("r", "n", "s", "c")),)},
        _FMT,
        list(range(weeks)),
    )

    labels = [wire.label or "" for wire in report.graph.wires]
    assert len(labels) == 4
    # The negative term reports a negative contribution, and claims no
    # direction since no log-scale interval exists for it.
    assert any(label.startswith("-") and "ns" in label for label in labels)
    # Every declared child still reconciles with the parent's own change.
    contributions = [float(m) for m in re.findall(r"([+-][\d.]+)%", " ".join(labels))]
    parent_change = (dau[-1] - dau[0]) / dau[0] * 100.0
    assert abs(sum(contributions) - parent_change) < 0.5


def test_a_series_crossing_zero_has_no_multiplicative_noise_model():
    assert _has_multiplicative_noise([1.0, 2.0, 3.0])
    assert not _has_multiplicative_noise([1.0, 0.0, 3.0])
    assert not _has_multiplicative_noise([1.0, -2.0, 3.0])
    assert not _has_multiplicative_noise([1.0, float("inf")])


def test_an_omitted_operator_is_inferred_from_the_series():
    # The operator is derivable: a genuine sum reconciles under "+" and is off
    # by orders of magnitude under "x". Omitting it must produce exactly what
    # declaring it produces.
    weeks = 12
    users = [50_000.0 * (1.017**i) for i in range(weeks)]
    aov = [41.8 * (1.004**i) for i in range(weeks)]
    revenue = [u * a for u, a in zip(users, aov, strict=True)]
    series = {"r": revenue, "u": users, "a": aov}
    titles = {"r": "Revenue", "u": "Users", "a": "AOV"}
    x = list(range(weeks))

    declared = DriverTree(
        series,
        titles,
        {"r": (Breakout(key="d", label="by driver", op="x", children=("u", "a")),)},
        _FMT,
        x,
    ).as_raw_html()
    inferred = DriverTree(
        series,
        titles,
        {"r": (Breakout(key="d", label="by driver", children=("u", "a")),)},
        _FMT,
        x,
    ).as_raw_html()
    assert declared == inferred


def test_an_uninferable_operator_names_the_breakout_and_refuses():
    weeks = 12
    parent = [1000.0 * (1.01**i) for i in range(weeks)]
    with pytest.raises(SpecError, match="operator could not be inferred"):
        DriverTree(
            {"p": parent, "a": [1.0] * weeks, "b": [2.0] * weeks},
            {"p": "P", "a": "A", "b": "B"},
            {"p": (Breakout(key="k", label="kk", children=("a", "b")),)},
            _FMT,
            list(range(weeks)),
        )


def test_a_card_states_its_own_change_distinct_from_its_contribution():
    # Two percentages appear per child and they answer different questions:
    # the card's subtitle is its own change over the window, the wire's label
    # is its contribution to the parent's change. They diverge whenever a
    # child is small relative to its parent, so pin both on one fixture where
    # the gap is large -- a region that grew ~90% on its own while moving the
    # total only ~6 points.
    weeks = 12
    big = [600_000.0 * (1.005**i) for i in range(weeks)]
    small = [40_000.0 * (1.06**i) for i in range(weeks)]
    total = [a + b for a, b in zip(big, small, strict=True)]

    report = DriverTree(
        {"t": total, "b": big, "s": small},
        {"t": "Total", "b": "Big", "s": "Small"},
        {"t": (Breakout(key="g", label="by region", op="+", children=("b", "s")),)},
        _FMT,
        list(range(weeks)),
    )
    cards = {card.title: card for _, card in report.graph.nodes}

    own_small = (small[-1] - small[0]) / small[0] * 100.0
    contribution_small = (small[-1] - small[0]) / total[0] * 100.0
    assert own_small > 80.0 and contribution_small < 10.0, "fixture must separate them"

    assert cards["Small"].subtitle == _FMT(own_small)
    assert any(wire.label == _FMT(contribution_small) for wire in report.graph.wires)
    # The parent states its own change too, and the contributions sum to it.
    assert cards["Total"].subtitle == _FMT((total[-1] - total[0]) / total[0] * 100.0)


def test_a_card_whose_base_is_not_positive_states_no_own_change():
    # A percentage measured from zero or from a negative level misleads: a
    # churn term growing more negative would read as growth.
    weeks = 12
    dau = [100_000.0 * (1.01**i) for i in range(weeks)]
    retained = [value * 0.97 for value in dau]
    churned = [-value * 0.03 for value in dau]

    report = DriverTree(
        {"d": dau, "r": retained, "c": churned},
        {"d": "DAU", "r": "Retained", "c": "Churned"},
        {"d": (Breakout(key="m", label="by movement", op="+", children=("r", "c")),)},
        _FMT,
        list(range(weeks)),
    )
    cards = {card.title: card for _, card in report.graph.nodes}
    assert cards["Churned"].subtitle is None
    assert cards["Retained"].subtitle is not None


def test_a_signed_parent_decomposed_additively_is_accepted():
    # Extends growth accounting one level: churn split by reason, where every
    # level in the subtree is negative. The parent's log-scale delta is only
    # needed by the multiplicative branch, so an all-additive decomposition of
    # a signed parent must not be pushed through a positivity check its own
    # arithmetic never required.
    weeks = 12
    churned = [-3000.0 * (1.01**i) for i in range(weeks)]
    voluntary = [value * 0.6 for value in churned]
    involuntary = [value * 0.4 for value in churned]

    report = DriverTree(
        {"c": churned, "v": voluntary, "i": involuntary},
        {"c": "Churned", "v": "Voluntary", "i": "Involuntary"},
        {"c": (Breakout(key="k", label="by reason", op="+", children=("v", "i")),)},
        _FMT,
        list(range(weeks)),
    )
    assert len(report.graph.wires) == 2
    # No log-scale interval exists anywhere here, so nothing claims a direction.
    assert all("ns" in (wire.label or "") for wire in report.graph.wires)


def test_the_two_percentages_share_one_sign_convention():
    # A card's own change and a wire's contribution are contrasted in the
    # documentation, so they must not disagree about how a positive number
    # looks. The wire labels force an explicit "+"; with an unsigned formatter
    # the subtitle would silently drop it.
    weeks = 12
    users = [50_000.0 * (1.017**i) for i in range(weeks)]
    aov = [41.8 * (1.004**i) for i in range(weeks)]
    revenue = [u * a for u, a in zip(users, aov, strict=True)]

    report = DriverTree(
        {"r": revenue, "u": users, "a": aov},
        {"r": "Revenue", "u": "Users", "a": "AOV"},
        {"r": (Breakout(key="d", label="by driver", op="x", children=("u", "a")),)},
        Number(decimals=1),  # unsigned on purpose
        list(range(weeks)),
    )
    subtitles = [card.subtitle for _, card in report.graph.nodes]
    assert all(text is not None and text.startswith("+") for text in subtitles)
    assert all((wire.label or "").startswith("+") for wire in report.graph.wires)
