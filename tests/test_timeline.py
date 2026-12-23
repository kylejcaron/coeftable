import html
import itertools
import math
import re

import pytest

from coeftable._svg_layout import _CHAR_WIDTH_RATIO, _clip_label, _projector
from coeftable.errors import SpecError
from coeftable.graph.timeline import (
    _DASH_ARRAY,
    _INSET,
    _LABEL_FONT_SIZE,
    _LABEL_HALO,
    _MIN_HEIGHT,
    _MIN_WIDTH,
    _TICK_FONT_SIZE,
    _TICK_MAX_COUNT,
    _TITLE_FONT_SIZE,
    TimelineEvent,
    _anchor_and_budget,
    _min_tick_gap,
    _tick_positions,
    _tick_stride,
    default_period_label,
    events_for,
    timeline_strip,
)
from coeftable.theme import DEFAULT


def _events() -> tuple[TimelineEvent, ...]:
    return (
        TimelineEvent(at=3.0, label="price +8% rollout", color="#c33", affects=("aov", "revenue")),
        TimelineEvent(at=8.0, label="spring promo", color="#3c3", affects=("users", "revenue")),
    )


def test_events_reach_only_the_cards_they_affect():
    assert len(events_for(_events(), "revenue")) == 2
    assert len(events_for(_events(), "aov")) == 1
    assert events_for(_events(), "unrelated") == ()


def test_fanned_out_event_keeps_its_coordinate_colour_and_label():
    (event,) = events_for(_events(), "aov")
    assert event.at == 3.0
    assert event.color == "#c33"
    assert event.label == "price +8% rollout"


def test_strip_declares_the_dimensions_it_paints():
    strip = timeline_strip(_events(), x_domain=(0.0, 11.0), width=400, theme=DEFAULT)
    # InlineSvg validates declared-vs-actual on construction, so a mismatch
    # would already have raised. Assert the declared box is what we asked for.
    assert strip.width == 400
    assert strip.height == 96
    assert 'width="400"' in strip.svg


def test_strip_marks_every_event():
    strip = timeline_strip(_events(), x_domain=(0.0, 11.0), width=400, theme=DEFAULT)
    assert strip.svg.count("<circle") == 2
    for event in _events():
        assert event.label in strip.svg
        assert event.color in strip.svg


def test_strip_staggers_consecutive_event_labels_to_different_heights():
    # Scope this to the EVENT labels only. Asserting over every <text> in the
    # strip would also collect tick labels and the title, so the assertion
    # would pass even with no staggering at all.
    strip = timeline_strip(_events(), x_domain=(0.0, 11.0), width=400, theme=DEFAULT)
    ys = [
        fragment.split('y="')[1].split('"')[0]
        for fragment in strip.svg.split("<text")[1:]
        if any(event.label in fragment for event in _events())
    ]
    assert len(ys) == 2
    assert ys[0] != ys[1]


def test_event_rejects_an_empty_affects_list():
    # An event affecting nothing is silently invisible; refuse it.
    with pytest.raises(SpecError, match=r"TimelineEvent.affects must not be empty"):
        TimelineEvent(at=1.0, label="x", color="#000", affects=())


def test_event_rejects_a_non_finite_coordinate():
    with pytest.raises(SpecError, match=r"TimelineEvent.at must be finite"):
        TimelineEvent(at=float("nan"), label="x", color="#000", affects=("a",))


def test_strip_rejects_an_event_outside_the_domain():
    # Placing a pin outside the plotted range would paint outside the declared
    # box and break exact measurement.
    with pytest.raises(SpecError, match="outside"):
        timeline_strip(
            (TimelineEvent(at=99.0, label="x", color="#000", affects=("a",)),),
            x_domain=(0.0, 11.0),
            width=400,
            theme=DEFAULT,
        )


def _event_label_fragments(svg: str) -> list[str]:
    """Isolate the `<text>` fragments belonging to event labels.

    Event labels are the only `<text>` elements with `font-weight="700"` --
    the title uses 600 and tick labels carry no font-weight at all -- so
    this scopes out both without touching the SVG structure.
    """
    return [fragment for fragment in svg.split("<text")[1:] if 'font-weight="700"' in fragment]


def _parse_label_fragment(fragment: str) -> tuple[float, str, str]:
    """Pull `(x, text-anchor, rendered text)` out of one label fragment."""
    x = float(fragment.split(' x="', 1)[1].split('"', 1)[0])
    anchor = fragment.split('text-anchor="', 1)[1].split('"', 1)[0]
    text = html.unescape(fragment.split(">", 1)[1].split("</text>", 1)[0])
    return x, anchor, text


def _label_extent(x: float, anchor: str, text: str) -> tuple[float, float]:
    """Estimated pixel `(left, right)` extent of a label, mirroring the module's approximation."""
    label_width = len(text) * _LABEL_FONT_SIZE * _CHAR_WIDTH_RATIO
    if anchor == "start":
        return x, x + label_width
    if anchor == "end":
        return x - label_width, x
    return x - label_width / 2, x + label_width / 2


def test_strip_keeps_boundary_event_labels_inside_the_declared_width():
    # A centred label at either domain edge would run off the canvas: the
    # projected coordinate sits only `_INSET` px from that edge, well
    # inside half the width of most labels. Boundary events must instead
    # anchor inward, at "start" on the left and "end" on the right.
    width = 400
    events = (
        TimelineEvent(at=0.0, label="quarterly release", color="#c33", affects=("a",)),
        TimelineEvent(at=11.0, label="year-end incident", color="#3c3", affects=("a",)),
    )
    strip = timeline_strip(events, x_domain=(0.0, 11.0), width=width, theme=DEFAULT)
    fragments = _event_label_fragments(strip.svg)
    assert len(fragments) == 2

    parsed = [_parse_label_fragment(fragment) for fragment in fragments]
    for (x, anchor, text), event in zip(parsed, events, strict=True):
        expected_text = f"{event.label} \u00b7 W{int(event.at) + 1}"
        assert text == expected_text  # short enough that no truncation is needed
        left, right = _label_extent(x, anchor, text)
        assert left >= 0
        assert right <= width

    assert parsed[0][1] == "start"  # leftmost event: centring would clip the left edge
    assert parsed[1][1] == "end"  # rightmost event: centring would clip the right edge


def test_strip_keeps_wide_text_inside_the_canvas_and_apart():
    # Widths in the macOS system font: "WWWW" is 36 px at 9px; bold "WW \u00b7 WWWW" 71 px at 10px.
    width = 460
    event = TimelineEvent(at=0.55, label="WW", color="#c33", affects=("a",))
    strip = timeline_strip(
        (event,), x_domain=(0, 10), width=width, theme=DEFAULT, period_label=lambda _: "WWWW"
    )
    (fragment,) = _event_label_fragments(strip.svg)
    x, anchor, text = _parse_label_fragment(fragment)
    assert text == "WW \u00b7 WWWW"
    assert x - {"start": 0, "middle": 71 / 2, "end": 71}[anchor] >= 0
    ticks = re.findall(r'<text x="([\d.]+)"[^>]*text-anchor="(\w+)">WWWW</text>', strip.svg)
    lefts = [float(x) - {"start": 0, "middle": 18, "end": 36}[anchor] for x, anchor in ticks]
    assert lefts[0] >= 0 and lefts[-1] + 36 <= width
    assert all(b - a >= 36 for a, b in itertools.pairwise(lefts))


def test_strip_moves_a_wide_label_no_further_than_the_edge():
    # Bold at 10px in the macOS system font, "PRICE ROLLOUT \u00b7 WK 1" is 118 px wide and
    # "EMEA LAUNCH \u00b7 WK 9" 113 px. They share a row, with room for both.
    events = [
        TimelineEvent(at=at, label=label, color="#c33", affects=("a",))
        for at, label in ((1, "PRICE ROLLOUT"), (5, "WOMENS PROMO"), (9, "EMEA LAUNCH"))
    ]
    strip = timeline_strip(
        events,
        x_domain=(0, 11),
        width=280,
        theme=DEFAULT,
        period_label=lambda index: f"WK {int(index)}",
    )
    labels = [_parse_label_fragment(part) for part in _event_label_fragments(strip.svg)]
    (x1, anchor1, text1), _, (x2, anchor2, text2) = labels
    assert (text1, text2) == ("PRICE ROLLOUT \u00b7 WK 1", "EMEA LAUNCH \u00b7 WK 9")
    left1 = x1 - {"start": 0, "middle": 118 / 2, "end": 118}[anchor1]
    left2 = x2 - {"start": 0, "middle": 113 / 2, "end": 113}[anchor2]
    assert left1 + 118 <= left2
    assert left1 >= 0 and left2 + 113 <= 280


def test_strip_truncates_a_label_that_cannot_fit_even_edge_anchored():
    width = _MIN_WIDTH + 16
    event = TimelineEvent(
        at=0.0,
        label="an extremely long release name that will never fit in this strip",
        color="#c33",
        affects=("a",),
    )
    strip = timeline_strip((event,), x_domain=(0.0, 5.0), width=width, theme=DEFAULT)
    (fragment,) = _event_label_fragments(strip.svg)
    x, anchor, text = _parse_label_fragment(fragment)
    full_text = f"{event.label} \u00b7 W1"

    assert anchor == "start"
    assert text != full_text
    assert text.endswith("\u2026")
    left, right = _label_extent(x, anchor, text)
    assert left >= 0
    assert right <= width


def test_strip_anchors_a_both_edge_overflowing_label_to_its_larger_budget():
    # A label long enough to overflow past both edges once centred must
    # anchor toward whichever side has more room, not whichever side the
    # overflow check happens to test first. Placed near the right edge, the
    # leftward ("end") budget dwarfs the rightward ("start") budget, so
    # anchoring "end" preserves far more of the label.
    width = 200
    x_domain = (0.0, 10.0)
    event = TimelineEvent(
        at=9.9,
        label="a release name so long it cannot fit anchored to either edge alone",
        color="#c33",
        affects=("a",),
    )
    project = _projector(x_domain, width, _INSET)
    x = project(event.at)
    full_label = f"{event.label} \u00b7 W{int(event.at) + 1}"
    half = len(full_label) * _LABEL_FONT_SIZE * _CHAR_WIDTH_RATIO / 2
    low, high = _LABEL_HALO, width - _LABEL_HALO
    start_budget, end_budget = high - x, x - low

    # Confirm the fixture actually exercises the both-edges-overflow branch,
    # with a materially larger budget on the "end" side.
    assert x - half < low
    assert x + half > high
    assert end_budget > start_budget

    strip = timeline_strip((event,), x_domain=x_domain, width=width, theme=DEFAULT)
    (fragment,) = _event_label_fragments(strip.svg)
    _, anchor, text = _parse_label_fragment(fragment)

    assert anchor == "end"
    assert text == _clip_label(full_label, max(end_budget, 0.0), _LABEL_FONT_SIZE)

    start_anchored_alternative = _clip_label(full_label, max(start_budget, 0.0), _LABEL_FONT_SIZE)
    assert len(text) > len(start_anchored_alternative)


def test_strip_rejects_a_width_at_or_below_the_minimum():
    pattern = rf"width must be greater than {_MIN_WIDTH}, got {_MIN_WIDTH}"
    with pytest.raises(SpecError, match=pattern):
        timeline_strip(_events(), x_domain=(0.0, 11.0), width=_MIN_WIDTH, theme=DEFAULT)


def test_strip_rejects_a_height_at_or_below_the_minimum():
    with pytest.raises(
        SpecError, match=rf"height must be greater than {_MIN_HEIGHT}, got {_MIN_HEIGHT}"
    ):
        timeline_strip(
            _events(), x_domain=(0.0, 11.0), width=400, height=_MIN_HEIGHT, theme=DEFAULT
        )


def test_strip_projects_pins_to_the_shared_projector_convention():
    x_domain = (0.0, 11.0)
    width = 400
    events = (
        TimelineEvent(at=3.0, label="a", color="#c33", affects=("x",)),
        TimelineEvent(at=8.0, label="b", color="#3c3", affects=("x",)),
    )
    strip = timeline_strip(events, x_domain=x_domain, width=width, theme=DEFAULT)
    project = _projector(x_domain, width, _INSET)
    for event in events:
        x = project(event.at)
        assert f'cx="{x:.2f}" cy=' in strip.svg
        assert f'x1="{x:.2f}" y1=' in strip.svg
        assert f'x2="{x:.2f}" y2=' in strip.svg


def test_dashed_event_keeps_its_dash_through_fan_out_and_render():
    event = TimelineEvent(at=3.0, label="x", color="#c33", affects=("aov",), dash="dashed")

    (fanned,) = events_for((event,), "aov")
    assert fanned.dash == "dashed"

    strip = timeline_strip((event,), x_domain=(0.0, 11.0), width=400, theme=DEFAULT)
    assert f'stroke-dasharray="{_DASH_ARRAY["dashed"]}"' in strip.svg


def test_strip_keeps_multi_digit_boundary_tick_labels_inside_the_declared_width():
    # "W12" centred on the last tick paints past the right edge, so boundary
    # tick labels anchor inward the way event labels do. Interior ticks stay
    # centred, and no centred label may extend beyond the declared box.
    strip = timeline_strip(
        (TimelineEvent(at=5.0, label="mid", color="#c33", affects=("a",)),),
        x_domain=(0.0, 11.0),
        width=400,
        theme=DEFAULT,
    )
    ticks = re.findall(r'<text x="([\d.]+)"[^>]*text-anchor="(\w+)">(W\d+)</text>', strip.svg)
    assert len(ticks) == 12
    assert ticks[-1][1] == "end"
    assert any(anchor == "middle" for _, anchor, _ in ticks)
    for x_text, anchor, label in ticks:
        if anchor != "middle":
            continue
        half = len(label) * _TICK_FONT_SIZE * _CHAR_WIDTH_RATIO / 2
        assert float(x_text) - half >= 0.0
        assert float(x_text) + half <= 400


def test_strip_clips_a_long_title_to_the_declared_width():
    # A long custom title starting at the left inset would otherwise paint past
    # the declared width and break exact measurement.
    long_title = "Timeline " * 20
    strip = timeline_strip(
        _events(), x_domain=(0.0, 11.0), width=_MIN_WIDTH + 32, theme=DEFAULT, title=long_title
    )
    rendered = strip.svg.split('font-weight="600">')[1].split("</text>")[0]
    assert rendered != html.escape(long_title)
    budget = strip.width - 2 * _INSET
    assert len(rendered) * _TITLE_FONT_SIZE * _CHAR_WIDTH_RATIO <= budget + _TITLE_FONT_SIZE


def test_strip_clips_anchored_tick_labels_on_a_narrow_strip():
    # Anchoring alone is not enough: a large week index on a narrow strip
    # overflows even one-sided, so anchored labels are clipped to their budget.
    width = _MIN_WIDTH + 16
    strip = timeline_strip(
        (TimelineEvent(at=999999.0, label="e", color="#c33", affects=("a",)),),
        x_domain=(999999.0, 1000000.0),
        width=width,
        theme=DEFAULT,
    )
    ticks = re.findall(r'<text x="([\d.]+)"[^>]*text-anchor="(\w+)">(W[^<]*)</text>', strip.svg)
    assert ticks
    for x_text, anchor, label in ticks:
        span = len(label) * _TICK_FONT_SIZE * _CHAR_WIDTH_RATIO
        x = float(x_text)
        low, high = {
            "start": (x, x + span),
            "end": (x - span, x),
            "middle": (x - span / 2, x + span / 2),
        }[anchor]
        assert low >= -0.5
        assert high <= width + 0.5

    # The leftmost tick overflows only to the left of the canvas, so it must
    # anchor "start" and be clipped against the room remaining to its right
    # -- not against the (irrelevant, and here much smaller) room to its left.
    leftmost_x, leftmost_anchor, leftmost_label = min(ticks, key=lambda tick: float(tick[0]))
    assert leftmost_anchor == "start"
    x = float(leftmost_x)
    right_side_budget = float(width) - x
    assert leftmost_label == _clip_label("W1000000", max(right_side_budget, 0.0), _TICK_FONT_SIZE)


def test_strip_anchors_a_both_edge_overflowing_tick_to_its_larger_budget():
    # A tick label long enough to overflow past both edges of the canvas
    # once centred must anchor toward whichever side has more room, not
    # whichever side the overflow check happens to test first -- the same
    # rule event labels already follow. Placed near the right edge, the
    # leftward ("end") budget dwarfs the rightward ("start") budget.
    width = _MIN_WIDTH + 1
    x_domain = (1e8, 1e8 + 1)
    strip = timeline_strip(
        (TimelineEvent(at=x_domain[0], label="e", color="#c33", affects=("a",)),),
        x_domain=x_domain,
        width=width,
        theme=DEFAULT,
    )
    ticks = re.findall(r'<text x="([\d.]+)"[^>]*text-anchor="(\w+)">(W[^<]*)</text>', strip.svg)
    rightmost_x, rightmost_anchor, rightmost_label = max(ticks, key=lambda tick: float(tick[0]))
    x = float(rightmost_x)
    tick_text = "W100000002"
    half = len(tick_text) * _TICK_FONT_SIZE * _CHAR_WIDTH_RATIO / 2
    expected_anchor, expected_budget = _anchor_and_budget(x, half, 0.0, float(width))

    # Confirm the fixture actually exercises the both-edges-overflow branch.
    assert x - half < 0.0
    assert x + half > width

    assert rightmost_anchor == expected_anchor == "end"
    assert rightmost_label == _clip_label(tick_text, max(expected_budget, 0.0), _TICK_FONT_SIZE)


def test_strip_tick_stride_respects_the_hard_cap_when_label_room_alone_would_not():
    # A generously wide strip over a small integer span has plenty of room
    # for finer label spacing (`_min_tick_gap` is tiny relative to the
    # span) -- without a stride floor of `span / (_TICK_MAX_COUNT - 1)`,
    # the stride would default to the finest ladder step and render nearly
    # one tick per integer, far past the hard cap.
    low, high, width = 0.0, 1000.0, 100_000
    cap_floor = (high - low) / (_TICK_MAX_COUNT - 1)
    assert _min_tick_gap(low, high, width, default_period_label) < cap_floor
    assert _tick_stride(low, high, width, default_period_label) >= cap_floor

    strip = timeline_strip((), x_domain=(low, high), width=width, theme=DEFAULT)
    ticks = re.findall(r'<text x="([\d.]+)"[^>]*text-anchor="(\w+)">(W[^<]*)</text>', strip.svg)
    assert ticks
    assert len(ticks) <= _TICK_MAX_COUNT


def test_strip_replaces_a_near_endpoint_regular_tick_with_the_endpoint():
    # When the stride doesn't divide the span evenly, the regular grid's
    # final tick can land closer to the forced last tick than
    # `_min_tick_gap` allows. Drawing both would overlap, so the
    # near-boundary regular tick is replaced by the endpoint instead of
    # appended alongside it.
    low, high, width = 0.0, 11.0, 200
    stride = _tick_stride(low, high, width, default_period_label)
    start, end = math.ceil(low), math.floor(high)
    regular_grid = list(range(start, end, stride))
    assert regular_grid  # sanity: this domain does produce a regular grid to replace from
    assert end - regular_grid[-1] < _min_tick_gap(low, high, width, default_period_label)

    ticks = _tick_positions(low, high, width, default_period_label)
    assert ticks[-1] == end
    assert regular_grid[-1] not in ticks


def test_strip_bounds_tick_count_and_avoids_overlap_on_a_wide_domain():
    # A domain spanning tens of thousands of steps used to render one tick
    # per integer -- thousands of overlapping labels. The width-aware
    # stride must keep the count bounded and consecutive labels clear of
    # each other, using the module's own font constants to measure extent
    # rather than pasted pixel values.
    strip = timeline_strip((), x_domain=(0.0, 20000.0), width=400, theme=DEFAULT)
    ticks = re.findall(r'<text x="([\d.]+)"[^>]*text-anchor="(\w+)">(W[^<]*)</text>', strip.svg)
    assert ticks
    assert len(ticks) <= _TICK_MAX_COUNT

    extents = []
    for x_text, anchor, label in ticks:
        span = len(label) * _TICK_FONT_SIZE * _CHAR_WIDTH_RATIO
        x = float(x_text)
        left, right = {
            "start": (x, x + span),
            "end": (x - span, x),
            "middle": (x - span / 2, x + span / 2),
        }[anchor]
        extents.append((left, right))

    for (_, right), (left, _) in itertools.pairwise(extents):
        assert right <= left


def test_strip_keeps_svg_size_bounded_for_a_very_large_domain():
    # Before the width-aware stride, 0..20000 at one tick per integer
    # rendered a ~3.5 MB SVG (20003 tick elements). The stride must keep
    # the whole strip small regardless of how large the domain is.
    strip = timeline_strip((), x_domain=(0.0, 20000.0), width=400, theme=DEFAULT)
    assert len(strip.svg.encode()) < 5_000


def test_strip_sizes_tick_spacing_from_the_widest_endpoint_label():
    # A negative domain renders its widest label at the LOW end ("W-19999")
    # while the high end is just "W1". Sizing from the high end alone would
    # overlap badly, so both integer endpoints are measured.
    strip = timeline_strip(
        (TimelineEvent(at=-10000.0, label="e", color="#c33", affects=("a",)),),
        x_domain=(-20000.0, 0.0),
        width=400,
        theme=DEFAULT,
    )
    ticks = [
        (float(x), anchor, label)
        for x, anchor, label in re.findall(
            r'<text x="([-\d.]+)"[^>]*text-anchor="(\w+)">(W[^<]*)</text>', strip.svg
        )
    ]
    assert len(ticks) >= 2
    assert any(label.startswith("W-") for _, _, label in ticks)
    for (x1, anchor, label), (x2, _, _) in itertools.pairwise(ticks):
        span = len(label) * _TICK_FONT_SIZE * _CHAR_WIDTH_RATIO
        right = {"start": x1 + span, "end": x1, "middle": x1 + span / 2}[anchor]
        assert right <= x2 + 0.5


def test_a_strip_paints_no_caption_when_no_title_is_given():
    # `title` defaults to None so the module ships no wording of its own. A
    # substring check cannot prove that -- assert structurally that the only
    # text painted is the axis's own week ticks, so any future built-in
    # heading fails here rather than riding along unnoticed.
    strip = timeline_strip((), x_domain=(0.0, 11.0), width=_MIN_WIDTH + 200, theme=DEFAULT)
    painted = re.findall(r"<text\b[^>]*>(.*?)</text>", strip.svg)
    assert painted, "the strip should still paint its week ticks"
    assert all(re.fullmatch(r"W\d+", text) for text in painted), painted


def test_a_supplied_title_is_the_only_non_tick_text():
    strip = timeline_strip(
        (), x_domain=(0.0, 11.0), width=_MIN_WIDTH + 200, theme=DEFAULT, title="Release windows"
    )
    painted = re.findall(r"<text\b[^>]*>(.*?)</text>", strip.svg)
    non_ticks = [text for text in painted if not re.fullmatch(r"W\d+", text)]
    assert non_ticks == ["Release windows"]


def test_default_output_is_unchanged_and_ticks_still_read_w1_w2_and_so_on():
    # Callers who pass nothing must render exactly what they did before
    # `period_label` existed.
    strip_implicit = timeline_strip(_events(), x_domain=(0.0, 11.0), width=400, theme=DEFAULT)
    strip_explicit = timeline_strip(
        _events(),
        x_domain=(0.0, 11.0),
        width=400,
        theme=DEFAULT,
        period_label=default_period_label,
    )
    assert strip_implicit.svg == strip_explicit.svg

    ticks = re.findall(r'<text x="[\d.]+"[^>]*text-anchor="\w+">(W\d+)</text>', strip_implicit.svg)
    assert ticks == [f"W{i + 1}" for i in range(12)]


def test_strip_wires_a_custom_period_label_to_ticks_pins_and_spacing():
    x_domain = (0.0, 200.0)
    width = 400

    def wide_label(index: float) -> str:
        return f"Period {int(index) + 1:04d} of the fiscal calendar year"

    event = TimelineEvent(at=50.0, label="launch", color="#c33", affects=("a",))

    default_strip = timeline_strip((event,), x_domain=x_domain, width=width, theme=DEFAULT)
    custom_strip = timeline_strip(
        (event,), x_domain=x_domain, width=width, theme=DEFAULT, period_label=wide_label
    )

    default_tick_count = default_strip.svg.count("<text") - len(
        _event_label_fragments(default_strip.svg)
    )
    custom_tick_count = custom_strip.svg.count("<text") - len(
        _event_label_fragments(custom_strip.svg)
    )
    assert default_tick_count == len(_tick_positions(*x_domain, width, default_period_label))
    assert custom_tick_count == len(_tick_positions(*x_domain, width, wide_label))
    # The wide formatter must spread ticks out further, so the same domain
    # and width render strictly fewer of them.
    assert custom_tick_count < default_tick_count

    # The event pin carries the custom label too, unclipped here since the
    # projected x sits centred with ample budget on both sides.
    (fragment,) = _event_label_fragments(custom_strip.svg)
    _, _, text = _parse_label_fragment(fragment)
    assert text == f"launch \u00b7 {wide_label(event.at)}"

    # Isolated proof that the wider label -- not something else -- is what
    # coarsens the stride: `_min_tick_gap`/`_tick_stride` widen when fed the
    # custom formatter over the identical domain and width.
    assert _min_tick_gap(*x_domain, width, wide_label) > _min_tick_gap(
        *x_domain, width, default_period_label
    )
    assert _tick_stride(*x_domain, width, wide_label) > _tick_stride(
        *x_domain, width, default_period_label
    )


def test_strip_clips_a_pathological_period_label_to_the_declared_width():
    # A formatter is caller-supplied and may return anything, including
    # something absurdly long. It must go through the same clipping as
    # every other label rather than painting past the declared width.
    width = _MIN_WIDTH + 32

    def absurd_label(index: float) -> str:
        return "X" * 500

    event = TimelineEvent(at=2.0, label="e", color="#c33", affects=("a",))
    strip = timeline_strip(
        (event,),
        x_domain=(0.0, 5.0),
        width=width,
        theme=DEFAULT,
        period_label=absurd_label,
    )

    ticks = re.findall(r'<text x="([\d.]+)"[^>]*text-anchor="(\w+)">(X*\u2026?)</text>', strip.svg)
    assert ticks
    for x_text, anchor, label in ticks:
        assert len(label) < 500  # actually clipped, not painted whole
        span = len(label) * _TICK_FONT_SIZE * _CHAR_WIDTH_RATIO
        x = float(x_text)
        low, high = {
            "start": (x, x + span),
            "end": (x - span, x),
            "middle": (x - span / 2, x + span / 2),
        }[anchor]
        assert low >= -0.5
        assert high <= width + 0.5

    (fragment,) = _event_label_fragments(strip.svg)
    x, anchor, text = _parse_label_fragment(fragment)
    assert text != f"e \u00b7 {absurd_label(event.at)}"  # confirms clipping actually happened
    left, right = _label_extent(x, anchor, text)
    assert left >= -0.5
    assert right <= width + 0.5
