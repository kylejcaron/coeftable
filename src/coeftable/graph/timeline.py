"""Timeline events: cross-card markers for releases, campaigns, and incidents.

A `TimelineEvent` is declared once and fanned out to every card it affects
(`events_for`), each becoming an ordinary `coeftable.cards.Event` on that
card's captions and plot rules. `timeline_strip` renders a standalone,
full-width index of every event -- not a globally aligned axis, since graph
cards sit at different canvas positions and a shared x-axis across the tree
would misrepresent that.
"""

from __future__ import annotations

import html
import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import cast

from coeftable._svg_layout import (
    _BOLD,
    _MIN_LABEL_GAP,
    _SEMIBOLD,
    _SLIGHT,
    _clip_label,
    _mean_width,
    _projector,
    _text_width,
)
from coeftable.annotations import Dash
from coeftable.cards import Event, InlineSvg
from coeftable.errors import SpecError
from coeftable.theme import Theme

_DASHES = ("solid", "dashed", "dotted")
_DASH_ARRAY = {"solid": None, "dashed": "2,2", "dotted": "1,2"}

_INSET = 8
_TITLE_Y = 13.0
_TITLE_FONT_SIZE = 11
_LABEL_ROWS = (26.0, 44.0)
_SPINE_MARGIN = 24.0
_TICK_LEN = 4.0
_TICK_LABEL_OFFSET = 14.0
_TICK_FONT_SIZE = 9
_CIRCLE_R = 3.5
_LABEL_FONT_SIZE = 10.0

# Human-readable stride ladder for tick spacing -- the same "1-2-5"
# convention `coeftable.svg.nice_ticks` uses for plot axes, kept to whole
# numbers since tick positions here are integer week indices.
_TICK_STRIDE_STEPS = (1.0, 2.0, 5.0)

# Hard ceiling on rendered ticks, independent of the width-aware stride
# below: a very large `width` could otherwise still ask for more ticks than
# are worth rendering, so no accepted input can produce unbounded output.
_TICK_MAX_COUNT = 50

# Half of the event label's stroke-width halo (`stroke-width="3"`), which
# paints outside the glyphs' own outline on every side. Kept clear of both
# canvas edges so the halo itself never bleeds past the declared width.
_LABEL_HALO = 1.5

# `_projector` divides the plotting span by `width - 2 * _INSET`; at or
# below this the span collapses to zero or goes negative, producing an
# inverted or degenerate projection. `_MIN_WIDTH` instead leaves a usable
# span of `2 * _INSET` px between the two insets.
_MIN_WIDTH = 4 * _INSET

# The spine sits `_SPINE_MARGIN` above the bottom edge. A usable strip needs
# the spine to clear the lower label row -- including the 4px gap where each
# event's stem begins -- with enough headroom left over to also fit the
# tick labels rendered `_TICK_LABEL_OFFSET` below the spine.
_MIN_HEIGHT = int(_LABEL_ROWS[-1]) + 4 + int(_SPINE_MARGIN) + int(_TICK_LABEL_OFFSET)


def default_period_label(index: float) -> str:
    """Label a zero-based period index; the shipped default reads W1, W2, ..."""
    return f"W{int(index) + 1}"


def _non_empty_str(value: object, *, name: str) -> None:
    if not isinstance(value, str) or not value:
        raise SpecError(f"{name} must be a non-empty str")


def _finite(value: object, *, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SpecError(f"{name} must be a number, got {type(value).__name__}")
    if not math.isfinite(value):
        raise SpecError(f"{name} must be finite")


def _member(value: object, allowed: tuple[str, ...], *, name: str) -> None:
    if not isinstance(value, str) or value not in allowed:
        raise SpecError(f"{name} must be one of {allowed}, got {value!r}")


def _canonical(value: object, *, name: str) -> tuple[object, ...]:
    """Snapshot an input sequence while presenting malformed inputs as specs."""
    if isinstance(value, (str, bytes)):
        raise SpecError(f"{name} must be a sequence of entries, not a string")
    try:
        return tuple(cast(Iterable[object], value))
    except TypeError as error:
        raise SpecError(f"{name} must be a sequence") from error


def _esc(text: str) -> str:
    """Escape text for safe embedding as SVG attribute or element content."""
    return html.escape(text, quote=True)


@dataclass(frozen=True, slots=True)
class TimelineEvent:
    """One global event, fanned out to every card it affects.

    Mirrors `coeftable.cards.Event` (`label`, `color`, `dash`, `at`) and adds
    `affects`: the node ids that receive this event's marker, on both the
    affected card's plot/captions (`events_for`) and the standalone timeline
    strip (`timeline_strip`).
    """

    at: float
    label: str
    color: str
    affects: tuple[str, ...]
    dash: Dash = "dotted"

    def __post_init__(self) -> None:
        """Validate fields."""
        _finite(self.at, name="TimelineEvent.at")
        _non_empty_str(self.label, name="TimelineEvent.label")
        _non_empty_str(self.color, name="TimelineEvent.color")
        affects = _canonical(self.affects, name="TimelineEvent.affects")
        object.__setattr__(self, "affects", affects)
        if not affects:
            raise SpecError("TimelineEvent.affects must not be empty")
        for index, node_id in enumerate(affects):
            _non_empty_str(node_id, name=f"TimelineEvent.affects[{index}]")
        if len(set(affects)) != len(affects):
            raise SpecError("TimelineEvent.affects must not contain duplicates")
        _member(self.dash, _DASHES, name="TimelineEvent.dash")


def events_for(events: Sequence[TimelineEvent], card_id: str) -> tuple[Event, ...]:
    """Select the events affecting `card_id`, mapped to card-facing `Event`s.

    Declaration order is preserved; a `card_id` matched by no event's
    `affects` returns an empty tuple.
    """
    return tuple(
        Event(label=event.label, color=event.color, dash=event.dash, at=event.at)
        for event in events
        if card_id in event.affects
    )


def _domain(value: tuple[float, float], *, name: str) -> tuple[float, float]:
    low, high = value
    _finite(low, name=f"{name}[0]")
    _finite(high, name=f"{name}[1]")
    if high < low:
        raise SpecError(f"{name} must be ordered (low <= high)")
    return (float(low), float(high))


def _validate_strip_size(width: int, height: int) -> None:
    if width <= _MIN_WIDTH:
        raise SpecError(f"timeline_strip.width must be greater than {_MIN_WIDTH}, got {width}")
    if height <= _MIN_HEIGHT:
        raise SpecError(f"timeline_strip.height must be greater than {_MIN_HEIGHT}, got {height}")


def _anchor_and_budget(x: float, half: float, low: float, high: float) -> tuple[str, float]:
    """Choose a text-anchor and pixel budget for text of half-width `half` centred at `x`.

    Centring text on its projected coordinate clips it near either domain
    edge -- the strip's viewport doesn't grow to fit text, so a
    boundary-adjacent element's centred text runs straight off the canvas.

    When centring spills past exactly one edge, anchor away from it: at the
    start for a left spill, at the end for a right spill. Spilling past BOTH
    means neither side of `x` has room for the centred text within
    `[low, high]`, so no anchor can show it whole; pick the side with more
    room, since anchoring to the cramped side would truncate to almost
    nothing.
    """
    overflows_left = x - half < low
    overflows_right = x + half > high
    if overflows_left and overflows_right:
        start_budget, end_budget = high - x, x - low
        if end_budget >= start_budget:
            return "end", end_budget
        return "start", start_budget
    if overflows_left:
        return "start", high - x
    if overflows_right:
        return "end", x - low
    return "middle", 2 * min(x - low, high - x)


def _place_event_label(x: float, label: str, width: int) -> tuple[float, str, str]:
    """Choose the x, the text-anchor and the (possibly truncated) label of a pin at `x`.

    A label that fits centred by its mean width stays centred: when its wide
    characters would pass an edge, it only moves until it is flush with it.
    Anchoring it there instead would move it by half its width, into the next label.

    Otherwise delegates the anchor/budget choice to `_anchor_and_budget`; see
    there for how two-sided overflow is resolved. Truncates with an ellipsis when
    the chosen side still cannot fit the label.

    The pin, its stem, and its dot stay on `x` regardless -- only the text moves.
    """
    half = _text_width(label, _LABEL_FONT_SIZE, bold=_BOLD) / 2
    low, high = _LABEL_HALO, width - _LABEL_HALO
    mean_half = _mean_width(label, _LABEL_FONT_SIZE) / 2
    if low <= x - mean_half and x + mean_half <= high and 2 * half <= high - low:
        return min(max(x, low + half), high - half), "middle", label
    anchor, budget = _anchor_and_budget(x, half, low, high)
    return x, anchor, _clip_label(label, max(budget, 0.0), _LABEL_FONT_SIZE, bold=_BOLD)


def _min_tick_gap(
    low: float, high: float, width: int, period_label: Callable[[float], str]
) -> float:
    """Minimum domain-unit spacing between adjacent ticks that keeps their labels apart.

    Derived from the pixel width of the widest label the domain will render,
    converted to domain units via the strip's pixels-per-unit. Both integer
    endpoints are measured rather than assuming the high end is widest: with
    the default formatter, a negative domain renders labels like `W-19999`
    at the LOW end while the high end is just `W1`, so sizing from the high
    end alone would overlap badly -- a caller-supplied `period_label` can
    just as easily be lopsided the other way.

    The budget is 1.5x the label width rather than 1x: the first and last
    ticks anchor inward (`text-anchor="start"`/`"end"`) instead of
    centring, so their box extends a full label width to one side instead
    of half a label width each way. A boundary-adjacent pair therefore
    needs `0.5 * width + 1.0 * width` of clearance, not `width`.
    """
    span = high - low
    if span <= 0:
        return 0.0
    plot_width = max(width - 2 * _INSET, 1.0)
    endpoint_labels = (period_label(float(math.ceil(low))), period_label(float(math.floor(high))))
    min_gap_px = 0.0
    for label in endpoint_labels:
        mean = _mean_width(label, _TICK_FONT_SIZE)
        # Wide characters need more only where they would visibly overlap. A label narrow
        # enough to stay centred on the first or last tick takes half its width each way.
        size = _text_width(label, _TICK_FONT_SIZE)
        reach = size if size / 2 <= _INSET else 1.5 * size
        min_gap_px = max(min_gap_px, 1.5 * mean + _MIN_LABEL_GAP, reach - _SLIGHT)
    return min_gap_px * span / plot_width


def _tick_stride(low: float, high: float, width: int, period_label: Callable[[float], str]) -> int:
    """Choose an integer period stride so tick labels neither overlap nor exceed the hard cap.

    Rounds `_min_tick_gap` up to a human-readable step (1, 2, 5, 10, 20,
    50, ...) -- the same "1-2-5" ladder `coeftable.svg.nice_ticks` uses for
    plot axes -- instead of an arbitrary divisor, so strides read
    naturally. `_TICK_MAX_COUNT` bounds the count regardless, since a wide
    enough strip could otherwise still want more ticks than are worth
    rendering.
    """
    span = high - low
    if span <= 0:
        return 1
    min_stride = max(
        _min_tick_gap(low, high, width, period_label), span / (_TICK_MAX_COUNT - 1), 1e-9
    )
    magnitude = 10.0 ** math.floor(math.log10(min_stride))
    stride = next(
        (step * magnitude for step in _TICK_STRIDE_STEPS if min_stride <= step * magnitude),
        10.0 * magnitude,
    )
    return max(math.ceil(stride), 1)


def _tick_positions(
    low: float, high: float, width: int, period_label: Callable[[float], str]
) -> list[int]:
    """Integer tick positions across `[low, high]`, strided to avoid overlap and unbounded output.

    Always keeps the first and last integer in range so boundary ticks stay
    anchored and clipped the way they already are. When the stride doesn't
    divide the span evenly, the regular grid's final tick can land closer
    to the forced last tick than `_min_tick_gap` allows -- appending both
    would overlap, so that near-boundary regular tick is replaced by the
    endpoint instead of drawn alongside it. The mandatory first tick is
    never dropped this way, even on a domain too narrow to keep both ends
    apart -- the same case the pre-existing anchor-and-clip handling
    already accepts.
    """
    start, end = math.ceil(low), math.floor(high)
    if end < start:
        return []
    stride = _tick_stride(low, high, width, period_label)
    ticks = list(range(start, end, stride))
    if not ticks:
        return [end]
    if len(ticks) > 1 and end - ticks[-1] < _min_tick_gap(low, high, width, period_label):
        ticks[-1] = end
    elif ticks[-1] != end:
        ticks.append(end)
    return ticks


def timeline_strip(
    events: Sequence[TimelineEvent],
    *,
    x_domain: tuple[float, float],
    width: int,
    theme: Theme,
    height: int = 96,
    title: str | None = None,
    period_label: Callable[[float], str] = default_period_label,
) -> InlineSvg:
    """Render a full-width strip indexing every event over `x_domain`.

    Draws a horizontal spine with a width-aware tick stride across
    `x_domain`, and per event a colour-matched dashed stem from a staggered
    label height down to an `r=3.5` dot on the spine. Labels alternate
    between two heights by event index to reduce collisions, and carry a
    `theme.surface` stroke halo so they stay legible over the spine and
    ticks.

    `title` renders as a caption at the top and defaults to `None`, which
    renders no caption at all. The strip carries whatever the caller's events
    happen to be -- deploys, holidays, experiments -- so any wording this
    module chose would misdescribe someone's data.

    `period_label` maps a zero-based period index to its tick and event-pin
    text, and defaults to `default_period_label` (`W1`, `W2`, ...). It also
    sizes tick spacing (`_min_tick_gap`), so a wider custom label spreads
    ticks further apart to keep them from overlapping. Rendered labels are
    still clipped to the strip's declared width regardless of what the
    formatter returns.

    Projects `at` to pixels with `coeftable.svg`'s own inset convention, so a
    marker on a card sparkline and a pin here agree. Raises `SpecError`
    naming the offending event's label if any `at` falls outside `x_domain`
    -- painting outside the declared box would break exact measurement.
    """
    events = tuple(events)
    low, high = _domain(x_domain, name="timeline_strip.x_domain")
    _validate_strip_size(width, height)
    project = _projector((low, high), width, _INSET)
    spine_y = height - _SPINE_MARGIN

    parts = []
    if title is not None:
        # The title starts at the left inset, so its budget is everything up
        # to the opposite inset. A long custom title would otherwise paint
        # past the declared width, which breaks the exact-measurement
        # guarantee.
        title_text = _clip_label(
            title, max(width - 2 * _INSET, 0.0), _TITLE_FONT_SIZE, gap=_INSET, bold=_SEMIBOLD
        )
        parts.append(
            f'<text x="{_INSET:.2f}" y="{_TITLE_Y:.2f}" fill="{_esc(theme.text)}" '
            f'font-size="{_TITLE_FONT_SIZE}" font-weight="600">{_esc(title_text)}</text>'
        )
    parts.append(
        f'<line x1="{_INSET:.2f}" y1="{spine_y:.2f}" x2="{width - _INSET:.2f}" '
        f'y2="{spine_y:.2f}" stroke="{_esc(theme.axis)}" stroke-width="1"/>'
    )

    for tick in _tick_positions(low, high, width, period_label):
        x = project(float(tick))
        parts.append(
            f'<line x1="{x:.2f}" y1="{spine_y:.2f}" x2="{x:.2f}" '
            f'y2="{spine_y + _TICK_LEN:.2f}" stroke="{_esc(theme.axis)}" stroke-width="0.75"/>'
        )
        tick_text = period_label(float(tick))
        # Multi-digit boundary labels centred on the first or last tick paint
        # past the declared width, so anchor them inward the way event labels
        # already are. Interior ticks stay centred on their own coordinate.
        # Anchoring alone is not enough: a large week index on a narrow strip
        # can overflow both sides at once, so `_anchor_and_budget` picks
        # whichever side has more room, same as event labels.
        tick_half = _text_width(tick_text, _TICK_FONT_SIZE, gap=_SLIGHT) / 2
        tick_anchor, tick_budget = _anchor_and_budget(x, tick_half, 0.0, float(width))
        tick_text = _clip_label(tick_text, max(tick_budget, 0.0), _TICK_FONT_SIZE)
        parts.append(
            f'<text x="{x:.2f}" y="{spine_y + _TICK_LABEL_OFFSET:.2f}" '
            f'fill="{_esc(theme.axis)}" font-size="{_TICK_FONT_SIZE}" '
            f'text-anchor="{tick_anchor}">{_esc(tick_text)}</text>'
        )

    for index, event in enumerate(events):
        if not low <= event.at <= high:
            raise SpecError(
                f"TimelineEvent {event.label!r} at={event.at} is outside x_domain {x_domain}"
            )
        x = project(event.at)
        label_y = _LABEL_ROWS[index % len(_LABEL_ROWS)]
        dash = _DASH_ARRAY[event.dash]
        dash_attribute = "" if dash is None else f' stroke-dasharray="{dash}"'
        parts.append(
            f'<line x1="{x:.2f}" y1="{label_y + 4:.2f}" x2="{x:.2f}" y2="{spine_y:.2f}" '
            f'stroke="{_esc(event.color)}" stroke-width="1"{dash_attribute}/>'
        )
        parts.append(
            f'<circle cx="{x:.2f}" cy="{spine_y:.2f}" r="{_CIRCLE_R:.1f}" '
            f'fill="{_esc(event.color)}"/>'
        )
        label = f"{event.label} \u00b7 {period_label(event.at)}"
        text_x, anchor, label = _place_event_label(x, label, width)
        parts.append(
            f'<text x="{text_x:.2f}" y="{label_y:.2f}" fill="{_esc(event.color)}" '
            f'font-size="{_LABEL_FONT_SIZE:.0f}" font-weight="700" text-anchor="{anchor}" '
            f'stroke="{_esc(theme.surface)}" stroke-width="3" '
            f'style="paint-order:stroke">{_esc(label)}</text>'
        )

    body = "".join(parts)
    svg = (
        f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
        f'xmlns="http://www.w3.org/2000/svg">{body}</svg>'
    )
    return InlineSvg(svg, width=width, height=height)
