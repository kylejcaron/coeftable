"""Inline SVG emitters for forest bars, sparklines, and their shared axes."""

from __future__ import annotations

import html
import json
import math
import unicodedata
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime
from itertools import pairwise
from typing import Any, Literal, NamedTuple, cast

from narwhals.typing import IntoDataFrame

from coeftable._points import (
    as_float,
    as_float_range,
    fit_ranges,
    place_x,
    read_lines,
    refuse_column_names,
    refuse_date_marks,
    refuse_date_range,
    refuse_frame_as_traces,
    refuse_tooltip_fields,
)
from coeftable._ranges import series_color
from coeftable.annotations import Layer, ResolvedAnnotation, ResolvedRule
from coeftable.dotplots import DotLayout, DotValues, layout_dots, prepare_dots
from coeftable.errors import SpecError
from coeftable.format import (
    _MONTH_ABBR,
    CalendarStep,
    DateAxis,
    Format,
    Number,
    TimeFormat,
    is_missing,
)
from coeftable.theme import DEFAULT, Theme, _dotplot_color_domain
from coeftable.tooltips import Tooltip, TooltipValues, _date_text, format_tooltip_values

# Frozen and shared, so it is safe as an argument default.
_DEFAULT_FMT = Number()

_TICK_STEPS = (1.0, 2.0, 2.5, 5.0, 10.0)

# Mean glyph width as a fraction of font size, for the sans-serif stack these
# SVGs render in. Approximate by design: it only needs to be good enough to
# decide whether a label would overrun a boundary, never to lay text out.
_CHAR_WIDTH_RATIO = 0.6

_Y_AXIS_TARGET_TICKS = 3
_Y_AXIS_FONT_SIZE = 9.0
_Y_AXIS_LABEL_GAP = 6.0
_Y_AXIS_GUIDE_OPACITY = 0.22


def _nice_step(low: float, high: float, target: int = 4) -> float:
    """Return the round tick spacing for ``[low, high]``: 1, 2, 2.5 or 5 times a power of 10.

    Zero when the span is too small (subnormal) to step.
    """
    raw = (high - low) / max(target, 1)
    magnitude = 10.0 ** math.floor(math.log10(raw)) if raw else 0.0
    return next((m * magnitude for m in _TICK_STEPS if raw <= m * magnitude), 10.0 * magnitude)


def nice_ticks(low: float, high: float, target: int = 4) -> list[float]:
    """Return round tick positions spanning ``[low, high]``.

    Parameters
    ----------
    low, high
        Domain bounds.
    target
        Approximate number of ticks wanted.

    Returns
    -------
    list of float
        Tick positions, empty when the domain is invalid.
    """
    if not (math.isfinite(low) and math.isfinite(high)) or high < low:
        return []
    if high == low:
        return [low]
    span = high - low
    if math.isinf(span):
        # Scale before subtraction; finite endpoints can have an infinite span.
        return [tick * 10 for tick in nice_ticks(low / 10, high / 10, target)]
    step = _nice_step(low, high, target)
    if step == 0:
        # Normalize subnormal spacing before choosing a step; conversion back
        # may map several ticks to the same representable float.
        ticks = {tick / 10 for tick in nice_ticks(low * 10, high * 10, target)}
        return sorted(tick for tick in ticks if low <= tick <= high)
    start = math.ceil(low / step) * step
    count = math.floor((high - start) / step) + 1
    precision = max(0, 1 - math.floor(math.log10(step)))
    return [round(start + i * step, precision) for i in range(max(count, 0))]


_SECONDS_PER_DAY = 86_400.0
_SECONDS_PER_MONTH = 30.4375 * _SECONDS_PER_DAY

# 1970-01-01 (epoch) was a Thursday, 4 days before the *following* Monday
# (3 days after the preceding one), so an epoch-aligned 7-day grid lands on
# Thursdays -- an artifact, not a choice. Offsetting forward by 4 days
# realigns weekly and fortnightly ticks to Monday, the ISO-8601 week start.
_WEEK_PHASE = 4 * _SECONDS_PER_DAY


class _CalendarRung(NamedTuple):
    """One candidate calendar tick granularity.

    `months > 0` steps every whole number of months (ticks always land on
    real first-of-month boundaries); `months == 0` steps every `seconds`
    (the sub-monthly day/week rungs). `label` is how `DateAxis` renders it.
    There is no separate quarter or year rung -- a quarter is `months=3`,
    a year `months=12` -- so month multiples that divide 12 stay year
    aligned and multiples of 12 fall on January.
    """

    label: CalendarStep
    months: int
    seconds: float

    @property
    def average_seconds(self) -> float:
        """Mean length of one step, for comparing against the target spacing."""
        return self.months * _SECONDS_PER_MONTH if self.months else self.seconds


# Finest to coarsest. 2d/3d/14d close the density gap below the week rung --
# without them a 5-14 day span has nowhere to land except >=7 colliding day
# ticks or <3 sparse week ticks. Month multiples 1-6 divide 12 (ticks stay
# aligned within a year); 12 and up are whole years labelled by year alone.
_CALENDAR_RUNGS: tuple[_CalendarRung, ...] = (
    _CalendarRung("day", 0, _SECONDS_PER_DAY),
    _CalendarRung("day", 0, 2 * _SECONDS_PER_DAY),
    _CalendarRung("day", 0, 3 * _SECONDS_PER_DAY),
    _CalendarRung("day", 0, 7 * _SECONDS_PER_DAY),
    _CalendarRung("day", 0, 14 * _SECONDS_PER_DAY),
    _CalendarRung("month", 1, 0.0),
    _CalendarRung("month", 2, 0.0),
    _CalendarRung("month", 3, 0.0),
    _CalendarRung("month", 6, 0.0),
    _CalendarRung("year", 12, 0.0),
    _CalendarRung("year", 24, 0.0),
    _CalendarRung("year", 60, 0.0),
    _CalendarRung("year", 120, 0.0),
)

# Minimum tick count a rung must actually produce over the domain before
# `_select_calendar_rung` will settle on it. A rung's *average* step length
# can fit `target` neatly while producing almost no ticks -- a 29-day span
# divided by target=4 lands on month by average length, but a 29-day window
# contains exactly one month boundary. Below this floor the axis reads as
# empty, so selection steps to the next finer rung instead.
_CALENDAR_TICK_FLOOR = 3


def _uniform_ticks(low: float, high: float, step: float, phase: float = 0.0) -> list[float]:
    """Evenly spaced ticks every `step` seconds, offset by `phase` (the day/week rung case)."""
    start = math.ceil((low - phase) / step) * step + phase
    count = math.floor((high - start) / step) + 1
    return [round(start + i * step, 6) for i in range(max(count, 0))]


def _month_index(dt: datetime) -> int:
    """Linear month count (`year * 12 + month0`), used as a step-aligned grid."""
    return dt.year * 12 + (dt.month - 1)


def _month_start(index: int) -> datetime:
    """First-of-month UTC datetime for a `_month_index` value."""
    year, month0 = divmod(index, 12)
    return datetime(year, month0 + 1, 1, tzinfo=UTC)


def _month_aligned_ticks(low: datetime, high: datetime, step_months: int) -> list[float]:
    """Ticks every `step_months` months, spanning ``[low, high]``.

    A month index is a multiple of `step_months` exactly at quarter starts
    (Jan/Apr/Jul/Oct) when `step_months` is 3 and at year starts (Jan) when
    it is 12, since 12 is divisible by both -- no separate quarter/year
    alignment rule is needed beyond this one grid.
    """
    start_index = -(-_month_index(low) // step_months) * step_months
    start = _month_start(start_index)
    if start < low:
        start_index += step_months
        start = _month_start(start_index)
    ticks: list[float] = []
    index, dt = start_index, start
    while dt <= high:
        ticks.append(dt.timestamp())
        index += step_months
        dt = _month_start(index)
    return ticks


def _rung_ticks(low: float, high: float, rung: _CalendarRung) -> list[float]:
    """Tick positions for one rung, on real calendar boundaries."""
    if rung.months:
        low_dt = datetime.fromtimestamp(low, tz=UTC)
        high_dt = datetime.fromtimestamp(high, tz=UTC)
        return _month_aligned_ticks(low_dt, high_dt, rung.months)
    # Any multiple of a week gets the Monday phase; sub-week day multiples
    # (2d, 3d) have no natural start-of-week to align to, so they stay
    # epoch-uniform -- every day is an equally valid boundary at that scale.
    phase = _WEEK_PHASE if rung.seconds % (7 * _SECONDS_PER_DAY) == 0 else 0.0
    return _uniform_ticks(low, high, rung.seconds, phase)


def _select_calendar_rung(low: float, high: float, target: int) -> _CalendarRung:
    """Pick a rung close to `target` ticks without underflowing the floor.

    Starts from the finest rung whose *average* length still fits `target`
    ticks, then steps to progressively finer rungs while the rung's *actual*
    tick count over ``[low, high]`` is below `_CALENDAR_TICK_FLOOR`. Average
    length alone ignores where the domain falls against real calendar
    boundaries, so it can pick a rung that only crosses one boundary in the
    whole span.
    """
    raw = (high - low) / max(target, 1)
    index = next(
        (i for i, rung in enumerate(_CALENDAR_RUNGS) if raw <= rung.average_seconds),
        len(_CALENDAR_RUNGS) - 1,
    )
    while index > 0 and len(_rung_ticks(low, high, _CALENDAR_RUNGS[index])) < _CALENDAR_TICK_FLOOR:
        index -= 1
    return _CALENDAR_RUNGS[index]


def calendar_ticks(low: float, high: float, target: int = 4) -> list[float]:
    """Return epoch-second tick positions on real calendar boundaries.

    Picks a granularity for the span -- days, weeks, or every N months (with
    a quarter being every 3 months and a year every 12) -- close to `target`
    ticks, then walks real calendar boundaries at that granularity. Months
    run 28-31 days, so monthly-and-up ticks use calendar arithmetic rather
    than a fixed number of seconds; `nice_ticks` is not involved here.

    Parameters
    ----------
    low, high
        Domain bounds, epoch seconds (UTC).
    target
        Approximate number of ticks wanted.

    Returns
    -------
    list of float
        Tick positions, empty when the domain is invalid.
    """
    if not (math.isfinite(low) and math.isfinite(high)) or high < low:
        return []
    if high == low:
        return [low]
    return _rung_ticks(low, high, _select_calendar_rung(low, high, target))


def _projector(domain: tuple[float, float], width: float, inset: float):
    low, high = domain
    span = high - low
    if span <= 0:
        span = 1.0
    inner = width - 2 * inset
    if math.isinf(span):
        scaled_low = low / 2
        scaled_span = high / 2 - scaled_low

        def project_wide(value: float) -> float:
            return inset + (value / 2 - scaled_low) / scaled_span * inner

        return project_wide

    def project(value: float) -> float:
        return inset + (value - low) / span * inner

    return project


@dataclass(frozen=True)
class _PlotArea:
    """Projector and pixel bounds for one annotation-capable plot area."""

    x_domain: tuple[float, float] | None
    y_domain: tuple[float, float] | None
    project_x: Callable[[float], float] | None
    project_y: Callable[[float], float] | None
    left: float
    right: float
    top: float
    bottom: float


_DASH_ARRAY = {"solid": None, "dashed": "2,2", "dotted": "1,2"}


def _annotation_fragments(
    marks: Sequence[ResolvedAnnotation],
    *,
    area: _PlotArea,
    layer: Layer,
    theme: Theme,
) -> list[str]:
    """Project and emit one annotation layer inside `area`; positions are numbers here."""
    fragments: list[str] = []
    for mark in marks:
        if mark.layer != layer:
            continue

        if mark.axis == "x":
            domain, project = area.x_domain, area.project_x
        else:
            domain, project = area.y_domain, area.project_y
        if domain is None or project is None:
            raise RuntimeError(f"Cannot render a {mark.axis}-axis annotation for this plot.")

        low, high = domain
        color = _attr(theme.axis if mark.color is None else mark.color)
        if isinstance(mark, ResolvedRule):
            at = cast(float, mark.at)
            if not low <= at <= high:
                continue
            point = project(at)
            if mark.axis == "x":
                coordinates = (
                    f'x1="{point:.2f}" y1="{area.top:.2f}" x2="{point:.2f}" y2="{area.bottom:.2f}"'
                )
            else:
                coordinates = (
                    f'x1="{area.left:.2f}" y1="{point:.2f}" x2="{area.right:.2f}" y2="{point:.2f}"'
                )
            dash = _DASH_ARRAY[mark.dash]
            dash_attribute = "" if dash is None else f' stroke-dasharray="{dash}"'
            fragments.append(
                f'<line {coordinates} stroke="{color}" stroke-opacity="{mark.opacity:.2f}" '
                f'stroke-width="{mark.width:.2f}"{dash_attribute}/>'
            )
            continue

        start = max(cast(float, mark.start), low)
        end = min(cast(float, mark.end), high)
        if start > end:
            continue
        first, second = sorted((project(start), project(end)))
        if mark.axis == "x":
            geometry = (
                f'x="{first:.2f}" y="{area.top:.2f}" width="{second - first:.2f}" '
                f'height="{area.bottom - area.top:.2f}"'
            )
        else:
            geometry = (
                f'x="{area.left:.2f}" y="{first:.2f}" width="{area.right - area.left:.2f}" '
                f'height="{second - first:.2f}"'
            )
        fragments.append(f'<rect {geometry} fill="{color}" fill-opacity="{mark.opacity:.2f}"/>')
    return fragments


def _svg(width: int, height: int, body: str, *, top: int = 0) -> str:
    """Wrap `body` in an <svg> whose canvas starts at y = `top`."""
    return (
        f'<svg width="{width}" height="{height}" viewBox="0 {top} {width} {height}" '
        f'xmlns="http://www.w3.org/2000/svg" style="display:block;margin:0 auto">'
        f"{body}</svg>"
    )


def _tooltip_extras(
    tooltip: Tooltip | None, values: Sequence[TooltipValues], *, size: int
) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """Validate direct declarations even when there are no selectable points."""
    if tooltip is None:
        if values:
            raise SpecError("TooltipValues require an enabled tooltip.")
        return ()
    if tooltip.fields:
        raise SpecError("Direct plots require TooltipValues, not unresolved Tooltip.fields.")
    return format_tooltip_values(values, size=size, context="Plot tooltip")


def _tooltip_text(value: float | None, fmt: Format) -> str:
    """Format original numbers with contextual errors and no nonfinite JSON."""
    if value is None or is_missing(value):
        return "Missing"
    if value == float("inf"):
        return "∞"
    if value == float("-inf"):
        return "−∞"
    try:
        text = fmt(value)
    except Exception as error:
        raise SpecError("Plot tooltip value formatter failed.") from error
    if not isinstance(text, str):
        raise SpecError("Plot tooltip formatter must return a string.")
    return text


def _inspection_svg(
    width: int,
    height: int,
    body: str,
    *,
    kind: str,
    rect: dict[str, float],
    traces: list[dict[str, Any]],
    theme: Theme,
    tooltip: Tooltip,
    axis: Literal["x", "y"] | None = None,
    top: int = 0,
) -> str:
    """Attach escaped payload v1 without altering existing drawing geometry.

    `axis` names the coordinate selection follows; it is emitted only when set, so
    payloads that select along x by default stay unchanged. `top` is where the canvas
    starts, as in `_svg`; `rect` and the traces keep the plot's own coordinates.
    """
    if rect["right"] <= rect["left"] or rect["bottom"] <= rect["top"]:
        raise SpecError("Enabled plot tooltip requires positive usable dimensions.")
    payload: dict[str, Any] = {
        "version": 1,
        "kind": kind,
        "rect": rect,
        "colors": {"surface": theme.surface, "text": theme.text, "axis": theme.axis},
        "labels": {"value": tooltip.value_label, "x": tooltip.x_label},
        "traces": traces,
    }
    if axis is not None:
        payload["axis"] = axis
    attribute = html.escape(
        json.dumps(payload, allow_nan=False, separators=(",", ":")), quote=True
    )
    return _svg(width, height, body, top=top).replace(
        "<svg ", f'<svg data-ct-tooltip="{attribute}" ', 1
    )


def _sparkline_tooltip_trace(
    trace: Trace,
    xs: Sequence[float | None],
    extras: tuple[tuple[str, tuple[str, ...]], ...],
    *,
    x_domain: tuple[float, float],
    domain: tuple[float, float],
    project_x: Callable[[float], float],
    project_y: Callable[[float], float],
    tooltip: Tooltip,
    fmt: Format,
) -> dict[str, Any]:
    """Retain original observation order, gaps and duplicate x positions.

    `xs` holds `trace.x` as numbers.
    """
    points = []
    if len({len(xs), len(trace.y), len(trace.lower), len(trace.upper)}) != 1:
        raise SpecError("Tooltip plot x/y/interval arrays must have matching lengths.")
    value_fmt = fmt if tooltip.fmt is None else tooltip.fmt
    x_fmt = Number() if tooltip.x_fmt is None else tooltip.x_fmt
    for index, (x, y, lower, upper) in enumerate(
        zip(xs, trace.y, trace.lower, trace.upper, strict=True)
    ):
        if x is None or not math.isfinite(x) or not x_domain[0] <= x <= x_domain[1]:
            continue
        missing = is_missing(y)
        status = (
            "missing"
            if missing
            else "above"
            if cast(float, y) > domain[1]
            else "below"
            if cast(float, y) < domain[0]
            else "value"
        )
        points.append(
            {
                "index": index,
                "x": x,
                "px": project_x(x),
                "py": None
                if missing
                else project_y(max(domain[0], min(domain[1], cast(float, y)))),
                "x_text": _tooltip_text(x, x_fmt),
                "value_text": _tooltip_text(y, value_fmt),
                "lower_text": _tooltip_text(lower, value_fmt),
                "upper_text": _tooltip_text(upper, value_fmt),
                "status": status,
                "extras": [(label, values[index]) for label, values in extras],
            }
        )
    return {"label": trace.label, "color": trace.color, "points": points}


def _tick_anchor(tick_x: float, label: str, width: int, font_size: float = 9.0) -> str:
    """Anchor a tick label inward only when centring it would clip the canvas.

    A centred label whose half-width extends past `0` or `width` is cut off
    by the SVG boundary. Anchoring by tick *index* would over-correct: tick
    generators start at `ceil(low / step) * step`, so the first tick can sit
    a long way inside the left edge and needs no correction at all. Gate on
    the projected position and the label's own estimated width instead, using
    the same character-width approximation as `_clip_label`.
    """
    half = len(label) * font_size * _CHAR_WIDTH_RATIO / 2
    if tick_x - half < 0:
        return "start"
    if tick_x + half > width:
        return "end"
    return "middle"


_MIN_LABEL_GAP = 2.0
# Minimum horizontal gap (px) required between adjacent label boxes for a
# calendar rung to be admitted by `_resolve_collisions`. Non-zero to absorb
# `_CHAR_WIDTH_RATIO`'s approximation error, not because 0px would look fine.


def _label_boxes_at(xs: list[float], texts: list[str], width: int) -> list[tuple[float, float]]:
    """Pixel `(left, right)` extent of each label already projected to `xs`.

    Shared by every collision check in this module -- tick-based (project a
    calendar/numeric position first, via `_label_boxes`) and position-based
    (a grouped super-tick's segment centre, which has no underlying tick to
    project) -- so all of them measure a label identically.
    """
    boxes: list[tuple[float, float]] = []
    for x, text in zip(xs, texts, strict=True):
        label_width = len(text) * 9.0 * _CHAR_WIDTH_RATIO
        anchor = _tick_anchor(x, text, width)
        if anchor == "start":
            left = x
        elif anchor == "end":
            left = x - label_width
        else:
            left = x - label_width / 2
        boxes.append((left, left + label_width))
    return boxes


def _label_boxes(
    ticks: list[float], texts: list[str], project: Callable[[float], float], width: int
) -> list[tuple[float, float]]:
    """Pixel `(left, right)` extent of each tick's label, including `_tick_anchor`'s edge shift.

    Shared by `_select_bare_rung`/`_super_row` and `_render_tick_axis` so a fit
    decision and the actual render can never disagree about where a label sits.
    """
    return _label_boxes_at([project(tick) for tick in ticks], texts, width)


def _fits(boxes: list[tuple[float, float]]) -> bool:
    """Return True when every adjacent pair of label boxes clears `_MIN_LABEL_GAP`."""
    return all(b2[0] - b1[1] >= _MIN_LABEL_GAP for b1, b2 in pairwise(boxes))


def _resolve_collisions(
    xs: list[float], make_texts: Callable[[list[int]], list[str]], width: int
) -> list[str] | None:
    """Resolve label text with a colliding outermost label dropped, or None if none fits.

    `make_texts(kept_indices)` (re)computes label text for whichever subset
    is actually being tried, every time -- dropping an outermost position
    lets it re-anchor context onto whichever position becomes the new first
    or last, so a survivor is never left silently unqualified by a
    neighbour that got dropped. Recomputing from scratch, not slicing the
    full-set labels, is what makes this correct: a bare day number two
    ticks in only reads safely if *its own* predecessor in the rendered set
    shares its month, not the predecessor in the discarded full set.

    Shared by `_select_bare_rung` (sub-row ticks, bare per-index lookup) and
    `_super_row` (grouped labels, recasts via `DateAxis._cascade` over
    group starts) -- one collision-and-drop policy for every row this
    module renders.

    `_tick_anchor` shifts an edge label inward to keep it on-canvas, and
    that shift alone can drag it into its neighbour -- so if the only
    collision involves the first or last position, drop that position's
    *label* (its mark still renders, where the caller draws one) rather
    than rejecting the whole arrangement for one over-dragged edge. Stops
    once fewer than 2 labels would remain, so a 2-position row is never
    blanked down to nothing.
    """
    n = len(xs)

    def arrangement(kept: list[int]) -> list[str] | None:
        kept_texts = make_texts(kept)
        boxes = _label_boxes_at([xs[i] for i in kept], kept_texts, width)
        if not _fits(boxes):
            return None
        out = [""] * n
        for i, text in zip(kept, kept_texts, strict=True):
            out[i] = text
        return out

    full = arrangement(list(range(n)))
    if full is not None:
        return full
    if n < 2:
        return None
    for drop in ([n - 1], [0], [0, n - 1]):
        if n - len(drop) < 2:
            break
        got = arrangement([i for i in range(n) if i not in drop])
        if got is not None:
            return got
    return None


def _bare_label(dt: datetime, step: CalendarStep) -> str:
    """Format `dt` at its own granularity alone, with no coarser context.

    Used only for the two-tier axis's sub-row: coarser context (month or
    year) lives entirely in the grouped super row above it, so the sub-row
    never needs to say more than its own single component.
    """
    if step == "year":
        return str(dt.year)
    if step == "month":
        return _MONTH_ABBR[dt.month - 1]
    return str(dt.day)


def _max_bare_ticks(rung_label: CalendarStep, width: int) -> int:
    """Upper bound on ticks any arrangement of one bare rung could ever admit.

    Lets `_select_bare_rung` skip a rung's datetime/label/collision pass --
    the expensive part of considering it -- once its tick count already
    exceeds what `width` could fit even packed at the rung's own shortest
    possible bare label (`"1"` for day, `"Jan"` for month, `"2024"` for
    year) and the minimum inter-label gap, allowing for the up-to-2 labels
    `_resolve_collisions` may drop from the edges to admit an otherwise
    colliding arrangement. A count beyond this bound (`_select_bare_rung`'s
    call adds the 2-label slack on top of what this returns) can never end
    up admitted -- skipping it changes no selection, only the wasted work
    of computing that it loses.
    """
    min_chars = {"day": 1, "month": 3, "year": 4}[rung_label]
    min_width = min_chars * 9.0 * _CHAR_WIDTH_RATIO
    return max(int((width + _MIN_LABEL_GAP) / (min_width + _MIN_LABEL_GAP)), 1)


def _select_bare_rung(
    low: float,
    high: float,
    target: int,
    *,
    project: Callable[[float], float],
    width: int,
    exclude: frozenset[CalendarStep] = frozenset(),
) -> tuple[_CalendarRung, list[float], list[str]] | None:
    """Pick the calendar rung whose *bare* labels best fit, for the two-tier sub-row.

    Every label is a single bare component (`_bare_label`) with no
    cascading -- narrower than a cascaded label at the same rung, so this
    searches the ladder independently of any cascade-aware selection.

    `exclude` drops whole rung labels (typically `{"year"}`) from
    consideration: a domain spanning multiple years must not let its sub-row
    land on year granularity, or there is nothing coarser left to group by
    in the super row above it -- see `sparkline_axis`.

    Returns None only for a degenerate domain (never for a valid one, since
    `exclude` never empties the whole ladder -- day and month rungs are
    always eligible). Callers passing a non-empty `exclude` should retry
    without it before treating None as truly unresolvable.
    """
    if not (math.isfinite(low) and math.isfinite(high)) or high <= low:
        return None
    best: tuple[tuple[int, int, int], _CalendarRung, list[float], list[str]] | None = None
    for index, rung in enumerate(_CALENDAR_RUNGS):
        if rung.label in exclude:
            continue
        ticks = _rung_ticks(low, high, rung)
        if not ticks or len(ticks) > _max_bare_ticks(rung.label, width) + 2:
            continue
        dts = [datetime.fromtimestamp(t, tz=UTC) for t in ticks]
        texts_all = [_bare_label(dt, rung.label) for dt in dts]
        xs = [project(t) for t in ticks]
        admitted = _resolve_collisions(xs, lambda kept, ta=texts_all: [ta[i] for i in kept], width)
        if admitted is None:
            continue
        shown = sum(1 for text in admitted if text)
        score = (abs(shown - target), -shown, index)
        if best is None or score < best[0]:
            best = (score, rung, ticks, admitted)
    if best is None:
        return None
    return best[1], best[2], best[3]


def _calendar_groups(low: float, high: float, step_months: int) -> list[tuple[datetime, datetime]]:
    """`(start, end)` bounds for every `step_months`-month period overlapping `[low, high]`.

    `step_months=1` gives calendar months, `step_months=12` gives calendar
    years -- both `_super_row`'s grouping levels, so one walk over the same
    `_month_index`/`_month_start` grid (already used by `_month_aligned_ticks`
    for the identical alignment problem on tick positions) covers both
    instead of two near-identical hand-rolled loops.
    """
    high_dt = datetime.fromtimestamp(high, tz=UTC)
    index = _month_index(datetime.fromtimestamp(low, tz=UTC))
    index -= index % step_months  # align to the step's own grid at or before low
    groups: list[tuple[datetime, datetime]] = []
    start = _month_start(index)
    while start < high_dt:
        index += step_months
        end = _month_start(index)
        groups.append((start, end))
        start = end
    return groups


def _super_row(
    sub_step: CalendarStep,
    low: float,
    high: float,
    *,
    project: Callable[[float], float],
    width: int,
) -> tuple[list[float], list[str]] | None:
    """Return grouped super-tick centres and labels for the two-tier axis's coarser row.

    Groups by month when the sub-row is daily, by year when it is monthly --
    the one level up `sub_step` implies. Returns None only when there is
    nothing coarser to group a yearly sub-row by (nothing else does: even a
    single group still renders, one label centred over the whole visible
    span -- see `sparkline_axis`, which always uses the two-tier layout
    rather than falling back to a single row when a group exists).

    Uses `_resolve_collisions` exactly as the sub-row does: a group's label
    centres over its true, domain-clipped pixel span (not its full calendar
    extent -- a January that only starts on the 17th still centres over the
    shorter visible sliver), and the same collision-and-drop policy governs
    it, recasting via `DateAxis._cascade` so a surviving label after a drop
    is never left unqualified by a neighbour that got dropped.
    """
    if sub_step == "day":
        groups = _calendar_groups(low, high, 1)
        group_step: CalendarStep = "month"
    elif sub_step == "month":
        groups = _calendar_groups(low, high, 12)
        group_step = "year"
    else:
        return None
    if not groups:
        return None
    starts = [start for start, _ in groups]
    centers = [
        project((max(start.timestamp(), low) + min(end.timestamp(), high)) / 2)
        for start, end in groups
    ]
    label = DateAxis(step=group_step)
    multi_year = len({start.year for start in starts}) > 1
    admitted = _resolve_collisions(
        centers,
        lambda kept: label._cascade([starts[i] for i in kept], multi_year=multi_year),
        width,
    )
    if admitted is None or not any(admitted):
        return None
    return centers, admitted


def _line_runs(
    x: Sequence[float | None], y: Sequence[float | None]
) -> list[list[tuple[float, float]]]:
    """Group `(x, y)` pairs into runs, breaking at each missing `x` or `y`."""
    runs: list[list[tuple[float, float]]] = []
    current: list[tuple[float, float]] = []

    def _flush() -> None:
        nonlocal current
        if current:
            runs.append(current)
            current = []

    for xi, yi in zip(x, y, strict=True):
        if is_missing(xi) or is_missing(yi):
            _flush()
            continue
        assert xi is not None and yi is not None  # noqa: S101 - is_missing narrows NaN, not None
        current.append((xi, yi))
    _flush()
    return runs


def _band_runs(
    x: Sequence[float | None],
    y: Sequence[float | None],
    lower: Sequence[float | None],
    upper: Sequence[float | None],
) -> list[list[tuple[float, float, float]]]:
    """Group `(x, lower, upper)` triples into runs, breaking at any missing value.

    A run also breaks wherever `y` is missing -- a gap in the estimate drops
    its interval too, even when `lower`/`upper` are themselves still present.
    """
    runs: list[list[tuple[float, float, float]]] = []
    current: list[tuple[float, float, float]] = []

    def _flush() -> None:
        nonlocal current
        if current:
            runs.append(current)
            current = []

    for xi, yi, li, ui in zip(x, y, lower, upper, strict=True):
        if is_missing(xi) or is_missing(yi) or is_missing(li) or is_missing(ui):
            _flush()
            continue
        assert xi is not None and li is not None and ui is not None  # noqa: S101
        current.append((xi, li, ui))
    _flush()
    return runs


def _clamp(value: float, low: float, high: float) -> float:
    """Pin *value* inside `[low, high]`.

    Used for the endpoint label's pixel position -- a single point always
    needs *some* in-bounds spot to sit at. Line/ribbon clipping instead
    uses `_clip_line_run`/`_clip_band_polygon`, which cut at the true
    boundary crossing rather than pinning a point in place.
    """
    return min(high, max(low, value))


def _segment_crossings(
    x0: float, y0: float, x1: float, y1: float, low: float, high: float
) -> list[tuple[float, float]]:
    """Split one line segment at each `low`/`high` crossing via linear interpolation.

    Returns `[(x0, y0), (x1, y1)]` with one point inserted per boundary the
    segment actually crosses, in domain-value space (not pixels) -- callers
    project after clipping, never before. A segment that never crosses
    either bound is returned unchanged.
    """
    points = [(x0, y0), (x1, y1)]
    for bound in (low, high):
        split: list[tuple[float, float]] = [points[0]]
        for (xa, ya), (xb, yb) in pairwise(points):
            if (ya - bound) * (yb - bound) < 0:
                t = (bound - ya) / (yb - ya)
                split.append((xa + t * (xb - xa), bound))
            split.append((xb, yb))
        points = split
    return points


def _clip_line_run(
    run: list[tuple[float, float]], low: float, high: float
) -> list[list[tuple[float, float]]]:
    """Split `run` into its maximal in-bounds sub-runs, clipped to `[low, high]`.

    Each sub-run's boundary endpoints come from `_segment_crossings`, not a
    per-point clamp, so the drawn approach angle into a clip matches the
    real trajectory. A sub-run must be rendered as one continuous polyline,
    never one `<line>` per clipped sub-segment -- fragmenting further loses
    proper vertex joins and reintroduces a visible notch at every zigzag
    point. Operates and returns in domain-value space; the caller projects
    afterward.
    """
    sub_runs: list[list[tuple[float, float]]] = []
    current: list[tuple[float, float]] = []
    for (x0, y0), (x1, y1) in pairwise(run):
        pts = _segment_crossings(x0, y0, x1, y1, low, high)
        for (xa, ya), (xb, yb) in pairwise(pts):
            if low <= (ya + yb) / 2 <= high:
                if not current:
                    current.append((xa, ya))
                current.append((xb, yb))
            elif current:
                sub_runs.append(current)
                current = []
    if current:
        sub_runs.append(current)
    return sub_runs


def _clip_band_polygon(
    poly: list[tuple[float, float]], low: float, high: float
) -> list[tuple[float, float]]:
    """Clip a ribbon polygon to `[low, high]` via Sutherland-Hodgman.

    `poly` and the result are `(x, value)` vertices in raw domain-value
    space -- this must run before projecting to pixels, never after. Pixel
    y is inverted relative to domain value (a larger domain value projects
    to a *smaller* pixel y), so running this same "keep above/below" logic
    on already-projected coordinates silently keeps the wrong side.
    """

    def _clip_edge(
        points: list[tuple[float, float]], bound: float, keep_above: bool
    ) -> list[tuple[float, float]]:
        out: list[tuple[float, float]] = []
        for i, cur in enumerate(points):
            prev = points[i - 1]
            cur_in = cur[1] >= bound if keep_above else cur[1] <= bound
            prev_in = prev[1] >= bound if keep_above else prev[1] <= bound
            if cur_in:
                if not prev_in:
                    t = (bound - prev[1]) / (cur[1] - prev[1])
                    out.append((prev[0] + t * (cur[0] - prev[0]), bound))
                out.append(cur)
            elif prev_in:
                t = (bound - prev[1]) / (cur[1] - prev[1])
                out.append((prev[0] + t * (cur[0] - prev[0]), bound))
        return out

    clipped = _clip_edge(poly, low, keep_above=True)
    if not clipped:
        return []
    return _clip_edge(clipped, high, keep_above=False)


def _out_of_bounds_spans(
    points: list[tuple[float, float]],
    low: float,
    high: float,
    project_x: Callable[[float], float],
) -> list[tuple[float, float, str]]:
    """Return the pixel x-ranges where `points` (domain-value space) sits outside `[low, high]`.

    Each returned `(start_x, end_x, edge)` covers one contiguous
    out-of-bounds stretch; `edge` is `"low"` or `"high"` for the bound it
    clipped against, and `start_x`/`end_x` are the projected
    `_segment_crossings` boundary positions, not the surrounding data
    points' own x. A lone point with no neighbour to form a segment (e.g.
    an isolated value flanked by gaps on both sides) still contributes a
    zero-width span at its own position when it is itself out of bounds --
    without this, a genuinely clipped point that never got a chance to
    cross a boundary would silently raise no cap at all. Returns `[]` when
    `points` never leaves the domain.
    """
    if len(points) < 2:
        if len(points) == 1:
            x0, y0 = points[0]
            if not (low <= y0 <= high):
                px = project_x(x0)
                return [(px, px, "low" if y0 < low else "high")]
        return []
    spans: list[tuple[float, float, str]] = []
    edge: str | None = None
    start_x = 0.0
    for (x0, y0), (x1, y1) in pairwise(points):
        pts = _segment_crossings(x0, y0, x1, y1, low, high)
        for (xa, ya), (_xb, yb) in pairwise(pts):
            mid = (ya + yb) / 2
            out_edge = None if low <= mid <= high else ("low" if mid < low else "high")
            if out_edge is not None:
                if edge != out_edge:
                    if edge is not None:
                        spans.append((start_x, project_x(xa), edge))
                    edge = out_edge
                    start_x = project_x(xa)
            elif edge is not None:
                spans.append((start_x, project_x(xa), edge))
                edge = None
    if edge is not None:
        spans.append((start_x, project_x(points[-1][0]), edge))
    return spans


def _merge_spans(spans: list[tuple[float, float, str]]) -> list[tuple[float, float, str]]:
    """Coalesce overlapping/adjacent spans that share the same edge.

    Several consecutive clipped points -- or a point clipping alongside its
    own ribbon bound -- naturally produce several overlapping spans;
    merging them is what turns that into the single continuous bracket the
    cap actually draws, never a cluster of overlapping marks. Spans on
    different edges never merge together.
    """
    by_edge: dict[str, list[tuple[float, float]]] = {}
    for start, end, edge in spans:
        by_edge.setdefault(edge, []).append((start, end))
    merged: list[tuple[float, float, str]] = []
    for edge, ranges in by_edge.items():
        ranges.sort()
        coalesced = [ranges[0]]
        for start, end in ranges[1:]:
            last_start, last_end = coalesced[-1]
            if start <= last_end:
                coalesced[-1] = (last_start, max(last_end, end))
            else:
                coalesced.append((start, end))
        merged.extend((start, end, edge) for start, end in coalesced)
    return merged


def _hard_clip_id(width: int, top_edge: float, bottom_edge: float) -> str:
    """Return a deterministic id for the hard-clip safety net's `<clipPath>`.

    SVG ids share one namespace across an entire embedding page (e.g. a
    table rendered row by row), so a literal id must never collide between
    two calls with *different* clip rectangles. The id is built directly
    from the rectangle's geometry -- its width and its top/bottom edges
    rounded to 3 decimal places -- as a plain format string, with the
    `.`/`-` characters those numbers introduce mapped to id-safe ones.
    Two calls therefore produce the same id exactly when they name the
    same clip rectangle (to sub-pixel precision), so any shared id is
    always harmless because the clip it references is identical.
    """
    raw = f"clip{width}_{top_edge:.3f}_{bottom_edge:.3f}"
    return raw.replace("-", "m").replace(".", "_")


def _clip_label(text: str, max_width: float, font_size: float) -> str:
    """Truncate `text` with an ellipsis so it fits `max_width` px.

    Approximates each character as `_CHAR_WIDTH_RATIO * font_size` px wide --
    accurate enough to stop an overlong endpoint label from overrunning its
    reserved strip. The strip itself never widens to fit the label.
    """
    budget = max(int(max_width / (font_size * _CHAR_WIDTH_RATIO)), 1)
    if len(text) <= budget:
        return text
    if budget == 1:
        return text[0]
    return text[: budget - 1] + "\u2026"


def _esc(text: str) -> str:
    """Escape `&`, `<` and `>` for safe embedding as `<text>` element content.

    Every tick, endpoint and legend label ultimately traces back to
    caller-controlled data (a `Format` callable's output, or a raw
    `series=` value via `str()`) -- unescaped, a label containing `&`/`<`/`>`
    would emit malformed SVG. Quotes are left alone; nothing here writes
    label text into an attribute value.
    """
    return html.escape(text, quote=False)


def _attr(value: str) -> str:
    """Escape a caller-controlled string for safe use in an SVG attribute."""
    return html.escape(value, quote=True)


CLIP_MARGIN = 18
# Pixel reserve on each side of a forest bar's plotting region when its
# domain bucket contains clipped values -- the strip a `_fade_cap` bleeds
# into. Shared with `spec.Forest`, which decides per bucket whether to
# reserve it at all.


def _fade_id(color: str, flip: bool, vertical: bool = False) -> str:
    """Return a deterministic id for a `_fade_cap` gradient.

    Same collision reasoning as `_hard_clip_id`: SVG ids share one
    namespace across an embedding page, so the id is built from the
    gradient's full content -- its colour and direction. Two calls share
    an id exactly when their gradients are identical, which makes any
    collision harmless.
    """
    safe = "".join(c if c.isalnum() else "_" for c in color)
    if vertical:
        return f"fade{'u' if flip else 'd'}_{safe}"
    return f"fade{'l' if flip else 'r'}_{safe}"


def _fade_cap(
    x: float,
    top: float,
    fade_width: float,
    bar_height: int,
    color: str,
    *,
    flip: bool,
    vertical: bool = False,
) -> str:
    """Continue a clipped bar into the reserved margin as a gradient fade.

    The rectangle starts at the domain edge the bar clipped against and
    fades from the bar's own fill to transparent across `fade_width` px,
    reading as "extends beyond the axis" rather than ending abruptly.
    `flip=True` fades leftward for a low-edge clip. `vertical=True` turns the cap
    for a column bar: it fades downward from `top` across `fade_width` px (upward
    with `flip=True`, ending at `top + fade_width`) and is `bar_height` px wide.
    """
    gid = _fade_id(color, flip, vertical)
    if vertical:
        y_attrs = 'x1="0" y1="1" x2="0" y2="0"' if flip else 'x1="0" y1="0" x2="0" y2="1"'
        return (
            f'<defs><linearGradient id="{gid}" {y_attrs}>'
            f'<stop offset="0" stop-color="{_attr(color)}" stop-opacity="0.75"/>'
            f'<stop offset="1" stop-color="{_attr(color)}" stop-opacity="0"/>'
            f"</linearGradient></defs>"
            f'<rect x="{x:.2f}" y="{top:.2f}" width="{bar_height}" '
            f'height="{fade_width:.2f}" fill="url(#{gid})"/>'
        )
    x_attrs = 'x1="1" y1="0" x2="0" y2="0"' if flip else 'x1="0" y1="0" x2="1" y2="0"'
    return (
        f'<defs><linearGradient id="{gid}" {x_attrs}>'
        f'<stop offset="0" stop-color="{_attr(color)}" stop-opacity="0.75"/>'
        f'<stop offset="1" stop-color="{_attr(color)}" stop-opacity="0"/>'
        f"</linearGradient></defs>"
        f'<rect x="{x:.2f}" y="{top:.2f}" width="{fade_width:.2f}" '
        f'height="{bar_height}" fill="url(#{gid})"/>'
    )


def forest_bar(
    estimate: float | None,
    lower: float | None,
    upper: float | None,
    *,
    domain: tuple[float, float],
    ref: float,
    color: str,
    theme: Theme,
    width: int = 220,
    height: int = 18,
    bar_height: int = 9,
    inset: int = 3,
    margin: int = 0,
    annotations: Sequence[ResolvedAnnotation] = (),
    tooltip: Tooltip | None = None,
    tooltip_values: Sequence[TooltipValues] = (),
) -> str:
    """Render one interval as an inline SVG bar.

    ``tooltip=Tooltip()`` adds passive observation metadata, not scripts.
    ``tooltip_values`` supplies length-one extras; unresolved dataframe fields
    are rejected. Activate composed HTML explicitly with ``interactive_html``.

    The bar spans the interval, a light tick marks the point estimate, and a
    dashed line marks `ref` when it falls inside `domain`.  A bound outside the
    domain, including an unbounded one, is clipped visibly rather than
    silently: with `margin=0` it draws to the edge with a triangular cap;
    with `margin > 0` the bars plot against the inner
    `[margin, width - margin]` region and a clipped bound continues into
    the margin as a gradient fade to transparent (see `_fade_cap`).

    Parameters
    ----------
    estimate
        Point estimate; the tick is omitted when missing or outside `domain`.
    lower, upper
        Interval bounds.  ``None`` means unbounded on that side.
    domain
        Shared x-domain the bar is drawn against.
    ref
        Reference value for the dashed line.
    color
        Bar colour, resolved from a semantic role by the caller.
    theme
        Supplies axis and surface colours.
    annotations
        Resolved x-axis rules and bands rendered around the existing bar, at numbers.
    width, height, bar_height, inset
        Geometry in pixels.
    margin
        Pixel reserve on each side of the plotting region for the fade
        treatment of clipped bounds. `0` (the default) keeps the full
        width for bars and marks clipping with triangular caps instead.

    Returns
    -------
    str
        A complete ``<svg>`` element.
    """
    annotations = tuple(annotations or ())
    low, high = domain
    refuse_date_marks(annotations, name="forest_bar")
    extras = _tooltip_extras(tooltip, tooltip_values, size=1)
    plot_width = width - 2 * margin
    inner_project = _projector(domain, plot_width, inset)

    def project(v: float) -> float:
        return margin + inner_project(v)

    low_value = low if lower is None or is_missing(lower) else lower
    high_value = high if upper is None or is_missing(upper) else upper
    clipped_low = is_missing(lower) or low_value < low
    clipped_high = is_missing(upper) or high_value > high

    x0 = project(max(low_value, low))
    x1 = project(min(high_value, high))
    top = (height - bar_height) / 2
    middle = height / 2
    parts: list[str] = []

    if low <= ref <= high:
        ref_x = project(ref)
        parts.append(
            f'<line x1="{ref_x:.2f}" y1="0" x2="{ref_x:.2f}" y2="{height}" '
            f'stroke="{_attr(theme.axis)}" stroke-width="1" stroke-dasharray="2,2"/>'
        )

    parts.append(
        f'<rect x="{x0:.2f}" y="{top:.2f}" width="{max(x1 - x0, 0.75):.2f}" '
        f'height="{bar_height}" fill="{_attr(color)}" fill-opacity="0.75" '
        f'stroke="{_attr(color)}" stroke-width="0.75"/>'
    )

    if estimate is not None and not is_missing(estimate) and low <= estimate <= high:
        tick_x = project(estimate)
        parts.append(
            f'<line x1="{tick_x:.2f}" y1="{top:.2f}" x2="{tick_x:.2f}" '
            f'y2="{top + bar_height:.2f}" stroke="{_attr(theme.surface)}" stroke-width="1.5"/>'
        )

    if margin:
        fade_width = float(margin - inset)
        if clipped_high:
            parts.append(_fade_cap(x1, top, fade_width, bar_height, color, flip=False))
        if clipped_low:
            parts.append(_fade_cap(x0 - fade_width, top, fade_width, bar_height, color, flip=True))
    else:
        cap = bar_height * 0.6
        if clipped_high:
            tip = width - inset / 2
            parts.append(
                f'<polygon points="{tip:.2f},{middle:.2f} {tip - cap:.2f},{middle - cap:.2f} '
                f'{tip - cap:.2f},{middle + cap:.2f}" fill="{_attr(color)}"/>'
            )
        if clipped_low:
            tip = inset / 2
            parts.append(
                f'<polygon points="{tip:.2f},{middle:.2f} {tip + cap:.2f},{middle - cap:.2f} '
                f'{tip + cap:.2f},{middle + cap:.2f}" fill="{_attr(color)}"/>'
            )
    if not annotations and tooltip is None:
        return _svg(width, height, "".join(parts))
    area = _PlotArea(
        x_domain=domain,
        y_domain=None,
        project_x=project,
        project_y=None,
        left=margin + inset,
        right=width - margin - inset,
        top=0,
        bottom=height,
    )
    body = (
        _annotation_fragments(annotations, area=area, layer="underlay", theme=theme)
        + parts
        + _annotation_fragments(annotations, area=area, layer="overlay", theme=theme)
    )
    if tooltip is not None:
        status = (
            "missing"
            if is_missing(estimate)
            else "left"
            if cast(float, estimate) < low
            else "right"
            if cast(float, estimate) > high
            else "value"
        )
        formatter = Number() if tooltip.fmt is None else tooltip.fmt
        point = {
            "index": 0,
            "x": None,
            "px": None,
            "py": None,
            "x_text": "",
            "value_text": _tooltip_text(estimate, formatter),
            "lower_text": "−∞" if is_missing(lower) else _tooltip_text(lower, formatter),
            "upper_text": "∞" if is_missing(upper) else _tooltip_text(upper, formatter),
            "unbounded_lower": is_missing(lower) or lower == float("-inf"),
            "unbounded_upper": is_missing(upper) or upper == float("inf"),
            "status": status,
            "extras": [(label, values[0]) for label, values in extras],
        }
        return _inspection_svg(
            width,
            height,
            "".join(body),
            kind="forest",
            rect={"left": area.left, "right": area.right, "top": 0, "bottom": height},
            traces=[{"label": "", "color": color, "points": [point]}],
            theme=theme,
            tooltip=tooltip,
        )
    return _svg(width, height, "".join(body))


def _render_tick_axis(
    ticks: list[float],
    *,
    project: Callable[[float], float],
    texts: list[str],
    baseline: float,
    height: int,
    width: int,
    theme: Theme,
) -> list[str]:
    """Render each tick as a mark plus its (already formatted) label.

    `forest_axis` and `sparkline_axis` draw an identical tick mark and label
    per position; only the tick set and how `texts` was produced differ -- a
    plain `Format` call for `forest_axis`, `_select_bare_rung`'s bare
    per-component text (or `_super_row`'s grouped `DateAxis._cascade` call,
    for the two-tier super row) for a temporal `sparkline_axis`. `texts`
    must be the same length as `ticks`; a blank entry draws the tick mark
    with no label, which is how `_resolve_collisions` (via
    `_select_bare_rung`/`_super_row`) resolves an edge-label collision.
    """
    parts: list[str] = []
    for tick, text in zip(ticks, texts, strict=True):
        tick_x = project(tick)
        parts.append(
            f'<line x1="{tick_x:.2f}" y1="{baseline:.2f}" x2="{tick_x:.2f}" '
            f'y2="{baseline + 3:.2f}" stroke="{_attr(theme.axis)}" stroke-width="0.75"/>'
        )
        if text:
            anchor = _tick_anchor(tick_x, text, width)
            parts.append(
                f'<text x="{tick_x:.2f}" y="{height - 2:.2f}" fill="{_attr(theme.axis)}" '
                f'font-size="9" text-anchor="{anchor}">{_esc(text)}</text>'
            )
    return parts


def _dedupe_consecutive_labels(texts: list[str]) -> list[str]:
    """Blank any label whose text repeats its predecessor's, keeping the tick mark.

    A repeated label conveys no information and reads as a rendering bug --
    most often a numeric domain whose tick spacing is finer than the
    formatter's own precision (`Number(decimals=0)` rounding ticks at 0,
    0.25, 0.5, 0.75, 1.0 to "0", "0", "0", "1", "1"). Ticks stay exactly
    where `nice_ticks` put them; only the misleadingly-repeated text is
    dropped, mirroring how `_resolve_collisions` resolves a calendar-tick collision.
    Not used on `DateAxis.labels()`'s output -- its own cascade already
    guarantees no two adjacent calendar ticks format identically.
    """
    out: list[str] = []
    prev: str | None = None
    for text in texts:
        if text and text == prev:
            out.append("")
        else:
            out.append(text)
            if text:
                prev = text
    return out


_SUPER_ROW_OFFSET = 12.0
# Extra px reserved below the sub-row's own label baseline for the grouped
# month/year row -- see `_render_two_tier_axis`.


def _render_two_tier_axis(
    sub_ticks: list[float],
    sub_texts: list[str],
    super_centers: list[float],
    super_texts: list[str],
    *,
    project: Callable[[float], float],
    baseline: float,
    sub_height: int,
    width: int,
    theme: Theme,
) -> list[str]:
    """Render the two-row temporal axis.

    Bare sub-ticks near the spine, grouped month/year labels further out
    with no tick mark of their own, centred over the true pixel span each
    group covers.

    The sub-row is exactly `_render_tick_axis` at `height=sub_height` --
    unlabelled ticks read no differently switching between a one-row and a
    two-row axis, so it is not reimplemented here. The super row is a fixed
    offset further out, text-only.
    """
    parts = _render_tick_axis(
        sub_ticks,
        project=project,
        texts=sub_texts,
        baseline=baseline,
        height=sub_height,
        width=width,
        theme=theme,
    )
    super_y = sub_height - 2 + _SUPER_ROW_OFFSET
    for x, text in zip(super_centers, super_texts, strict=True):
        if text:
            parts.append(
                f'<text x="{x:.2f}" y="{super_y:.2f}" fill="{_attr(theme.muted)}" '
                f'font-size="9" text-anchor="{_tick_anchor(x, text, width)}">{_esc(text)}</text>'
            )
    return parts


def forest_axis(
    *,
    domain: tuple[float, float],
    ref: float,
    fmt: Format,
    theme: Theme,
    width: int = 220,
    height: int = 22,
    inset: int = 3,
    margin: int = 0,
    target_ticks: int = 4,
) -> str:
    """Render the shared x-axis for a set of forest bars.

    Parameters
    ----------
    domain
        Shared x-domain.
    ref
        Reference value for the dashed line.
    fmt
        Callable used to label each tick.
    theme
        Supplies the axis colour and label size.
    width, height, inset
        Geometry in pixels.
    margin
        Pixel reserve on each side matching the bars' own `margin`; the
        axis spine and projection span only the inner region so ticks
        stay aligned with the bars.
    target_ticks
        Approximate number of ticks wanted.

    Returns
    -------
    str
        A complete ``<svg>`` element.
    """
    return _svg(
        width,
        height,
        "".join(
            _forest_axis_parts(domain, ref, fmt, theme, width, height, inset, margin, target_ticks)
        ),
    )


def _forest_axis_parts(
    domain: tuple[float, float],
    ref: float,
    fmt: Format,
    theme: Theme,
    width: int,
    height: int,
    inset: float,
    margin: int = 0,
    target_ticks: int = 4,
) -> list[str]:
    """Render axis fragments for interval and dotplot footers."""
    low, high = domain
    inner_project = _projector(domain, width - 2 * margin, inset)

    def project(v: float) -> float:
        return margin + inner_project(v)

    baseline = 4.0
    parts = [
        f'<line x1="{margin + inset}" y1="{baseline:.2f}" '
        f'x2="{width - margin - inset}" y2="{baseline:.2f}" '
        f'stroke="{_attr(theme.axis)}" stroke-width="0.75"/>'
    ]
    if low <= ref <= high:
        ref_x = project(ref)
        parts.append(
            f'<line x1="{ref_x:.2f}" y1="0" x2="{ref_x:.2f}" y2="{baseline:.2f}" '
            f'stroke="{_attr(theme.axis)}" stroke-width="1" stroke-dasharray="2,2"/>'
        )
    ticks = nice_ticks(low, high, target_ticks)
    texts = _dedupe_consecutive_labels([fmt(t) for t in ticks])
    # Edge anchoring can move otherwise separated numeric labels into each other.
    # Keep every tick mark; omit only text that would overlap an earlier label.
    last_right = -math.inf
    for i, (left, right) in enumerate(_label_boxes(ticks, texts, project, width)):
        if not texts[i]:
            continue
        if left - last_right < _MIN_LABEL_GAP:
            texts[i] = ""
        else:
            last_right = right
    parts.extend(
        _render_tick_axis(
            ticks,
            project=project,
            texts=texts,
            baseline=baseline,
            height=height,
            width=width,
            theme=theme,
        )
    )
    return parts


def _render_band_run(
    run: list[tuple[float, float, float]],
    *,
    low: float,
    high: float,
    project_x: Callable[[float], float],
    project_y: Callable[[float], float],
    color: str,
    clip_id: str,
) -> tuple[list[str], list[str], list[tuple[float, float, str]]]:
    """Render one ribbon run into ghost, real and clip-span parts.

    Returns the fainter true-trajectory ghost polygon (empty when the run
    stays in bounds), the opaque in-domain polygon (clipped when it
    crosses an edge), and the out-of-bounds spans that drive the clip
    caps. The caller layers ghost beneath real and feeds the spans to the
    shared cap pass.
    """
    ghost: list[str] = []
    real: list[str] = []
    upper_pts = [(xi, ui) for xi, _li, ui in run]
    lower_pts = [(xi, li) for xi, li, _ui in run]
    spans = _out_of_bounds_spans(upper_pts, low, high, project_x) + _out_of_bounds_spans(
        lower_pts, low, high, project_x
    )
    top = " ".join(f"{project_x(xi):.2f},{project_y(ui):.2f}" for xi, ui in upper_pts)
    bottom = " ".join(f"{project_x(xi):.2f},{project_y(li):.2f}" for xi, li in reversed(lower_pts))
    if spans:
        ghost.append(
            f'<polygon points="{top} {bottom}" fill="{_attr(color)}" fill-opacity="0.06"/>'
        )
        clipped = _clip_band_polygon(upper_pts + list(reversed(lower_pts)), low, high)
        if clipped:
            band_pts = " ".join(f"{project_x(px):.2f},{project_y(pv):.2f}" for px, pv in clipped)
            real.append(
                f'<g clip-path="url(#{clip_id})"><polygon points="{band_pts}" '
                f'fill="{_attr(color)}" fill-opacity="0.15"/></g>'
            )
    else:
        real.append(
            f'<polygon points="{top} {bottom}" fill="{_attr(color)}" fill-opacity="0.15"/>'
        )
    return ghost, real, spans


def _render_line_run(
    run: list[tuple[float, float]],
    *,
    low: float,
    high: float,
    project_x: Callable[[float], float],
    project_y: Callable[[float], float],
    color: str,
    clip_id: str,
) -> tuple[list[str], list[str], list[tuple[float, float, str]]]:
    """Render one series-line run into ghost, real and clip-span parts.

    Mirrors `_render_band_run` for the estimate line: a translucent ghost
    polyline of the true trajectory when it clips, the opaque in-domain
    polyline pieces (clipped to the domain edge), and the out-of-bounds
    spans for the cap pass.
    """
    ghost: list[str] = []
    real: list[str] = []
    spans = _out_of_bounds_spans(run, low, high, project_x)
    pts = " ".join(f"{project_x(xi):.2f},{project_y(yi):.2f}" for xi, yi in run)
    if spans:
        ghost.append(
            f'<polyline points="{pts}" fill="none" stroke="{_attr(color)}" '
            f'stroke-width="1.5" stroke-opacity="0.35"/>'
        )
        clipped_pieces = "".join(
            '<polyline points="'
            + " ".join(f"{project_x(cx):.2f},{project_y(cy):.2f}" for cx, cy in piece)
            + f'" fill="none" stroke="{_attr(color)}" stroke-width="1.5"/>'
            for piece in _clip_line_run(run, low, high)
        )
        if clipped_pieces:
            real.append(f'<g clip-path="url(#{clip_id})">{clipped_pieces}</g>')
    else:
        real.append(
            f'<polyline points="{pts}" fill="none" stroke="{_attr(color)}" stroke-width="1.5"/>'
        )
    return ghost, real, spans


class Trace(NamedTuple):
    """One overlaid series inside a multi-series sparkline cell.

    Parameters
    ----------
    x, y
        Parallel point positions and estimates, equal length. `x` holds numbers, or
        dates and datetimes; every trace of a plot must hold the same.
    lower, upper
        Parallel interval bounds, equal length to `x`/`y`.
    color
        Line, ribbon, endpoint, ghost-trace and clip-cap colour for this
        trace alone. The reference line uses `sparkline_multi`'s
        `ref_color`, not any trace's `color`.
    show_ribbon
        Draw this trace's uncertainty ribbon. `False` still draws the
        line; it only withholds the ribbon polygon.
    label
        Name of the line in the legend that `sparkline_multi` draws with
        `show_axis=True`, and in tooltips. An empty name is left out of the legend.
    """

    x: Sequence[float | date | None]
    y: Sequence[float | None]
    lower: Sequence[float | None]
    upper: Sequence[float | None]
    color: str
    show_ribbon: bool
    label: str


def _sparkline_y_ticks(domain: tuple[float, float], fmt: Format) -> tuple[list[float], list[str]]:
    ticks = nice_ticks(*domain, target=_Y_AXIS_TARGET_TICKS)
    labels = _dedupe_consecutive_labels([fmt(tick) for tick in ticks])
    return ticks, labels


def _sparkline_y_axis_gutter(domains: Iterable[tuple[float, float]], fmt: Format) -> float:
    """Return the left reserve needed by the widest formatted y tick."""
    widths = [
        len(label) * _Y_AXIS_FONT_SIZE * _CHAR_WIDTH_RATIO
        for domain in domains
        for label in _sparkline_y_ticks(domain, fmt)[1]
        if label
    ]
    return (max(widths) + _Y_AXIS_LABEL_GAP) if widths else 0.0


def _sparkline_y_axis_fragments(
    domain: tuple[float, float],
    fmt: Format,
    *,
    gutter: float,
    left: float,
    right: float,
    project_y: Callable[[float], float],
    theme: Theme,
) -> list[str]:
    ticks, labels = _sparkline_y_ticks(domain, fmt)
    label_x = gutter - _Y_AXIS_LABEL_GAP
    parts: list[str] = []
    for tick, label in zip(ticks, labels, strict=True):
        guide_y = project_y(tick)
        label_baseline = max(
            _Y_AXIS_FONT_SIZE,
            min(guide_y + 3.0, project_y(domain[0]) - 1.0),
        )
        parts.append(
            f'<line x1="{left:.2f}" y1="{guide_y:.2f}" x2="{right:.2f}" y2="{guide_y:.2f}" '
            f'stroke="{_attr(theme.axis)}" stroke-width="0.75" '
            f'stroke-opacity="{_Y_AXIS_GUIDE_OPACITY}"/>'
        )
        if label:
            parts.append(
                f'<text x="{label_x:.2f}" y="{label_baseline:.2f}" fill="{_attr(theme.axis)}" '
                f'font-size="{_Y_AXIS_FONT_SIZE:g}" text-anchor="end">{_esc(label)}</text>'
            )
    return parts


def _aligned_trace(trace: Trace, *, prefix: str, name: str) -> Trace:
    """Return `trace` with iterators kept as tuples, refusing columns of unequal length."""
    read_once: dict[str, Any] = {
        field: tuple(values)
        for field in ("x", "y", "lower", "upper")
        if (values := getattr(trace, field)) is not None and not hasattr(values, "__len__")
    }
    if read_once:
        trace = trace._replace(**read_once)
    size = len(trace.x)
    # A hidden ribbon's bounds are not drawn, so their length does not matter.
    for field in ("y", "lower", "upper") if trace.show_ribbon else ("y",):
        given = len(getattr(trace, field))
        if given != size:
            raise SpecError(
                f"{name}: {prefix}x has {size} values and {prefix}{field} has {given}; "
                "they must have the same length"
            )
    return trace


def _line_names(lines: Sequence[tuple[Trace, bool]], surface: str) -> list[tuple[str, str]]:
    """Return the name and colour of each named line, when two or more are drawn.

    `lines` pairs each trace with whether it has a point to draw.
    """
    if sum(drawn for _, drawn in lines) < 2:
        return []
    for index, (trace, _) in enumerate(lines):
        if trace.label is not None and not isinstance(trace.label, str):
            raise SpecError(
                f"{surface}: traces[{index}].label must be a str, got {type(trace.label).__name__}"
            )
    return [(trace.label, trace.color) for trace, drawn in lines if drawn and trace.label]


def _refuse_axis_fmt(axis_fmt: object, *, show_axis: bool, name: str) -> None:
    """Refuse an x-axis format that has no axis to label, or cannot be called."""
    if axis_fmt is None:
        return
    if not show_axis:
        raise SpecError(f"{name}: axis_fmt can be used only with show_axis=True")
    if not callable(axis_fmt):
        raise SpecError(f"{name}: axis_fmt must be callable")


def _add_axis_and_legend(
    plot: str,
    names: Sequence[tuple[str, str]],
    *,
    clip: bool,
    x_domain: tuple[float, float],
    axis_fmt: Format | TimeFormat | None,
    temporal: bool,
    width: int,
    height: int,
    plot_width: int,
    inset: int,
    x_gutter: float,
    theme: Theme,
) -> tuple[str, int, int]:
    """Put an x-axis under `plot`, and a legend of `names` above it.

    Returns the drawing, the height of its canvas and where the canvas starts. The start
    is above zero by the legend's height, so the plot and its tooltip data keep their
    coordinates. `clip` cuts the plot off at its own edges, as its canvas did, because a
    line that leaves its range is also drawn faintly beyond it.
    """
    if clip:
        # Not a <clipPath>: browsers drop one whose id is first defined by a hidden plot.
        # A style, because page CSS such as `svg{overflow:visible}` beats an attribute.
        plot = (
            f'<svg width="{width}" height="{height}" '
            f'style="width:{width}px;height:{height}px;overflow:hidden">{plot}</svg>'
        )
    axis_parts, axis_height = _sparkline_axis_parts(
        x_domain,
        fmt=axis_fmt or (DateAxis() if temporal else Number()),
        theme=theme,
        temporal=temporal,
        width=width,
        plot_width=plot_width,
        inset=inset,
        x_gutter=x_gutter,
    )
    axis = f'<g transform="translate(0, {height:.2f})">{"".join(axis_parts)}</g>'
    legend = ""
    legend_parts, legend_height = _render_legend(
        names, width=width, inset=inset, theme=theme, wrap=True
    )
    if legend_parts:
        legend = f'<g transform="translate(0, {-legend_height:.2f})">{"".join(legend_parts)}</g>'
    return legend + plot + axis, legend_height + height + axis_height, -legend_height


def _draw_sparkline(
    traces: Sequence[Trace],
    *,
    name: str,
    x_domain: tuple[float | date, float | date] | None,
    domain: tuple[float, float] | None,
    ref: float | None,
    ref_color: str,
    fmt: Format,
    show_y_axis: bool,
    y_axis_fmt: Format | None,
    _y_axis_gutter: float | None,
    show_axis: bool,
    axis_fmt: Format | TimeFormat | None,
    width: int,
    height: int,
    inset: int,
    show_endpoint: bool,
    endpoint_width: int,
    show_clip_indicators: bool,
    annotations: Sequence[ResolvedAnnotation],
    theme: Theme,
    tooltip: Tooltip | None,
    tooltip_values: Sequence[Sequence[TooltipValues]],
) -> str:
    """Draw `sparkline_multi`, naming the surface `name` in errors about its input."""
    _refuse_axis_fmt(axis_fmt, show_axis=show_axis, name=name)
    traces = tuple(traces)
    traces = tuple(
        _aligned_trace(trace, prefix=f"traces[{i}]." if len(traces) > 1 else "", name=name)
        for i, trace in enumerate(traces)
    )
    refuse_tooltip_fields(tooltip, name=name)
    domain = None if domain is None else as_float_range(domain)
    ref = as_float(ref)
    refuse_date_range(domain, ref, name=name)
    placed = place_x([trace.x for trace in traces], x_domain, annotations, name=name)
    x_domain, domain = fit_ranges(
        placed,
        (
            value
            for trace in traces
            for column in (trace.y, trace.lower, trace.upper)
            for value in column
        ),
        ref=ref,
        domain=domain,
    )
    annotations = placed.annotations
    if placed.temporal and tooltip is not None and tooltip.x_fmt is None:
        tooltip = replace(tooltip, x_fmt=_date_text)
    if tooltip_values and len(tooltip_values) != len(traces):
        raise SpecError("Tooltip values require one entry per input trace.")
    extras = (
        [
            _tooltip_extras(
                tooltip, tooltip_values[i] if tooltip_values else (), size=len(trace.x)
            )
            for i, trace in enumerate(traces)
        ]
        if tooltip is not None or tooltip_values
        else []
    )
    per_trace = [
        (
            trace,
            _band_runs(x, trace.y, trace.lower, trace.upper) if trace.show_ribbon else [],
            _line_runs(x, trace.y),
        )
        for trace, x in zip(traces, placed.xs, strict=True)
    ]
    any_runs = any(band_runs or line_runs for _, band_runs, line_runs in per_trace)

    effective_y_fmt = y_axis_fmt or fmt
    y_gutter = 0.0
    if show_y_axis and any_runs:
        required_gutter = _sparkline_y_axis_gutter((domain,), effective_y_fmt)
        y_gutter = required_gutter if _y_axis_gutter is None else _y_axis_gutter
        if y_gutter < required_gutter:
            raise SpecError(
                "Sparkline shared y-axis gutter is narrower than its formatted labels: "
                f"required {required_gutter:.2f}px, got {y_gutter:.2f}px."
            )

    low, high = domain
    right_edge = width - inset
    plot_width = width - endpoint_width if show_endpoint else width
    horizontal_span = plot_width - y_gutter - 2 * inset
    if show_y_axis and any_runs and horizontal_span < 1:
        # A given gutter comes from a table column, whose user never named this function.
        surface = name if _y_axis_gutter is None else "Sparkline"
        raise SpecError(
            f"{surface} horizontal projection span must be at least 1 pixel: "
            f"width ({width}) - endpoint_width "
            f"({endpoint_width if show_endpoint else 0}) - y_axis_gutter "
            f"({y_gutter:.2f}) - 2*inset ({2 * inset}) = {horizontal_span:.2f}; "
            "use a compact y_axis_fmt or increase width."
        )
    inner_project_x = _projector(x_domain, plot_width - y_gutter, inset)

    def project_x(value: float) -> float:
        return y_gutter + inner_project_x(value)

    project_up = _projector(domain, height, inset)

    def project_y(value: float) -> float:
        return height - project_up(value)

    top_edge = project_y(high)
    bottom_edge = project_y(low)
    clip_id = _hard_clip_id(width, top_edge, bottom_edge)
    left_edge = y_gutter + inset
    plot_right = plot_width - inset
    y_axis_parts = (
        _sparkline_y_axis_fragments(
            domain,
            effective_y_fmt,
            gutter=y_gutter,
            left=left_edge,
            right=plot_right,
            project_y=project_y,
            theme=theme,
        )
        if show_y_axis and any_runs
        else []
    )
    ghost_parts: list[str] = []
    parts: list[str] = []
    trace_spans: list[list[tuple[float, float, str]]] = [[] for _ in per_trace]

    for (trace, band_runs, _), spans in zip(per_trace, trace_spans, strict=True):
        for run in band_runs:
            ghost, real, run_spans = _render_band_run(
                run,
                low=low,
                high=high,
                project_x=project_x,
                project_y=project_y,
                color=trace.color,
                clip_id=clip_id,
            )
            ghost_parts.extend(ghost)
            parts.extend(real)
            spans.extend(run_spans)

    if ref is not None and any_runs and low <= ref <= high:
        ref_y = project_y(ref)
        ref_start = left_edge if y_gutter else inset
        parts.append(
            f'<line x1="{ref_start}" y1="{ref_y:.2f}" x2="{right_edge}" y2="{ref_y:.2f}" '
            f'stroke="{_attr(ref_color)}" stroke-width="1" stroke-dasharray="2,2"/>'
        )

    for (trace, _, line_runs), spans in zip(per_trace, trace_spans, strict=True):
        for run in line_runs:
            ghost, real, run_spans = _render_line_run(
                run,
                low=low,
                high=high,
                project_x=project_x,
                project_y=project_y,
                color=trace.color,
                clip_id=clip_id,
            )
            ghost_parts.extend(ghost)
            parts.extend(real)
            spans.extend(run_spans)

    for trace, _, line_runs in per_trace:
        if line_runs and show_endpoint:
            _, ey = line_runs[-1][-1]
            ey_px = project_y(_clamp(ey, low, high))
            label = _clip_label(fmt(ey), max(endpoint_width - 4, 4), 9.0)
            parts.append(
                f'<text x="{right_edge}" y="{ey_px + 3:.2f}" fill="{_attr(trace.color)}" '
                f'font-size="9" text-anchor="end">{_esc(label)}</text>'
            )

    cap_parts: list[str] = []
    for (trace, _, __), spans in zip(per_trace, trace_spans, strict=True):
        if show_clip_indicators and spans:
            for start_x, end_x, edge in _merge_spans(spans):
                edge_y = top_edge if edge == "high" else bottom_edge
                for dy in (-0.5, 0.5):
                    cap_parts.append(
                        f'<line x1="{start_x - 3.0:.2f}" y1="{edge_y + dy:.2f}" '
                        f'x2="{end_x + 3.0:.2f}" y2="{edge_y + dy:.2f}" '
                        f'stroke="{_attr(trace.color)}" stroke-width="0.5" stroke-opacity="0.45"/>'
                    )

    body = y_axis_parts + ghost_parts + parts + cap_parts
    if any(spans for spans in trace_spans):
        body.insert(
            0,
            f'<clipPath id="{clip_id}"><rect x="0" y="{top_edge:.2f}" width="{width}" '
            f'height="{bottom_edge - top_edge:.2f}"/></clipPath>',
        )
    if annotations:
        area = _PlotArea(
            x_domain=x_domain,
            y_domain=domain,
            project_x=project_x,
            project_y=project_y,
            left=left_edge,
            right=plot_width - inset,
            top=top_edge,
            bottom=bottom_edge,
        )
        body = (
            _annotation_fragments(annotations, area=area, layer="underlay", theme=theme)
            + body
            + _annotation_fragments(annotations, area=area, layer="overlay", theme=theme)
        )
    content = "".join(body)
    canvas_height, canvas_top = height, 0
    if show_axis and any_runs:
        content, canvas_height, canvas_top = _add_axis_and_legend(
            content,
            _line_names([(trace, bool(line_runs)) for trace, _, line_runs in per_trace], name),
            clip=bool(ghost_parts),
            x_domain=x_domain,
            axis_fmt=axis_fmt,
            temporal=placed.temporal,
            width=width,
            height=height,
            plot_width=plot_width,
            inset=inset,
            x_gutter=y_gutter,
            theme=theme,
        )
    if tooltip is not None:
        payload_traces = [
            _sparkline_tooltip_trace(
                trace,
                x,
                extra,
                x_domain=x_domain,
                domain=domain,
                project_x=project_x,
                project_y=project_y,
                tooltip=tooltip,
                fmt=fmt,
            )
            for trace, x, extra in zip(traces, placed.xs, extras, strict=True)
        ]
        if any(trace["points"] for trace in payload_traces):
            return _inspection_svg(
                width,
                canvas_height,
                content,
                kind="sparkline",
                rect={
                    "left": left_edge,
                    "right": plot_right,
                    "top": inset,
                    "bottom": height - inset,
                },
                traces=payload_traces,
                theme=theme,
                tooltip=tooltip,
                top=canvas_top,
            )
    return _svg(width, canvas_height, content, top=canvas_top)


def _frame_traces(
    data: IntoDataFrame,
    *,
    x: str | None,
    y: str | None,
    lower: str | None,
    upper: str | None,
    series: str | None,
    series_colors: Mapping[Any, str] | None,
    theme: Theme,
    tooltip: Tooltip | None,
    tooltip_values: Sequence[Sequence[TooltipValues]],
) -> tuple[list[Trace], Tooltip | None, Sequence[Sequence[TooltipValues]]]:
    """Read `sparkline_multi`'s traces, tooltip and tooltip values from a dataframe."""
    if series is None:
        raise SpecError(
            "sparkline_multi: a dataframe needs series, the column that splits its rows into lines"
        )
    if series_colors is not None and not isinstance(series_colors, Mapping):
        raise SpecError(
            "sparkline_multi: series_colors must be a mapping of series value to color"
        )
    lines, tooltip = read_lines(
        data,
        name="sparkline_multi",
        x=x,
        y=y,
        lower=lower,
        upper=upper,
        tooltip=tooltip,
        tooltip_values=tooltip_values,
        series=series,
    )
    traces = [
        Trace(
            x=line.x,
            y=line.y,
            lower=(None,) * len(line.x) if line.lower is None else line.lower,
            upper=(None,) * len(line.x) if line.upper is None else line.upper,
            color=series_color(line.key, index, series_colors, theme),
            show_ribbon=line.lower is not None,
            label=str(line.key),
        )
        for index, line in enumerate(lines)
    ]
    return traces, tooltip, [line.tooltip_values for line in lines]


def sparkline_multi(  # noqa: PLR0913
    traces: Sequence[Trace] | None = None,
    *,
    data: IntoDataFrame | None = None,
    x: str | None = None,
    y: str | None = None,
    lower: str | None = None,
    upper: str | None = None,
    series: str | None = None,
    series_colors: Mapping[Any, str] | None = None,
    x_domain: tuple[float | date, float | date] | None = None,
    domain: tuple[float, float] | None = None,
    ref: float | None = None,
    ref_color: str | None = None,
    fmt: Format = _DEFAULT_FMT,
    show_y_axis: bool = False,
    y_axis_fmt: Format | None = None,
    _y_axis_gutter: float | None = None,
    show_axis: bool = False,
    axis_fmt: Format | TimeFormat | None = None,
    width: int = 220,
    height: int = 30,
    inset: int = 3,
    show_endpoint: bool = True,
    endpoint_width: int = 44,
    show_clip_indicators: bool = True,
    annotations: Sequence[ResolvedAnnotation] = (),
    theme: Theme = DEFAULT,
    tooltip: Tooltip | None = None,
    tooltip_values: Sequence[Sequence[TooltipValues]] = (),
) -> str:
    """Render one or more overlaid series as an inline SVG line plot.

    Give the series as `traces`, or name the columns of a long dataframe::

        sparkline_multi(data=arms, x="month", y="rate", series="arm")

    Rows of a dataframe may come in any order: each line is sorted by `x`. Lines are
    ordered by series value and take the theme's series colours in that order, as in
    `CoefTable.sparkline`. An `x` that repeats within a series is refused, so filter or
    aggregate first. An infinite value, or a lower bound above its upper, is refused.
    Numeric columns are read as floats, so a custom `fmt` receives a float. Traces are
    drawn in the order given and may repeat `x`.

    ``tooltip`` enables passive metadata. ``tooltip_values`` is aligned to
    input traces (empty entries are allowed), with each field matching that
    trace's observations. It does not change ``Trace`` or drawn geometry.
    With a dataframe, use ``Tooltip(fields=...)`` to name its columns instead.

    Generalises `sparkline_bar` to `N` traces sharing one `x_domain` and
    `domain`. All ribbons draw first (each in its own trace colour, gated
    by that trace's `show_ribbon`), then the single dashed reference line
    in `ref_color`, then all series lines on top, then one endpoint label
    per trace that has a line. Clipping, the ghost trace and the clip-cap
    marks are computed independently per trace and drawn in that trace's
    colour, so two traces clipping at overlapping x on the same edge
    still produce two distinct cap pairs rather than one merged pair in
    one trace's colour. The `<clipPath>` itself is geometry-derived
    (`domain`/`height`/`width` only) and is therefore shared and emitted
    at most once, regardless of how many traces clip.

    `x` may hold dates, datetimes or numpy times. `x_domain` and x-axis annotations must then hold
    dates too, and tooltips show dates. Times with a time zone are placed in UTC and
    cannot be mixed with times without one; a plain `date` means midnight on the
    plot's axis and fits beside either. A missing `x` is a gap.
    A `Decimal` in `x_domain`, `domain`, `ref` or an annotation's position is read as
    a float.

    Parameters
    ----------
    traces
        One `Trace` per overlaid series. Each trace's gaps, out-of-domain
        clipping and clip-cap merging are independent of every other
        trace's -- misaligned gaps break each trace's own runs only.
        Give exactly one of `traces` and `data`.
    data
        A pandas, polars or pyarrow dataframe with one row per series and point.
    x, y
        Columns of `data`: the point positions, all numbers or all dates, and the
        estimates. A missing position is refused; a missing estimate is a gap.
    lower, upper
        Columns of `data` with the interval bounds, which draw each line's ribbon.
        Give both, or neither for no ribbons.
    series
        Column of `data` that splits its rows into lines. Required with `data`.
    series_colors
        Colours by series value, for use with `data`. A series left out keeps the
        theme's colour for its position.
    x_domain
        Shared x-domain for every trace's `x`, as numbers, or as dates when `x`
        holds dates. `None` (the default) spans every trace's `x` and the x-axis
        annotations with ``affect_domain=True``.
    domain
        Shared y-domain for every trace's `y`/`lower`/`upper` and for `ref`.
        `None` (the default) spans them all, including the bounds of a trace
        whose ribbon is hidden, and the y-axis annotations with
        ``affect_domain=True``, plus 8% padding.
    ref
        Reference value for the horizontal dashed line, or `None` (the
        default) to draw no reference line.
    ref_color
        Colour of the single shared reference line; `None` (the default)
        means `theme.muted`.
    fmt
        Formats each trace's endpoint value label; `Number()` by default.
    show_y_axis
        Enable the quiet in-cell value scale.
    y_axis_fmt
        Formats y-axis tick labels independently; defaults to `fmt`.
    _y_axis_gutter
        Private reserve override for aligned composite callers.
    show_axis
        Draw the x-axis under the plot, and above it a legend when two or
        more lines are drawn. It needs no settings of its own: it
        follows the plot's x range, `width`, `inset`, endpoint reserve and y-axis.
        A plot with no point to draw has neither.
    axis_fmt
        Formats the x-axis tick labels, for use with `show_axis`. `None` (the default)
        means `DateAxis()` when `x` holds dates and `Number()` otherwise.
    width, height, inset
        Geometry in pixels. `height` is the height of the plot; with `show_axis` the
        ``<svg>`` is taller, by the axis and the legend.
    show_endpoint
        Draw each trace's endpoint value label. Every label anchors at
        the same `x=right_edge`; with several traces this is
        all-or-nothing and uncoordinated across traces -- two traces
        ending at nearby y-values render overlapping text, with no
        automatic vertical nudge (unlike `sparkline_axis`'s two-tier
        collision handling). Keep endpoints apart in the data, or turn
        this off, when traces crowd near the same value.
    endpoint_width
        Fixed pixel reserve carved out of `width` for endpoint labels,
        independent of any label's length. To share one
        `sparkline_axis` between several plots, give it the same `width`, `inset`,
        `show_endpoint` and `endpoint_width`; when `show_y_axis` is enabled, also
        give it the plots' `domain` as `y_axis_domain` and the effective
        `y_axis_fmt`.
    show_clip_indicators
        Draw the clip-cap marks. The line/ribbon clipping and the ghost
        trace happen regardless of this flag -- turning it off only
        removes the cap marks, never the underlying clipping or the
        true-trajectory ghost.
    annotations
        Resolved x- and y-axis rules and bands rendered once around all traces.
        x-axis positions are dates when `x` holds dates.
    theme
        Supplies the fallback colours: `muted` for the reference line and
        `axis` for annotations with `color=None`.

    Returns
    -------
    str
        A complete ``<svg>`` element.

    Raises
    ------
    SpecError
        When dates and numbers, or times with and without a time zone, are mixed;
        when `domain`, `ref` or a y-axis annotation holds a date; when a range of
        dates is out of order; when a trace's `x` and `y`, or the bounds of a
        drawn ribbon, differ in length; when not exactly one of `traces` and `data`
        is given; when a row of `data` has no `x` or series value, or repeats an
        `x` of its series; when `axis_fmt` is given without `show_axis`; or when the
        y-axis labels leave no room for the plot.
    ColumnNotFoundError
        When a named column is not in `data`.
    """
    if traces is not None and not isinstance(traces, (list, tuple)):
        refuse_frame_as_traces(traces, name="sparkline_multi")
    if data is not None:
        if traces is not None:
            raise SpecError("sparkline_multi: pass traces or data, not both")
        traces, tooltip, tooltip_values = _frame_traces(
            data,
            x=x,
            y=y,
            lower=lower,
            upper=upper,
            series=series,
            series_colors=series_colors,
            theme=theme,
            tooltip=tooltip,
            tooltip_values=tooltip_values,
        )
    else:
        columns = {
            "x": x,
            "y": y,
            "lower": lower,
            "upper": upper,
            "series": series,
            "series_colors": series_colors,
        }
        used = [keyword for keyword, given in columns.items() if given is not None]
        if used:
            raise SpecError(f"sparkline_multi: {', '.join(used)} can be used only with data")
        if traces is None:
            raise SpecError("sparkline_multi: pass traces or data")
    return _draw_sparkline(
        traces,
        name="sparkline_multi",
        x_domain=x_domain,
        domain=domain,
        ref=ref,
        ref_color=theme.muted if ref_color is None else ref_color,
        fmt=fmt,
        show_y_axis=show_y_axis,
        y_axis_fmt=y_axis_fmt,
        _y_axis_gutter=_y_axis_gutter,
        show_axis=show_axis,
        axis_fmt=axis_fmt,
        width=width,
        height=height,
        inset=inset,
        show_endpoint=show_endpoint,
        endpoint_width=endpoint_width,
        show_clip_indicators=show_clip_indicators,
        annotations=annotations,
        theme=theme,
        tooltip=tooltip,
        tooltip_values=tooltip_values,
    )


def sparkline_bar(
    x: Sequence[float | date | None] | str,
    y: Sequence[float | None] | str,
    lower: Sequence[float | None] | str | None = None,
    upper: Sequence[float | None] | str | None = None,
    *,
    data: IntoDataFrame | None = None,
    x_domain: tuple[float | date, float | date] | None = None,
    domain: tuple[float, float] | None = None,
    ref: float | None = None,
    color: str | None = None,
    fmt: Format = _DEFAULT_FMT,
    show_y_axis: bool = False,
    y_axis_fmt: Format | None = None,
    _y_axis_gutter: float | None = None,
    show_axis: bool = False,
    axis_fmt: Format | TimeFormat | None = None,
    width: int = 220,
    height: int = 30,
    inset: int = 3,
    show_endpoint: bool = True,
    endpoint_width: int = 44,
    show_clip_indicators: bool = True,
    annotations: Sequence[ResolvedAnnotation] = (),
    theme: Theme = DEFAULT,
    tooltip: Tooltip | None = None,
    tooltip_values: Sequence[TooltipValues] = (),
) -> str:
    """Render one series as an inline SVG line plot with an uncertainty ribbon.

    Give the points as sequences, or name the columns of a long dataframe::

        sparkline_bar(data=df, x="month", y="revenue", lower="lo", upper="hi")

    Rows of a dataframe may come in any order: they are sorted by `x`. An `x` that
    repeats is refused, so filter to one series or aggregate first. An infinite value, or
    a lower bound above its upper, is refused. Numeric columns are read as floats, so a
    custom `fmt` receives a float. Sequences are drawn in the order given and may
    repeat `x`.

    ``tooltip`` enables passive metadata for horizontal inspection;
    ``tooltip_values`` fields must match the point arrays. With a dataframe, use
    ``Tooltip(fields=...)`` to name its columns instead. Compose and activate
    with ``interactive_html``; this emitter never adds executable scripts.

    A gap (`None`/NaN) in `x` or `y` breaks both the ribbon and the series
    line into separate segments rather than joining across it; there is no
    option to bridge a gap. `lower`/`upper` follow the same rule for the
    ribbon alone, so a series with no declared interval (`lower`/`upper` all
    missing) simply draws no ribbon. A series with no valid point at all
    still returns a complete, empty ``<svg>`` rather than raising.

    A point outside `domain` is not a gap -- the data exists, it is merely
    off-scale. The line and ribbon are clipped to the domain rectangle at
    the exact pixel where they cross its edge (segment/polygon boundary
    intersection, not a per-point clamp), so the drawn approach angle into
    a clip matches the real trajectory instead of visually flattening into
    it; the opaque (real) layer stays pinned inside the domain rectangle
    and never escapes the canvas regardless. `lower` and `upper` clip
    independently, so a bound that stays inside `domain` keeps its true
    position even while the other is pinned. A fainter "ghost" trace of
    the true, unclamped line and ribbon is always drawn underneath
    wherever a clip occurs, continuing past the domain edge on its own
    real trajectory -- it deliberately *may* carry off-canvas coordinates;
    the outer `<svg>` viewport clips those visually, so the ghost never
    bleeds into surrounding content even though its own coordinates are
    unbounded. It carries the real shape of what got clipped, not just
    the fact that it happened.

    When `show_clip_indicators` is set, a thin double line marks each
    contiguous clipped stretch against the domain edge it clipped -- one
    line pair per stretch, spanning its true pixel x-range (padded 3px past
    each end), not a fixed-width tick centred on one point. Several
    consecutive clipped points merge into one bracket rather than a
    cluster of overlapping marks. The trigger is ribbon-aware: it fires on
    `lower`/`upper` leaving `domain` even when the point estimate itself
    stays inside it, since a ribbon can be clamped to a sliver of its true
    width while its point stays comfortably in view.

    `x` may hold dates, datetimes or numpy times. `x_domain` and x-axis annotations must then hold
    dates too, and tooltips show dates. Times with a time zone are placed in UTC and
    cannot be mixed with times without one; a plain `date` means midnight on the
    plot's axis and fits beside either. A missing `x` is a gap.
    A `Decimal` in `x_domain`, `domain`, `ref` or an annotation's position is read as
    a float.

    Draws one trace as `sparkline_multi` does, from flat parallel arrays and a
    single `color`.

    Parameters
    ----------
    x, y
        Parallel point positions and estimates, equal length. `x` holds numbers,
        or dates and datetimes. With `data`, the names of the columns that hold
        them; a missing position is then refused.
    lower, upper
        Parallel interval bounds, equal length to `x`/`y`, or column names with
        `data`. Give both, or neither for no ribbon.
    data
        A pandas, polars or pyarrow dataframe with one row per point.
    x_domain
        The x-domain, as numbers, or as dates when `x` holds dates. `None` (the
        default) spans `x` and the x-axis annotations with ``affect_domain=True``.
    domain
        The y-domain. `None` (the default) spans `y`, `lower`, `upper`, `ref` and
        the y-axis annotations with ``affect_domain=True``, plus 8% padding.
    ref
        Reference value for the horizontal dashed line, or `None` (the
        default) to draw no reference line.
    color
        Line, ribbon, endpoint, reference-line, ghost-trace and clip-cap
        colour. `None` (the default) means `theme.neutral`; to colour by the
        interval's side of `ref`, pass `theme.color(coeftable.role_for(...))`.
    fmt
        Formats the endpoint value label; `Number()` by default.
    show_y_axis
        Enable the quiet in-cell value scale.
    y_axis_fmt
        Formats y-axis tick labels independently; defaults to `fmt`.
    _y_axis_gutter
        Private reserve override for aligned composite callers.
    show_axis
        Draw the x-axis under the plot. It needs no settings of its own: it
        follows the plot's x range, `width`, `inset`, endpoint reserve and y-axis.
        A plot with no point to draw has no axis.
    axis_fmt
        Formats the x-axis tick labels, for use with `show_axis`. `None` (the default)
        means `DateAxis()` when `x` holds dates and `Number()` otherwise.
    width, height, inset
        Geometry in pixels. `height` is the height of the plot; with `show_axis` the
        ``<svg>`` is taller, by the axis.
    show_endpoint
        Draw the endpoint value label.
    endpoint_width
        Fixed pixel reserve carved out of `width` for the endpoint label,
        independent of the formatted label's length. To share one
        `sparkline_axis` between several plots, give it the same `width`, `inset`,
        `show_endpoint` and `endpoint_width`; when `show_y_axis` is enabled, also
        give it the plots' `domain` as `y_axis_domain` and the effective
        `y_axis_fmt`.
    show_clip_indicators
        Draw the clip-cap marks described above. The line/ribbon clipping
        and the ghost trace happen regardless of this flag -- turning it
        off only removes the cap marks, never the underlying clipping or
        the true-trajectory ghost.
    annotations
        Resolved x- and y-axis rules and bands. x-axis positions are dates when
        `x` holds dates.
    theme
        Supplies the fallback colours: `neutral` for `color` and `axis` for
        annotations with `color=None`.

    Returns
    -------
    str
        A complete ``<svg>`` element.

    Raises
    ------
    SpecError
        When only one of `lower` and `upper` is given; when dates and
        numbers, or times with and without a time zone, are mixed; when `domain`,
        `ref` or a y-axis annotation holds a date; when a range of dates is out of
        order; when `x`, `y`, `lower` and `upper` differ in length; when columns are
        named without `data`, or sequences given with it; when a row of `data`
        has no `x` or repeats one; when `axis_fmt` is given without `show_axis`; or
        when the y-axis labels leave no room for the plot.
    ColumnNotFoundError
        When a named column is not in `data`.
    """
    if data is None:
        refuse_column_names(name="sparkline_bar", x=x, y=y, lower=lower, upper=upper)
    else:
        (line,), tooltip = read_lines(
            data,
            name="sparkline_bar",
            x=x,
            y=y,
            lower=lower,
            upper=upper,
            tooltip=tooltip,
            tooltip_values=tooltip_values,
        )
        x, y, lower, upper, tooltip_values = line[1:]
    if (lower is None) != (upper is None):
        raise SpecError("sparkline_bar: lower and upper must be provided together")
    if lower is None or upper is None:
        y = y if hasattr(y, "__len__") else tuple(y)
        lower = upper = (None,) * len(y)
    if color is None:
        color = theme.neutral
    # Column names were refused or read above, so none of these is text.
    points = cast("tuple[Any, Any, Any, Any]", (x, y, lower, upper))
    return _draw_sparkline(
        [Trace(*points, color=color, show_ribbon=True, label="")],
        name="sparkline_bar",
        x_domain=x_domain,
        domain=domain,
        ref=ref,
        ref_color=color,
        fmt=fmt,
        show_y_axis=show_y_axis,
        y_axis_fmt=y_axis_fmt,
        _y_axis_gutter=_y_axis_gutter,
        show_axis=show_axis,
        axis_fmt=axis_fmt,
        width=width,
        height=height,
        inset=inset,
        show_endpoint=show_endpoint,
        endpoint_width=endpoint_width,
        show_clip_indicators=show_clip_indicators,
        annotations=annotations,
        theme=theme,
        tooltip=tooltip,
        tooltip_values=[tooltip_values] if tooltip_values else (),
    )


_LEGEND_OFFSET = 20.0
# Height of a legend with one row of names.
_LEGEND_ROW_STEP = 14.0
# Height of each further row.
_LEGEND_SWATCH = 8.0
_LEGEND_SWATCH_GAP = 4.0
_LEGEND_CHIP_GAP = 14.0
_LEGEND_MAX_LABEL_WIDTH = 60.0


def _letter_count(text: str) -> int:
    """Return the length of `text`, counting each wide character, such as 測 or 🚀, as two."""
    return len(text) + sum(unicodedata.east_asian_width(char) in "WF" for char in text)


def _clip_name(text: str, max_width: float) -> str:
    """Shorten a legend name as `_clip_label` does, allowing for wide characters."""
    budget = max(int(max_width / (9.0 * _CHAR_WIDTH_RATIO)), 1)
    if _letter_count(text) <= budget:
        return text
    if budget == 1:
        return text[0]
    # Without wide characters the first cut already fits.
    text = text[: budget - 1]
    while _letter_count(text) > budget - 1:
        text = text[:-1]
    return text + "\u2026"


def _legend_chip_width(text: str) -> float:
    """Return the estimated width of a swatch and its name."""
    return _LEGEND_SWATCH + _LEGEND_SWATCH_GAP + _letter_count(text) * 9.0 * _CHAR_WIDTH_RATIO


def _place_legend(texts: Sequence[str], *, inset: int, right: int) -> list[tuple[int, float]]:
    """Return the row and x of each chip, starting a new row where one would pass `right`."""
    places: list[tuple[int, float]] = []
    row, x = 0, float(inset)
    for text in texts:
        chip_width = _legend_chip_width(text)
        if x > inset and x + chip_width > right:
            row, x = row + 1, float(inset)
        places.append((row, x))
        x += chip_width + _LEGEND_CHIP_GAP
    return places


def _render_legend(
    entries: Sequence[tuple[str, str]], *, width: int, inset: int, theme: Theme, wrap: bool
) -> tuple[list[str], int]:
    """Draw a swatch and name per `(label, color)` entry; return the fragments and height.

    Names are shown in full when they all fit on one row. When they do not, `wrap` moves
    them to further rows and shortens only a name wider than a whole row. Without `wrap`
    there is one row: every name is cut to `_LEGEND_MAX_LABEL_WIDTH`, so that one long
    name cannot dominate it, and the names that still do not fit are dropped.
    """
    if not entries:
        return [], 0
    right = width - inset
    labels = [label for label, _ in entries]

    def fits(text: str, x: float) -> bool:
        return x + _legend_chip_width(text) <= right

    room = right - inset - _legend_chip_width("")
    texts = [label if fits(label, inset) else _clip_name(label, room) for label in labels]
    places = _place_legend(texts, inset=inset, right=right)
    if not wrap and (texts != labels or places[-1][0] > 0):
        texts = [_clip_name(label, _LEGEND_MAX_LABEL_WIDTH) for label in labels]
        places = _place_legend(texts, inset=inset, right=right)

    parts: list[str] = []
    last_row = 0
    for (_, color), text, (row, x) in zip(entries, texts, places, strict=True):
        if not wrap and (row > 0 or not fits(text, x)):
            break
        last_row = row
        middle = _LEGEND_OFFSET / 2 + row * _LEGEND_ROW_STEP
        parts.append(
            f'<rect x="{x:.2f}" y="{middle - _LEGEND_SWATCH / 2:.2f}" '
            f'width="{_LEGEND_SWATCH:.2f}" height="{_LEGEND_SWATCH:.2f}" fill="{_attr(color)}"/>'
        )
        text_x = x + _LEGEND_SWATCH + _LEGEND_SWATCH_GAP
        parts.append(
            f'<text x="{text_x:.2f}" y="{middle + 3.0:.2f}" fill="{_attr(theme.text)}" '
            f'font-size="9" text-anchor="start">{_esc(text)}</text>'
        )
    return parts, int(_LEGEND_OFFSET + last_row * _LEGEND_ROW_STEP)


def _sparkline_axis_parts(
    x_domain: tuple[float, float],
    *,
    fmt: Format | TimeFormat,
    theme: Theme,
    temporal: bool,
    width: int,
    plot_width: int,
    inset: int,
    x_gutter: float,
    height: int = 22,
    target_ticks: int = 4,
) -> tuple[list[str], int]:
    """Draw the x-axis of a sparkline; return its fragments and height.

    `plot_width` is `width` without the endpoint reserve, and `x_gutter` the reserve for
    y-axis labels.
    """
    low, high = x_domain
    project_inner = _projector(x_domain, plot_width - x_gutter, inset)

    def project(value: float) -> float:
        return x_gutter + project_inner(value)

    baseline = 4.0
    baseline_start = inset if x_gutter == 0.0 else x_gutter + inset
    parts = [
        f'<line x1="{baseline_start}" y1="{baseline:.2f}" '
        f'x2="{plot_width - inset}" y2="{baseline:.2f}" '
        f'stroke="{_attr(theme.axis)}" stroke-width="0.75"/>'
    ]
    if temporal and isinstance(fmt, DateAxis):
        if not (math.isfinite(low) and math.isfinite(high)) or high < low:
            ticks, texts = [], []
        elif high == low:
            ticks, texts = [low], [fmt(low)]
        else:
            # A domain spanning multiple years must not let its sub-row land
            # on year granularity -- there would be nothing coarser left to
            # group by in the super row above it. Falls back to allowing it
            # only if excluding it leaves no rung that fits at all.
            exclude: frozenset[CalendarStep] = (
                frozenset({"year"}) if len(_calendar_groups(low, high, 12)) > 1 else frozenset()
            )
            bare = _select_bare_rung(
                low, high, target_ticks, project=project, width=width, exclude=exclude
            )
            if bare is None and exclude:
                bare = _select_bare_rung(low, high, target_ticks, project=project, width=width)
            if bare is None:
                ticks, texts = [], []
            else:
                rung, ticks, texts = bare
                super_row = _super_row(rung.label, low, high, project=project, width=width)
                if super_row is not None:
                    super_centers, super_texts = super_row
                    parts.extend(
                        _render_two_tier_axis(
                            ticks,
                            texts,
                            super_centers,
                            super_texts,
                            project=project,
                            baseline=baseline,
                            sub_height=height,
                            width=width,
                            theme=theme,
                        )
                    )
                    return parts, height + int(_SUPER_ROW_OFFSET)
                # No super row could be built -- nothing coarser for a
                # year-granular sub-row, or (in principle) a collision
                # `_resolve_collisions` can't clear by dropping an edge.
                # Fall back to cascaded labels, not the bare sub-row text:
                # bare numbers alone carry no month/year context at all,
                # which is worse than the single-row cascade design this
                # replaced ever rendered.
                texts = DateAxis(step=rung.label).labels(ticks)
    elif temporal:
        ticks = calendar_ticks(low, high, target_ticks)
        texts = [fmt(t) for t in ticks]
    else:
        ticks = nice_ticks(low, high, target_ticks)
        texts = _dedupe_consecutive_labels([fmt(t) for t in ticks])
    # The anchor boundary is `width`, not `plot_width`: what we are avoiding is
    # the canvas cutting a label off, and the canvas is the full `width`. The
    # endpoint reserve past `plot_width` is empty on a footer row -- the
    # endpoint label only ever appears on data rows -- so a last tick label
    # reaching into it neither clips nor collides, and keeping it centred
    # leaves it aligned on its own tick mark.
    parts.extend(
        _render_tick_axis(
            ticks,
            project=project,
            texts=texts,
            baseline=baseline,
            height=height,
            width=width,
            theme=theme,
        )
    )
    return parts, height


def sparkline_axis(
    *,
    x_domain: tuple[float | date, float | date],
    fmt: Format | TimeFormat,
    theme: Theme,
    temporal: bool = False,
    width: int = 220,
    height: int = 22,
    inset: int = 3,
    target_ticks: int = 4,
    show_endpoint: bool = True,
    endpoint_width: int = 44,
    y_axis_domain: tuple[float, float] | None = None,
    y_axis_fmt: Format | None = None,
    _x_gutter: float = 0.0,
    legend: Sequence[tuple[str, str]] | None = None,
) -> str:
    """Render an x-axis to share between several sparklines, such as a column of rows.

    A single `sparkline_bar` or `sparkline_multi` draws its own with `show_axis=True`.

    Parameters
    ----------
    x_domain
        The x-domain of the plots above, as two numbers or two dates. A `Decimal`
        here or in `y_axis_domain` is read as a float. Plots that
        work out their own x-domain do not report it, so when an annotation widens
        theirs, give them and this axis the same `x_domain`.
    fmt
        Callable used to label each tick. When `temporal` is True and `fmt`
        is a `DateAxis`, the axis always renders two rows: bare sub-ticks
        near the spine (`_select_bare_rung`) plus a grouped month/year row
        further out (`_super_row`), each group centred over its true pixel
        span with no tick mark of its own -- even a domain confined to a
        single month or year still gets one group label, centred over the
        whole width, rather than folding that context into a tick label
        inline. The only case with no super row is a domain that itself
        spans years at year-tick granularity, where nothing is coarser to
        group by; that renders bare year ticks alone. Any other callable,
        temporal or not, is called once per tick exactly as given.
    theme
        Supplies the axis colour and label size.
    temporal
        Use calendar-aware selection (real month/quarter/year boundaries)
        instead of `nice_ticks` (decimal steps). Dates in `x_domain` turn this
        on; set it when `x_domain` holds seconds since 1970.
    width, height, inset
        Geometry in pixels. A two-row axis (see `fmt` above) adds a fixed
        offset to `height` for the grouped row; that addition is not
        configurable.
    target_ticks
        Approximate number of ticks wanted.
    show_endpoint, endpoint_width
        Must be given the same values passed to `sparkline_bar` for the same
        rows: both carve the same fixed reserve out of `width`.
    y_axis_domain, y_axis_fmt
        To align with a standalone `sparkline_bar` or `sparkline_multi` whose
        y-axis is enabled, pass the plot's `domain` and effective `y_axis_fmt`.
        The footer then reserves the same label gutter and projects its ticks
        directly beneath the plot's points. Both values are required together.
    legend
        `(label, color)` pairs for a series-overlay column, drawn as a
        swatch+label chip row above the axis spine; `height` grows by the
        reserved offset when set. Names are shown in full when they all fit on
        the row; otherwise long ones are shortened, and those left over
        dropped. `None` (the default) omits the row entirely and leaves
        `height` unchanged. Ticks project over the same inner width either
        way -- the legend only adds vertical space, never changes horizontal
        geometry.

    Returns
    -------
    str
        A complete ``<svg>`` element.

    Raises
    ------
    SpecError
        When `x_domain` mixes a date and a number, or times with and without a time
        zone, or its dates are out of order; or when the labels leave no room for
        the axis.
    """
    placed = place_x((), x_domain, (), name="sparkline_axis", temporal=temporal)
    x_domain, temporal = cast("tuple[float, float]", placed.x_domain), placed.temporal
    y_axis_domain = None if y_axis_domain is None else as_float_range(y_axis_domain)
    if (y_axis_domain is None) != (y_axis_fmt is None):
        raise SpecError("sparkline_axis y_axis_domain and y_axis_fmt must be provided together.")
    x_gutter = (
        _sparkline_y_axis_gutter((y_axis_domain,), y_axis_fmt)
        if y_axis_domain is not None and y_axis_fmt is not None
        else _x_gutter
    )
    plot_width = width - endpoint_width if show_endpoint else width
    horizontal_span = plot_width - x_gutter - 2 * inset
    if x_gutter > 0.0 and horizontal_span < 1:
        raise SpecError(
            "Sparkline horizontal projection span must be at least 1 pixel: "
            f"width ({width}) - endpoint_width "
            f"({endpoint_width if show_endpoint else 0}) - y_axis_gutter "
            f"({x_gutter:.2f}) - 2*inset ({2 * inset}) = {horizontal_span:.2f}; "
            "use a compact y_axis_fmt or increase width."
        )
    parts, content_height = _sparkline_axis_parts(
        x_domain,
        fmt=fmt,
        theme=theme,
        temporal=temporal,
        width=width,
        plot_width=plot_width,
        height=height,
        inset=inset,
        target_ticks=target_ticks,
        x_gutter=x_gutter,
    )
    body = "".join(parts)
    if not legend:
        return _svg(width, content_height, body)
    chips, offset = _render_legend(legend, width=width, inset=inset, theme=theme, wrap=False)
    return _svg(
        width,
        content_height + offset,
        "".join(chips) + f'<g transform="translate(0, {offset:.2f})">{body}</g>',
    )


@dataclass(frozen=True)
class _DotRow:
    layout: DotLayout
    tail_rows: tuple[tuple[str, str], ...]
    minimum_height: int

    @property
    def automatic_height(self) -> int:
        """Keep the automatic plot floor separate from explicit fit checks."""
        tails = 16 * len(self.tail_rows)
        return max(44, self.minimum_height - tails) + tails


def _dotplot_geometry(
    domain: tuple[float, float], ref: float, width: int, dot_size: float, inset: int
) -> float:
    """Validate dot-specific geometry without changing interval validation."""
    if (
        len(domain) != 2
        or not all(math.isfinite(v) for v in domain)
        or domain[0] >= domain[1]
        or not math.isfinite(ref)
    ):
        raise SpecError("Dotplot requires a finite increasing domain and finite reference")
    if not math.isfinite(dot_size) or dot_size <= 0 or dot_size / 2 == 0 or inset < 0:
        raise SpecError("Dotplot requires a positive finite radius and nonnegative inset")
    effective = max(inset, dot_size / 2)
    if width <= 2 * effective:
        raise SpecError("Dotplot width must leave positive space inside its insets")
    return effective


def _prepare_dotplot_row(
    values: DotValues,
    *,
    domain: tuple[float, float],
    ref: float,
    width: int,
    dot_size: float,
    inset: int,
) -> _DotRow:
    """Prepare positions and visible overflow text once per source row."""
    effective = _dotplot_geometry(domain, ref, width, dot_size, inset)
    layout = layout_dots(
        values,
        domain=domain,
        project=_projector(domain, width, effective),
        dot_size=dot_size,
        ref=ref,
    )
    left = f"← {layout.below}/{layout.dot_count} off-scale" if layout.below else ""
    right = f"{layout.above}/{layout.dot_count} off-scale →" if layout.above else ""
    usable = width - 2 * inset

    def text_width(text: str) -> float:
        return len(text) * 11 * _CHAR_WIDTH_RATIO

    if any(text_width(t) > usable for t in (left, right)):
        raise SpecError("Dotplot off-scale label does not fit; increase width")
    tails: tuple[tuple[str, str], ...] = ()
    if left or right:
        if left and right and text_width(left) + text_width(right) + 8 > usable:
            tails = ((left, ""), ("", right))
        else:
            tails = ((left, right),)
    area = 2 * max(inset, dot_size / 2)
    if layout.levels:
        area += dot_size + (layout.levels - 1) * (dot_size + 1)
    return _DotRow(layout, tails, max(1, math.ceil(area + 16 * len(tails))))


def _render_dotplot_row(
    row: _DotRow,
    *,
    domain: tuple[float, float],
    ref: float,
    color: str,
    theme: Theme,
    width: int,
    height: int,
    dot_size: float,
    inset: int,
    annotations: Sequence[ResolvedAnnotation] = (),
    color_domain: tuple[float, float] | None = None,
) -> str:
    """Render cached binned positions while retaining original-value semantics."""
    if isinstance(height, bool) or not isinstance(height, int) or height < row.minimum_height:
        raise SpecError(f"Dotplot height must be at least {row.minimum_height}px")
    if any(mark.axis != "x" for mark in annotations):
        raise SpecError("Dotplots support x annotations only")
    color_scale = theme._dotplot_color_scale(color_domain) if color_domain is not None else None
    layout = row.layout
    if not layout.dots and not (layout.below or layout.above):
        return _svg(width, height, "")
    plot_height = height - 16 * len(row.tail_rows)
    effective = max(inset, dot_size / 2)
    project = _projector(domain, width, effective)
    area = _PlotArea(domain, None, project, None, effective, width - effective, 0, plot_height)
    parts = [
        "<title>Quantile dotplot</title>",
        f"<desc>{len(layout.dots)} visible, {layout.below} below and {layout.above} above "
        f"the axis; {layout.dot_count} equal-mass representatives of the supplied distribution. "
        "Counts approximate distribution mass, not exact tail probabilities. "
        "Horizontal positions are rounded to shared bins.</desc>",
    ]
    parts.extend(_annotation_fragments(annotations, area=area, layer="underlay", theme=theme))
    if domain[0] <= ref <= domain[1]:
        x = project(ref)
        parts.append(
            f'<line x1="{x:.2f}" x2="{x:.2f}" y1="0" y2="{plot_height}" '
            f'stroke="{_attr(theme.axis)}" stroke-width="0.75" opacity="0.25" '
            'stroke-dasharray="2,2"/>'
        )
    baseline = plot_height - effective - dot_size / 2
    for dot in layout.dots:
        y = baseline - dot.level * (dot_size + 1)
        fill = color_scale(dot.value) if color_scale is not None else color
        parts.append(
            f'<circle cx="{dot.x:.2f}" cy="{y:.2f}" r="{dot_size / 2}" fill="{_attr(fill)}"/>'
        )
    parts.extend(_annotation_fragments(annotations, area=area, layer="overlay", theme=theme))
    for i, (left, right) in enumerate(row.tail_rows):
        y = plot_height + 12 + i * 16
        for text, x, anchor in ((left, inset, "start"), (right, width - inset, "end")):
            if text:
                parts.append(
                    f'<text x="{x}" y="{y}" text-anchor="{anchor}" '
                    f'font-size="11" fill="{_attr(theme.text)}">{html.escape(text)}</text>'
                )
    return _svg(width, height, "".join(parts))


def quantile_dotplot(
    *,
    samples: Sequence[float] | None = None,
    quantiles: Sequence[float] | None = None,
    dot_count: int | None = None,
    domain: tuple[float, float],
    ref: float,
    color: str,
    theme: Theme,
    width: int = 220,
    height: int | None = None,
    dot_size: float = 6.0,
    inset: int = 5,
    annotations: Sequence[ResolvedAnnotation] = (),
    gradient: bool = False,
    color_domain: tuple[float, float] | None = None,
) -> str:
    """Render equal-mass midpoint representatives in aligned baseline stacks.

    Supply equal-weight samples or nondecreasing precomputed midpoint quantiles.
    Samples use inverse empirical quantiles (no interpolation), with 20 dots by
    default. Cropped dots are counted visibly without changing the denominator.
    Pair with ``quantile_dotplot_axis`` for the shared axis and legend.
    ``gradient=True`` colours original values using ``theme.dotplot_palette``,
    overriding ``color``. ``color_domain`` defaults to the plot domain; pass
    the same limits to separate plots and their axes to compare colours.
    """
    annotations = tuple(annotations or ())
    refuse_date_marks(annotations, name="quantile_dotplot")
    colors = _dotplot_color_domain(gradient, color_domain, domain)
    values = prepare_dots(samples=samples, quantiles=quantiles, dot_count=dot_count)
    row = _prepare_dotplot_row(
        values, domain=domain, ref=ref, width=width, dot_size=dot_size, inset=inset
    )
    return _render_dotplot_row(
        row,
        domain=domain,
        ref=ref,
        color=color,
        theme=theme,
        width=width,
        height=row.automatic_height if height is None else height,
        dot_size=dot_size,
        inset=inset,
        annotations=annotations,
        color_domain=colors,
    )


def quantile_dotplot_axis(
    *,
    domain: tuple[float, float],
    ref: float,
    dot_count: int,
    fmt: Format,
    theme: Theme,
    width: int = 220,
    dot_size: float = 6.0,
    inset: int = 5,
    show_axis: bool = True,
    show_legend: bool = True,
    gradient: bool = False,
    color_domain: tuple[float, float] | None = None,
) -> str:
    """Render a matching axis and independently switchable equal-mass legend."""
    colors = _dotplot_color_domain(gradient, color_domain, domain)
    color_scale = theme._dotplot_color_scale(colors) if colors is not None else None
    effective = _dotplot_geometry(domain, ref, width, dot_size, inset)
    if isinstance(dot_count, bool) or not isinstance(dot_count, int) or dot_count < 2:
        raise SpecError("Dotplot axis requires a known integer dot_count >= 2")
    lines: list[str] = []
    if show_legend:
        for word in f"Each dot ≈ {100 / dot_count:.3g}%".split():
            if len(word) * 12 * _CHAR_WIDTH_RATIO > width - 2 * inset:
                raise SpecError("Dotplot legend cannot fit; increase width")
            if lines and len(f"{lines[-1]} {word}") * 12 * _CHAR_WIDTH_RATIO <= width - 2 * inset:
                lines[-1] += f" {word}"
            else:
                lines.append(word)
    offset = 22 if show_axis else 0
    height = max(1, offset + 16 * len(lines))
    parts = (
        [
            f"<desc>Each dot represents approximately 1/{dot_count} "
            "of the supplied distribution.</desc>"
        ]
        if show_legend
        else []
    )
    if show_axis:
        parts.extend(_forest_axis_parts(domain, ref, fmt, theme, width, 22, effective))
    for i, line in enumerate(lines):
        parts.append(
            f'<text x="{inset}" y="{offset + 12 + 16 * i}" font-size="12" '
            f'fill="{_attr(theme.text)}">{html.escape(line)}</text>'
        )
    if show_legend and colors is not None and color_scale is not None:
        parts.extend(
            _dotplot_gradient_legend(
                colors, color_scale, fmt=fmt, theme=theme, width=width, inset=inset, y=height
            )
        )
        height += 44
    return _svg(width, height, "".join(parts))


def _dotplot_gradient_legend(
    domain: tuple[float, float],
    color: Callable[[float], str],
    *,
    fmt: Format,
    theme: Theme,
    width: int,
    inset: int,
    y: int,
) -> list[str]:
    """Draw a self-contained colour ramp with measured, escaped endpoint labels."""
    low, high = domain
    labels = (str(fmt(low)), str(fmt(high)))
    usable = width - 2 * inset
    if (
        max(
            len("Color: value") * 11 * _CHAR_WIDTH_RATIO,
            sum(map(len, labels)) * 11 * _CHAR_WIDTH_RATIO + 8,
        )
        > usable
    ):
        raise SpecError("Dotplot colour legend does not fit; increase width or shorten labels")
    parts = [
        f'<text x="{inset}" y="{y + 12}" font-size="11" '
        f'fill="{_attr(theme.text)}">Color: value</text>'
    ]
    steps = 32
    for i in range(steps):
        t = i / (steps - 1)
        value = low * (1 - t) + high * t
        parts.append(
            f'<rect x="{inset + usable * i / steps:.4f}" y="{y + 16}" '
            f'width="{usable / steps:.4f}" height="8" fill="{color(value)}" '
            'shape-rendering="crispEdges"/>'
        )
    for label, x, anchor in ((labels[0], inset, "start"), (labels[1], width - inset, "end")):
        parts.append(
            f'<text x="{x}" y="{y + 38}" font-size="11" text-anchor="{anchor}" '
            f'fill="{_attr(theme.text)}">{html.escape(label)}</text>'
        )
    return parts
