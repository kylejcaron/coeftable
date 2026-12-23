"""SVG rendering of waterfall plots, shared by the emitter, the card region and the builder."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import replace
from itertools import pairwise
from numbers import Real
from typing import Any, Literal, NamedTuple

from narwhals.typing import IntoDataFrame

from coeftable._long_frame import step_inputs
from coeftable._svg_layout import (
    _SEMIBOLD,
    _SLIGHT,
    _axis_projector,
    _clip_label,
    _cut,
    _mean_width,
    _text_width,
)
from coeftable.errors import SpecError
from coeftable.format import Format, Number, Percent, _formatted, _signed
from coeftable.svg import (
    _DASH_ARRAY,
    _attr,
    _esc,
    _fade_cap,
    _fits,
    _inspection_svg,
    _LabelBox,
    _nice_step,
    _place_tick_label,
    _svg,
    _tick_label_box,
    _tooltip_extras,
)
from coeftable.theme import DEFAULT, Direction, Theme
from coeftable.tooltips import Tooltip, TooltipValues, _match_by_name
from coeftable.waterfall import (
    Bar,
    BarKind,
    Level,
    Step,
    Subtotal,
    WaterfallLayout,
    _formats_as_zero,
    layout_waterfall,
)

type Orientation = Literal["horizontal", "vertical"]

_ORIENTATIONS: tuple[Orientation, ...] = ("horizontal", "vertical")
_DEFAULT_FORMAT = Number()

_ROW_PITCH = 28
_BAR_THICKNESS = 16
_AXIS_HEIGHT = 22
_FOOTNOTE_HEIGHT = 16
_VERTICAL_PLOT_HEIGHT = 220
_VERTICAL_LABEL_BAND = 36
_LABEL_FONT = 11
_TICK_FONT = 9.0
# Gap between a text column and the plot, and the plot's padding inside its span.
_COLUMN_GAP = 8
_INSET = 4
# Reserve beyond a domain bound that a clipped bar fades across.
_CLIP_MARGIN = 10
# Room above a vertical plot for the value label of a bar reaching the top.
_VALUE_HEADROOM = 14
# Share of a horizontal waterfall's width the value axis keeps when labels are long.
_MIN_PLOT_SHARE = 0.25
# Smallest row pitch and vertical value span an explicit `height` may leave.
_MIN_ROW_PITCH = _LABEL_FONT + 2
_MIN_PLOT_SPAN = 16
# How far wide characters may reach from a text column towards the plot: short of its bars.
_COLUMN_REACH = _COLUMN_GAP + _INSET - 1
# Gap between the values of neighbouring columns, and between axis labels and their axis.
_VALUE_GAP = 4
_TICK_GAP = 5
# Least room between evenly spaced labels of a horizontal axis.
_TICK_SPACING = 6
# Height of a digit as a fraction of font size.
_DIGIT_HEIGHT = 0.7
# The approximate glyph width can land a hair under a length it measured exactly.
_FIT_SLACK = 1e-6

_FILL_OPACITY: dict[BarKind, float] = {
    "step": 0.85,
    "residual": 0.15,
    "fold": 0.4,
    "subtotal": 0.5,
    "total": 0.85,
    "level_start": 0.5,
    "level_end": 0.5,
}
_LEVEL_KINDS: frozenset[BarKind] = frozenset({"level_start", "level_end"})
_CLOSING_KINDS: frozenset[BarKind] = frozenset({"total", "level_end"})
# Bars drawn up from the base: a broken axis cuts across them.
_CUT_KINDS: frozenset[BarKind] = frozenset({"subtotal", "level_start", "level_end"})
# Bars that are a change: they chain from the previous bar's end.
_CHANGE_KINDS: frozenset[BarKind] = frozenset({"step", "residual", "fold"})
_SHARE_FORMAT = Percent(decimals=0, signed=False, scale=100.0)


class _Drawing(NamedTuple):
    """A drawn waterfall before it becomes an ``<svg>``.

    `rect` is the area that selects bars for inspection and `centres` each bar's centre
    along the selection axis (y for horizontal, x for vertical).
    """

    height: int
    body: str
    rect: dict[str, float]
    centres: list[float]


def _fit(text: str, room: float, font: float = _LABEL_FONT, *, gap: float = 0.0) -> str:
    return _clip_label(text, room + _FIT_SLACK, font, gap=gap)


def _shows_level(bar: Bar, *, level: bool) -> bool:
    """Whether a bar's value is a level, written without an explicit sign."""
    return bar.kind in _LEVEL_KINDS or (level and bar.kind == "subtotal")


def _undecided(bar: Bar) -> bool:
    """Whether a step was judged, by its interval, draws or role, and found inconclusive."""
    return bar.kind == "step" and bar.role == "inconclusive" and bar.judged


def _value_text(
    bar: Bar, fmt: Format, *, level: bool, room: float, font: float = _LABEL_FONT
) -> str:
    """Signed change for step-like bars, plain levels; judged inconclusive steps marked.

    The number is never clipped: when it and the ``· ns`` marker overflow `room`, the
    marker is dropped instead.
    """
    if _shows_level(bar, level=level):
        return _formatted(fmt, bar.value)
    number = _signed(fmt, bar.value)
    if _undecided(bar):
        marked = f"{number} \u00b7 ns"
        if _text_width(marked, font) <= room + _FIT_SLACK:
            return marked
    return number


def _gross_text(bar: Bar, fmt: Format) -> str | None:
    if bar.gross is None:
        return None
    up, down = bar.gross
    return f"{bar.label} {_signed(fmt, up)} / {_signed(fmt, down)}"


def _reach(bar: Bar) -> tuple[float, float]:
    values = (bar.start, bar.end, *(bar.interval or ()))
    return min(values), max(values)


def _clamp(value: float, domain: tuple[float, float]) -> float:
    return min(max(value, domain[0]), domain[1])


def _multiples(domain: tuple[float, float], step: float) -> list[float]:
    """Return the multiples of `step` inside `domain`, rounded to the step's own digits."""
    low, high = domain
    digits = max(0, 1 - math.floor(math.log10(step)))
    first = math.ceil(round(low / step, 9))
    last = math.floor(round(high / step, 9))
    return [round(index * step, digits) + 0.0 for index in range(first, last + 1)]


type _TickBox = Callable[[float, str], _LabelBox]


def _apart(ticks: list[tuple[float, str]], box: _TickBox) -> bool:
    """Whether the ticks' labels, where they are drawn, keep a gap between neighbours."""
    return _fits(sorted(box(value, text) for value, text in ticks))


def _ticks(
    domain: tuple[float, float],
    span: float,
    fmt: Format,
    room: Callable[[list[str]], float],
    box: _TickBox,
    whole: Callable[[str], bool] = lambda _text: True,
) -> list[tuple[float, str]]:
    """Ticks at `_nice_step` multiples, thinned until neighbouring labels fit and differ.

    `room` is the spacing evenly placed labels need, and `box` the pixel span a tick's
    label covers along the axis where it is drawn. When even spacing leaves fewer than
    two labels that fit, two are labelled if any pair fits: see `_tick_floor`.
    """
    low, high = domain
    ticks: list[tuple[float, str]] = []
    for target in (4, 3, 2, 1):
        step = _nice_step(low, high, target)
        if step <= 0:
            return []
        ticks = [(value, _formatted(fmt, value)) for value in _multiples(domain, step)]
        if len(ticks) < 2:
            return _tick_floor(domain, fmt, box, whole) or ticks
        texts = [text for _, text in ticks]
        distinct = all(a != b for a, b in pairwise(texts))
        spaced = step * span / (high - low) >= room(texts)
        if distinct and spaced and _apart(ticks, box):
            return ticks
    # Even the sparsest ticks collide or repeat: keep only the first tick of each label,
    # unless those still collide.
    ticks = [
        tick for index, tick in enumerate(ticks) if not index or tick[1] != ticks[index - 1][1]
    ]
    if len(ticks) >= 2 and _apart(ticks, box):
        return ticks
    return _tick_floor(domain, fmt, box, whole) or [min(ticks, key=lambda tick: abs(tick[0]))]


def _tick_floor(
    domain: tuple[float, float], fmt: Format, box: _TickBox, whole: Callable[[str], bool]
) -> list[tuple[float, str]]:
    """Two ticks giving the axis a scale: 0 and the nice tick farthest from it.

    Without 0 in the domain, the multiple nearest 0 stands in for it. When no such pair
    fits, the two outermost nice ticks are labelled instead. Nice steps are tried
    coarsest first; the first pair whose labels are whole, differ and stay apart where
    they are drawn wins. Empty when no pair fits.
    """
    low, high = domain
    steps = {_nice_step(low, high, target) for target in range(1, 9)}
    multiples = [
        values
        for step in sorted((step for step in steps if step > 0), reverse=True)
        if len(values := _multiples(domain, step)) >= 2
    ]
    pairs = [(min(values, key=abs), max(values, key=abs)) for values in multiples]
    pairs += [(values[0], values[-1]) for values in multiples]
    for pair in pairs:
        ticks = [(value, _formatted(fmt, value)) for value in sorted(pair)]
        (_, a_text), (_, b_text) = ticks
        if a_text != b_text and whole(a_text) and whole(b_text) and _apart(ticks, box):
            return ticks
    return []


def _text(
    x: float,
    y: float,
    text: str,
    color: str,
    *,
    anchor: str = "start",
    size: float = _LABEL_FONT,
    style: str = "",
    cls: str = "",
) -> str:
    class_attr = f' class="{cls}"' if cls else ""
    return (
        f'<text{class_attr} x="{x:.2f}" y="{y:.2f}" fill="{_attr(color)}" '
        f'font-size="{size:g}" text-anchor="{anchor}"{style}>{_esc(text)}</text>'
    )


def _is_bold(bar: Bar) -> bool:
    """Whether a bar's label is bold: those of closing and level bars are."""
    return bar.kind in _CLOSING_KINDS or bar.kind in _LEVEL_KINDS


def _label_style(bar: Bar, theme: Theme) -> tuple[str, str]:
    """Label colour and extra attributes: italic residual, bold closing and level bars."""
    if bar.kind == "residual":
        return theme.muted, ' font-style="italic"'
    if _is_bold(bar):
        return theme.text, ' font-weight="600"'
    return theme.text, ""


def _value_color(bar: Bar, theme: Theme) -> str:
    if bar.kind in ("residual", "fold") or (bar.kind == "step" and bar.role == "inconclusive"):
        return theme.muted
    return theme.text


def _bar_rect(
    bar: Bar, color: str, opacity: float, x: float, y: float, width: float, height: float
) -> str:
    color = _attr(color)
    outline = (
        f' stroke="{color}" stroke-width="1" stroke-dasharray="{_DASH_ARRAY["dashed"]}"'
        if bar.kind == "residual"
        else ""
    )
    return (
        f'<rect class="ct-wf-bar" data-kind="{bar.kind}" x="{x:.2f}" y="{y:.2f}" '
        f'width="{width:.2f}" height="{height:.2f}" fill="{color}" '
        f'fill-opacity="{opacity:g}"{outline}/>'
    )


def _row_bar(
    bar: Bar,
    domain: tuple[float, float],
    project: Callable[[float], float],
    top: float,
    thickness: int,
    color: str,
    opacity: float,
) -> str:
    """One horizontal bar, fading out past each domain bound it crosses."""
    low, high = domain
    a, b = sorted((bar.start, bar.end))
    x0, x1 = project(_clamp(a, domain)), project(_clamp(b, domain))
    drawn = _bar_rect(bar, color, opacity, x0, top, max(x1 - x0, 1.0), thickness)
    if b > high:
        drawn += _fade_cap(project(high), top, _CLIP_MARGIN, thickness, color, flip=False)
    if a < low:
        left = project(low) - _CLIP_MARGIN
        drawn += _fade_cap(left, top, _CLIP_MARGIN, thickness, color, flip=True)
    return drawn


def _column_bar(
    bar: Bar,
    domain: tuple[float, float],
    project: Callable[[float], float],
    left: float,
    thickness: int,
    color: str,
    opacity: float,
) -> str:
    """One vertical bar, fading out past each domain bound it crosses."""
    low, high = domain
    a, b = sorted((bar.start, bar.end))
    top, bottom = project(_clamp(b, domain)), project(_clamp(a, domain))
    drawn = _bar_rect(bar, color, opacity, left, top, thickness, max(bottom - top, 1.0))
    if b > high:
        above = project(high) - _CLIP_MARGIN
        drawn += _fade_cap(left, above, _CLIP_MARGIN, thickness, color, flip=True, vertical=True)
    if a < low:
        drawn += _fade_cap(
            left, project(low), _CLIP_MARGIN, thickness, color, flip=False, vertical=True
        )
    return drawn


def _connector(
    x1: float, y1: float, x2: float, y2: float, color: str, opacity: float | None = None
) -> str:
    faded = "" if opacity is None else f' stroke-opacity="{opacity:g}"'
    return (
        f'<line class="ct-wf-connector" x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" '
        f'y2="{y2:.2f}" stroke="{_attr(color)}" stroke-width="1" '
        f'stroke-dasharray="{_DASH_ARRAY["dashed"]}"{faded}/>'
    )


def _line(x1: float, y1: float, x2: float, y2: float, color: str, width: float = 1.0) -> str:
    return (
        f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
        f'stroke="{_attr(color)}" stroke-width="{width:g}"/>'
    )


def _footnote(ci_label: str | None, theme: Theme, width: int, height: int) -> str:
    if ci_label is None:
        return ""
    text = _fit(f"Whiskers: {ci_label}", width, _TICK_FONT)
    return _text(0, height - 4, text, theme.muted, size=_TICK_FONT, cls="ct-wf-footnote")


def _clipped_sides(bars: Iterable[Bar], domain: tuple[float, float]) -> tuple[bool, bool]:
    low, high = domain
    reaches = [_reach(bar) for bar in bars]
    return any(r[0] < low for r in reaches), any(r[1] > high for r in reaches)


def _base(layout: WaterfallLayout) -> float:
    """Return the domain bound level bars start from on a broken axis."""
    low, high = layout.domain
    return low if low > 0 else high


class _ColumnText(NamedTuple):
    """Text centred on `x`, above or under a column."""

    x: float
    y: float
    text: str
    bold: bool

    def width(self, font: float) -> float:
        """Return its estimated width in px."""
        return _text_width(self.text, font, bold=self.bold * _SEMIBOLD)


def _overlap(a: _ColumnText, b: _ColumnText, font: float) -> float:
    """Return the px by which `a` runs into `b`, the next text to its right."""
    if abs(a.y - b.y) >= _DIGIT_HEIGHT * font:
        return 0.0
    return (a.width(font) + b.width(font)) / 2 - (b.x - a.x)


def _column_labels(
    bars: Iterable[Bar], centres: Iterable[float], labels: Sequence[str], room: float, width: int
) -> list[str]:
    """Shorten the labels under equal columns to `room`, and more where two overlap.

    `room` goes by mean widths. A label that is wider, for its characters, may use what
    its neighbours leave; of two that overlap, the wider one is shortened first. The
    labels on either side of the rule before the last column stay within their columns.
    """
    shown = []
    for index, (bar, x, label) in enumerate(zip(bars, centres, labels, strict=True)):
        gap = 2 * min(x, width - x) - room
        if index >= len(labels) - 2:
            gap = min(gap, _VALUE_GAP)
        shown.append(_ColumnText(x, 0, _fit(label, room, gap=gap), _is_bold(bar)))
    for right in range(1, len(shown)):
        pair = shown[right - 1 : right + 1]
        while _overlap(*pair, _LABEL_FONT) > _SLIGHT:
            at = 0 if pair[0].width(_LABEL_FONT) >= pair[1].width(_LABEL_FONT) else 1
            if len(pair[at].text) == 1:
                break
            shorter = _cut(labels[right - 1 + at], len(pair[at].text) - 1)
            pair[at] = pair[at]._replace(text=shorter)
        shown[right - 1 : right + 1] = pair
    return [label.text for label in shown]


def _column_value(
    x: float, y: float, text: str, font: float, width: int, *, bold: bool
) -> _ColumnText:
    """Centre a value on `x`, or left of it where the canvas would visibly cut it off."""
    value = _ColumnText(x, y, text, bold)
    return value._replace(x=min(x, width + _SLIGHT - value.width(font) / 2))


def _check_values(values: Sequence[_ColumnText], font: float, width: int) -> None:
    """Refuse values so wide, for their characters, that they run into each other.

    `values` go from left to right. Their mean widths already fit their columns.
    """
    for a, b in pairwise(values):
        if _overlap(a, b, font) > _SLIGHT:
            raise SpecError(
                f"width ({width}) is too narrow for whole values: {a.text!r} and {b.text!r} "
                'would overlap; use orientation="horizontal"'
            )


def _labels(layout: WaterfallLayout, fmt: Format, room: float, gap: float) -> list[str]:
    """Bar labels; a fold shows its gross split when that fits `room`, with a `gap` beside."""
    labels = []
    for bar in layout.bars:
        gross = _gross_text(bar, fmt)
        labels.append(
            gross if gross is not None and _fit(gross, room, gap=gap) == gross else bar.label
        )
    return labels


class _SideColumns(NamedTuple):
    """The text beside a horizontal plot, and the width each side takes with its gap."""

    labels: list[str]
    values: list[str]
    label_width: float
    value_width: float


def _side_columns(
    width: int,
    padding: float,
    values: Callable[[float], list[str]],
    labels: Callable[[float], list[str]],
    font: float = _LABEL_FONT,
) -> _SideColumns:
    """Share a horizontal waterfall's width between labels, plot and values.

    Values take what their whole numbers need (with the `· ns` marker when it fits),
    then labels up to half the width, then the plot the rest; labels ellipsize only
    to keep the plot at its minimum share. `values` and `labels` return the texts for
    the room they are given, `padding` is the plot's own, and `font` sizes the values.
    """
    spare = width * (1 - _MIN_PLOT_SHARE) - padding
    needed = max(_text_width(text, font, gap=_COLUMN_REACH) for text in values(0.0)) + _COLUMN_GAP
    # Labels keep at least one glyph and its gap, so a clipped label never overruns the bars.
    label_minimum = _text_width("x", _LABEL_FONT) + _COLUMN_GAP
    if needed + label_minimum > spare + _FIT_SLACK:
        raise SpecError(
            f"width ({width}) is too narrow for whole values ({needed:.0f} px) and a label "
            f"beside a plot of {_MIN_PLOT_SHARE:.0%} of the width"
        )
    marker_room = min(max(needed, width / 4), spare - label_minimum) - _COLUMN_GAP
    texts = values(marker_room)
    value_width = max(_text_width(text, font, gap=_COLUMN_REACH) for text in texts) + _COLUMN_GAP
    value_width = min(value_width, spare - label_minimum)
    label_room = min(width / 2, spare - value_width)
    names = labels(label_room - _COLUMN_GAP)
    widest = max(_text_width(name, _LABEL_FONT, gap=_COLUMN_REACH) for name in names)
    label_width = min(widest + _COLUMN_GAP, label_room)
    return _SideColumns(names, texts, label_width, value_width)


def _bottom_axis(
    domain: tuple[float, float],
    left: float,
    right: float,
    y: float,
    *,
    fmt: Format,
    theme: Theme,
    width: int,
) -> list[str]:
    """Draw a horizontal waterfall's value axis at `y`, from `left` to `right`."""
    project = _axis_projector(domain, left, right)
    low, high = domain
    parts = [
        f'<line class="ct-wf-axis" x1="{project(low):.2f}" y1="{y:.2f}" '
        f'x2="{project(high):.2f}" y2="{y:.2f}" stroke="{_attr(theme.axis)}" '
        f'stroke-width="0.75"/>'
    ]

    ticks = _ticks(
        domain,
        right - left,
        fmt,
        lambda texts: (
            max(_text_width(text, _TICK_FONT, gap=_TICK_SPACING + _SLIGHT) for text in texts)
            + _TICK_SPACING
        ),
        lambda value, text: _tick_label_box(project(value), text, width),
    )
    for tick, text in ticks:
        x = project(tick)
        parts.append(_line(x, y, x, y + 3, theme.axis, 0.75))
        text_x, anchor = _place_tick_label(x, text, width)
        parts.append(_text(text_x, y + 13, text, theme.muted, anchor=anchor, size=_TICK_FONT))
    return parts


def _gutter_ticks(
    domain: tuple[float, float],
    bottom: float,
    top: float,
    *,
    fmt: Format,
    width: int,
    fits: Callable[[float], bool],
) -> tuple[list[tuple[float, str]], float]:
    """Choose a vertical waterfall's axis labels; return them and the gutter they need.

    `fits` tells whether a gutter of the given width leaves the columns room for values.
    Both go by mean widths; see `_wide_gutter`.
    """
    project = _axis_projector(domain, bottom, top)
    # Tick labels stay whole within a quarter of the width: keep every k-th tick until
    # they fit, down to the two end ticks.
    tick_room = width / 4 - _COLUMN_GAP

    def row(value: float, _text: str) -> _LabelBox:
        top, end = project(value) - _TICK_FONT / 2, project(value) + _TICK_FONT / 2
        return _LabelBox(top, end, top, end)

    def whole(text: str) -> bool:
        size = _mean_width(text, _TICK_FONT)
        return size <= tick_room + _FIT_SLACK and fits(size + _COLUMN_GAP)

    ticks = _ticks(
        domain,
        bottom - top,
        fmt,
        lambda _texts: _TICK_FONT + 4,
        row,
        whole,
    )

    def widest(kept: list[tuple[float, str]]) -> float:
        return max((_mean_width(text, _TICK_FONT) for _, text in kept), default=0.0)

    every = 1
    while widest(ticks[::every]) > tick_room + _FIT_SLACK:
        every += 1
        if every >= max(len(ticks), 2):
            raise SpecError(
                f"width ({width}) is too narrow for whole axis labels "
                f"({widest(ticks[:: every - 1]):.0f} px) in a quarter of the width; "
                'use orientation="horizontal"'
            )
    ticks = ticks[::every]
    return ticks, widest(ticks) + _COLUMN_GAP


def _wide_gutter(ticks: Sequence[tuple[float, str]]) -> float:
    """Return the gutter that keeps wide characters of axis labels inside the canvas too."""
    spare = _COLUMN_GAP - _TICK_GAP
    sizes = [_text_width(text, _TICK_FONT, gap=spare) for _, text in ticks]
    return max(sizes, default=0.0) + _COLUMN_GAP


def _left_axis(
    ticks: Sequence[tuple[float, str]],
    domain: tuple[float, float],
    project: Callable[[float], float],
    x: float,
    theme: Theme,
) -> list[str]:
    """Draw a vertical waterfall's value axis at `x`."""
    low, high = domain
    parts = [_line(x, project(high), x, project(low), theme.axis, 0.75)]
    for tick, text in ticks:
        y = project(tick)
        parts.append(_line(x - 3, y, x, y, theme.axis, 0.75))
        parts.append(_text(x - _TICK_GAP, y + 3, text, theme.muted, anchor="end", size=_TICK_FONT))
    return parts


def _horizontal(
    layout: WaterfallLayout, fmt: Format, theme: Theme, width: int, height: int | None
) -> _Drawing:
    bars = layout.bars
    count = len(bars)
    level = any(bar.kind == "level_start" for bar in bars)
    footnote = _FOOTNOTE_HEIGHT if layout.ci_label is not None else 0
    if height is None:
        pitch = float(_ROW_PITCH)
        height = count * _ROW_PITCH + _AXIS_HEIGHT + footnote
    else:
        pitch = (height - _AXIS_HEIGHT - footnote) / count
        if pitch < _MIN_ROW_PITCH:
            raise SpecError(
                f"height ({height}) leaves {pitch:.1f} px per bar; "
                f"{count} bars need at least {_MIN_ROW_PITCH} px each"
            )
    thickness = min(_BAR_THICKNESS, int(pitch * 0.6))

    over_low, over_high = _clipped_sides(bars, layout.domain)
    pad_low = _INSET + (_CLIP_MARGIN if over_low else 0)
    pad_high = _INSET + (_CLIP_MARGIN if over_high else 0)
    labels, values, label_col, value_col = _side_columns(
        width,
        pad_low + pad_high,
        lambda room: [_value_text(bar, fmt, level=level, room=room) for bar in bars],
        lambda room: _labels(layout, fmt, room, _COLUMN_REACH),
    )
    left = label_col + pad_low
    right = width - value_col - pad_high
    domain = layout.domain
    low, high = domain
    project = _axis_projector(domain, left, right)
    rows_bottom = count * pitch
    centres = [(index + 0.5) * pitch for index in range(count)]

    parts: list[str] = []
    parts.append(_line(0, (count - 1) * pitch, width, (count - 1) * pitch, theme.rule))
    if low <= 0 <= high:
        zero = project(0.0)
        parts.append(_line(zero, 0, zero, rows_bottom, theme.axis))
    for bar, centre, label, value in zip(bars, centres, labels, values, strict=True):
        top, color = centre - thickness / 2, theme.color(bar.role)
        opacity = _FILL_OPACITY[bar.kind]
        parts.append(_row_bar(bar, domain, project, top, thickness, color, opacity))
        if bar.interval is not None:
            parts.append(_whisker(bar.interval, domain, project, centre, thickness, theme))
        label_color, style = _label_style(bar, theme)
        parts.append(
            _text(
                0,
                centre + 4,
                _fit(label, label_col - _COLUMN_GAP, gap=_COLUMN_REACH),
                label_color,
                style=style,
            )
        )
        parts.append(
            _text(
                width,
                centre + 4,
                value,
                _value_color(bar, theme),
                anchor="end",
                style=' font-weight="600"' if bar.kind in _CLOSING_KINDS else "",
            )
        )
    for index in range(count - 1):
        at = bars[index].end
        if low <= at <= high:
            x = project(at)
            above, below = centres[index] + thickness / 2, centres[index + 1] - thickness / 2
            parts.append(_connector(x, above, x, below, theme.axis))

    axis_y = rows_bottom + 2
    parts += _bottom_axis(domain, left, right, axis_y, fmt=fmt, theme=theme, width=width)

    if layout.breaks:
        base = _base(layout)
        inward = 1 if base == low else -1
        xb = project(base)
        mark = []
        for offset in (3, 7):
            xs = xb + inward * offset
            mark.append(_line(xs - 2, axis_y + 4, xs + 2, axis_y - 4, theme.axis))
        for bar, centre in zip(bars, centres, strict=True):
            if bar.kind in _CUT_KINDS and abs(project(bar.end) - xb) > 16:
                cut = xb + inward * 10
                top, bottom = centre - thickness / 2 - 1, centre + thickness / 2 + 1
                mark.append(
                    f'<polygon points="{cut - 3:.2f},{bottom:.2f} {cut + 1:.2f},{top:.2f} '
                    f'{cut + 4:.2f},{top:.2f} {cut:.2f},{bottom:.2f}" '
                    f'fill="{_attr(theme.surface)}"/>'
                )
        parts.append(f'<g class="ct-wf-break">{"".join(mark)}</g>')

    parts.append(_footnote(layout.ci_label, theme, width, height))
    rect = {"left": label_col, "right": width - value_col, "top": 0.0, "bottom": rows_bottom}
    return _Drawing(height, "".join(parts), rect, centres)


def _whisker(
    interval: tuple[float, float],
    domain: tuple[float, float],
    project: Callable[[float], float],
    centre: float,
    thickness: float,
    theme: Theme,
    *,
    vertical: bool = False,
    outline: bool = False,
) -> str:
    """One whisker across `centre`, clipped to the domain; caps only on unclipped ends.

    `outline` draws it over a wider one in the background's colour, to show on any bar.
    """
    low, high = interval
    lo, hi = project(_clamp(low, domain)), project(_clamp(high, domain))
    cap = min(thickness * 0.25, 5.0)

    def segment(a: float, b: float, at: float) -> str:
        if vertical:
            return f'<line x1="{at - cap:.2f}" y1="{a:.2f}" x2="{at + cap:.2f}" y2="{b:.2f}"/>'
        return f'<line x1="{a:.2f}" y1="{at - cap:.2f}" x2="{b:.2f}" y2="{at + cap:.2f}"/>'

    if vertical:
        lines = [f'<line x1="{centre:.2f}" y1="{lo:.2f}" x2="{centre:.2f}" y2="{hi:.2f}"/>']
    else:
        lines = [f'<line x1="{lo:.2f}" y1="{centre:.2f}" x2="{hi:.2f}" y2="{centre:.2f}"/>']
    for bound, pixel in ((low, lo), (high, hi)):
        if domain[0] <= bound <= domain[1]:
            lines.append(segment(pixel, pixel, centre))
    drawn = "".join(lines)
    under = (
        f'<g stroke="{_attr(theme.surface)}" stroke-width="3.25" stroke-linecap="square">'
        f"{drawn}</g>"
        if outline
        else ""
    )
    return (
        f'{under}<g class="ct-wf-whisker" stroke="{_attr(theme.text)}" stroke-width="1.25">'
        f"{drawn}</g>"
    )


def _vertical(
    layout: WaterfallLayout, fmt: Format, theme: Theme, width: int, height: int | None
) -> _Drawing:
    bars = layout.bars
    count = len(bars)
    level = any(bar.kind == "level_start" for bar in bars)
    footnote = _FOOTNOTE_HEIGHT if layout.ci_label is not None else 0
    if height is None:
        height = _VERTICAL_PLOT_HEIGHT + _VERTICAL_LABEL_BAND + footnote
    plot_height = height - _VERTICAL_LABEL_BAND - footnote
    over_low, over_high = _clipped_sides(bars, layout.domain)
    top = _VALUE_HEADROOM + _INSET + (_CLIP_MARGIN if over_high else 0)
    bottom = plot_height - _INSET - (_CLIP_MARGIN if over_low else 0)
    if bottom - top < _MIN_PLOT_SPAN:
        raise SpecError(
            f"height ({height}) leaves {bottom - top:.0f} px for the value axis; "
            f"at least {_MIN_PLOT_SPAN} are needed"
        )
    domain = layout.domain
    low, high = domain
    project = _axis_projector(domain, bottom, top)
    needed = max(
        _mean_width(_value_text(bar, fmt, level=level, room=0.0), _LABEL_FONT) for bar in bars
    )
    ticks, gutter = _gutter_ticks(
        domain,
        bottom,
        top,
        fmt=fmt,
        width=width,
        fits=lambda gutter: needed <= (width - gutter - 2) / count - _VALUE_GAP + _FIT_SLACK,
    )
    column = (width - gutter - 2) / count
    # Whole values must fit their columns; narrow containers take the horizontal layout.
    value_room = column - _VALUE_GAP
    if needed > value_room + _FIT_SLACK:
        raise SpecError(
            f"width ({width}) is too narrow for whole values ({needed:.0f} px) in {count} "
            f'columns of {column:.0f} px; use orientation="horizontal"'
        )
    gutter = _wide_gutter(ticks)
    column = (width - gutter - 2) / count
    value_room = column - _VALUE_GAP
    bar_width = max(int(column * 0.6), 1)
    centres = [gutter + (index + 0.5) * column for index in range(count)]
    labels = _labels(layout, fmt, value_room, _VALUE_GAP)
    labels = _column_labels(bars, centres, labels, value_room, width)
    values: list[_ColumnText] = []

    parts: list[str] = []
    rule_x = gutter + (count - 1) * column
    parts.append(_line(rule_x, 0, rule_x, plot_height + _VERTICAL_LABEL_BAND - 4, theme.rule))
    if low <= 0 <= high:
        zero = project(0.0)
        parts.append(_line(gutter, zero, width - 2, zero, theme.axis))
    parts += _left_axis(ticks, domain, project, gutter, theme)
    for bar, centre, label in zip(bars, centres, labels, strict=True):
        left, color = centre - bar_width / 2, theme.color(bar.role)
        opacity = _FILL_OPACITY[bar.kind]
        parts.append(_column_bar(bar, domain, project, left, bar_width, color, opacity))
        if bar.interval is not None:
            parts.append(
                _whisker(bar.interval, domain, project, centre, bar_width, theme, vertical=True)
            )
        reach = _reach(bar)[1]
        value_y = project(_clamp(reach, domain)) - (_CLIP_MARGIN if reach > high else 0) - 4
        closing = bar.kind in _CLOSING_KINDS
        text = _value_text(bar, fmt, level=level, room=value_room)
        value = _column_value(centre, value_y, text, _LABEL_FONT, width, bold=closing)
        values.append(value)
        parts.append(
            _text(
                value.x,
                value_y,
                text,
                _value_color(bar, theme),
                anchor="middle",
                style=' font-weight="600"' if closing else "",
            )
        )
        label_color, style = _label_style(bar, theme)
        parts.append(
            _text(centre, plot_height + 16, label, label_color, anchor="middle", style=style)
        )
    _check_values(values, _LABEL_FONT, width)
    for index in range(count - 1):
        at = bars[index].end
        if low <= at <= high:
            y = project(at)
            start, end = centres[index] + bar_width / 2, centres[index + 1] - bar_width / 2
            parts.append(_connector(start, y, end, y, theme.axis))

    if layout.breaks:
        base = _base(layout)
        inward = -1 if base == low else 1
        yb = project(base)
        mark = []
        for offset in (3, 7):
            ys = yb + inward * offset
            mark.append(_line(gutter - 4, ys + 2, gutter + 4, ys - 2, theme.axis))
        for bar, centre in zip(bars, centres, strict=True):
            if bar.kind in _CUT_KINDS and abs(project(bar.end) - yb) > 16:
                cut = yb + inward * 10
                left, right = centre - bar_width / 2 - 1, centre + bar_width / 2 + 1
                mark.append(
                    f'<polygon points="{left:.2f},{cut + 3:.2f} {right:.2f},{cut - 1:.2f} '
                    f'{right:.2f},{cut - 4:.2f} {left:.2f},{cut:.2f}" '
                    f'fill="{_attr(theme.surface)}"/>'
                )
        parts.append(f'<g class="ct-wf-break">{"".join(mark)}</g>')

    parts.append(_footnote(layout.ci_label, theme, width, height))
    rect = {"left": gutter, "right": width - 2.0, "top": 0.0, "bottom": plot_height}
    return _Drawing(height, "".join(parts), rect, centres)


def _tooltip_points(
    bars: Sequence[Bar],
    domain: tuple[float, float],
    rows: Sequence[int],
    centres: Sequence[float],
    fmt: Format,
    extras: tuple[tuple[str, tuple[str, ...]], ...],
    *,
    vertical: bool,
) -> list[dict[str, Any]]:
    """One inspection record per bar, in drawing order.

    `rows` holds each bar's position in `centres`, the drawn rows or columns.
    Change bars list their share of the total change (unless that total formats to
    zero), the running total they reach, a fold's members and the caller's extras for
    their `Step`; subtotal, total and level bars show their value and interval only.
    A bar clipped by the domain reports the side it leaves: ``"above"``/``"below"``
    on a vertical chart, ``"right"``/``"left"`` on a horizontal one.
    """
    past_high, past_low = ("above", "below") if vertical else ("right", "left")
    level = any(bar.kind == "level_start" for bar in bars)
    low, high = domain
    total = math.fsum(bar.value for bar in bars if bar.kind in _CHANGE_KINDS)
    show_share = not _formats_as_zero(fmt, total)
    points = []
    for row, bar in zip(rows, bars, strict=True):
        plain = _shows_level(bar, level=level)
        change = bar.kind in _CHANGE_KINDS
        # A change bar's whisker is drawn from where it starts; report it as a change.
        offset = bar.start if change else 0.0
        bounds = (
            ("Missing", "Missing")
            if bar.interval is None
            else tuple(
                _formatted(fmt, value - offset) if plain else _signed(fmt, value - offset)
                for value in bar.interval
            )
        )
        rows: list[tuple[str, str]] = []
        if change:
            if show_share:
                rows.append(("Share of change", _SHARE_FORMAT(bar.value / total)))
            running = _formatted(fmt, bar.end) if level else _signed(fmt, bar.end)
            rows.append(("Running total", running))
            rows.extend((label, _signed(fmt, value)) for label, value in bar.members)
            if bar.source_index is not None:
                rows.extend((label, values[bar.source_index]) for label, values in extras)
        a, b = sorted((bar.start, bar.end))
        points.append(
            {
                "x": row,
                "px": centres[row],
                "py": None,
                "x_text": bar.label,
                "value_text": _value_text(bar, fmt, level=level, room=math.inf),
                "lower_text": bounds[0],
                "upper_text": bounds[1],
                "status": past_high if b > high else past_low if a < low else "value",
                "extras": rows,
            }
        )
    return points


def _step_count(bars: Iterable[Bar]) -> int:
    """Count the caller's `Step` entries: each is a step bar or a member of the fold."""
    return sum(len(bar.members) if bar.kind == "fold" else bar.kind == "step" for bar in bars)


def _check_width(width: object) -> None:
    """Refuse a width that is not a positive int."""
    if isinstance(width, bool) or not isinstance(width, int) or width < 1:
        raise SpecError("width must be a positive int")


def render_waterfall(
    layout: WaterfallLayout,
    *,
    orientation: Orientation,
    fmt: Format,
    theme: Theme,
    width: int,
    height: int | None,
    tooltip: Tooltip | None = None,
    tooltip_values: Sequence[TooltipValues] = (),
) -> str:
    """Draw a positioned waterfall as an ``<svg>``.

    Parameters
    ----------
    layout
        Bars and axis from `layout_waterfall`.
    orientation
        ``"horizontal"``: one row per bar, labels left, values right, axis below.
        ``"vertical"``: one column per bar, labels under, values above, axis left.
    fmt
        Formats values and tick labels.
    theme
        Supplies every colour.
    width
        Root width in pixels; nothing draws outside it.
    height
        Root height in pixels, or None to derive it from the bar count.
    tooltip
        Attach bar inspection, selected along y (horizontal) or x (vertical).
    tooltip_values
        Extra measures aligned to the caller's `Step` entries; requires `tooltip`.

    Returns
    -------
    str
        A complete ``<svg>`` element.

    Raises
    ------
    SpecError
        When `width` or `height` leaves no room for whole values, whole axis labels or
        the plot, or `tooltip_values` come without `tooltip` or do not align with the
        steps.
    """
    _check_width(width)
    extras = _tooltip_extras(tooltip, tooltip_values, size=_step_count(layout.bars))
    draw = _horizontal if orientation == "horizontal" else _vertical
    drawing = draw(layout, fmt, theme, width, height)
    if tooltip is None:
        return _svg(width, drawing.height, drawing.body)
    return _inspection_svg(
        width,
        drawing.height,
        drawing.body,
        kind="sparkline",
        rect=drawing.rect,
        traces=[
            {
                "label": "",
                "color": theme.text,
                "points": _tooltip_points(
                    layout.bars,
                    layout.domain,
                    range(len(layout.bars)),
                    drawing.centres,
                    fmt if tooltip.fmt is None else tooltip.fmt,
                    extras,
                    vertical=orientation == "vertical",
                ),
            }
        ],
        theme=theme,
        tooltip=replace(tooltip, x_label=""),
        axis="y" if orientation == "horizontal" else "x",
    )


def _check_frame(orientation: object, height: object) -> None:
    """Refuse an unknown orientation or a height that is not a positive int or None."""
    if orientation not in _ORIENTATIONS:
        raise SpecError(f"orientation must be one of {_ORIENTATIONS}, got {orientation!r}")
    if height is not None and (
        isinstance(height, bool) or not isinstance(height, int) or height < 1
    ):
        raise SpecError("height must be a positive int or None")


def _emitter_layout(
    data: Sequence[Step | Subtotal],
    *,
    name: str,
    tooltip_values: Sequence[TooltipValues],
    observed_total: float | None,
    residual_label: str,
    total_interval: tuple[float, float] | None,
    total_label: str,
    start: Level | None,
    orientation: Orientation,
    order: Literal["given", "magnitude"],
    max_steps: int | None,
    ci: float,
    ci_label: str | None,
    fmt: Format,
    direction: Direction,
    domain: tuple[float, float] | None,
    height: int | None,
) -> tuple[WaterfallLayout, Sequence[TooltipValues]]:
    """Validate the emitter's own options, lay out its entries and order their extras.

    `name` is the surface to name when extras given by name do not fit the steps.
    """
    _check_frame(orientation, height)
    if observed_total is not None and (
        isinstance(observed_total, bool) or not isinstance(observed_total, Real)
    ):
        raise SpecError("observed_total must be a finite number")
    if not callable(fmt):
        raise SpecError(f"fmt must be callable, got {type(fmt).__name__}")
    if isinstance(data, (str, bytes)) or not isinstance(data, Iterable):
        raise SpecError("data must be a sequence of Step or Subtotal entries")
    entries = tuple(data)
    layout = layout_waterfall(
        entries,
        fmt=fmt,
        observed_total=observed_total,
        residual_label=residual_label,
        total_interval=total_interval,
        total_label=total_label,
        start=start,
        order=order,
        max_steps=max_steps,
        ci=ci,
        ci_label=ci_label,
        direction=direction,
        domain=domain,
    )
    labels = [entry.label for entry in entries if isinstance(entry, Step)]
    return layout, _match_by_name(tooltip_values, labels, surface=name, what="steps")


def waterfall(  # noqa: PLR0913
    data: Sequence[Step | Subtotal] | IntoDataFrame,
    *,
    label: str | None = None,
    value: str | None = None,
    interval: tuple[str, str] | None = None,
    samples: str | None = None,
    draw: str | tuple[str, ...] | None = None,
    subtotals: Mapping[str, str] | None = None,
    observed_total: float | None = None,
    residual_label: str = "Unexplained",
    total_interval: tuple[float, float] | None = None,
    total_label: str = "Total change",
    start: Level | None = None,
    orientation: Orientation = "horizontal",
    order: Literal["given", "magnitude"] = "given",
    max_steps: int | None = None,
    ci: float = 0.90,
    ci_label: str | None = None,
    fmt: Format = _DEFAULT_FORMAT,
    direction: Direction = "higher_is_better",
    domain: tuple[float, float] | None = None,
    theme: Theme = DEFAULT,
    width: int = 560,
    height: int | None = None,
    tooltip: Tooltip | None = None,
    tooltip_values: Sequence[TooltipValues] = (),
) -> str:
    """Render a waterfall: each step a floating bar from the running total, then the total.

    With a dataframe ``df`` that has one row per step::

        waterfall(df, label="driver", value="contribution")

    Parameters
    ----------
    data
        `Step` entries in order, with optional `Subtotal` bars between them; or a long
        dataframe (pandas, polars or pyarrow) whose columns the next six keywords name.
        Steps keep the order in which their labels first appear.
    label
        Dataframe column of step names; one row per step, or one per step and draw.
    value
        Dataframe column of changes; one row per step.
    interval
        Dataframe columns ``(lower, upper)``, with `value`; one row per step.
    samples
        Dataframe column of joint draws, instead of `value`; one row per step and draw.
    draw
        Dataframe column, or tuple of columns, identifying each draw of `samples`; every
        step needs the same ids, and rows are matched by them.
    subtotals
        Subtotal label to the step it follows, for a dataframe of either row shape.
    observed_total
        The measured total change, as a single number; per-draw observed totals are not
        accepted. A gap from the sum of the steps that does not format to zero under
        `fmt` becomes a residual step, so the total shows this value.
    residual_label
        Label of the residual step.
    total_interval
        Whisker on the total (or end) bar, in change units; supplied intervals only.
    total_label
        Label of the total bar.
    start
        Starting level: draws a level bridge from it to the end level instead of a
        total bar. The only axis that may exclude 0, and then it draws a break mark.
    orientation
        ``"horizontal"`` (rows) or ``"vertical"`` (columns).
    order
        ``"magnitude"`` sorts steps by descending absolute value.
    max_steps
        Keep this many largest steps and fold the rest into one ``"N others"`` bar.
    ci
        Quantile range that whiskers show for `samples`.
    ci_label
        Name of the interval in the footnote; defaults to ``f"{ci:.0%} interval"`` for
        samples and ``"interval"`` for supplied intervals.
    fmt
        Formats values and tick labels; step values always carry an explicit sign.
    direction
        Which sign of change is favorable, for bar colours.
    domain
        Axis ``(low, high)``, e.g. to share a scale across plots; on the change axis it
        must contain 0. Bars beyond it clip with a fade.
    theme
        Supplies every colour.
    width
        Root width in pixels.
    height
        Root height in pixels; derived from the bar count when None.
    tooltip
        Attach bar inspection (activate it with `coeftable.interactive_html`): each
        bar's value and interval, a change's share of the total and the running total,
        a fold's members, and `tooltip_values`. Its `fields` name dataframe columns and
        need one row per step.
    tooltip_values
        Extra measures, shown after the tooltip's fields: one value per `Step` in input
        order, or a mapping of step label to value. They stay with their step through
        ordering. Requires `tooltip`.

    Returns
    -------
    str
        A complete ``<svg>`` element.

    Raises
    ------
    SpecError
        On invalid entries or options.
    ColumnNotFoundError
        When a named dataframe column is absent.
    """
    inputs = step_inputs(
        data,
        name="waterfall",
        label=label,
        value=value,
        interval=interval,
        samples=samples,
        draw=draw,
        subtotals=subtotals,
        tooltip=tooltip,
        tooltip_values=tooltip_values,
    )
    layout, extras = _emitter_layout(
        inputs.data,
        name="waterfall",
        tooltip_values=inputs.tooltip_values,
        observed_total=observed_total,
        residual_label=residual_label,
        total_interval=total_interval,
        total_label=total_label,
        start=start,
        orientation=orientation,
        order=order,
        max_steps=max_steps,
        ci=ci,
        ci_label=ci_label,
        fmt=fmt,
        direction=direction,
        domain=domain,
        height=height,
    )
    return render_waterfall(
        layout,
        orientation=orientation,
        fmt=fmt,
        theme=theme,
        width=width,
        height=height,
        tooltip=inputs.tooltip,
        tooltip_values=extras,
    )
