"""SVG rendering of several waterfalls on one axis, coloured by group."""

from __future__ import annotations

import colorsys
import re
import textwrap
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from itertools import pairwise
from numbers import Real
from typing import Any, Literal, NamedTuple

from narwhals.typing import IntoDataFrame

from coeftable._columns import _period_texts
from coeftable._long_frame import grouped_step_inputs
from coeftable._ranges import series_color
from coeftable._svg_layout import (
    _LEGEND_GAP,
    _LEGEND_SPARE,
    _axis_projector,
    _clip_label,
    _legend_places,
    _mean_width,
    _text_width,
)
from coeftable._waterfall_svg import (
    _AXIS_HEIGHT,
    _BAR_THICKNESS,
    _CHANGE_KINDS,
    _CLIP_MARGIN,
    _CLOSING_KINDS,
    _COLUMN_GAP,
    _COLUMN_REACH,
    _FIT_SLACK,
    _FOOTNOTE_HEIGHT,
    _INSET,
    _LABEL_FONT,
    _MIN_PLOT_SPAN,
    _VALUE_GAP,
    _VALUE_HEADROOM,
    _VERTICAL_LABEL_BAND,
    _VERTICAL_PLOT_HEIGHT,
    Orientation,
    _bottom_axis,
    _check_frame,
    _check_values,
    _check_width,
    _clamp,
    _clipped_sides,
    _column_bar,
    _column_labels,
    _column_value,
    _ColumnText,
    _connector,
    _Drawing,
    _fit,
    _footnote,
    _gutter_ticks,
    _label_style,
    _left_axis,
    _line,
    _reach,
    _row_bar,
    _side_columns,
    _step_count,
    _text,
    _tooltip_points,
    _undecided,
    _value_text,
    _whisker,
    _wide_gutter,
)
from coeftable.errors import SpecError
from coeftable.format import Format, Number
from coeftable.svg import _attr, _inspection_svg, _svg, _tooltip_extras
from coeftable.theme import DEFAULT, Theme
from coeftable.tooltips import Tooltip, TooltipValues
from coeftable.waterfall import (
    Bar,
    BarKind,
    GroupedLayout,
    Step,
    Subtotal,
    _naming,
    layout_waterfalls,
)

_DEFAULT_FORMAT = Number()

# A horizontal row gives each group a slot, and leaves a gap to the next row.
_SLOT = 13
_ROW_GAP = 9
_ROW_FONT = 10.0
_MIN_SLOT = _ROW_FONT + 1
# Space between the bars of neighbouring groups.
_BAR_GAP = 2
# Share of a vertical column that its groups fill.
_COLUMN_SHARE = 0.8
_COLUMN_FONT = 9.5

# Steps are paler than totals, and undecided steps fainter still.
_OPACITY: dict[BarKind, float] = {
    "step": 0.72,
    "residual": 0.15,
    "fold": 0.45,
    "subtotal": 0.85,
    "total": 1.0,
}
_UNDECIDED_OPACITY = 0.3
_CONNECTOR_OPACITY = 0.55

# An arrow sits this far inside the end of its bar, and needs a bar this long.
_ARROW_INSET = 3
_ARROW_SIZE = 4
_ARROW_MIN_LENGTH = 9

_LEGEND_ROW = 16
_LEGEND_PAD = 8
_LEGEND_SWATCH = 9
_LEGEND_TEXT = 13

# Hues, in degrees, that the default group colours leave out.
_RED = (20.0, 340.0)
_GREEN = (80.0, 170.0)


def _is_red_or_green(color: str) -> bool:
    """Whether a hex colour is a red or a green; greys and other notations are neither."""
    if re.fullmatch(r"#[0-9a-fA-F]{3}", color):
        color = "#" + "".join(digit * 2 for digit in color[1:])
    if re.fullmatch(r"#[0-9a-fA-F]{6}", color) is None:
        return False
    red, green, blue = (int(color[at : at + 2], 16) / 255 for at in (1, 3, 5))
    if red == green == blue:
        return False
    degrees = colorsys.rgb_to_hsv(red, green, blue)[0] * 360
    return degrees < _RED[0] or degrees > _RED[1] or _GREEN[0] <= degrees <= _GREEN[1]


def group_colors(
    names: Sequence[Any], colors: Mapping[Any, str] | None, theme: Theme
) -> list[str]:
    """Return each group's colour: the one given for it, or the theme's for its position.

    The theme's series colours are used without the reds and greens, unless nothing else
    is left.
    """
    neutral = tuple(color for color in theme.series_palette if not _is_red_or_green(color))
    theme = replace(theme, series_palette=neutral or theme.series_palette)
    return [series_color(name, index, colors, theme) for index, name in enumerate(names)]


class _Legend(NamedTuple):
    """Group names placed in rows above the plot.

    `chips` holds each name's row, x and lines. `beside` is whether they all fit in one row
    that starts at the plot's left edge; otherwise they start at the left of the canvas.
    """

    height: int
    chips: list[tuple[int, float, list[str]]]
    beside: bool


def _legend_lines(name: str, room: float) -> list[str]:
    """Break `name` into lines that fit `room`, or keep it whole when it fits."""
    lines, budget = [name], int(room / _text_width("x", _LABEL_FONT))
    while budget > 0 and any(_clip_label(line, room, _LABEL_FONT) != line for line in lines):
        # A line of wide letters holds fewer than `budget` of them.
        lines, budget = textwrap.wrap(name, budget), budget - 1
    return lines


def _legend_rows(names: Sequence[str], width: int, left: float) -> _Legend:
    """Place every name in full, on more rows as needed; `left` is the plot's left edge."""
    sizes = [_LEGEND_TEXT + _text_width(name, _LABEL_FONT) for name in names]
    # A name with wide characters may use some of the gap to the next one.
    taken = [_LEGEND_TEXT + _text_width(name, _LABEL_FONT, gap=_LEGEND_SPARE) for name in names]
    texts = [_legend_lines(name, width - _LEGEND_TEXT) for name in names]
    entries = [
        (size, take + _LEGEND_GAP, len(lines))
        for size, take, lines in zip(sizes, taken, texts, strict=True)
    ]
    places = _legend_places(entries, left=0.0, right=width)
    chips = [(row, x, lines) for (row, x), lines in zip(places, texts, strict=True)]
    last, _, lines = chips[-1]
    needed = sum([*taken[:-1], sizes[-1]]) + _LEGEND_GAP * (len(names) - 1)
    beside = needed <= width - left
    return _Legend((last + len(lines)) * _LEGEND_ROW + _LEGEND_PAD, chips, beside)


def _draw_legend(legend: _Legend, colors: Sequence[str], left: float, theme: Theme) -> list[str]:
    parts = []
    start = left if legend.beside else 0.0
    for (row, x, lines), color in zip(legend.chips, colors, strict=True):
        top = row * _LEGEND_ROW
        parts.append(
            f'<rect x="{start + x:.2f}" y="{top + 4}" width="{_LEGEND_SWATCH}" '
            f'height="{_LEGEND_SWATCH}" fill="{_attr(color)}"/>'
        )
        parts.extend(
            _text(start + x + _LEGEND_TEXT, top + 12 + index * _LEGEND_ROW, line, theme.text)
            for index, line in enumerate(lines)
        )
    return parts


_NO_LEGEND = _Legend(0, [], True)


def _opacity(bar: Bar) -> float:
    return _UNDECIDED_OPACITY if _undecided(bar) else _OPACITY[bar.kind]


def _arrow(
    bar: Bar,
    domain: tuple[float, float],
    project: Callable[[float], float],
    centre: float,
    thickness: float,
    theme: Theme,
    *,
    vertical: bool,
) -> str:
    """Draw a chevron inside a change bar, pointing to where it ends, when the bar has room."""
    if bar.kind not in _CHANGE_KINDS:
        return ""
    clear = bar.end
    if bar.interval is not None:
        # A whisker would cover the arrow, so it stops where the whisker begins.
        low, high = bar.interval
        clear = min(clear, low) if bar.value > 0 else max(clear, high)
        if (clear - bar.start) * bar.value <= 0:
            return ""
    start, end = project(_clamp(bar.start, domain)), project(_clamp(clear, domain))
    half = min(_ARROW_SIZE, thickness / 2 - 2)
    if abs(end - start) <= _ARROW_MIN_LENGTH or half < 2:
        return ""
    back = 1 if start > end else -1
    tip = end + back * _ARROW_INSET
    tail = tip + back * half
    points = ((centre - half, tail), (centre, tip), (centre + half, tail))
    path = " L".join(
        f"{across:.2f} {along:.2f}" if vertical else f"{along:.2f} {across:.2f}"
        for across, along in points
    )
    # Over a wider stroke in the background's colour, so that it shows on any bar.
    return (
        f'<path d="M{path}" fill="none" stroke="{_attr(theme.surface)}" stroke-width="3.25" '
        'stroke-linecap="square"/>'
        f'<path class="ct-wf-arrow" d="M{path}" fill="none" stroke="{_attr(theme.text)}" '
        'stroke-width="1.25"/>'
    )


def _value_color(bar: Bar, theme: Theme) -> str:
    """Return a value's colour: muted for undecided steps and residuals."""
    return theme.muted if bar.kind == "residual" or _undecided(bar) else theme.text


def _weight(bar: Bar) -> str:
    return ' font-weight="600"' if bar.kind in _CLOSING_KINDS else ""


def _all_bars(layout: GroupedLayout) -> list[Bar]:
    return [bar for row in layout.rows for bar in row.bars if bar is not None]


def _own_bars(layout: GroupedLayout, group: int) -> tuple[list[int], list[Bar]]:
    """Return the rows where a group has a bar, and those bars."""
    own = [(row, bar) for row, entry in enumerate(layout.rows) if (bar := entry.bars[group])]
    return [row for row, _ in own], [bar for _, bar in own]


def _joints(layout: GroupedLayout, groups: int) -> list[tuple[int, int, int, float]]:
    """Return each connector's group, its two rows and its value, across rows without a bar."""
    low, high = layout.domain
    joints = []
    for group in range(groups):
        for (row, bar), (following, _) in pairwise(zip(*_own_bars(layout, group), strict=True)):
            if low <= bar.end <= high:
                joints.append((group, row, following, bar.end))
    return joints


def _grouped_rows(
    layout: GroupedLayout,
    names: Sequence[str],
    colors: Sequence[str],
    fmt: Format,
    theme: Theme,
    width: int,
    height: int | None,
    *,
    legend: bool,
) -> _Drawing:
    """Draw one row per step, holding a thin bar per group."""
    rows, domain = layout.rows, layout.domain
    count, groups = len(rows), len(names)
    over_low, over_high = _clipped_sides(_all_bars(layout), domain)
    pad_low = _INSET + (_CLIP_MARGIN if over_low else 0)
    pad_high = _INSET + (_CLIP_MARGIN if over_high else 0)

    def value_texts(room: float) -> list[str]:
        return [
            "" if bar is None else _value_text(bar, fmt, level=False, room=room, font=_ROW_FONT)
            for row in rows
            for bar in row.bars
        ]

    labels, values, label_col, value_col = _side_columns(
        width, pad_low + pad_high, value_texts, lambda _: [row.label for row in rows], _ROW_FONT
    )
    left, right = label_col + pad_low, width - value_col - pad_high

    chips = _legend_rows(names, width, left) if legend else _NO_LEGEND
    top = chips.height
    around = top + _AXIS_HEIGHT + (_FOOTNOTE_HEIGHT if layout.ci_label is not None else 0)
    slot = float(_SLOT)
    if height is None:
        pitch = groups * slot + _ROW_GAP
        height = round(around + count * pitch)
    else:
        pitch = (height - around) / count
        slot = min(pitch / (groups + _ROW_GAP / _SLOT), _BAR_THICKNESS + _BAR_GAP)
        if slot < _MIN_SLOT:
            raise SpecError(
                f"height ({height}) leaves {max(slot, 0):.1f} px per bar; {count} rows of "
                f"{groups} groups need at least {_MIN_SLOT:g} px each"
            )
    thickness = int(slot) - _BAR_GAP
    project = _axis_projector(domain, left, right)
    bottom = top + count * pitch
    centres = [top + (index + 0.5) * pitch for index in range(count)]
    offsets = [(group - (groups - 1) / 2) * slot for group in range(groups)]

    parts = _draw_legend(chips, colors, left, theme) if legend else []
    rule_y = bottom - pitch
    parts.append(_line(0, rule_y, width, rule_y, theme.rule))
    parts.append(_line(project(0.0), top, project(0.0), bottom, theme.axis))
    # Connectors cross the other groups' bars, so they go underneath.
    for group, row, following, at in _joints(layout, groups):
        x, offset = project(at), offsets[group]
        start = centres[row] + offset + thickness / 2
        end = centres[following] + offset - thickness / 2
        parts.append(_connector(x, start, x, end, colors[group], _CONNECTOR_OPACITY))
    texts = iter(values)
    for row, centre, label in zip(rows, centres, labels, strict=True):
        for bar, offset, color in zip(row.bars, offsets, colors, strict=True):
            value = next(texts)
            if bar is None:
                continue
            y = centre + offset
            parts.append(
                _row_bar(bar, domain, project, y - thickness / 2, thickness, color, _opacity(bar))
            )
            parts.append(_arrow(bar, domain, project, y, thickness, theme, vertical=False))
            if bar.interval is not None:
                parts.append(
                    _whisker(bar.interval, domain, project, y, thickness, theme, outline=True)
                )
            parts.append(
                _text(
                    width,
                    y + 3.5,
                    value,
                    _value_color(bar, theme),
                    anchor="end",
                    size=_ROW_FONT,
                    style=_weight(bar),
                )
            )
        named = next(bar for bar in row.bars if bar is not None)
        label_color, style = _label_style(named, theme)
        text = _fit(label, label_col - _COLUMN_GAP, gap=_COLUMN_REACH)
        parts.append(_text(0, centre + 4, text, label_color, style=style))
    parts += _bottom_axis(domain, left, right, bottom + 2, fmt=fmt, theme=theme, width=width)
    parts.append(_footnote(layout.ci_label, theme, width, height))
    rect = {"left": label_col, "right": width - value_col, "top": float(top), "bottom": bottom}
    return _Drawing(height, "".join(parts), rect, centres)


def _grouped_columns(
    layout: GroupedLayout,
    names: Sequence[str],
    colors: Sequence[str],
    fmt: Format,
    theme: Theme,
    width: int,
    height: int | None,
    *,
    legend: bool,
) -> _Drawing:
    """Draw one column per step, holding the groups' bars side by side."""
    rows, domain = layout.rows, layout.domain
    count, groups = len(rows), len(names)
    # The gutter is known only once the height is; it never exceeds a quarter of the width.
    chips = _legend_rows(names, width, width / 4) if legend else _NO_LEGEND
    around = _VERTICAL_LABEL_BAND + (_FOOTNOTE_HEIGHT if layout.ci_label is not None else 0)
    if height is None:
        height = chips.height + _VERTICAL_PLOT_HEIGHT + around
    plot_bottom = height - around
    bars = _all_bars(layout)
    over_low, over_high = _clipped_sides(bars, domain)
    top = chips.height + _VALUE_HEADROOM + _INSET + (_CLIP_MARGIN if over_high else 0)
    bottom = plot_bottom - _INSET - (_CLIP_MARGIN if over_low else 0)
    if bottom - top < _MIN_PLOT_SPAN:
        raise SpecError(
            f"height ({height}) leaves {max(bottom - top, 0):.0f} px for the value axis; "
            f"at least {_MIN_PLOT_SPAN} are needed"
        )
    needed = max(
        _mean_width(_value_text(bar, fmt, level=False, room=0.0), _COLUMN_FONT) for bar in bars
    )

    def slot_width(gutter: float) -> float:
        return (width - gutter - 2) / count * _COLUMN_SHARE / groups

    ticks, gutter = _gutter_ticks(
        domain,
        bottom,
        top,
        fmt=fmt,
        width=width,
        fits=lambda gutter: needed <= slot_width(gutter) - _BAR_GAP + _FIT_SLACK,
    )
    column, slot = (width - gutter - 2) / count, slot_width(gutter)
    value_room = slot - _BAR_GAP
    if needed > value_room + _FIT_SLACK:
        raise SpecError(
            f"width ({width}) is too narrow for whole values ({needed:.0f} px) in {count} "
            f"columns of {groups} groups, {max(value_room, 0):.0f} px each; "
            'use orientation="horizontal"'
        )
    gutter = _wide_gutter(ticks)
    column, slot = (width - gutter - 2) / count, slot_width(gutter)
    value_room = slot - _BAR_GAP
    thickness = max(int(value_room), 1)
    project = _axis_projector(domain, bottom, top)
    centres = [gutter + (index + 0.5) * column for index in range(count)]
    offsets = [(group - (groups - 1) / 2) * slot for group in range(groups)]

    # Values are outlined in the background's colour, to stay readable across a connector.
    outline = (
        f' paint-order="stroke" stroke="{_attr(theme.surface)}" stroke-width="3" '
        'stroke-linejoin="round"'
    )

    parts = _draw_legend(chips, colors, gutter, theme) if legend else []
    rule_x = gutter + (count - 1) * column
    rule_bottom = plot_bottom + _VERTICAL_LABEL_BAND - 4
    parts.append(_line(rule_x, chips.height, rule_x, rule_bottom, theme.rule))
    parts.append(_line(gutter, project(0.0), width - 2, project(0.0), theme.axis))
    parts += _left_axis(ticks, domain, project, gutter, theme)
    # Connectors cross the other groups' bars and values, so they go underneath.
    for group, row, following, at in _joints(layout, groups):
        y, offset = project(at), offsets[group]
        start = centres[row] + offset + thickness / 2
        end = centres[following] + offset - thickness / 2
        parts.append(_connector(start, y, end, y, colors[group], _CONNECTOR_OPACITY))
    named = [next(bar for bar in row.bars if bar is not None) for row in rows]
    labels = [row.label for row in rows]
    labels = _column_labels(named, centres, labels, column - _VALUE_GAP, width)
    values: list[_ColumnText] = []
    for row, centre, label, first in zip(rows, centres, labels, named, strict=True):
        for bar, offset, color in zip(row.bars, offsets, colors, strict=True):
            if bar is None:
                continue
            x = centre + offset
            parts.append(
                _column_bar(
                    bar, domain, project, x - thickness / 2, thickness, color, _opacity(bar)
                )
            )
            parts.append(_arrow(bar, domain, project, x, thickness, theme, vertical=True))
            if bar.interval is not None:
                parts.append(
                    _whisker(
                        bar.interval,
                        domain,
                        project,
                        x,
                        thickness,
                        theme,
                        vertical=True,
                        outline=True,
                    )
                )
            reach = _reach(bar)[1]
            above = _CLIP_MARGIN if reach > domain[1] else 0
            value_y = project(_clamp(reach, domain)) - above - 4
            text = _value_text(bar, fmt, level=False, room=value_room, font=_COLUMN_FONT)
            closing = bar.kind in _CLOSING_KINDS
            value = _column_value(x, value_y, text, _COLUMN_FONT, width, bold=closing)
            values.append(value)
            parts.append(
                _text(
                    value.x,
                    value_y,
                    text,
                    _value_color(bar, theme),
                    anchor="middle",
                    size=_COLUMN_FONT,
                    style=_weight(bar) + outline,
                )
            )
        label_color, style = _label_style(first, theme)
        parts.append(
            _text(centre, plot_bottom + 16, label, label_color, anchor="middle", style=style)
        )
    _check_values(values, _COLUMN_FONT, width)
    parts.append(_footnote(layout.ci_label, theme, width, height))
    rect = {
        "left": gutter,
        "right": width - 2.0,
        "top": float(chips.height),
        "bottom": float(plot_bottom),
    }
    return _Drawing(height, "".join(parts), rect, centres)


def render_waterfalls(
    layout: GroupedLayout,
    *,
    colors: Sequence[str],
    orientation: Orientation,
    fmt: Format,
    theme: Theme,
    width: int,
    height: int | None,
    tooltip: Tooltip | None = None,
    tooltip_values: Sequence[Sequence[TooltipValues]] = (),
    legend: bool = True,
) -> str:
    """Draw several positioned waterfalls on one axis as an ``<svg>``.

    Parameters
    ----------
    layout
        Rows and axis from `layout_waterfalls`.
    colors
        One colour per group, in the layout's order.
    orientation
        ``"horizontal"``: one row per step with a bar per group, values at the right.
        ``"vertical"``: one column per step with the groups side by side.
    fmt
        Formats values and tick labels.
    theme
        Supplies every colour but the groups'.
    width
        Root width in pixels.
    height
        Root height in pixels, or None to derive it from the rows and groups.
    tooltip
        Attach inspection that shows every group at the selected step.
    tooltip_values
        For each group, extra measures aligned to its own `Step` entries as given.
    legend
        Name every group above the plot.

    Returns
    -------
    str
        A complete ``<svg>`` element.

    Raises
    ------
    SpecError
        When `width` or `height` leaves no room for whole values, whole axis labels or
        the plot, or `tooltip_values` do not align with the steps.
    """
    _check_width(width)
    names = _period_texts(layout.names)
    draw = _grouped_rows if orientation == "horizontal" else _grouped_columns
    drawing = draw(layout, names, colors, fmt, theme, width, height, legend=legend)
    if tooltip is None:
        return _svg(width, drawing.height, drawing.body)
    traces = []
    for group, (name, color, values) in enumerate(
        zip(names, colors, tooltip_values or ((),) * len(names), strict=True)
    ):
        rows, bars = _own_bars(layout, group)
        with _naming(f"group {layout.names[group]!r}"):
            extras = _tooltip_extras(tooltip, values, size=_step_count(bars))
        points = _tooltip_points(
            bars,
            layout.domain,
            rows,
            drawing.centres,
            fmt if tooltip.fmt is None else tooltip.fmt,
            extras,
            vertical=orientation == "vertical",
        )
        traces.append({"label": name, "color": color, "points": points})
    return _inspection_svg(
        width,
        drawing.height,
        drawing.body,
        kind="sparkline",
        rect=drawing.rect,
        traces=traces,
        theme=theme,
        tooltip=replace(tooltip, x_label=""),
        axis="y" if orientation == "horizontal" else "x",
    )


def _grouped_layout(
    groups: Mapping[Any, Sequence[Step | Subtotal]],
    *,
    name: str,
    series_colors: Mapping[Any, str] | None,
    observed_total: Mapping[Any, float] | None,
    residual_label: str,
    total_label: str,
    orientation: Orientation,
    order: Literal["given", "magnitude"],
    max_steps: int | None,
    ci: float,
    ci_label: str | None,
    fmt: Format,
    domain: tuple[float, float] | None,
    height: int | None,
) -> GroupedLayout:
    """Validate the options that the plot and the card share, and lay out their groups."""
    with _naming(name):
        _check_frame(orientation, height)
        if not callable(fmt):
            raise SpecError(f"fmt must be callable, got {type(fmt).__name__}")
        if series_colors is not None and not isinstance(series_colors, Mapping):
            raise SpecError("series_colors must be a mapping of group name to color")
        if isinstance(observed_total, Mapping):
            for group, total in observed_total.items():
                if total is not None and not isinstance(total, Real):
                    raise SpecError(f"observed_total[{group!r}] must be a finite number")
    return layout_waterfalls(
        groups,
        name=name,
        fmt=fmt,
        observed_total=observed_total,
        residual_label=residual_label,
        total_label=total_label,
        order=order,
        max_steps=max_steps,
        ci=ci,
        ci_label=ci_label,
        domain=domain,
    )


def waterfall_multi(
    data: Mapping[Any, Sequence[Step | Subtotal]] | IntoDataFrame,
    *,
    label: str | None = None,
    value: str | None = None,
    series: str | None = None,
    interval: tuple[str, str] | None = None,
    samples: str | None = None,
    draw: str | tuple[str, ...] | None = None,
    subtotals: Mapping[str, str] | None = None,
    series_colors: Mapping[Any, str] | None = None,
    observed_total: Mapping[Any, float] | None = None,
    residual_label: str = "Unexplained",
    total_label: str = "Total change",
    orientation: Orientation = "horizontal",
    order: Literal["given", "magnitude"] = "given",
    max_steps: int | None = None,
    ci: float = 0.90,
    ci_label: str | None = None,
    fmt: Format = _DEFAULT_FORMAT,
    domain: tuple[float, float] | None = None,
    theme: Theme = DEFAULT,
    width: int = 560,
    height: int | None = None,
    tooltip: Tooltip | None = None,
) -> str:
    """Render several waterfalls on one axis, such as two periods, coloured by group.

    With a dataframe ``df`` that has one row per period and step::

        waterfall_multi(df, label="driver", value="change", series="period")

    or without one, from each group's steps::

        waterfall_multi({"Q1 to Q2": [Step("Traffic", 5.2)], "Q2 to Q3": [Step("Traffic", 2.0)]})

    Colour shows the group, not whether a change is good: an arrow in each step's bar and
    the sign of its value show the direction. A step whose interval includes 0 is fainter
    and marked ``ns``. A `Step`'s ``role`` does not colour its bar here.

    Every group needs the same steps, matched by label. Groups keep the order in which they
    first appear, and steps the first group's order.

    Parameters
    ----------
    data
        A long dataframe (pandas, polars or pyarrow) whose columns the next seven keywords
        name; or a mapping of group name to its `Step` entries, with optional `Subtotal`
        bars after the same steps in every group. At least two groups.
    label
        Dataframe column of step names; one row per group and step, or one per group, step
        and draw.
    value
        Dataframe column of changes.
    series
        Dataframe column of group names; required with a dataframe.
    interval
        Dataframe columns ``(lower, upper)``, with `value`.
    samples
        Dataframe column of joint draws, instead of `value`.
    draw
        Dataframe column, or tuple of columns, identifying each draw of `samples`; every
        step of a group needs the same ids.
    subtotals
        Subtotal label to the step it follows, in every group of a dataframe.
    series_colors
        Colours by group. A group left out takes the theme's series colour for its
        position, skipping reds and greens.
    observed_total
        Measured total change by group; a group left out has none. A gap from the sum of
        the group's steps that does not format to zero under `fmt` becomes a residual bar.
    residual_label
        Label of the residual row.
    total_label
        Label of the total row.
    orientation
        ``"horizontal"`` (a row per step) or ``"vertical"`` (a column per step).
    order
        ``"magnitude"`` sorts steps by their largest absolute change in any group.
    max_steps
        Keep this many steps, ranked by their largest absolute change in any group, and
        fold the rest of every group into one ``"N others"`` bar.
    ci
        Quantile range that whiskers show for `samples`.
    ci_label
        Name of the interval in the footnote; defaults to ``f"{ci:.0%} interval"`` for
        samples and ``"interval"`` for supplied intervals.
    fmt
        Formats values and tick labels; step values always carry an explicit sign.
    domain
        Axis ``(low, high)``, which must contain 0. Bars beyond it clip with a fade.
    theme
        Supplies the colours.
    width
        Root width in pixels.
    height
        Root height in pixels; derived from the number of steps and groups when None.
    tooltip
        Attach inspection (activate it with `coeftable.interactive_html`): a selected step
        shows every group's value, interval, share of the group's total and running total.
        Its `fields` name dataframe columns and need one row per group and step.

    Returns
    -------
    str
        A complete ``<svg>`` element.

    Raises
    ------
    SpecError
        On invalid entries or options, or when a group lacks a step that another has.
    ColumnNotFoundError
        When a named dataframe column is absent.
    """
    inputs = grouped_step_inputs(
        data,
        name="waterfall_multi",
        series=series,
        label=label,
        value=value,
        interval=interval,
        samples=samples,
        draw=draw,
        subtotals=subtotals,
        tooltip=tooltip,
    )
    layout = _grouped_layout(
        inputs.groups,
        name="waterfall_multi",
        series_colors=series_colors,
        observed_total=observed_total,
        residual_label=residual_label,
        total_label=total_label,
        orientation=orientation,
        order=order,
        max_steps=max_steps,
        ci=ci,
        ci_label=ci_label,
        fmt=fmt,
        domain=domain,
        height=height,
    )
    with _naming("waterfall_multi"):
        return render_waterfalls(
            layout,
            colors=group_colors(layout.names, series_colors, theme),
            orientation=orientation,
            fmt=fmt,
            theme=theme,
            width=width,
            height=height,
            tooltip=inputs.tooltip,
            tooltip_values=inputs.tooltip_values,
        )
