"""Geometry that the SVG plots share: text widths, shortened text, projection, legend rows.

It imports nothing from the package, so any plot module can use it.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable

# Mean glyph width as a fraction of font size, for the sans-serif stack these
# SVGs render in. Approximate by design: it only needs to be good enough to
# decide whether a label would overrun a boundary, never to lay text out.
_CHAR_WIDTH_RATIO = 0.6

# Minimum horizontal gap (px) between adjacent labels of an axis. Non-zero to absorb
# `_CHAR_WIDTH_RATIO`'s approximation error, not because 0px would look fine.
_MIN_LABEL_GAP = 2.0

# Gap (px) between neighbouring entries of a legend.
_LEGEND_GAP = 14.0


def _text_width(text: str, font_size: float) -> float:
    """Return the estimated width of `text` in px."""
    return len(text) * font_size * _CHAR_WIDTH_RATIO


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


def _projector(
    domain: tuple[float, float], width: float, inset: float
) -> Callable[[float], float]:
    """Map `domain` to the pixels from `inset` to `width - inset`."""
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


def _axis_projector(
    domain: tuple[float, float], near: float, far: float
) -> Callable[[float], float]:
    """Map the domain's low bound to pixel `near` and its high bound to `far`.

    For a waterfall's value axis, which runs along x or up y and is never empty.
    """
    low, high = domain
    scale = (far - near) / (high - low)
    return lambda value: near + (value - low) * scale


def _legend_places(
    entries: Iterable[tuple[float, int]], *, left: float, right: float
) -> list[tuple[int, float]]:
    """Return the row and x of each legend entry, given its width and its number of lines.

    Entries run from `left`, and one that would pass `right` starts a new row. An entry of
    several lines must be wider than a row, so that it has its rows to itself.
    """
    places: list[tuple[int, float]] = []
    row, x, tall = 0, left, 1
    for width, lines in entries:
        if x > left and x + width > right:
            row, x = row + tall, left
        places.append((row, x))
        x += width + _LEGEND_GAP
        tall = lines
    return places
