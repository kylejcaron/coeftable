"""Geometry that the SVG plots share: text widths, shortened text, projection, legend rows.

It imports nothing from the package, so any plot module can use it.
"""

from __future__ import annotations

import math
import unicodedata
from collections.abc import Callable, Iterable

# Mean glyph width as a fraction of font size, for the sans-serif stack these
# SVGs render in. Approximate by design: it only needs to be good enough to
# decide whether a label would overrun a boundary, never to lay text out.
_CHAR_WIDTH_RATIO = 0.6

# Glyph widths as a fraction of font size, as the macOS system font draws them at 9 to
# 11px. It is the widest font these SVGs usually render in.
_GLYPH_WIDTHS = {
    char: width
    for chars, width in (
        ("\u2030", 1.31),
        ("\u2014\u2190\u2192", 0.95),
        ("W", 0.98),
        ("%@\u20a9", 0.95),
        ("Mm", 0.89),
        ("OQw", 0.79),
        ("DGHNU", 0.755),
        ("C&", 0.725),
        ("\u2026", 0.85),
        ("ABKRVXYZ", 0.68),
        ("034689PST+$\u00a3\u20ac\u00a5\u20b9\u20bd<=>~#\u2212\u00d7", 0.645),
        ("25Ebdgpq", 0.62),
        ("7FLce", 0.58),
        ("Jakvyzsx", 0.55),
        ('1-*"', 0.49),
        ("frt()[]{}", 0.385),
        ("Iijl .,:;!'|/\\\u00b7", 0.3),
    )
    for char in chars
}
# How far characters reach above and below the baseline, as fractions of font size, where
# that is not as far as a digit or, for East Asian text, as most of its letters.
_GLYPH_REACH = {
    char: reach
    for chars, reach in (
        ("gjpqy()[]{}|/\\@_", (0.75, 0.21)),
        (",;", (0.73, 0.18)),
        ("\u00b5\u03bc\u00e7\u0440\u0443\u00a7", (0.75, 0.25)),
        ("\u00c0\u00c1\u00c2\u00c3\u00c4\u00c5\u00c8\u00c9\u00ca\u00cb", (0.96, 0.02)),
        ("\u00cd\u00d1\u00d3\u00d6\u00da\u00dc", (0.96, 0.02)),
        ("Q", (0.73, 0.1)),
        ("$\u5186\u4e07\u5143\u6708\u65e5", (0.79, 0.1)),
    )
    for char in chars
}
# From this width on, a character is clearly wider than the mean.
_WIDE = 0.66
# How much wider glyphs of weight 600 and 700 are.
_SEMIBOLD = 0.02
_BOLD = 0.04

# A cut or an overlap of up to this many px hardly shows, so it is no reason to drop or
# shorten a label, or to refuse a chart.
_SLIGHT = 1.0

# Minimum horizontal gap (px) between adjacent labels of an axis. Non-zero to absorb
# `_CHAR_WIDTH_RATIO`'s approximation error, not because 0px would look fine.
_MIN_LABEL_GAP = 2.0

# Gap (px) between neighbouring entries of a legend, and how much of it wide characters may
# use.
_LEGEND_GAP = 14.0
_LEGEND_SPARE = 10.0


def _glyph_width(char: str) -> float:
    """Return the width of `char` as a fraction of font size."""
    width = _GLYPH_WIDTHS.get(char)
    if width is not None:
        return width
    if "\uac00" <= char <= "\ud7a3":  # a Hangul syllable
        return 0.87
    if unicodedata.east_asian_width(char) in "WF":
        return 1.45 if unicodedata.category(char) == "So" else 1.02  # an emoji, or a letter
    return 0.8 if char.isupper() else _CHAR_WIDTH_RATIO


def _mean_width(text: str, font_size: float) -> float:
    """Return the width of `text` in px at the mean width per character."""
    return len(text) * font_size * _CHAR_WIDTH_RATIO


def _drawn_width(text: str, font_size: float, *, bold: float = 0.0) -> float:
    """Return the width of `text` in px, summed over its characters.

    `bold` is what the font's weight adds to each: `_SEMIBOLD`, `_BOLD` or nothing.
    """
    return font_size * (sum(map(_glyph_width, text)) + bold * len(text))


def _extra_width(text: str, font_size: float, *, bold: float = 0.0) -> float:
    """Return the px that wide characters, such as % or M, add to the mean width of `text`.

    Zero without such characters, or when narrow ones make up for them. The ellipsis of a
    shortened label is not such a character by itself.
    """
    if all(char == "\u2026" or _glyph_width(char) < _WIDE for char in text):
        return 0.0
    return max(_drawn_width(text, font_size, bold=bold) - _mean_width(text, font_size), 0.0)


def _text_width(text: str, font_size: float, *, gap: float = 0.0, bold: float = 0.0) -> float:
    """Return the estimated width of `text` in px: a mean width per character, or more.

    What wide characters add may use a `gap` of so many px beside the text, so only the rest
    of it counts. A layout that would lose something, such as a label, for want of room
    passes the gap that the text can run into before it is cut or meets its neighbour.
    """
    extra = max(_extra_width(text, font_size, bold=bold) - gap, 0.0)
    return _mean_width(text, font_size) + extra


def _glyph_reach(char: str) -> tuple[float, float]:
    """Return how far `char` reaches above and below its baseline, over font size."""
    wide = unicodedata.east_asian_width(char) in "WF"
    return _GLYPH_REACH.get(char, (0.83, 0.1) if wide else (0.73, 0.02))


def _keep_inside(y: float, text: str, font_size: float, *, top: float, bottom: float) -> float:
    """Return the baseline nearest to `y` at which no letter of `text` is cut at an edge.

    It depends on the letters, so that text which is whole already does not move.
    """
    reaches = [_glyph_reach(char) for char in text]
    rise = max((up for up, _ in reaches), default=0.0)
    fall = max((down for _, down in reaches), default=0.0)
    return max(top + rise * font_size, min(y, bottom - fall * font_size))


def _cut(text: str, letters: int) -> str:
    """Return `text` in at most so many letters, the last an ellipsis when it is cut."""
    if len(text) <= letters:
        return text
    return text[: letters - 1] + "\u2026" if letters > 1 else text[0]


def _clip_label(
    text: str, max_width: float, font_size: float, *, gap: float = 0.0, bold: float = 0.0
) -> str:
    """Truncate `text` with an ellipsis so that its estimated width fits `max_width` px.

    At least one character is kept. Wide characters may use a `gap` beside the room, as in
    `_text_width`. The room itself never widens to fit the label.
    """
    letters = min(max(int(max_width / _mean_width("x", font_size)), 1), max(len(text), 1))
    while letters > 1:
        shown = _cut(text, letters)
        extra = _extra_width(shown, font_size, bold=bold)
        if not extra or _mean_width(shown, font_size) + extra <= max_width + gap + _SLIGHT:
            break
        letters -= 1
    return _cut(text, letters)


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
    entries: Iterable[tuple[float, float, int]], *, left: float, right: float
) -> list[tuple[int, float]]:
    """Return the row and x of each legend entry.

    Each has a width, the distance to the entry after it and a number of lines. Entries run
    from `left`, and one that would pass `right` starts a new row. An entry of several lines
    must be wider than a row, so that it has its rows to itself.
    """
    places: list[tuple[int, float]] = []
    row, x, tall = 0, left, 1
    for width, step, lines in entries:
        if x > left and x + width > right:
            row, x = row + tall, left
        places.append((row, x))
        x += step
        tall = lines
    return places
