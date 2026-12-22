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

# Glyph widths as a fraction of font size: about the widest that the macOS system font,
# Arial and Helvetica draw at 9 to 12px, with the wide ones as in bold text. Lowercase
# letters left out here are as wide as the mean.
_GLYPH_WIDTHS = {
    char: width
    for chars, width in (
        ("\u2030", 1.4),
        ("%@W\u20a9", 1.04),
        ("Mm", 0.95),
        ("DGHNOQUw", 0.82),
        ("ABCEKPRSTVXYZ&", 0.75),
        ("$\u00a3\u20ac\u00a5\u20b9\u20bd", 0.72),
        ("023456789", 0.63),
        ("FJL", 0.6),
        ("acekosvxyz", 0.55),
        ('1-*"', 0.5),
        ("frt()[]{}", 0.4),
        ("Iijl .,:;!'|/\\\u00b7", 0.3),
    )
    for char in chars
}
# From this width on, a character is clearly wider than the mean.
_WIDE = 0.7

# Minimum horizontal gap (px) between adjacent labels of an axis. Non-zero to absorb
# `_CHAR_WIDTH_RATIO`'s approximation error, not because 0px would look fine.
_MIN_LABEL_GAP = 2.0

# Gap (px) between neighbouring entries of a legend.
_LEGEND_GAP = 14.0


def _glyph_width(char: str) -> float:
    """Return the width of `char` as a fraction of font size."""
    width = _GLYPH_WIDTHS.get(char)
    if width is not None:
        return width
    if unicodedata.east_asian_width(char) in "WF":
        return 1.45 if unicodedata.category(char) == "So" else 1.2  # an emoji, or a letter
    return 0.8 if char.isupper() else _CHAR_WIDTH_RATIO


def _letter_count(text: str) -> float:
    """Return how many letters of mean width take the room of `text`.

    That is its length, unless it has a wide character, such as % or M, that its narrow
    ones do not make up for.
    """
    widths = [_glyph_width(char) for char in text]
    if max(widths, default=0.0) < _WIDE:
        return len(text)
    # Rounded, so that a tie with the length is one.
    return max(len(text), round(sum(widths) / _CHAR_WIDTH_RATIO, 3))


def _text_width(text: str, font_size: float) -> float:
    """Return the estimated width of `text` in px."""
    return _letter_count(text) * font_size * _CHAR_WIDTH_RATIO


def _room_needed(text: str, font_size: float, spare: float) -> float:
    """Return the room `text` must have when a gap of `spare` px beside it may be used too.

    Only what its wide characters add may use the gap, so that they do not crowd out a
    label, or refuse a whole chart, whose text still fits. Between two labels that both use
    the gap, `spare` is half of it.
    """
    plain = len(text) * font_size * _CHAR_WIDTH_RATIO
    return max(plain, _text_width(text, font_size) - spare)


def _clip_label(text: str, max_width: float, font_size: float, *, spare: float = 0.0) -> str:
    """Truncate `text` with an ellipsis so that its estimated width fits `max_width` px.

    At least one character is kept. The room itself never widens to fit the label. A whole
    label may use a gap of `spare` px beside the room, as in `_room_needed`.
    """
    letter = font_size * _CHAR_WIDTH_RATIO
    room = max(max_width / letter, 1.0)
    if len(text) <= room and _letter_count(text) <= room + spare / letter:
        return text
    kept = text[: int(room) - 1]
    while kept and _letter_count(kept + "\u2026") > room:
        kept = kept[:-1]
    return kept + "\u2026" if kept else text[0]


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
