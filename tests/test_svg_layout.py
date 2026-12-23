"""Estimated text widths, shortening and legend rows, which every SVG plot shares."""

import pytest

from coeftable._svg_layout import _clip_label, _legend_places, _text_width


@pytest.mark.parametrize(
    "text",
    ["2024", "-80", "$800", "$1,000", "1,234,567", "Conversion rate", "Traffic", "-12.5%", "Jul"],
)
def test_labels_without_wide_characters_or_with_as_many_narrow_ones_have_the_mean_width(text):
    assert _text_width(text, 9.0) == len(text) * 9.0 * 0.6


@pytest.mark.parametrize(
    ("text", "measured"),
    [
        # Widths at 9px in the macOS system font, the widest of the fonts the plots use.
        ("80%", 20.2),
        ("100%", 24.5),
        ("\u20a9800", 25.8),
        ("NORTH", 32.8),
        ("WAU", 21.9),
        ("WWMM", 33.8),
        ("Mm@W", 33.3),
        ("\u6e2c\u8a66\u5024", 27.6),
    ],
)
def test_wide_characters_are_counted_at_their_measured_width(text, measured):
    assert _text_width(text, 9.0) == pytest.approx(measured, abs=0.6)


@pytest.mark.parametrize(
    ("text", "room", "gap", "shown"),
    [
        ("Conversion", 54.0, 0, "Conversion"),
        ("Conversion", 53.0, 0, "Conversi\u2026"),
        ("100%", 24.0, 0, "100%"),
        ("100%", 22.0, 0, "10\u2026"),
        ("WWWWWWWW", 41.0, 0, "WWW\u2026"),
        ("\u6e2c\u8a66\u6e2c\u8a66\u6e2c", 40.0, 0, "\u6e2c\u8a66\u6e2c\u2026"),
        ("Conversion", 6.0, 0, "C"),
        ("\u6e2c\u8a66", 6.0, 0, "\u6e2c"),
        ("", 6.0, 0, ""),
        # Only what wide characters add may use a gap beside the room.
        ("300 WAU", 38.0, 0, "300 W\u2026"),
        ("300 WAU", 38.0, 4, "300 WAU"),
        ("12345678", 38.0, 4, "123456\u2026"),
        # Hangul is narrower than other East Asian letters: this is 41.6px wide.
        ("\ud55c\uad6d\uc5b4 \uc774\ub984", 42.0, 0, "\ud55c\uad6d\uc5b4 \uc774\ub984"),
        # A shortened label without wide characters is not cut further for its ellipsis.
        ("88888888", 38.0, 0, "888888\u2026"),
    ],
)
def test_a_label_is_shortened_only_when_it_does_not_fit_its_room(text, room, gap, shown):
    assert _clip_label(text, room, 9.0, gap=gap) == shown


@pytest.mark.parametrize(
    ("entries", "places"),
    [
        ([(40, 54, 1), (43, 57, 1)], [(0, 3), (0, 57)]),
        ([(40, 54, 1), (44, 58, 1), (10, 24, 1)], [(0, 3), (1, 3), (1, 61)]),
        # An entry wider than a row has its lines to itself.
        ([(40, 54, 1), (200, 214, 3), (10, 24, 1)], [(0, 3), (1, 3), (4, 3)]),
    ],
    ids=["one-row", "new-row", "several-lines"],
)
def test_legend_entries_start_a_new_row_where_one_would_pass_the_right_edge(entries, places):
    assert _legend_places(entries, left=3, right=100) == places
