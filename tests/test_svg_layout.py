"""Estimated text widths, shortening and legend rows, which every SVG plot shares."""

import pytest

from coeftable._svg_layout import _clip_label, _legend_places, _text_width


@pytest.mark.parametrize(
    "text",
    ["2024", "-80", "$1,000", "1,234,567", "Conversion rate", "Traffic", "-12.5%", "Jul", "FL"],
)
def test_labels_whose_narrow_letters_make_up_for_wide_ones_keep_the_plain_width(text):
    assert _text_width(text, 9.0) == len(text) * 9.0 * 0.6


@pytest.mark.parametrize(
    ("text", "measured"),
    [
        # Widths at 9px in the macOS system font, the widest of the fonts the plots use.
        ("80%", 20.2),
        ("100%", 24.5),
        ("$800", 23.5),
        ("₩800", 25.8),
        ("NORTH", 32.9),
        ("WAU", 21.9),
        ("WWMM", 33.8),
        ("Mm@W", 33.3),
        ("測試値", 27.6),
        ("🚀🚀", 26.0),
    ],
)
def test_wide_characters_are_counted_at_their_measured_width(text, measured):
    assert measured - 0.1 <= _text_width(text, 9.0) <= 1.25 * measured


@pytest.mark.parametrize(
    ("text", "room", "shown"),
    [
        ("Conversion", 54.0, "Conversion"),
        ("Conversion", 53.0, "Conversi…"),
        ("100%", 26.0, "100%"),
        ("100%", 22.0, "100…"),
        ("WWWWWWWW", 40.0, "WWW…"),
        ("測試測試測", 40.0, "測試測…"),
        ("Conversion", 6.0, "C"),
        ("測試", 6.0, "測"),
    ],
)
def test_a_label_is_shortened_only_when_it_is_wider_than_its_room(text, room, shown):
    assert _clip_label(text, room, 9.0) == shown


def test_only_the_width_that_wide_characters_add_may_use_a_gap():
    assert _clip_label("100 WAU", 40.0, 9.0) == "100 W…"
    assert _clip_label("100 WAU", 40.0, 9.0, spare=4) == "100 WAU"
    assert _clip_label("12345678", 40.0, 9.0, spare=4) == "123456…"


@pytest.mark.parametrize(
    ("entries", "places"),
    [
        ([(40, 1), (43, 1)], [(0, 3), (0, 57)]),
        ([(40, 1), (44, 1), (10, 1)], [(0, 3), (1, 3), (1, 61)]),
        # An entry wider than a row has its lines to itself.
        ([(40, 1), (200, 3), (10, 1)], [(0, 3), (1, 3), (4, 3)]),
    ],
    ids=["one-row", "new-row", "several-lines"],
)
def test_legend_entries_start_a_new_row_where_one_would_pass_the_right_edge(entries, places):
    assert _legend_places(entries, left=3, right=100) == places
