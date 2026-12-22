import numpy as np
import pandas as pd
import pytest

from coeftable.cards import Trend
from coeftable.errors import SpecError
from coeftable.plots import forest_bar, sparkline_bar
from coeftable.theme import DEFAULT
from coeftable.tooltips import Tooltip, TooltipValues, format_tooltip_values


def test_missing_extras_bypass_formatter_and_preserve_field_order():
    def integer(value):
        return f"{int(value):,}"

    fields = [
        TooltipValues(
            "Count", [1000, None, float("nan"), pd.NA, pd.NaT, np.float32("nan")], fmt=integer
        ),
        TooltipValues("Note", ["a", "b", "c", "<NA>", "NaT", "nan"]),
    ]
    assert format_tooltip_values(fields, size=6, context="row A") == (
        ("Count", ("1,000", "—", "—", "—", "—", "—")),
        ("Note", ("a", "b", "c", "<NA>", "NaT", "nan")),
    )


def test_values_by_name_are_a_snapshot():
    owners = {"aov": "Ana"}
    extra = TooltipValues("Owner", owners)
    owners["aov"] = "Ben"
    assert extra == TooltipValues("Owner", {"aov": "Ana"})
    assert extra != TooltipValues("Owner", owners)


@pytest.mark.parametrize(
    "draw",
    [
        lambda **extras: sparkline_bar(
            [0],
            [1],
            [None],
            [None],
            x_domain=(0, 1),
            domain=(0, 2),
            ref=None,
            color="#123456",
            fmt=str,
            **extras,
        ),
        lambda **extras: forest_bar(
            1, 0, 2, domain=(0, 2), ref=0, color="#123456", theme=DEFAULT, **extras
        ),
        lambda **extras: Trend(x=[0], y=[1], x_domain=(0, 1), domain=(0, 2), **extras),
    ],
    ids=["sparkline", "forest", "region"],
)
def test_values_by_name_refused_outside_waterfalls(draw):
    # One name for one observation, so the count alone looks right.
    with pytest.raises(SpecError, match=r"'Owner'.*sequence"):
        draw(tooltip=Tooltip(), tooltip_values=[TooltipValues("Owner", {"aov": "Ana"})])


def test_extra_length_mismatch_raises_spec_error():
    with pytest.raises(SpecError):
        format_tooltip_values([TooltipValues("Count", [1])], size=2, context="row A")


def test_nonstring_formatter_result_raises_spec_error():
    with pytest.raises(SpecError):
        format_tooltip_values(
            [TooltipValues("Count", [1], fmt=lambda value: value)], size=1, context="row A"
        )


def test_formatter_failure_preserves_original_cause():
    def broken(value):
        raise ValueError(value)

    with pytest.raises(SpecError) as error:
        format_tooltip_values([TooltipValues("Count", [1], fmt=broken)], size=1, context="row A")
    assert isinstance(error.value.__cause__, ValueError)


def test_large_integer_extra_is_formatted_without_float_conversion():
    assert format_tooltip_values([TooltipValues("Count", [10**400])], size=1, context="row A") == (
        ("Count", ("1" + "0" * 400,)),
    )
