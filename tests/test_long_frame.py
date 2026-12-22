"""Waterfalls drawn directly from long dataframes match the ones built by hand."""

from dataclasses import replace
from decimal import Decimal
from typing import Any

import pandas as pd
import polars as pl
import pyarrow as pa
import pytest

from coeftable.cards import Waterfall
from coeftable.errors import ColumnNotFoundError, SpecError
from coeftable.plots import Step, Subtotal, Tooltip, TooltipField, TooltipValues, waterfall

ROWS: dict[str, list[Any]] = {
    "driver": ["Traffic", "Conversion rate", "Avg order value"],
    "pp": [5.2, 4.1, -1.6],
    "lo": [3.9, 2.0, -3.4],
    "hi": [6.8, 5.5, 0.3],
    "own": [8.1, 3.9, -1.4],
}
STEPS = [Step(k, v) for k, v in zip(ROWS["driver"], ROWS["pp"], strict=True)]
DRAWS = {"Traffic": [4.8, 5.5, 5.1, 6.0], "Conversion rate": [4.4, 3.6, 4.0, 4.9]}
DRAW_IDS = [(0, 0), (0, 1), (1, 0), (1, 1)]
OWN = Tooltip(fields=[TooltipField("own", label="Own change")])


def _draw_rows() -> list[dict[str, Any]]:
    """Return one row per step and draw, each draw identified by its chain and number."""
    return [
        {"driver": driver, "chain": chain, "draw": draw, "id": 2 * chain + draw, "value": value}
        for driver, values in DRAWS.items()
        for (chain, draw), value in zip(DRAW_IDS, values, strict=True)
    ]


def _rows(**columns: list[Any]) -> pl.DataFrame:
    """Return the step rows with some columns replaced."""
    return pl.DataFrame(ROWS | columns)


def _unchecked(value: Any) -> Any:
    """Pass an argument that a type checker would reject."""
    return value


@pytest.mark.parametrize(
    "frame", [pl.DataFrame, pd.DataFrame, pa.table], ids=["polars", "pandas", "pyarrow"]
)
def test_frame_matches_steps(frame):
    assert waterfall(frame(ROWS), label="driver", value="pp") == waterfall(STEPS)


def test_interval_columns():
    frame = _rows(lo=[3.9, None, -3.4], hi=[6.8, None, 0.3])
    by_hand = [
        Step("Traffic", 5.2, interval=(3.9, 6.8)),
        Step("Conversion rate", 4.1),
        Step("Avg order value", -1.6, interval=(-3.4, 0.3)),
    ]
    drawn = waterfall(frame, label="driver", value="pp", interval=("lo", "hi"))
    assert drawn == waterfall(by_hand)


def test_draws_align_by_id():
    rows = _draw_rows()
    traffic, conversion = rows[:4][::-1], [*rows[5:], rows[4]]
    drawn = waterfall(
        pl.DataFrame(traffic + conversion),
        label="driver",
        samples="value",
        draw=("chain", "draw"),
    )
    assert drawn == waterfall([Step(k, samples=v) for k, v in DRAWS.items()])
    in_row_order = [
        Step("Traffic", samples=[row["value"] for row in traffic]),
        Step("Conversion rate", samples=[row["value"] for row in conversion]),
    ]
    assert drawn != waterfall(in_row_order)


def test_subtotals_and_tooltip_fields_follow_their_steps():
    note = TooltipValues("Note", ["a", "b", "c"])
    extras = [TooltipValues("Own change", ROWS["own"]), note]
    with_subtotal = waterfall(
        pl.DataFrame(ROWS),
        label="driver",
        value="pp",
        subtotals={"Funnel": "Conversion rate"},
        tooltip=OWN,
        tooltip_values=[note],
    )
    entries = [*STEPS[:2], Subtotal("Funnel"), STEPS[2]]
    assert with_subtotal == waterfall(entries, tooltip=Tooltip(), tooltip_values=extras)

    # Smallest step first, so sorting has to move the field values too.
    ordered = waterfall(
        pl.DataFrame(ROWS).reverse(), label="driver", value="pp", order="magnitude", tooltip=OWN
    )
    assert ordered == waterfall(
        STEPS[::-1],
        order="magnitude",
        tooltip=Tooltip(),
        tooltip_values=[TooltipValues("Own change", ROWS["own"][::-1])],
    )


def test_region_from_frame_equals_region_from_steps():
    tooltip = Tooltip(fields=[TooltipField("own")])
    region = Waterfall(
        pl.DataFrame(ROWS),
        label="driver",
        value="pp",
        subtotals={"Funnel": "Conversion rate"},
        tooltip=tooltip,
    )
    hand = Waterfall(
        [*STEPS[:2], Subtotal("Funnel"), STEPS[2]],
        tooltip=Tooltip(),
        tooltip_values=[TooltipValues("own", ROWS["own"])],
    )
    assert region == hand
    assert replace(region, height=200) == replace(hand, height=200)
    copy = replace(
        region,
        data=pl.DataFrame(ROWS).reverse(),
        label="driver",
        value="pp",
        tooltip=tooltip,
        tooltip_values=(),
    )
    own = TooltipValues("own", ROWS["own"][::-1])
    assert copy == Waterfall(STEPS[::-1], tooltip=Tooltip(), tooltip_values=[own])


def test_decimal_values_and_number_labels():
    frame = pl.DataFrame(
        {"segment": [1, 2, 3], "pp": [Decimal("5.2"), Decimal("4.1"), Decimal("-1.6")]}
    )
    by_hand = [Step("1", 5.2), Step("2", 4.1), Step("3", -1.6)]
    assert waterfall(frame, label="segment", value="pp") == waterfall(by_hand)


@pytest.mark.parametrize("surface", [waterfall, Waterfall])
@pytest.mark.parametrize(
    ("frame", "value", "match"),
    [
        (pl.DataFrame(ROWS), "nope", r"'nope'.*Available columns"),
        (pd.DataFrame(ROWS).set_index("driver"), "pp", r"'driver'.*reset_index"),
    ],
    ids=["absent", "index-level"],
)
def test_absent_column_refused(surface, frame, value, match):
    with pytest.raises(ColumnNotFoundError, match=match):
        surface(frame, label="driver", value=value)


BY_VALUE = {"label": "driver", "value": "pp"}
BY_DRAW = {"label": "driver", "samples": "value", "draw": "id"}


@pytest.mark.parametrize("surface", [waterfall, Waterfall])
@pytest.mark.parametrize(
    ("data", "keywords", "match"),
    [
        (STEPS, {"label": "driver"}, r"label.*dataframe"),
        (STEPS, {"subtotals": {"Funnel": "Traffic"}}, r"subtotals.*dataframe"),
        (_rows(), {"value": "pp"}, r"label"),
        (_rows(), {"label": "driver"}, r"value or samples"),
        (_rows(), BY_VALUE | {"samples": "pp", "draw": "own"}, r"value or samples"),
        (_rows(), {"label": "driver", "samples": "pp"}, r"draw"),
        (_rows(), BY_VALUE | {"draw": "own"}, r"draw.*samples"),
        (_rows(), BY_DRAW | {"interval": ("lo", "hi")}, r"interval"),
        (_rows(), BY_VALUE | {"interval": "lo"}, r"interval.*two columns"),
        (
            _rows(lo=[None, 2.0, -3.4]),
            BY_VALUE | {"interval": ("lo", "hi")},
            r"Traffic.*interval",
        ),
        (
            _rows(driver=["Traffic", "Conversion rate", "Traffic"]),
            BY_VALUE,
            r"Traffic.*more than once.*aggregate",
        ),
        (
            pl.DataFrame([*_draw_rows(), _draw_rows()[0]]),
            BY_DRAW,
            r"Traffic.*draw.*more than once",
        ),
        (
            pl.DataFrame([*_draw_rows()[:6], _draw_rows()[7]]),
            BY_DRAW,
            r"Conversion rate.*missing draw 2 \(1 of 4\)",
        ),
        (pl.DataFrame(_draw_rows()[1:]), BY_DRAW, r"Traffic.*missing draw 0 \(1 of 4\)"),
        (_rows(driver=["Traffic", None, "Avg order value"]), BY_VALUE, r"label.*missing"),
        (
            pd.DataFrame(ROWS | {"driver": [pd.Timestamp("2026-01-01"), pd.NaT, pd.NaT]}),
            BY_VALUE,
            r"label.*missing",
        ),
        (_rows(pp=[None, 4.1, -1.6]), BY_VALUE, r"Traffic.*missing"),
        (
            pl.DataFrame([_draw_rows()[0] | {"id": None}, *_draw_rows()[1:]]),
            BY_DRAW,
            r"Traffic.*missing.*'id'",
        ),
        (
            pa.table(ROWS | {"driver": pa.array([1.0, float("nan"), 3.0]).dictionary_encode()}),
            BY_VALUE,
            r"label.*missing",
        ),
        (
            pd.DataFrame(
                ROWS
                | {
                    "driver": pd.arrays.ArrowExtensionArray(
                        pa.chunked_array([["a", None, "c"]]).dictionary_encode("encode")
                    )
                }
            ),
            BY_VALUE,
            r"label.*missing",
        ),
        (
            pa.table(
                {
                    "driver": ["Traffic", "Traffic"],
                    "id": pa.array(["a", None]).dictionary_encode("encode"),
                    "value": [4.8, 5.5],
                }
            ),
            BY_DRAW,
            r"Traffic.*missing.*'id'",
        ),
        (_rows(), BY_VALUE | {"value": "driver"}, r"'driver'.*numeric"),
        (_rows(pp=[True, False, True]), BY_VALUE, r"'pp'.*numeric"),
        (_rows(), BY_VALUE | {"interval": ("hi", "lo")}, r"Traffic.*interval.*'hi', 'lo'"),
        (_rows(), BY_VALUE | {"subtotals": {"S": "nope"}}, r"nope"),
        (pl.DataFrame(_draw_rows()), BY_DRAW | {"tooltip": OWN}, r"fields.*value"),
        (_unchecked(pl.LazyFrame(ROWS)), BY_VALUE, r"collect"),
        (_rows().clear(), BY_VALUE, r"no rows"),
    ],
    ids=[
        "list-label",
        "list-subtotals",
        "no-label",
        "no-value-or-samples",
        "value-and-samples",
        "samples-without-draw",
        "draw-without-samples",
        "interval-with-samples",
        "interval-one-column",
        "interval-one-end",
        "repeated-label",
        "repeated-draw",
        "missing-draw",
        "draw-only-in-second-step",
        "null-label",
        "nat-label",
        "null-value",
        "null-draw-id",
        "encoded-nan-label",
        "arrow-pandas-null-label",
        "encoded-null-draw-id",
        "text-value",
        "boolean-value",
        "interval-swapped",
        "unknown-subtotal-step",
        "fields-with-samples",
        "lazy",
        "empty",
    ],
)
def test_steps_refused(surface, data, keywords, match):
    with pytest.raises(SpecError, match=match) as error:
        surface(data, **keywords)
    assert str(error.value).startswith(surface.__name__)
