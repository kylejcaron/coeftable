"""Read and check the columns of a dataframe."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from datetime import datetime, time
from decimal import Decimal
from numbers import Real
from typing import Any, cast

import narwhals as nw

from coeftable.errors import SpecError, missing_columns
from coeftable.format import coerce_numeric, is_missing


def as_frame(data: object, *, name: str) -> nw.DataFrame[Any] | None:
    """Return `data` as a narwhals dataframe, or None when it is not a dataframe.

    A lazy or empty dataframe is refused.
    """
    frame = nw.from_native(cast(Any, data), pass_through=True)
    if isinstance(frame, nw.LazyFrame):
        raise SpecError(f"{name}: data is a lazy dataframe; call `.collect()` first")
    if not isinstance(frame, nw.DataFrame):
        return None
    if frame.is_empty():
        raise SpecError(f"{name}: the dataframe has no rows")
    return frame


def _require_columns(frame: nw.DataFrame[Any], names: Iterable[str], *, name: str) -> None:
    """Refuse names that are not columns of `frame`."""
    available = frame.columns
    missing = [column for column in dict.fromkeys(names) if column not in available]
    if missing:
        index = nw.maybe_get_index(frame)
        raise missing_columns(
            missing,
            available,
            index_names=() if index is None else tuple(index.names),
            name=name,
        )


def _first_missing(column: nw.Series[Any]) -> int | None:
    """Return the first row where a key column is null or NaN, or None.

    The values are checked as well as the null mask, which leaves out NaN and any null
    held in the categories of a dictionary-encoded column.
    """
    if column.dtype == nw.Categorical:
        # Decoded, so each library marks its own nulls (pandas hands back pd.NA here).
        column = nw.new_series(column.name, column.to_list(), backend=column.implementation)
    cells = zip(column.is_null().to_list(), column.to_list(), strict=True)
    return next((row for row, (null, key) in enumerate(cells) if null or is_missing(key)), None)


def _numbers(frame: nw.DataFrame[Any], column: str, *, name: str) -> list[float | None]:
    """Read a column as floats, with None for each missing value; refuse true/false."""
    values = frame.get_column(column).to_list()
    if any(isinstance(value, bool) for value in values):
        raise SpecError(f"{name}: column {column!r} must be numeric; found true/false values")
    try:
        return coerce_numeric(values, subject=f"column {column!r}")
    except TypeError as error:
        raise SpecError(f"{name}: {error}") from error


def _is_number(value: object) -> bool:
    return isinstance(value, (Real, Decimal)) and not isinstance(value, bool)


def _period_texts(periods: Sequence[Any]) -> list[str]:
    """Name each period by its own text, without a time or decimal that says nothing."""
    if all(isinstance(period, datetime) and period.time() == time.min for period in periods):
        return [period.date().isoformat() for period in periods]
    return [
        str(int(period)) if _is_number(period) and period // 1 == period else str(period)
        for period in periods
    ]
