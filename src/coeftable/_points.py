"""Read the points given to a trend or sparkline, place them, and fit its ranges."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import replace
from datetime import date, datetime
from decimal import Decimal
from itertools import chain, pairwise
from math import isfinite
from typing import Any, Literal, NamedTuple, cast

import narwhals as nw

from coeftable._axis import _epoch_seconds
from coeftable._columns import (
    _first_missing,
    _is_number,
    _numbers,
    _period_texts,
    _require_columns,
    as_frame,
)
from coeftable._ranges import _bucket_domain, _finite, series_order, x_range
from coeftable.annotations import ResolvedAnnotation, ResolvedRule, domain_values
from coeftable.errors import SpecError
from coeftable.format import is_missing
from coeftable.tooltips import Tooltip, TooltipValues, _field_values

type _Kind = Literal["number", "date", "naive", "aware"]


class PlacedX(NamedTuple):
    """The x values of one plot as numbers.

    Parameters
    ----------
    xs
        One sequence of positions per line; None is a gap.
    x_domain
        The given x range, or None when it is to be worked out.
    annotations
        The given markers, with x-axis positions as numbers.
    temporal
        True when the positions are seconds since 1970 (UTC).
    """

    xs: list[Sequence[float | None]]
    x_domain: tuple[float, float] | None
    annotations: tuple[ResolvedAnnotation, ...]
    temporal: bool


class Line(NamedTuple):
    """The points of one line, read from a dataframe.

    Parameters
    ----------
    key
        The line's series value, or None for a single line.
    x
        Ascending x values: floats, or dates as the dataframe gave them.
    y
        The y values; None is a gap.
    lower, upper
        The interval bounds, or None when the caller named no columns for them.
    tooltip_values
        The values of the tooltip's fields.
    """

    key: Any
    x: list[Any]
    y: list[float | None]
    lower: list[float | None] | None
    upper: list[float | None] | None
    tooltip_values: tuple[TooltipValues, ...]


class LineInputs(NamedTuple):
    """A plot's lines with every dataframe column already read.

    Parameters
    ----------
    lines
        One line per series value, in the order of `series_order`.
    tooltip
        The caller's tooltip, without its fields.
    """

    lines: list[Line]
    tooltip: Tooltip | None


def _is_numpy_time(kind: type) -> bool:
    """Return True for numpy's datetime64, by name because numpy may not be installed."""
    return kind.__name__ == "datetime64"


def _from_numpy(value: Any) -> Any:
    """Return a numpy datetime64 as a datetime or date, or None for its NaT."""
    return value.astype("datetime64[us]").item() if _is_numpy_time(type(value)) else value


def is_missing_x(value: object) -> bool:
    """Return True for None, NaN and the missing values of numpy arrays and pandas columns."""
    value = _from_numpy(value)
    return is_missing(value) or type(value).__name__ in ("NaTType", "NAType")


def is_date(value: object) -> bool:
    """Return True for a date, a datetime or a numpy datetime64 that is not missing."""
    # pandas NaT is a datetime, but holds no date.
    return isinstance(_from_numpy(value), date) and not is_missing_x(value)


def _is_plain(kind: type) -> bool:
    """Return True for None and number types, which are positions already."""
    # numpy gives datetime64 a `__float__`, but it is not a number of seconds.
    return kind is type(None) or (hasattr(kind, "__float__") and not _is_numpy_time(kind))


def _marker_positions(
    annotations: Sequence[ResolvedAnnotation],
) -> Iterator[tuple[str, str, Any]]:
    """Yield the axis, name and value of each marker position."""
    for index, mark in enumerate(annotations):
        if isinstance(mark, ResolvedRule):
            yield mark.axis, f"annotations[{index}].at", mark.at
        else:
            yield mark.axis, f"annotations[{index}].start", mark.start
            yield mark.axis, f"annotations[{index}].end", mark.end


def _date_refused(label: str, *, axis: str, name: str) -> SpecError:
    return SpecError(f"{name}: {label} is a date, but the {axis}-axis takes numbers")


def as_float(value: Any) -> Any:
    """Return a `Decimal` as a float, and anything else as it came."""
    return float(value) if isinstance(value, Decimal) else value


def as_float_range(values: Iterable[Any]) -> tuple[Any, ...]:
    """Return the ends of a range as a tuple, with each `Decimal` as a float."""
    return tuple(map(as_float, values))


def refuse_date_marks(annotations: Sequence[ResolvedAnnotation], *, name: str) -> None:
    """Refuse markers at dates on a plot whose axes take numbers.

    numpy times are left alone: a forest whose own range is numpy times can draw them.

    Parameters
    ----------
    annotations
        The plot's markers.
    name
        The surface to name in errors.

    Raises
    ------
    SpecError
        When any marker position is a `date` or `datetime`.
    """
    for axis, label, value in _marker_positions(annotations):
        if isinstance(value, date):
            raise _date_refused(label, axis=axis, name=name)


def _refuse_y_date(value: object, label: str, *, name: str) -> None:
    """Refuse a date or numpy time on the y-axis of a sparkline."""
    if isinstance(value, date) or _is_numpy_time(type(value)):
        raise _date_refused(label, axis="y", name=name)


def refuse_date_range(domain: tuple[float, float] | None, ref: float | None, *, name: str) -> None:
    """Refuse a date in the y range `domain` or the reference value `ref`.

    Parameters
    ----------
    domain, ref
        The given y range and reference value, or None.
    name
        The surface to name in errors.

    Raises
    ------
    SpecError
        When either holds a date.
    """
    if domain is not None:
        for index, value in enumerate(domain):
            _refuse_y_date(value, f"domain[{index}]", name=name)
    _refuse_y_date(ref, "ref", name=name)


def _kind(value: Any) -> _Kind | None:
    """Classify one position that is not missing; None when it is neither number nor date."""
    if isinstance(value, datetime):
        return "naive" if value.tzinfo is None else "aware"
    if isinstance(value, date):
        return "date"
    return "number" if _is_plain(type(value)) else None


def _sources(
    xs: Sequence[Sequence[Any]],
    x_domain: tuple[Any, Any] | None,
    annotations: Sequence[ResolvedAnnotation],
) -> Iterator[tuple[str, Sequence[Any], bool]]:
    """Yield a template naming each value, the values, and whether they are points."""
    for line, x in enumerate(xs):
        yield (f"traces[{line}].x[{{}}]" if len(xs) > 1 else "x[{}]"), x, True
    if x_domain is not None:
        yield "x_domain[{}]", x_domain, False
    for axis, label, value in _marker_positions(annotations):
        if axis == "x":
            yield label, (value,), False


def _has_dates(
    xs: Sequence[Sequence[Any]],
    x_domain: tuple[Any, Any] | None,
    annotations: Sequence[ResolvedAnnotation],
    *,
    name: str,
    temporal: bool,
) -> bool:
    """Refuse positions that cannot share an axis; return whether any is a date."""
    # Where each kind was first seen, and whether that was in x. Points come first, so
    # a kind that x holds is always found there.
    found: dict[_Kind, tuple[str, bool]] = {}
    for template, values, in_x in _sources(xs, x_domain, annotations):
        for index, value in enumerate(values):
            value = _from_numpy(value)
            if is_missing_x(value):
                if in_x:
                    continue
                raise SpecError(f"{name}: {template.format(index)} is missing")
            kind = _kind(value)
            if kind is None:
                raise SpecError(
                    f"{name}: {template.format(index)} must be a number or a date, "
                    f"got {type(value).__name__}"
                )
            if kind not in found:
                found[kind] = (template.format(index), in_x)

    dated = next((where for kind, where in found.items() if kind != "number"), None)
    number = found.get("number")
    if dated is not None and number is not None and not temporal:
        if dated[1] and not number[1]:
            raise SpecError(f"{name}: {number[0]} is a number, but x holds dates")
        if number[1] and not dated[1]:
            raise SpecError(f"{name}: {dated[0]} is a date, but x holds numbers")
        raise SpecError(
            f"{name} mixes dates and numbers: {dated[0]} is a date and {number[0]} is a number"
        )
    if "naive" in found and "aware" in found:
        raise SpecError(
            f"{name} mixes times with and without a time zone: {found['aware'][0]} has one "
            f"and {found['naive'][0]} does not"
        )
    return dated is not None


def _position(value: Any) -> Any:
    value = _from_numpy(value)
    if is_missing_x(value):
        return None
    return _epoch_seconds(value) if isinstance(value, date) else value


def _float_mark(mark: ResolvedAnnotation) -> ResolvedAnnotation:
    """Return `mark` with each `Decimal` position as a float."""
    if isinstance(mark, ResolvedRule):
        return replace(mark, at=as_float(mark.at)) if isinstance(mark.at, Decimal) else mark
    if isinstance(mark.start, Decimal) or isinstance(mark.end, Decimal):
        return replace(mark, start=as_float(mark.start), end=as_float(mark.end))
    return mark


def _place_mark(mark: ResolvedAnnotation) -> ResolvedAnnotation:
    if mark.axis != "x":
        return mark
    if isinstance(mark, ResolvedRule):
        return replace(mark, at=_position(mark.at))
    return replace(mark, start=_position(mark.start), end=_position(mark.end))


def place_x(
    xs: Sequence[Sequence[Any]],
    x_domain: tuple[Any, Any] | None,
    annotations: Sequence[ResolvedAnnotation],
    *,
    name: str,
    temporal: bool = False,
) -> PlacedX:
    """Turn dates in a plot's x values, x range and x-axis markers into positions.

    A date becomes seconds since 1970 in UTC, and a plain `date` means midnight there.
    A numpy datetime64 is a time without a time zone.
    Numbers come back as the objects given, after one scan of their types, except that
    a `Decimal` in `x_domain` or a marker position becomes a float.

    Parameters
    ----------
    xs
        The x values of each line. A missing value is a gap.
    x_domain
        The x range, or None.
    annotations
        The plot's markers.
    name
        The surface to name in errors.
    temporal
        Whether numbers are seconds since 1970, so that dates may stand beside them.

    Returns
    -------
    PlacedX
        The positions, and whether they are times.

    Raises
    ------
    SpecError
        When dates and numbers are mixed, or times with and without a time zone; when a
        marker on the y-axis is at a date; when the range is out of order; or when a
        value is neither a number nor a date.
    """
    # Each is read more than once, so an iterator is kept as a tuple.
    annotations = tuple(map(_float_mark, annotations or ()))
    x_domain = None if x_domain is None else as_float_range(x_domain)
    kinds: set[type] = set()
    for x in xs:
        kinds.update(map(type, x))
    if x_domain is not None:
        kinds.update(map(type, x_domain))
    for axis, label, value in _marker_positions(annotations):
        if axis == "x":
            kinds.add(type(value))
        else:
            _refuse_y_date(value, label, name=name)
    if all(map(_is_plain, kinds)):
        return PlacedX(list(xs), x_domain, annotations, temporal)

    temporal = _has_dates(xs, x_domain, annotations, name=name, temporal=temporal) or temporal
    if x_domain is not None:
        if len(x_domain) != 2:
            raise SpecError(f"{name}: x_domain must be a (low, high) pair")
        x_domain = (_position(x_domain[0]), _position(x_domain[1]))
        if x_domain[0] > x_domain[1]:
            raise SpecError(f"{name}: x_domain must be ordered (low <= high)")
    return PlacedX(
        [[_position(value) for value in x] for x in xs],
        x_domain,
        tuple(_place_mark(mark) for mark in annotations),
        temporal,
    )


def fit_ranges(
    placed: PlacedX,
    values: Iterable[float | None],
    *,
    ref: float | None,
    domain: tuple[float, float] | None,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Return a plot's x and y ranges, working out the ones not given.

    The x range spans the points; the y range spans `values` and `ref`, plus 8% padding.
    Both span markers with ``affect_domain=True``. These are the table sparkline's rules.

    Parameters
    ----------
    placed
        The plot's x values, x range and markers.
    values
        Every y value and bound, including the bounds of a hidden ribbon. Read only when
        `domain` is None.
    ref
        The reference value, or None.
    domain
        The given y range, or None.

    Returns
    -------
    tuple
        ``(x_domain, domain)``.
    """
    x_domain = placed.x_domain
    if x_domain is None:
        x_domain = x_range(chain(*placed.xs, domain_values(placed.annotations, axis="x")))
    if domain is None:
        domain = _bucket_domain(
            _finite(values),
            ref,
            override=None,
            max_domain=None,
            required=domain_values(placed.annotations, axis="y"),
        )
    return x_domain, domain


def refuse_frame_as_traces(traces: object, *, name: str) -> None:
    """Refuse a dataframe given where a plot takes traces.

    Parameters
    ----------
    traces
        The caller's traces, neither a list nor a tuple.
    name
        The surface to name in errors.

    Raises
    ------
    SpecError
        When `traces` is a dataframe.
    """
    frame = nw.from_native(cast(Any, traces), pass_through=True)
    if isinstance(frame, (nw.DataFrame, nw.LazyFrame)):
        raise SpecError(
            f"{name}: traces is a dataframe; pass it as data=, with x, y and series naming "
            "its columns"
        )


def refuse_column_names(*, name: str, x: object, y: object, lower: object, upper: object) -> None:
    """Refuse column names where there is no dataframe to read them from.

    Parameters
    ----------
    name
        The surface to name in errors.
    x, y, lower, upper
        The caller's points.

    Raises
    ------
    SpecError
        When any of them is text.
    """
    for keyword, value in (("x", x), ("y", y), ("lower", lower), ("upper", upper)):
        if isinstance(value, str):
            raise SpecError(
                f"{name}: {keyword}={value!r} names a column, so pass its dataframe as data="
            )


def refuse_tooltip_fields(tooltip: Tooltip | None, *, name: str) -> None:
    """Refuse tooltip fields that no dataframe was read for.

    Parameters
    ----------
    tooltip
        The caller's tooltip.
    name
        The surface to name in errors.

    Raises
    ------
    SpecError
        When `tooltip` still has fields.
    """
    if tooltip is not None and tooltip.fields:
        raise SpecError(
            f"{name}: Tooltip(fields=...) names dataframe columns; pass the dataframe as data=, "
            "or use tooltip_values=[TooltipValues(...)] instead"
        )


def _x_values(frame: nw.DataFrame[Any], column: str, *, name: str) -> list[Any]:
    """Read an x column as floats, or as dates left as they are; refuse anything else."""
    values = frame.get_column(column).to_list()
    dated = is_date(values[0])
    fits = is_date if dated else _is_number
    row = next((row for row, value in enumerate(values) if not fits(value)), None)
    if row is None and not dated:
        values = _numbers(frame, column, name=name)
        row = next(
            (row for row, value in enumerate(values) if value is None or not isfinite(value)), None
        )
    if row is not None:
        raise SpecError(
            f"{name}: column {column!r} must hold only finite numbers or only dates, but row "
            f"{row} holds {values[row]!r}; convert the column to dates"
        )
    if dated:
        first: dict[_Kind | None, int] = {}
        for row, value in enumerate(values):
            first.setdefault(_kind(_from_numpy(value)), row)
        if "naive" in first and "aware" in first:
            raise SpecError(
                f"{name}: column {column!r} mixes times with and without a time zone: "
                f"row {first['aware']} has one and row {first['naive']} does not"
            )
    return values


def _rows_by_series(frame: nw.DataFrame[Any], series: str, *, name: str) -> dict[Any, list[int]]:
    """Return the rows of each series value, in the order the lines are drawn."""
    keys = frame.get_column(series).to_list()
    try:
        rows: dict[Any, list[int]] = {key: [] for key in series_order(keys)}
    except TypeError as error:
        raise SpecError(
            f"{name}: column {series!r} must hold series values of one kind that can be "
            "sorted; convert it to text"
        ) from error
    for row, key in enumerate(keys):
        rows[key].append(row)
    return rows


def _refuse_bad_values(named: Sequence[tuple[str, Sequence[float | None]]], *, name: str) -> None:
    """Refuse infinite values and crossed bounds, which would break the drawn line.

    `named` holds each column's name and values: y, then lower and upper if there are any.
    """
    for column, values in named:
        for row, value in enumerate(values):
            if value is not None and not isfinite(value):
                raise SpecError(
                    f"{name}: column {column!r} must be finite or missing, but row {row} "
                    f"holds {value!r}"
                )
    if len(named) == 1:
        return
    _, (lower, lowers), (upper, uppers) = named
    for row, (low, high) in enumerate(zip(lowers, uppers, strict=True)):
        if low is not None and high is not None and low > high:
            raise SpecError(
                f"{name}: column {lower!r} must not exceed column {upper!r}, but row {row} "
                f"holds {low!r} and {high!r}"
            )


def read_lines(
    data: object,
    *,
    name: str,
    x: object,
    y: object,
    lower: object,
    upper: object,
    tooltip: Tooltip | None,
    tooltip_values: Sequence[Any],
    series: object = None,
) -> LineInputs:
    """Read a plot's lines from a long dataframe, each sorted by x.

    Parameters
    ----------
    data
        The dataframe, with one row per point.
    name
        The surface to name in errors.
    x, y, lower, upper
        Column names; the bounds may be None.
    tooltip
        The caller's tooltip, whose fields name columns of `data`.
    tooltip_values
        The caller's own values, which must be empty.
    series
        The column that splits the rows into lines, or None for a single line.

    Returns
    -------
    LineInputs
        The lines to draw.

    Raises
    ------
    SpecError
        When `data` is not a dataframe with rows, the arguments do not name its columns,
        or an x value is missing, repeated in one line or neither number nor date; when
        x mixes times with and without a time zone; or when a y value or bound is
        infinite, or a lower bound is above its upper bound.
    ColumnNotFoundError
        When a named column is absent.
    """
    frame = as_frame(data, name=name)
    if frame is None:
        raise SpecError(
            f"{name}: data must be a pandas, polars or pyarrow dataframe, "
            f"got {type(data).__name__}"
        )
    named = {"x": x, "y": y, "lower": lower, "upper": upper, "series": series}
    for keyword, column in named.items():
        if not isinstance(column, str) and (column is not None or keyword in ("x", "y")):
            raise SpecError(
                f"{name}: with data, {keyword} must be a column name, got {type(column).__name__}"
            )
    if (lower is None) != (upper is None):
        raise SpecError(f"{name}: lower and upper must be provided together")
    if tooltip_values:
        # Only a Trend can be copied; its copies carry the values of the first dataframe.
        copying = (
            ", and to copy a Trend with `replace`, also pass tooltip_values=()"
            if name == "Trend"
            else ""
        )
        raise SpecError(
            f"{name}: tooltip_values are matched by position, and data is sorted; "
            f"name columns in Tooltip(fields=...) instead{copying}"
        )
    x, y = cast(str, x), cast(str, y)
    fields = () if tooltip is None else tooltip.fields
    columns = [column for column in named.values() if isinstance(column, str)]
    _require_columns(frame, (*columns, *(field.source for field in fields)), name=name)
    for column in (x, series):
        if isinstance(column, str):
            row = _first_missing(frame.get_column(column))
            if row is not None:
                raise SpecError(f"{name}: column {column!r} is missing a value in row {row}")

    xs = _x_values(frame, x, name=name)
    positions = cast("Sequence[float]", place_x([xs], None, (), name=name).xs[0])
    ys = _numbers(frame, y, name=name)
    lowers = uppers = None
    if isinstance(lower, str) and isinstance(upper, str):
        lowers = _numbers(frame, lower, name=name)
        uppers = _numbers(frame, upper, name=name)
        _refuse_bad_values(((y, ys), (lower, lowers), (upper, uppers)), name=name)
    else:
        _refuse_bad_values(((y, ys),), name=name)
    extras = [(field, frame.get_column(field.source).to_list()) for field in fields]
    groups = (
        _rows_by_series(frame, series, name=name)
        if isinstance(series, str)
        else {None: list(range(len(xs)))}
    )
    lines: list[Line] = []
    for key, rows in groups.items():
        rows.sort(key=positions.__getitem__)
        for before, row in pairwise(rows):
            if positions[before] == positions[row]:
                advice = (
                    "; filter to one series or aggregate first"
                    if series is None
                    else f" in series {key!r}; filter or aggregate to one row per x first"
                )
                raise SpecError(
                    f"{name}: column {x!r} repeats {_period_texts([xs[row]])[0]}{advice}"
                )
        lines.append(
            Line(
                key,
                [xs[row] for row in rows],
                [ys[row] for row in rows],
                None if lowers is None else [lowers[row] for row in rows],
                None if uppers is None else [uppers[row] for row in rows],
                tuple(
                    _field_values(field, [column[row] for row in rows]) for field, column in extras
                ),
            )
        )
    return LineInputs(
        lines, replace(tooltip, fields=()) if tooltip is not None and fields else tooltip
    )
