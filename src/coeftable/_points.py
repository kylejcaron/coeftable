"""Turn the x values given to a trend or sparkline into positions, and fit its ranges."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import replace
from datetime import date, datetime
from itertools import chain
from typing import Any, Literal, NamedTuple

from coeftable._axis import _epoch_seconds
from coeftable._ranges import _bucket_domain, _finite, x_range
from coeftable.annotations import ResolvedAnnotation, ResolvedRule, domain_values
from coeftable.errors import SpecError
from coeftable.format import is_missing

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


def is_numpy_time(kind: type) -> bool:
    """Return True for numpy's datetime64, by name because numpy may not be installed."""
    return kind.__name__ == "datetime64"


def _from_numpy(value: Any) -> Any:
    """Return a numpy datetime64 as a datetime or date, or None for its NaT."""
    return value.astype("datetime64[us]").item() if is_numpy_time(type(value)) else value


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
    return kind is type(None) or (hasattr(kind, "__float__") and not is_numpy_time(kind))


def _coordinates(mark: ResolvedAnnotation) -> tuple[tuple[str, Any], ...]:
    """Return the name and value of each position of `mark`."""
    if isinstance(mark, ResolvedRule):
        return (("at", mark.at),)
    return (("start", mark.start), ("end", mark.end))


def _refuse_date(
    value: object, label: str, *, axis: str, name: str, takes: str = "numbers"
) -> None:
    if isinstance(value, date) or is_numpy_time(type(value)):
        raise SpecError(f"{name}: {label} is a date, but the {axis}-axis takes {takes}")


def _refuse_dates(
    annotations: Sequence[ResolvedAnnotation],
    *,
    axes: Sequence[str],
    name: str,
    numpy_x: bool = False,
) -> None:
    for index, mark in enumerate(annotations):
        if mark.axis not in axes:
            continue
        takes_numpy = numpy_x and mark.axis == "x"
        for field, value in _coordinates(mark):
            if takes_numpy and is_numpy_time(type(value)):
                continue
            _refuse_date(
                value,
                f"annotations[{index}].{field}",
                axis=mark.axis,
                name=name,
                takes="numpy times" if takes_numpy else "numbers",
            )


def refuse_date_marks(
    annotations: Sequence[ResolvedAnnotation], *, name: str, numpy_x: bool = False
) -> None:
    """Refuse markers at dates on a plot whose axes take numbers.

    Parameters
    ----------
    annotations
        The plot's markers.
    name
        The surface to name in errors.
    numpy_x
        Whether the x-axis holds numpy times instead, so that markers on it may too.

    Raises
    ------
    SpecError
        When a marker position is a date, other than a numpy time that `numpy_x` allows.
    """
    _refuse_dates(annotations, axes=("x", "y"), name=name, numpy_x=numpy_x)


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
            _refuse_date(value, f"domain[{index}]", axis="y", name=name)
    _refuse_date(ref, "ref", axis="y", name=name)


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
    for index, mark in enumerate(annotations):
        if mark.axis == "x":
            for field, value in _coordinates(mark):
                yield f"annotations[{index}].{field}", (value,), False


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
    Numbers come back as the objects given, after one scan of their types.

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
    annotations = tuple(annotations)
    x_domain = None if x_domain is None else tuple(x_domain)
    _refuse_dates(annotations, axes=("y",), name=name)
    kinds: set[type] = set()
    for x in xs:
        kinds.update(map(type, x))
    if x_domain is not None:
        kinds.update(map(type, x_domain))
    for mark in annotations:
        if mark.axis == "x":
            kinds.update(type(value) for _, value in _coordinates(mark))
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
