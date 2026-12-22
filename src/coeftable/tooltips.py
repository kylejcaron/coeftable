"""Immutable plot-inspection declarations and aligned plain-text formatting."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from types import MappingProxyType
from typing import Any, cast

from coeftable.errors import SpecError
from coeftable.format import Format


@dataclass(frozen=True)
class TooltipField:
    """Bind an extra measure to a dataframe column, optionally renaming it."""

    source: str
    label: str | None = None
    fmt: Callable[[Any], str] = str

    def __post_init__(self) -> None:
        """Reject invalid field declarations before resolving data."""
        if not isinstance(self.source, str) or not self.source:
            raise SpecError("Tooltip field source must be a nonempty column name.")
        if self.label is not None and not isinstance(self.label, str):
            raise SpecError("Tooltip field label must be a string.")
        if not callable(self.fmt):
            raise SpecError("Tooltip field formatter must be callable.")


@dataclass(frozen=True)
class TooltipValues:
    """Supply one extra measure for a direct plot's observations.

    A sequence of ``values`` is matched to the observations by position. Waterfalls
    also take a mapping of name to value, matched by child id in `DriverWaterfall` and
    by step label in ``waterfall`` and ``Waterfall``::

        TooltipValues("Owner", dict(zip(info["metric"], info["owner"])))
    """

    label: str
    values: Sequence[Any] | Mapping[str, Any]
    fmt: Callable[[Any], str] = str

    def __post_init__(self) -> None:
        """Snapshot the values and validate their presentation declaration."""
        if not isinstance(self.label, str) or not callable(self.fmt):
            raise SpecError("Tooltip values require a string label and callable formatter.")
        if isinstance(self.values, Mapping):
            object.__setattr__(self, "values", MappingProxyType(dict(self.values)))
            return
        try:
            object.__setattr__(self, "values", tuple(self.values))
        except TypeError as error:
            raise SpecError("Tooltip values must be a sequence or a mapping.") from error


@dataclass(frozen=True)
class Tooltip:
    """Enable observation inspection with optional fields and value/x formatters.

    Fields bind columns of the dataframe that a table or waterfall is drawn from;
    plots given plain values accept TooltipValues instead.
    ``value_label`` names the emphasized primary value; ``x_label`` names the
    sparkline observation coordinate. Labels default to ``Value`` and ``x``.
    Configured values are disclosed to the browser, including off-scale samples.
    """

    fields: Sequence[TooltipField] = ()
    fmt: Format | None = None
    x_fmt: Format | None = None
    value_label: str = "Value"
    x_label: str = "x"

    def __post_init__(self) -> None:
        """Snapshot fields and validate formatters and labels."""
        try:
            fields = tuple(self.fields)
        except TypeError as error:
            raise SpecError("Tooltip fields must be a sequence of TooltipField.") from error
        if not all(isinstance(field, TooltipField) for field in fields):
            raise SpecError("Tooltip fields must contain TooltipField declarations.")
        if any(fmt is not None and not callable(fmt) for fmt in (self.fmt, self.x_fmt)):
            raise SpecError("Tooltip formatters must be callable.")
        if not isinstance(self.value_label, str) or not isinstance(self.x_label, str):
            raise SpecError("Tooltip value and x labels must be strings.")
        object.__setattr__(self, "fields", fields)


def _field_values(field: TooltipField, column: Sequence[Any]) -> TooltipValues:
    """Bind a field to its column's values, labelled by the column unless renamed."""
    return TooltipValues(
        field.label if field.label is not None else field.source, column, field.fmt
    )


def _match_by_name(
    fields: Sequence[TooltipValues], names: Sequence[str], *, surface: str, what: str
) -> Sequence[TooltipValues]:
    """Put values given by name in the order of `names`.

    Anything else is returned as it came, for the caller to check.

    Parameters
    ----------
    fields
        The caller's extra measures.
    names
        The name of each observation, in input order.
    surface
        The surface to name in errors.
    what
        What `names` are, in the plural, for errors.

    Raises
    ------
    SpecError
        When a mapping lacks one of `names` or has another name, or `names` repeat.
    """
    if not isinstance(fields, Iterable):
        return fields
    matched: list[TooltipValues] = []
    for field in fields:
        if not isinstance(field, TooltipValues) or not isinstance(field.values, Mapping):
            matched.append(field)
            continue
        given = cast(Mapping[str, Any], field.values)
        subject = f"{surface}.tooltip_values[{field.label!r}]"
        repeated = [name for name, count in Counter(names).items() if count > 1]
        if repeated:
            raise SpecError(
                f"{subject} cannot be matched by name: {repeated} appear more than once in "
                f"the {what}; pass a sequence with one value for each"
            )
        missing = [name for name in names if name not in given]
        known = set(names)
        unknown = [name for name in given if name not in known]
        problems = []
        if missing:
            problems.append(f"is missing {missing}")
        if unknown:
            problems.append(f"names {unknown}, which are not {what}")
        if problems:
            raise SpecError(f"{subject} {' and '.join(problems)}")
        matched.append(replace(field, values=[given[name] for name in names]))
    return tuple(matched)


def _require_positional(field: object, *, context: str) -> None:
    """Refuse values given by name where observations have no names to match."""
    if isinstance(field, TooltipValues) and isinstance(field.values, Mapping):
        raise SpecError(
            f"{context}: tooltip field {field.label!r} has values by name, which only "
            "waterfalls can match; pass a sequence with one value per observation."
        )


def format_tooltip_values(
    fields: Sequence[TooltipValues], *, size: int, context: str
) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """Validate alignment and format extras without formatting null/NaN values.

    Field order and duplicate labels are preserved. Formatter failures retain
    their original cause and report the field and plot/row context.
    """
    result: list[tuple[str, tuple[str, ...]]] = []
    for field in fields:
        if not isinstance(field, TooltipValues):
            raise SpecError(f"{context}: extras must be TooltipValues declarations.")
        _require_positional(field, context=context)
        if len(field.values) != size:
            raise SpecError(
                f"{context}: tooltip field {field.label!r} has {len(field.values)} values; "
                f"expected {size}."
            )
        texts: list[str] = []
        for value in cast(Sequence[Any], field.values):
            backend_null = type(value).__module__.startswith("pandas.") and type(
                value
            ).__name__ in ("NAType", "NaTType")
            try:
                numeric_nan = math.isnan(value)
            except (TypeError, ValueError, OverflowError):
                numeric_nan = False
            if value is None or numeric_nan or backend_null:
                texts.append("—")
                continue
            try:
                text = field.fmt(value)
            except Exception as error:
                raise SpecError(
                    f"{context}: tooltip field {field.label!r} formatter failed."
                ) from error
            if not isinstance(text, str):
                raise SpecError(
                    f"{context}: tooltip field {field.label!r} formatter must return a string."
                )
            texts.append(text)
        result.append((field.label, tuple(texts)))
    return tuple(result)


def _date_text(value: float) -> str:
    """Format seconds since 1970 as a UTC date and time."""
    return datetime.fromtimestamp(value, tz=UTC).strftime("%Y-%m-%d %H:%M:%S")


def _resolved_tooltip(
    tooltip: Tooltip | None, fmt: Format, *, temporal: bool = False
) -> Tooltip | None:
    """Strip resolved source fields and choose independent observation formatters."""
    if tooltip is None:
        return None
    x_fmt = _date_text if tooltip.x_fmt is None and temporal else tooltip.x_fmt
    return Tooltip(
        fmt=fmt if tooltip.fmt is None else tooltip.fmt,
        x_fmt=x_fmt,
        value_label=tooltip.value_label,
        x_label=tooltip.x_label,
    )
