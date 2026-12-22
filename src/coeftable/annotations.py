"""Typed plot-annotation declarations and frame-aware resolution."""

from __future__ import annotations

import datetime as dt
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, cast

import narwhals as nw

from coeftable._axis import _coerce_temporal
from coeftable.errors import SpecError
from coeftable.format import coerce_numeric

type Axis = Literal["x", "y"]
type AxisKind = Literal["numeric", "temporal"]
type Layer = Literal["underlay", "overlay"]
type Dash = Literal["solid", "dashed", "dotted"]
type AnnotationSource = int | float | dt.date | dt.datetime | str

_AXES: tuple[Axis, ...] = ("x", "y")
_LAYERS: tuple[Layer, ...] = ("underlay", "overlay")
_DASHES: tuple[Dash, ...] = ("solid", "dashed", "dotted")


def _choice_error(name: str, allowed: Sequence[str], value: object) -> SpecError:
    """Name an unknown option and every value it may take."""
    *rest, last = (repr(option) for option in allowed)
    joiner = ", or " if len(rest) > 1 else " or "
    return SpecError(f"{name} must be {', '.join(rest)}{joiner}{last}; got {value!r}.")


def _validate_coordinate(value: AnnotationSource, *, name: str) -> None:
    """Validate a declaration's literal-or-field coordinate."""
    if isinstance(value, bool) or not isinstance(value, (int, float, dt.date, str)):
        raise SpecError(f"Annotation {name} must be a numeric/temporal literal or field name.")
    if isinstance(value, float) and not math.isfinite(value):
        raise SpecError(f"Annotation {name} must be finite.")


def _validate_unit_interval(value: float, *, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise SpecError(f"Annotation {name} must be a finite number between 0 and 1.")
    if not 0.0 <= value <= 1.0:
        raise SpecError(f"Annotation {name} must be between 0 and 1.")


@dataclass(frozen=True)
class Rule:
    """A line annotation at one axis coordinate."""

    at: AnnotationSource
    axis: Axis
    layer: Layer = "overlay"
    affect_domain: bool = True
    color: str | None = None
    opacity: float = 1.0
    width: float = 1.0
    dash: Dash = "dashed"

    def __post_init__(self) -> None:
        """Validate declaration-only rule styling and coordinates."""
        _validate_coordinate(self.at, name="coordinate")
        if self.layer not in _LAYERS:
            raise _choice_error("Annotation layer", _LAYERS, self.layer)
        _validate_unit_interval(self.opacity, name="opacity")
        if isinstance(self.width, bool) or not isinstance(self.width, (int, float)):
            raise SpecError("Annotation width must be a finite positive number.")
        if not math.isfinite(self.width) or self.width <= 0:
            raise SpecError("Annotation width must be a finite positive number.")
        if self.dash not in _DASHES:
            raise _choice_error("Annotation dash", _DASHES, self.dash)


@dataclass(frozen=True)
class Band:
    """A shaded interval annotation between two axis coordinates."""

    start: AnnotationSource
    end: AnnotationSource
    axis: Axis
    layer: Layer = "underlay"
    affect_domain: bool = True
    color: str | None = None
    opacity: float = 0.12

    def __post_init__(self) -> None:
        """Validate declaration-only band styling and coordinates."""
        _validate_coordinate(self.start, name="start")
        _validate_coordinate(self.end, name="end")
        if self.layer not in _LAYERS:
            raise _choice_error("Annotation layer", _LAYERS, self.layer)
        _validate_unit_interval(self.opacity, name="opacity")


type Annotation = Rule | Band


@dataclass(frozen=True)
class ResolvedRule:
    """A fully resolved line annotation.

    ``at`` may be a date or datetime when ``axis="x"`` and the plot is a `Trend`, a
    `sparkline_bar` or a `sparkline_multi` whose x values are dates. Every other axis
    takes a number. ``affect_domain=True`` widens a range the plot works out itself.
    """

    at: float | dt.date
    axis: Axis
    layer: Layer
    affect_domain: bool
    color: str | None
    opacity: float
    width: float
    dash: Dash

    def __post_init__(self) -> None:
        """Refuse an unknown axis, layer or dash instead of drawing it wrongly."""
        if self.axis not in _AXES:
            raise _choice_error("ResolvedRule axis", _AXES, self.axis)
        if self.layer not in _LAYERS:
            raise _choice_error("ResolvedRule layer", _LAYERS, self.layer)
        if self.dash not in _DASHES:
            raise _choice_error("ResolvedRule dash", _DASHES, self.dash)


@dataclass(frozen=True)
class ResolvedBand:
    """A fully resolved interval annotation.

    ``start`` and ``end`` may be dates or datetimes when ``axis="x"`` and the plot is a
    `Trend`, a `sparkline_bar` or a `sparkline_multi` whose x values are dates. Every
    other axis takes numbers. ``affect_domain=True`` widens a range the plot works out
    itself.
    """

    start: float | dt.date
    end: float | dt.date
    axis: Axis
    layer: Layer
    affect_domain: bool
    color: str | None
    opacity: float

    def __post_init__(self) -> None:
        """Refuse an unknown axis or layer instead of drawing it wrongly."""
        if self.axis not in _AXES:
            raise _choice_error("ResolvedBand axis", _AXES, self.axis)
        if self.layer not in _LAYERS:
            raise _choice_error("ResolvedBand layer", _LAYERS, self.layer)


type ResolvedAnnotation = ResolvedRule | ResolvedBand


@dataclass(frozen=True)
class PreparedAnnotations:
    """Resolved annotations grouped in frame-row order."""

    by_row: tuple[tuple[ResolvedAnnotation, ...], ...]


def annotation_sources(annotations: Sequence[Annotation]) -> tuple[str, ...]:
    """Return source-field names once, in declaration order."""
    sources: dict[str, None] = {}
    for annotation in annotations:
        coordinates = (
            (annotation.at,)
            if isinstance(annotation, Rule)
            else (annotation.start, annotation.end)
        )
        for coordinate in coordinates:
            if isinstance(coordinate, str):
                sources.setdefault(coordinate, None)
    return tuple(sources)


def _coerce_values(
    values: Sequence[Any],
    *,
    kind: AxisKind,
    context: str,
) -> list[float | None]:
    present = [value for value in values if value is not None]
    if kind == "numeric":
        if any(isinstance(value, (bool, dt.date)) for value in present):
            raise SpecError(f"{context} must be numeric for a numeric axis.")
        try:
            resolved = coerce_numeric(values, subject=context)
        except TypeError as error:
            raise SpecError(str(error)) from None
    elif kind == "temporal":
        if any(not isinstance(value, dt.date) for value in present):
            raise SpecError(f"{context} must be temporal for a temporal axis.")
        resolved = _coerce_temporal(values)
    else:
        raise SpecError(f"{context} has unsupported axis kind {kind!r}.")

    if any(value is not None and not math.isfinite(value) for value in resolved):
        raise SpecError(f"{context} must be finite.")
    return resolved


def prepare_annotations(
    annotations: Sequence[Annotation],
    frame: nw.DataFrame,
    *,
    axis_kinds: Mapping[Axis, AxisKind],
    plot_label: str,
    row_identities: Sequence[Any],
) -> PreparedAnnotations:
    """Resolve annotation literals and fields into one ordered tuple per row."""
    row_count = len(frame)
    if len(row_identities) != row_count:
        raise SpecError(
            f"{plot_label} annotation rows do not match the frame: "
            f"{len(row_identities)} identities for {row_count} rows."
        )

    source_cache: dict[str, list[Any]] = {}

    def values_for(
        source: AnnotationSource, *, kind: AxisKind, context: str
    ) -> list[float | None]:
        if isinstance(source, str):
            if source not in frame.columns:
                raise SpecError(f"{context} names missing column {source!r}.")
            if source not in source_cache:
                source_cache[source] = frame[source].to_list()
            raw = source_cache[source]
        else:
            raw = [source] * row_count
        return _coerce_values(raw, kind=kind, context=context)

    resolved_rows: list[list[ResolvedAnnotation]] = [[] for _ in range(row_count)]
    for index, annotation in enumerate(annotations):
        if annotation.axis not in axis_kinds:
            raise SpecError(
                f"{plot_label} annotation {index} uses unsupported axis {annotation.axis!r}."
            )
        kind = axis_kinds[annotation.axis]
        prefix = f"{plot_label} annotation {index}"
        if isinstance(annotation, Rule):
            positions = values_for(annotation.at, kind=kind, context=f"{prefix} at")
            for row, position in enumerate(positions):
                if position is not None:
                    resolved_rows[row].append(
                        ResolvedRule(
                            at=position,
                            axis=annotation.axis,
                            layer=annotation.layer,
                            affect_domain=annotation.affect_domain,
                            color=annotation.color,
                            opacity=annotation.opacity,
                            width=annotation.width,
                            dash=annotation.dash,
                        )
                    )
            continue

        starts = values_for(annotation.start, kind=kind, context=f"{prefix} start")
        ends = values_for(annotation.end, kind=kind, context=f"{prefix} end")
        for row, (start, end) in enumerate(zip(starts, ends, strict=True)):
            if start is None or end is None:
                continue
            if start > end:
                raise SpecError(
                    f"{prefix} row {row_identities[row]!r}: "
                    f"band start {start!r} must not exceed end {end!r}."
                )
            resolved_rows[row].append(
                ResolvedBand(
                    start=start,
                    end=end,
                    axis=annotation.axis,
                    layer=annotation.layer,
                    affect_domain=annotation.affect_domain,
                    color=annotation.color,
                    opacity=annotation.opacity,
                )
            )

    return PreparedAnnotations(by_row=tuple(tuple(marks) for marks in resolved_rows))


def domain_values(marks: Sequence[ResolvedAnnotation], *, axis: Axis) -> list[float]:
    """Return domain-affecting positions for one axis, preserving mark order.

    Dates must have been turned into numbers already.
    """
    values: list[float] = []
    for mark in marks:
        if mark.axis != axis or not mark.affect_domain:
            continue
        if isinstance(mark, ResolvedRule):
            values.append(cast(float, mark.at))
        else:
            values.extend((cast(float, mark.start), cast(float, mark.end)))
    return values
