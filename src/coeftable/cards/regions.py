"""Built-in card regions resolved from author inputs into adornments."""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from itertools import chain
from types import MappingProxyType
from typing import Any, Literal, Protocol, cast, runtime_checkable

from narwhals.typing import IntoDataFrame

from coeftable._long_frame import grouped_step_inputs, step_inputs
from coeftable._points import (
    PlacedX,
    as_float,
    as_float_range,
    fit_ranges,
    is_date,
    is_missing_x,
    place_x,
    read_lines,
    refuse_column_names,
    refuse_date_marks,
    refuse_tooltip_fields,
)
from coeftable._waterfall_multi_svg import _grouped_layout, group_colors, render_waterfalls
from coeftable._waterfall_svg import _emitter_layout, render_waterfall
from coeftable.annotations import (
    Axis,
    Dash,
    ResolvedAnnotation,
    ResolvedBand,
    ResolvedRule,
    domain_values,
)
from coeftable.cards.adornments import (
    _DASHES,
    Adornment,
    Badge,
    Callout,
    CaptionRow,
    InlineSvg,
    KeyValuePopover,
    Legend,
    MetricValue,
    RuleStrip,
    SelectControl,
    TextBlock,
    _require_member,
    _require_nonempty_str,
    _require_optional_str,
    _require_str,
)
from coeftable.cards.chrome import CardChrome
from coeftable.dotplots import DotValues, prepare_dots
from coeftable.errors import SpecError
from coeftable.format import DateAxis, Format, Number, TimeFormat, is_missing
from coeftable.svg import (
    _prepare_dotplot_row,
    _render_dotplot_row,
    _sparkline_y_axis_gutter,
    forest_axis,
    forest_bar,
    quantile_dotplot_axis,
    sparkline_axis,
    sparkline_bar,
)
from coeftable.theme import Direction, Role, Theme, _dotplot_color_domain, role_for
from coeftable.tooltips import Tooltip, TooltipValues, _require_positional, _resolved_tooltip
from coeftable.waterfall import (
    GroupedLayout,
    Level,
    Step,
    Subtotal,
    WaterfallLayout,
    _naming,
)

_DEFAULT_FORMAT = Number()

_DIRECTIONS = ("higher_is_better", "lower_is_better", "neutral")
_ROLES = ("favorable", "unfavorable", "inconclusive", "neutral")


_ADORNMENT_TYPES = (
    TextBlock,
    MetricValue,
    InlineSvg,
    KeyValuePopover,
    SelectControl,
    Badge,
    Callout,
    CaptionRow,
    Legend,
    RuleStrip,
)


@runtime_checkable
class Region(Protocol):
    """Anything that resolves author inputs into adornments."""

    def resolve(self, *, width: int, theme: Theme, chrome: CardChrome) -> tuple[Adornment, ...]:
        """Resolve into card adornments."""


def _require_finite_number(value: object, *, name: str, optional: bool = False) -> None:
    if value is None and optional:
        return
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SpecError(f"{name} must be a number, got {type(value).__name__}")
    if not math.isfinite(value):
        raise SpecError(f"{name} must be finite")


def _require_position(value: object, *, name: str) -> None:
    """Require a finite number, saying that a date would do too."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise SpecError(f"{name} must be a finite number or a date, got {value!r}")


def _require_callable(value: object, *, name: str, optional: bool = False) -> None:
    if value is None and optional:
        return
    if not callable(value):
        raise SpecError(f"{name} must be callable, got {type(value).__name__}")


def _canonical(value: object, *, name: str) -> tuple[object, ...]:
    """Snapshot an input sequence while presenting malformed inputs as specs."""
    if isinstance(value, (str, bytes)):
        raise SpecError(f"{name} must be a sequence of entries, not a string")
    try:
        return tuple(cast(Iterable[object], value))
    except TypeError as error:
        raise SpecError(f"{name} must be a sequence") from error


def _set(obj: object, name: str, value: object) -> None:
    object.__setattr__(obj, name, value)


@dataclass(frozen=True, slots=True)
class Metric(Region):
    """A formatted headline value with optional interval detail and verdict."""

    value: float
    fmt: Format
    ci: tuple[float, float] | None = None
    ci_fmt: Format | None = None
    ref: float | None = None
    direction: Direction = "higher_is_better"
    role: Role | None = None

    def __post_init__(self) -> None:
        """Validate fields."""
        _require_finite_number(self.value, name="Metric.value")
        _require_callable(self.fmt, name="Metric.fmt")
        _require_callable(self.ci_fmt, name="Metric.ci_fmt", optional=True)
        if self.ci is not None:
            ci = _canonical(self.ci, name="Metric.ci")
            typed_ci = cast(tuple[float, float], ci)
            _set(self, "ci", typed_ci)
            if len(typed_ci) != 2:
                raise SpecError("Metric.ci must be a (lower, upper) pair")
            _require_finite_number(typed_ci[0], name="Metric.ci[0]")
            _require_finite_number(typed_ci[1], name="Metric.ci[1]")
            if typed_ci[0] > typed_ci[1]:
                raise SpecError("Metric.ci must be ordered (lower <= upper)")
        _require_finite_number(self.ref, name="Metric.ref", optional=True)
        _require_member(self.direction, _DIRECTIONS, name="Metric.direction")
        if self.role is not None:
            _require_member(self.role, _ROLES, name="Metric.role")

    def resolve(self, *, width: int, theme: Theme, chrome: CardChrome) -> tuple[MetricValue, ...]:
        """Resolve the headline and interval detail."""
        del width, theme, chrome
        if self.role is not None:
            role: Role = self.role
        elif self.ci is not None:
            role = role_for(self.ci[0], self.ci[1], self.ref, self.direction)
        else:
            role = "neutral"
        detail = None
        if self.ci is not None:
            ci_fmt = self.ci_fmt if self.ci_fmt is not None else self.fmt
            detail = f"[{ci_fmt(self.ci[0])}, {ci_fmt(self.ci[1])}]"
        return (MetricValue(self.fmt(self.value), detail=detail, role=role),)


@dataclass(frozen=True, slots=True)
class Diagnostics(Region):
    """Formatted key/value diagnostics behind a popover."""

    label: str
    items: Sequence[tuple[str, float | str]]
    fmt: Format = _DEFAULT_FORMAT
    key: str | None = None

    def __post_init__(self) -> None:
        """Validate fields."""
        _require_nonempty_str(self.label, name="Diagnostics.label")
        _require_callable(self.fmt, name="Diagnostics.fmt")
        _require_optional_str(self.key, name="Diagnostics.key")
        items = _canonical(self.items, name="Diagnostics.items")
        canonical_items = tuple(
            _canonical(item, name=f"Diagnostics.items[{index}]")
            for index, item in enumerate(items)
        )
        _set(self, "items", canonical_items)
        if not canonical_items:
            raise SpecError("Diagnostics.items must not be empty")
        for index, item in enumerate(canonical_items):
            if len(item) != 2:
                raise SpecError(f"Diagnostics.items[{index}] must be a (key, value) pair")
            _require_str(item[0], name=f"Diagnostics.items[{index}][0]")
            if not isinstance(item[1], str):
                _require_finite_number(item[1], name=f"Diagnostics.items[{index}][1]")

    def resolve(
        self, *, width: int, theme: Theme, chrome: CardChrome
    ) -> tuple[KeyValuePopover, ...]:
        """Resolve formatted diagnostics."""
        del width, theme, chrome
        formatted = tuple(
            (key, value if isinstance(value, str) else self.fmt(value))
            for key, value in self.items
        )
        return (KeyValuePopover(self.label, formatted, key=self.key),)


@dataclass(frozen=True, slots=True)
class Event:
    """One event presented as a strip chip or caption, never both.

    The containing :class:`Events` region selects the mutually exclusive
    presentation with ``captions``.  An optional ``at`` position also
    produces a plot rule, independently of whether the event is a chip or
    caption. Give ``at`` as a date or datetime on a plot whose x values are
    dates. The rule never widens the plot's range: an event outside it is not
    drawn.
    """

    label: str
    color: str
    dash: Dash = "dotted"
    at: float | date | None = None

    def __post_init__(self) -> None:
        """Validate fields."""
        _require_nonempty_str(self.label, name="Event.label")
        _require_str(self.color, name="Event.color")
        _require_member(self.dash, _DASHES, name="Event.dash")
        if self.at is not None and not is_date(self.at):
            _require_position(self.at, name="Event.at")


@dataclass(frozen=True, slots=True)
class Events(Region):
    """A rule strip or per-event captions derived from event declarations.

    The two presentations are alternatives: ``captions=False`` (default)
    resolves to a single ``RuleStrip``; ``captions=True`` resolves to one
    ``CaptionRow`` per event instead of the strip.
    """

    events: Sequence[Event]
    captions: bool = False

    def __post_init__(self) -> None:
        """Validate fields."""
        events = _canonical(self.events, name="Events.events")
        _set(self, "events", events)
        if not events:
            raise SpecError("Events.events must not be empty")
        for index, event in enumerate(events):
            if not isinstance(event, Event):
                raise SpecError(f"Events.events[{index}] must be an Event")
        if not isinstance(self.captions, bool):
            raise SpecError("Events.captions must be a bool")

    def rules(self):
        """Derive on-plot resolved rules for positioned events."""
        from coeftable.annotations import ResolvedRule

        return tuple(
            ResolvedRule(
                at=event.at,
                axis="x",
                layer="overlay",
                affect_domain=False,
                color=event.color,
                opacity=1.0,
                width=1.0,
                dash=event.dash,
            )
            for event in self.events
            if event.at is not None
        )

    def resolve(
        self, *, width: int, theme: Theme, chrome: CardChrome
    ) -> tuple[RuleStrip | CaptionRow, ...]:
        """Resolve a rule strip, or one caption per event when captions=True."""
        del width, theme, chrome
        if self.captions:
            return tuple(
                CaptionRow(event.label, color=event.color, dash=event.dash)
                for event in self.events
            )
        return (RuleStrip(tuple((event.label, event.color, event.dash) for event in self.events)),)


def resolve_content(
    items: Sequence[Region | Adornment], *, width: int, theme: Theme, chrome: CardChrome
) -> tuple[Adornment, ...]:
    """Flatten a mixed Region and Adornment sequence into adornments."""
    out: list[Adornment] = []
    for index, item in enumerate(items):
        if isinstance(item, _ADORNMENT_TYPES):
            out.append(item)
        elif isinstance(item, Region):
            out.extend(item.resolve(width=width, theme=theme, chrome=chrome))
        else:
            raise SpecError(
                f"content[{index}]: expected a Region or Adornment, got {type(item).__name__}"
            )
    return tuple(out)


def _require_bool(value: object, *, name: str) -> None:
    if not isinstance(value, bool):
        raise SpecError(f"{name} must be a bool, got {type(value).__name__}")


def _require_positive_int(value: object, *, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise SpecError(f"{name} must be a positive int, got {type(value).__name__}")
    if value <= 0:
        raise SpecError(f"{name} must be a positive int")


def _require_nonnegative_int(value: object, *, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise SpecError(f"{name} must be a non-negative int, got {type(value).__name__}")
    if value < 0:
        raise SpecError(f"{name} must be a non-negative int")


def _canonical_domain(value: object, *, name: str) -> tuple[float, float]:
    values = _canonical(value, name=name)
    if len(values) != 2:
        raise SpecError(f"{name} must be an ordered (low, high) pair")
    low, high = values
    _require_finite_number(low, name=f"{name}[0]")
    _require_finite_number(high, name=f"{name}[1]")
    low_number = cast(float, low)
    high_number = cast(float, high)
    if low_number > high_number:
        raise SpecError(f"{name} must be ordered (low <= high)")
    return (low_number, high_number)


def _canonical_x_domain(value: object, *, name: str) -> tuple[float | date, float | date]:
    """Snapshot an x range that may hold dates, whose order `place_x` checks."""
    values = _canonical(value, name=name)
    if len(values) != 2 or not any(map(is_date, values)):
        return _canonical_domain(values, name=name)
    for index, item in enumerate(values):
        if not is_date(item):
            _require_position(item, name=f"{name}[{index}]")
    return cast("tuple[float | date, float | date]", values)


def _validate_series(
    values: Sequence[object], *, name: str, allow_missing: bool, allow_dates: bool = False
) -> None:
    for index, value in enumerate(values):
        item_name = f"{name}[{index}]"
        if allow_missing and value is None:
            continue
        if allow_dates and is_date(value):
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            kind = "a finite number"
            if allow_missing:
                kind = "a finite number or missing"
            elif allow_dates and not is_missing_x(value):
                kind = "a finite number or a date"
            raise SpecError(f"{item_name} must be {kind}")
        if allow_missing and is_missing(cast(float | None, value)):
            continue
        if not math.isfinite(value):
            kind = "finite or missing" if allow_missing else "finite"
            raise SpecError(f"{item_name} must be {kind}")


def _svg_height(svg: str, *, name: str) -> int:
    match = re.search(r'<svg\b[^>]*\bheight="([0-9]+)"', svg)
    if match is None:
        raise SpecError(f"{name} emitted SVG without a numeric root height")
    return int(match.group(1))


@dataclass(frozen=True, slots=True)
class Trend(Region):
    """A line plot with optional axes, uncertainty ribbon and value inspection.

    ``data`` may be a long dataframe with one row per point. ``x``, ``y``, ``lower`` and
    ``upper`` then name its columns::

        Trend(data=df, x="month", y="revenue", lower="lo", upper="hi")

    Its rows may come in any order: they are sorted by ``x``. A missing or repeated ``x``
    is refused, so filter to one series or aggregate first. A missing ``y`` is a gap; an
    infinite value, or a lower bound above its upper, is refused.
    Numeric columns are read as floats, so a custom ``fmt`` receives a float.
    Without ``data`` they are sequences, drawn in the order given.

    ``x`` holds numbers, or dates, datetimes or numpy times, which give the plot a date
    axis and date tooltips::

        Trend(x=[date(2026, 1, 1), date(2026, 2, 1)], y=[1.0, 1.2])

    With dates, ``x_domain`` and x-axis ``annotations`` must hold dates too. Times with
    a time zone are placed and labelled in UTC and cannot be mixed with times without
    one; a plain ``date`` means midnight on the plot's axis and fits beside either.
    ``temporal=True`` says that numbers in ``x`` are seconds since 1970; dates may then
    stand beside them.

    An omitted ``x_domain`` spans ``x``. An omitted ``domain`` spans ``y``, ``lower``,
    ``upper`` and ``ref``, plus 8% padding. Both also span annotations with
    ``affect_domain=True``. The rules of ``Events`` never widen a range. A ``Decimal`` in
    ``x_domain``, ``domain``, ``ref`` or an annotation's position is read as a float.
    Ranges are worked out when the card is drawn, so a copy made with `dataclasses.replace` fits
    its own values.

    ``tooltip=Tooltip()`` enables passive observation metadata. Extras are
    ``Tooltip(fields=...)`` naming columns of ``data``, or without a dataframe,
    aligned ``TooltipValues``. Activate the composed card HTML explicitly with
    ``interactive_html``.

    The dataframe is read once, here: the region stores the sorted columns, the tooltip
    without its fields and their values as ``tooltip_values``, and resets ``data`` to
    None. To give a copy another dataframe with `dataclasses.replace`, name its columns
    again; if the tooltip had fields, also pass ``tooltip`` again and
    ``tooltip_values=()``.
    """

    x: Sequence[float | date] | str
    y: Sequence[float | None] | str
    x_domain: tuple[float | date, float | date] | None = None
    domain: tuple[float, float] | None = None
    lower: Sequence[float | None] | str | None = None
    upper: Sequence[float | None] | str | None = None
    ref: float | None = None
    fmt: Format = _DEFAULT_FORMAT
    axis_fmt: Format | TimeFormat | None = None
    temporal: bool = False
    direction: Direction = "higher_is_better"
    role: Role | None = None
    height: int = 30
    show_axis: bool = True
    axis_height: int = 22
    show_endpoint: bool = True
    endpoint_width: int = 44
    inset: int = 3
    annotations: Sequence[ResolvedAnnotation] = ()
    show_y_axis: bool = False
    y_axis_fmt: Format | None = None
    tooltip: Tooltip | None = None
    tooltip_values: Sequence[TooltipValues] = ()
    data: IntoDataFrame | None = None

    def __post_init__(self) -> None:
        """Canonicalize and validate all intrinsic region inputs."""
        if self.data is None:
            refuse_column_names(
                name="Trend", x=self.x, y=self.y, lower=self.lower, upper=self.upper
            )
            refuse_tooltip_fields(self.tooltip, name="Trend")
        else:
            self._read_data()
        x = _canonical(self.x, name="Trend.x")
        y = _canonical(self.y, name="Trend.y")
        annotations = _canonical(self.annotations, name="Trend.annotations")
        _set(self, "x", x)
        _set(self, "y", y)
        _set(self, "annotations", annotations)
        _set(self, "tooltip_values", _canonical(self.tooltip_values, name="Trend.tooltip_values"))
        _validate_plot_tooltip(self.tooltip, self.tooltip_values, size=len(x))
        if self.lower is not None:
            lower = _canonical(self.lower, name="Trend.lower")
            _set(self, "lower", lower)
        if self.upper is not None:
            upper = _canonical(self.upper, name="Trend.upper")
            _set(self, "upper", upper)

        if not x:
            raise SpecError("Trend.x must not be empty")
        if len(x) != len(y):
            raise SpecError("Trend.x and Trend.y must have the same length")
        _validate_series(x, name="Trend.x", allow_missing=False, allow_dates=True)
        _validate_series(y, name="Trend.y", allow_missing=True)
        if not any(not is_missing(cast(float | None, value)) for value in y):
            raise SpecError("Trend must have at least one drawable point")

        ribbon_lower = cast("Sequence[float | None] | None", self.lower)
        ribbon_upper = cast("Sequence[float | None] | None", self.upper)
        if (ribbon_lower is None) != (ribbon_upper is None):
            raise SpecError("Trend.lower and Trend.upper must be provided together")
        if ribbon_lower is not None and ribbon_upper is not None:
            if len(ribbon_lower) != len(x) or len(ribbon_upper) != len(x):
                raise SpecError("Trend.lower and Trend.upper must match Trend.x length")
            _validate_series(ribbon_lower, name="Trend.lower", allow_missing=True)
            _validate_series(ribbon_upper, name="Trend.upper", allow_missing=True)
            for index, (lower, upper) in enumerate(zip(ribbon_lower, ribbon_upper, strict=True)):
                if is_missing(lower) or is_missing(upper):
                    continue
                if cast(float, lower) > cast(float, upper):
                    raise SpecError(f"Trend.lower[{index}] must not exceed Trend.upper[{index}]")

        if self.x_domain is not None:
            x_domain = as_float_range(_canonical(self.x_domain, name="Trend.x_domain"))
            _set(self, "x_domain", _canonical_x_domain(x_domain, name="Trend.x_domain"))
        if self.domain is not None:
            domain = as_float_range(_canonical(self.domain, name="Trend.domain"))
            _set(self, "domain", _canonical_domain(domain, name="Trend.domain"))
        _set(self, "ref", as_float(self.ref))
        _require_finite_number(self.ref, name="Trend.ref", optional=True)
        _require_callable(self.fmt, name="Trend.fmt")
        _require_callable(self.axis_fmt, name="Trend.axis_fmt", optional=True)
        _require_callable(self.y_axis_fmt, name="Trend.y_axis_fmt", optional=True)
        _require_bool(self.temporal, name="Trend.temporal")
        _require_member(self.direction, _DIRECTIONS, name="Trend.direction")
        if self.role is not None:
            _require_member(self.role, _ROLES, name="Trend.role")
        _require_positive_int(self.height, name="Trend.height")
        _require_bool(self.show_axis, name="Trend.show_axis")
        _require_bool(self.show_y_axis, name="Trend.show_y_axis")
        _require_bool(self.show_endpoint, name="Trend.show_endpoint")
        _require_positive_int(self.axis_height, name="Trend.axis_height")
        _require_positive_int(self.endpoint_width, name="Trend.endpoint_width")
        _require_positive_int(self.inset, name="Trend.inset")
        for index, annotation in enumerate(annotations):
            if not isinstance(annotation, (ResolvedRule, ResolvedBand)):
                raise SpecError(f"Trend.annotations[{index}] must be a resolved annotation")
        self._place()

    def _read_data(self) -> None:
        """Replace the column names and tooltip fields with the dataframe's sorted values."""
        (line,), tooltip = read_lines(
            self.data,
            name="Trend",
            x=self.x,
            y=self.y,
            lower=self.lower,
            upper=self.upper,
            tooltip=self.tooltip,
            tooltip_values=_canonical(self.tooltip_values, name="Trend.tooltip_values"),
        )
        for name in ("x", "y", "lower", "upper", "tooltip_values"):
            _set(self, name, getattr(line, name))
        _set(self, "tooltip", tooltip)
        _set(self, "data", None)

    def _place(self) -> PlacedX:
        """Turn dates into positions, refusing x values and markers that cannot share an axis."""
        return place_x(
            (self.x,), self.x_domain, self.annotations, name="Trend", temporal=self.temporal
        )

    def resolve(self, *, width: int, theme: Theme, chrome: CardChrome) -> tuple[InlineSvg, ...]:
        """Render the sparkline and, when requested, its shared x-axis."""
        del chrome
        placed = self._place()
        x = placed.xs[0]
        y = cast("Sequence[float | None]", self.y)
        ribbon_lower = cast("Sequence[float | None] | None", self.lower)
        ribbon_upper = cast("Sequence[float | None] | None", self.upper)
        x_domain, domain = fit_ranges(
            placed,
            chain(y, ribbon_lower or (), ribbon_upper or ()),
            ref=self.ref,
            domain=self.domain,
        )
        y_axis_gutter = (
            _sparkline_y_axis_gutter((domain,), self.y_axis_fmt or self.fmt)
            if self.show_y_axis
            else 0.0
        )
        horizontal_span = (
            width
            - (self.endpoint_width if self.show_endpoint else 0)
            - y_axis_gutter
            - 2 * self.inset
        )
        if horizontal_span < 1:
            raise SpecError(
                "Trend horizontal projection span must be at least 1 pixel: "
                f"width ({width}) - endpoint_width "
                f"({self.endpoint_width if self.show_endpoint else 0}) - "
                f"y_axis_gutter ({y_axis_gutter:.2f}) - 2*inset ({2 * self.inset}) "
                f"= {horizontal_span:.2f}; use a compact y_axis_fmt or increase width."
            )
        vertical_span = self.height - 2 * self.inset
        if vertical_span < 1:
            raise SpecError(
                "Trend vertical projection span must be at least 1 pixel: "
                f"height ({self.height}) - 2*inset ({2 * self.inset}) = {vertical_span}"
            )
        ranges: tuple[tuple[Axis, tuple[float, float], object], ...] = (
            ("x", x_domain, self.x_domain or x_domain),
            ("y", domain, self.domain or domain),
        )
        for axis, (low, high), given_domain in ranges:
            for given, position in zip(
                domain_values(self.annotations, axis=axis),
                domain_values(placed.annotations, axis=axis),
                strict=True,
            ):
                if not low <= position <= high:
                    raise SpecError(
                        f"Trend annotation position {given!r} on {axis}-axis lies "
                        f"outside domain {given_domain!r}; widen the {axis}-domain."
                    )

        if self.role is not None:
            role: Role = self.role
        elif ribbon_lower is None:
            role = "neutral"
        else:
            if ribbon_upper is None:
                raise SpecError("Trend.lower and Trend.upper must be provided together")
            role = "neutral"
            for index in range(len(x) - 1, -1, -1):
                if is_missing(x[index]) or is_missing(y[index]):
                    continue
                lower_value = (
                    None if is_missing(ribbon_lower[index]) else cast(float, ribbon_lower[index])
                )
                upper_value = (
                    None if is_missing(ribbon_upper[index]) else cast(float, ribbon_upper[index])
                )
                role = role_for(lower_value, upper_value, self.ref, self.direction)
                break

        if ribbon_lower is None:
            lower: Sequence[float | None] = (None,) * len(y)
            upper: Sequence[float | None] = (None,) * len(y)
        else:
            if ribbon_upper is None:
                raise SpecError("Trend.lower and Trend.upper must be provided together")
            lower = ribbon_lower
            upper = ribbon_upper
        spark_svg = sparkline_bar(
            x,
            y,
            lower,
            upper,
            x_domain=x_domain,
            domain=domain,
            ref=self.ref,
            color=theme.color(role),
            fmt=self.fmt,
            show_y_axis=self.show_y_axis,
            y_axis_fmt=self.y_axis_fmt,
            _y_axis_gutter=y_axis_gutter,
            width=width,
            height=self.height,
            inset=self.inset,
            show_endpoint=self.show_endpoint,
            endpoint_width=self.endpoint_width,
            annotations=placed.annotations,
            theme=theme,
            tooltip=_resolved_tooltip(self.tooltip, self.fmt, temporal=placed.temporal),
            tooltip_values=self.tooltip_values,
        )
        spark = InlineSvg(spark_svg, width=width, height=self.height)
        if not self.show_axis:
            return (spark,)

        axis_fmt = self.axis_fmt
        if axis_fmt is None:
            axis_fmt = DateAxis() if placed.temporal else Number()
        axis_svg = sparkline_axis(
            x_domain=x_domain,
            fmt=axis_fmt,
            theme=theme,
            temporal=placed.temporal,
            width=width,
            height=self.axis_height,
            inset=self.inset,
            show_endpoint=self.show_endpoint,
            endpoint_width=self.endpoint_width,
            _x_gutter=y_axis_gutter,
        )
        axis = InlineSvg(axis_svg, width=width, height=_svg_height(axis_svg, name="Trend axis"))
        return (spark, axis)


@dataclass(frozen=True, slots=True)
class Interval(Region):
    """A forest interval bar with optional shared x-axis and value inspection.

    ``tooltip_values`` holds length-one measures and requires ``tooltip``.
    The card remains passive until its HTML is composed with ``interactive_html``.
    """

    estimate: float
    lower: float
    upper: float
    domain: tuple[float, float]
    ref: float = 0.0
    fmt: Format = _DEFAULT_FORMAT
    direction: Direction = "higher_is_better"
    role: Role | None = None
    height: int = 18
    show_axis: bool = True
    axis_height: int = 22
    inset: int = 3
    margin: int = 0
    tooltip: Tooltip | None = None
    tooltip_values: Sequence[TooltipValues] = ()

    def __post_init__(self) -> None:
        """Validate all intrinsic interval inputs."""
        _set(
            self, "tooltip_values", _canonical(self.tooltip_values, name="Interval.tooltip_values")
        )
        _validate_plot_tooltip(self.tooltip, self.tooltip_values, size=1)
        _set(self, "domain", _canonical_domain(self.domain, name="Interval.domain"))
        _require_finite_number(self.estimate, name="Interval.estimate")
        _require_finite_number(self.lower, name="Interval.lower")
        _require_finite_number(self.upper, name="Interval.upper")
        if self.lower > self.upper:
            raise SpecError("Interval.lower must not exceed Interval.upper")
        _require_finite_number(self.ref, name="Interval.ref")
        _require_callable(self.fmt, name="Interval.fmt")
        _require_member(self.direction, _DIRECTIONS, name="Interval.direction")
        if self.role is not None:
            _require_member(self.role, _ROLES, name="Interval.role")
        _require_positive_int(self.height, name="Interval.height")
        _require_bool(self.show_axis, name="Interval.show_axis")
        _require_positive_int(self.axis_height, name="Interval.axis_height")
        _require_positive_int(self.inset, name="Interval.inset")
        _require_nonnegative_int(self.margin, name="Interval.margin")
        if self.margin != 0 and self.margin <= self.inset:
            raise SpecError(
                f"Interval.margin ({self.margin}) must be 0 or strictly greater than "
                f"Interval.inset ({self.inset})"
            )

    def resolve(self, *, width: int, theme: Theme, chrome: CardChrome) -> tuple[InlineSvg, ...]:
        """Render the forest bar and, when requested, its shared x-axis."""
        del chrome
        horizontal_span = width - 2 * (self.margin + self.inset)
        if horizontal_span < 1:
            raise SpecError(
                "Interval horizontal projection span must be at least 1 pixel: "
                f"width ({width}) - 2*(margin ({self.margin}) + inset ({self.inset})) "
                f"= {horizontal_span}"
            )
        role = self.role or role_for(self.lower, self.upper, self.ref, self.direction)
        bar_svg = forest_bar(
            self.estimate,
            self.lower,
            self.upper,
            domain=self.domain,
            ref=self.ref,
            color=theme.color(role),
            theme=theme,
            width=width,
            height=self.height,
            inset=self.inset,
            margin=self.margin,
            tooltip=_resolved_tooltip(self.tooltip, self.fmt),
            tooltip_values=self.tooltip_values,
        )
        bar = InlineSvg(bar_svg, width=width, height=self.height)
        if not self.show_axis:
            return (bar,)
        axis_svg = forest_axis(
            domain=self.domain,
            ref=self.ref,
            fmt=self.fmt,
            theme=theme,
            width=width,
            height=self.axis_height,
            inset=self.inset,
            margin=self.margin,
        )
        axis = InlineSvg(axis_svg, width=width, height=_svg_height(axis_svg, name="Interval axis"))
        return (bar, axis)


@dataclass(frozen=True, slots=True)
class QuantileDotplot(Region):
    """Equal-mass uncertainty dots with a matching axis and legend.

    Supply equal-weight samples or ordered midpoint quantiles; intervals alone
    cannot determine the distribution. Source arrays are snapshotted. The
    default is 20 inverse empirical quantiles for samples; precomputed values
    determine their own count. Off-scale representatives retain their denominator.
    ``gradient=True`` colours original values with ``theme.dotplot_palette``
    instead of ``role``. Pass a common ``color_domain`` to compare separate
    cards; it defaults to this region's domain and is snapshotted when supplied.
    """

    domain: tuple[float, float]
    samples: Sequence[float] | None = None
    quantiles: Sequence[float] | None = None
    dot_count: int | None = None
    ref: float = 0.0
    dot_size: float = 6.0
    height: int | None = None
    inset: int = 5
    fmt: Format = _DEFAULT_FORMAT
    role: Role | None = None
    show_axis: bool = True
    show_legend: bool = True
    annotations: Sequence[ResolvedAnnotation] = ()
    gradient: bool = False
    color_domain: tuple[float, float] | None = None
    _values: DotValues = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Validate and snapshot intrinsic input, before card width is known."""
        values = prepare_dots(
            samples=self.samples,
            quantiles=self.quantiles,
            dot_count=self.dot_count,
            context="QuantileDotplot",
        )
        _set(self, "_values", values)
        if self.samples is not None:
            _set(self, "samples", tuple(self.samples))
        if self.quantiles is not None:
            _set(self, "quantiles", tuple(self.quantiles))
        _set(self, "domain", _canonical_domain(self.domain, name="QuantileDotplot.domain"))
        colors = _dotplot_color_domain(self.gradient, self.color_domain, self.domain)
        if self.color_domain is not None:
            _set(self, "color_domain", colors)
        _require_finite_number(self.ref, name="QuantileDotplot.ref")
        _require_finite_number(self.dot_size, name="QuantileDotplot.dot_size")
        if self.dot_size <= 0:
            raise SpecError("QuantileDotplot.dot_size must be positive")
        _require_nonnegative_int(self.inset, name="QuantileDotplot.inset")
        if self.height is not None:
            _require_positive_int(self.height, name="QuantileDotplot.height")
        _require_callable(self.fmt, name="QuantileDotplot.fmt")
        if self.role is not None:
            _require_member(self.role, _ROLES, name="QuantileDotplot.role")
        _require_bool(self.show_axis, name="QuantileDotplot.show_axis")
        _require_bool(self.show_legend, name="QuantileDotplot.show_legend")
        marks = _canonical(self.annotations, name="QuantileDotplot.annotations")
        if any(not isinstance(m, (ResolvedRule, ResolvedBand)) or m.axis != "x" for m in marks):
            raise SpecError("QuantileDotplot requires resolved x annotations")
        refuse_date_marks(cast("tuple[ResolvedAnnotation, ...]", marks), name="QuantileDotplot")
        _set(self, "annotations", marks)

    def resolve(self, *, width: int, theme: Theme, chrome: CardChrome) -> tuple[InlineSvg, ...]:
        """Resolve through the shared SVG geometry with exact measured heights."""
        del chrome
        row = _prepare_dotplot_row(
            self._values,
            domain=self.domain,
            ref=self.ref,
            width=width,
            dot_size=self.dot_size,
            inset=self.inset,
        )
        height = row.automatic_height if self.height is None else self.height
        svg = _render_dotplot_row(
            row,
            domain=self.domain,
            ref=self.ref,
            color=theme.color(self.role or "neutral"),
            theme=theme,
            width=width,
            height=height,
            dot_size=self.dot_size,
            inset=self.inset,
            annotations=self.annotations,
            color_domain=_dotplot_color_domain(self.gradient, self.color_domain, self.domain),
        )
        bar = InlineSvg(svg, width=width, height=height)
        if self._values.dot_count is None or not (self.show_axis or self.show_legend):
            return (bar,)
        footer = quantile_dotplot_axis(
            domain=self.domain,
            ref=self.ref,
            dot_count=self._values.dot_count,
            fmt=self.fmt,
            theme=theme,
            width=width,
            dot_size=self.dot_size,
            inset=self.inset,
            show_axis=self.show_axis,
            show_legend=self.show_legend,
            gradient=self.gradient,
            color_domain=self.color_domain,
        )
        return (
            bar,
            InlineSvg(
                footer, width=width, height=_svg_height(footer, name="QuantileDotplot axis")
            ),
        )


@dataclass(frozen=True, slots=True)
class Waterfall(Region):
    """A waterfall plot of steps chaining to a total, drawn at the card's width.

    Takes the keywords of `coeftable.plots.waterfall` except ``theme`` and ``width``,
    which the card supplies, and renders exactly what it renders. Invalid entries
    raise here, before the card is built. ``observed_total`` is a single number;
    per-draw observed totals are not accepted. ``tooltip_values`` holds one value per
    `Step`, in input order or as a mapping of step label to value, and requires
    ``tooltip``. A mapping is matched once, here: to give a copy other steps with
    `dataclasses.replace`, pass ``tooltip_values`` again.

    ``data`` may instead be a long dataframe::

        Waterfall(df, label="driver", value="contribution")

    It is read through these keywords:

    - ``label``: column of step names; one row per step, or one per step and draw.
    - ``value``: column of changes; one row per step.
    - ``interval``: columns ``(lower, upper)``, with ``value``; one row per step.
    - ``samples``: column of draws, instead of ``value``; one row per step and draw.
    - ``draw``: column, or tuple of columns, identifying each draw of ``samples``.
    - ``subtotals``: subtotal label to the step it follows, for either row shape.

    ``tooltip`` may then have fields, which name columns with one row per step. The
    dataframe is read once, here: the region stores the resulting entries, tooltip and
    tooltip values, and resets these keywords to None. To give a copy another dataframe
    with `dataclasses.replace`, name its columns again; if the tooltip has fields, also
    pass ``tooltip`` and ``tooltip_values`` again, or the copy keeps the first
    dataframe's values.
    """

    data: Sequence[Step | Subtotal] | IntoDataFrame
    observed_total: float | None = None
    residual_label: str = "Unexplained"
    total_interval: tuple[float, float] | None = None
    total_label: str = "Total change"
    start: Level | None = None
    orientation: Literal["horizontal", "vertical"] = "horizontal"
    order: Literal["given", "magnitude"] = "given"
    max_steps: int | None = None
    ci: float = 0.90
    ci_label: str | None = None
    fmt: Format = _DEFAULT_FORMAT
    direction: Direction = "higher_is_better"
    domain: tuple[float, float] | None = None
    height: int | None = None
    tooltip: Tooltip | None = None
    tooltip_values: Sequence[TooltipValues] = ()
    label: str | None = None
    value: str | None = None
    interval: tuple[str, str] | None = None
    samples: str | None = None
    draw: str | tuple[str, ...] | None = None
    subtotals: Mapping[str, str] | None = None
    _layout: WaterfallLayout = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Snapshot the entries and lay them out, so invalid input fails here."""
        inputs = step_inputs(
            self.data,
            name="Waterfall",
            label=self.label,
            value=self.value,
            interval=self.interval,
            samples=self.samples,
            draw=self.draw,
            subtotals=self.subtotals,
            tooltip=self.tooltip,
            tooltip_values=self.tooltip_values,
        )
        entries = cast(
            "tuple[Step | Subtotal, ...]", _canonical(inputs.data, name="Waterfall.data")
        )
        _set(self, "data", entries)
        _set(self, "tooltip", inputs.tooltip)
        for name in ("label", "value", "interval", "samples", "draw", "subtotals"):
            _set(self, name, None)
        extras = cast(
            "tuple[TooltipValues, ...]",
            _canonical(inputs.tooltip_values, name="Waterfall.tooltip_values"),
        )
        layout, extras = _emitter_layout(
            entries,
            name="Waterfall",
            tooltip_values=extras,
            observed_total=self.observed_total,
            residual_label=self.residual_label,
            total_interval=self.total_interval,
            total_label=self.total_label,
            start=self.start,
            orientation=self.orientation,
            order=self.order,
            max_steps=self.max_steps,
            ci=self.ci,
            ci_label=self.ci_label,
            fmt=self.fmt,
            direction=self.direction,
            domain=self.domain,
            height=self.height,
        )
        _set(self, "_layout", layout)
        _set(self, "tooltip_values", extras)
        steps = sum(isinstance(entry, Step) for entry in entries)
        _validate_plot_tooltip(self.tooltip, self.tooltip_values, size=steps)
        for name in ("total_interval", "domain"):
            value = getattr(self, name)
            if value is not None:
                _set(self, name, tuple(value))

    def resolve(self, *, width: int, theme: Theme, chrome: CardChrome) -> tuple[InlineSvg, ...]:
        """Render the waterfall at the card's width."""
        del chrome
        svg = render_waterfall(
            self._layout,
            orientation=self.orientation,
            fmt=self.fmt,
            theme=theme,
            width=width,
            height=self.height,
            tooltip=_resolved_tooltip(self.tooltip, self.fmt),
            tooltip_values=self.tooltip_values,
        )
        return (InlineSvg(svg, width=width, height=_svg_height(svg, name="Waterfall")),)


@dataclass(frozen=True, slots=True)
class GroupedWaterfall(Region):
    """Several waterfalls on one axis, coloured by group, drawn at the card's width.

    Takes the keywords of `coeftable.plots.waterfall_multi` except ``theme`` and
    ``width``, which the card supplies, and renders exactly what it renders::

        GroupedWaterfall(df, label="driver", value="change", series="period")

    ``data`` may instead map each group's name to its `Step` and `Subtotal` entries.
    Invalid input raises here, before the card is built.

    A dataframe is read once, here: the region stores each group's entries and its
    tooltip fields' values, and resets the column keywords to None. A copy made with
    `dataclasses.replace` keeps them; to give it another dataframe, name its columns, and
    the tooltip with its fields, again.
    """

    data: Mapping[Any, Sequence[Step | Subtotal]] | IntoDataFrame
    label: str | None = None
    value: str | None = None
    series: str | None = None
    interval: tuple[str, str] | None = None
    samples: str | None = None
    draw: str | tuple[str, ...] | None = None
    subtotals: Mapping[str, str] | None = None
    series_colors: Mapping[Any, str] | None = None
    observed_total: Mapping[Any, float] | None = None
    residual_label: str = "Unexplained"
    total_label: str = "Total change"
    orientation: Literal["horizontal", "vertical"] = "horizontal"
    order: Literal["given", "magnitude"] = "given"
    max_steps: int | None = None
    ci: float = 0.90
    ci_label: str | None = None
    fmt: Format = _DEFAULT_FORMAT
    domain: tuple[float, float] | None = None
    height: int | None = None
    tooltip: Tooltip | None = None
    # The stored data with its fields' values. A copy passes both on, and uses the values
    # only while it still has that data.
    _read: tuple[object, Sequence[Sequence[TooltipValues]]] = field(default=(None, ()), repr=False)
    _layout: GroupedLayout = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Snapshot the entries and lay them out, so invalid input fails here."""
        inputs = grouped_step_inputs(
            self.data,
            name="GroupedWaterfall",
            series=self.series,
            label=self.label,
            value=self.value,
            interval=self.interval,
            samples=self.samples,
            draw=self.draw,
            subtotals=self.subtotals,
            tooltip=self.tooltip,
        )
        read_from, extras = self._read
        if self.data is not read_from:
            extras = inputs.tooltip_values
        groups = inputs.groups
        if isinstance(groups, Mapping):
            groups = MappingProxyType(
                {
                    group: cast(
                        "tuple[Step | Subtotal, ...]",
                        _canonical(entries, name=f"GroupedWaterfall: group {group!r}"),
                    )
                    for group, entries in groups.items()
                }
            )
        layout = _grouped_layout(
            groups,
            name="GroupedWaterfall",
            series_colors=self.series_colors,
            observed_total=self.observed_total,
            residual_label=self.residual_label,
            total_label=self.total_label,
            orientation=self.orientation,
            order=self.order,
            max_steps=self.max_steps,
            ci=self.ci,
            ci_label=self.ci_label,
            fmt=self.fmt,
            domain=self.domain,
            height=self.height,
        )
        _set(self, "data", groups)
        _set(self, "tooltip", inputs.tooltip)
        _set(self, "_read", (groups, tuple(extras)))
        _set(self, "_layout", layout)
        for name in ("label", "value", "series", "interval", "samples", "draw", "subtotals"):
            _set(self, name, None)
        for name in ("series_colors", "observed_total"):
            value = getattr(self, name)
            if value is not None:
                _set(self, name, MappingProxyType(dict(value)))
        if self.domain is not None:
            _set(self, "domain", tuple(self.domain))

    def resolve(self, *, width: int, theme: Theme, chrome: CardChrome) -> tuple[InlineSvg, ...]:
        """Render the waterfalls at the card's width."""
        del chrome
        with _naming("GroupedWaterfall"):
            svg = render_waterfalls(
                self._layout,
                colors=group_colors(self._layout.names, self.series_colors, theme),
                orientation=self.orientation,
                fmt=self.fmt,
                theme=theme,
                width=width,
                height=self.height,
                tooltip=self.tooltip,
                tooltip_values=self._read[1],
            )
        return (InlineSvg(svg, width=width, height=_svg_height(svg, name="GroupedWaterfall")),)


def _validate_plot_tooltip(
    tooltip: Tooltip | None, fields: Sequence[TooltipValues], *, size: int
) -> None:
    """Validate direct region bindings without evaluating formatters twice."""
    if fields and tooltip is None:
        raise SpecError("TooltipValues require an enabled Tooltip.")
    if tooltip is not None and tooltip.fields:
        raise SpecError("Regions require TooltipValues, not unresolved Tooltip.fields.")
    for extra in fields:
        _require_positional(extra, context="Region tooltip")
        if not isinstance(extra, TooltipValues) or len(extra.values) != size:
            raise SpecError("Region tooltip values must align with plot observations.")
