"""Turn a long dataframe into the inputs that waterfalls take by hand."""

from __future__ import annotations

import math
from collections.abc import Hashable, Iterable, Mapping, Sequence
from dataclasses import replace
from typing import Any, NamedTuple, cast

import narwhals as nw
from narwhals.typing import IntoDataFrame

from coeftable.errors import SpecError, missing_columns
from coeftable.format import coerce_numeric, is_missing
from coeftable.tooltips import Tooltip, TooltipValues, _field_values
from coeftable.waterfall import Step, Subtotal


class StepInputs(NamedTuple):
    """Waterfall inputs with every dataframe column already read.

    Attributes
    ----------
    data
        The entries to draw.
    tooltip
        The caller's tooltip, without `fields` once they are resolved.
    tooltip_values
        The fields' values, then the caller's own.
    """

    data: Sequence[Step | Subtotal]
    tooltip: Tooltip | None
    tooltip_values: Sequence[TooltipValues]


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


def _require_columns(frame: nw.DataFrame[Any], names: Iterable[str]) -> None:
    """Refuse names that are not columns of `frame`."""
    available = frame.columns
    missing = [column for column in dict.fromkeys(names) if column not in available]
    if missing:
        index = nw.maybe_get_index(frame)
        raise missing_columns(
            missing, available, index_names=() if index is None else tuple(index.names)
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


def aligned_draws[Key: Hashable](
    rows: Iterable[tuple[Key, Hashable, float]], *, name: str, what: str
) -> dict[Key, tuple[float, ...]]:
    """Line up every key's draws by draw id.

    Parameters
    ----------
    rows
        ``(key, draw id, value)`` in any order.
    name
        The surface to name in errors.
    what
        What a key is, for errors, e.g. ``"step"``.

    Returns
    -------
    dict
        Each key's draws, all in the order of the first key's ids.

    Raises
    ------
    SpecError
        When a key repeats a draw id or lacks one that another key has.
    """
    table: dict[Key, dict[Hashable, float]] = {}
    for key, draw, value in rows:
        cell = table.setdefault(key, {})
        if draw in cell:
            raise SpecError(f"{name}: {what} {key!r} has draw {draw!r} more than once")
        cell[draw] = value
    first = next(iter(table), None)
    if first is None:
        return {}
    reference = table[first]
    for key, cell in table.items():
        if cell.keys() == reference.keys():
            continue
        for short, held, expected in ((key, cell, reference), (first, reference, cell)):
            absent = [draw for draw in expected if draw not in held]
            if absent:
                shown = ", ".join(repr(draw) for draw in absent[:3])
                raise SpecError(
                    f"{name}: {what} {short!r} is missing draw{'s' if len(absent) > 1 else ''} "
                    f"{shown} ({len(absent)} of {len(expected)})"
                )
    return {key: tuple(cell[draw] for draw in reference) for key, cell in table.items()}


def _check_keywords(
    *,
    name: str,
    label: str | None,
    value: str | None,
    interval: tuple[str, str] | None,
    samples: str | None,
    draw: str | tuple[str, ...] | None,
    subtotals: Mapping[str, str] | None,
    fields: bool,
) -> None:
    """Refuse column keywords that do not describe one shape of step rows."""
    if label is None:
        raise SpecError(f"{name}: a dataframe needs label, the column of step names")
    if (value is None) == (samples is None):
        raise SpecError(f"{name}: a dataframe needs exactly one of value or samples")
    if samples is None:
        if draw is not None:
            raise SpecError(f"{name}: draw identifies the rows of samples; value has none")
    else:
        if not draw:
            raise SpecError(f"{name}: samples needs draw, the column or columns of draw ids")
        if interval is not None:
            raise SpecError(f"{name}: interval goes with value; samples carry their own")
        if fields:
            raise SpecError(
                f"{name}: Tooltip fields need value; with samples a step has many rows"
            )
    if interval is not None and (isinstance(interval, str) or len(interval) != 2):
        raise SpecError(f"{name}: interval must name two columns, (lower, upper)")
    if subtotals is not None and not isinstance(subtotals, Mapping):
        raise SpecError(f"{name}: subtotals must be a mapping of subtotal label to step")


def _value_steps(
    frame: nw.DataFrame[Any],
    labels: Sequence[str],
    *,
    name: str,
    label: str,
    value: str,
    interval: tuple[str, str] | None,
) -> list[Step]:
    """Read one step per row."""
    values = _numbers(frame, value, name=name)
    bounds = None if interval is None else [_numbers(frame, end, name=name) for end in interval]
    seen: set[str] = set()
    steps: list[Step] = []
    for row, (step, change) in enumerate(zip(labels, values, strict=True)):
        if step in seen:
            raise SpecError(
                f"{name}: step {step!r} appears more than once in column {label!r}; "
                "aggregate to one row per step first"
            )
        seen.add(step)
        if change is None:
            raise SpecError(f"{name}: step {step!r} has a missing value in column {value!r}")
        ends = None
        if bounds is not None:
            low, high = bounds[0][row], bounds[1][row]
            if low is not None and high is not None:
                ends = (low, high)
            elif low is not None or high is not None:
                raise SpecError(
                    f"{name}: step {step!r} has only one end of its interval; "
                    "supply both ends or neither"
                )
        try:
            steps.append(Step(step, change, interval=ends))
        except SpecError as error:
            source = (
                f"interval columns {interval}" if math.isfinite(change) else f"column {value!r}"
            )
            raise SpecError(f"{name}: {error}; check {source}") from error
    return steps


def _draw_steps(
    frame: nw.DataFrame[Any],
    labels: Sequence[str],
    *,
    name: str,
    samples: str,
    draw: Sequence[str],
) -> list[Step]:
    """Read one step per label, its draws matched to the other steps' by id."""
    columns = [frame.get_column(column) for column in draw]
    for column in columns:
        row = _first_missing(column)
        if row is not None:
            raise SpecError(
                f"{name}: step {labels[row]!r} has a missing draw id in column {column.name!r}"
            )
    ids: Sequence[Hashable] = columns[0].to_list()
    if len(columns) > 1:
        ids = list(zip(*(column.to_list() for column in columns), strict=True))
    values = _numbers(frame, samples, name=name)
    if None in values:
        row = values.index(None)
        raise SpecError(
            f"{name}: step {labels[row]!r} has a missing value in column {samples!r} "
            f"at draw {ids[row]!r}"
        )
    rows = zip(labels, ids, cast(list[float], values), strict=True)
    draws = aligned_draws(rows, name=name, what="step")
    try:
        return [Step(step, samples=values) for step, values in draws.items()]
    except SpecError as error:
        raise SpecError(f"{name}: {error}; check column {samples!r}") from error


def _with_subtotals(
    steps: Sequence[Step], subtotals: Mapping[str, str], *, name: str
) -> list[Step | Subtotal]:
    """Place each subtotal after the step it names."""
    after: dict[str, list[Subtotal]] = {step.label: [] for step in steps}
    for label, step in subtotals.items():
        if step not in after:
            raise SpecError(
                f"{name}: subtotals[{label!r}] names {step!r}, which is not a step; "
                f"the steps are {list(after)}"
            )
        try:
            after[step].append(Subtotal(label))
        except SpecError as error:
            raise SpecError(f"{name}: {error}") from error
    return [entry for step in steps for entry in (step, *after[step.label])]


def step_inputs(
    data: Sequence[Step | Subtotal] | IntoDataFrame,
    *,
    name: str,
    label: str | None,
    value: str | None,
    interval: tuple[str, str] | None,
    samples: str | None,
    draw: str | tuple[str, ...] | None,
    subtotals: Mapping[str, str] | None,
    tooltip: Tooltip | None,
    tooltip_values: Sequence[TooltipValues],
) -> StepInputs:
    """Read a waterfall's entries and tooltip values from a long dataframe.

    Anything that is not a dataframe is returned as it came, for the caller to check.

    Parameters
    ----------
    data
        Waterfall entries, or a dataframe with one row per step, or per step and draw.
    name
        The surface to name in errors.
    label, value, interval, samples, draw
        Column names, as `coeftable.plots.waterfall` takes them.
    subtotals
        Subtotal label to the step it follows.
    tooltip, tooltip_values
        The caller's tooltip, whose `fields` name columns of `data`, and extra values.

    Returns
    -------
    StepInputs
        The inputs to draw.

    Raises
    ------
    SpecError
        When the keywords do not fit the data, or a row is missing, repeated or not
        numeric.
    ColumnNotFoundError
        When a named column is absent.
    """
    frame = as_frame(data, name=name)
    if frame is None:
        keywords = {
            "label": label,
            "value": value,
            "interval": interval,
            "samples": samples,
            "draw": draw,
            "subtotals": subtotals,
        }
        used = [keyword for keyword, given in keywords.items() if given is not None]
        if used:
            raise SpecError(
                f"{name}: {', '.join(used)} can be used only with a dataframe; "
                "in a list, set them on the Step and Subtotal entries"
            )
        return StepInputs(cast("Sequence[Step | Subtotal]", data), tooltip, tooltip_values)

    fields = () if tooltip is None else tooltip.fields
    _check_keywords(
        name=name,
        label=label,
        value=value,
        interval=interval,
        samples=samples,
        draw=draw,
        subtotals=subtotals,
        fields=bool(fields),
    )
    label = cast(str, label)
    draws = (draw,) if isinstance(draw, str) else tuple(draw or ())
    named = (label, value, *(interval or ()), samples, *draws, *(f.source for f in fields))
    _require_columns(frame, (column for column in named if column is not None))

    names = frame.get_column(label)
    row = _first_missing(names)
    if row is not None:
        raise SpecError(f"{name}: label column {label!r} is missing a value in row {row}")
    labels = [str(step) for step in names.to_list()]
    if samples is None:
        steps = _value_steps(
            frame, labels, name=name, label=label, value=cast(str, value), interval=interval
        )
    else:
        steps = _draw_steps(frame, labels, name=name, samples=samples, draw=draws)
    if tooltip is not None and fields:
        extras = [_field_values(f, frame.get_column(f.source).to_list()) for f in fields]
        tooltip_values = (*extras, *tooltip_values)
        tooltip = replace(tooltip, fields=())
    entries = steps if subtotals is None else _with_subtotals(steps, subtotals, name=name)
    return StepInputs(entries, tooltip, tooltip_values)
