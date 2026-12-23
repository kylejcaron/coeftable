"""Turn a long dataframe into the inputs that waterfalls and driver trees take by hand."""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from dataclasses import replace
from datetime import date, datetime, time, timezone
from itertools import pairwise
from typing import Any, NamedTuple, cast

import narwhals as nw
from narwhals.typing import IntoDataFrame

from coeftable._columns import (
    _first_missing,
    _is_number,
    _numbers,
    _period_texts,
    _require_columns,
    as_frame,
)
from coeftable._points import _from_numpy, is_missing_x
from coeftable.errors import SpecError
from coeftable.tooltips import Tooltip, TooltipField, TooltipValues, _field_values
from coeftable.waterfall import Step, Subtotal

# Text whose order is time order, once every period has the same shape. The first line keeps
# out day, month, year without separators, such as 20012026 or 200126. The second keeps out
# times with a UTC offset, whose clock readings are not in time order.
_YEAR_FIRST = re.compile(
    r"(?!(19|20)(0[1-9]|1[0-2])((19|20)[0-9]{2}|1[3-9]|[2-9][0-9])(?![0-9]))"
    r"(?!.*[T :][0-9:.]+-)"
    r"(19|20)[0-9]{2}[0-9]*([-/ :T.][QW]?[0-9]+|[QW][0-9]+)*Z?"
)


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


class GroupedStepInputs(NamedTuple):
    """Grouped waterfall inputs with every dataframe column already read.

    Attributes
    ----------
    groups
        Each group's entries, by group value.
    tooltip
        The caller's tooltip, without `fields` once they are resolved.
    tooltip_values
        The fields' values for each group, in the groups' order; empty without fields.
    """

    groups: Mapping[Any, Sequence[Step | Subtotal]]
    tooltip: Tooltip | None
    tooltip_values: Sequence[Sequence[TooltipValues]]


class LevelInputs(NamedTuple):
    """Driver-tree inputs with every dataframe column already read.

    Attributes
    ----------
    series
        Levels in period order, by node id. Nodes without rows are left out.
    x
        The caller's coordinates, or 0, 1, ... with a dataframe.
    period_label
        Names a coordinate in `x`.
    samples
        Start and end draws by node id, or None.
    periods
        The dataframe's period at each coordinate in `x`, or None without a dataframe.
    """

    series: Mapping[str, Sequence[float]]
    x: Sequence[float]
    period_label: Callable[[float], str]
    samples: Mapping[str, tuple[Sequence[float], Sequence[float]]] | None
    periods: Sequence[Any] | None = None


def _draw_columns(draw: str | tuple[str, ...] | None) -> tuple[str, ...]:
    """Return the draw-id columns that `draw` names."""
    return (draw,) if isinstance(draw, str) else tuple(draw or ())


def aligned_draws[Key: Hashable](
    rows: Iterable[tuple[Key, Hashable, float]],
    *,
    name: str,
    what: str,
    draw: Sequence[str],
    split: Callable[[Key], tuple[Hashable, str]] = lambda key: (key, ""),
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
    draw
        The columns the draw ids came from.
    split
        Returns the part of a key that errors name, and text to end the message with.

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
    for key, draw_id, value in rows:
        cell = table.setdefault(key, {})
        if draw_id in cell:
            named, where = split(key)
            hint = (
                '; if ids repeat across chains, name both columns, e.g. draw=("chain", "draw")'
                if len(draw) == 1
                else ""
            )
            raise SpecError(
                f"{name}: {what} {named!r} has draw {draw_id!r} more than once{where}{hint}"
            )
        cell[draw_id] = value
    first = next(iter(table), None)
    if first is None:
        return {}
    reference = table[first]
    for key, cell in table.items():
        if cell.keys() == reference.keys():
            continue
        for short, held, expected in ((key, cell, reference), (first, reference, cell)):
            absent = [draw_id for draw_id in expected if draw_id not in held]
            if absent:
                shown = ", ".join(repr(draw_id) for draw_id in absent[:3])
                named, where = split(short)
                raise SpecError(
                    f"{name}: {what} {named!r} is missing draw{'s' if len(absent) > 1 else ''} "
                    f"{shown} ({len(absent)} of {len(expected)}){where}"
                )
    return {key: tuple(cell[draw_id] for draw_id in reference) for key, cell in table.items()}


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


def _draw_cells(
    frame: nw.DataFrame[Any],
    subject: Callable[[int], str],
    *,
    name: str,
    value: str,
    draw: Sequence[str],
) -> tuple[Sequence[Hashable], list[float]]:
    """Read every row's draw id and value, naming a row by `subject` when one is missing."""
    columns = [frame.get_column(column) for column in draw]
    for column in columns:
        row = _first_missing(column)
        if row is not None:
            raise SpecError(
                f"{name}: {subject(row)} has a missing draw id in column {column.name!r}"
            )
        try:
            set(column.to_list())
        except TypeError as error:
            raise SpecError(
                f"{name}: column {column.name!r} cannot hold draw ids: its values are lists or "
                "records; use a number or text column, or a tuple of columns"
            ) from error
    ids: Sequence[Hashable] = columns[0].to_list()
    if len(columns) > 1:
        ids = list(zip(*(column.to_list() for column in columns), strict=True))
    values = _numbers(frame, value, name=name)
    if None in values:
        row = values.index(None)
        raise SpecError(
            f"{name}: {subject(row)} has a missing value in column {value!r} at draw {ids[row]!r}"
        )
    return ids, cast(list[float], values)


def _draw_steps(
    frame: nw.DataFrame[Any],
    labels: Sequence[str],
    *,
    name: str,
    samples: str,
    draw: Sequence[str],
) -> list[Step]:
    """Read one step per label, its draws matched to the other steps' by id."""
    ids, values = _draw_cells(
        frame, lambda row: f"step {labels[row]!r}", name=name, value=samples, draw=draw
    )
    draws = aligned_draws(zip(labels, ids, values, strict=True), name=name, what="step", draw=draw)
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


class _StepColumns(NamedTuple):
    """The columns that a dataframe's steps are read from, once checked."""

    label: str
    value: str | None
    interval: tuple[str, str] | None
    samples: str | None
    draws: tuple[str, ...]
    fields: Sequence[TooltipField]


def _step_columns(
    frame: nw.DataFrame[Any],
    *,
    name: str,
    label: str | None,
    value: str | None,
    interval: tuple[str, str] | None,
    samples: str | None,
    draw: str | tuple[str, ...] | None,
    subtotals: Mapping[str, str] | None,
    tooltip: Tooltip | None,
    series: str | None = None,
) -> _StepColumns:
    """Check the column keywords, that the columns exist and that every row has a label."""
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
    draws = _draw_columns(draw)
    named = (series, label, value, *(interval or ()), samples, *draws, *(f.source for f in fields))
    _require_columns(frame, (column for column in named if column is not None), name=name)
    row = _first_missing(frame.get_column(label))
    if row is not None:
        raise SpecError(f"{name}: label column {label!r} is missing a value in row {row}")
    return _StepColumns(label, value, interval, samples, draws, fields)


def _read_steps(
    frame: nw.DataFrame[Any],
    columns: _StepColumns,
    subtotals: Mapping[str, str] | None,
    *,
    name: str,
) -> tuple[Sequence[Step | Subtotal], tuple[TooltipValues, ...]]:
    """Read one waterfall's entries, and its tooltip fields' values, from checked columns."""
    label, value, interval, samples, draws, fields = columns
    labels = [str(step) for step in frame.get_column(label).to_list()]
    if samples is None:
        steps = _value_steps(
            frame, labels, name=name, label=label, value=cast(str, value), interval=interval
        )
    else:
        steps = _draw_steps(frame, labels, name=name, samples=samples, draw=draws)
    extras = tuple(_field_values(f, frame.get_column(f.source).to_list()) for f in fields)
    entries = steps if subtotals is None else _with_subtotals(steps, subtotals, name=name)
    return entries, extras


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
                "in a list, set them on the Step and Subtotal entries; a pandas Series "
                "needs `.reset_index()` first"
            )
        return StepInputs(cast("Sequence[Step | Subtotal]", data), tooltip, tooltip_values)

    columns = _step_columns(
        frame,
        name=name,
        label=label,
        value=value,
        interval=interval,
        samples=samples,
        draw=draw,
        subtotals=subtotals,
        tooltip=tooltip,
    )
    entries, extras = _read_steps(frame, columns, subtotals, name=name)
    if tooltip is not None and extras:
        tooltip_values = (*extras, *tooltip_values)
        tooltip = replace(tooltip, fields=())
    return StepInputs(entries, tooltip, tooltip_values)


def grouped_step_inputs(
    data: Mapping[Any, Sequence[Step | Subtotal]] | IntoDataFrame,
    *,
    name: str,
    series: str | None,
    label: str | None,
    value: str | None,
    interval: tuple[str, str] | None,
    samples: str | None,
    draw: str | tuple[str, ...] | None,
    subtotals: Mapping[str, str] | None,
    tooltip: Tooltip | None,
) -> GroupedStepInputs:
    """Read several waterfalls' entries and tooltip values from a long dataframe.

    Anything that is not a dataframe is returned as it came, for the caller to check.

    Parameters
    ----------
    data
        Entries by group, or a dataframe with one row per group and step, or per group,
        step and draw.
    name
        The surface to name in errors.
    series
        Column of group values. Groups keep the order in which they first appear.
    label, value, interval, samples, draw, subtotals, tooltip
        As for `step_inputs`.

    Returns
    -------
    GroupedStepInputs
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
            "series": series,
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
                f"{name}: {', '.join(used)} can be used only with a dataframe; a mapping's keys "
                "name the groups, and its Step and Subtotal entries hold the rest; a pandas "
                "Series needs `.reset_index()` first"
            )
        if tooltip is not None and tooltip.fields:
            raise SpecError(f"{name}: Tooltip fields name columns, so they need a dataframe")
        return GroupedStepInputs(
            cast("Mapping[Any, Sequence[Step | Subtotal]]", data), tooltip, ()
        )

    if series is None:
        raise SpecError(f"{name}: a dataframe needs series, the column of group names")
    if series == label:
        raise SpecError(
            f"{name}: series and label both name column {series!r}; groups and steps must come "
            "from different columns"
        )
    columns = _step_columns(
        frame,
        name=name,
        label=label,
        value=value,
        interval=interval,
        samples=samples,
        draw=draw,
        subtotals=subtotals,
        tooltip=tooltip,
        series=series,
    )
    keys = frame.get_column(series)
    row = _first_missing(keys)
    if row is not None:
        raise SpecError(f"{name}: series column {series!r} is missing a value in row {row}")
    rows: dict[Any, list[int]] = {}
    try:
        for index, key in enumerate(keys.to_list()):
            rows.setdefault(key, []).append(index)
    except TypeError as error:
        raise SpecError(
            f"{name}: series column {series!r} cannot name groups: its values are lists or records"
        ) from error
    groups: dict[Any, Sequence[Step | Subtotal]] = {}
    extras: list[tuple[TooltipValues, ...]] = []
    for key, own in rows.items():
        groups[key], values = _read_steps(
            frame[own], columns, subtotals, name=f"{name}: group {key!r}"
        )
        extras.append(values)
    if tooltip is not None:
        tooltip = replace(tooltip, fields=())
    return GroupedStepInputs(groups, tooltip, extras if columns.fields else ())


def _fixed_offset(value: Any) -> Any:
    """Return a zone-aware time with its UTC offset fixed, and anything else as it came.

    Python compares two times in one zone by their clock readings, which repeat or go
    backwards when the clocks change; times with fixed offsets compare as instants.
    """
    if isinstance(value, datetime) and (offset := value.utcoffset()) is not None:
        return value.astimezone(timezone(offset))
    return value


def _node_rows(
    frame: nw.DataFrame[Any], nodes: Sequence[str], *, name: str, metric: str, x: str
) -> tuple[nw.DataFrame[Any], list[str], list[Any]]:
    """Return the rows of `nodes`, with each row's node and period."""
    metrics = frame.get_column(metric)
    row = _first_missing(metrics)
    if row is not None:
        raise SpecError(f"{name}: metric column {metric!r} is missing a value in row {row}")
    wanted = set(nodes)
    keep = [isinstance(node, str) and node in wanted for node in metrics.to_list()]
    frame = frame.filter(keep)
    names = frame.get_column(metric).to_list()
    if not names:
        raise SpecError(f"{name}: metric column {metric!r} has no rows for any of {list(nodes)}")
    periods = frame.get_column(x)
    row = _first_missing(periods)
    if row is not None:
        raise SpecError(f"{name}: period column {x!r} is missing a value for {names[row]!r}")
    return frame, names, [_fixed_offset(period) for period in periods.to_list()]


def _refuse_gaps(periods: Sequence[Any], starts: Sequence[Any], *, name: str, x: str) -> None:
    """Refuse sorted dates with a hole: noise estimates treat neighbours as one step apart."""
    gaps = [after - before for before, after in pairwise(starts)]
    if gaps and max(gaps) > 1.5 * min(gaps):
        widest = gaps.index(max(gaps))
        before, after = _period_texts(periods)[widest : widest + 2]
        raise SpecError(
            f"{name}: period column {x!r} has no rows between {before} and {after}, a longer "
            "gap than between its other dates; add the missing rows, or use a text or number "
            "column to treat the periods as consecutive"
        )


def _period_starts(column: nw.Series[Any], values: Sequence[Any]) -> Sequence[Any] | None:
    """Return each row's date or time, or None when the column does not hold them.

    Values that mix dates with times, or times with and without a time zone, have no
    common order, so they do not count.
    """
    if all(isinstance(value, date) for value in values):
        kinds = {(isinstance(v, datetime), getattr(v, "tzinfo", None) is None) for v in values}
        return values if len(kinds) == 1 else None
    if column.dtype != nw.Unknown or any(_is_number(value) for value in values):
        return None
    # A type without a name in narwhals, such as a pandas Period: use the dates it converts to.
    try:
        starts = column.cast(nw.Datetime).to_list()
    except (TypeError, ValueError, NotImplementedError):
        return None
    return starts if len(set(starts)) == len(set(values)) else None


def _declared_order(column: nw.Series[Any], *, name: str) -> Iterable[Any] | None:
    """Return the categories of an ordered category column in order, or None for any other."""
    dtype = column.dtype
    if isinstance(dtype, nw.Enum):
        return dtype.categories
    if dtype != nw.Categorical:
        return None
    # Narwhals reports an ordered Arrow dictionary as an unordered category.
    if column.implementation.is_pyarrow():
        # `to_arrow` would merge the chunks' dictionaries, hiding any disagreement.
        data = column.to_native()
    else:
        try:
            data = column.to_arrow()
        except (ImportError, TypeError, ValueError, NotImplementedError):
            # Without pyarrow, or with categories it cannot hold, this is no Arrow dictionary.
            return None
    if not data.type.ordered:
        return None
    orders = [chunk.dictionary.to_pylist() for chunk in getattr(data, "chunks", (data,))]
    if any(order != orders[0] for order in orders):
        raise SpecError(
            f"{name}: period column {column.name!r} combines ordered categories that differ, "
            "so they give no single order; give every part the same categories, or convert it "
            "to text and sort the rows by time"
        )
    return dict.fromkeys(orders[0])


def _ordered_periods(
    column: nw.Series[Any], values: Sequence[Any], *, name: str
) -> tuple[list[Any], bool]:
    """Return the distinct periods in order, and whether that is only the order of the rows."""
    starts = _period_starts(column, values)
    if starts is not None:
        start = dict(zip(values, starts, strict=True))
        periods = sorted(start, key=start.__getitem__)
        _refuse_gaps(periods, [start[period] for period in periods], name=name, x=column.name)
        return periods, False
    declared = _declared_order(column, name=name)
    if declared is not None:
        used = set(values)
        return [category for category in declared if category in used], False
    if all(_is_number(value) and math.isfinite(value) for value in values):
        return sorted(set(values)), False
    if all(isinstance(value, str) for value in values):
        periods = list(dict.fromkeys(values))
        shapes = {re.sub("[0-9]", "0", period) for period in periods}
        if len(shapes) == 1 and all(_YEAR_FIRST.fullmatch(period) for period in periods):
            return sorted(periods), False
        return periods, True
    raise SpecError(
        f"{name}: period column {column.name!r} must hold dates, timestamps, numbers or text, "
        "all of one kind; convert it to text"
    )


def _node_levels(
    frame: nw.DataFrame[Any],
    names: Sequence[str],
    values: Sequence[Any],
    text: Mapping[Any, str],
    *,
    name: str,
    value: str,
) -> dict[str, dict[Any, float]]:
    """Read each node's level in every period, refusing a repeated or missing one."""
    table: dict[str, dict[Any, float]] = {}
    for node, period, level in zip(names, values, _numbers(frame, value, name=name), strict=True):
        cells = table.setdefault(node, {})
        if period in cells:
            raise SpecError(
                f"{name}: metric {node!r}, period {text[period]} appears more than once; "
                "aggregate to one row per metric and period first"
            )
        if level is None:
            raise SpecError(
                f"{name}: metric {node!r}, period {text[period]} has a missing value in "
                f"column {value!r}"
            )
        cells[period] = level
    for node, cells in table.items():
        for period in text:
            if period not in cells:
                raise SpecError(f"{name}: metric {node!r}, period {text[period]} is missing")
    return table


def _endpoint_draws(
    frame: nw.DataFrame[Any],
    nodes: Sequence[str],
    ends: tuple[Any, Any],
    text: Mapping[Any, str],
    *,
    name: str,
    metric: str,
    x: str,
    value: str,
    draw: Sequence[str],
) -> dict[str, tuple[Sequence[float], Sequence[float]]]:
    """Read each node's draws in the first and last period, all matched by draw id."""
    _require_columns(frame, (metric, x, value, *draw), name=name)
    frame, names, periods = _node_rows(frame, nodes, name=name, metric=metric, x=x)
    sampled = set(names)
    first, last = ends
    keep = [period == first or period == last for period in periods]
    cells = [
        cell for cell, kept in zip(zip(names, periods, strict=True), keep, strict=True) if kept
    ]
    held = set(cells)
    for node in nodes:
        for period in ends:
            if node in sampled and (node, period) not in held:
                raise SpecError(
                    f"{name}: metric {node!r} has no draws at {text[period]}; column {x!r} must "
                    "hold the first and last period of series, as the same type of value"
                )

    def subject(row: int) -> str:
        node, period = cells[row]
        return f"metric {node!r} at {text[period]}"

    ids, values = _draw_cells(frame.filter(keep), subject, name=name, value=value, draw=draw)
    # One set of ids for every metric at both ends, so draw i is the same draw in all of them.
    draws = aligned_draws(
        zip(cells, ids, values, strict=True),
        name=name,
        what="metric",
        draw=draw,
        split=lambda cell: (cell[0], f" at {text[cell[1]]}"),
    )
    return {node: (draws[node, first], draws[node, last]) for node in nodes if node in sampled}


def _check_level_mapping(
    series: object, x: object, samples: object, keywords: Mapping[str, object], *, name: str
) -> None:
    """Refuse dataframe-only arguments beside a mapping, and a `series` that is neither."""
    if not isinstance(series, Mapping):
        raise SpecError(f"{name}.series must be a mapping or a long dataframe")
    if samples is not None and not isinstance(samples, Mapping):
        if as_frame(samples, name=f"{name}.samples") is not None:
            raise SpecError(f"{name}: samples is a dataframe, so series must be one too")
        raise SpecError(f"{name}.samples must be a mapping or a long dataframe, or None")
    used = [keyword for keyword, given in keywords.items() if given is not None]
    if used:
        raise SpecError(f"{name}: {', '.join(used)} can be used only with a dataframe")
    if isinstance(x, str):
        raise SpecError(
            f"{name}: x can name a column only with a dataframe; with a mapping, pass the "
            "coordinates"
        )


def level_inputs(
    series: object,
    x: object,
    *,
    name: str,
    nodes: Sequence[str],
    minimum: int,
    metric: str | None,
    value: str | None,
    period_label: Callable[[Any], str],
    default_label: Callable[[float], str],
    samples: object = None,
    draw: str | tuple[str, ...] | None = None,
) -> LevelInputs:
    """Read a driver tree's levels and joint draws from long dataframes.

    Mappings are returned as they came, for the caller to check.

    Parameters
    ----------
    series
        Levels by node id, or a dataframe with one row per period and metric.
    x
        Coordinates, or the period column's name.
    name
        The surface to name in errors.
    nodes
        The node ids to read. Rows of other metrics are ignored.
    minimum
        The fewest periods a dataframe may have.
    metric, value, draw
        Column names, as `coeftable.graph.DriverWaterfall` takes them.
    period_label
        The caller's labels: takes a coordinate in `x`, or a period with a dataframe.
    default_label
        The builder's default `period_label`; with a dataframe it stands for the
        period's own text.
    samples
        Start and end draws by node id, a dataframe with one row per period, metric and
        draw, or None. It must be the same kind as `series`.

    Returns
    -------
    LevelInputs
        The inputs to draw.

    Raises
    ------
    SpecError
        When the arguments do not fit the data, the periods have no order or have a hole,
        or a row is missing, repeated or not numeric.
    ColumnNotFoundError
        When a named column is absent.
    """
    source = f"{name}.series"
    frame = as_frame(series, name=source)
    if frame is None:
        keywords = {"metric": metric, "value": value, "draw": draw}
        _check_level_mapping(series, x, samples, keywords, name=name)
        return LevelInputs(
            cast("Mapping[str, Sequence[float]]", series),
            cast("Sequence[float]", x),
            period_label,
            cast("Mapping[str, tuple[Sequence[float], Sequence[float]]] | None", samples),
        )

    if not isinstance(x, str):
        raise SpecError(f"{name}: with a dataframe, x must be a column name: the period column")
    if metric is None:
        raise SpecError(f"{name}: a dataframe needs metric, the column of node ids")
    if value is None:
        raise SpecError(f"{name}: a dataframe needs value, the column of levels")
    draws = None if samples is None else as_frame(samples, name=f"{name}.samples")
    if samples is None:
        if draw is not None:
            raise SpecError(f"{name}: draw identifies the rows of samples; there are none")
    elif draws is None:
        raise SpecError(f"{name}: samples must be a dataframe when series is one")
    elif not draw:
        raise SpecError(f"{name}: samples needs draw, the column or columns of draw ids")

    _require_columns(frame, (x, metric, value), name=source)
    frame, names, values = _node_rows(frame, nodes, name=source, metric=metric, x=x)
    periods, by_row = _ordered_periods(frame.get_column(x), values, name=source)
    if len(periods) < minimum:
        raise SpecError(
            f"{source}: period column {x!r} has {len(periods)} "
            f"period{'s' if len(periods) > 1 else ''}; at least {minimum} are needed"
        )
    text = dict(zip(periods, _period_texts(periods), strict=True))
    table = _node_levels(frame, names, values, text, name=source, value=value)
    if by_row:
        # When every metric agrees, the order is also that of the first appearances, `periods`.
        order = list(table[names[0]])
        for node, cells in table.items():
            if list(cells) != order:
                raise SpecError(
                    f"{source}: metric {node!r} lists the periods of column {x!r} in another "
                    f"order than {names[0]!r}; sort the rows by time, or use a date column"
                )

    def label(position: float) -> str:
        period = periods[int(position)]
        return text[period] if period_label is default_label else period_label(period)

    return LevelInputs(
        {node: [table[node][period] for period in periods] for node in nodes if node in table},
        [float(position) for position in range(len(periods))],
        label,
        None
        if draws is None
        else _endpoint_draws(
            draws,
            nodes,
            (periods[0], periods[-1]),
            text,
            name=f"{name}.samples",
            metric=metric,
            x=x,
            value=value,
            draw=_draw_columns(draw),
        ),
        periods,
    )


def _midnight_date(value: Any) -> date | None:
    """Return the date of a time at midnight, or None for anything else."""
    # pandas NaT is a datetime without a time.
    if not isinstance(value, datetime) or is_missing_x(value) or value.time() != time.min:
        return None
    return value.date()


def period_finder(periods: Sequence[Any]) -> Callable[[Any], int | None]:
    """Return a function that finds a value's position in `periods`, or None.

    A date matches a time at midnight that day, and the reverse.
    """
    positions: dict[Any, int] = {period: index for index, period in enumerate(periods)}
    for index, period in enumerate(periods):
        positions.setdefault(_midnight_date(period) or period, index)

    def find(value: Any) -> int | None:
        value = _from_numpy(value)
        try:
            found = positions.get(value)
        except TypeError:
            return None
        # A time zone would make this the date in that zone, not in the column's.
        if found is None and getattr(value, "tzinfo", None) is None:
            day = _midnight_date(value)
            found = None if day is None else positions.get(day)
        return found

    return find


def _listed(periods: Sequence[Any]) -> str:
    """Write out the periods for an error: all of a few, or the first and last of many."""
    ends = 3
    few = len(periods) <= 12
    texts = [
        repr(_midnight_date(period) or period)
        for period in (periods if few else (*periods[:ends], *periods[-ends:]))
    ]
    if few:
        return f"[{', '.join(texts)}]"
    return f"[{', '.join((*texts[:ends], '...', *texts[ends:]))}] ({len(periods)} in all)"


def period_pairs(
    pairs: object, periods: Sequence[Any], *, name: str
) -> dict[tuple[Any, Any], tuple[int, int]]:
    """Find the positions in `periods` of each pair's start and end.

    Parameters
    ----------
    pairs
        ``(start, end)`` values of `periods`, matched as by `period_finder`.
    periods
        Every period, in order.
    name
        What to call `pairs` in errors.

    Returns
    -------
    dict
        Positions by the caller's pair, in the caller's order.

    Raises
    ------
    SpecError
        When there are fewer than two pairs, or one is not a pair, repeats another, is not
        in order or names an unknown period.
    """
    if isinstance(pairs, (str, bytes)) or not isinstance(pairs, Iterable):
        raise SpecError(f"{name} must be a sequence of (start, end) pairs")
    find = period_finder(periods)

    def position(value: Any, *, where: str) -> int:
        found = find(value)
        if found is None:
            raise SpecError(
                f"{where} names {value!r}, which is not a period; the periods are "
                f"{_listed(periods)}"
            )
        return found

    found: dict[tuple[Any, Any], tuple[int, int]] = {}
    entries = list(pairs)
    for index, entry in enumerate(entries):
        where = f"{name}[{index}]"
        if isinstance(entry, (str, bytes)) or not isinstance(entry, Sequence) or len(entry) != 2:
            raise SpecError(f"{where} must be a (start, end) pair, got {entry!r}")
        start, end = entry
        ends = (position(start, where=where), position(end, where=where))
        if ends[0] >= ends[1]:
            raise SpecError(f"{where} starts at {start!r}, which must come before its end {end!r}")
        if ends in found.values():
            raise SpecError(
                f"{where} repeats {name.rpartition('.')[2]}[{[*found.values()].index(ends)}]"
            )
        found[start, end] = ends
    if len(entries) < 2:
        raise SpecError(f"{name} needs at least two (start, end) pairs, got {len(entries)}")
    return found
