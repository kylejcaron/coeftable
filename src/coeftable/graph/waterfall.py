"""``DriverWaterfall``: one driver-tree breakout drawn as a waterfall card.

The second composition root next to ``driver_tree.py``. It runs ``DriverTree``'s own
input prelude and arithmetic on a single breakout, so validation, messages, step
values, roles and the gap badge are the tree's, then hands the decomposition to the
waterfall emitter's inputs (``Step`` entries, ``observed_total``, ``Subtotal``,
``Level``, tooltip extras) and draws it with the same layout and renderer as
``coeftable.plots.waterfall``. With joint draws the arithmetic runs once per draw, and
a ``+`` breakout's observed change reaches the layout as a per-draw vector, a form the
public emitter does not accept.

``DriverWaterfallGroup`` does the same for several pairs of periods and draws them on one
axis, as ``coeftable.plots.waterfall_multi`` does.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import combinations
from types import MappingProxyType
from typing import Any, Literal, cast

from narwhals.typing import IntoDataFrame

from coeftable._long_frame import level_inputs, period_finder, period_pairs
from coeftable._waterfall_multi_svg import group_colors, render_waterfalls
from coeftable._waterfall_svg import _check_frame, render_waterfall
from coeftable.cards import DEFAULT_CHROME, Adornment, Badge, Card, CardChrome, Metric, Region
from coeftable.cards.adornments import CaptionRow, InlineSvg
from coeftable.cards.measure import _budget, text_line_plan
from coeftable.cards.regions import _svg_height
from coeftable.errors import SpecError
from coeftable.format import Format, Percent, _formatted
from coeftable.graph.breakout import Breakout, Op
from coeftable.graph.driver_tree import (
    _DIRECTIONS,
    _breakout_contributions,
    _build_breakout_map,
    _build_topology,
    _canonical,
    _check_level_fmt,
    _checked_gap,
    _collect_node_series,
    _compute_node_roles,
    _level_format,
    _non_empty_str,
    _operator_badge_text,
    _own_change_subtitle,
    _prepare_x,
    _resolve_operators,
    _resolved_op,
)
from coeftable.graph.honesty import _percent, endpoint_interval, log_ratio
from coeftable.graph.timeline import default_period_label
from coeftable.theme import DEFAULT, Direction, Role, Theme, role_for
from coeftable.tooltips import Tooltip, TooltipValues, _match_by_name
from coeftable.waterfall import (
    Level,
    Step,
    Subtotal,
    _draws,
    _naming,
    layout_waterfall,
    layout_waterfalls,
)

type Units = Literal["percent", "absolute", "level"]
# A node's start and end draws, index-aligned with every other node's.
type _Endpoints = tuple[tuple[float, ...], tuple[float, ...]]

_UNITS: tuple[Units, ...] = ("percent", "absolute", "level")
_RESIDUAL_LABEL = "Unattributed"
# The headline and each child's own change, as in the mockups and `DriverTree`'s cards.
_CHANGE_FORMAT = Percent(decimals=1)
_NO_SUBTOTALS: Mapping[str, str] = MappingProxyType({})


@dataclass(frozen=True, slots=True)
class _Bridge:
    """One breakout's decomposition, expressed as the waterfall emitter's inputs.

    Attributes
    ----------
    entries
        A `Step` per child in breakout order, with `Subtotal`s after their child.
    observed_total
        The parent's observed change in the chosen units (``+`` only), one per draw with
        joint draws, or None.
    start
        The level-axis start (``units="level"``), or None.
    op
        The breakout's operator, resolved when it was left to inference.
    gap_badge
        The ``×`` identity-gap badge text, or None.
    own_changes
        Each child's own percent change, or None where its start is not positive.
    parent_levels
        The parent's level in every period.
    parent_role
        The role of the parent's own change.
    periods
        `period_label` of the first and last ``x``.
    """

    entries: tuple[Step | Subtotal, ...]
    observed_total: float | tuple[float, ...] | None
    start: Level | None
    op: Op
    gap_badge: str | None
    own_changes: tuple[str | None, ...]
    parent_levels: tuple[float, ...]
    parent_role: Role
    periods: tuple[str, str]


def _node_roles(
    node_order: list[str], node_series: dict[str, tuple[float, ...]], direction: Direction
) -> dict[str, Role]:
    """`DriverTree`'s node roles; with two observations, the sign of each own change."""
    if len(node_series[node_order[0]]) >= 3:
        return _compute_node_roles(node_order, node_series, direction)
    # Two observations carry no noise estimate, so no interval: the change is its own.
    roles: dict[str, Role] = {}
    for node_id in node_order:
        values = node_series[node_id]
        change = values[-1] - values[0]
        roles[node_id] = role_for(change, change, 0.0, direction)
    return roles


def _check_multiplicative_parent(parent_series: tuple[float, ...]) -> None:
    """Refuse a parent without a log change for ``×`` attribution, as `DriverTree` does.

    With three or more observations this is `DriverTree`'s own `endpoint_interval`
    check; with two, the same positivity check and message on both endpoints.
    """
    if len(parent_series) >= 3:
        endpoint_interval(parent_series)
    elif min(parent_series) <= 0.0:
        raise SpecError("series values must be finite and positive")


def _joint_draws(
    samples: Mapping[str, tuple[Sequence[float], Sequence[float]]],
    parent: str,
    breakout: Breakout,
    op: Op,
) -> dict[str, _Endpoints]:
    """Validate the parent's and each child's start and end draws.

    Every node needs the same number of draws at both endpoints. A ``×`` breakout takes
    logs of every draw, so each must be positive; a ``+`` one divides by the parent's
    start draws, so none may be zero.
    """
    nodes = (parent, *breakout.children)
    missing = [node for node in nodes if node not in samples]
    if missing:
        raise SpecError(
            f"DriverWaterfall.samples is missing {missing}: it needs start and end draws "
            f"for {parent!r} and every child of breakout {breakout.key!r}"
        )
    draws: dict[str, _Endpoints] = {}
    count: int | None = None
    for node in nodes:
        name = f"DriverWaterfall.samples[{node!r}]"
        pair: object = samples[node]
        if isinstance(pair, (str, bytes)) or not isinstance(pair, Sequence) or len(pair) != 2:
            raise SpecError(f"{name} must be a (start draws, end draws) pair")
        starts = _draws(pair[0], name=f"{name}[0]")
        ends = _draws(pair[1], name=f"{name}[1]")
        if count is None:
            count = len(starts)
            if not count:
                raise SpecError(f"{name} must contain at least one draw")
        if len(starts) != count or len(ends) != count:
            raise SpecError(
                "DriverWaterfall.samples must hold the same number of draws for every node "
                f"and endpoint: {parent!r} has {count}, {node!r} has {len(starts)} start "
                f"and {len(ends)} end draws"
            )
        for index, (start, end) in enumerate(zip(starts, ends, strict=True)):
            if op == "x" and (start <= 0.0 or end <= 0.0):
                raise SpecError(
                    f"{name} draw {index} must be positive for a \u00d7 breakout "
                    f"(start {start:g}, end {end:g})"
                )
            if op == "+" and node == parent and start == 0.0:
                raise SpecError(
                    f"{name} start draw {index} is 0; a + breakout's contributions are "
                    "shares of the parent's start"
                )
        draws[node] = (starts, ends)
    return draws


def _draw_contributions(
    op: Op,
    parent: _Endpoints,
    children: Sequence[_Endpoints],
    *,
    units: Units,
    identity_holds: bool,
) -> tuple[tuple[tuple[float, ...], ...], tuple[float, ...]]:
    """Return each child's contribution per draw in `units`, and the parent's change per draw.

    Draw *i* runs `DriverTree`'s arithmetic on draw *i* of every node. A ``×`` breakout
    spreads that draw's parent log change under the identity decision made once on the
    observed series; absolute units scale by that draw's own parent start.
    """
    rows: list[tuple[float, ...]] = []
    changes: list[float] = []
    for index, (start, end) in enumerate(zip(*parent, strict=True)):
        change = (end - start) / start * 100.0
        shares = _breakout_contributions(
            op,
            start,
            _percent(log_ratio(end, start)) if op == "x" else change,
            [starts[index] for starts, _ in children],
            [ends[index] for _, ends in children],
            identity_holds=identity_holds,
        )
        # Percentage points of the parent's change, or that many hundredths of its start.
        scale = 1.0 if units == "percent" else start / 100.0
        rows.append(tuple(share * scale for share in shares))
        changes.append(change if units == "percent" else end - start)
    return tuple(zip(*rows, strict=True)), tuple(changes)


def _subtotals_after(
    subtotals: Mapping[str, str],
    breakout: Breakout,
    *,
    order: str,
    max_steps: int | None,
    surface: str = "DriverWaterfall",
) -> dict[str, tuple[str, ...]]:
    """Group subtotal labels by the child they follow, refusing placements that cannot draw.

    A subtotal needs the given order (sorting or folding would move steps across it) and
    a step after it (after the last child it would repeat the total).
    """
    if subtotals and (order == "magnitude" or max_steps is not None):
        raise SpecError(
            f"{surface}.subtotals need the given order: they cannot be combined with "
            "order='magnitude' or max_steps"
        )
    after: dict[str, list[str]] = {}
    for label, child in subtotals.items():
        if child not in breakout.children:
            raise SpecError(
                f"{surface}.subtotals[{label!r}] names {child!r}, which is not a "
                f"child of breakout {breakout.key!r}"
            )
        if child == breakout.children[-1]:
            raise SpecError(
                f"{surface}.subtotals[{label!r}] follows the last child {child!r}; "
                "the total bar already closes the chart there"
            )
        after.setdefault(child, []).append(label)
    return {child: tuple(labels) for child, labels in after.items()}


def _resolved(
    series: Mapping[str, Sequence[float]],
    titles: Mapping[str, str],
    parent: str,
    breakout: Breakout,
    x_values: tuple[float, ...],
    *,
    advice: str = "",
) -> tuple[Breakout, dict[str, tuple[float, ...]]]:
    """Return the breakout with its operator, and the levels of the parent and its children.

    `advice` ends the error when the operator cannot be inferred.
    """
    breakout_map = _build_breakout_map({parent: (breakout,)})
    topology = _build_topology(breakout_map)
    node_series = _collect_node_series(topology, series, titles, x_values)
    if breakout.op is None:
        try:
            breakout_map = _resolve_operators(breakout_map, node_series)
        except SpecError as error:
            raise SpecError(f"{error}{advice}") from error
    (breakout,) = breakout_map[parent]
    return breakout, node_series


def _bridge(
    series: Mapping[str, Sequence[float]],
    titles: Mapping[str, str],
    parent: str,
    breakout: Breakout,
    x: Sequence[float],
    *,
    units: Units,
    subtotals: Mapping[str, str],
    order: str,
    max_steps: int | None,
    intervals: Mapping[str, tuple[float, float]] | None,
    samples: Mapping[str, tuple[Sequence[float], Sequence[float]]] | None,
    direction: Direction,
    period_label: Callable[[float], str],
    surface: str = "DriverWaterfall",
) -> _Bridge:
    """Decompose `parent`'s change over `breakout` with `DriverTree`'s own arithmetic.

    Without `samples` the observed first and last levels are the one draw.
    """
    x_values, _, _ = _prepare_x(x, name=f"{surface}.x", minimum=2)
    breakout, node_series = _resolved(series, titles, parent, breakout, x_values)
    op = _resolved_op(breakout)
    roles = _node_roles(list(node_series), node_series, direction)
    parent_series = node_series[parent]
    children_series = [node_series[child] for child in breakout.children]
    # Decided once on the observed series and reused for every draw.
    _, identity_holds, gap_badge = _checked_gap(
        parent, breakout, parent_series, children_series, titles[parent]
    )
    if op == "x":
        _check_multiplicative_parent(parent_series)
    # `_checked_gap` has refused a zero parent level, so the observed start divides safely.
    draws = (
        {node: ((values[0],), (values[-1],)) for node, values in node_series.items()}
        if samples is None
        else _joint_draws(samples, parent, breakout, op)
    )
    contributions, changes = _draw_contributions(
        op,
        draws[parent],
        [draws[child] for child in breakout.children],
        units=units,
        identity_holds=identity_holds,
    )
    after = _subtotals_after(
        subtotals, breakout, order=order, max_steps=max_steps, surface=surface
    )
    entries: list[Step | Subtotal] = []
    for child, values in zip(breakout.children, contributions, strict=True):
        if samples is not None:
            # Judged by its own draws' interval.
            step = Step(titles[child], samples=values)
        else:
            # A child with an interval is judged by it; one without keeps the tree's role.
            interval = None if intervals is None else intervals.get(child)
            step = Step(
                titles[child],
                value=values[0],
                interval=interval,
                role=roles[child] if interval is None else None,
            )
        entries.append(step)
        entries.extend(Subtotal(label) for label in after.get(child, ()))
    periods = (period_label(x_values[0]), period_label(x_values[-1]))
    observed_total = None
    if op == "+":
        observed_total = changes[0] if samples is None else changes
    return _Bridge(
        entries=tuple(entries),
        observed_total=observed_total,
        start=Level(periods[0], parent_series[0], periods[1]) if units == "level" else None,
        op=op,
        gap_badge=gap_badge,
        own_changes=tuple(
            _own_change_subtitle(values, _CHANGE_FORMAT) for values in children_series
        ),
        parent_levels=parent_series,
        parent_role=roles[parent],
        periods=periods,
    )


def _validate_inputs(
    titles: object,
    parent: object,
    breakout: object,
    fmt: object,
    *,
    units: object,
    subtotals: object,
    intervals: object,
    total_interval: object,
    samples: object,
    level_fmt: object,
    direction: object,
    period_label: object,
    chrome: object,
    width: object,
    surface: str = "DriverWaterfall",
    allowed_units: tuple[Units, ...] = _UNITS,
) -> None:
    if not isinstance(titles, Mapping):
        raise SpecError(f"{surface}.titles must be a mapping")
    _non_empty_str(parent, name=f"{surface}.parent")
    if not isinstance(breakout, Breakout):
        raise SpecError(f"{surface}.breakout must be a Breakout")
    if not callable(fmt):
        raise SpecError(f"{surface}.fmt must be callable")
    if units not in allowed_units:
        raise SpecError(f"{surface}.units must be one of {allowed_units}, got {units!r}")
    if not isinstance(subtotals, Mapping):
        raise SpecError(f"{surface}.subtotals must be a mapping")
    if intervals is not None:
        if not isinstance(intervals, Mapping):
            raise SpecError(f"{surface}.intervals must be a mapping or None")
        unknown = [child for child in intervals if child not in breakout.children]
        if unknown:
            raise SpecError(
                f"{surface}.intervals names {unknown}, which are not children of "
                f"breakout {breakout.key!r}"
            )
    if samples is not None and (intervals is not None or total_interval is not None):
        raise SpecError(
            f"{surface}.samples give their own intervals; they cannot be combined "
            "with intervals or total_interval"
        )
    _check_level_fmt(level_fmt, name=f"{surface}.level_fmt")
    if direction not in _DIRECTIONS:
        raise SpecError(f"{surface}.direction must be valid")
    if not callable(period_label):
        raise SpecError(f"{surface}.period_label must be callable")
    if not isinstance(chrome, CardChrome):
        raise SpecError(f"{surface}.chrome must be a CardChrome")
    if isinstance(width, bool) or not isinstance(width, int) or width < 1:
        raise SpecError(f"{surface}.width must be a positive int")


def _tooltip_inputs(
    tooltip: Tooltip | None,
    tooltip_values: Sequence[TooltipValues],
    bridge: _Bridge,
    breakout: Breakout,
) -> tuple[Tooltip | None, tuple[TooltipValues, ...]]:
    """Return the renderer's tooltip and extras; each child's own change leads the caller's."""
    extras = _match_by_name(
        cast(
            tuple[TooltipValues, ...],
            _canonical(tooltip_values, name="DriverWaterfall.tooltip_values"),
        ),
        breakout.children,
        surface="DriverWaterfall",
        what=f"children of breakout {breakout.key!r}",
    )
    size = len(breakout.children)
    for index, extra in enumerate(extras):
        if not isinstance(extra, TooltipValues) or len(extra.values) != size:
            raise SpecError(
                f"DriverWaterfall.tooltip_values[{index}] must be TooltipValues with one "
                f"value per child of breakout {breakout.key!r} ({size})"
            )
    if tooltip is None:
        # The renderer refuses extras without a tooltip.
        return None, tuple(extras)
    if tooltip.fields:
        raise SpecError(
            "DriverWaterfall.tooltip cannot have fields; pass tooltip_values with one value "
            "per child of the breakout"
        )
    if tooltip.value_label == "Value":  # `Tooltip`'s default: name what the bars are
        tooltip = replace(tooltip, value_label="Contribution")
    return tooltip, (TooltipValues("Own change", bridge.own_changes), *extras)


def DriverWaterfall(  # noqa: PLR0913
    series: Mapping[str, Sequence[float]] | IntoDataFrame,
    titles: Mapping[str, str],
    parent: str,
    breakout: Breakout,
    fmt: Format,
    x: Sequence[float] | str,
    *,
    metric: str | None = None,
    value: str | None = None,
    units: Units = "percent",
    orientation: Literal["horizontal", "vertical"] = "horizontal",
    order: Literal["given", "magnitude"] = "given",
    max_steps: int | None = None,
    subtotals: Mapping[str, str] = _NO_SUBTOTALS,
    intervals: Mapping[str, tuple[float, float]] | None = None,
    total_interval: tuple[float, float] | None = None,
    samples: Mapping[str, tuple[Sequence[float], Sequence[float]]] | IntoDataFrame | None = None,
    draw: str | tuple[str, ...] | None = None,
    ci: float = 0.90,
    ci_label: str | None = None,
    level_fmt: Format | Mapping[str, Format] | None = None,
    total_label: str = "Total change",
    direction: Direction = "higher_is_better",
    period_label: Callable[[Any], str] = default_period_label,
    domain: tuple[float, float] | None = None,
    tooltip: Tooltip | None = None,
    tooltip_values: Sequence[TooltipValues] = (),
    theme: Theme = DEFAULT,
    chrome: CardChrome = DEFAULT_CHROME,
    width: int = 560,
    height: int | None = None,
) -> Card:
    """Draw one `DriverTree` breakout as a waterfall card, from the first period to the last.

    Takes `DriverTree`'s ``series``, ``titles``, ``fmt`` and ``x``, plus one parent and
    one of its breakouts, and draws each child's contribution to the parent's change as
    a step. Without ``intervals`` or ``samples`` the steps, their roles and the ``×`` gap
    badge equal the tree's wire contributions, node roles and badge for the same
    breakout, including an inferred operator (``Breakout(op=None)``). An additive breakout
    whose children do not add up to the parent's change gets an ``"Unattributed"`` step
    whenever the gap does not format to zero under ``fmt``, as in the tree, so without
    ``samples`` the total bar shows the observed change to within ``fmt``'s rounding (a gap
    that formats to zero draws no residual). One documented difference: the tree also adds
    its residual when the levels miss by more than ``RESIDUAL_WARN`` but the change adds
    up. A ``×`` breakout gets no such step; its total is the sum of the
    scaled log shares.

    With three or more periods, a child without an interval or draws is muted and marked
    ``ns`` when its change does not stand out from its usual movement, by `DriverTree`'s
    rule of thumb. The headline percent is coloured by the same rule. It is cautious with
    few periods: with 3 or 4, most children are muted. With two periods, such as this year's
    and last year's, there is no usual movement to compare with, so each child is coloured
    by the sign of its change.

    Levels and joint draws can come straight from long dataframes::

        DriverWaterfall(
            levels,
            titles,
            "revenue",
            funnel,
            fmt,
            "period",
            metric="metric",
            value="value",
            samples=level_draws,
            draw="draw",
        )

    Parameters
    ----------
    series
        Levels by node id, as for `DriverTree`: a mapping, or a long dataframe with one row
        per period and metric. At least two periods. Only the parent and the breakout's
        children are read.
    titles
        Display titles by node id.
    parent
        The node whose change is decomposed; its title heads the card.
    breakout
        The decomposition drawn, one step per child in order.
    fmt
        Formats step values, level bars and ticks.
    x
        With a mapping, strictly increasing, evenly spaced coordinates. With a dataframe,
        the name of its period column, ordered and checked as for `DriverTree`. The bridge
        runs from the first period to the last; slice or filter the data for another pair.
    metric, value
        With a dataframe, its columns of node ids and of levels. Both are required, and
        neither can be used with a mapping.
    units
        ``"percent"``: percentage points of the parent's change (`DriverTree`'s
        contributions). ``"absolute"``: the parent's units (points × the parent's start
        ÷ 100; with `samples`, each draw's own start). ``"level"``: absolute steps on a
        level axis from the parent's first level to its first level plus the total,
        labelled by `period_label`.
    orientation, order, max_steps, total_interval, ci, ci_label, total_label, domain
        As for `coeftable.plots.waterfall`.
    subtotals
        Subtotal label to the child it follows, e.g. ``{"Funnel": "conversion"}``.
    intervals
        Whiskers per child id, in `units`. A child with an interval is coloured by it;
        a child without one keeps the tree's role. A mapping even when `series` is a
        dataframe: it describes contributions, not levels.
    samples
        Joint draws of the parent's and every child's first and last level. With a mapping
        `series`, ``(start draws, end draws)`` by node id. With a dataframe `series`, a
        second long dataframe with the same `x`, `metric` and `value` column names and one
        row per period, metric and draw; only the first and last period of `series` are
        read. Draw *i* of every node must come from the same posterior draw or bootstrap
        replicate: independent draws give a plausible-looking but wrong total interval.
        A mapping can be checked only for equal lengths. A dataframe is matched by `draw`,
        and a missing or repeated id is refused, but coeftable still cannot tell whether
        equal ids mean the same joint draw. Each draw
        runs the tree's arithmetic (a ``×`` breakout's identity decision comes from
        `series`); each bar is the mean of its draws, with whiskers at the `ci`
        quantiles and the colour they imply. Not with `intervals` or `total_interval`.
    draw
        The column, or tuple of columns, that identifies a draw in a `samples` dataframe,
        e.g. ``("chain", "draw")``. Required with one.
    level_fmt
        Formats the parent's two levels in the subtitle: one format, or `DriverTree`'s
        mapping of node id to format, of which only the parent's is used. Ids outside this
        breakout are ignored, so a mapping made for a whole tree can be passed unchanged.
        With None, or a parent left out of the mapping, it is chosen from the parent's
        levels as in `DriverTree`: one decimal, or three significant digits when every
        level is below 1 in size.
    direction
        Which sign of change is favorable.
    period_label
        Names the first and last period in the subtitle and on level bars. With a mapping
        it receives the coordinate from `x`. With a dataframe it receives the period
        column's value, e.g. ``lambda d: f"{d:%b %Y}"`` for dates, and defaults to that
        value's own text. A time with a time zone arrives with a fixed UTC offset instead
        of the zone's name.
    tooltip
        Attach bar inspection. Each step lists its child's own percent change; the
        primary value is labelled ``"Contribution"`` unless ``value_label`` is set. It cannot
        have ``fields``; use `tooltip_values`.
    tooltip_values
        Extra measures; requires `tooltip`. Each holds a mapping of child id to value with
        every child of `breakout` and nothing else, or one value per child in its order.
        From a dataframe in any row order, use
        ``TooltipValues("Owner", dict(zip(info["metric"], info["owner"])))``.
    theme, chrome
        Colours and card chrome.
    width
        Card width in pixels; the plot fills the width inside the chrome.
    height
        Plot height in pixels, or None to derive it from the bar count.

    Returns
    -------
    Card
        Titled with the parent, a ``start → end · first → last`` subtitle, the parent's
        percent change (omitted when its start is not positive), the operator badge,
        the ``×`` gap badge when the identity misses by more than ``RESIDUAL_WARN``,
        and the waterfall.

    Raises
    ------
    SpecError
        On invalid inputs, and on everything `DriverTree` refuses for the same breakout,
        with its messages.
    ColumnNotFoundError
        When a named column is not in the dataframe.
    """
    _validate_inputs(
        titles,
        parent,
        breakout,
        fmt,
        units=units,
        subtotals=subtotals,
        intervals=intervals,
        total_interval=total_interval,
        samples=samples,
        level_fmt=level_fmt,
        direction=direction,
        period_label=period_label,
        chrome=chrome,
        width=width,
    )
    levels = level_inputs(
        series,
        x,
        name="DriverWaterfall",
        nodes=(parent, *breakout.children),
        minimum=2,
        metric=metric,
        value=value,
        period_label=period_label,
        default_label=default_period_label,
        samples=samples,
        draw=draw,
    )
    _check_frame(orientation, height)
    bridge = _bridge(
        levels.series,
        titles,
        parent,
        breakout,
        levels.x,
        units=units,
        subtotals=subtotals,
        order=order,
        max_steps=max_steps,
        intervals=intervals,
        samples=levels.samples,
        direction=direction,
        period_label=levels.period_label,
    )
    plot_tooltip, extras = _tooltip_inputs(tooltip, tooltip_values, bridge, breakout)
    layout = layout_waterfall(
        bridge.entries,
        fmt=fmt,
        observed_total=bridge.observed_total,
        residual_label=_RESIDUAL_LABEL,
        total_interval=total_interval,
        total_label=total_label,
        start=bridge.start,
        order=order,
        max_steps=max_steps,
        ci=ci,
        ci_label=ci_label,
        direction=direction,
        domain=domain,
    )
    plot_width = width - 2 * (chrome.padding + chrome.border_width)
    svg = render_waterfall(
        layout,
        orientation=orientation,
        fmt=fmt,
        theme=theme,
        width=plot_width,
        height=height,
        tooltip=plot_tooltip,
        tooltip_values=extras,
    )

    first, last = bridge.parent_levels[0], bridge.parent_levels[-1]
    content: list[Region | Adornment] = []
    # As `DriverTree` omits a card's own change: a percent change from a non-positive
    # level misleads.
    if first > 0.0:
        change = (last - first) / first * 100.0
        content.append(Metric(change, _CHANGE_FORMAT, role=bridge.parent_role))
    content.append(Badge(_operator_badge_text(bridge.op), role="neutral"))
    if bridge.gap_badge is not None:
        content.append(Badge(bridge.gap_badge, role="unfavorable"))
    content.append(InlineSvg(svg, width=plot_width, height=_svg_height(svg, name="Waterfall")))
    parent_fmt = _level_format(level_fmt, parent, bridge.parent_levels)
    levels = " \u2192 ".join(
        _formatted(parent_fmt, value, name="DriverWaterfall.level_fmt") for value in (first, last)
    )
    return Card(
        titles[parent],
        content=tuple(content),
        subtitle=f"{levels} \u00b7 {bridge.periods[0]} \u2192 {bridge.periods[1]}",
        width=width,
        chrome=chrome,
        theme=theme,
    )


def _pair_colors(
    series_colors: Mapping[tuple[Any, Any], str] | None, periods: Sequence[Any]
) -> dict[tuple[int, int], str]:
    """Return the given colours by the positions of each pair's periods, ignoring other keys."""
    find = period_finder(periods)
    colors: dict[tuple[int, int], str] = {}
    for pair, color in (series_colors or {}).items():
        if isinstance(pair, tuple) and len(pair) == 2:
            first, last = find(pair[0]), find(pair[1])
            if first is not None and last is not None:
                colors[first, last] = color
    return colors


def _pair_lines(
    name: str, numbers: str, color: str, width: int, chrome: CardChrome
) -> list[CaptionRow]:
    """Write a pair's line above the plot, on more rows when it does not fit in one."""
    room = width - chrome.swatch_width - chrome.swatch_gap
    budget = _budget(room, chrome.caption_size, chrome.char_width_ratio)
    rows = [f"{name} {numbers}"]
    if len(rows[0]) > budget:
        rows = [
            row
            for text in (name, numbers)
            for row in text_line_plan(text, budget=budget, max_lines=len(text))
        ]
    first, *rest = rows
    return [CaptionRow(first, color=color, dash="solid"), *map(CaptionRow, rest)]


def DriverWaterfallGroup(
    series: Mapping[str, Sequence[float]] | IntoDataFrame,
    titles: Mapping[str, str],
    parent: str,
    breakout: Breakout,
    fmt: Format,
    x: Sequence[float] | str,
    *,
    periods: Sequence[tuple[Any, Any]],
    metric: str | None = None,
    value: str | None = None,
    units: Literal["percent", "absolute"] = "percent",
    orientation: Literal["horizontal", "vertical"] = "horizontal",
    order: Literal["given", "magnitude"] = "given",
    max_steps: int | None = None,
    subtotals: Mapping[str, str] = _NO_SUBTOTALS,
    series_colors: Mapping[tuple[Any, Any], str] | None = None,
    level_fmt: Format | Mapping[str, Format] | None = None,
    total_label: str = "Total change",
    period_label: Callable[[Any], str] = default_period_label,
    domain: tuple[float, float] | None = None,
    tooltip: Tooltip | None = None,
    theme: Theme = DEFAULT,
    chrome: CardChrome = DEFAULT_CHROME,
    width: int = 560,
    height: int | None = None,
) -> Card:
    """Compare a breakout's waterfall between pairs of periods, on one axis in one card.

    Each pair is `DriverWaterfall` on the levels from its start to its end, and the pairs
    are drawn as `coeftable.plots.waterfall_multi` draws groups::

        DriverWaterfallGroup(
            levels,
            titles,
            "revenue",
            funnel,
            fmt,
            "quarter",
            metric="metric",
            value="level",
            periods=[("Q1", "Q2"), ("Q2", "Q3")],
        )

    The operator of a ``Breakout(op=None)`` is inferred once, from every period, so all
    pairs use the same one. For intervals, joint draws, extra tooltip values or a level
    axis, draw a separate `DriverWaterfall` for each pair.

    Parameters
    ----------
    series, titles, parent, breakout, fmt, x, metric, value
        As for `DriverWaterfall`, with at least three periods. Children need different
        titles.
    periods
        Two or more ``(start, end)`` pairs, each in time order. With a dataframe, `start`
        and `end` are values of its period column; a date also matches a timestamp at
        midnight. With a mapping, they are coordinates in `x`. Pairs may overlap or leave
        periods out. As in `DriverWaterfall`, a pair that spans three or more periods is
        checked against the usual movement between them, so its steps can be marked ``ns``;
        in a pair that spans 3 or 4, most are. A pair of neighbouring periods has no usual
        movement to check, so only a child that did not change is.
    units
        ``"percent"`` or ``"absolute"``, as for `DriverWaterfall`; each pair is measured
        from its own start.
    orientation, total_label, domain
        As for `coeftable.plots.waterfall_multi`.
    order, max_steps
        As for `coeftable.plots.waterfall_multi`: children are ranked by their largest
        absolute contribution in any pair.
    subtotals
        Subtotal label to the child it follows.
    series_colors
        Colours by pair, whose periods are matched as in `periods`. A pair left out takes the
        theme's series colour for its position, skipping reds and greens; a key that is not
        one of the pairs is ignored.
    level_fmt, period_label
        As for `DriverWaterfall`; they format each pair's line above the plot.
    tooltip
        Attach inspection that shows every pair at the selected child, with the child's own
        percent change. It cannot have ``fields``.
    theme, chrome
        Colours and card chrome.
    width
        Card width in pixels; the plot fills the width inside the chrome.
    height
        Plot height in pixels, or None to derive it from the number of children and pairs.

    Returns
    -------
    Card
        Titled with the parent, then the operator badge, a ``×`` gap badge for each pair
        whose identity misses by more than ``RESIDUAL_WARN``, one line per pair in its
        colour with its periods, levels and percent change, and the waterfalls.

    Raises
    ------
    SpecError
        On invalid inputs, and on everything `DriverWaterfall` refuses for one pair, naming
        the pair.
    ColumnNotFoundError
        When a named column is not in the dataframe.
    """
    surface = "DriverWaterfallGroup"
    _validate_inputs(
        titles,
        parent,
        breakout,
        fmt,
        units=units,
        subtotals=subtotals,
        intervals=None,
        total_interval=None,
        samples=None,
        level_fmt=level_fmt,
        direction="higher_is_better",
        period_label=period_label,
        chrome=chrome,
        width=width,
        surface=surface,
        allowed_units=("percent", "absolute"),
    )
    if series_colors is not None and not isinstance(series_colors, Mapping):
        raise SpecError(f"{surface}.series_colors must be a mapping of pair to color")
    if tooltip is not None and tooltip.fields:
        raise SpecError(f"{surface}.tooltip cannot have fields")
    levels = level_inputs(
        series,
        x,
        name=surface,
        nodes=(parent, *breakout.children),
        minimum=3,
        metric=metric,
        value=value,
        period_label=period_label,
        default_label=default_period_label,
    )
    x_values, _, _ = _prepare_x(levels.x, name=f"{surface}.x", minimum=3)
    known = x_values if levels.periods is None else levels.periods
    pairs = period_pairs(periods, known, name=f"{surface}.periods")
    with _naming(surface):
        _check_frame(orientation, height)
        breakout, node_series = _resolved(
            levels.series,
            titles,
            parent,
            breakout,
            x_values,
            advice="; the operator is inferred from every period, not only the pairs'; pass "
            "Breakout(op=...) to set it",
        )
    for one, other in combinations(breakout.children, 2):
        if titles[one] == titles[other]:
            raise SpecError(
                f"{surface}.titles gives {one!r} and {other!r} the same title {titles[one]!r}; "
                "pairs match children by title, so they need different titles"
            )
    # Checked here too, so that a refusal does not name one pair.
    _subtotals_after(subtotals, breakout, order=order, max_steps=max_steps, surface=surface)
    bridges: dict[tuple[Any, Any], _Bridge] = {}
    for pair, (first, last) in pairs.items():
        window = slice(first, last + 1)
        with _naming(f"{surface}: pair {pair!r}"):
            bridges[pair] = _bridge(
                {node: values[window] for node, values in node_series.items()},
                titles,
                parent,
                breakout,
                x_values[window],
                units=units,
                subtotals=subtotals,
                order=order,
                max_steps=max_steps,
                intervals=None,
                samples=None,
                direction="higher_is_better",
                period_label=levels.period_label,
                surface=surface,
            )
    layout = layout_waterfalls(
        {pair: bridge.entries for pair, bridge in bridges.items()},
        name=surface,
        fmt=fmt,
        observed_total={
            pair: bridge.observed_total
            for pair, bridge in bridges.items()
            if bridge.observed_total is not None
        },
        residual_label=_RESIDUAL_LABEL,
        total_label=total_label,
        order=order,
        max_steps=max_steps,
        ci=0.90,
        ci_label=None,
        domain=domain,
    )
    colors = group_colors([*pairs.values()], _pair_colors(series_colors, known), theme)
    names = tuple(" \u2192 ".join(map(str, bridge.periods)) for bridge in bridges.values())
    inputs = [_tooltip_inputs(tooltip, (), bridge, breakout) for bridge in bridges.values()]
    plot_width = width - 2 * (chrome.padding + chrome.border_width)
    with _naming(surface):
        svg = render_waterfalls(
            layout._replace(names=names),
            colors=colors,
            orientation=orientation,
            fmt=fmt,
            theme=theme,
            width=plot_width,
            height=height,
            tooltip=inputs[0][0],
            tooltip_values=[extras for _, extras in inputs],
            legend=False,
        )

    content: list[Region | Adornment] = [
        Badge(_operator_badge_text(_resolved_op(breakout)), role="neutral")
    ]
    lines: list[CaptionRow] = []
    for name, color, bridge in zip(names, colors, bridges.values(), strict=True):
        if bridge.gap_badge is not None:
            # The number first: a narrow card cuts off the end.
            content.append(Badge(f"{bridge.gap_badge} \u00b7 {name}", role="unfavorable"))
        parent_fmt = _level_format(level_fmt, parent, bridge.parent_levels)
        ends = " \u2192 ".join(
            _formatted(parent_fmt, level, name=f"{surface}.level_fmt")
            for level in (bridge.parent_levels[0], bridge.parent_levels[-1])
        )
        change = _own_change_subtitle(bridge.parent_levels, _CHANGE_FORMAT)
        numbers = ends if change is None else f"{ends} ({change})"
        lines += _pair_lines(f"{name}:", numbers, color, plot_width, chrome)
    height = _svg_height(svg, name=surface)
    content += [*lines, InlineSvg(svg, width=plot_width, height=height)]
    return Card(titles[parent], content=tuple(content), width=width, chrome=chrome, theme=theme)
