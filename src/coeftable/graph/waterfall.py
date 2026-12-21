"""``DriverWaterfall``: one driver-tree breakout drawn as a waterfall card.

The second composition root next to ``driver_tree.py``. It runs ``DriverTree``'s own
input prelude and arithmetic on a single breakout, so validation, messages, step
values, roles and the gap badge are the tree's, then hands the decomposition to the
waterfall emitter's public inputs (``Step`` entries, ``observed_total``, ``Subtotal``,
``Level``, tooltip extras) and draws it with the same layout and renderer as
``coeftable.plots.waterfall``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Literal, cast

from coeftable._waterfall_svg import _check_frame, render_waterfall
from coeftable.cards import DEFAULT_CHROME, Adornment, Badge, Card, CardChrome, Metric, Region
from coeftable.cards.adornments import InlineSvg
from coeftable.cards.regions import _svg_height
from coeftable.errors import SpecError
from coeftable.format import Format, Number, Percent, _formatted
from coeftable.graph.breakout import Breakout, Op
from coeftable.graph.driver_tree import (
    _DIRECTIONS,
    _breakout_contributions,
    _build_breakout_map,
    _build_topology,
    _canonical,
    _checked_gap,
    _collect_node_series,
    _compute_node_roles,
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
from coeftable.tooltips import Tooltip, TooltipValues
from coeftable.waterfall import Level, Step, Subtotal, layout_waterfall

type Units = Literal["percent", "absolute", "level"]

_UNITS: tuple[Units, ...] = ("percent", "absolute", "level")
_RESIDUAL_LABEL = "Unattributed"
# The headline and each child's own change, as in the mockups and `DriverTree`'s cards.
_CHANGE_FORMAT = Percent(decimals=1)
_LEVEL_FORMAT = Number(decimals=1)
_NO_SUBTOTALS: Mapping[str, str] = MappingProxyType({})


@dataclass(frozen=True, slots=True)
class _Bridge:
    """One breakout's decomposition, expressed as the waterfall emitter's inputs.

    Attributes
    ----------
    entries
        A `Step` per child in breakout order, with `Subtotal`s after their child.
    observed_total
        The parent's observed change in the chosen units (``+`` only), or None.
    start
        The level-axis start (``units="level"``), or None.
    op
        The breakout's operator, resolved when it was left to inference.
    gap_badge
        The ``×`` identity-gap badge text, or None.
    own_changes
        Each child's own percent change, or None where its start is not positive.
    parent_levels
        The parent's first and last level.
    parent_role
        The role of the parent's own change.
    periods
        `period_label` of the first and last ``x``.
    """

    entries: tuple[Step | Subtotal, ...]
    observed_total: float | None
    start: Level | None
    op: Op
    gap_badge: str | None
    own_changes: tuple[str | None, ...]
    parent_levels: tuple[float, float]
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


def _multiplicative_delta(parent_series: tuple[float, ...]) -> float:
    """Return the parent's percent change for ``×`` attribution; refuse a non-positive one.

    With three or more observations this is `DriverTree`'s own `endpoint_interval`; with
    two it is the same log change, behind the same positivity check and message.
    """
    if len(parent_series) >= 3:
        return endpoint_interval(parent_series)[0]
    start, end = parent_series
    if start <= 0.0 or end <= 0.0:
        raise SpecError("series values must be finite and positive")
    return _percent(log_ratio(end, start))


def _subtotals_after(
    subtotals: Mapping[str, str],
    breakout: Breakout,
    *,
    order: str,
    max_steps: int | None,
) -> dict[str, tuple[str, ...]]:
    """Group subtotal labels by the child they follow, refusing placements that cannot draw.

    A subtotal needs the given order (sorting or folding would move steps across it) and
    a step after it (after the last child it would repeat the total).
    """
    if subtotals and (order == "magnitude" or max_steps is not None):
        raise SpecError(
            "DriverWaterfall.subtotals need the given order: they cannot be combined with "
            "order='magnitude' or max_steps"
        )
    after: dict[str, list[str]] = {}
    for label, child in subtotals.items():
        if child not in breakout.children:
            raise SpecError(
                f"DriverWaterfall.subtotals[{label!r}] names {child!r}, which is not a "
                f"child of breakout {breakout.key!r}"
            )
        if child == breakout.children[-1]:
            raise SpecError(
                f"DriverWaterfall.subtotals[{label!r}] follows the last child {child!r}; "
                "the total bar already closes the chart there"
            )
        after.setdefault(child, []).append(label)
    return {child: tuple(labels) for child, labels in after.items()}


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
    direction: Direction,
    period_label: Callable[[float], str],
) -> _Bridge:
    """Decompose `parent`'s change over `breakout` with `DriverTree`'s own arithmetic."""
    x_values, _, _ = _prepare_x(x, name="DriverWaterfall.x", minimum=2)
    breakout_map = _build_breakout_map({parent: (breakout,)})
    topology = _build_topology(breakout_map)
    node_series = _collect_node_series(topology, series, titles, x_values)
    if breakout.op is None:
        breakout_map = _resolve_operators(breakout_map, node_series)
    (breakout,) = breakout_map[parent]
    op = _resolved_op(breakout)
    roles = _node_roles(topology.node_order, node_series, direction)
    parent_series = node_series[parent]
    children_series = [node_series[child] for child in breakout.children]
    _, identity_holds, gap_badge = _checked_gap(
        parent, breakout, parent_series, children_series, titles[parent]
    )
    # `_checked_gap` has refused a zero parent level, so the start divides safely.
    first, last = parent_series[0], parent_series[-1]
    observed = (last - first) / first * 100.0
    shares = _breakout_contributions(
        op,
        first,
        _multiplicative_delta(parent_series) if op == "x" else observed,
        [values[0] for values in children_series],
        [values[-1] for values in children_series],
        identity_holds=identity_holds,
    )
    # Percentage points of the parent's change, or that many hundredths of its start.
    scale = 1.0 if units == "percent" else first / 100.0
    after = _subtotals_after(subtotals, breakout, order=order, max_steps=max_steps)
    entries: list[Step | Subtotal] = []
    for child, share in zip(breakout.children, shares, strict=True):
        # A child with an interval is judged by it; one without keeps the tree's role.
        interval = None if intervals is None else intervals.get(child)
        entries.append(
            Step(
                titles[child],
                value=share * scale,
                interval=interval,
                role=roles[child] if interval is None else None,
            )
        )
        entries.extend(Subtotal(label) for label in after.get(child, ()))
    periods = (period_label(x_values[0]), period_label(x_values[-1]))
    observed_total = None
    if op == "+":
        observed_total = observed if units == "percent" else last - first
    return _Bridge(
        entries=tuple(entries),
        observed_total=observed_total,
        start=Level(periods[0], first, periods[1]) if units == "level" else None,
        op=op,
        gap_badge=gap_badge,
        own_changes=tuple(
            _own_change_subtitle(values, _CHANGE_FORMAT) for values in children_series
        ),
        parent_levels=(first, last),
        parent_role=roles[parent],
        periods=periods,
    )


def _validate_inputs(
    series: object,
    titles: object,
    parent: object,
    breakout: object,
    fmt: object,
    *,
    units: object,
    subtotals: object,
    intervals: object,
    level_fmt: object,
    direction: object,
    period_label: object,
    chrome: object,
    width: object,
) -> None:
    if not isinstance(series, Mapping):
        raise SpecError("DriverWaterfall.series must be a mapping")
    if not isinstance(titles, Mapping):
        raise SpecError("DriverWaterfall.titles must be a mapping")
    _non_empty_str(parent, name="DriverWaterfall.parent")
    if not isinstance(breakout, Breakout):
        raise SpecError("DriverWaterfall.breakout must be a Breakout")
    if not callable(fmt):
        raise SpecError("DriverWaterfall.fmt must be callable")
    if units not in _UNITS:
        raise SpecError(f"DriverWaterfall.units must be one of {_UNITS}, got {units!r}")
    if not isinstance(subtotals, Mapping):
        raise SpecError("DriverWaterfall.subtotals must be a mapping")
    if intervals is not None:
        if not isinstance(intervals, Mapping):
            raise SpecError("DriverWaterfall.intervals must be a mapping or None")
        unknown = [child for child in intervals if child not in breakout.children]
        if unknown:
            raise SpecError(
                f"DriverWaterfall.intervals names {unknown}, which are not children of "
                f"breakout {breakout.key!r}"
            )
    if not callable(level_fmt):
        raise SpecError("DriverWaterfall.level_fmt must be callable")
    if direction not in _DIRECTIONS:
        raise SpecError("DriverWaterfall.direction must be valid")
    if not callable(period_label):
        raise SpecError("DriverWaterfall.period_label must be callable")
    if not isinstance(chrome, CardChrome):
        raise SpecError("DriverWaterfall.chrome must be a CardChrome")
    if isinstance(width, bool) or not isinstance(width, int) or width < 1:
        raise SpecError("DriverWaterfall.width must be a positive int")


def _tooltip_inputs(
    tooltip: Tooltip | None,
    tooltip_values: Sequence[TooltipValues],
    bridge: _Bridge,
    breakout: Breakout,
) -> tuple[Tooltip | None, tuple[TooltipValues, ...]]:
    """Return the renderer's tooltip and extras; each child's own change leads the caller's."""
    extras = _canonical(tooltip_values, name="DriverWaterfall.tooltip_values")
    size = len(breakout.children)
    for index, extra in enumerate(extras):
        if not isinstance(extra, TooltipValues) or len(extra.values) != size:
            raise SpecError(
                f"DriverWaterfall.tooltip_values[{index}] must be TooltipValues with one "
                f"value per child of breakout {breakout.key!r} ({size})"
            )
    caller = cast(tuple[TooltipValues, ...], extras)
    if tooltip is None:
        # The renderer refuses extras without a tooltip.
        return None, caller
    if tooltip.value_label == "Value":  # `Tooltip`'s default: name what the bars are
        tooltip = replace(tooltip, value_label="Contribution")
    return tooltip, (TooltipValues("Own change", bridge.own_changes), *caller)


def DriverWaterfall(  # noqa: PLR0913
    series: Mapping[str, Sequence[float]],
    titles: Mapping[str, str],
    parent: str,
    breakout: Breakout,
    fmt: Format,
    x: Sequence[float],
    *,
    units: Units = "percent",
    orientation: Literal["horizontal", "vertical"] = "horizontal",
    order: Literal["given", "magnitude"] = "given",
    max_steps: int | None = None,
    subtotals: Mapping[str, str] = _NO_SUBTOTALS,
    intervals: Mapping[str, tuple[float, float]] | None = None,
    total_interval: tuple[float, float] | None = None,
    ci: float = 0.90,
    ci_label: str | None = None,
    level_fmt: Format = _LEVEL_FORMAT,
    total_label: str = "Total change",
    direction: Direction = "higher_is_better",
    period_label: Callable[[float], str] = default_period_label,
    domain: tuple[float, float] | None = None,
    tooltip: Tooltip | None = None,
    tooltip_values: Sequence[TooltipValues] = (),
    theme: Theme = DEFAULT,
    chrome: CardChrome = DEFAULT_CHROME,
    width: int = 560,
    height: int | None = None,
) -> Card:
    """Draw one `DriverTree` breakout as a waterfall card, from ``x[0]`` to ``x[-1]``.

    Takes `DriverTree`'s ``series``, ``titles``, ``fmt`` and ``x``, plus one parent and
    one of its breakouts, and draws each child's contribution to the parent's change as
    a step. Without ``intervals`` the steps, their roles and the ``×`` gap badge equal
    the tree's wire contributions, node roles and badge for the same breakout, including
    an inferred operator (``Breakout(op=None)``). One documented difference: an additive
    breakout whose children do not add up to the parent's change gets an
    ``"Unattributed"`` step whenever the gap does not format to zero under ``fmt``, even
    below the tree's ``RESIDUAL_WARN``, so the total bar always shows the observed
    change. A ``×`` breakout gets no such step; its total is the sum of the scaled log
    shares.

    Parameters
    ----------
    series, titles
        Level series and display titles by node id, as for `DriverTree`; at least two
        observations. Only the parent and the breakout's children are read.
    parent
        The node whose change is decomposed; its title heads the card.
    breakout
        The decomposition drawn, one step per child in order.
    fmt
        Formats step values, level bars and ticks.
    x
        Strictly increasing, evenly spaced coordinates, as for `DriverTree`. The bridge
        runs from the first to the last; slice the series for another pair.
    units
        ``"percent"``: percentage points of the parent's change (`DriverTree`'s
        contributions). ``"absolute"``: the parent's units (points × the parent's start
        ÷ 100). ``"level"``: absolute steps on a level axis from the parent's first
        level to its first level plus the total, labelled by `period_label`.
    orientation, order, max_steps, total_interval, ci, ci_label, total_label, domain
        As for `coeftable.plots.waterfall`.
    subtotals
        Subtotal label to the child it follows, e.g. ``{"Funnel": "conversion"}``.
    intervals
        Whiskers per child id, in `units`. A child with an interval is coloured by it;
        a child without one keeps the tree's role.
    level_fmt
        Formats the parent's two levels in the subtitle.
    direction
        Which sign of change is favorable.
    period_label
        Names ``x[0]`` and ``x[-1]`` in the subtitle and on level bars.
    tooltip
        Attach bar inspection. Each step lists its child's own percent change; the
        primary value is labelled ``"Contribution"`` unless ``value_label`` is set.
    tooltip_values
        Extra measures, one value per child of `breakout`; requires `tooltip`.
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
    """
    _validate_inputs(
        series,
        titles,
        parent,
        breakout,
        fmt,
        units=units,
        subtotals=subtotals,
        intervals=intervals,
        level_fmt=level_fmt,
        direction=direction,
        period_label=period_label,
        chrome=chrome,
        width=width,
    )
    _check_frame(orientation, height)
    bridge = _bridge(
        series,
        titles,
        parent,
        breakout,
        x,
        units=units,
        subtotals=subtotals,
        order=order,
        max_steps=max_steps,
        intervals=intervals,
        direction=direction,
        period_label=period_label,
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

    first, last = bridge.parent_levels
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
    levels = " \u2192 ".join(
        _formatted(level_fmt, value, name="DriverWaterfall.level_fmt") for value in (first, last)
    )
    return Card(
        titles[parent],
        content=tuple(content),
        subtitle=f"{levels} \u00b7 {bridge.periods[0]} \u2192 {bridge.periods[1]}",
        width=width,
        chrome=chrome,
        theme=theme,
    )
