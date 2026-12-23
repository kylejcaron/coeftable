"""``DriverTree``: a composition root assembling every R4 cluster.

This and ``waterfall.py`` (``DriverWaterfall``, which draws one of these
decompositions as a waterfall card from the helpers below) are the graph
package's composition roots: the modules allowed to import their siblings
freely. Honesty statistics (``honesty.py``), timeline fan-out
(``timeline.py``), breakout switching (``breakout.py``), and the report
composite (``report.py``) stay mutually independent -- ``DriverTree`` and
``DriverWaterfall`` are where their outputs meet, and nowhere else.
``DriverTree`` is glue over
already-public primitives: it derives a topology from ``breakouts``, applies
the honesty thresholds from ``coeftable.graph.honesty`` per decomposition,
formats one wire per real parent/child edge, lays every card out with the
same layered barycenter helpers ``MetricTree`` uses (giving every breakout
alternative's children the *same* (layer, slot) coordinates so the kernel's
shared-position proof accepts them), wires up ``breakout_control`` /
``partition_rules`` per switcher, and finally wraps the ``Graph`` in a
``GraphReport`` whose header is a timeline strip sized to the canvas when
there is something to put in it.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, cast

from narwhals.typing import IntoDataFrame

from coeftable._long_frame import level_inputs
from coeftable._svg_layout import _clip_label
from coeftable.cards import (
    DEFAULT_CHROME,
    Adornment,
    Badge,
    Callout,
    Card,
    CardChrome,
    Events,
    Metric,
    Region,
    SelectControl,
    TextBlock,
    Trend,
)

# `text_line_plan` and `_budget` carry the one place a caption's exact
# greedy-wrap math lives (mirrored by `resolve_rows` at measure time); reusing
# them here -- rather than re-deriving the same char-budget arithmetic -- is
# what keeps the line count picked below and the rows `measure_card` actually
# lays out from drifting apart. `_budget` carries a leading underscore because
# it is chrome-specific legibility math, not user-facing, but it is the one
# place this distribution's package boundary needs it crossed.
from coeftable.cards.measure import _budget, text_line_plan
from coeftable.errors import SpecError
from coeftable.format import Format, Number, _formatted
from coeftable.graph._layered import layered_positions
from coeftable.graph.breakout import (
    Breakout,
    Op,
    breakout_control,
    partition_rules,
    reject_switcher_conjunctions,
)
from coeftable.graph.honesty import (
    RESIDUAL_FAIL,
    RESIDUAL_WARN,
    combined_identity_gap,
    endpoint_interval,
    implied_series,
    infer_op,
    log_ratio,
    ribbon_bounds,
    ribbon_domain,
    tradeoff_pairs,
)
from coeftable.graph.metric_tree import _label
from coeftable.graph.model import Graph, Slot, Slotted, StateRule, Wire
from coeftable.graph.report import GraphReport
from coeftable.graph.timeline import (
    TimelineEvent,
    default_period_label,
    events_for,
    timeline_strip,
)
from coeftable.graph.topology import check_acyclic, is_acyclic
from coeftable.theme import DEFAULT, Direction, Role, Theme, role_for
from coeftable.waterfall import _residual_shows

_DIRECTIONS: tuple[Direction, ...] = ("higher_is_better", "lower_is_better", "neutral")

_CARD_WIDTH = 300

# The most decimals a level gets when its format is chosen from the data.
_MAX_LEVEL_DECIMALS = 8

# The least room for a sparkline's end label, in pixels: `Trend`'s own default.
_END_LABEL_WIDTH = 44

# Wide enough that a moderate-length caller-supplied caption sentence does
# not awkwardly wrap after just a word or two. Applied only to a root card
# that actually carries a caption -- a root card with none stays the same
# width as every other card.
_ROOT_CARD_WIDTH = 560


def _render_caption(text: str, *, periods: str) -> str:
    """Substitute a literal ``{periods}`` placeholder into `text`.

    A caller-supplied caption is arbitrary text, not a template this
    module controls, so it must never be run through `str.format`: any
    other brace in it (say, a literal ``{`` the caller wants shown
    verbatim) would either raise or silently demand an unrelated
    substitution. Plain substring replacement only ever touches the one
    placeholder this module knows about and leaves everything else --
    including unrelated braces -- untouched.
    """
    return text.replace("{periods}", periods)


def _non_empty_str(value: object, *, name: str) -> None:
    if not isinstance(value, str) or not value:
        raise SpecError(f"{name} must be a non-empty str")


def _canonical(value: object, *, name: str) -> tuple[object, ...]:
    """Snapshot an input sequence while presenting malformed inputs as specs."""
    if isinstance(value, (str, bytes)):
        raise SpecError(f"{name} must be a sequence of entries, not a string")
    try:
        return tuple(cast(Iterable[object], value))
    except TypeError as error:
        raise SpecError(f"{name} must be a sequence") from error


def _finite(value: object, *, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SpecError(f"{name} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise SpecError(f"{name} must be a finite number")
    return result


def _check_level_fmt(level_fmt: object, *, name: str) -> None:
    """Refuse a `level_fmt` that is neither a format nor a mapping of node id to format."""
    if isinstance(level_fmt, Mapping):
        for node_id, node_fmt in level_fmt.items():
            if not callable(node_fmt):
                raise SpecError(f"{name}[{node_id!r}] must be callable")
    elif level_fmt is not None and not callable(level_fmt):
        raise SpecError(f"{name} must be callable, a mapping of node id to callable, or None")


def _level_format(
    level_fmt: Format | Mapping[str, Format] | None, node_id: str, values: Sequence[float]
) -> Format:
    """Return the format of `node_id`'s levels, chosen from `values` when none is given.

    The default is a plain number, since a small level may be a rate or a dollar
    amount. It has one decimal, or enough for three significant digits of the
    largest level when that is below 1, so a rate of 0.031 does not read 0.0. The
    whole series decides, so all of a node's levels share one precision.
    """
    if isinstance(level_fmt, Mapping):
        level_fmt = cast(Mapping[str, Format], level_fmt).get(node_id)
    if level_fmt is not None:
        return level_fmt
    largest = max(abs(value) for value in values)
    if largest == 0.0 or largest >= 1.0:
        return Number(decimals=1)
    # The exponent once rounded to three digits: 0.09996 is 1.00e-01, so 0.100.
    exponent = int(f"{largest:.2e}".partition("e")[2])
    return Number(decimals=min(2 - exponent, _MAX_LEVEL_DECIMALS))


def _end_label_width(labels: Iterable[str], chrome: CardChrome) -> int:
    """Return one end-label width for every card, so their plots and x axes line up.

    It is the least width that leaves the longest label whole, but never so wide
    that a card's plot gets less than half of its content width; a label that
    still does not fit is shortened. `_clip_label` is what shortens it when the
    sparkline is drawn, so asking it here keeps the two from disagreeing.
    """
    longest = max(labels, key=len)
    content_width = _CARD_WIDTH - 2 * (chrome.padding + chrome.border_width)
    cap = max(content_width // 2, _END_LABEL_WIDTH)
    # The sparkline keeps 4px of the width clear and draws the label at 9px.
    fits = (w for w in range(_END_LABEL_WIDTH, cap) if _clip_label(longest, w - 4, 9.0) == longest)
    return next(fits, cap)


def _operator_badge_text(op: str) -> str:
    return "\u00d7 decomposition" if op == "x" else "+ slice"


@dataclass(frozen=True, slots=True)
class _Residual:
    """A computed, injected residual node: an accounting leftover, not data."""

    id: str
    parent: str
    values: tuple[float, ...]
    contribution: float
    subtitle: str


@dataclass(slots=True)
class _Topology:
    """The node/edge shape derived from `breakouts`, built up incrementally."""

    parents: tuple[str, ...]
    breakout_map: dict[str, tuple[Breakout, ...]]
    node_order: list[str] = field(default_factory=list)
    seen: set[str] = field(default_factory=set)
    roots: tuple[str, ...] = ()
    switcher_parents: tuple[str, ...] = ()

    def add_node(self, node_id: str) -> None:
        """Append `node_id` once, in first-seen order."""
        if node_id not in self.seen:
            self.seen.add(node_id)
            self.node_order.append(node_id)


@dataclass(slots=True)
class _HonestyOutcome:
    """Per-decomposition results of the honesty pass (cluster A)."""

    residuals: dict[tuple[str, str], _Residual] = field(default_factory=dict)
    gap_badges: dict[str, list[str]] = field(default_factory=dict)
    tradeoff_callouts: dict[str, list[str]] = field(default_factory=dict)


def _validate_scalars(
    titles: object,
    breakouts: object,
    fmt: object,
    level_fmt: object,
    direction: object,
    chrome: object,
    caption: object,
    strip_title: object,
    period_label: object,
) -> None:
    if not isinstance(titles, Mapping):
        raise SpecError("DriverTree.titles must be a mapping")
    if not isinstance(breakouts, Mapping):
        raise SpecError("DriverTree.breakouts must be a mapping")
    if not callable(fmt):
        raise SpecError("DriverTree.fmt must be callable")
    _check_level_fmt(level_fmt, name="DriverTree.level_fmt")
    if direction not in _DIRECTIONS:
        raise SpecError("DriverTree.direction must be valid")
    if not isinstance(chrome, CardChrome):
        raise SpecError("DriverTree.chrome must be a CardChrome")
    if caption is not None and not isinstance(caption, str):
        raise SpecError("DriverTree.caption must be a str or None")
    if strip_title is not None and not isinstance(strip_title, str):
        raise SpecError("DriverTree.strip_title must be a str or None")
    if not callable(period_label):
        raise SpecError("DriverTree.period_label must be callable")


def _format_period_count(span: float) -> str:
    """Render a period span for a caption's `{periods}` placeholder: whole numbers stay bare."""
    if span == int(span):
        return str(int(span))
    return f"{span:g}"


def _prepare_x(
    x: Sequence[float], *, name: str = "DriverTree.x", minimum: int = 3
) -> tuple[tuple[float, ...], tuple[float, float], float]:
    """Canonicalize and validate `x`, named `name` in errors, with `minimum` observations.

    `x` must be strictly increasing -- duplicate or descending coordinates
    would silently disconnect the right-hand endpoint label from the last
    observation, so both are rejected outright rather than tolerated.
    `x` must also be evenly spaced: every noise estimate downstream
    (`honesty.weekly_log_changes`, `level_noise`, `ribbon_bounds`, the
    trade-off and role checks built on them) treats each adjacent pair of
    observations as one equal period of a per-period multiplicative noise
    model, so unequal gaps would silently mis-scale that model rather than
    generalizing it. Irregular spacing is therefore rejected, naming the
    offending index and the two differing gaps, rather than accepted and
    mislabeled. Gaps are compared with a relative tolerance plus an
    absolute floor scaled to the coordinates' own floating-point
    resolution at that magnitude, rather than bit-for-bit or
    relative-only: mathematically uniform coordinates whose gaps differ
    only in the last bits of binary rounding (e.g. `0.1, 0.2, 0.3`) are
    still accepted, and so is that same uniformity after a large shift of
    origin, where subtracting two similarly large coordinates loses
    absolute precision that swamps a purely relative tolerance sized to
    the (small) gap alone. That absolute floor is a small multiple of
    `math.ulp(magnitude)` -- the local gap between representable floats
    at that magnitude -- not a fixed fraction of the magnitude itself:
    a fraction would grow linearly with the origin and eventually
    swallow real irregularity (at a magnitude of `1e9`, `1e-9 *
    magnitude` is about `1`, so gaps of `1` and `2` would compare equal),
    whereas `math.ulp` tracks only the cancellation error actually
    incurred by the subtraction. A gap that differs by more than that
    combined tolerance is real irregularity, not rounding. A caption's
    `{periods}` placeholder, if used, substitutes the coordinates' own span
    (`x[-1] - x[0]`), measured directly from the endpoints rather than
    recomputed as `(len(x) - 1)` times the shared gap -- the two are only
    approximately equal once the tolerated per-gap rounding is accounted
    for, not exactly equal.
    """
    raw = _canonical(x, name=name)
    x_values = tuple(_finite(value, name=name) for value in raw)
    if len(x_values) < minimum:
        raise SpecError(f"{name} must have at least {minimum} observations")
    gap = x_values[1] - x_values[0]
    magnitude = max(abs(value) for value in x_values)
    for index in range(1, len(x_values)):
        previous, current = x_values[index - 1], x_values[index]
        if current <= previous:
            raise SpecError(
                f"{name} must be strictly increasing: "
                f"x[{index}]={current!r} is not greater than x[{index - 1}]={previous!r}"
            )
        this_gap = current - previous
        if not math.isfinite(this_gap):
            raise SpecError(
                f"{name} gaps must be finite: "
                f"x[{index}] - x[{index - 1}] overflows to {this_gap!r}"
            )
        if not math.isclose(this_gap, gap, rel_tol=1e-9, abs_tol=4 * math.ulp(magnitude)):
            raise SpecError(
                f"{name} must be evenly spaced: "
                f"x[{index}] - x[{index - 1}]={this_gap!r} differs from the first gap "
                f"x[1] - x[0]={gap!r}"
            )
    # Individually finite coordinates can still straddle a span that overflows,
    # e.g. (-1e308, 0, 1e308). The span feeds the period count and the plot
    # projection, so an infinite one has to be refused here rather than
    # surfacing later as a raw arithmetic error or non-finite geometry.
    span = x_values[-1] - x_values[0]
    if not math.isfinite(span):
        raise SpecError(
            f"{name} spans too many orders of magnitude: x[-1] - x[0] overflows to {span!r}"
        )
    return x_values, (x_values[0], x_values[-1]), span


def _build_breakout_map(
    breakouts: Mapping[str, Sequence[Breakout]],
) -> dict[str, tuple[Breakout, ...]]:
    breakout_map: dict[str, tuple[Breakout, ...]] = {}
    for parent in breakouts:
        _non_empty_str(parent, name="DriverTree.breakouts key")
        entries = _canonical(breakouts[parent], name=f"DriverTree.breakouts[{parent!r}]")
        if not entries:
            raise SpecError(f"DriverTree.breakouts[{parent!r}] must not be empty")
        for index, entry in enumerate(entries):
            if not isinstance(entry, Breakout):
                raise SpecError(f"DriverTree.breakouts[{parent!r}][{index}] must be a Breakout")
        breakout_map[parent] = cast(tuple[Breakout, ...], entries)
    return breakout_map


def _build_topology(breakout_map: dict[str, tuple[Breakout, ...]]) -> _Topology:
    topology = _Topology(parents=tuple(breakout_map), breakout_map=breakout_map)
    for parent in topology.parents:
        topology.add_node(parent)
        for breakout in breakout_map[parent]:
            for child in breakout.children:
                topology.add_node(child)

    all_children = {
        child
        for parent in topology.parents
        for breakout in breakout_map[parent]
        for child in breakout.children
    }
    topology.roots = tuple(
        node_id for node_id in topology.node_order if node_id not in all_children
    )
    if not topology.roots:
        raise SpecError("DriverTree topology has no root: every node is someone's child")
    topology.switcher_parents = tuple(
        parent for parent in topology.parents if len(breakout_map[parent]) >= 2
    )
    return topology


def _resolved_op(breakout: Breakout) -> Op:
    """Return the operator `_resolve_operators` has already made concrete.

    `Breakout.op` is optional so a caller may leave it to be derived, but
    every consumer below runs after resolution, where it is always set. Stating
    that invariant once here beats narrowing at each use site.
    """
    if breakout.op is None:  # pragma: no cover - resolution runs before any consumer
        raise SpecError(f"breakout {breakout.key!r} has an unresolved operator")
    return breakout.op


def _resolve_operators(
    breakout_map: dict[str, tuple[Breakout, ...]],
    node_series: dict[str, tuple[float, ...]],
) -> dict[str, tuple[Breakout, ...]]:
    """Replace every unspecified operator with the one the series imply.

    Runs after the series are collected and validated, so inference sees the
    same numbers the honesty checks will, and a missing or malformed series
    still produces its own error first rather than an inference failure that
    would point at the wrong thing.

    The returned map holds only concrete operators, so every consumer
    downstream reads `breakout.op` without caring whether it was declared or
    derived.
    """
    resolved: dict[str, tuple[Breakout, ...]] = {}
    for parent, breakouts in breakout_map.items():
        entries: list[Breakout] = []
        for breakout in breakouts:
            if breakout.op is not None:
                entries.append(breakout)
                continue
            children_series = [node_series[child] for child in breakout.children]
            try:
                op = infer_op(node_series[parent], children_series)
            except SpecError as exc:
                raise SpecError(f"breakout {breakout.key!r} on {parent!r}: {exc}") from exc
            entries.append(replace(breakout, op=op))
        resolved[parent] = tuple(entries)
    return resolved


def _collect_node_series(
    topology: _Topology,
    series: Mapping[str, Sequence[float]],
    titles: Mapping[str, str],
    x_values: tuple[float, ...],
) -> dict[str, tuple[float, ...]]:
    for node_id in topology.node_order:
        if node_id not in series:
            raise SpecError(f"DriverTree.series is missing an entry for {node_id!r}")
        if node_id not in titles:
            raise SpecError(f"DriverTree.titles is missing an entry for {node_id!r}")

    node_series: dict[str, tuple[float, ...]] = {}
    for node_id in topology.node_order:
        name = f"DriverTree.series[{node_id!r}]"
        raw = _canonical(series[node_id], name=name)
        values = tuple(_finite(value, name=name) for value in raw)
        if len(values) != len(x_values):
            raise SpecError(f"DriverTree.series[{node_id!r}] must match DriverTree.x in length")
        node_series[node_id] = values
    return node_series


def _raw_edges(topology: _Topology) -> tuple[tuple[str, str], ...]:
    return tuple(
        (parent, child)
        for parent in topology.parents
        for breakout in topology.breakout_map[parent]
        for child in breakout.children
    )


def _build_rep_mapping(topology: _Topology) -> dict[str, str]:
    """Map every non-default alternative child to its default sibling.

    Alternative children of one breakout must occupy the *same* (layer,
    slot) position, so only the default alternative gets a real position;
    every other alternative's children resolve through this map to it.
    """
    rep: dict[str, str] = {}
    for parent in topology.parents:
        breakout_list = topology.breakout_map[parent]
        if len(breakout_list) < 2:
            continue
        default = breakout_list[0]
        for alt in breakout_list[1:]:
            if len(alt.children) != len(default.children):
                raise SpecError(
                    f"breakout alternatives for {parent!r} must have the same number of "
                    "children so they can share a position"
                )
            for index, child in enumerate(alt.children):
                rep[child] = default.children[index]
    return rep


def _resolve_rep(node_id: str, rep: dict[str, str]) -> str:
    current = node_id
    visited: set[str] = set()
    while current in rep:
        if current in visited:
            raise SpecError(f"breakout representative mapping cycles at {current!r}")
        visited.add(current)
        current = rep[current]
    return current


def _has_multiplicative_noise(values: Sequence[float]) -> bool:
    """Whether a log-scale noise model is defined for this series.

    The noise estimates work in log space, so they need every level to
    be finite and strictly positive. A series that touches zero or goes
    negative is not malformed -- a churn term subtracts from its parent, and a
    net figure can legitimately cross zero -- it simply has no logarithm, so no
    band and no ribbon can be derived for it.
    """
    return all(math.isfinite(value) and value > 0.0 for value in values)


def _compute_node_roles(
    node_order: list[str], node_series: dict[str, tuple[float, ...]], direction: Direction
) -> dict[str, Role]:
    node_role: dict[str, Role] = {}
    for node_id in node_order:
        values = node_series[node_id]
        if not _has_multiplicative_noise(values):
            # No log-scale band exists, so no direction can be claimed.
            # This is the same treatment an injected residual already gets:
            # the card renders, stated as inconclusive rather than refused.
            node_role[node_id] = "inconclusive"
            continue
        _, lower, upper = endpoint_interval(values)
        node_role[node_id] = role_for(lower, upper, 0.0, direction)
    return node_role


def _reserve_residual_id(
    resid_id: str,
    pair: tuple[str, str],
    seen_nodes: set[str],
    resid_ids: dict[str, tuple[str, str]],
) -> None:
    """Claim `resid_id` for `pair`, rejecting an id collision.

    Rejects collision with either a declared node or an earlier residual
    generated from a different pair. Ids are formed by joining a parent
    and a breakout key with `_`, so distinct pairs like `("a_b", "c")` and
    `("a", "b_c")` can collide on the same string; silently letting the
    second overwrite the first's card and series would be a
    data-integrity bug, not a shrug.
    """
    if resid_id in seen_nodes:
        raise SpecError(f"residual id {resid_id!r} collides with a declared node")
    prior = resid_ids.get(resid_id)
    if prior is not None:
        raise SpecError(
            f"residual id {resid_id!r} collides between breakouts {prior!r} and {pair!r}"
        )
    resid_ids[resid_id] = pair


def _identity_check(
    parent_series: Sequence[float], children_series: Sequence[Sequence[float]], op: Op
) -> tuple[float, bool]:
    """Return a decomposition's identity gap and whether the identity holds.

    The one place the `RESIDUAL_WARN` rule lives: the gap badge and implied-identity
    scaling key off this same combined gap, so a mismatch large enough to change the
    scaling always surfaces a badge too. An additive breakout past it always gets a
    residual; `_additive_residual` also adds one for a smaller gap that shows. Never raises
    on a large gap; `_checked_gap` adds the `RESIDUAL_FAIL` refusal.
    """
    gap = combined_identity_gap(parent_series, children_series, op)
    return gap, gap <= RESIDUAL_WARN


def _checked_gap(
    parent: str,
    breakout: Breakout,
    parent_series: Sequence[float],
    children_series: Sequence[Sequence[float]],
    title: str,
) -> tuple[float, bool, str | None]:
    """Return a breakout's identity gap, whether the identity holds, and its `×` badge text.

    The identity holds when the gap is within `RESIDUAL_WARN`; a `×` breakout past it
    gets the badge text (an additive one gets a residual instead, so `None`). A gap
    past `RESIDUAL_FAIL` refuses the breakout, naming the parent by `title`.
    """
    gap, identity_holds = _identity_check(parent_series, children_series, _resolved_op(breakout))
    if gap > RESIDUAL_FAIL:
        coverage = (1.0 - gap) * 100.0
        raise SpecError(
            f"breakout {breakout.key!r} on {parent!r} explains {coverage:.1f}% of "
            f"{title!r}; a decomposition explaining under 80% is not a decomposition"
        )
    badge = None if identity_holds or breakout.op == "+" else f"{breakout.key} gap {gap:.0%}"
    return gap, identity_holds, badge


def _additive_residual(
    parent_series: Sequence[float],
    children_series: Sequence[Sequence[float]],
    fmt: Format,
    *,
    identity_holds: bool,
) -> tuple[tuple[float, ...], float] | None:
    """Return an additive breakout's leftover levels and contribution, or None if it has none.

    Past `RESIDUAL_WARN` there is always a residual. Within it, there is one when the
    parent's change minus its children's contributions would show under `fmt`, by the
    same arithmetic and rule as `DriverWaterfall`'s "Unattributed" step.
    """
    implied = implied_series(children_series, "+")
    levels = tuple(p - i for p, i in zip(parent_series, implied, strict=True))
    start = parent_series[0]
    if not identity_holds:
        return levels, (levels[-1] - levels[0]) / start * 100.0
    change = (parent_series[-1] - start) / start * 100.0
    contributions = _breakout_contributions(
        "+",
        start,
        change,
        [series[0] for series in children_series],
        [series[-1] for series in children_series],
        identity_holds=True,
    )
    gap = change - math.fsum(contributions)
    return (levels, gap) if _residual_shows(fmt, gap, (change, *contributions)) else None


def _apply_breakout_honesty(
    parent: str,
    breakout: Breakout,
    node_series: dict[str, tuple[float, ...]],
    node_role: dict[str, Role],
    titles: Mapping[str, str],
    fmt: Format,
    seen_nodes: set[str],
    outcome: _HonestyOutcome,
    resid_ids: dict[str, tuple[str, str]],
) -> None:
    """Check one breakout's identity gap and trade-offs (cluster A3 + A4)."""
    parent_series = node_series[parent]
    children_series = [node_series[child] for child in breakout.children]
    gap, identity_holds, badge = _checked_gap(
        parent, breakout, parent_series, children_series, titles[parent]
    )
    if badge is not None:
        outcome.gap_badges.setdefault(parent, []).append(badge)
    residual = (
        _additive_residual(parent_series, children_series, fmt, identity_holds=identity_holds)
        if _resolved_op(breakout) == "+"
        else None
    )
    if residual is not None:
        resid_id = f"resid_{parent}_{breakout.key}"
        _reserve_residual_id(resid_id, (parent, breakout.key), seen_nodes, resid_ids)
        subtitle = (
            "unexplained part of the change"
            if identity_holds
            else f"identity residual ({gap:.0%} of {titles[parent]})"
        )
        outcome.residuals[(parent, breakout.key)] = _Residual(
            resid_id, parent, *residual, subtitle
        )

    non_muted = [
        (child, node_series[child])
        for child in breakout.children
        if node_role[child] != "inconclusive"
    ]
    pairs = tradeoff_pairs(non_muted)
    if pairs:
        # Pairs are keyed by child id, not title: titles are not required to
        # be unique, so a title-keyed lookup could resolve a duplicate title
        # to the wrong sibling and host the warning on a non-participating
        # or muted card. Ids are resolved directly; titles are substituted
        # only when formatting the display text below.
        text = "\u26a0 trade-off: " + "; ".join(
            f"{titles[a]} \u2194 {titles[b]} (r={r:.2f})" for a, b, r in pairs
        )
        # Host the warning on a participating child, never on the parent. The
        # parent card is visible under every option, so a warning about one
        # alternative's siblings would survive a switch and keep naming cards
        # the reader can no longer see. A child hides and shows with its own
        # alternative, so the warning appears exactly when its subject does.
        host = pairs[0][0]
        outcome.tradeoff_callouts.setdefault(host, []).append(text)


def _apply_honesty(
    topology: _Topology,
    node_series: dict[str, tuple[float, ...]],
    node_role: dict[str, Role],
    titles: Mapping[str, str],
    fmt: Format,
) -> _HonestyOutcome:
    outcome = _HonestyOutcome()
    resid_ids: dict[str, tuple[str, str]] = {}
    for parent in topology.parents:
        for breakout in topology.breakout_map[parent]:
            _apply_breakout_honesty(
                parent,
                breakout,
                node_series,
                node_role,
                titles,
                fmt,
                topology.seen,
                outcome,
                resid_ids,
            )
    return outcome


def _validated_events(
    events: Sequence[TimelineEvent], *, known: set[str]
) -> tuple[TimelineEvent, ...]:
    """Snapshot events and reject references to nodes that do not exist."""
    canonical = _canonical(events, name="DriverTree.events")
    result: list[TimelineEvent] = []
    for index, event in enumerate(canonical):
        if not isinstance(event, TimelineEvent):
            raise SpecError(f"DriverTree.events[{index}] must be a TimelineEvent")
        unknown = sorted(set(event.affects) - known)
        if unknown:
            raise SpecError(
                f"DriverTree.events[{index}] ({event.label!r}) affects unknown nodes {unknown}"
            )
        result.append(event)
    return tuple(result)


def _register_residuals(
    topology: _Topology,
    outcome: _HonestyOutcome,
    node_series: dict[str, tuple[float, ...]],
    node_role: dict[str, Role],
) -> dict[str, _Residual]:
    """Fold injected residuals into the node set, and index them by id."""
    residual_by_id: dict[str, _Residual] = {}
    for resid in outcome.residuals.values():
        node_series[resid.id] = resid.values
        node_role[resid.id] = "inconclusive"
        topology.add_node(resid.id)
        residual_by_id[resid.id] = resid
    return residual_by_id


def _multiplicative_identity_delta(total_sum: float) -> float:
    """`100 * expm1(total_sum)`, the parent's change under an exact identity.

    Guards against a combined log ratio too large to express as a
    percentage without overflowing the exponential.
    """
    try:
        return 100.0 * math.expm1(total_sum)
    except OverflowError as exc:
        raise SpecError(
            f"a combined log ratio of {total_sum!r} is too large to express as a percentage"
        ) from exc


# `parent_delta / total_sum` spreads the parent's own observed percentage
# change across children in proportion to each child's share of the
# combined log change -- correct, and self-consistent (the shares always
# sum back to `parent_delta`), for any `total_sum != 0`. Two problems only
# show up as `total_sum` nears zero -- e.g. two factors that roughly offset
# (one doubling, another halving):
#
# 1. When the decomposition is genuinely *exact* (parent == product of
#    children at both endpoints), `parent_delta` is itself forced to
#    `100 * expm1(total_sum)`, so dividing two independently-observed
#    values that are both converging on zero amplifies float noise into
#    an unbounded share. `_multiplicative_identity_delta(total_sum) /
#    total_sum` sidesteps that: it is the same quantity in the
#    `expm1(total) / total -> 1` continuous-compounding limit, computed
#    from `total_sum` alone rather than from two near-zero observations,
#    so it stays smooth (no floor, no branch) across the *entire* range,
#    not just near zero.
# 2. When the decomposition is only *approximate* -- the factors' combined
#    log change cancels while the parent still moved for some other
#    reason -- that limit does not apply: forcing every share toward the
#    flat 100.0 collapses two real, offsetting moves down to a sum of
#    ~0%, silently misreporting a parent that plainly did move. In that
#    case the honest scale is still `parent_delta / total_sum`, however
#    large a number it produces, because it is the only value under which
#    the shares keep summing to what the parent actually did; the
#    decomposition's own identity gap -- the very same value that decides
#    `identity_holds` below and is reported on the parent as a badge --
#    is what tells the reader not to trust the individual factors' split.
def _multiplicative_scale(parent_delta: float, total_sum: float, identity_holds: bool) -> float:
    """Percentage-point scale applied to each child's log ratio (C3)."""
    if total_sum == 0.0:
        # The one true singularity: no finite scale can spread a nonzero
        # parent delta across children whose combined log change is
        # exactly zero. The identity's own limit is the least-wrong
        # answer available; the identity-gap badge (if the parent's
        # actual move disagrees) still surfaces the shortfall.
        return 100.0
    if identity_holds:
        return _multiplicative_identity_delta(total_sum) / total_sum
    return parent_delta / total_sum


def _breakout_contributions(
    op: Op,
    parent_start: float,
    parent_delta: float,
    child_starts: Sequence[float],
    child_ends: Sequence[float],
    *,
    identity_holds: bool,
) -> tuple[float, ...]:
    """Each child's contribution to its parent's change, in percentage points (C3).

    An additive slice's contribution is the child's level change over the parent's
    start. A multiplicative breakout spreads the parent's observed percent change
    `parent_delta` across children by their share of the combined log change (see
    `_multiplicative_scale`); `parent_delta` and `identity_holds` only matter there.
    """
    if op == "+":
        return tuple(
            (end - start) / parent_start * 100.0
            for start, end in zip(child_starts, child_ends, strict=True)
        )
    totals = tuple(
        log_ratio(end, start) for start, end in zip(child_starts, child_ends, strict=True)
    )
    scale = _multiplicative_scale(parent_delta, math.fsum(totals), identity_holds)
    return tuple(total * scale for total in totals)


def _compute_contributions(
    topology: _Topology,
    node_series: dict[str, tuple[float, ...]],
    residuals: dict[tuple[str, str], _Residual],
) -> dict[tuple[str, str], float]:
    """C3: additive slices vs. multiplicative log-share attribution."""
    contribution_by_edge: dict[tuple[str, str], float] = {}
    for parent in topology.parents:
        parent_series = node_series[parent]
        # `parent_delta` is derived on the log scale and so needs a strictly
        # positive parent, but only the multiplicative branch consumes it. It
        # is computed there rather than here so a signed parent whose breakouts
        # are all additive -- churn split by reason, say, where every level is
        # negative -- is not pushed through a positivity check its own
        # decomposition never needed.
        for breakout in topology.breakout_map[parent]:
            children_series = [node_series[child] for child in breakout.children]
            op = _resolved_op(breakout)
            if op == "+":
                # Additive contributions read neither the parent's delta nor the gap.
                parent_delta, identity_holds = math.nan, True
            else:
                parent_delta = endpoint_interval(parent_series)[0]
                # The same rule as the gap badge (`_identity_check`), so any
                # mismatch large enough to trigger the `parent_delta / total_sum`
                # fallback always surfaces the badge too. Not `_checked_gap`: this
                # never refuses, that is the honesty pass's job.
                _, identity_holds = _identity_check(parent_series, children_series, "x")
            shares = _breakout_contributions(
                op,
                parent_series[0],
                parent_delta,
                [series[0] for series in children_series],
                [series[-1] for series in children_series],
                identity_holds=identity_holds,
            )
            for child, share in zip(breakout.children, shares, strict=True):
                contribution_by_edge[(parent, child)] = share
            resid = residuals.get((parent, breakout.key))
            if resid is not None:
                contribution_by_edge[(parent, resid.id)] = resid.contribution
    return contribution_by_edge


def _build_wires(
    topology: _Topology,
    residuals: dict[tuple[str, str], _Residual],
    contribution_by_edge: dict[tuple[str, str], float],
    node_role: dict[str, Role],
    fmt: Format,
) -> list[Wire]:
    wires: list[Wire] = []

    def add_wire(src: str, dst: str) -> None:
        contribution = contribution_by_edge[(src, dst)]
        label = _label(fmt, contribution)
        role = node_role[dst]
        if role == "inconclusive":
            label = f"{label} \u00b7 ns"
        wires.append(Wire(id=f"w{len(wires)}", src=src, dst=dst, label=label, label_role=role))

    for parent in topology.parents:
        for breakout in topology.breakout_map[parent]:
            for child in breakout.children:
                add_wire(parent, child)
            resid = residuals.get((parent, breakout.key))
            if resid is not None:
                add_wire(parent, resid.id)
    return wires


def _cyclic_nodes(
    node_ids: tuple[str, ...], edges: tuple[tuple[str, str], ...]
) -> tuple[str, ...]:
    """Nodes that actually lie on a cycle (Kosaraju SCCs of size > 1, or a self-edge).

    Kahn's algorithm alone only identifies nodes that never reach indegree
    zero, which is every node stuck *downstream* of a cycle as well as the
    cycle's own members -- naming all of them would blame innocent
    descendants. Strongly connected components pin down only the nodes
    genuinely reachable from themselves.
    """
    outgoing: dict[str, list[str]] = {node_id: [] for node_id in node_ids}
    incoming: dict[str, list[str]] = {node_id: [] for node_id in node_ids}
    for src, dst in edges:
        outgoing[src].append(dst)
        incoming[dst].append(src)

    finish_order: list[str] = []
    seen: set[str] = set()
    for start in node_ids:
        if start in seen:
            continue
        seen.add(start)
        stack: list[tuple[str, Iterator[str]]] = [(start, iter(outgoing[start]))]
        while stack:
            node_id, children = stack[-1]
            child = next((c for c in children if c not in seen), None)
            if child is None:
                finish_order.append(node_id)
                stack.pop()
            else:
                seen.add(child)
                stack.append((child, iter(outgoing[child])))

    component: dict[str, str] = {}
    for root in reversed(finish_order):
        if root in component:
            continue
        component[root] = root
        frontier: list[str] = [root]
        while frontier:
            node_id = frontier.pop()
            for parent in incoming[node_id]:
                if parent not in component:
                    component[parent] = root
                    frontier.append(parent)

    self_loops = {src for src, dst in edges if src == dst}
    component_size: dict[str, int] = {}
    for root in component.values():
        component_size[root] = component_size.get(root, 0) + 1
    cyclic = {
        node_id
        for node_id in node_ids
        if component_size[component[node_id]] > 1 or node_id in self_loops
    }
    return tuple(sorted(cyclic))


def _check_layout_acyclic(
    canonical_ids: tuple[str, ...], canonical_edges: list[tuple[str, str, float | None]]
) -> None:
    """Validate the edges layout actually walks, not just the raw breakout ones.

    Collapsing a non-default alternative onto its default sibling (`rep`)
    can introduce a cycle the raw edges never had -- an alternative that
    decomposes into its own sibling's representative collapses to a
    self-edge. `layered_positions` would reject that too, but only with a
    generic message; naming the cyclic nodes here requires running first.
    """
    pairs = tuple((src, dst) for src, dst, _ in canonical_edges)
    if is_acyclic(canonical_ids, pairs):
        return
    cyclic = _cyclic_nodes(canonical_ids, pairs)
    raise SpecError(
        "breakout layout is cyclic once alternatives collapse to shared positions: "
        f"{', '.join(cyclic)}"
    )


def _compute_layout(
    topology: _Topology, rep: dict[str, str], residuals: dict[tuple[str, str], _Residual]
) -> tuple[Slot, ...]:
    """Reuse the shared layered-position helper (also used by MetricTree) on the collapsed tree.

    Only the *default* alternative's children ever get a real position;
    every other alternative resolves through `rep` to it, so alternatives
    share a box by construction rather than by any hiding trick.
    """
    canonical_ids: list[str] = []
    canonical_seen: set[str] = set()
    canonical_edges: list[tuple[str, str, float | None]] = []

    def add_canonical(node_id: str) -> None:
        if node_id not in canonical_seen:
            canonical_seen.add(node_id)
            canonical_ids.append(node_id)

    for parent in topology.parents:
        rp = _resolve_rep(parent, rep)
        add_canonical(rp)
        default = topology.breakout_map[parent][0]
        for child in default.children:
            rc = _resolve_rep(child, rep)
            add_canonical(rc)
            canonical_edges.append((rp, rc, None))
        for breakout in topology.breakout_map[parent]:
            resid = residuals.get((parent, breakout.key))
            if resid is not None:
                add_canonical(resid.id)
                canonical_edges.append((rp, resid.id, None))

    _check_layout_acyclic(tuple(canonical_ids), canonical_edges)
    positions = layered_positions(
        tuple(canonical_ids), tuple((src, dst) for src, dst, _ in canonical_edges)
    )
    canonical_position = {
        card_id: Slot(card_id, layer, slot) for card_id, layer, slot in positions
    }

    return tuple(
        Slot(
            node_id,
            canonical_position[_resolve_rep(node_id, rep)].layer,
            canonical_position[_resolve_rep(node_id, rep)].slot,
        )
        for node_id in topology.node_order
    )


def _residual_edges(
    residuals: dict[tuple[str, str], _Residual],
) -> tuple[tuple[str, str], ...]:
    """One `(parent, resid.id)` edge per injected residual, in registration order."""
    return tuple((parent, resid.id) for (parent, _breakout_key), resid in residuals.items())


def _build_switcher_state(
    topology: _Topology,
    residuals: dict[tuple[str, str], _Residual],
    edges: tuple[tuple[str, str], ...],
) -> tuple[list[StateRule], dict[str, SelectControl]]:
    rules: list[StateRule] = []
    select_controls: dict[str, SelectControl] = {}
    for parent in topology.switcher_parents:
        key = f"{parent}_breakout"
        breakout_list = topology.breakout_map[parent]
        select_controls[parent] = breakout_control(breakout_list, key=key)
        residual_children = {
            breakout.key: residuals[(parent, breakout.key)].id
            for breakout in breakout_list
            if (parent, breakout.key) in residuals
        }
        rules.extend(
            partition_rules(parent, key, breakout_list, edges, residual_children=residual_children)
        )
    return rules, select_controls


def _observed_domain(values: Sequence[float]) -> tuple[float, float]:
    """Pad a signed series's own extent; no ribbon exists to derive it from.

    Serves any series without a multiplicative noise model: an injected
    residual, which is signed by nature -- zero where children exactly
    explain the parent, negative where they over-explain it -- and equally a
    declared child that goes negative, such as a churn term. `ribbon_bounds`
    works in log space and requires strictly positive input, so it is not
    defined for either.

    Mirrors `ribbon_domain`'s own flat-series guard: a flat series has zero
    span, so fall back to the level's own magnitude, then to 1.0 when that is
    zero too. That fallback pad can still underflow at subnormal magnitude,
    so an endpoint the padding fails to move is nudged apart with
    `math.nextafter` -- the returned domain is never degenerate.
    """
    lo_value = _finite(min(values), name="residual domain")
    hi_value = _finite(max(values), name="residual domain")
    span = (hi_value - lo_value) or abs(hi_value) or 1.0
    lo = _finite(lo_value - 0.1 * span, name="residual domain")
    hi = _finite(hi_value + 0.1 * span, name="residual domain")
    if lo == lo_value:
        lo = math.nextafter(lo_value, -math.inf)
    if hi == hi_value:
        hi = math.nextafter(hi_value, math.inf)
    return (lo, hi)


def _own_change_subtitle(values: Sequence[float], fmt: Format) -> str | None:
    """Format a card's own change across the window, or `None` where it has none.

    This is the number a reader looks for first -- "did this metric grow?" --
    and it was the one quantity the report never stated. The edges carry each
    child's share of its parent's move, and the headline carries the latest
    level, but a card's own change appeared nowhere.

    Deliberately carries no words. A noun for the window would be this
    module's opinion about the caller's data, and the axis and the event strip
    already establish what the window is.

    Returns `None` when the base is not strictly positive, because a percent
    change measured from zero or from a negative level misleads rather than
    informs: a churn term growing more negative would read as growth.
    """
    base = values[0]
    if not math.isfinite(base) or base <= 0.0:
        return None
    latest = values[-1]
    if not math.isfinite(latest):
        return None
    # Routed through `_label` rather than `fmt` directly so this shares the
    # explicit-sign rule the wire contributions use. Otherwise an unsigned
    # formatter renders `+6.0` on the wire and `6.0` on the card -- two
    # different conventions on the two numbers the README contrasts.
    return _label(fmt, (latest - base) / base * 100.0)


def _build_card(
    node_id: str,
    *,
    topology: _Topology,
    node_series: dict[str, tuple[float, ...]],
    node_role: dict[str, Role],
    titles: Mapping[str, str],
    events: Sequence[TimelineEvent],
    x_values: tuple[float, ...],
    x_domain: tuple[float, float],
    direction: Direction,
    fmt: Format,
    level_fmt: Format,
    end_label_width: int,
    period_label: Callable[[float], str],
    periods: float,
    caption: str | None,
    select_controls: dict[str, SelectControl],
    outcome: _HonestyOutcome,
    residual_by_id: dict[str, _Residual],
    chrome: CardChrome,
) -> tuple[str, Card]:
    values = node_series[node_id]
    role = node_role[node_id]
    resid = residual_by_id.get(node_id)
    if resid is not None or not _has_multiplicative_noise(values):
        # No multiplicative ribbon is defined for a series that is not
        # strictly positive -- an injected residual is signed by nature, and a
        # declared child may be too (a churn term subtracts from its parent).
        # The card renders the trend alone, over the extent its own values
        # occupy.
        lower_ribbon: tuple[float, ...] | None = None
        upper_ribbon: tuple[float, ...] | None = None
        domain = _observed_domain(values)
    else:
        lower_ribbon, upper_ribbon = ribbon_bounds(values)
        domain = ribbon_domain(values, lower_ribbon, upper_ribbon)
    node_events = events_for(events, node_id)
    annotations = Events(node_events).rules() if node_events else ()
    trend = Trend(
        x=x_values,
        y=values,
        x_domain=x_domain,
        domain=domain,
        lower=lower_ribbon,
        upper=upper_ribbon,
        fmt=level_fmt,
        axis_fmt=period_label,
        direction=direction,
        role=role,
        endpoint_width=end_label_width,
        annotations=annotations,
    )
    content: list[Region | Adornment] = [Metric(values[-1], level_fmt, role=role), trend]
    if node_events:
        content.append(Events(node_events, captions=True))
    if node_id in select_controls:
        content.append(select_controls[node_id])
    if node_id in topology.breakout_map and node_id not in topology.switcher_parents:
        op = _resolved_op(topology.breakout_map[node_id][0])
        content.append(Badge(_operator_badge_text(op), role="neutral"))
    for badge_text in outcome.gap_badges.get(node_id, ()):
        content.append(Badge(badge_text, role="unfavorable"))
    for callout_text in outcome.tradeoff_callouts.get(node_id, ()):
        content.append(Callout(callout_text, role="unfavorable"))
    has_caption = node_id in topology.roots and caption is not None
    if has_caption:
        caption_text = _render_caption(caption, periods=_format_period_count(periods))
        # `TextBlock.max_lines` is where `text_line_plan` starts cramming the
        # unrendered remainder onto the last line instead of giving it its own
        # row. There is no fixed line cap to pick here -- sizing it to however
        # many lines the text's own greedy wrap actually needs (computed with
        # the same budget `measure_card` will use for this card's width) means
        # every planned line gets its own row and the card grows to fit,
        # rather than cramming an arbitrary tail onto the last line. The wrap
        # is still an estimated character budget, not a font measurement, so
        # unusually wide characters can still overflow a line and get clipped.
        usable = _ROOT_CARD_WIDTH - 2 * (chrome.padding + chrome.border_width)
        budget = _budget(usable, chrome.caption_size, chrome.char_width_ratio)
        needed_lines = len(
            text_line_plan(caption_text, budget=budget, max_lines=len(caption_text) + 1)
        )
        content.append(
            TextBlock(
                caption_text,
                variant="caption",
                max_lines=needed_lines,
            )
        )
    if resid is not None:
        title, subtitle = "Unattributed", resid.subtitle
    else:
        title, subtitle = titles[node_id], _own_change_subtitle(values, fmt)
    width = _ROOT_CARD_WIDTH if has_caption else _CARD_WIDTH
    return node_id, Card(
        title, content=tuple(content), subtitle=subtitle, width=width, chrome=chrome
    )


def _derive_layer_gap(wires: list[Wire], chrome: CardChrome) -> int:
    """Mirror `MetricTree`'s own derived gap so labeled wires always fit."""
    labeled_indegree: dict[str, int] = {}
    for wire in wires:
        if wire.label is not None:
            labeled_indegree[wire.dst] = labeled_indegree.get(wire.dst, 0) + 1
    max_stack = max(labeled_indegree.values(), default=1) - 1
    label_offset = chrome.caption_size + 2
    label_step = chrome.caption_size + 4
    return max(56, 18 + label_offset + chrome.caption_size + label_step * max_stack)


def DriverTree(
    series: Mapping[str, Sequence[float]] | IntoDataFrame,
    titles: Mapping[str, str],
    breakouts: Mapping[str, Sequence[Breakout]],
    fmt: Format,
    x: Sequence[float] | str,
    events: Sequence[TimelineEvent] = (),
    direction: Direction = "higher_is_better",
    theme: Theme = DEFAULT,
    chrome: CardChrome = DEFAULT_CHROME,
    dom_prefix: str = "g0",
    level_fmt: Format | Mapping[str, Format] | None = None,
    caption: str | None = None,
    strip_title: str | None = None,
    period_label: Callable[[Any], str] = default_period_label,
    *,
    metric: str | None = None,
    value: str | None = None,
) -> GraphReport:
    """Build a complete driver-tree report from level series and breakouts.

    The whole topology is derived from ``breakouts``: every parent maps to
    one or more :class:`Breakout` alternatives, and the node set is every
    parent plus every alternative's children. A parent with exactly one
    breakout gets a plain, unswitched decomposition; two or more make it a
    switcher, rendered as a native ``<select>`` with every alternative's
    children sharing one (layer, slot) position so only one subtree is ever
    visible at a time -- proven by the kernel's shared-slot rules, not by
    hiding logic this module invents.

    ``series`` holds each node's levels, either as a mapping of node id to
    numbers or as a long dataframe with one row per period and metric. With a
    dataframe, ``x`` names the period column, ``metric`` the column of node
    ids and ``value`` the column of levels; all three are required, and
    ``metric`` and ``value`` cannot be used with a mapping. Rows of metrics
    outside ``breakouts`` are ignored::

        DriverTree(levels, titles, breakouts, fmt, "period", metric="metric", value="value")

    ``fmt`` formats edge contribution labels (commonly a percentage share
    of the parent's change). ``level_fmt`` formats each card's latest level,
    both the large number and the label at the end of the sparkline. Pass one
    format for every card, or a mapping of node id to format when metrics have
    different units::

        level_fmt = {
            "revenue": Number(decimals=0, prefix="$"),
            "conversion": Percent(decimals=1, signed=False, scale=100.0),
        }

    With no ``level_fmt``, or for a node left out of the mapping, the format is
    a plain number chosen from the node's own levels: one decimal, or three
    significant digits (at most 8 decimals) when every level is below 1 in size,
    so 0.031 reads ``0.0310``. Zeros keep one decimal. An id that is not in
    ``breakouts`` is refused. An injected ``"Unattributed"`` card uses its
    parent's format. When a level is too long for the space beside its
    sparkline, every sparkline narrows to make room, to no less than half of
    the card.

    With a mapping, ``x`` must be strictly increasing and evenly spaced (no duplicate,
    descending, or irregular coordinates): a caller-supplied caption's
    ``{periods}`` placeholder, if used, describes the realized change over
    ``x[-1] - x[0]`` periods, and every noise estimate downstream
    treats each adjacent pair as one equal noise-model period, so unevenly
    spaced ``x`` would silently mis-scale those estimates rather than
    generalizing them, and is rejected instead.

    With a dataframe the periods are numbered 0, 1, ... in order, and an
    event's ``at`` is that number. Dates, numbers, pandas periods and ordered
    categories are sorted, and so is text that starts with a four-digit year
    and otherwise holds only digits and separators, such as ``2026-Q1``,
    ``2026-W05``, ``2026/03``, ``20260301`` or ``2026-03-01T00:00``, when every
    period has the same shape. Other text keeps the order of its rows, which
    must be the same for every metric; that includes times with a UTC offset
    and dates such as ``20012026`` that read as day, month, year. Every metric
    needs exactly one value per period, and dates with a hole are refused. A
    number or text period that is absent for every metric cannot be detected.

    ``caption`` is optional text placed on the root card. It defaults to
    ``None``, so nothing renders unless a caller supplies one -- this
    module ships no built-in wording of its own. A supplied string is
    wrapped to fit the card using an estimated character width: runs of
    whitespace collapse to a single space, line breaks are not preserved,
    and unusually wide text can still be clipped on a line, since the wrap
    is an estimate rather than a font measurement. A ``{periods}`` placeholder
    in it is substituted with the observed period count (by plain substring
    replacement, never `str.format`, so any other brace in the string is
    left untouched rather than risking a format error).

    ``period_label`` returns the text for a period. With a mapping it
    receives a coordinate in ``x``, and defaults to
    :func:`coeftable.graph.timeline.default_period_label` (``W1``, ``W2``,
    ... for ``x`` counted from zero); supply a callable such as
    ``lambda i: f"M{int(i) + 1}"`` to label monthly, daily, or quarterly data.
    With a dataframe it receives the period column's own value, for example
    ``lambda d: f"{d:%b %Y}"`` for dates, and defaults to that value's text. A
    time with a time zone arrives with a fixed UTC offset instead of the
    zone's name. A position between two periods takes the earlier one's
    label. The same text labels the shared event strip's ticks and pins and
    every card's own sparkline x axis, so they always agree.

    ``strip_title`` is optional text placed above the shared event strip, and
    likewise defaults to ``None`` -- the strip carries whatever events the
    caller declared, so any heading this module chose would misdescribe
    someone's data. With no events and no title the strip is omitted
    entirely rather than reserving header space for a bare axis restating
    the ``x`` range the cards already carry; supplying a title renders the
    strip even with no events.

    Every decomposition is checked against ``coeftable.graph.honesty``'s
    identity-gap thresholds. An additive breakout gets an injected
    ``"Unattributed"`` residual card when it misses the parent's level by more
    than ``RESIDUAL_WARN``, or when its children's contributions miss the
    parent's change by an amount that does not read as zero under ``fmt``.
    Multiplicative shortfalls above ``RESIDUAL_WARN`` are reported on a badge
    instead (a ratio gap has no subtraction fix), and anything above
    ``RESIDUAL_FAIL`` refuses to build. Every edge label's
    role comes from the *child's own* change, never from the raw contribution
    sign. The change is compared with a band that estimates how far the child's
    usual movement could carry it over the window. The band widens with the window
    only as much as the child drifts instead of bouncing around a level, and
    with few periods it assumes drift, so with 3 or 4 periods most labels are
    muted. A jump that stands apart from the child's other changes, such as a
    launch, is not counted as usual movement, so it does not widen the band.
    A child that switches levels a few times is usually coloured when it ends on
    a different level; when it switches often, the switches count as usual
    movement and it is muted. Finding a jump takes at least 5 periods when it
    happens within one period, and about 13 when it builds up over two or three.
    When the band includes no change, or no band can be calculated, the label is
    muted with a ``" · ns"`` marker. That means the change does not stand out
    from the child's usual movement, not that nothing changed. With
    ``direction="neutral"`` a label that has a band always takes the neutral
    role. The band is a rule of thumb, not a statistical test. It makes no
    allowance for seasonality. A gradual seasonal swing usually widens it, but a
    sudden one, such as a December peak or a weekend dip, can be coloured as a
    change, so start and end the window at comparable points, such as the same
    weekday or month. A real change in a drifting metric is often muted over a
    long window.
    """
    _validate_scalars(
        titles,
        breakouts,
        fmt,
        level_fmt,
        direction,
        chrome,
        caption,
        strip_title,
        period_label,
    )
    breakout_map = _build_breakout_map(breakouts)
    topology = _build_topology(breakout_map)
    if isinstance(level_fmt, Mapping):
        unknown = [node_id for node_id in level_fmt if node_id not in topology.seen]
        if unknown:
            raise SpecError(
                f"DriverTree.level_fmt names {unknown}, which are not nodes of the tree; "
                f"valid ids are {topology.node_order}"
            )
    levels = level_inputs(
        series,
        x,
        name="DriverTree",
        nodes=topology.node_order,
        minimum=3,
        metric=metric,
        value=value,
        period_label=period_label,
        default_label=default_period_label,
    )
    period_label = levels.period_label
    x_values, x_domain, periods = _prepare_x(levels.x)
    node_series = _collect_node_series(topology, levels.series, titles, x_values)
    # An undeclared operator is derived from the series just collected. The
    # node set does not change, so only the map and the topology that indexes
    # it are rebuilt; `node_series` stays valid.
    if any(entry.op is None for entries in breakout_map.values() for entry in entries):
        breakout_map = _resolve_operators(breakout_map, node_series)
        topology = _build_topology(breakout_map)
    edges = _raw_edges(topology)

    # Keep this check ahead of switcher and statistical validation so a cyclic
    # raw topology reports its direct diagnostic first. `layered_positions`
    # also checks acyclicity later, once the layout edges have been collapsed.
    check_acyclic(topology.node_order, edges)

    # `reject_switcher_conjunctions` runs before any honesty arithmetic, so
    # the clearest error (naming the descendant and its two independent
    # gating switchers) surfaces first. Ordinary nesting is supported: an
    # ancestor's own rule already covers a nested switcher whenever its
    # excluding option is the branch carrying it. What still gets refused
    # is a card whose visibility depends on two switcher gates that
    # neither one subsumes -- unrelated switchers or a nested switcher
    # reached through some other branch of its own ancestor alike.
    reject_switcher_conjunctions(topology.breakout_map, edges)

    rep = _build_rep_mapping(topology)
    node_role = _compute_node_roles(topology.node_order, node_series, direction)
    outcome = _apply_honesty(topology, node_series, node_role, titles, fmt)
    residual_by_id = _register_residuals(topology, outcome, node_series, node_role)

    contribution_by_edge = _compute_contributions(topology, node_series, outcome.residuals)
    wires = _build_wires(topology, outcome.residuals, contribution_by_edge, node_role, fmt)
    final_slots = _compute_layout(topology, rep, outcome.residuals)

    # Residual nodes joined the topology already, in `_register_residuals`.
    # `_build_wires` and `_compute_layout` above each already constructed
    # their own parent-to-residual edges (for rendering and for layout,
    # respectively); this builds a third copy scoped just to switcher
    # descendant traversal, so a nested descendant's own residual does not
    # leak as a visible orphan once its owner is switched away.
    switcher_edges = edges + _residual_edges(outcome.residuals)
    rules, select_controls = _build_switcher_state(topology, outcome.residuals, switcher_edges)

    # Validate events only now: the node set is not final until residuals have
    # been registered, and an event may legitimately target one. A misspelled
    # id would otherwise leave the event on the shared strip while silently
    # dropping its card marker and caption, which reads as missing data.
    events = _validated_events(events, known=set(topology.node_order))

    # One format per node for both the large number and the sparkline's end label,
    # so the two always agree. `fmt` formats contributions and never a level.
    level_fmts = {
        node_id: _level_format(level_fmt, node_id, node_series[node_id])
        for node_id in topology.node_order
    }
    # An injected residual is in its parent's units.
    for resid in residual_by_id.values():
        level_fmts[resid.id] = level_fmts[resid.parent]
    end_label_width = _end_label_width(
        (
            _formatted(node_fmt, node_series[node_id][-1], name="DriverTree.level_fmt")
            for node_id, node_fmt in level_fmts.items()
        ),
        chrome,
    )

    cards = [
        _build_card(
            node_id,
            topology=topology,
            node_series=node_series,
            node_role=node_role,
            titles=titles,
            events=events,
            x_values=x_values,
            x_domain=x_domain,
            direction=direction,
            fmt=fmt,
            level_fmt=level_fmts[node_id],
            end_label_width=end_label_width,
            period_label=period_label,
            periods=periods,
            caption=caption,
            select_controls=select_controls,
            outcome=outcome,
            residual_by_id=residual_by_id,
            chrome=chrome,
        )
        for node_id in topology.node_order
    ]

    graph = Graph(
        nodes=tuple(cards),
        layout=Slotted(final_slots),
        wires=tuple(wires),
        rules=tuple(rules),
        theme=theme,
        chrome=chrome,
        dom_prefix=dom_prefix,
        layer_gap=_derive_layer_gap(wires, chrome),
    )

    # With no events and no title the strip is a bare axis restating the x
    # range the cards already carry, so it is omitted rather than reserving
    # header space for nothing. A title alone still earns a strip: the caller
    # asked for it.
    if not events and strip_title is None:
        return GraphReport(graph)

    # The strip is sized to the graph's own measured width, after the graph
    # exists -- it cannot be known any earlier.
    strip = timeline_strip(
        events,
        x_domain=x_domain,
        width=graph.measure().width,
        theme=theme,
        title=strip_title,
        period_label=period_label,
    )
    return GraphReport(graph, header=(strip,))
