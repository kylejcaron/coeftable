"""Waterfall entries and the layout that turns them into positioned bars."""

from __future__ import annotations

import math
from collections.abc import Callable, Collection, Generator, Iterable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from fractions import Fraction
from numbers import Real
from statistics import fmean
from typing import Any, Literal, NamedTuple, cast

from coeftable.dotplots import inverse_empirical_quantile, plain_list
from coeftable.errors import SpecError
from coeftable.format import Format, Number, _formatted
from coeftable.svg import _nice_step
from coeftable.theme import Direction, Role, role_for

type BarKind = Literal["step", "residual", "fold", "subtotal", "total", "level_start", "level_end"]

_DIRECTIONS: tuple[Direction, ...] = ("higher_is_better", "lower_is_better", "neutral")
_ROLES: tuple[Role, ...] = ("favorable", "unfavorable", "inconclusive", "neutral")
_ORDERS = ("given", "magnitude")
# Bars drawn up from the axis base rather than from the previous bar's end.
_BASED: frozenset[BarKind] = frozenset({"subtotal", "total", "level_start", "level_end"})
_DEFAULT_FORMAT = Number()
# A gap below this share of the largest change is float rounding, not a residual.
_ROUNDING_SHARE = 1e-9


@contextmanager
def _naming(subject: str) -> Generator[None, None, None]:
    """Put `subject` in front of the message of any `SpecError` raised inside."""
    try:
        yield
    except SpecError as error:
        raise SpecError(f"{subject}: {error}") from error


def _finite(value: object, *, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise SpecError(f"{name} must be a finite number")
    return float(value)


def _pair(value: object, *, name: str) -> tuple[float, float]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or len(value) != 2:
        raise SpecError(f"{name} must be a (low, high) pair")
    low = _finite(value[0], name=f"{name}[0]")
    high = _finite(value[1], name=f"{name}[1]")
    if low > high:
        raise SpecError(f"{name} must be ordered (low <= high)")
    return (low, high)


def _draws(value: object, *, name: str) -> tuple[float, ...]:
    value = plain_list(value)
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise SpecError(f"{name} must be a sequence of finite numbers")
    return tuple(_finite(item, name=f"{name}[{index}]") for index, item in enumerate(value))


def _formats_as_zero(fmt: Format, value: float) -> bool:
    """Whether `value` reads as zero under `fmt`; a signed format's ``+`` does not count."""
    zero = _formatted(fmt, 0.0).removeprefix("+")
    return _formatted(fmt, abs(value)).removeprefix("+") == zero


def _residual_shows(fmt: Format, gap: float, changes: Iterable[float]) -> bool:
    """Whether the `gap` left between an observed total and its steps earns a residual.

    It does unless it reads as zero under `fmt`. `changes` are the total and steps it
    came from; a gap far below the largest of them is float rounding, which a format
    without fixed decimals would otherwise write out.
    """
    noise = _ROUNDING_SHARE * max(map(abs, changes))
    return abs(gap) > noise and not _formats_as_zero(fmt, gap)


def _require_label(value: object, *, name: str) -> None:
    if not isinstance(value, str):
        raise SpecError(f"{name} must be a string, got {type(value).__name__}")


@dataclass(frozen=True, slots=True)
class Step:
    """One change in a waterfall.

    Parameters
    ----------
    label
        Row or column label.
    value
        The change. Exactly one of `value` and `samples` is required.
    interval
        Uncertainty of `value` as ``(low, high)``, in change units; asymmetric allowed.
        Only with `value`.
    samples
        Joint draws of the change: draw *i* of every step comes from the same posterior
        draw or bootstrap replicate. The bar is their mean.
    role
        Colour override; by default the role follows the sign, interval or draws.
    """

    label: str
    value: float | None = None
    interval: tuple[float, float] | None = None
    samples: Sequence[float] | None = None
    role: Role | None = None

    def __post_init__(self) -> None:
        """Validate fields and snapshot `samples`."""
        _require_label(self.label, name="Step.label")
        name = f"Step {self.label!r}"
        if (self.value is None) == (self.samples is None):
            raise SpecError(f"{name}: supply exactly one of value or samples")
        if self.value is not None:
            object.__setattr__(self, "value", _finite(self.value, name=f"{name}.value"))
        if self.interval is not None:
            if self.samples is not None:
                raise SpecError(f"{name}: interval goes with value; samples carry their own")
            object.__setattr__(self, "interval", _pair(self.interval, name=f"{name}.interval"))
        if self.samples is not None:
            samples = _draws(self.samples, name=f"{name}.samples")
            if not samples:
                raise SpecError(f"{name}.samples must contain at least one draw")
            object.__setattr__(self, "samples", samples)
        if self.role is not None and self.role not in _ROLES:
            raise SpecError(f"{name}.role must be one of {_ROLES}, got {self.role!r}")


@dataclass(frozen=True, slots=True)
class Subtotal:
    """A bar from the base to the running total at its position.

    Parameters
    ----------
    label
        Row or column label.
    """

    label: str

    def __post_init__(self) -> None:
        """Validate fields."""
        _require_label(self.label, name="Subtotal.label")


@dataclass(frozen=True, slots=True)
class Level:
    """The starting level of a level bridge.

    Parameters
    ----------
    label
        Label of the start bar, e.g. ``"Q1 revenue"``.
    value
        The starting level.
    end_label
        Label of the end bar (start plus every change), e.g. ``"Q2 revenue"``.
    """

    label: str
    value: float
    end_label: str

    def __post_init__(self) -> None:
        """Validate fields."""
        _require_label(self.label, name="Level.label")
        _require_label(self.end_label, name="Level.end_label")
        object.__setattr__(self, "value", _finite(self.value, name="Level.value"))


@dataclass(frozen=True, slots=True)
class Bar:
    """One positioned waterfall bar, in axis units.

    Attributes
    ----------
    kind
        What the bar shows.
    label
        Row or column label.
    start, end
        Where the bar begins and ends on the axis. Level, subtotal and total bars start
        at the axis base.
    value
        The change for steps, residual and fold; the running total (change axis) or
        level (level axis) reached by subtotal, total and level bars.
    interval
        Whisker bounds, or None when no whisker draws.
    role
        Theme role for the bar's colour.
    members
        ``(label, value)`` of every step a fold bar holds.
    gross
        ``(positive sum, negative sum)`` of a fold whose steps have both signs.
    source_index
        Index of the caller's `Step` among the `Step` entries, for tooltip extras.
    judged
        Whether a step's role comes from a supplied `role=`, interval or draws rather
        than from its sign alone, so an inconclusive role is a verdict.
    """

    kind: BarKind
    label: str
    start: float
    end: float
    value: float
    interval: tuple[float, float] | None
    role: Role
    members: tuple[tuple[str, float], ...] = ()
    gross: tuple[float, float] | None = None
    source_index: int | None = None
    judged: bool = False


@dataclass(frozen=True, slots=True)
class WaterfallLayout:
    """Positioned bars and the axis they sit on.

    Attributes
    ----------
    bars
        Bars in drawing order.
    domain
        Axis ``(low, high)``.
    breaks
        Whether the axis excludes 0 and so draws a break.
    ci_label
        Name of the drawn interval for the footnote, or None when no whisker draws.
    """

    bars: tuple[Bar, ...]
    domain: tuple[float, float]
    breaks: bool
    ci_label: str | None


class GroupRow(NamedTuple):
    """The bars that share one row or column of a grouped waterfall.

    Attributes
    ----------
    kind
        What the bars show.
    label
        Row or column label.
    bars
        One bar per group, or None where a group has no such bar. A bar's `source_index`
        is its step's position among the group's own `Step` entries as given.
    """

    kind: BarKind
    label: str
    bars: tuple[Bar | None, ...]


class GroupedLayout(NamedTuple):
    """Several waterfalls positioned on one axis.

    Attributes
    ----------
    names
        The caller's group values, in order.
    rows
        Rows in drawing order.
    domain
        Axis ``(low, high)`` that every group shares.
    ci_label
        Name of the drawn interval for the footnote, or None when no whisker draws.
    """

    names: tuple[Any, ...]
    rows: tuple[GroupRow, ...]
    domain: tuple[float, float]
    ci_label: str | None


@dataclass(frozen=True, slots=True)
class _Part:
    """A step-like bar before positioning: its draw vector and own interval."""

    kind: BarKind
    label: str
    draws: tuple[float, ...]
    value: float
    own: tuple[float, float] | None
    role: Role
    members: tuple[tuple[str, float], ...] = ()
    gross: tuple[float, float] | None = None
    source_index: int | None = None
    judged: bool = False


type _Quantiles = Callable[[Sequence[float]], tuple[float, float] | None]


def _sum(vectors: Iterable[Sequence[float]]) -> tuple[float, ...]:
    """Add draw vectors element-wise."""
    return tuple(map(math.fsum, zip(*vectors, strict=True)))


def _shift(bounds: tuple[float, float] | None, by: float) -> tuple[float, float] | None:
    return None if bounds is None else (bounds[0] + by, bounds[1] + by)


def _validate_options(
    *,
    has_subtotal: bool,
    order: str,
    max_steps: int | None,
    ci: float,
    direction: str,
    start: Level | None,
) -> None:
    if order not in _ORDERS:
        raise SpecError(f"order must be one of {_ORDERS}, got {order!r}")
    if direction not in _DIRECTIONS:
        raise SpecError(f"direction must be one of {_DIRECTIONS}, got {direction!r}")
    if max_steps is not None and (
        isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 1
    ):
        raise SpecError("max_steps must be an integer >= 1")
    if not 0 < _finite(ci, name="ci") < 1:
        raise SpecError("ci must lie strictly between 0 and 1")
    if has_subtotal and order == "magnitude":
        raise SpecError('order="magnitude" cannot reorder steps around a Subtotal')
    if has_subtotal and max_steps is not None:
        raise SpecError("max_steps cannot fold steps around a Subtotal")
    if start is not None and not isinstance(start, Level):
        raise SpecError(f"start must be a Level, got {type(start).__name__}")


def _draw_count(steps: Sequence[Step], total_interval: object) -> int | None:
    """Return the shared number of draws, or None when no step has samples."""
    lengths = {len(step.samples) for step in steps if step.samples is not None}
    if not lengths:
        return None
    if len(lengths) > 1:
        raise SpecError("Step samples must all have the same number of draws")
    if any(step.interval is not None for step in steps):
        raise SpecError("Step intervals and samples cannot be mixed in one chart")
    if total_interval is not None:
        raise SpecError("total_interval is for supplied intervals; samples give the total's")
    return lengths.pop()


def _observed(observed_total: float | Sequence[float], count: int) -> tuple[float, ...]:
    """Return `observed_total` as a draw vector of length `count`."""
    if isinstance(observed_total, Real):
        return (_finite(observed_total, name="observed_total"),) * count
    draws = _draws(observed_total, name="observed_total")
    if len(draws) != count:
        raise SpecError(f"observed_total must have one value per draw ({count})")
    return draws


def _quantile_range(ci: float, *, sampled: bool) -> _Quantiles:
    """Return the `ci` quantile range of a draw vector; always None without samples."""
    # The decimal the caller wrote, so 0.9 compares against CDF steps as exactly 9/10.
    exact = Fraction(repr(float(ci)))
    low, high = (1 - exact) / 2, (1 + exact) / 2

    def bounds(draws: Sequence[float]) -> tuple[float, float] | None:
        if not sampled:
            return None
        ordered = sorted(draws)
        return (
            inverse_empirical_quantile(ordered, low),
            inverse_empirical_quantile(ordered, high),
        )

    return bounds


def _parts(
    items: Sequence[Step | Subtotal], *, size: int, quantiles: _Quantiles, direction: Direction
) -> list[_Part | Subtotal]:
    sequence: list[_Part | Subtotal] = []
    source_index = 0
    for item in items:
        if isinstance(item, Subtotal):
            sequence.append(item)
            continue
        if item.samples is not None:
            draws = tuple(item.samples)
        else:
            draws = (cast(float, item.value),) * size
        value = fmean(draws)
        own = item.interval or quantiles(draws)
        sequence.append(
            _Part(
                kind="step",
                label=item.label,
                draws=draws,
                value=value,
                own=own,
                role=item.role or role_for(*(own or (value, value)), 0.0, direction),
                source_index=source_index,
                judged=item.role is not None
                or item.interval is not None
                or item.samples is not None,
            )
        )
        source_index += 1
    return sequence


def _fold(
    parts: list[_Part], keep: int, quantiles: _Quantiles, kept: Collection[str] | None
) -> list[_Part]:
    """Keep the `keep` largest steps in order and fold the rest into one bar after them.

    `kept` names the steps to keep instead of the largest.
    """
    if len(parts) - keep < 2:
        return parts
    if kept is None:
        largest = set(sorted(range(len(parts)), key=lambda i: -abs(parts[i].value))[:keep])
    else:
        largest = {index for index, part in enumerate(parts) if part.label in kept}
    folded = [part for index, part in enumerate(parts) if index not in largest]
    draws = _sum(part.draws for part in folded)
    values = [part.value for part in folded]
    mixed = any(v > 0 for v in values) and any(v < 0 for v in values)
    fold = _Part(
        kind="fold",
        label=f"{len(folded)} others",
        draws=draws,
        value=fmean(draws),
        own=quantiles(draws),
        role="inconclusive",
        members=tuple((part.label, part.value) for part in folded),
        gross=(sum(v for v in values if v > 0), sum(v for v in values if v < 0))
        if mixed
        else None,
    )
    return [part for index, part in enumerate(parts) if index in largest] + [fold]


def _position(
    sequence: Sequence[_Part | Subtotal],
    *,
    size: int,
    start: Level | None,
    final_draws: tuple[float, ...] | None,
    total_interval: tuple[float, float] | None,
    total_label: str,
    quantiles: _Quantiles,
) -> list[Bar]:
    """Chain bars from running totals; bars drawn from the base start at 0 for now."""
    origin = 0.0 if start is None else start.value
    bars: list[Bar] = []
    if start is not None:
        bars.append(
            Bar(
                kind="level_start",
                label=start.label,
                start=0.0,
                end=origin,
                value=origin,
                interval=None,
                role="inconclusive",
            )
        )
    running = (0.0,) * size
    position = origin
    for part in sequence:
        if isinstance(part, Subtotal):
            bars.append(
                Bar(
                    kind="subtotal",
                    label=part.label,
                    start=0.0,
                    end=position,
                    value=position,
                    interval=_shift(quantiles(running), origin),
                    role="neutral",
                )
            )
            continue
        end = position + part.value
        bars.append(
            Bar(
                kind=part.kind,
                label=part.label,
                start=position,
                end=end,
                value=part.value,
                interval=_shift(part.own, position),
                role=part.role,
                members=part.members,
                gross=part.gross,
                source_index=part.source_index,
                judged=part.judged,
            )
        )
        running = _sum((running, part.draws))
        position = end
    closing = quantiles(running if final_draws is None else final_draws) or total_interval
    bars.append(
        Bar(
            kind="total" if start is None else "level_end",
            label=total_label if start is None else start.end_label,
            start=0.0,
            end=position,
            value=position,
            interval=_shift(closing, origin),
            role="neutral" if start is None else "inconclusive",
        )
    )
    return bars


def _auto_domain(bars: Sequence[Bar], *, level: bool) -> tuple[float, float]:
    """Round the bars' reach outward to half a tick step; a level axis pads a step toward 0."""
    values = [] if level else [0.0]
    for bar in bars:
        values.append(bar.end)
        if bar.kind not in _BASED:
            values.append(bar.start)
        if bar.interval is not None:
            values.extend(bar.interval)
    low, high = min(values), max(values)
    if low == high:
        widen = max(abs(low) * 0.1, 1.0)
        low, high = low - widen, high + widen
    step = _nice_step(low, high)
    half = step / 2
    # A half step such as 0.125 needs one more decimal than its step.
    digits = max(0, 2 - math.floor(math.log10(half)))
    low = round(math.floor(low / half) * half, digits)
    high = round(math.ceil(high / half) * half, digits)
    if level and low > 0:
        low = max(round(low - step, digits), 0.0)
    elif level and high < 0:
        high = min(round(high + step, digits), 0.0)
    return (low, high)


def _explicit_domain(domain: object, *, level: bool) -> tuple[float, float]:
    low, high = _pair(domain, name="domain")
    if low == high:
        raise SpecError("domain must have low < high")
    if not level and not low <= 0 <= high:
        raise SpecError("domain must contain 0 on a change axis")
    return (low, high)


def layout_waterfall(
    data: Sequence[Step | Subtotal],
    *,
    fmt: Format = _DEFAULT_FORMAT,
    observed_total: float | Sequence[float] | None = None,
    residual_label: str = "Unexplained",
    total_interval: tuple[float, float] | None = None,
    total_label: str = "Total change",
    start: Level | None = None,
    order: Literal["given", "magnitude"] = "given",
    max_steps: int | None = None,
    ci: float = 0.90,
    ci_label: str | None = None,
    direction: Direction = "higher_is_better",
    domain: tuple[float, float] | None = None,
    _kept: Collection[str] | None = None,
) -> WaterfallLayout:
    """Position waterfall bars on a change axis, or a level axis when `start` is given.

    Every step is a draw vector (length 1 without samples), and running totals, residual,
    fold, subtotals and total are vector sums; each bar's value is the mean of its
    vector, so bars chain by construction.

    Parameters
    ----------
    data
        Steps in order, with optional subtotals between them.
    fmt
        Value format; a residual that formats as zero is not drawn.
    observed_total
        The measured total change. A gap from the sum of the steps becomes a residual
        step before the total, and the total then equals `observed_total`.
    residual_label
        Label of the residual step.
    total_interval
        Whisker on the total (or end) bar, in change units; supplied intervals only.
    total_label
        Label of the total bar on the change axis.
    start
        Starting level: draws a level bridge from it to start plus every change, in
        place of a total bar.
    order
        ``"magnitude"`` sorts steps by descending absolute value, ties in input order.
    max_steps
        Keep this many largest steps and fold the rest into one bar after them.
    ci
        Quantile range of the draws that whiskers show.
    ci_label
        Name of the interval; defaults to ``f"{ci:.0%} interval"`` for samples and
        ``"interval"`` for supplied intervals.
    direction
        Which sign of change is favorable, for step roles.
    domain
        Axis ``(low, high)`` overriding the automatic one; on the change axis it must
        contain 0.
    _kept
        Private: labels of the steps that `max_steps` keeps, instead of the largest.

    Returns
    -------
    WaterfallLayout
        Positioned bars, the axis domain, whether it breaks, and the interval name.

    Raises
    ------
    SpecError
        On invalid entries or options.
    """
    items = tuple(data)
    for index, item in enumerate(items):
        if not isinstance(item, (Step, Subtotal)):
            raise SpecError(f"data[{index}] must be a Step or Subtotal")
    steps = [item for item in items if isinstance(item, Step)]
    if not steps:
        raise SpecError("data must contain at least one Step")
    if isinstance(items[-1], Subtotal):
        raise SpecError("data must not end with a Subtotal; the total closes the chart")
    _validate_options(
        has_subtotal=len(steps) != len(items),
        order=order,
        max_steps=max_steps,
        ci=ci,
        direction=direction,
        start=start,
    )
    if total_interval is not None:
        total_interval = _pair(total_interval, name="total_interval")
    count = _draw_count(steps, total_interval)
    size = count or 1
    quantiles = _quantile_range(ci, sampled=count is not None)

    sequence = _parts(items, size=size, quantiles=quantiles, direction=direction)
    if order == "magnitude" or max_steps is not None:
        # Validated above: no Subtotal reaches here.
        parts = [part for part in sequence if isinstance(part, _Part)]
        if order == "magnitude":
            parts.sort(key=lambda part: -abs(part.value))
        if max_steps is not None:
            parts = _fold(parts, max_steps, quantiles, _kept)
        sequence[:] = parts

    final_draws = None
    if observed_total is not None:
        observed = _observed(observed_total, size)
        if not isinstance(observed_total, Real):
            # Per-draw observed totals are the total's draws even when the gap is hidden.
            final_draws = observed
        steps = [part for part in sequence if isinstance(part, _Part)]
        steps_sum = _sum(part.draws for part in steps)
        gap = tuple(o - s for o, s in zip(observed, steps_sum, strict=True))
        changes = (fmean(observed), *(part.value for part in steps))
        if _residual_shows(fmt, fmean(gap), changes):
            sequence.append(
                _Part(
                    kind="residual",
                    label=residual_label,
                    draws=gap,
                    value=fmean(gap),
                    own=quantiles(gap),
                    role="inconclusive",
                )
            )
            final_draws = observed

    bars = _position(
        sequence,
        size=size,
        start=start,
        final_draws=final_draws,
        total_interval=total_interval,
        total_label=total_label,
        quantiles=quantiles,
    )
    level = start is not None
    axis = (
        _auto_domain(bars, level=level)
        if domain is None
        else _explicit_domain(domain, level=level)
    )
    # Bars drawn from the base start at the bound nearer 0 when the axis excludes 0.
    base = axis[0] if axis[0] > 0 else axis[1] if axis[1] < 0 else 0.0
    if base:
        bars = [replace(bar, start=base) if bar.kind in _BASED else bar for bar in bars]

    if all(bar.interval is None for bar in bars):
        label = None
    elif ci_label is not None:
        label = ci_label
    else:
        label = f"{ci:.0%} interval" if count is not None else "interval"
    return WaterfallLayout(tuple(bars), axis, bool(base), label)


class _Group(NamedTuple):
    """One group's entries: steps by label in the order given, subtotals by the step before."""

    steps: dict[str, Step]
    subtotals: dict[str | None, list[str]]


def _read_group(entries: object) -> _Group:
    """Index one group's entries by step label, refusing a repeated one."""
    if isinstance(entries, (str, bytes)) or not isinstance(entries, Iterable):
        raise SpecError("the entries must be a sequence of Step or Subtotal")
    group = _Group({}, {})
    previous: str | None = None
    for index, entry in enumerate(entries):
        if isinstance(entry, Subtotal):
            group.subtotals.setdefault(previous, []).append(entry.label)
        elif not isinstance(entry, Step):
            raise SpecError(f"entry {index} must be a Step or Subtotal")
        elif entry.label in group.steps:
            raise SpecError(f"step {entry.label!r} more than once; groups match steps by label")
        else:
            group.steps[entry.label] = entry
            previous = entry.label
    return group


def _match_groups(groups: Mapping[Any, _Group], *, name: str) -> None:
    """Refuse groups whose steps or subtotals differ from the first group's."""
    first = next(iter(groups))
    steps, subtotals = groups[first]
    sampled: Any = None
    whiskered: Any = None
    for group, (own_steps, own_subtotals) in groups.items():
        if not own_steps:
            raise SpecError(f"{name}: group {group!r} has no steps")
        for short, held, expected in ((group, own_steps, steps), (first, steps, own_steps)):
            missing = next((label for label in expected if label not in held), None)
            if missing is not None:
                raise SpecError(
                    f"{name}: group {short!r} has no step {missing!r}; add it with a change of 0"
                )
        for step in (None, *steps):
            own, shared = own_subtotals.get(step, []), subtotals.get(step, [])
            if own != shared:
                where = "before the first step" if step is None else f"after step {step!r}"
                raise SpecError(
                    f"{name}: group {group!r} has subtotals {own} {where}, but group {first!r} "
                    f"has {shared}; every group needs the same subtotals in the same places"
                )
        if any(step.samples is not None for step in own_steps.values()):
            sampled = (group,)
        if any(step.interval is not None for step in own_steps.values()):
            whiskered = (group,)
    if sampled and whiskered and sampled != whiskered:
        raise SpecError(
            f"{name}: group {sampled[0]!r} has samples and group {whiskered[0]!r} has intervals; "
            "they cannot be mixed in one chart"
        )


def _largest_change(label: str, groups: Iterable[_Group]) -> float:
    """Return a step's largest absolute change in any group."""
    steps = (group.steps[label] for group in groups)
    return max(
        abs(fmean(step.samples) if step.samples is not None else cast(float, step.value))
        for step in steps
    )


def layout_waterfalls(
    groups: Mapping[Any, Sequence[Step | Subtotal]],
    *,
    name: str,
    fmt: Format,
    observed_total: Mapping[Any, float | Sequence[float]] | None,
    residual_label: str,
    total_label: str,
    order: Literal["given", "magnitude"],
    max_steps: int | None,
    ci: float,
    ci_label: str | None,
    domain: tuple[float, float] | None,
) -> GroupedLayout:
    """Position several waterfalls on one change axis, their bars paired into rows.

    Steps are matched by label and take the first group's order. Each group is laid out by
    `layout_waterfall`, so without ranking or folding its bars are those of its own chart.

    Parameters
    ----------
    groups
        Entries by group: at least two groups with the same steps, and the same subtotals
        after the same steps.
    name
        The surface to name in errors.
    observed_total
        Measured total change by group; a group left out has none.
    order
        ``"magnitude"`` sorts steps by their largest absolute change in any group.
    max_steps
        Keep this many steps, ranked the same way, and fold the rest in every group.
    fmt, residual_label, total_label, ci, ci_label, domain
        As for `layout_waterfall`.

    Returns
    -------
    GroupedLayout
        The rows, the shared axis domain and the interval name.

    Raises
    ------
    SpecError
        On invalid entries or options, or groups that do not match.
    """
    if not isinstance(groups, Mapping):
        raise SpecError(
            f"{name}: data must be a dataframe, or a mapping of group name to its Step and "
            "Subtotal entries"
        )
    if len(groups) < 2:
        raise SpecError(f"{name}: at least two groups are needed, got {list(groups)}")
    read: dict[Any, _Group] = {}
    for group, entries in groups.items():
        with _naming(f"{name}: group {group!r}"):
            read[group] = _read_group(entries)
    _match_groups(read, name=name)
    if observed_total is None:
        observed_total = {}
    elif not isinstance(observed_total, Mapping):
        raise SpecError(f"{name}: observed_total must be a mapping of group name to total change")
    unknown = next((group for group in observed_total if group not in read), None)
    if unknown is not None:
        raise SpecError(
            f"{name}: observed_total names {unknown!r}, which is not a group; the groups are "
            f"{list(read)}"
        )

    labels, subtotals = next(iter(read.values()))
    ranked = list(labels)
    with _naming(name):
        _validate_options(
            has_subtotal=bool(subtotals),
            order=order,
            max_steps=max_steps,
            ci=ci,
            direction="higher_is_better",
            start=None,
        )
        axis = None if domain is None else _explicit_domain(domain, level=False)
    if order == "magnitude" or max_steps is not None:
        ranked.sort(key=lambda label: -_largest_change(label, read.values()))
    shown = ranked if order == "magnitude" else list(labels)
    kept = None if max_steps is None else frozenset(ranked[:max_steps])

    opening = [Subtotal(label) for label in subtotals.get(None, ())]
    layouts: list[WaterfallLayout] = []
    for group, (steps, _) in read.items():
        sequence: list[Step | Subtotal] = [*opening]
        for label in shown:
            sequence.append(steps[label])
            sequence.extend(Subtotal(subtotal) for subtotal in subtotals.get(label, ()))
        with _naming(f"{name}: group {group!r}"):
            layout = layout_waterfall(
                sequence,
                fmt=fmt,
                observed_total=observed_total.get(group),
                residual_label=residual_label,
                total_label=total_label,
                max_steps=max_steps,
                ci=ci,
                ci_label=ci_label,
                _kept=kept,
            )
        layouts.append(layout)
    if axis is None:
        axis = _auto_domain([bar for layout in layouts for bar in layout.bars], level=False)
    whiskers = next((one.ci_label for one in layouts if one.ci_label is not None), None)
    return GroupedLayout(tuple(read), _group_rows(layouts, read.values(), shown), axis, whiskers)


def _group_rows(
    layouts: Sequence[WaterfallLayout], groups: Iterable[_Group], shown: Sequence[str]
) -> tuple[GroupRow, ...]:
    """Pair the groups' bars into rows, with a residual row when any group has one."""
    shared: list[list[Bar]] = []
    residuals: list[Bar | None] = []
    for layout, group in zip(layouts, groups, strict=True):
        own = {label: index for index, label in enumerate(group.steps)}
        *bars, total = (
            bar
            if bar.source_index is None
            else replace(bar, source_index=own[shown[bar.source_index]])
            for bar in layout.bars
        )
        residuals.append(bars.pop() if bars[-1].kind == "residual" else None)
        shared.append([*bars, total])
    rows = [GroupRow(bars[0].kind, bars[0].label, bars) for bars in zip(*shared, strict=True)]
    residual = next((bar for bar in residuals if bar is not None), None)
    if residual is not None:
        rows.insert(-1, GroupRow("residual", residual.label, tuple(residuals)))
    return tuple(rows)
