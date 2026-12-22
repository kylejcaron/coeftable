"""Waterfall entries and the layout that turns them into positioned bars."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from numbers import Real
from statistics import fmean
from typing import Literal, cast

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


def _fold(parts: list[_Part], keep: int, quantiles: _Quantiles) -> list[_Part]:
    """Keep the `keep` largest steps in order and fold the rest into one bar after them."""
    if len(parts) - keep < 2:
        return parts
    largest = set(sorted(range(len(parts)), key=lambda i: -abs(parts[i].value))[:keep])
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
            parts = _fold(parts, max_steps, quantiles)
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
