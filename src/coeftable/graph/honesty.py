"""Statistics for honest metric-tree reporting.

Pure functions over level series. Nothing here knows about cards, graphs, or
HTML: a decomposition's credibility is arithmetic, and keeping it separate is
what makes it testable.

The bands and the trade-off threshold here are rules of thumb, not statistical
tests. They know nothing of seasonality and accept as few as three observations,
which is two changes. Only `endpoint_interval` allows for changes that build on
each other; the ribbon and the trade-off check treat each period as independent.
"""

from __future__ import annotations

import math
import statistics
import sys
from collections.abc import Sequence
from itertools import pairwise

from coeftable.errors import SpecError

RESIDUAL_WARN = 0.005
RESIDUAL_FAIL = 0.20
TRADEOFF_R = -0.5

# Two-sided 95% Student t quantiles for 1 to 30 degrees of freedom, then the
# normal quantile plus a term in 1/df, within 0.2% of the exact value.
_T_95 = (
    *(12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228),
    *(2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086),
    *(2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042),
)
_T_95_LIMIT = 1.96
_T_95_SLOPE = 2.372

# The lag-1 autocorrelation of the changes is -0.5 for a series that only bounces
# around a level, and 0 for one that drifts. Momentum is capped as far above 0.
_BOUNCING = -0.5
_MAX_MOMENTUM = 0.5
# Changes needed before the measured autocorrelation is taken at face value.
_TRUSTED_CHANGES = 20

# How rarely ordinary movement should have a change this far from the others, how
# many of the changes may be left out as such, and how many must stay to judge by.
_APART_LEVEL = 0.05
_MAX_APART_SHARE = 0.25
_MIN_USUAL_CHANGES = 3
# Jumps whose net is at most this share of their total size mostly undo each other.
# A metric that switches up, down and up again between two levels has a third. Just
# over 2/5, so that rounding never decides for seven equal jumps up and three down.
_MAX_CANCELLING_NET = 0.4001

# Below this magnitude a positive double is subnormal and has lost most of
# its precision; a quotient landing here is not trustworthy even though it
# is a finite, positive float (see `log_ratio`).
_MIN_NORMAL_RATIO = sys.float_info.min


def _levels(series: Sequence[float], *, name: str) -> tuple[float, ...]:
    """Snapshot a level series, rejecting values that make log ratios undefined."""
    try:
        values = tuple(float(value) for value in series)
    except (TypeError, ValueError, OverflowError) as exc:
        raise SpecError(f"{name} values must be finite numbers") from exc
    if len(values) < 3:
        raise SpecError(f"{name} must have at least 3 observations")
    for value in values:
        if not math.isfinite(value) or value <= 0.0:
            raise SpecError(f"{name} values must be finite and positive")
    return values


def log_ratio(numerator: float, denominator: float) -> float:
    """Log of numerator/denominator, preferring the direct quotient.

    Subtracting two independently rounded logarithms introduces float noise
    on the order of 1e-16 even when the true ratio is exactly constant
    across a series - enough to make a perfectly steady series look like it
    has real variance. The direct quotient avoids that in the common case;
    fall back to subtracting logs when the quotient itself would overflow to
    infinity, underflow to zero, or land in subnormal range. The
    extreme-magnitude case (e.g. 1e-300 over 1e300) needs the overflow/
    underflow fallback to stay finite; a subnormal quotient (e.g. the
    smallest subnormal divided by 1.5, which rounds right back to itself)
    needs the same fallback because it has too few significant bits left to
    trust - subtracting the logs instead stays accurate. Any input that
    can't yield a finite ratio at all - division by zero, an integer pair
    too large for a machine float, a value outside log()'s domain, a NaN -
    raises SpecError instead of a raw arithmetic exception or a silent NaN.
    """
    # Both operands must be positive in their own right. Checking only the
    # quotient lets two negatives through, since their ratio is positive --
    # and a negative level has no logarithm, so the multiplicative noise model
    # this feeds is undefined there regardless of what the division returns.
    #
    # Tested without converting to float: an arbitrary-precision integer pair
    # whose ratio is perfectly representable (10**400 over 10**399) must still
    # work, and float() would overflow on the operands before the division got
    # a chance. NaN fails every comparison, so it is caught by identity.
    try:
        if (
            numerator != numerator
            or denominator != denominator
            or numerator <= 0
            or denominator <= 0
        ):
            raise SpecError("log ratio requires two finite, positive numbers")
    except TypeError as exc:
        raise SpecError("log ratio requires two finite, positive numbers") from exc
    try:
        ratio = numerator / denominator
    except (TypeError, ZeroDivisionError, OverflowError) as exc:
        raise SpecError("log ratio requires two finite, positive numbers") from exc
    if ratio >= _MIN_NORMAL_RATIO and math.isfinite(ratio):
        return math.log(ratio)
    try:
        result = math.log(numerator) - math.log(denominator)
    except (TypeError, ValueError, OverflowError) as exc:
        raise SpecError("log ratio requires two finite, positive numbers") from exc
    if not math.isfinite(result):
        raise SpecError("log ratio requires two finite, positive numbers")
    return result


def weekly_log_changes(series: Sequence[float]) -> tuple[float, ...]:
    """Successive log ratios, the scale on which multiplicative noise is additive."""
    values = _levels(series, name="series")
    return tuple(log_ratio(values[index + 1], values[index]) for index in range(len(values) - 1))


def level_noise(series: Sequence[float]) -> float:
    """Per-level noise: a change's deviation spans two levels, hence the sqrt(2)."""
    return statistics.stdev(weekly_log_changes(series)) / math.sqrt(2.0)


def _overflow_error(magnitude: float, *, purpose: str) -> SpecError:
    """Build the shared "too many orders of magnitude" error."""
    return SpecError(
        f"a magnitude of {magnitude!r} spans too many orders of magnitude to express as {purpose}"
    )


def _require_finite(values: Sequence[float], *, magnitude: float, purpose: str) -> None:
    """Raise the shared overflow error unless every completed value is finite.

    Every guard in this module up to this point protects an intermediate
    step (an exponential, a factor), but a later scale, multiply, or sum can
    still push an already-huge-but-finite intermediate past float range.
    This checks the value actually about to be returned, not just the step
    that most often overflows. `magnitude` is the input driving the
    computation, since the overflowed result itself isn't useful to report.
    """
    if not all(math.isfinite(value) for value in values):
        raise _overflow_error(magnitude, purpose=purpose)


def _guarded_exp(exponent: float, *, purpose: str) -> float:
    """exp(), refusing to silently overflow into infinity.

    Validation only rejects non-finite levels, so `exponent` reaching here is
    always finite - but exp() of a large-magnitude log change or noise band
    can overflow float range before it becomes a percentage or a ribbon
    factor. Before log ratios were made overflow-safe, that overflow became
    an infinite quotient and callers silently returned infinite bounds; an
    infinite answer isn't useful for a report, so refuse explicitly instead.
    """
    try:
        return math.exp(exponent)
    except OverflowError as exc:
        raise _overflow_error(exponent, purpose=purpose) from exc


def _percent(log_change: float) -> float:
    """Convert a log change to a percentage, refusing an infinite answer.

    `_guarded_exp` only catches the exponential itself overflowing; the
    subsequent scale-by-100 can still push an already-huge-but-finite
    exponential past float range (e.g. exp() near 1e307), which would
    otherwise return infinity silently instead of raising.
    """
    purpose = "a percentage change"
    percent = 100.0 * (_guarded_exp(log_change, purpose=purpose) - 1.0)
    _require_finite((percent,), magnitude=log_change, purpose=purpose)
    return percent


def _t_95(df: int) -> float:
    """Two-sided 95% Student t quantile."""
    return _T_95[df - 1] if df <= len(_T_95) else _T_95_LIMIT + _T_95_SLOPE / df


def _t_tail(unexplained: float, df: int) -> float:
    """Two-sided Student t p-value, where `unexplained` is ``df / (df + t**2)``.

    The finite series for whole degrees of freedom (Abramowitz and Stegun, 26.7.3
    and 26.7.4), exact up to rounding.
    """
    sine = math.sqrt(1.0 - unexplained)
    odd = df % 2
    term = math.sqrt(unexplained) if odd else 1.0
    total = 0.0
    for step in range(1 + odd, df, 2):
        total += term
        term *= unexplained * step / (step + 1)
    if odd:
        return 1.0 - 2.0 / math.pi * (math.asin(sine) + sine * total)
    return 1.0 - sine * total


def _is_rarer(unexplained: float, df: int, level: float) -> bool:
    """Whether the `_t_tail` p-value is below `level`."""
    # The normal tail is always thinner and takes no series, so it settles most changes.
    if unexplained > 0.0:
        half_t_squared = df * (1.0 - unexplained) / unexplained / 2.0
        if math.erfc(math.sqrt(half_t_squared)) >= level:
            return False
    return _t_tail(unexplained, df) < level


def _changes_apart(changes: Sequence[float]) -> frozenset[int]:
    """Positions of the few changes that stand clearly apart from all the others.

    Each is compared with the changes nearer to the median than itself, as a new
    observation would be, at a level shared between the changes it could have been.
    None are returned when they mostly undo each other, not counting one spike that
    comes straight back: going back and forth is how the series usually moves.
    """
    count = len(changes)
    median = statistics.median(changes)
    distances = [abs(change - median) for change in changes]
    nearest = sorted(range(count), key=distances.__getitem__)
    most_apart = max(1, int(count * _MAX_APART_SHARE))
    fewest_usual = max(_MIN_USUAL_CHANGES, count - most_apart)
    # Running mean and sum of squares of the `size` nearest changes.
    mean = squares = 0.0
    for size, index in enumerate(nearest):
        gap = changes[index] - mean
        grown = squares + gap * gap * size / (size + 1)
        if (
            size >= fewest_usual
            # Rounding noise in otherwise equal changes is not a gap.
            and not _is_effectively_constant((changes[index], mean))
            and _is_rarer(squares / grown, size - 1, _APART_LEVEL / (size + 1))
            # Of changes equally far out, all or none are left out: rounding orders them.
            and not _is_effectively_constant((distances[index], distances[nearest[size - 1]]))
        ):
            apart = frozenset(nearest[size:])
            # How much each run of neighbouring jumps undoes of itself.
            runs: list[list[float]] = []
            for position in sorted(apart):
                if position - 1 not in apart:
                    runs.append([])
                runs[-1].append(changes[position])
            undone = [math.fsum(map(abs, run)) - abs(math.fsum(run)) for run in runs]
            # One spike that comes straight back is forgiven, so that it does not hide a
            # jump elsewhere. More of them are how the series usually moves.
            size_moved = math.fsum(abs(changes[index]) for index in apart) - max(undone)
            net = abs(math.fsum(changes[index] for index in apart))
            # The tolerance ignores the rounding left by a spike that comes back exactly.
            if net + _CONSTANT_CHANGE_ABS_TOL <= _MAX_CANCELLING_NET * size_moved:
                return frozenset()
            return apart
        mean += gap / (size + 1)
        squares = grown
    return frozenset()


def _endpoint_band(changes: Sequence[float]) -> float:
    """How far a series with these log changes usually moves from first to last."""
    count = len(changes)
    # A jump is not usual movement. It keeps its place, with no deviation of its own.
    apart = _changes_apart(changes)
    usual = count - len(apart)
    mean = math.fsum(c for index, c in enumerate(changes) if index not in apart) / usual
    deviations = [0.0 if index in apart else c - mean for index, c in enumerate(changes)]
    squares = math.fsum(deviation * deviation for deviation in deviations)
    # Whether each change tends to undo the last (bouncing around a level), ignore it
    # (drift) or repeat it (momentum). Two changes cannot tell: theirs is always -0.5.
    autocorrelation = 0.0
    if count > 2 and squares > 0.0:
        autocorrelation = math.fsum(a * b for a, b in pairwise(deviations)) / squares
    # Measured around their own mean, few changes look more like bouncing than they are;
    # 1/count corrects that. Anything below pure bouncing is chance, so it is cut first.
    autocorrelation = min(_MAX_MOMENTUM, max(_BOUNCING, autocorrelation) + 1.0 / count)
    # A few changes say little about which it is, so lean towards drift.
    autocorrelation *= min(1.0, count / _TRUSTED_CHANGES)
    # Variance of the sum of the changes, in units of one change's: `count` for drift,
    # about 3 for bouncing over a long window.
    growth = count + 2.0 * (count - 1) * autocorrelation
    # Student's t allows for a spread estimated from few changes.
    band = _t_95(usual - 1) * math.sqrt(squares / (usual - 1) * growth)
    # Without its jumps a series can be exactly flat; rounding is still not a change.
    return max(band, _CONSTANT_CHANGE_ABS_TOL)


def endpoint_interval(series: Sequence[float]) -> tuple[float, float, float]:
    """Percent change first-to-last with a rule-of-thumb band, as percentages.

    The band is how far the series' usual movement could carry it over the
    window. It starts from the spread of the period-to-period log changes and
    widens with the number of periods only as much as those changes build on
    each other: hardly at all for a series that bounces around a level, with
    the square root of the window for one that drifts. With few periods it
    leans towards drift, so it is wide. It is not a confidence interval, and it
    makes no allowance for seasonality.

    A few changes that stand clearly apart from the others, such as a launch,
    are not counted as usual movement, so they do not widen the band. Telling
    them apart takes at least 5 periods for a jump within one period, and about
    13 for a change that builds up over two or three. Jumps that mostly undo
    each other do count, because the series goes back and forth, unless they are
    one spike that comes straight back.

    A change too large for a percentage is refused. When only the upper bound
    is too large, it is cut off at the largest float: callers read which side
    of 0 a bound is on, and that does not change.
    """
    values = _levels(series, name="series")
    band = _endpoint_band(weekly_log_changes(values))
    total = log_ratio(values[-1], values[0])
    percent = _percent(total)
    try:
        upper = _percent(total + band)
    except SpecError:
        upper = sys.float_info.max
    return (percent, _percent(total - band), upper)


def ribbon_bounds(
    series: Sequence[float],
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Rule-of-thumb bounds around each level: two `level_noise` either way, multiplied."""
    values = _levels(series, name="series")
    sigma = level_noise(values)
    purpose = "a +/-2 sigma ribbon"
    factor = _guarded_exp(2.0 * sigma, purpose=purpose)
    lower = tuple(value / factor for value in values)
    upper = tuple(value * factor for value in values)
    _require_finite((*lower, *upper), magnitude=2.0 * sigma, purpose=purpose)
    return (lower, upper)


def ribbon_domain(
    series: Sequence[float],
    lower: Sequence[float],
    upper: Sequence[float],
) -> tuple[float, float]:
    """Pad the ribbon extent by a tenth of the series span.

    A flat series has zero span, which would collapse the domain; fall back to
    the level's own magnitude, then to 1.0 for a flat-at-zero series. Even
    that fallback pad can underflow to zero against a subnormal-magnitude
    flat series (or round away entirely against a near-max one), so an
    endpoint the padding fails to move is nudged apart with
    `math.nextafter` instead - the returned domain is never degenerate.
    """
    try:
        values = tuple(float(value) for value in series)
        lower_values = tuple(float(value) for value in lower)
        upper_values = tuple(float(value) for value in upper)
    except (TypeError, ValueError, OverflowError) as exc:
        raise SpecError("ribbon domain values must be finite numbers") from exc
    if not (values and lower_values and upper_values):
        raise SpecError("ribbon domain requires at least one observation")
    for value in (*values, *lower_values, *upper_values):
        if not math.isfinite(value):
            raise SpecError("ribbon domain values must be finite")
    span = (max(values) - min(values)) or abs(max(values)) or 1.0
    raw_lo = min(lower_values)
    raw_hi = max(upper_values)
    pad = 0.1 * span
    lo = raw_lo - pad
    hi = raw_hi + pad
    if lo == raw_lo:
        lo = math.nextafter(raw_lo, -math.inf)
    if hi == raw_hi:
        hi = math.nextafter(raw_hi, math.inf)
    _require_finite((lo, hi), magnitude=span, purpose="a ribbon domain")
    return (lo, hi)


def _combine_column(column: tuple[float, ...], op: str) -> float:
    """Sum or multiply one pointwise column, refusing an out-of-range result.

    `math.fsum` itself raises `OverflowError` when a finite-input sum can't
    fit in float range; `math.prod` instead returns infinity silently. Both
    are folded into the module's own overflow error so neither leaks past
    this module or returns a non-finite series silently.
    """
    purpose = "an implied series"
    magnitude = max(abs(value) for value in column)
    try:
        combined = math.fsum(column) if op == "+" else math.prod(column)
    except OverflowError as exc:
        raise _overflow_error(magnitude, purpose=purpose) from exc
    _require_finite((combined,), magnitude=magnitude, purpose=purpose)
    return combined


def implied_series(children: Sequence[Sequence[float]], op: str) -> tuple[float, ...]:
    """Combine children pointwise under the decomposition's operator.

    Children are normalized to float before combining: leaving an integer
    column unconverted lets it stay arbitrary-precision through the
    multiply/sum, so a later `math.isfinite` on an out-of-float-range int
    result raises `OverflowError` instead of this function returning
    cleanly or raising `SpecError` like every other overflow here does.
    """
    if op not in ("+", "x"):
        raise SpecError("decomposition op must be '+' or 'x'")
    if not children:
        raise SpecError("decomposition must have at least one child")
    lengths = {len(child) for child in children}
    if len(lengths) != 1:
        # zip(strict=True) would raise ValueError here; report our own error type.
        raise SpecError("decomposition children must all have the same length")
    try:
        normalized = [tuple(float(value) for value in child) for child in children]
    except (TypeError, ValueError, OverflowError) as exc:
        raise SpecError("decomposition children values must be finite numbers") from exc
    for child in normalized:
        if not all(math.isfinite(value) for value in child):
            raise SpecError("decomposition children values must be finite numbers")
    columns = zip(*normalized, strict=True)
    return tuple(_combine_column(tuple(column), op) for column in columns)


def _parent_and_implied(
    parent: Sequence[float], children: Sequence[Sequence[float]], op: str
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Coerce the parent and combine its children, refusing empty or mismatched series."""
    try:
        values = tuple(float(value) for value in parent)
    except (TypeError, ValueError, OverflowError) as exc:
        raise SpecError("decomposition parent values must be finite numbers") from exc
    if not values:
        raise SpecError("decomposition parent must have at least one value")
    implied = implied_series(children, op)
    if len(implied) != len(values):
        raise SpecError("decomposition children must match the parent's length")
    return values, implied


def identity_gap(parent: Sequence[float], children: Sequence[Sequence[float]], op: str) -> float:
    """Mean relative discrepancy between a parent and its combined children."""
    values, implied = _parent_and_implied(parent, children, op)
    for value in values:
        if not math.isfinite(value) or value == 0.0:
            raise SpecError("decomposition parent values must be finite and non-zero")
    purpose = "a decomposition's identity gap"
    magnitude = max(abs(value) for value in values)
    try:
        gap = math.fsum(
            abs(value - other) / abs(value) for value, other in zip(values, implied, strict=True)
        ) / len(values)
    except OverflowError as exc:
        raise _overflow_error(magnitude, purpose=purpose) from exc
    _require_finite((gap,), magnitude=magnitude, purpose=purpose)
    return gap


# A relative-only tolerance fails for changes whose true magnitude is itself
# tiny (e.g. a geometric ratio a hair above 1): the allowed spread shrinks
# along with the changes, while the float noise from independently rounded
# divisions and logarithms stays a fixed ~1e-16 regardless of scale. The
# absolute floor catches that noise; it's far below any change size a real
# report would ever treat as meaningful.
_CONSTANT_CHANGE_ABS_TOL = 1e-12
_CONSTANT_CHANGE_REL_TOL = 1e-9


def _is_effectively_constant(values: Sequence[float]) -> bool:
    """Report whether a change series has no real variation, only rounding noise.

    An exact `len(set(values)) == 1` check is wrong here: even with the
    overflow-safe quotient in `log_ratio`, floating-point division and
    logarithms are not perfectly associative, so a genuinely constant-ratio
    series can still produce a handful of changes that differ by ~1e-16.
    Comparing the spread of the changes to a tolerance combining a relative
    term - so noise is judged against the changes' own magnitude when that
    magnitude is large - with an absolute floor - so noise is still caught
    when the changes themselves are already tiny - treats float-epsilon-scale
    noise as "no variation" at every scale, while any variation of a real
    size still counts.
    """
    spread = max(values) - min(values)
    scale = max(abs(value) for value in values)
    return spread <= _CONSTANT_CHANGE_ABS_TOL + _CONSTANT_CHANGE_REL_TOL * scale


def tradeoff_pairs(
    named: Sequence[tuple[str, Sequence[float]]],
) -> tuple[tuple[str, str, float], ...]:
    """Sibling pairs whose week-to-week changes move strongly against each other.

    Correlating changes rather than levels is deliberate: two rising series are
    trivially correlated in level while their movements may be unrelated. A
    perfectly steady sibling has (up to float noise) zero variance in its
    changes; statistics.correlation is undefined for it, so it is skipped
    rather than treated as an error - every other pair is still evaluated
    normally.
    """
    all_changes = [(name, weekly_log_changes(series)) for name, series in named]
    lengths = {len(series_changes) for _, series_changes in all_changes}
    if len(lengths) > 1:
        raise SpecError("sibling series must all have the same length")
    changes = [
        (name, series_changes)
        for name, series_changes in all_changes
        if not _is_effectively_constant(series_changes)
    ]
    found: list[tuple[str, str, float]] = []
    for index, (left_name, left) in enumerate(changes):
        for right_name, right in changes[index + 1 :]:
            correlation = statistics.correlation(left, right)
            if correlation < TRADEOFF_R:
                found.append((left_name, right_name, correlation))
    return tuple(found)


def endpoint_identity_gap(
    parent_series: Sequence[float], children_series: Sequence[Sequence[float]], op: str
) -> float:
    """Relative discrepancy between the parent and its implied children.

    Computed at the first and last observation only, the larger of the two.

    `identity_gap` averages that discrepancy over every observation, so a
    decomposition that tracks its parent closely for most of the window but
    diverges badly only at the endpoint still reports a small mean gap. The
    edge labels this gates are themselves computed from the endpoints alone
    (`log_ratio(child[-1], child[0])`), so whether to trust them has to be
    judged at the endpoints too, not smoothed away by an in-between average.
    """
    values, implied = _parent_and_implied(parent_series, children_series, op)
    first, last = values[0], values[-1]
    for value in (first, last):
        if not math.isfinite(value) or value == 0.0:
            raise SpecError("decomposition parent values must be finite and non-zero")
    return max(
        abs(first - implied[0]) / abs(first),
        abs(last - implied[-1]) / abs(last),
    )


def combined_identity_gap(
    parent_series: Sequence[float], children_series: Sequence[Sequence[float]], op: str
) -> float:
    """Take the larger of a decomposition's whole-series and endpoint identity gaps.

    Either one exceeding `RESIDUAL_WARN` means the labels -- which describe the
    endpoint change specifically -- do not reconcile with the parent. Every
    consumer keys off this same combined value rather than picking its own
    measure: implied-identity scaling, a clean unbadged card, and operator
    inference all require *both* the whole-series mean and the endpoints alone
    to agree with the parent.

    This applies to both operators. An additive slice's contributions are
    endpoint deltas just as a factorization's are endpoint log shares, so a
    shortfall confined to the last observation dilutes below the mean threshold
    in exactly the same way -- injecting no residual and refusing nothing,
    while the numbers on the page fail to add up to the parent's own move.
    """
    return max(
        identity_gap(parent_series, children_series, op),
        endpoint_identity_gap(parent_series, children_series, op),
    )


def infer_op(parent: Sequence[float], children: Sequence[Sequence[float]]) -> str:
    """Derive whether `children` combine into `parent` additively or multiplicatively.

    The two candidates are not close together on real data: a genuine sum
    reconciles exactly under `"+"` and is off by orders of magnitude under
    `"x"`, and vice versa, so picking the smaller identity gap recovers the
    caller's intent rather than guessing at it. Declaring the operator is
    therefore optional -- it is derivable from the numbers the caller already
    supplied.

    A genuine additive series with signed or zero children still scores under
    `"x"`; its product simply has a much larger gap, so `"+"` wins by score.
    A candidate is undefined only when the shared gap calculation cannot be
    made, such as when a parent value is zero or non-finite.

    Raises `SpecError` when neither reading explains the parent, which is a
    more useful failure than arbitrarily adopting one and then blaming the
    caller's arithmetic for the gap it leaves.
    """
    scored: dict[str, float] = {}
    failures: list[SpecError] = []
    for candidate in ("+", "x"):
        try:
            scored[candidate] = combined_identity_gap(parent, children, candidate)
        except SpecError as exc:
            # Undefined for this candidate, so eliminate it rather than
            # ranking it last.
            failures.append(exc)
            continue
    if not scored:
        if failures and all(str(exc) == str(failures[0]) for exc in failures[1:]):
            raise failures[0]
        raise SpecError(
            "a decomposition's operator could not be inferred: these children combine "
            "into neither a sum nor a product of the parent"
        )
    best = min(scored, key=lambda candidate: scored[candidate])
    if scored[best] > RESIDUAL_FAIL:
        coverage = (1.0 - scored[best]) * 100.0
        raise SpecError(
            "a decomposition's operator could not be inferred: the closest reading "
            f"({best!r}) explains only {coverage:.1f}% of the parent, and a "
            "decomposition explaining under 80% is not a decomposition"
        )
    return best
