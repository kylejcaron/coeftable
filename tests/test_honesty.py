import math
import random
import statistics
import sys

import pytest

from coeftable.errors import SpecError
from coeftable.graph.honesty import (
    RESIDUAL_FAIL,
    RESIDUAL_WARN,
    TRADEOFF_R,
    endpoint_identity_gap,
    endpoint_interval,
    identity_gap,
    implied_series,
    infer_op,
    level_noise,
    log_ratio,
    ribbon_bounds,
    ribbon_domain,
    tradeoff_pairs,
    weekly_log_changes,
)


def test_weekly_log_changes_are_successive_log_ratios():
    changes = weekly_log_changes((100.0, 110.0, 121.0))
    assert changes == pytest.approx((math.log(1.1), math.log(1.1)))


def test_level_noise_is_the_change_deviation_over_root_two():
    # A change spans two levels, so it is noisier than either one.
    changes = weekly_log_changes((100.0, 104.0, 103.0, 110.0, 108.0, 116.0))
    expected = statistics.stdev(changes) / math.sqrt(2)
    assert level_noise((100.0, 104.0, 103.0, 110.0, 108.0, 116.0)) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("steps", "expected"),
    [
        # Each expected band is t * s * sqrt(h + 2(h - 1)r), in units of one step, with t from
        # a printed table. `r` is the lag-1 autocorrelation, at least -0.5, plus 1/h, at most
        # 0.5, times h/20 up to 20 changes. Every usual change is 1 from their mean, so
        # s^2 = n/(n - 1) for n usual changes.
        ((1, -1), 12.706 * math.sqrt(2 * 2.1)),  # 3 periods: no autocorrelation, r = 0.5/10
        ((1, -1, -1, 1), 3.182 * math.sqrt(4 / 3 * 4)),  # drift: r = -1/4 + 1/4
        ((1, 1, -1, -1), 3.182 * math.sqrt(4 / 3 * 4.6)),  # momentum: r = 0.5/5
        # The same bounce at three lengths: the longer the window, the clearer that it bounces.
        ((1, -1) * 2, 3.182 * math.sqrt(4 / 3 * 3.7)),  # r = (-1/2 + 1/4)/5
        ((1, -1) * 4, 2.365 * math.sqrt(8 / 7 * 5.9)),  # r = (-1/2 + 1/8) * 0.4
        ((1, -1) * 16, 2.0395 * math.sqrt(32 / 31 * 2.9375)),  # r = -1/2 + 1/32
        ((3, 1, 3, 1), 3.182 * math.sqrt(4 / 3 * 3.7)),  # growth of 2 per period, then bounce_4
        ((1, 1, 1, -1, -1, -1), 2.571 * math.sqrt(6 / 5 * 7.5)),  # r = 0.5 * 0.3, not 2/3 * 0.3
        # The jump is left out of t and s but keeps its place between the others, so h = 9
        # and the two -1 beside it are not neighbours: r = (2/8 + 1/9) * 9/20.
        ((1, 1, -1, -1, 20, -1, -1, 1, 1), 2.365 * math.sqrt(8 / 7 * 11.6)),
    ],
    ids=[
        *("3_periods", "drift", "momentum", "bounce_4", "bounce_8", "bounce_32"),
        *("bounce_and_growth", "capped_momentum", "jump"),
    ],
)
@pytest.mark.parametrize("scale", [0.1, -0.1], ids=["up_first", "down_first"])
def test_endpoint_band_widens_only_as_far_as_a_series_drifts(steps, expected, scale):
    series = [100.0]
    for step in steps:
        series.append(series[-1] * math.exp(scale * step))
    delta, lower, upper = endpoint_interval(series)
    total = math.log1p(delta / 100)
    assert total == pytest.approx(scale * sum(steps), abs=1e-9)
    # t is rounded in the table and approximated above 30 degrees of freedom.
    assert math.log1p(upper / 100) - total == pytest.approx(0.1 * expected, rel=2e-3)
    assert total - math.log1p(lower / 100) == pytest.approx(0.1 * expected, rel=2e-3)


def test_constant_growth_has_no_band():
    assert endpoint_interval((64.0, 96.0, 144.0, 216.0)) == pytest.approx((237.5, 237.5, 237.5))


@pytest.mark.parametrize(
    ("lift", "coloured"),
    [
        ((1.0,) * 3 + (1.5,) * 2, True),
        ((1.0,) * 4 + (1.5,) * 4, True),
        ((1.0,) * 13 + (1.5,) * 13, True),
        ((1.0,) * 12 + (1.2, 1.4) + (1.6,) * 12, True),
        ((1.0,) * 6 + (1.2, 1.4) + (1.6,) * 5, True),
        ((1.0,) * 12 + (1.5,) + (1.0,) * 13, False),
        ((1.0,) * 6 + (4.0,) + (1.0,) * 6 + (1.5,) * 13, True),
        ((1.0,) * 9 + (1.5,) * 8 + (1.0,) * 9, False),
        (((1.0,) * 8 + (1.5,) * 8) * 2, True),
        ((1.0,) * 26, False),
    ],
    ids=[
        *("jump_5_periods", "jump_8_periods", "jump_26_periods"),
        *("jump_over_3_of_26", "jump_over_3_of_13"),
        *("spike_that_comes_back", "spike_then_jump", "two_switches"),
        *("three_switches", "none"),
    ],
)
def test_a_jump_is_not_usual_movement(lift, coloured):
    # A level that wobbles by up to 3%. Counted as usual movement, a jump of any size
    # would widen the band past itself.
    wobble = (100.0, 102.0, 99.0, 101.0, 103.0, 100.0, 98.0)
    series = [wobble[index % 7] * factor for index, factor in enumerate(lift)]
    for values in (series, [1 / value for value in series], [value * 1e-200 for value in series]):
        _, lower, upper = endpoint_interval(values)
        assert (lower > 0.0 or upper < 0.0) is coloured


# 14 jumps of the same size, more than a quarter of the 52 changes: leaving out only some of
# them would let rounding pick which.
_MANY_EQUAL_JUMPS = [100.0]
for _index in range(52):
    _factor = 1.1 if _index % 4 == 0 else 1 / 1.1 if _index == 5 else 1.0
    _MANY_EQUAL_JUMPS.append(_MANY_EQUAL_JUMPS[-1] * _factor)
# 102 to 103 and 103 to 102 are equally far from the median, but only one of them stands
# apart from the mean of the nearer changes, which the two large jumps are not part of.
# Testing whichever rounding puts first would decide the colour.
_UP_AND_DOWN = [100.0] * 8 + [152.0, 152.0, 151.0, 151.0, 153.0, 153.0, 153.0]
_UP_AND_DOWN += [102.0, 102.0, 102.0, 102.0, 104.0, 103.0, 102.0, 103.0, 103.0, 103.0, 103.0]


@pytest.mark.parametrize(
    "levels", [_MANY_EQUAL_JUMPS, _UP_AND_DOWN], ids=["over_a_quarter", "up_and_down"]
)
def test_equal_jumps_are_judged_alike_at_any_scale(levels):
    expected = endpoint_interval(levels)
    for scale in (0.007, 0.3, 0.37, 3.0, 1e6):
        assert endpoint_interval([level * scale for level in levels]) == pytest.approx(expected)


@pytest.mark.parametrize(
    "levels",
    [(0.3,) * 6 + (0.1 + 0.2,) * 2, (0.3,) * 4 + (0.36,) + (0.1 + 0.2,) * 5],
    ids=["flat", "spike"],
)
def test_rounding_noise_in_a_flat_series_is_not_a_change(levels):
    _, lower, upper = endpoint_interval(levels)
    assert lower < 0.0 < upper


def _coloured_share(
    level: float, drift: float, periods: int, change: float = 0.0, over: int | None = None
) -> float:
    """Share of simulated metrics whose interval excludes no change.

    `level` and `drift` are the noise around each level and in each step, `change` is the
    real log change, built up evenly over the window or over `over` periods in its middle.
    """
    start, length = (0, periods - 1) if over is None else (periods // 2, over)
    rng = random.Random(7)  # noqa: S311  -- deterministic simulation seed
    runs = 300
    coloured = 0
    for _ in range(runs):
        walk = 0.0
        series = []
        for index in range(periods):
            walk += rng.gauss(0.0, drift)
            trend = change * min(max(index - start, 0) / length, 1.0)
            series.append(math.exp(walk + rng.gauss(0.0, level) + trend))
        _, lower, upper = endpoint_interval(series)
        coloured += lower > 0.0 or upper < 0.0
    return coloured / runs


def test_noise_is_rarely_coloured_and_a_real_change_usually_is():
    # A band that ignores the window's length colours most drift. One that always widens
    # with it misses a gradual change in a metric that bounces around a level, and one that
    # counts a jump as usual movement misses the jump.
    noise = {"drift": (0.0, 0.03), "bounce": (0.03, 0.0), "both": (0.021, 0.015)}
    false = {
        (name, periods): _coloured_share(*sizes, periods)
        for name, sizes in noise.items()
        for periods in (8, 26, 53)
    }
    assert {key: share for key, share in false.items() if share > 0.10} == {}
    found = {
        (over, periods): _coloured_share(0.03, 0.0, periods, change=0.30, over=over)
        for over in (None, 1)
        for periods in (26, 53)
    }
    assert {key: share for key, share in found.items() if share < 0.60} == {}


def test_a_band_past_the_largest_percentage_leaves_the_change_expressible():
    # The change itself is a finite percentage. Only its upper bound overflows, which says
    # nothing about the direction, so the bound is cut off instead of the series refused.
    delta, lower, upper = endpoint_interval((1.0, 1e150, 1e301))
    assert delta == pytest.approx(1e303)
    assert 0.0 < lower < delta < upper < math.inf


def test_a_noisy_flat_series_produces_an_interval_spanning_zero():
    noisy = (100.0, 108.0, 94.0, 106.0, 97.0, 101.0)
    _, lower, upper = endpoint_interval(noisy)
    assert lower < 0.0 < upper


def test_ribbon_bounds_scale_each_level_multiplicatively():
    series = (100.0, 110.0, 105.0, 115.0)
    sigma = level_noise(series)
    lower, upper = ribbon_bounds(series)
    assert lower[0] == pytest.approx(100.0 * math.exp(-2 * sigma))
    assert upper[0] == pytest.approx(100.0 * math.exp(+2 * sigma))


def test_ribbon_domain_pads_by_a_tenth_of_the_series_span():
    series = (100.0, 110.0, 105.0, 115.0)
    lower, upper = ribbon_bounds(series)
    lo, hi = ribbon_domain(series, lower, upper)
    span = max(series) - min(series)
    assert lo == pytest.approx(min(lower) - 0.1 * span)
    assert hi == pytest.approx(max(upper) + 0.1 * span)


def test_ribbon_domain_survives_a_flat_series():
    # span would be 0; the fallback keeps the domain non-degenerate.
    flat = (50.0, 50.0, 50.0)
    lower, upper = ribbon_bounds(flat)
    lo, hi = ribbon_domain(flat, lower, upper)
    assert hi > lo


def test_identity_gap_is_zero_for_an_exact_additive_split():
    parent = (10.0, 20.0, 30.0)
    children = ((4.0, 8.0, 12.0), (6.0, 12.0, 18.0))
    assert identity_gap(parent, children, "+") == pytest.approx(0.0)


def test_identity_gap_is_zero_for_an_exact_multiplicative_split():
    parent = (12.0, 24.0)
    children = ((3.0, 4.0), (4.0, 6.0))
    assert identity_gap(parent, children, "x") == pytest.approx(0.0)


def test_identity_gap_measures_mean_relative_shortfall():
    parent = (100.0, 100.0)
    children = ((40.0, 30.0),)  # short by 60% then 70%
    assert identity_gap(parent, children, "+") == pytest.approx(0.65)


def test_endpoint_identity_gap_rejects_a_zero_parent_endpoint():
    with pytest.raises(SpecError, match="finite and non-zero"):
        endpoint_identity_gap((0.0, 10.0), ((0.0, 10.0),), "+")


def test_infer_op_reports_a_zero_parent_value_directly():
    with pytest.raises(SpecError, match="decomposition parent values must be finite and non-zero"):
        infer_op((0.0, 10.0), ((0.0, 10.0),))


def test_tradeoff_pairs_flag_only_strongly_negative_change_correlation():
    rising = (100.0, 110.0, 121.0, 133.0)
    # Exact reciprocal of `rising`: its weekly log changes are the negation
    # of rising's, so the correlation is exactly -1.0.
    falling = tuple(10000.0 / value for value in rising)
    together = (100.0, 110.0, 121.0, 133.0)
    pairs = tradeoff_pairs((("a", rising), ("b", falling), ("c", together)))
    names = {(x, y) for x, y, _ in pairs}
    assert ("a", "b") in names
    assert ("a", "c") not in names


def test_tradeoff_pairs_skips_a_steady_sibling_instead_of_erroring():
    steady = (100.0, 100.0, 100.0, 100.0)
    rising = (100.0, 110.0, 121.0, 133.0)
    # Exact reciprocal of `rising`, so its correlation with `rising` is -1.0.
    falling = tuple(10000.0 / value for value in rising)
    pairs = tradeoff_pairs((("steady", steady), ("a", rising), ("b", falling)))
    names = {(x, y) for x, y, _ in pairs}
    assert ("a", "b") in names
    assert all("steady" not in pair for pair in names)


def test_weekly_log_changes_stay_finite_across_wildly_different_magnitudes():
    series = (1e-300, 1e300, 1e-300)
    changes = weekly_log_changes(series)
    assert all(math.isfinite(change) for change in changes)
    assert changes == pytest.approx(
        (math.log(1e300) - math.log(1e-300), math.log(1e-300) - math.log(1e300))
    )


def _geometric(magnitude: float, ratio: float, n: int) -> tuple[float, ...]:
    values = [magnitude]
    for _ in range(n - 1):
        values.append(values[-1] * ratio)
    return tuple(values)


def test_weekly_log_changes_are_exactly_constant_for_a_clean_geometric_series():
    series = _geometric(100.0, 1.08, 8)
    changes = weekly_log_changes(series)
    assert len(set(changes)) == 1


def test_tradeoff_pairs_treats_a_pair_of_geometric_siblings_as_steady():
    # Subtracting independently rounded logs can leave ~1e-16 noise across an
    # exactly constant-ratio series' changes; an exact zero-variance check
    # would mistake that noise for real movement and correlate it into a
    # spurious trade-off. Probe several ratios and starting magnitudes since
    # the defect is data-dependent - it doesn't show up for every input.
    ratios = (1.02, 1.08, 1.2, 0.9, 0.75, 3.3, 1.1, 0.5)
    magnitudes = (1e-4, 1.0, 50.0, 100.0, 1e6)
    for ratio in ratios:
        for magnitude in magnitudes:
            first = _geometric(magnitude, ratio, 10)
            second = _geometric(magnitude * 3.0, ratio, 10)
            assert tradeoff_pairs((("first", first), ("second", second))) == ()


def test_endpoint_interval_refuses_a_percentage_that_would_be_infinite():
    # The total log change (~1382) is finite, but exp() of it overflows
    # before it can become a percentage; before log ratios were made
    # overflow-safe this silently returned an infinite bound instead.
    with pytest.raises(SpecError, match="orders of magnitude"):
        endpoint_interval((1e-300, 1.0, 1e300))


def test_tradeoff_pairs_excludes_a_pair_exactly_at_the_threshold():
    # Correlation is scale-invariant: these two series' weekly log changes are
    # proportional to (1, 0, -1) and (-1, 1, 0), whose correlation is exactly
    # -0.5 - right at TRADEOFF_R, which must NOT count as "strongly negative".
    e = math.e
    first = (100.0, 100.0 * e, 100.0 * e, 100.0)
    second = (100.0, 100.0 / e, 100.0, 100.0)
    correlation = statistics.correlation(weekly_log_changes(first), weekly_log_changes(second))
    assert correlation == pytest.approx(TRADEOFF_R)
    assert tradeoff_pairs((("first", first), ("second", second))) == ()


def test_tradeoff_threshold_is_strict():
    assert TRADEOFF_R == -0.5


def test_thresholds_match_the_spec():
    assert RESIDUAL_WARN == 0.005
    assert RESIDUAL_FAIL == 0.20


def test_short_series_is_rejected():
    with pytest.raises(SpecError, match="at least 3"):
        endpoint_interval((100.0, 110.0))


def test_nonpositive_levels_are_rejected():
    # Log ratios are undefined at or below zero; refuse rather than emit nan.
    with pytest.raises(SpecError, match="positive"):
        weekly_log_changes((100.0, 0.0, 50.0))


def test_endpoint_interval_refuses_a_percentage_that_only_overflows_on_scaling():
    # exp(707) ~= 1.11e307 is finite - the exponential guard alone would let
    # it through - but multiplying by 100 to form a percentage pushes past
    # float range. Two equal weekly changes give a zero band so all three
    # returned percentages hit this scaling-only overflow.
    v2 = math.exp(353.5)
    v3 = math.exp(707.0)
    assert math.isfinite(v3)
    with pytest.raises(SpecError, match="orders of magnitude"):
        endpoint_interval((1.0, v2, v3))


def test_tradeoff_pairs_treats_near_one_geometric_siblings_as_steady():
    # With log changes around 1e-12, a purely relative tolerance
    # (1e-9 * 1e-12 = 1e-21) is far below the ~1e-16 noise that independent
    # divisions and logs actually introduce, so a genuinely steady pair can
    # look like it has real variance and correlate into a spurious
    # trade-off. These ratios reproduce that spurious -1.0 correlation
    # without the combined absolute+relative tolerance.
    first = tuple(100.0 * (1.0000000000003**index) for index in range(12))
    second = tuple(100.0 * (0.9999999999997**index) for index in range(12))
    assert tradeoff_pairs((("first", first), ("second", second))) == ()


def test_weekly_log_changes_uses_log_subtraction_for_a_subnormal_quotient():
    # The smallest subnormal divided by 1.5 rounds right back to itself,
    # silently losing log(1.5) - the direct-quotient path must be skipped
    # for a subnormal quotient, not only a zero or infinite one.
    smallest_subnormal = 5e-324
    changes = weekly_log_changes((1.5, smallest_subnormal, smallest_subnormal * 2))
    assert changes[0] == pytest.approx(math.log(smallest_subnormal) - math.log(1.5))


def test_ribbon_bounds_refuses_a_factor_that_would_be_infinite():
    # This series' weekly log changes swing by ~+/-1382, large enough that
    # the ribbon's own +/-2 sigma exponential overflows even though the
    # endpoint percentage guard is never exercised.
    series = (1e-300, 1e300, 1e-300, 1e300)
    with pytest.raises(SpecError, match="orders of magnitude"):
        ribbon_bounds(series)


def test_ribbon_bounds_refuses_a_multiplied_bound_that_would_be_infinite():
    # Each level here is close enough to float max, and the +/-2 sigma noise
    # small enough, that the ribbon FACTOR itself is finite (~1.01) - the
    # exponential guard alone would let this through unnoticed - but
    # multiplying an already-near-max, finite, positive level by that
    # finite factor still overflows to infinity.
    near_max = sys.float_info.max
    series = (near_max * 0.99, near_max * 0.999, near_max * 0.995, near_max * 0.998)
    sigma = level_noise(series)
    factor = math.exp(2.0 * sigma)
    assert math.isfinite(factor)
    with pytest.raises(SpecError, match="orders of magnitude"):
        ribbon_bounds(series)


def test_implied_series_normalizes_large_integer_children_before_combining():
    # 10**200 * 10**200 stays an exact, arbitrary-precision Python int if
    # left unconverted, so a later math.isfinite() raises OverflowError
    # instead of the module reporting the overflow as SpecError like every
    # other overflow in this module does.
    huge = 10**200
    result = implied_series(((huge, huge),), "x")
    assert result == (float(huge), float(huge))
    assert all(math.isfinite(value) for value in result)

    with pytest.raises(SpecError, match="orders of magnitude"):
        implied_series(((huge,), (huge,)), "x")


def test_ribbon_domain_stays_nondegenerate_for_a_flat_subnormal_series():
    # 0.1 * span underflows to exactly 0.0 for a subnormal-magnitude flat
    # series, so the naive padded bounds come out equal even though the
    # docstring promises a non-degenerate domain.
    smallest_subnormal = 5e-324
    flat = (smallest_subnormal, smallest_subnormal, smallest_subnormal)
    lower, upper = ribbon_bounds(flat)
    lo, hi = ribbon_domain(flat, lower, upper)
    assert hi > lo
    assert math.isfinite(lo)
    assert math.isfinite(hi)


def test_log_ratio_stays_finite_for_large_but_safe_integer_inputs():
    assert log_ratio(10**400, 10**399) == pytest.approx(math.log(10.0))


def test_log_ratio_refuses_inputs_that_cannot_produce_a_finite_ratio():
    # Every input shape that previously let a raw OverflowError,
    # ZeroDivisionError, or ValueError escape log_ratio instead of SpecError.
    huge = 10**400
    cases = (
        (huge, 10**50),  # the direct quotient itself overflows the divide
        (float(10**300), huge),  # converting the huge side overflows
        (5.0, 0.0),  # division by zero
        (0.0, 5.0),  # log(0.0) is undefined on the fallback path
        (-5.0, 2.0),  # log() of a negative number is undefined
        (float("nan"), 5.0),  # NaN never resolves to a finite log
    )
    for numerator, denominator in cases:
        with pytest.raises(SpecError):
            log_ratio(numerator, denominator)


def _random_positive_finite(rng: random.Random) -> float:
    """A positive float spanning subnormal to near-max magnitude."""
    exponent = rng.uniform(-323, 308)
    mantissa = rng.uniform(1.0, 9.999999)
    return mantissa * (10.0**exponent)


def _random_finite(rng: random.Random) -> float:
    """A signed float spanning subnormal to near-max magnitude."""
    return rng.choice((1.0, -1.0)) * _random_positive_finite(rng)


def _flatten(value):
    if isinstance(value, tuple):
        for item in value:
            yield from _flatten(item)
    else:
        yield value


_PROBE_TRIALS = 400


def test_every_public_function_stays_finite_or_raises_spec_error_across_magnitudes():
    # Several hundred random series spanning subnormal to near-max
    # magnitude, run through every public function in this module. An
    # uncaught exception of any other type, or a non-finite float slipping
    # past a return, fails the test - closing the overflow defect class
    # instead of only the one multiplication site that prompted this.
    rng = random.Random(20260827)  # noqa: S311  -- deterministic fuzz seed, not security-sensitive
    for _ in range(_PROBE_TRIALS):
        length = rng.randint(3, 8)
        series = tuple(_random_positive_finite(rng) for _ in range(length))

        for fn in (weekly_log_changes, level_noise, endpoint_interval, ribbon_bounds):
            try:
                result = fn(series)
            except SpecError:
                continue
            assert all(math.isfinite(value) for value in _flatten(result))

        try:
            lower, upper = ribbon_bounds(series)
            domain = ribbon_domain(series, lower, upper)
            assert all(math.isfinite(value) for value in domain)
        except SpecError:
            pass

        children = tuple(
            tuple(_random_finite(rng) for _ in range(length)) for _ in range(rng.randint(1, 4))
        )
        op = rng.choice(("+", "x"))
        try:
            implied = implied_series(children, op)
            assert all(math.isfinite(value) for value in implied)
        except SpecError:
            pass

        parent = tuple(_random_finite(rng) for _ in range(length))
        try:
            gap = identity_gap(parent, children, op)
            assert math.isfinite(gap)
        except SpecError:
            pass

        named = tuple(
            (f"sibling-{index}", tuple(_random_positive_finite(rng) for _ in range(length)))
            for index in range(rng.randint(2, 4))
        )
        try:
            pairs = tradeoff_pairs(named)
            assert all(math.isfinite(correlation) for _, _, correlation in pairs)
        except SpecError:
            pass


def _random_huge_int(rng: random.Random) -> int:
    """A signed Python int large enough to stay arbitrary-precision through
    arithmetic instead of ever implicitly becoming a machine float."""
    exponent = rng.randint(150, 500)
    return rng.choice((1, -1)) * (10**exponent + rng.randint(0, 999))


_INT_PROBE_TRIALS = 200
_SUBNORMAL_FLAT_MAGNITUDES = (5e-324, 4.9e-324, 1e-323, 2e-323, 1e-320, 1e-310, 1e-300)


def test_public_functions_survive_large_integers_and_flat_subnormal_series():
    # Extends the random-float magnitude sweep above along the two axes it
    # never exercises: raw Python ints large enough to stay
    # arbitrary-precision through arithmetic (implied_series, log_ratio),
    # and perfectly flat series pinned at subnormal magnitude
    # (ribbon_domain). Both previously let a raw OverflowError or a
    # degenerate (lo == hi) domain escape instead of SpecError / a
    # non-degenerate, finite result.
    rng = random.Random(20260827)  # noqa: S311  -- deterministic fuzz seed, not security-sensitive
    probed = 0

    for _ in range(_INT_PROBE_TRIALS):
        length = rng.randint(1, 4)
        children = tuple(
            tuple(_random_huge_int(rng) for _ in range(length)) for _ in range(rng.randint(1, 3))
        )
        op = rng.choice(("+", "x"))
        probed += 1
        try:
            implied = implied_series(children, op)
            assert all(math.isfinite(value) for value in implied)
        except SpecError:
            pass

        numerator = rng.choice((_random_huge_int(rng), _random_positive_finite(rng)))
        denominator = rng.choice((_random_huge_int(rng), _random_positive_finite(rng)))
        probed += 1
        try:
            ratio = log_ratio(numerator, denominator)
            assert math.isfinite(ratio)
        except SpecError:
            pass

    for magnitude in _SUBNORMAL_FLAT_MAGNITUDES:
        flat = (magnitude, magnitude, magnitude)
        probed += 1
        lower, upper = ribbon_bounds(flat)
        lo, hi = ribbon_domain(flat, lower, upper)
        assert hi > lo
        assert math.isfinite(lo)
        assert math.isfinite(hi)

    assert probed == 2 * _INT_PROBE_TRIALS + len(_SUBNORMAL_FLAT_MAGNITUDES)


def test_log_ratio_refuses_two_negative_operands():
    # Their quotient is positive, so a check on the ratio alone lets them
    # through -- but a negative level has no logarithm, and the multiplicative
    # noise model this feeds is undefined there.
    with pytest.raises(SpecError, match="finite, positive"):
        log_ratio(-2.0, -1.0)
    with pytest.raises(SpecError, match="finite, positive"):
        log_ratio(-2.0, -2.0)


def test_log_ratio_refuses_a_single_non_positive_operand():
    for numerator, denominator in ((-2.0, 1.0), (2.0, -1.0), (0.0, 1.0), (1.0, 0.0)):
        with pytest.raises(SpecError, match="finite, positive"):
            log_ratio(numerator, denominator)


def test_log_ratio_still_accepts_two_positives():
    assert log_ratio(2.0, 1.0) == pytest.approx(math.log(2.0))


def test_endpoint_identity_gap_only_ever_raises_spec_error():
    # It is a public function in a module whose one contract is that nothing
    # but SpecError escapes. Probe every out-of-contract parent shape rather
    # than the one that happened to be reported.
    children = [[1.0, 2.0], [3.0, 4.0]]
    bad_parents: tuple[object, ...] = (
        ("x", 10.0),  # non-numeric
        (0.0, 10.0),  # zero first endpoint
        (10.0, 0.0),  # zero last endpoint
        (float("inf"), 10.0),
        (float("nan"), 10.0),
        (10**400, 10.0),  # overflows on conversion
    )
    bad_shapes = (
        ((), children),  # empty parent
        ((4.0, 6.0), [[], []]),  # empty children
        ((4.0, 5.0, 6.0), children),  # both endpoints agree, but the lengths differ
    )
    for parent, parts in (*((parent, children) for parent in bad_parents), *bad_shapes):
        with pytest.raises(SpecError):
            endpoint_identity_gap(parent, parts, "+")  # ty: ignore[invalid-argument-type]

    # A well-formed parent still scores.
    assert endpoint_identity_gap((4.0, 6.0), children, "+") == pytest.approx(0.0)
