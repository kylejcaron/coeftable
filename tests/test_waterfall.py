import math
from itertools import pairwise
from statistics import fmean

import pytest

from coeftable.errors import SpecError
from coeftable.format import Number
from coeftable.waterfall import Bar, Level, Step, Subtotal, layout_waterfall

FMT = Number()


def _steps(*values: float) -> list[Step]:
    return [Step(f"s{index}", value) for index, value in enumerate(values)]


def _of(layout, kind: str) -> list[Bar]:
    return [bar for bar in layout.bars if bar.kind == kind]


def _bounds(bar: Bar) -> tuple[float, float]:
    assert bar.interval is not None
    return bar.interval


def test_running_totals_chain():
    layout = layout_waterfall(_steps(5.2, 4.1, -1.6), fmt=FMT)
    assert [bar.kind for bar in layout.bars] == ["step", "step", "step", "total"]
    spans = [(0, 5.2), (5.2, 9.3), (9.3, 7.7), (0, 7.7)]
    for bar, span in zip(layout.bars, spans, strict=True):
        assert (bar.start, bar.end) == pytest.approx(span)
    assert layout.bars[-1].label == "Total change"
    assert [bar.source_index for bar in layout.bars] == [0, 1, 2, None]


def test_observed_total_residual():
    layout = layout_waterfall(_steps(5.2, 4.1, -1.6), fmt=FMT, observed_total=8.4)
    assert [bar.kind for bar in layout.bars][-2:] == ["residual", "total"]
    residual = layout.bars[-2]
    assert residual.label == "Unexplained"
    assert (residual.start, residual.end) == pytest.approx((7.7, 8.4))
    assert layout.bars[-1].end == pytest.approx(8.4)

    for observed in (7.7004, 7.6996):
        tiny = layout_waterfall(
            _steps(5.2, 4.1, -1.6), fmt=Number(decimals=1), observed_total=observed
        )
        assert not _of(tiny, "residual")
    # A signed format writes a tiny gap "+0.0": still zero.
    signed = Number(decimals=1, signed=True)
    for observed in (7.7004, 7.6996):
        tiny = layout_waterfall(_steps(5.2, 4.1, -1.6), fmt=signed, observed_total=observed)
        assert not _of(tiny, "residual")

    # An exact split misses by 5.6e-17 in floats, which this format would write out.
    noise = layout_waterfall(_steps(0.1, 0.2), fmt=lambda v: f"{v:.3g}", observed_total=0.3)
    assert not _of(noise, "residual")

    named = layout_waterfall(
        _steps(5.2, 4.1, -1.6), fmt=FMT, observed_total=8.4, residual_label="Unattributed"
    )
    assert _of(named, "residual")[0].label == "Unattributed"


def test_magnitude_order():
    values = (-1.9, 3.1, 1.4, 0.8, 4.6, 0.4)
    layout = layout_waterfall(_steps(*values), fmt=FMT, observed_total=20.0, order="magnitude")
    assert [bar.value for bar in _of(layout, "step")] == [4.6, 3.1, -1.9, 1.4, 0.8, 0.4]
    assert [bar.kind for bar in layout.bars][-2:] == ["residual", "total"]

    ties = layout_waterfall(_steps(1.0, -2.0, -1.0, 2.0), fmt=FMT, order="magnitude")
    assert [bar.label for bar in _of(ties, "step")] == ["s1", "s3", "s0", "s2"]


def test_fold():
    layout = layout_waterfall(_steps(4.6, 3.1, -1.9, 1.4, 0.8, -0.3), fmt=FMT, max_steps=3)
    assert [bar.kind for bar in layout.bars] == ["step", "step", "step", "fold", "total"]
    assert [bar.value for bar in _of(layout, "step")] == [4.6, 3.1, -1.9]
    fold = _of(layout, "fold")[0]
    assert fold.label == "3 others"
    assert fold.value == pytest.approx(1.9)
    assert fold.gross == pytest.approx((2.2, -0.3))
    assert fold.members == (("s3", 1.4), ("s4", 0.8), ("s5", -0.3))
    assert (fold.start, fold.end) == pytest.approx((5.8, 7.7))

    kept = layout_waterfall(_steps(4.6, 3.1, -1.9, 1.4), fmt=FMT, max_steps=3)
    assert not _of(kept, "fold")
    assert len(_of(kept, "step")) == 4


def test_subtotal():
    layout = layout_waterfall(
        [Step("a", 5.2), Step("b", 4.1), Subtotal("Funnel"), Step("c", -1.6)], fmt=FMT
    )
    assert [bar.kind for bar in layout.bars] == ["step", "step", "subtotal", "step", "total"]
    subtotal = _of(layout, "subtotal")[0]
    assert subtotal.label == "Funnel"
    assert (subtotal.start, subtotal.end) == pytest.approx((0, 9.3))
    assert layout.bars[3].start == pytest.approx(9.3)
    assert layout.bars[3].source_index == 2


def test_level_axis():
    start = Level("Q1", 1200, "Q2")
    layout = layout_waterfall(_steps(62.4, 49.2, -19.2), fmt=FMT, start=start)
    assert [bar.kind for bar in layout.bars] == [
        "level_start",
        "step",
        "step",
        "step",
        "level_end",
    ]
    first, end = layout.bars[0], layout.bars[-1]
    assert (first.label, first.end) == ("Q1", 1200)
    assert end.label == "Q2"
    assert end.end == pytest.approx(1292.4)
    assert layout.bars[1].start == 1200
    assert layout.breaks
    assert layout.domain[0] < 1200
    assert first.start == end.start == layout.domain[0]

    shifted = layout_waterfall(
        _steps(62.4, 49.2, -19.2), fmt=FMT, start=start, total_interval=(80, 100)
    )
    assert shifted.bars[-1].interval == (1280, 1300)

    negative = layout_waterfall(_steps(-30.0), fmt=FMT, start=Level("a", -1200, "b"))
    assert negative.breaks
    assert -1200 < negative.domain[1] < 0
    assert negative.bars[0].start == negative.domain[1]

    near_zero = layout_waterfall(_steps(-9), fmt=FMT, start=Level("a", 10, "b"))
    assert near_zero.domain[0] == 0
    assert not near_zero.breaks

    flat = layout_waterfall(_steps(0.0), fmt=FMT, start=start)
    low, high = flat.domain
    assert math.isfinite(low) and math.isfinite(high)
    assert low < 1200 < high


def test_domain():
    flat = layout_waterfall(_steps(0.0), fmt=FMT)
    assert flat.domain[0] < 0 < flat.domain[1]
    assert not flat.breaks

    layout = layout_waterfall(_steps(5.2, 4.1, -1.6), fmt=FMT)
    assert layout.domain[0] <= 0
    assert layout.domain[1] >= 9.3

    # Bounds round to half a tick step: a whisker at 10.7 ends the axis at 12.5, not 15.
    reaching = layout_waterfall(_steps(5.2, 4.1, -1.6), fmt=FMT, total_interval=(6.1, 10.7))
    assert reaching.domain == (0.0, 12.5)

    explicit = layout_waterfall(_steps(5.2, 4.1, -1.6), fmt=FMT, domain=(-2, 20))
    assert explicit.domain == (-2, 20)
    with pytest.raises(SpecError, match="domain"):
        layout_waterfall(_steps(5.2, 4.1, -1.6), fmt=FMT, domain=(1, 11))


def test_roles():
    lower = layout_waterfall(_steps(-1.6, 0.0), fmt=FMT, direction="lower_is_better")
    assert [bar.role for bar in _of(lower, "step")] == ["favorable", "inconclusive"]
    assert _of(lower, "total")[0].role == "neutral"

    neutral = layout_waterfall(_steps(-1.6, 2.0), fmt=FMT, direction="neutral")
    assert {bar.role for bar in _of(neutral, "step")} == {"neutral"}

    entries = [
        Step("a", 5.2, role="unfavorable"),
        Step("b", 4.1, interval=(-0.5, 6.0)),
        Step("c", 0.5),
        Step("d", -0.2),
    ]
    given = layout_waterfall(entries, fmt=FMT)
    assert [bar.role for bar in _of(given, "step")] == [
        "unfavorable",
        "inconclusive",
        "favorable",
        "unfavorable",
    ]
    sorted_folded = layout_waterfall(entries, fmt=FMT, order="magnitude", max_steps=2)
    assert [(bar.label, bar.role) for bar in _of(sorted_folded, "step")] == [
        ("a", "unfavorable"),
        ("b", "inconclusive"),
    ]
    assert _of(sorted_folded, "fold")[0].role == "inconclusive"

    # A zero step is inconclusive by sign alone unless a role, interval or draws judge it.
    zeros = layout_waterfall(
        [Step("x", 0.0), Step("y", 0.0, role="inconclusive"), Step("z", 1.0)], fmt=FMT
    )
    assert [(bar.role, bar.judged) for bar in _of(zeros, "step")] == [
        ("inconclusive", False),
        ("inconclusive", True),
        ("favorable", False),
    ]
    sampled = layout_waterfall([Step("x", 0.0), Step("y", samples=[-1.0, 1.0])], fmt=FMT)
    assert [bar.judged for bar in _of(sampled, "step")] == [False, True]


def test_supplied_intervals():
    layout = layout_waterfall([Step("a", 5.2), Step("b", 4.1, interval=(-0.5, 6.0))], fmt=FMT)
    assert layout.bars[0].interval is None
    assert layout.bars[1].interval == pytest.approx((4.7, 11.2))
    assert layout.ci_label == "interval"
    assert layout.bars[-1].interval is None

    with_total = layout_waterfall(
        [Step("a", 5.2), Step("b", 4.1, interval=(-0.5, 6.0))], fmt=FMT, total_interval=(7, 12)
    )
    assert with_total.bars[-1].interval == (7, 12)

    assert layout_waterfall(_steps(5.2), fmt=FMT).ci_label is None

    folded_away = layout_waterfall(
        [Step("a", 5.0), Step("b", 4.0), Step("c", 0.1, interval=(0, 0.2)), Step("d", 0.2)],
        fmt=FMT,
        max_steps=2,
    )
    assert all(bar.interval is None for bar in folded_away.bars)
    assert folded_away.ci_label is None


def test_draws():
    draws = [[1.0, 2.0, 6.0], [0.5, -1.0, 3.0], [-2.0, -1.5, 0.5]]
    layout = layout_waterfall([Step(f"s{i}", samples=d) for i, d in enumerate(draws)], fmt=FMT)
    steps = _of(layout, "step")
    assert [bar.value for bar in steps] == [fmean(d) for d in draws]
    for before, after in pairwise(steps):
        assert after.start == before.end
    assert _of(layout, "total")[0].end == steps[-1].end
    assert layout.ci_label == "90% interval"

    anti = layout_waterfall(
        [Step("a", samples=[1, 2, 3, 4]), Step("b", samples=[4, 3, 2, 1])], fmt=FMT, ci=0.5
    )
    assert _of(anti, "total")[0].interval == (5, 5)
    for bar in _of(anti, "step"):
        low, high = _bounds(bar)
        assert high > low

    skewed = layout_waterfall(
        [Step("a", samples=[0.1, 0.2, 0.3, 0.5, 1, 2, 4, 8, 16, 32])], fmt=FMT, ci=0.8
    )
    assert _bounds(skewed.bars[0])[0] > 0
    assert skewed.bars[0].role == "favorable"

    mixed = layout_waterfall([Step("a", 2.0), Step("b", samples=[1, 2, 3])], fmt=FMT)
    assert mixed.bars[0].interval == (2.0, 2.0)

    observed = layout_waterfall(
        [Step("a", samples=[1, 2, 3]), Step("b", samples=[2, 2, 5])], fmt=FMT, observed_total=9.0
    )
    residual = _of(observed, "residual")[0]
    assert residual.interval is not None
    assert residual.interval[1] > residual.interval[0]
    assert _of(observed, "total")[0].interval == (9.0, 9.0)

    # Per-draw observed totals whose mean gap formats as zero: no residual bar, but the
    # total still carries the observed draws, not the step sums [3, 4, 8].
    per_draw = layout_waterfall(
        [Step("a", samples=[1, 2, 3]), Step("b", samples=[2, 2, 5])],
        fmt=FMT,
        observed_total=[2, 5, 8],
    )
    assert not _of(per_draw, "residual")
    assert _of(per_draw, "total")[0].interval == (2, 8)


def test_tiny_draws():
    one = layout_waterfall([Step("a", samples=[2.0]), Step("b", samples=[-1.0])], fmt=FMT)
    assert all(_bounds(bar)[0] == _bounds(bar)[1] for bar in one.bars)

    values = [3.0, -1.0, 7.0, 2.0, 0.5, 4.0, 9.0, 1.0, 6.0, 5.0]
    wide = layout_waterfall([Step("a", samples=values)], fmt=FMT, ci=0.999)
    assert wide.bars[0].interval == (min(values), max(values))


@pytest.mark.parametrize(
    ("build", "match"),
    [
        pytest.param(lambda: layout_waterfall([], fmt=FMT), "data", id="no-steps"),
        pytest.param(
            lambda: layout_waterfall([Subtotal("x")], fmt=FMT), "data", id="only-subtotal"
        ),
        pytest.param(lambda: Step("a", math.nan), "value", id="nan-value"),
        pytest.param(
            lambda: Step("a", 1.0, interval=(2.0, 1.0)), "interval", id="reversed-interval"
        ),
        pytest.param(
            lambda: Step("a", 1.0, samples=[1.0]), "value or samples", id="value-and-samples"
        ),
        pytest.param(lambda: Step("a"), "value or samples", id="neither"),
        pytest.param(lambda: Step("a", samples=[1.0, math.inf]), "samples", id="nonfinite-draw"),
        pytest.param(
            lambda: Step("a", samples=[1.0], interval=(0.0, 2.0)),
            "interval",
            id="interval-with-samples",
        ),
        pytest.param(
            lambda: layout_waterfall(
                [Step("a", 1.0, interval=(0.0, 2.0)), Step("b", samples=[1.0, 2.0])], fmt=FMT
            ),
            "intervals and samples",
            id="intervals-and-samples",
        ),
        pytest.param(
            lambda: layout_waterfall(
                [Step("a", samples=[1.0, 2.0]), Step("b", samples=[1.0])], fmt=FMT
            ),
            "samples",
            id="unequal-draws",
        ),
        pytest.param(
            lambda: layout_waterfall(
                [Step("a", samples=[1.0, 2.0])], fmt=FMT, total_interval=(0.0, 3.0)
            ),
            "total_interval",
            id="total-interval-with-samples",
        ),
        pytest.param(lambda: layout_waterfall(_steps(1.0), fmt=FMT, ci=0), "^ci ", id="ci-zero"),
        pytest.param(lambda: layout_waterfall(_steps(1.0), fmt=FMT, ci=1), "^ci ", id="ci-one"),
        pytest.param(
            lambda: layout_waterfall(_steps(1.0), fmt=FMT, max_steps=0), "max_steps", id="max-0"
        ),
        pytest.param(
            lambda: layout_waterfall(
                [Step("a", 1.0), Subtotal("s"), Step("b", 1.0)], fmt=FMT, order="magnitude"
            ),
            "order",
            id="magnitude-with-subtotal",
        ),
        pytest.param(
            lambda: layout_waterfall(
                [Step("a", 1.0), Subtotal("s"), Step("b", 1.0)], fmt=FMT, max_steps=1
            ),
            "max_steps",
            id="fold-with-subtotal",
        ),
        pytest.param(
            lambda: layout_waterfall([Step("a", 1.0), Subtotal("s")], fmt=FMT),
            "data",
            id="subtotal-last",
        ),
    ],
)
def test_validation(build, match):
    with pytest.raises(SpecError, match=match):
        build()
