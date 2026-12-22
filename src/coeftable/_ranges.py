"""Rules that fit plot ranges and give each series its place and colour."""

from __future__ import annotations

import math
import statistics
from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from coeftable.theme import Theme

type Autoscale = Literal["tight", "robust"]


def _finite(values: Iterable[float | None]) -> list[float]:
    return [v for v in values if v is not None and math.isfinite(v)]


def _pad_domain(
    values: list[float], ref: float | None, *, symmetric: bool = False
) -> tuple[float, float]:
    """Pad `values` to a domain, forcing inclusion of `ref` unless `ref is None`.

    `ref=None` means there is no reference to anchor the domain to: the
    domain fits `values` alone, with no forced inclusion of any point.
    `symmetric=True` requires a reference to centre on and raises
    `ValueError` when `ref is None`; the later `ref is not None` guard on
    the `symmetric` branch below is runtime-unreachable given that raise,
    but stays for the type checker to narrow `ref` before the arithmetic.
    """
    if symmetric and ref is None:
        raise ValueError("_pad_domain: symmetric=True requires ref to be set, got ref=None")
    if not values:
        low = high = 0.0 if ref is None else ref
    else:
        low, high = min(values), max(values)
    if ref is not None:
        low, high = min(low, ref), max(high, ref)
    if low == high:
        if low - 1.0 < high + 1.0:
            return (low - 1.0, high + 1.0)
        margin = abs(low) * 0.08
    else:
        span = high - low
        margin = span * 0.08 if math.isfinite(span) else high * 0.08 - low * 0.08
    padded_low, padded_high = low - margin, high + margin
    # At float limits, retain the data endpoint rather than padding to infinity.
    low = padded_low if math.isfinite(padded_low) else low
    high = padded_high if math.isfinite(padded_high) else high
    if symmetric and ref is not None:
        half = max(ref - low, high - ref)
        return (ref - half, ref + half)
    return (low, high)


def _robust_inliers(values: list[float]) -> list[float]:
    """Return `values` after IQR/Tukey filtering when quartiles are meaningful."""
    if len(values) < 4:
        return values
    q1, _, q3 = statistics.quantiles(values, n=4, method="inclusive")
    iqr = q3 - q1
    if iqr == 0:
        return values
    fence_low, fence_high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    return [v for v in values if fence_low <= v <= fence_high]


def _robust_domain(values: list[float], ref: float | None) -> tuple[float, float]:
    """Pad an IQR/Tukey-fenced domain to `values`, discounting outliers.

    Falls back to `_pad_domain`'s plain min/max fit entirely -- not a
    partial fence -- when quartiles are not meaningful: fewer than 4
    pooled values, or a zero IQR (e.g. all-identical values).

    A value the fence discounts is not specially protected, even when it
    is a row's own last-plotted point: `sparkline_bar` clips it to the
    resulting domain edge and flags it via `show_clip_indicators`, the
    same mechanism a `ylim=`/`max_ylim=` overflow already uses. That
    is safe because colour resolution (`role_for`, in `Sparkline.cell`)
    always reads a row's true last point directly, never the domain it
    ends up plotted against.
    """
    return _pad_domain(_robust_inliers(values), ref)


def _clamp_domain(
    domain: tuple[float, float], ref: float | None, max_domain: float
) -> tuple[float, float]:
    """Narrow `domain` to fit inside `ref - max_domain, ref + max_domain`; never widens it.

    Requires `ref` inside `domain` -- guaranteed by `_bucket_domain`'s one
    call site, which only ever clamps a `_pad_domain` or `_robust_domain`
    result (both always forced to contain `ref`). Raises `ValueError` when
    `ref is None`: an unanchored domain has no ceiling to clamp to. This
    is a defensive invariant, not a reachable runtime path -- `validate_columns`
    rejects a `Sparkline`'s `max_ylim` combined with `ref=None` earlier and
    more legibly, naming the column. Likewise `max_domain <= 0` cannot
    reach here: `validate_columns` rejects a non-positive `max_ylim`
    before `_bucket_domain` ever calls this function.
    """
    if ref is None:
        raise ValueError("_clamp_domain: max_domain requires ref to be set, got ref=None")
    low, high = domain
    return (max(low, ref - max_domain), min(high, ref + max_domain))


def _bucket_domain(
    values: list[float],
    ref: float | None,
    *,
    override: tuple[float, float] | None,
    max_domain: float | None,
    autoscale: Autoscale = "tight",
    required: Sequence[float] = (),
    symmetric: bool = False,
) -> tuple[float, float]:
    """Resolve one y-domain or x-domain for a table column or a standalone plot.

    `Sparkline.prepare` and `Forest.prepare` call it once per bucket of rows that share a
    scale. `Trend`, `sparkline_bar` and `sparkline_multi` call it through `fit_ranges`
    for their y range, with only `values`, `ref` and `required`.

    `override` wins outright; otherwise a tight fit uses all `values` and
    a robust fit first applies an IQR/Tukey fence. Required annotation
    coordinates are joined to those retained data inputs before one padding
    pass, so a coordinate within the retained data extent leaves the
    automatic fit unchanged. `max_domain`, when set, then narrows the result
    around `ref`. `symmetric=True` mirrors the padded fit around `ref`
    (`Forest`'s option; requires `ref`, enforced by `_pad_domain`).
    """
    if override is not None:
        return override
    fit_values = _robust_inliers(values) if autoscale == "robust" else values
    finite_required = _finite(list(required)) if required else []
    inputs = [*fit_values, *finite_required] if finite_required else fit_values
    domain = _pad_domain(inputs, ref, symmetric=symmetric)
    return _clamp_domain(domain, ref, max_domain) if max_domain is not None else domain


def x_range(xs: Iterable[float | None]) -> tuple[float, float]:
    """Return the extent of the finite positions `xs`, or ``(0.0, 1.0)`` when there are none."""
    finite = _finite(xs)
    return (min(finite), max(finite)) if finite else (0.0, 1.0)


def series_order(keys: Iterable[Any]) -> list[Any]:
    """Return the distinct series values, ascending, with None last."""
    return sorted(dict.fromkeys(keys), key=lambda key: (key is None, key))


def series_color(key: Any, index: int, colors: Mapping[Any, str] | None, theme: Theme) -> str:
    """Return the colour given for series `key`, or the theme's colour for its position."""
    return (colors or {}).get(key, theme.series_color(index))
