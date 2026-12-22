"""Standalone inline-plot primitives.

The public face of coeftable's SVG layer: render a forest bar, sparkline,
or shared axis as a complete ``<svg>`` string without building a table.
These are the same emitters `CoefTable` uses for its plot columns, so a
standalone plot and a table column are styled identically under one
`Theme`.

Every function returns a complete ``<svg>…</svg>`` element ready for
embedding in HTML. Colors come from `Theme` roles (for example,
`theme.color(coeftable.role_for(...))` or `theme.favorable`); formatters
are any ``Callable[[float], str]``, including `coeftable.Number` and
`coeftable.Percent`. `ResolvedRule` and `ResolvedBand` add reference lines
and shaded intervals via the ``annotations=`` parameters.

`waterfall` renders a waterfall from `Step` (and `Subtotal`, `Level`)
entries. Unlike the other emitters it has no table column: a waterfall
spans many rows, so it ships as this emitter and the
`coeftable.cards.Waterfall` region only. `waterfall_multi` draws several of
them on one axis, coloured by group, and `coeftable.cards.GroupedWaterfall`
is its region.
"""

from coeftable._waterfall_multi_svg import waterfall_multi
from coeftable._waterfall_svg import waterfall
from coeftable.annotations import ResolvedBand, ResolvedRule
from coeftable.svg import (
    Trace,
    forest_axis,
    forest_bar,
    quantile_dotplot,
    quantile_dotplot_axis,
    sparkline_axis,
    sparkline_bar,
    sparkline_multi,
)
from coeftable.tooltips import Tooltip, TooltipField, TooltipValues
from coeftable.waterfall import Level, Step, Subtotal

__all__ = [
    "Level",
    "ResolvedBand",
    "ResolvedRule",
    "Step",
    "Subtotal",
    "Tooltip",
    "TooltipField",
    "TooltipValues",
    "Trace",
    "forest_axis",
    "forest_bar",
    "quantile_dotplot",
    "quantile_dotplot_axis",
    "sparkline_axis",
    "sparkline_bar",
    "sparkline_multi",
    "waterfall",
    "waterfall_multi",
]
