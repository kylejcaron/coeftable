# coeftable

Lightweight, report-ready summary tables for estimates with uncertainty. Renders
inline forest plots, builds on great_tables HTML output, and works with pandas,
polars, or pyarrow frames.

![Rendered experiment results table with grouped sections, nested variants, and an inline forest plot](docs/images/example.png)

## Installation

```bash
uv add coeftable
```

## Quick start

The one-line form declares a table with a single estimate column:

```python
import polars as pl
import coeftable as ct

df = pl.DataFrame(
    {
        "metric": ["Revenue", "Latency"],
        "est": [3.4, 0.5],
        "lb": [1.2, -1.0],
        "ub": [5.7, 2.0],
    }
)

ct.CoefTable(df, rows="metric", estimate="est", ci=("lb", "ub"))
```

A `CoefTable` renders itself in marimo, Jupyter, and any other `_repr_html_`-aware viewer —
leave it as the last expression in a cell, no extra call needed. Outside a notebook,
`table.as_raw_html()` is the HTML string entry point. `.gt()` remains the escape hatch to the
underlying [great_tables](https://posit-dev.github.io/great-tables/) object itself:
`table.gt().save("t.png")` for an image, `table.gt().tab_options(...)` to keep styling with
great_tables' own API.

## Data shape

coeftable expects a dataframe where every row is a single comparison. The
resolution logic maps pairs of upper / lower bound columns to each estimate, so
your data should be **wide in triples** — one point-estimate column and (when
applicable) its lower and upper bound columns — rather than in long format with
a `parameter` column.

**Dimensions:**
- `rows` — the label for each row in the table (e.g. a metric name).
- `nest` — an optional secondary label stacked below each row.
- `groups` — an optional column whose values produce section headers. A row
  label may appear under more than one group, in which case it renders once per
  section — so the same set of metrics can be reported per region without
  inventing a `nest` column to tell them apart. Pass
  `collapsible_groups=True` to make those sections collapsible in the rendered
  HTML — a pure CSS toggle (relies on `:has()`, Baseline since late 2023; on an
  older browser without it the toggle no-ops and sections stay expanded), no
  JavaScript, sections start expanded. Applies to `as_raw_html()`/`_repr_html_`;
  `.gt()` is unaffected.
- `split_columns` — an optional column whose values produce repeated column
  groups side by side, useful for comparing methods.

Row and nested labels support safe Markdown, including `{{m s^-1}}` units
notation. Raw HTML in labels is displayed as text; dangerous link targets are
neutralized. Group and split-column labels are literal text. These rules apply
to standalone `as_raw_html()` and the table's initial `.gt()` HTML rendering;
subsequent formatting added through `.gt()` follows Great Tables' own rules.
LaTeX export also escapes group and split-column labels, including numeric and
date-valued groups.
Native `.gt()` spanner styles and footnotes select split headings using their
original string IDs.

**Series columns bend this rule.** A point estimate is one number (plus
bounds), so a triple of scalar columns holds it. A `.sparkline(...)` series
is N points, not one -- most naturally via the companion-frame door, a
separate long frame with one row per point, joined by the table's row/nest/
split keys. Or, when the series is already collapsed onto its row, its
`value` / `ci` columns can instead hold a *list* per row directly. Either
way a row of the table is still one row; the series column just carries
more data per row than an estimate column does. See
[Trend over time](#trend-over-time) for both shapes.

## Experiment table

Build a complete experiment results table with multiple estimates, a forest
plot column, grouped row sections, nested variants, and direction hints:

```python
import polars as pl
import coeftable as ct

experiment = pl.DataFrame(
    {
        "area": ["Core", "Core", "Ops", "Ops"],
        "metric": ["Revenue", "Revenue", "Latency", "Latency"],
        "variant": ["B", "C", "B", "C"],
        "att": [12400.0, -3100.0, 40.0, 120.0],
        "att_lb": [4200.0, -9800.0, -80.0, 45.0],
        "att_ub": [20600.0, 3600.0, 160.0, 195.0],
        "rel": [3.4, -1.2, 0.5, 2.0],
        "rel_lb": [1.2, -4.0, -1.0, 0.8],
        "rel_ub": [5.7, 1.6, 2.0, 3.2],
    }
)

(
    ct.CoefTable(experiment, rows="metric", nest="variant", groups="area")
    .estimate("Lift Amount", "att", ci=("att_lb", "att_ub"), fmt=ct.Number(compact=True))
    .estimate("Lift %", "rel", ci=("rel_lb", "rel_ub"), fmt=ct.Percent(signed=True))
    .forest("Lift Plot", of="Lift %", ref=0.0, symmetric=True)
    .header("Experiment Results", "Example Experiment")
    .with_direction({"Latency": "lower_is_better"})
)
```

## Quantile dotplots

Use `style="dotplot"` to show a supplied uncertainty distribution instead of an
interval. Each dot represents approximately the same share of that distribution;
20 dots means about 5% per dot. This is display resolution, **not sample size**.
Existing `.forest(...)` calls still render intervals.

Supply a list of equal-weight draws for each row. No confidence interval is
required, and a missing point estimate does not hide a valid distribution:

```python
import pandas as pd
import coeftable as ct

results = pd.DataFrame({
    "term": ["Treatment", "Interaction"],
    "effect": [0.3, -0.1],
    "draws": [
        [-0.2, 0.0, 0.1, 0.2, 0.3, 0.3, 0.4, 0.5, 0.7, 1.0],
        [-0.8, -0.4, -0.3, -0.2, -0.1, -0.1, 0.0, 0.1, 0.3, 0.5],
    ],
})

table = (
    ct.CoefTable(results, rows="term")
    .estimate("Effect", "effect")
    .forest("Uncertainty", of="Effect", style="dotplot",
            samples="draws", dot_count=20)
)
html = table.as_raw_html()
```

Samples use deterministic inverse empirical quantiles at probabilities
`(i + 0.5) / N`, without interpolation. Repeated values retain their weight;
discrete outcomes never acquire invented intermediate values. For display,
horizontal positions are rounded into shared bins without crossing the reference;
original values still determine clipping. Dots stack upward from a baseline.
`dot_size` sets their shared diameter in pixels (default 6). Each row grows only
as needed; a point mass does not enlarge unrelated rows. An explicit height that
cannot fit raises `SpecError`. Subpixel diameters retain their radius in SVG;
sizes whose radius underflows to zero raise `SpecError`. Subpixel dots can still
be too small to see at normal zoom, so 6px remains the default.
For very small or large values, a compact formatter such as
`axis_fmt=lambda v: f"{v:.3g}"` keeps the axis readable.

For another quantile convention or an analytical distribution, calculate the
midpoint quantiles yourself. `quantiles="column"` selects a list-valued column
instead of `samples`; every nonempty row must have the same count N and contain
nondecreasing values. An explicit `dot_count` must match N.

The same primitives work outside tables:

```python
from statistics import NormalDist
from coeftable import Number
from coeftable.plots import quantile_dotplot, quantile_dotplot_axis
from coeftable.theme import DEFAULT
from coeftable.cards import Card, QuantileDotplot

quantiles = [NormalDist(0.3, 0.4).inv_cdf((i + 0.5) / 20) for i in range(20)]
plot_svg = quantile_dotplot(
    quantiles=quantiles, domain=(-1, 2), ref=0,
    color=DEFAULT.neutral, theme=DEFAULT,
)
axis_svg = quantile_dotplot_axis(
    domain=(-1, 2), ref=0, dot_count=20, fmt=Number(), theme=DEFAULT,
)
card = Card("Uncertainty", content=[
    QuantileDotplot(quantiles=quantiles, domain=(-1, 2))
])
card_html = card.as_raw_html()
```

Table axes fit all represented quantiles by default. Explicit `ylim` or
`autoscale="robust"` may crop them: directional labels count off-scale dots
using the **original denominator**, never renormalizing or piling them onto
the boundary. These counts approximate omitted mass, not exact model tail
probabilities. Even a full-range dotplot does not show an unbounded
distribution's entire support.
For example, a fixed axis from -1 to 1 might show 15 dots, with 3 below -1 and
2 above 1: all 20 are accounted for, not redistributed into the visible area.
Prefer the full represented range unless comparison on a fixed axis is useful.

`show_axis=False` hides ticks without hiding the explanation;
`show_legend=False` hides the explanation independently. In standalone output,
pair the row SVG with the matching axis/legend SVG. Empty precomputed input
without a known count has no footer. `None`/empty table cells are blank;
nonempty distributions containing null, nonfinite, or nonnumeric entries fail
rather than silently changing weights.

Label what the inputs mean: posterior draws, bootstrap replicates and predictive
outcomes are not interchangeable. Dots default to neutral color, not a
significance verdict; existing explicit color rules/roles remain available.
Coeftable does not fit a distribution from interval endpoints.

For optional value colouring, add `gradient=True` to `.forest(...)`,
`Forest(...)`, or `QuantileDotplot(...)`. For standalone output, pass it to
both `quantile_dotplot(...)` and `quantile_dotplot_axis(...)`. Solid is the default.
The gradient repeats the **original x-value**, not density, probability or
significance. All dots keep equal size and full opacity, including the tails.

A table shares one colour scale across its groups and splits. Use
`color_domain=(-1, 2)` with `gradient=True` to fix that scale across separate
tables, plots or cards; otherwise standalone/card colour limits follow their
plot domain. The gradient overrides dot colour rules/roles, not estimate colours.
`show_legend=False` hides both the mass and colour explanations.

Customize the two opaque hex endpoints with
`dataclasses.replace(DEFAULT, dotplot_palette=("#3366AA", "#AA3377"))`.
Choose endpoints that contrast with your background; MONO uses a gray ramp.

## Comparing methods

Use `split_columns` to compare multiple methods side by side. Each value in the
split column produces its own set of estimate / forest columns:

```python
import polars as pl
import coeftable as ct

methods = pl.DataFrame(
    {
        "metric": ["Revenue", "Revenue", "Latency", "Latency"],
        "method": ["A", "B", "A", "B"],
        "est": [3.4, 3.1, 0.5, 0.6],
        "lb": [1.2, 1.0, -1.0, -0.8],
        "ub": [5.7, 5.2, 2.0, 2.1],
    }
)

(
    ct.CoefTable(
        methods, rows="metric", split_columns="method", estimate="est", ci=("lb", "ub")
    ).header("Cohort Revenue by Method")
)
```

## Repeating metrics across sections

A row label may appear under more than one `groups` value. The same metrics can
therefore be reported per region, each section repeating the full set:

```python
import polars as pl
import coeftable as ct

regions = pl.DataFrame(
    {
        "metric": ["Revenue", "Signups", "Revenue", "Signups"],
        "region": ["US", "US", "EU", "EU"],
        "est": [1.2, 0.4, 2.1, 0.9],
        "lb": [0.8, 0.1, 1.5, 0.5],
        "ub": [1.6, 0.7, 2.7, 1.3],
    }
)

(
    ct.CoefTable(
        regions, rows="metric", groups="region", collapsible_groups=True
    )
    .estimate("Effect", "est", ci=("lb", "ub"))
    .forest("Effect Plot", of="Effect", ref=0.0, symmetric=True)
)
```

## Theming

Four built-in themes are available from `coeftable.theme`:

```python
from coeftable.theme import BLUE, COLORBLIND, DEFAULT, MONO, TEXTUAL

DEFAULT  # Alias for TEXTUAL -- what CoefTable uses if you don't set a theme
TEXTUAL  # Minimal, publication-style: muted colours, light chrome
BLUE  # The original blue-grey palette
COLORBLIND  # Colourblind-safe palette
MONO  # Grayscale for mono journals
```

Apply one with `.with_theme(...)`:

```python
table.with_theme(BLUE)
```

Customise a theme with `dataclasses.replace`:

```python
from dataclasses import replace

my_theme = replace(BLUE, favorable="#0072B2")
```

Colours do not adapt to each other. `surface` is the table background and `band`
fills alternating rows, so darkening only `surface` leaves the light bands and
the dark text in place. For a dark table, set them
together with the colours drawn on top:

```python
dark = replace(
    MONO,
    surface="#1E1E1E",
    band="#2A2A2A",
    text="#F0F0F0",
    muted="#B0B0B0",
    axis="#B0B0B0",
    rule="#4A4A4A",
    favorable="#F0F0F0",
    unfavorable="#F0F0F0",
    inconclusive="#7A7A7A",
    neutral="#B0B0B0",
)
```

Tables with several series or gradient dotplots also need a `series_palette` or
`dotplot_palette` that shows up on the dark background.

Use `with_direction` to mark rows where lower values are favourable (reusing
the `df` frame from [Quick start](#quick-start)):

```python
table = ct.CoefTable(df, rows="metric", estimate="est", ci=("lb", "ub")).with_direction(
    {"Latency": "lower_is_better"}
)
```

## Trend over time

![Rendered experiment results table with a 30-day trend column showing favorable, unfavorable, and inconclusive series with narrowing uncertainty bands](docs/images/trend-example.png)

Add a `.sparkline(...)` column to plot a metric's trajectory next to its
point estimate: an inline SVG line with a shaded credible interval and a
dashed reference line (pass `show_endpoint=True` to also label the last
value). Below, `ref=0.0` draws the reference line that Latency's series
crosses as its credible interval narrows over three weeks of data:

There are two front doors for the series data, the same list-columns vs.
companion-frame choice used elsewhere in coeftable:

**A long companion frame** — the shape most real series data already
arrives in: a SQL export, a dbt model, an experimentation platform's daily
metrics table. Pass `data=` a separate frame with one row per point, and
`value` / `ci` / `x` name *scalar* columns on it. coeftable groups the
companion frame by the table's `rows` (+ `nest`, + `groups`, +
`split_columns`) keys and collapses each group into a series internally.
`groups` participates only when `data` actually carries that column, so a
companion frame keyed on the row alone stays valid. The one case that needs
it is a row label appearing under more than one group: without the group
column in `data` those rows are indistinguishable, so coeftable reports it
rather than serving every section the same merged series.

```python
import datetime as dt
import pandas as pd
import polars as pl
import coeftable as ct

dates = [dt.date(2024, 1, 1), dt.date(2024, 1, 8), dt.date(2024, 1, 15)]

trend = pl.DataFrame(
    {
        "metric": ["Revenue", "Latency"],
        "lift": [3.4, 0.5],
        "lift_lb": [1.2, -1.0],
        "lift_ub": [5.7, 2.0],
    }
)

history = pd.DataFrame(
    {
        "metric": ["Revenue", "Revenue", "Revenue", "Latency", "Latency", "Latency"],
        "date": dates + dates,
        "lift": [1.5, 2.4, 3.4, -1.0, 0.2, 1.5],
        "lift_lb": [0.3, 1.4, 2.6, -2.5, -0.6, 1.0],
        "lift_ub": [2.7, 3.4, 4.2, 0.5, 1.0, 2.0],
    }
)

(
    ct.CoefTable(trend, rows="metric")
    .estimate("Lift %", "lift", ci=("lift_lb", "lift_ub"), fmt=ct.Percent(signed=True))
    .sparkline(
        "Trend",
        value="lift",
        ci=("lift_lb", "lift_ub"),
        x="date",
        data=history,
        ref=0.0,
        axis_fmt=ct.DateAxis(),
    )
)
```

**List columns on the main frame** — if the series is already collapsed
onto its row (e.g. from a prior `.group_by(...).agg(...)`, or a source that
natively stores arrays), `value` / `ci` / `x` can instead name columns
whose cells each hold one list of points per row:

```python
import datetime as dt
import polars as pl
import coeftable as ct

dates = [dt.date(2024, 1, 1), dt.date(2024, 1, 8), dt.date(2024, 1, 15)]

trend = pl.DataFrame(
    {
        "metric": ["Revenue", "Latency"],
        "lift": [3.4, 0.5],
        "lift_lb": [1.2, -1.0],
        "lift_ub": [5.7, 2.0],
        "history": [
            [1.5, 2.4, 3.4],
            [-1.0, 0.2, 1.5],
        ],
        "history_lb": [
            [0.3, 1.4, 2.6],
            [-2.5, -0.6, 1.0],
        ],
        "history_ub": [
            [2.7, 3.4, 4.2],
            [0.5, 1.0, 2.0],
        ],
        "date": [dates, dates],
    }
)

(
    ct.CoefTable(trend, rows="metric")
    .estimate("Lift %", "lift", ci=("lift_lb", "lift_ub"), fmt=ct.Percent(signed=True))
    .sparkline(
        "Trend",
        value="history",
        ci=("history_lb", "history_ub"),
        x="date",
        ref=0.0,
        axis_fmt=ct.DateAxis(),
    )
)
```

Both render the same column. Reach for the companion frame first — it
matches how most series data actually arrives, one row per observation.
Reach for list columns only when the series is already collapsed onto its
row.

Since `x` is always shared table-wide (dates must line up across rows), a
series with fewer points than its neighbours visibly occupies only part of
its cell's width rather than stretching to fill it — this is intentional,
not a bug: `x` position reflects where a point falls in the shared domain,
never the row's own extent.

Want a plain trend line with no uncertainty band — no `ci`, no ribbon?
great_tables' own `.gt().fmt_nanoplot(...)` covers that directly.
`.sparkline(...)` exists specifically for the estimate-with-interval case.

**Shaping the y-axis.** Each row's domain fits tightly to its own data by
default (`scale="row"`, `autoscale="tight"`). Four ways to change that,
shown together against the same noisy series:

```python
import polars as pl
import coeftable as ct

trend = pl.DataFrame(
    {
        "metric": ["Revenue"],
        "lift": [[1.0, 1.05, 0.95, 1.02, 0.98, 300.0]],
    }
)

(
    ct.CoefTable(trend, rows="metric")
    # Default: fits tightly to this row's own min/max. A single outlier
    # like the 300.0 here dominates and flattens the rest of the series.
    .sparkline("Tight (default)", value="lift", ref=1.0)
    # autoscale="robust" fits an IQR/Tukey fence instead of raw min/max,
    # so the outlier doesn't flatten the rest. It still draws -- clipped
    # to the domain edge and flagged with a clip-cap marker, never hidden.
    .sparkline("Robust", value="lift", ref=1.0, autoscale="robust")
    # max_ylim=N narrows whatever domain scale/autoscale would have
    # produced -- clamping to `ref +/- N`, only if the natural domain
    # would have exceeded that ceiling. Composes with autoscale.
    .sparkline("Ceiling", value="lift", ref=1.0, max_ylim=0.5)
    # ylim=(lo, hi) is an absolute override, replacing scale/autoscale/
    # max_ylim entirely.
    .sparkline("Override", value="lift", ref=1.0, ylim=(0.9, 1.1))
)
```

**Displaying the y-axis.** Opt in to quiet in-cell y-axis labels and horizontal
guides when the sparkline needs a visible scale:

```python
(
    ct.CoefTable(trend, rows="metric")
    .sparkline(
        "Trend",
        value="lift",
        ref=0.0,
        show_y_axis=True,
        y_axis_fmt=ct.Percent(decimals=1, signed=True),
    )
)
```

`show_y_axis=False` is the compatibility-preserving default. The selected
treatment is formatted labels plus faint horizontal guides, without a vertical
spine. With `y_axis_fmt=None`, labels use the sparkline's `fmt`. The gutter is
inside `width`, so increase `width` or use a compact formatter for long labels.
Per-row domains remain per-row, but one column-wide gutter preserves shared x
alignment. `show_axis` and `axis_fmt` still control the shared x footer.
`sparkline_bar`, `sparkline_multi`, and `cards.Trend` expose the same opt-in
behavior.

Empty behavior is deliberate: empty table cells remain blank with no orphan
y-axis; standalone renderers suppress labels and guides when no trace is
drawable; `cards.Trend` rejects empty or all-missing data.


**Forest plots take `autoscale` too.** A single extreme interval (say a
+3000% lift among sub-1% metrics) otherwise stretches the shared domain
and flattens every other bar:

```python
lifts = pl.DataFrame(
    {
        "metric": ["Checkout CVR", "Signup Rate", "Retention D7", "AOV", "Rare Event"],
        "rel": [0.03, -0.05, 0.08, 0.02, 30.0],
        "rel_lb": [0.01, -0.09, 0.04, -0.01, 22.0],
        "rel_ub": [0.05, -0.01, 0.12, 0.05, 41.0],
    }
)

(
    ct.CoefTable(lifts, rows="metric")
    .estimate("Lift %", "rel", ci=("rel_lb", "rel_ub"), fmt=ct.Percent(signed=True))
    # "robust" fits an IQR/Tukey fence over the pooled values instead of
    # the raw min/max, so the outlier stops dictating the axis. Composes
    # with symmetric= (fence first, then mirror around ref); ylim= still
    # overrides everything.
    .forest("Lift Plot", of="Lift %", ref=0.0, autoscale="robust")
)
```

A discounted interval is never hidden: bars in a clipping domain plot
against a slightly inset region and the clipped interval continues into
the reserved margin as a gradient fade, reading as "extends beyond the
axis". Buckets with nothing clipped render exactly as before.

**No reference, or a hidden one.** `ref` also drives the dashed line and
colour resolution; two ways to opt out, for data with no meaningful
zero (revenue, durations, absolute counts):

```python
absolute = pl.DataFrame(
    {
        "metric": ["Revenue", "Latency"],
        "value": [[282.3, 300.1, 320.0], [900.0, 910.0, 920.0]],
    }
)

(
    ct.CoefTable(absolute, rows="metric")
    # ref=None: no reference at all. No dashed line, no forced domain
    # inclusion of 0, and every cell colours neutral -- "favorable" has
    # no meaning without something to compare against.
    .sparkline("No reference", value="value", ref=None)
    # ref=0.0, show_ref=False: the reference is real and still drives
    # colour (favorable/unfavorable against 0), it just isn't drawn or
    # forced into the domain. Opt in deliberately: a mark can then claim
    # "above the reference" while the reference sits off-canvas.
    .sparkline("Hidden reference", value="value", ref=0.0, show_ref=False)
)
```

## Standalone plots

The inline SVG plots that power `.forest(...)` and `.sparkline(...)` columns
are available directly from `coeftable.plots` — the same emitters, the same
themes, no table required. Each function returns a complete `<svg>` string
for embedding anywhere HTML goes:

```python
from datetime import date

import coeftable as ct
import polars as pl
from coeftable.plots import forest_bar, sparkline_bar
from coeftable.theme import DEFAULT

# One row per month.
df = pl.DataFrame({
    "month": [date(2026, 1, 1), date(2026, 2, 1), date(2026, 3, 1)],
    "revenue": [1.0, 1.5, 2.0],
    "lo": [0.5, 1.0, 1.6],
    "hi": [1.5, 2.0, 2.4],
})
line = sparkline_bar(data=df, x="month", y="revenue", lower="lo", upper="hi")

bar = forest_bar(
    1.2, 0.4, 2.0,            # estimate, lower, upper
    domain=(-1.0, 3.0),
    ref=0.0,
    color=DEFAULT.favorable,
    theme=DEFAULT,
)
```

`data=` takes a long pandas, polars or pyarrow dataframe. The x column holds
dates or numbers. The x range spans the points; the y range spans the values,
the bounds and `ref`, plus a little padding. Pass `x_domain` or `domain` to set
one yourself.

**Several lines and an axis.** `sparkline_multi` draws one line per value of
the `series` column. `show_axis=True` adds the x-axis under the plot, and a
legend above it when there are two or more lines:

```python
from coeftable.plots import sparkline_multi

# One row per month and arm.
arms = pl.DataFrame({
    "month": [date(2026, 1, 1), date(2026, 2, 1), date(2026, 3, 1)] * 2,
    "arm": ["Control"] * 3 + ["Treatment"] * 3,
    "rate": [3.1, 3.0, 3.2, 3.1, 3.6, 4.1],
})
lines = sparkline_multi(data=arms, x="month", y="rate", series="arm", show_axis=True)
```

Choose the colors with `series_colors={"Control": "#9E9E9E"}`.

`sparkline_bar` takes `show_axis=True` too. In both, `axis_fmt` formats the tick
labels, and `height` sets the height of the plot alone, so the axis and legend
make the `<svg>` taller.

To put one axis under several plots, draw it with `sparkline_axis` and give it
and every plot the same `x_domain`, `width`, `inset`, `show_endpoint` and
`endpoint_width`; if the plots have a y-axis, also give them the same `domain`
and `y_axis_fmt`, and pass those to the axis as `y_axis_domain` and `y_axis_fmt`.

**Lists.** Without a dataframe, pass the points as lists, in the order to draw
them:

```python
line = sparkline_bar([date(2026, 1, 1), date(2026, 2, 1)], [1.0, 1.2])
```

For several lines, pass `sparkline_multi` a list of `Trace` objects.

**Coming from table sparklines.** The same columns have different names here:

| `CoefTable.sparkline` | `sparkline_bar`, `sparkline_multi`, `Trend` |
|---|---|
| `value="revenue"` | `y="revenue"` |
| `ci=("lo", "hi")` | `lower="lo", upper="hi"` |
| `series="arm"` | `series="arm"` (`sparkline_multi` only) |

Naming the bounds draws the ribbons. A table with `series` draws them only with
`show_ribbon=True`.

Tables default to `ref=0`, which draws a line at zero and stretches the y range to
include it. These plots have no reference line unless you pass `ref`.

**How dataframe rows are read.** These rules also apply to the card region
[`Trend`](#metric-cards):

- Rows are sorted by x, so they can come in any order.
- An x that repeats within a line is an error: filter to one series or
  aggregate first. Table sparklines keep repeated points.
- A row without an x or series value is an error. A missing y leaves a gap.
- An infinite value, or a lower bound above its upper bound, is an error.
- Convert months stored as integers, such as `202612`, to dates. They are
  otherwise read as plain numbers, which leaves a jump at each new year.
- Convert a column of pandas periods with `.dt.to_timestamp()`.
- Times with a time zone are placed and labelled in UTC. Mixing times with and
  without a time zone is an error; table sparklines draw them together.

`coeftable.plots` also has `forest_axis`, the shared axis under a column of
forest plots, and `ResolvedRule` and `ResolvedBand`, which add reference lines
and shaded intervals through [`annotations=`](#plot-annotations). Because a
standalone plot and a table column share one `Theme`, a report that mixes both
stays visually consistent. `waterfall` and `waterfall_multi` are covered in the
next section.

## Waterfall plots

A waterfall shows how separate changes add up to a total: each step is a bar
that starts where the previous one ended, and the last bar is the total.
`coeftable.plots.waterfall` returns an `<svg>` string; the card region
`coeftable.cards.Waterfall` takes the same keywords except `theme` and
`width`, which the card supplies, and renders the same plot. Pass a long
pandas, polars or pyarrow dataframe and name its columns:

```python
import coeftable as ct
import polars as pl
from coeftable.cards import Card, Waterfall
from coeftable.plots import waterfall

# One row per step.
drivers = pl.DataFrame({
    "driver": ["Traffic", "Conversion rate", "Avg order value"],
    "contribution": [5.2, 4.1, -1.6],
    "lo": [2.1, 0.8, -3.6],
    "hi": [8.0, 7.5, 0.5],
})
pp = ct.Number(decimals=1, suffix=" pp")
svg = waterfall(drivers, label="driver", value="contribution", interval=("lo", "hi"), fmt=pp)
card = Card("Revenue", content=[
    Waterfall(drivers, label="driver", value="contribution", interval=("lo", "hi"), fmt=pp),
])
html = card.as_raw_html()
```

| Keyword | Names the column of |
|---|---|
| `label` | Step names; always required |
| `value` | Changes, one row per step |
| `interval` | Lower and upper bounds, as a pair, with `value`; optional. A step with both bounds missing gets no whisker |
| `samples` | Draws, one row per step and draw, instead of `value` |
| `draw` | Draw ids, required with `samples`; a tuple such as `("chain", "draw")` if it takes several columns |

Steps are drawn in the order their labels first appear, so sort the rows
first or pass `order="magnitude"`. A polars `group_by` returns rows in no
fixed order unless you add `maintain_order=True`. After a pandas
`groupby(...).agg(...)`, call `.reset_index()` to turn the group labels back
into columns.

To choose the order yourself, sort by a list of drivers:

```python
import pandas as pd

order = ["Avg order value", "Traffic", "Conversion rate"]

# polars
ordered = drivers.sort(pl.col("driver").cast(pl.Enum(order)))

# pandas
df = pd.DataFrame(drivers.to_dict(as_series=False))
df["driver"] = pd.Categorical(df["driver"], order)
ordered = df.sort_values("driver")
```

Both report a driver missing from `order`: polars raises an error naming it;
pandas blanks its label (pandas 3 also warns), and `waterfall` then refuses the
missing label. `.loc[order]` silently drops that driver instead.

For a hand-written chart, pass a list instead, such as
`waterfall([Step("Traffic", 5.2), Step("Conversion rate", 4.1)])`. Import
`Step`, `Subtotal` and `Level` from `coeftable.plots`; they are not in the
top-level `coeftable` namespace.

Each change is entered once; the total is their sum, so the bars always chain
to it. Step values carry an explicit sign. Colours follow the sign and
`direction=` (`"higher_is_better"` by default, `"lower_is_better"` or
`"neutral"`): without an interval or draws, they show which way a step moved,
not whether it is significant. In a list, `Step(..., role="neutral")`
overrides one bar.

A `Waterfall` region reads its dataframe once, when you create it. To copy it
onto another one with `dataclasses.replace(region, data=other, ...)`, name the
columns and any `subtotals` again. If its tooltip has fields, also pass
`tooltip` and `tooltip_values` again (`tooltip_values=()` if you had none);
values given by name were matched to the first steps, so pass those again too.

**Pass unrounded steps and let `fmt` round.** `observed_total=` names the
measured total; when the steps do not add up to it, a residual step
(`residual_label=`, default `"Unexplained"`) covers the gap, so the total bar
shows the measured value. The residual is drawn only when the gap does not
format to zero under `fmt`, so cent-level noise in warehouse data draws
nothing. Steps rounded before they are passed in turn rounding error into a
gap the chart has to show.

**Layout.** `orientation="horizontal"` (the default) draws one row per bar
and keeps long labels readable in a card; `orientation="vertical"` draws one
column per bar and suits wide containers, since labels under narrow columns
are clipped. A vertical chart needs room for each whole value in its column
and refuses a `width` without it; use the horizontal layout in narrow
containers. Passing `start=Level(...)` switches to a level axis: a start
bar, the changes, and an end bar at start plus every change, in place of the
total. That is the only axis allowed to exclude 0, and when it does it draws
a break mark across the axis and the bars drawn from the base (the two level
bars and any subtotals).

```python
import coeftable as ct
from coeftable.plots import Level, Step, Subtotal, waterfall

bridge = waterfall(
    [
        Step("New customers", 84_250.40),
        Step("Churn", -31_480.15),
        Subtotal("Net customers"),
        Step("Price", 22_310.75),
    ],
    observed_total=78_900.00,
    start=Level("Q1 revenue", 1_200_000.00, "Q2 revenue"),
    fmt=ct.Number(decimals=0, prefix="$"),
)
```

Here the steps add up to $75,081 against a measured $78,900, so an
"Unexplained" step of +$3,819 sits before the "Q2 revenue" bar.

A `Subtotal` draws a bar from the base to the running total at its position.
With a dataframe, name the step it follows: `subtotals={"Net customers": "Churn"}`.
`order="magnitude"` sorts steps by descending absolute value.
`max_steps=k` keeps the `k` largest steps and folds the rest into one
"N others" bar after them; nothing folds unless at least two steps would.
When the folded steps have both signs the label shows the split, e.g.
`3 others +2.9 / -0.3`, and the tooltip lists every folded step, so
offsetting drivers do not disappear into a small net. Sorting and folding
move steps across a subtotal, so neither combines with `Subtotal`; the
residual always stays last. `domain=(low, high)` fixes the axis, e.g. to give
several waterfall cards in a `CardGrid` one scale; on a change axis it must
contain 0.

**Uncertainty.** coeftable draws the uncertainty it is given and never
estimates it:

| You pass | Steps | Residual, fold, subtotal | Total (or end bar) |
|---|---|---|---|
| Values only | No whiskers | No whiskers | No whisker |
| `interval=` columns or `Step(..., interval=(lo, hi))`; optional `total_interval=` | Whiskers as given, asymmetric allowed | No whiskers | Only from `total_interval` |
| `samples=` column or `Step(..., samples=draws)` | Bar = mean of the draws; whisker = `ci` quantile range | Per-draw sums, then quantiles | Per-draw totals, then quantiles |

Intervals and samples do not mix in one chart, and `total_interval` belongs
to the interval path. A step with an interval or draws is coloured by whether
that range includes 0, as in forest plots; one that does is muted and its
value gets a ` · ns` suffix when it fits; the tooltip always shows it. A
footnote names the interval: `ci_label` defaults to `"90% interval"` for
draws (from `ci=0.9`) and to `"interval"` for supplied intervals, whose level
coeftable cannot know.

```python
import coeftable as ct
import polars as pl
from coeftable.plots import waterfall

# One row per step and draw.
draws = pl.DataFrame({
    "driver": ["Traffic"] * 4 + ["Conversion rate"] * 4 + ["Avg order value"] * 4,
    "draw": [0, 1, 2, 3] * 3,
    "contribution": [4.8, 5.5, 5.1, 6.0, 4.4, 3.6, 4.0, 4.9, -1.9, -1.2, -1.7, -1.4],
})
svg = waterfall(
    draws,
    label="driver",
    samples="contribution",
    draw="draw",
    ci=0.8,
    fmt=ct.Number(decimals=1, suffix=" pp"),
)
```

**Draws must be joint.** A draw must come from the same posterior draw or
bootstrap replicate in every step. With a dataframe, coeftable matches rows
by draw id and refuses a missing or repeated id; with lists it can check only
that every step has the same number of draws. Neither shows that equal ids or
positions mean the same joint draw, and independently sampled draws give a
plausible-looking but wrong total interval. If you have draws of the metrics'
levels rather than of the contributions, use
[`DriverWaterfall`](#from-a-driver-tree-experimental), which computes the
contributions. The total's interval comes from per-draw totals rather than from
combining step intervals, because steps are usually correlated. Bars are means rather than medians because medians do not
add up, so median bars would not chain to the total.

**Narrower scope.** There is no `CoefTable` waterfall column: each bar starts
where the previous one ended, so a waterfall's rows depend on each other,
which conflicts with sorting, `groups`, `nest` and `split_columns`. To put a
waterfall in a table cell, place a card holding a `Waterfall` region with
`.card(...)`. Waterfalls also take no `annotations=` yet; the zero line is
built in. Tooltips are covered under [Inspect plot values](#inspect-plot-values).

### From a driver tree (experimental)

`coeftable.graph.DriverWaterfall` draws one breakout of a
[driver tree](#driver-tree-reports-experimental) as a waterfall card. It takes
`DriverTree`'s `series`, `titles`, `fmt`, `x`, `metric` and `value`, plus one
parent and one `Breakout`, and bridges the first period to the last, so two periods are
enough (filter the rows to bridge another pair):

```python
import coeftable as ct
import polars as pl
from coeftable.graph import DriverWaterfall
from coeftable.graph.breakout import Breakout

# One row per period and metric.
levels = pl.DataFrame(
    [
        ("2026-Q1", "revenue", 120_000.0),
        ("2026-Q1", "sessions", 50_000.0),
        ("2026-Q1", "conversion", 0.030),
        ("2026-Q1", "aov", 80.0),
        ("2026-Q2", "revenue", 127_348.0),
        ("2026-Q2", "sessions", 52_000.0),
        ("2026-Q2", "conversion", 0.031),
        ("2026-Q2", "aov", 79.0),
    ],
    schema=["quarter", "metric", "level"],
    orient="row",
)
titles = {
    "revenue": "Revenue",
    "sessions": "Sessions",
    "conversion": "Conversion rate",
    "aov": "Avg order value",
}
funnel = Breakout(key="funnel", label="by funnel", children=("sessions", "conversion", "aov"))

card = DriverWaterfall(
    levels,
    titles,
    "revenue",
    funnel,
    ct.Number(decimals=1, suffix=" pp"),
    x="quarter",
    metric="metric",
    value="level",
    level_fmt=ct.Number(decimals=0),
)
html = card.as_raw_html()
```

[Levels from a dataframe](#levels-from-a-dataframe) explains the columns, how
periods are ordered, and how to pass plain numbers instead.

The card is titled with the parent, subtitled
`120,000 → 127,348 · 2026-Q1 → 2026-Q2`, and shows the parent's percent change
(omitted when its first level is not positive), the operator badge, and the
waterfall: Sessions +4.0 pp, Conversion rate +3.4 pp, Avg order value -1.3 pp,
total +6.1 pp. As with `DriverTree`, `op` may be omitted and is inferred from
the series.

`units="percent"` (the default) gives each step in percentage points of the
parent's change, the tree's wire contribution. `units="absolute"` gives it in
the parent's own units (points × the parent's first level ÷ 100), and
`units="level"` draws those absolute steps on a level axis from the first
level to an end bar at the first level plus the total, with bars labelled by
`period_label`. Without `samples`, the end bar is the last level (to within
`fmt`'s rounding) except for a `×` breakout within tolerance (below). `fmt`
formats the steps either way, so
choose one that matches `units`. `subtotals={"Funnel": "conversion"}` adds a
subtotal after a child; `orientation`, `order`, `max_steps`, `ci`, `domain`
and `tooltip` work as for `waterfall`.

**Same numbers as the tree.** Without `intervals` or `samples`, the step
values, their colours and the `×` gap badge equal `DriverTree`'s wire
contributions, node colours and badge for the same breakout. The colours follow
a rule of thumb, not a statistical test; [Driver-tree
reports](#driver-tree-reports-experimental) says what they do and do not mean.
(With only two
observations, which `DriverTree` does not accept, a step is coloured by its
child's own change.) Both add an "Unattributed" part to a `+` breakout whenever
the children's contributions miss the parent's change by an amount that does
not format to zero under `fmt`. So the waterfall's total bar equals the observed
change to within `fmt`'s rounding (a gap that formats to zero draws no
residual, and the bar is the plain sum of the steps). One difference: the tree
also adds the card when the children miss the parent's level by more than 0.5%,
averaged over the periods or at either endpoint, whichever is larger, even if
the change adds up. A `×` breakout never
gets a residual step. Past that 0.5% tolerance it gets the gap badge, as in
the tree, and the total bar equals the observed change. Within the tolerance
the total bar is the change the children imply, and each endpoint may miss
the parent by up to 0.5%, so the headline percent can differ from the total
bar by up to about 1% of the parent's end-to-start ratio: about 1 pp for
small changes, more for large ones (a parent that triples can be about 3 pp
off).

`intervals={"sessions": (2.1, 5.8)}` adds whiskers per child, in `units`; a
child with an interval is coloured by it, and one without keeps the tree's
colour. It is always a mapping; from a pandas or polars dataframe with one row
per child, build it with `dict(zip(df["metric"], zip(df["lo"], df["hi"])))`.
For pyarrow, add `.to_pylist()` to each column.

`samples=` takes [joint draws](#waterfall-plots) of the first and last level
of the parent and every child. With a dataframe, pass a second one with the
same period, metric and value column names and one row per period, metric and
draw, and name its draw ids: `samples=level_draws, draw="draw"`. Every metric
needs the same ids in both periods; other periods are ignored. With a mapping,
pass `(start draws, end draws)` per node id. Each draw runs the tree's
arithmetic (whether a `×` identity holds is decided once, from `series`);
bars are means and whiskers are quantiles, coloured as the draws imply, so
they can differ from the tree's wire colours. With `units="level"` the start
bar is the parent's observed first level from `series`, and the end bar is
that level plus the mean total across draws.

Use `DriverTree` to explore: alternative breakouts behind a switcher, nested
levels, per-card trends and the noise and trade-off checks. Use
`DriverWaterfall` to present one breakout as a single bridge, such as Q1 to
Q2. Without `samples`, its total bar equals the observed change, to within
`fmt`'s rounding, for `+` breakouts and for `×` breakouts past the tolerance.
To compare several pairs of periods, use `DriverWaterfallGroup`, below.

### Grouped waterfalls

`waterfall_multi` draws several waterfalls on one axis, such as one per period.
Pass a dataframe with one row per group and step, and name the group column in
`series`. In a card, use the region `GroupedWaterfall`:

```python
import coeftable as ct
import polars as pl
from coeftable.cards import Card, GroupedWaterfall
from coeftable.plots import waterfall_multi

# One row per period and driver.
changes = pl.DataFrame({
    "period": ["Q1 → Q2"] * 3 + ["Q2 → Q3"] * 3,
    "driver": ["Traffic", "Conversion rate", "Avg order value"] * 2,
    "change": [5.2, 4.1, -1.6, 2.4, -0.9, 1.8],
})
pp = ct.Number(decimals=1, suffix=" pp")
svg = waterfall_multi(changes, label="driver", value="change", series="period", fmt=pp)
card = Card("Revenue", content=[
    GroupedWaterfall(changes, label="driver", value="change", series="period", fmt=pp),
])
html = card.as_raw_html()
```

Groups follow the order of the rows, so sort by period first if they are not in
order. Steps follow the first group's order.

Colour shows the group, so the good and bad colours of a single waterfall do not
apply. A small arrow on each step's bar shows its direction; a bar too short for
one still has its signed value. Set colours with `series_colors`, such as
`series_colors={"Q1 → Q2": "#9E9E9E", "Q2 → Q3": "#4C72B0"}`.

**Every group needs the same steps.** A missing row is an error rather than a
guess, because it can mean no change or missing data. If it means no change, add
the row with a 0:

```python
import pandas as pd

partial = changes.head(5)  # Q2 → Q3 has no "Avg order value" row

# polars
periods = partial.select(pl.col("period").unique(maintain_order=True))
steps = partial.select(pl.col("driver").unique(maintain_order=True))
missing = periods.join(steps, how="cross").join(
    partial, on=["period", "driver"], how="anti", maintain_order="left"
)
filled = pl.concat([partial, missing.with_columns(change=0.0)], how="diagonal_relaxed")

# pandas
df = pd.DataFrame(partial.to_dict(as_series=False))
pairs = pd.MultiIndex.from_product(
    [df["period"].unique(), df["driver"].unique()], names=["period", "driver"]
)
filled = df.set_index(["period", "driver"]).reindex(pairs, fill_value=0).reset_index()

svg = waterfall_multi(filled, label="driver", value="change", series="period", fmt=pp)
```

Both keep the order of the groups and steps. A row that is present but has no
value stays empty, and is still an error.

`order="magnitude"` and `max_steps` rank a step by its largest absolute change
in any group, so every group shows the same steps in the same order.
`observed_total` takes a mapping of group to measured total. The other keywords
work as for `waterfall`, but there is no `start`, `total_interval`, `direction`
or `tooltip_values`.

**From levels (experimental).** `coeftable.graph.DriverWaterfallGroup` works out
the changes for each pair of periods, as `DriverWaterfall` does for one. This
example uses `titles` and `funnel` from the
[section above](#from-a-driver-tree-experimental):

```python
from coeftable.graph import DriverWaterfallGroup

# `unpivot` turns one column per metric into one row per quarter and metric.
levels = pl.DataFrame({
    "quarter": ["Q1", "Q2", "Q3"],
    "revenue": [120_000.0, 127_348.0, 133_407.0],
    "sessions": [50_000.0, 52_000.0, 54_000.0],
    "conversion": [0.0300, 0.0310, 0.0305],
    "aov": [80.0, 79.0, 81.0],
}).unpivot(index="quarter", variable_name="metric", value_name="level")

card = DriverWaterfallGroup(
    levels,
    titles,
    "revenue",
    funnel,
    pp,
    x="quarter",
    metric="metric",
    value="level",
    periods=[("Q1", "Q2"), ("Q2", "Q3")],
    level_fmt=ct.Number(decimals=0),
)
html = card.as_raw_html()
```

The lines above the plot give each pair's colour, levels and percent change. In
`series_colors`, name a pair as in `periods`: `{("Q1", "Q2"): "#9E9E9E"}`.

`DriverWaterfallGroup` takes no intervals, draws, extra tooltip values or level
axis (`units="level"`). For those, draw a separate `DriverWaterfall` card for
each pair.

## Inspect plot values

Pass `tooltip=ct.Tooltip()` to opt a plot into value inspection, then activate
the composed HTML with `ct.interactive_html`. Existing renderers remain passive:
`as_raw_html()`, `_repr_html_()`, `.gt()`, and standalone SVG strings do not
execute scripts themselves.
Inspection supports interval forest plots, sparklines and waterfalls
(`waterfall`, `waterfall_multi`, the card regions `Waterfall` and
`GroupedWaterfall`, `DriverWaterfall` and `DriverWaterfallGroup`). Quantile
dotplots remain static across tables, standalone SVGs, and cards; a dotplot Forest
rejects `tooltip` instead of silently ignoring it.

```python
from datetime import date
from pathlib import Path

import coeftable as ct
import polars as pl
from coeftable.cards import Card, Trend
from coeftable.plots import sparkline_bar

history = pl.DataFrame({
    "metric": ["Revenue"] * 5,
    "day": [date(2026, 1, day) for day in range(5, 10)],
    "estimate": [1.0, 1.4, None, 2.1, 2.6],
    "n": [10, 20, 30, 40, 50],
})
tooltip = ct.Tooltip(
    fields=[ct.TooltipField("n", label="Sample size")],
    value_label="Revenue", x_label="Day",
)
table = ct.CoefTable(pl.DataFrame({"metric": ["Revenue"]}), rows="metric").sparkline(
    "Trend", value="estimate", x="day", data=history, tooltip=tooltip,
)
line = sparkline_bar(data=history, x="day", y="estimate", tooltip=tooltip)
card = Card("Revenue", content=[
    Trend(data=history, x="day", y="estimate", tooltip=tooltip),
])
fragment = table.as_raw_html() + line + card.as_raw_html()
document = ct.interactive_html(fragment, full_document=True)
Path("inspection.html").write_text(document, encoding="utf-8")
```

Primary values are bold; the x coordinate is context, not the headline.
`Tooltip(value_label="Sales", x_label="Date")` names both values explicitly.
Labels default to `Value` and `x`; forest inspection uses only `value_label`.

`TooltipField` names an extra column to show. Where it looks depends on the plot:

| Plot | Column |
|---|---|
| Table forest plot | Scalar column of the main dataframe |
| Table sparkline | List column of the main dataframe or, with `data=`, scalar column of that dataframe |
| `sparkline_bar`, `sparkline_multi`, `Trend`, `waterfall`, `Waterfall`, `waterfall_multi`, `GroupedWaterfall` | Column of the dataframe the plot is drawn from |

Each value stays with its row when rows are sorted. Extras never affect plot
domains or make an otherwise blank table cell drawable.

Plots given plain values instead of a dataframe reject `Tooltip.fields`, and
`DriverWaterfall` and `DriverWaterfallGroup` always do. Pass `tooltip_values`
beside `tooltip` instead (grouped waterfalls do not take it), such as
`tooltip_values=[ct.TooltipValues("Sample size", [10, 20, 30])]`:

- `sparkline_bar` and `Trend` need one value per point, in the order of the points.
- `sparkline_multi` takes one list of `TooltipValues` per trace, in the order of
  the traces. Use an empty list for a trace without extras.
- `forest_bar` and the card `Interval` need exactly one value per field.

`tooltip_values` without a `tooltip` raises `SpecError`. So does
`tooltip_values` beside the dataframe of a sparkline or `Trend`: name its
columns in `Tooltip(fields=...)`.

**Waterfalls.** With a dataframe that has one row per step (or per group and
step), name extra columns in `Tooltip(fields=...)`, as below. For a single
waterfall from a list or `samples=`, pass `tooltip_values` with one value per
step, in input order, or a mapping of step label to value. Subtotal, residual
and total bars take no extras. Each value
stays with its step through `order="magnitude"`. A folded step's extras are not
shown: the fold bar lists its members with their values instead. Change bars
also show their share of the total change (omitted when the total change
formats to zero) and the running total they reach.
`DriverWaterfall` takes `tooltip_values` even when its levels come from a
dataframe. For values in a dataframe with one row per child, pass a mapping of
child id to value, so row order does not matter:
`ct.TooltipValues("Owner", dict(zip(info["metric"], info["owner"])))`. It must
have every child of the breakout and no other id. A sequence is matched by
position, in the breakout's order. The card lists each child's own percent
change first, and labels the primary value "Contribution" unless `value_label`
is set.

```python
import coeftable as ct
import polars as pl
from coeftable.cards import Card, Waterfall

drivers = pl.DataFrame({
    "driver": ["Traffic", "Conversion rate", "Avg order value"],
    "contribution": [5.2, 4.1, -1.6],
    "own_change": [8.1, 3.9, -1.4],
})
own_change = ct.TooltipField(
    "own_change", label="Own change", fmt=ct.Percent(decimals=1, signed=True)
)
card = Card("Revenue", content=[
    Waterfall(
        drivers,
        label="driver",
        value="contribution",
        fmt=ct.Number(decimals=1, suffix=" pp"),
        tooltip=ct.Tooltip(fields=[own_change], value_label="Contribution"),
    ),
])
document = ct.interactive_html(card.as_raw_html(), full_document=True)
```

**Selection and formatting.** Move anywhere horizontally inside the plot's
data area, or drag, to select the nearest observed x. Midpoint ties choose
the smaller x. Missing y displays “Missing”; an arm without that exact x
displays “No observation”. Duplicate observations at one x remain separate.
No interpolation or substitution from another date. Off-scale values keep
their actual values and an above/below indication (left/right for forest plots
and horizontal waterfalls).
Forest plots expose their one interval anywhere in the data area.
Waterfalls select the nearest bar instead: a horizontal waterfall selects
along y (move up and down its rows), a vertical one along x. Left/Right still
step bar by bar, in drawing order. On a grouped waterfall, selecting a step lists
every group.

`Tooltip(fmt=..., x_fmt=...)` overrides observation value/interval and x
formatters independently. Otherwise the primary plot/region formatter is used
for values (`Number()` for direct `forest_bar`). Numeric x defaults to
`Number()`. Dates show in full, as `YYYY-MM-DD HH:MM:SS` in UTC, not as
contextual axis ticks such as “14”. For `sparkline_bar` and `sparkline_multi`,
pass dates, or an `x_fmt` if x holds seconds since 1970. `Trend` also takes such
seconds with `temporal=True`. Each extra field has its own `fmt`;
null/NaN extras display “—” without invoking it. Formatters must return strings.

**Input.** Focus an enabled plot, then use Left/Right, Home/End, or Escape.
There is one tab stop per plot, not per point. Touch/pen release leaves the
inspector available to read until dismissal or another selection; cancellation
clears it and vertical page scrolling remains available. Long inspectors wrap
and scroll within the viewport: PageUp/PageDown work while the plot is focused;
Tab can enter the scroll region. Escape or an outside tap dismisses.

| Delivery path | Behavior |
|---|---|
| Saved full document | Interactive offline when scripts are permitted; no kernel/server/CDN needed. |
| Parser-inserted fragment | `interactive_html(fragment)` activates within its own wrapper. |
| Dynamic `innerHTML` insertion | Scripts are inert. Load the packaged `coeftable/_tooltip_runtime.js` yourself and call `window.coeftableTooltips.mount(root)`; the returned function disposes the mount. Repeated mounts of the same root are idempotent. |
| Live marimo | `mo.iframe(ct.interactive_html(fragment, full_document=True), height="500px")`; `mo.Html` is a passive path. |
| SVG as an image, PNG/PDF, scripts blocked/disabled | Existing static appearance, without inspection. |

Compose table, standalone and card HTML first, then activate once.
`interactive_html` accepts **trusted fragments only**, not complete
`html`/`head`/`body` documents, and is not an HTML sanitizer. If using
`table.gt().as_raw_html(...)`, request a fragment rather than a document.
Restrictive CSP policies may block the inline bootstrap/styles; asset/nonces
integration, automatic notebook activation, Python callbacks and untested
notebook/export hosts are not promised.

**Data disclosure:** all configured observation values and extra fields are
embedded in browser-readable output, including missing/off-scale observations.
Plain-text escaping prevents formatter output from becoming markup; it does
not make sensitive data private. Include only fields intended for recipients.


## Metric cards

`coeftable.cards` composes the standalone plots into measured, foldable
metric cards — the same formatters, themes, and SVG primitives as the
tables. Metric cards are provided under the stable `coeftable.cards`
namespace rather than the top-level `coeftable` namespace.

```python
from datetime import date

import coeftable as ct
import polars as pl
from coeftable.cards import Card, CardGrid, Diagnostics, Event, Events, Metric, Trend

# One row per week.
weekly = pl.DataFrame({
    "week": [date(2026, 1, 5), date(2026, 1, 12), date(2026, 1, 19), date(2026, 1, 26)],
    "lift": [0.6, 1.8, 2.7, 3.4],
    "lo": [-2.4, -0.9, 0.3, 1.2],
    "hi": [3.6, 4.5, 5.1, 5.7],
})
events = Events([Event("launch", "#4C72B0", at=date(2026, 1, 15))])
revenue = Card(
    "Revenue",
    subtitle="weekly lift vs control",
    content=[
        Metric(3.4, ct.Percent(signed=True), ci=(1.2, 5.7), ref=0.0),
        Trend(
            data=weekly, x="week", y="lift", lower="lo", upper="hi",
            ref=0.0, annotations=events.rules(),
        ),
        Diagnostics("diagnostics", [("n", 412), ("sigma", 0.8)]),
        events,
    ],
)
grid = CardGrid([revenue, revenue.with_theme(ct.theme.BLUE)])
```

A `Trend` draws one line and its own x-axis. If the dataframe holds several
series, filter it to one first. Rows are read as described in
[Standalone plots](#standalone-plots), and lists work here too.

A `Card` (or `CardGrid`) left as the last notebook expression renders
itself; `as_raw_html()` is the string entry point. Cards are fixed-width
with exact measured heights and fold via a native `<details>` header (the
headline value stays visible as a chip when it fits beside the header,
and is omitted otherwise). A standalone card collapses to
its header; inside a `CardGrid` each card's expanded footprint stays
reserved, so folding never reflows neighbors.

### Cards in table cells

Use `.card(...)` to place prebuilt `Card` objects beside ordinary estimate and
plot columns. A mapping uses explicit source columns as its identity; missing
keys render blank. Cards keep their own theme and native fold behavior, so
folding a Card naturally changes its table row height.

```python
import polars as pl

import coeftable as ct
from coeftable.cards import Card, Metric

results = pl.DataFrame(
    {
        "metric": ["Revenue", "Latency"],
        "lift": [3.4, -1.2],
        "low": [1.2, -4.0],
        "high": [5.7, 1.6],
    }
)
cards = {
    "Revenue": Card(
        "Revenue",
        content=(Metric(3.4, ct.Percent(signed=True), ci=(1.2, 5.7), ref=0.0),),
    ),
    "Latency": Card(
        "Latency",
        content=(Metric(-1.2, ct.Percent(signed=True), ci=(-4.0, 1.6), ref=0.0),),
    ),
}
summary = (
    ct.CoefTable(results, rows="metric")
    .estimate("Lift", "lift", ci=("low", "high"), fmt=ct.Percent(signed=True))
    .card("Summary", cards=cards, by="metric")
)
summary
```

A positional sequence may be passed as `cards=[...]` when source-row order is
the intended identity. For derived Cards, `factory=row_to_card` receives one
immutable mapping of source-column values per row and executes once per source
row during each table resolution. Every form accepts `None` for a blank cell.

## Metric panels

`coeftable.cards` panels put named side-by-side panes in one bordered shell
with a shared header and footer: the compositional step above cards. Metric
panels are provided under the stable `coeftable.cards` namespace rather than
the top-level `coeftable` namespace.

```python
import coeftable as ct
from coeftable.cards import Metric, Pane, Panel, Row, TextBlock

summary = Pane(
    "Summary",
    content=(
        TextBlock("Weekly revenue", variant="subtitle"),
        Metric(3.4, ct.Percent(signed=True), ci=(1.2, 5.7), ref=0.0),
    ),
    width=220,
)
segments = Pane(
    "Segments",
    content=(
        Row(
            (
                (TextBlock("Enterprise"), 85),
                (Metric(8.1, ct.Percent(signed=True)), 105),
            )
        ),
    ),
    width=200,
)
header = Row(
    (
        (TextBlock("Revenue", variant="title"), 320),
        (Metric(3.4, ct.Percent(signed=True)), 120),
    ),
    gap=16,
)
panel = Panel((summary, segments), header=(header,))
html = panel.as_raw_html()
```

Panes declare usable content widths; cell widths are author inputs; the panel
derives its own footprint with exact measurement, not responsive guessing.

A `Panel` left as the last notebook expression renders itself via
`_repr_html_`; `with_theme()` returns the same composition under another
theme.

## Metric trees (experimental)

`coeftable.graph` turns metric cards wired into a driver DAG into a metric
tree: the graph layer adds slotted layout, vertical wires, and zero-JS
fold/downstream-hide behavior. The API is experimental and may change; it is
deliberately not exported from the top-level `coeftable` namespace yet.

```python
import coeftable as ct
from coeftable.cards import Card
from coeftable.graph import MetricTree

tree = MetricTree(
    nodes=(
        ("revenue", Card("Revenue")),
        ("price", Card("Price")),
        ("volume", Card("Volume")),
        ("retention", Card("Retention")),
    ),
    edges=(
        ("revenue", "price", 1.2),
        ("revenue", "volume", 2.1),
        ("volume", "retention", -0.6),
    ),
    fmt=ct.Number(suffix=' pp', decimals=1, signed=True, thousands=False),
    dom_prefix='drivers',
)
html = tree.as_raw_html()
```

Use a distinct `dom_prefix` for each tree when rendering multiple graphs in one
document, so their generated control, card, and wire ids remain disjoint.

Each card retains its native `<details>` fold control. The nub under a parent
hides a node only when every root path to it is blocked: collapsing one parent
of a shared child leaves that child visible via the other path, all with pure
CSS and no JavaScript.

A `MetricTree` left as the last notebook expression renders itself via
`_repr_html_`; `with_theme()` follows the same conventions as cards.

## Causal graphs (experimental)

`coeftable.graph.CausalGraph` is a thin builder over the same `Graph` kernel
as `MetricTree`: it takes cards the caller has already prepared, wires them
into a DAG, and derives a deterministic layered layout instead of a
caller-specified `Slotted` one. Every node that is a wire source is
collapsible. The API is experimental and may change; it is deliberately not
exported from the top-level `coeftable` namespace yet.

```python
from coeftable.cards import Card
from coeftable.graph import CausalGraph, Wire

causal = CausalGraph(
    nodes=(
        ("treatment", Card("Treatment")),
        ("mediator", Card("Mediator")),
        ("outcome", Card("Outcome")),
    ),
    wires=(
        Wire("t-m", "treatment", "mediator"),
        Wire("m-y", "mediator", "outcome"),
        Wire("t-y", "treatment", "outcome"),
    ),
    dom_prefix="causal-example",
)
causal
```

`CausalGraph` does not build cards itself; the caller prepares each `Card`
before wiring it in. Layout is deterministic: nodes are placed by longest
path from any root, so `treatment`, `mediator`, and `outcome` land on their
own layers and the direct `treatment -> outcome` wire spans two layers
alongside the mediated path. Like `MetricTree`, the graph API remains
experimental.

## Driver-tree reports (experimental)

`coeftable.graph.DriverTree` assembles a whole report over the metric-tree
layer: give it level series and a decomposition per parent, and it builds the
cards, wires, and layout itself, plus three opt-in honesty checks a hand-built
`MetricTree` graph would otherwise have to redo per node. `DriverWaterfall`
draws one of the same decompositions as a waterfall card, and
`DriverWaterfallGroup` compares it between pairs of periods; see
[From a driver tree](#from-a-driver-tree-experimental) and
[Grouped waterfalls](#grouped-waterfalls). The API is
experimental and may change; it is deliberately not exported from the
top-level `coeftable` namespace yet.

```python
from datetime import date

import coeftable as ct
import polars as pl
from coeftable.graph import DriverTree
from coeftable.graph.breakout import Breakout
from coeftable.graph.timeline import TimelineEvent

# `unpivot` turns one column per metric into one row per week and metric.
levels = pl.DataFrame({
    "week": [date(2026, 3, 2), date(2026, 3, 9), date(2026, 3, 16), date(2026, 3, 23)],
    "revenue": [120_000.0, 122_348.0, 124_890.0, 127_348.0],
    "sessions": [50_000.0, 50_600.0, 51_300.0, 52_000.0],
    "conversion": [0.0300, 0.0303, 0.0307, 0.0310],
    "aov": [80.0, 79.8, 79.3, 79.0],
    "us": [72_000.0, 73_400.0, 74_900.0, 76_400.0],
    "eu": [30_000.0, 30_500.0, 31_200.0, 31_900.0],
    "apac": [18_000.0, 18_448.0, 18_790.0, 19_048.0],
}).unpivot(index="week", variable_name="metric", value_name="level")
titles = {
    "revenue": "Revenue",
    "sessions": "Sessions",
    "conversion": "Conversion rate",
    "aov": "Avg order value",
    "us": "US",
    "eu": "EU",
    "apac": "APAC",
}
breakouts = {
    "revenue": (
        Breakout(
            key="drivers", label="by drivers", op="x", children=("sessions", "conversion", "aov")
        ),
        Breakout(key="region", label="by region", op="+", children=("us", "eu", "apac")),
    )
}
# `at` is a position counted from zero, so 1 is the second week.
events = (TimelineEvent(at=1, label="Launch", color="#4C72B0", affects=("revenue", "sessions")),)

report = DriverTree(
    levels,
    titles,
    breakouts,
    ct.Percent(decimals=1),
    x="week",
    metric="metric",
    value="level",
    events=events,
    level_fmt={
        "revenue": ct.Number(decimals=0, prefix="$"),
        "sessions": ct.Number(decimals=0),
        "conversion": ct.Percent(decimals=1, signed=False, scale=100.0),  # 0.031 is 3.1%
        "aov": ct.Number(decimals=2, prefix="$"),
    },
)
html = report.as_raw_html()
```

`level_fmt` formats each card's latest level, in the large number and at the
end of the sparkline. Pass one format for every card, or a mapping of node id
to format as above. Without one, a node like `us` gets a plain number with one
decimal, or with three significant digits when all its levels are below 1, so
0.031 reads `0.0310`. `DriverWaterfall` and `DriverWaterfallGroup` take the same
mapping and use their parent's format.

Every node id in `series` and `titles` is derived from `breakouts`: each key
is a parent, and each `Breakout` names one decomposition of it (an `op="x"`
product or an `op="+"` sum) plus the child node ids it contributes. A parent
with two or more breakouts (like `revenue` above) renders a native
`<select>` that swaps its children's whole subtree in place — no JavaScript,
because the alternatives share one slotted position and pure CSS shows
exactly one of them at a time.

**Two different percentages appear, and they are not the same number.** Under
each card's title sits that card's *own* change across the window. On each
wire sits that child's *contribution* to its parent's change — a
size-weighted delta for an additive slice, a log share for a factorization —
and those contributions sum to the parent's own change. The two diverge
whenever a child is small relative to its parent: a region that grew 90% on
its own may have moved the total by only 6 points. The card's number answers
"did this grow?", the wire's answers "how much of the parent's move came from
here?". A card whose first level is zero or negative shows no own-change,
since a percentage from that base misleads rather than informs.

`op` is optional. Omit it and the operator is derived from the series: a
genuine sum reconciles under `+` and is off by orders of magnitude under `x`,
so the numbers already say which was meant. Supplying it asserts that intent
and is still checked. If neither reading explains the parent, the build
refuses and names the breakout rather than adopting one and blaming your
arithmetic for the gap.

A child may subtract from its parent. Growth accounting —
`DAU = retained + new + resurrected − churned`, where churn is negative —
decomposes correctly. The bands described below work in log space and so
need positive levels; a child that reaches zero or below simply gets no ribbon
on its sparkline and claims no direction, exactly as an injected residual does,
rather than refusing the whole tree.

Each decomposition is checked against its own arithmetic. A `+` breakout gets
an injected `"Unattributed"` residual card when its children's contributions
miss the parent's change by an amount that shows under `fmt`, or when they miss
the parent's level by more than 0.5%. A `×` breakout more than 0.5% off gets a
gap badge instead, since it has no subtraction fix. A decomposition explaining
under 80% of its parent refuses to build rather than render a misleading tree.

Each wire's label is coloured by comparing its own child's change across the
window with how far that child's usual movement could have carried it. That
range is the band around the change. If the band includes no change, the label
is muted and ends in `· ns`; otherwise it is coloured according to `direction`.
With `direction="neutral"` a label that has a band always gets the neutral
colour.

The band starts from how much the child usually moves from one period to the
next. It then checks whether the child bounces around a level, with ups followed
by downs, or drifts, with each change building on the last. The more it drifts,
the more the band widens as the window gets longer. A few periods are not enough
to tell the two apart, so the band is cautious and assumes drift: with 3 or 4
periods most labels are muted, unless the child moves very steadily, as most do
in the example above.

A jump that stands clearly apart from the child's other changes does not count
as usual movement, so a launch that lifts a steady metric shows. A metric that
switches levels a few times is usually coloured when it ends on a different
level from where it started. When it switches often, the switches count as usual
movement and it is muted.

Finding a jump takes some history to compare with. With 4 periods or fewer, a
single jump is muted. With fewer than about 13, a change that builds up over two
or three periods is usually muted too.

This band is a rule of thumb, not a confidence interval or a statistical test.
It makes no allowance for seasonality. A gradual seasonal swing usually widens
the band, but a sudden one, such as a December peak or a weekend dip, can be
coloured as a change. So start and end the window at comparable points, such as
the same weekday or month. To compare with the same week a year earlier, use a
[`DriverWaterfall`](#from-a-driver-tree-experimental) of just those two periods.
It has no usual movement to compare with, so its colours only show which way
each part moved. In a metric that drifts, a real change is often muted over a
long window, because drift alone could have moved it as far. So:

- **A muted label** means the change does not stand out from the child's usual
  movement, or that no band could be calculated. It does not mean that nothing
  changed or that the child did not matter.
- **A coloured label** means the change does stand out. It does not mean that
  the change is proven to be real, or say what caused it.

The ribbon on each sparkline comes from the same period-to-period changes. It is
also a rough guide, and it does not check for drift.

Siblings that are not muted get a trade-off callout when they move against each
other from period to period: the correlation between their changes is below
−0.5. That is also a rule of thumb. The callout sits on one of the participating children, so it
stays visible only alongside that alternative rather than the parent, which
stays visible under every switch.

The root card renders no text of its own; pass `caption=` to add one. It
wraps to fit the card using an estimated character width, growing across
as many lines as that estimate needs. Runs of whitespace collapse to a
single space and line breaks are not preserved, and unusually wide text
can still be clipped on a line, since the wrap is an estimate rather than
a font measurement. A literal `{periods}` placeholder is substituted for the
observed period count, and `caption` defaults to `None`, so nothing
renders unless you ask for it.
If you want a note that edge labels are accounting, not causal
claims, that wording is yours to choose — for example
`caption="Edge labels are an accounting of the realized {periods}-week
change, not causal impact."` `events` fan out to every card named in their
`affects` tuple, both as sparkline markers and as captions, and the
report's header is a timeline strip indexing them across the whole canvas.
That strip carries no heading of its own — pass `strip_title=` if you want
one, since only you know whether your events are deploys, holidays, or
experiments. With neither events nor a `strip_title` there is nothing to
index and no heading to show, so the strip is omitted rather than reserving
space for a bare axis; supplying either one brings it back.

Tick labels on the strip, each event pin's trailing period text, and every
card's own sparkline x axis all come from one callable, `period_label`. With a
dataframe it receives the period's own value and defaults to that value's
text, such as `2026-03-09` above; `period_label=lambda d: f"{d:%b %d}"` shows
`Mar 09` instead. That style works for dates and timestamps; a pandas `Period`
needs `period_label=lambda d: d.strftime("%b %Y")`. With a mapping it receives the coordinate from `x` and
defaults to `coeftable.graph.timeline.default_period_label` (`W1`, `W2`, ...
counted from zero); pass, for example, `period_label=lambda i: f"M{int(i) + 1}"`
for monthly data.

**Switchers can nest.** Every level of the tree may carry its own switcher at
the same time — revenue by drivers or region, and within drivers, active users
by funnel or country, and within that, sessions by platform or channel.
Switching an outer choice takes away the whole branch beneath it, including any
nested switcher and its alternatives; switching back restores it with the inner
selection intact, because a native `<select>` keeps its value while hidden.

**Limitations.** All alternatives of one switcher must have the same number of
children, since they share the same positions.

And every card must keep a visible parent under every combination of choices. A
card that disappears together with its own alternative is fine — that is the
point of a switcher. What is refused is a card whose visibility depends on
several switchers that do not subsume one another, so that some combination of
selections leaves it on the page with every route to it closed.

Nesting satisfies this on its own: an outer choice that removes a branch is
decided by the outer rule alone, and everything below goes with it. Being
reachable through more than one switcher is not by itself a problem either — if
every option of each switcher reaches the card, or if any route to it is
unconditional, it always keeps a parent and the tree is accepted.

One shape is refused: a card where *every* route can be independently closed and
none survives unconditionally. The clearest example is a card reachable through a
nested branch and also through a different alternative of the switcher above it.
Keep the outer branch that preserves the nested switcher, then pick an inner
option that does not reach the card, and both of its routes close at once. Since
each switcher's rules are emitted independently, no single one can see that. Such
a tree is rejected at construction with a `SpecError` naming the card and every
switcher implicated in it.

`DriverTree` returns a `GraphReport`: the underlying `Graph`, and above it a
measured, exact-width timeline strip whenever events or a `strip_title` call
for one. `report.measure()`,
`report.as_raw_html()`, and its `_repr_html_` notebook display all work the
same way they do for a plain `Graph`.

### Levels from a dataframe

`DriverTree`, `DriverWaterfall` and `DriverWaterfallGroup` read one row per
period and metric. `x`, `metric` and `value` name the columns of periods, node
ids and levels. Each metric in the breakouts needs exactly one value per period;
rows of other metrics are ignored. The period column decides the order:

| Period column | Order |
|---|---|
| Dates, timestamps, pandas periods | By time; a hole is refused |
| Numbers | Ascending |
| Ordered categories (polars `Enum`, pandas ordered `Categorical`) | Category order |
| Year-first text, such as `2026-Q1`, `2026/03` or `20260301`: a 19xx or 20xx year followed only by digits, `Q` or `W`, and the separators `-` `/` `:` `.` `T` or space, all in one format and length. A final `Z` is allowed | By time |
| Other text, such as month names (also `2026-Jan`), half-years (`2026-H1`), times with a UTC offset (`+00:00`), day-first dates (`20012026`) and date ranges written with spaces | Row order |

**Convert other text to a date or timestamp**, use an ordered category, or sort
the rows by time before you pass them. Text in the wrong order can draw the bridge backwards, showing
increases as decreases. Shuffled rows are usually refused, because every
metric must list its periods in the same order, but a wrong order shared by
every metric goes unnoticed. A pandas `groupby` produces one: it sorts month
names alphabetically, putting `Feb` before `Jan`.

Dates have a hole when their longest gap is more than 1.5 times the shortest.
Daily data without weekends, including pandas business-day periods
(`freq="B"`), therefore needs a text or number period column, which treats the
days as consecutive: `df["day"].dt.strftime("%Y-%m-%d")` in pandas, or
`pl.col("day").dt.to_string("%Y-%m-%d")` in polars. No other kind of column can
reveal a period that is missing for every metric.

To pass plain numbers instead, make `series` a mapping of node id to levels,
such as `{"revenue": [1000.0, 1071.0, 1144.0], ...}`, set `x` to evenly spaced
coordinates such as `[0, 1, 2]`, and leave out `metric` and `value`.
`DriverWaterfall` needs at least two periods, and `DriverTree` and
`DriverWaterfallGroup` three, in either form.

## Staged event flows (experimental)

`coeftable.graph.EventFlow` lays out prepared cards in explicit stages and
lanes. `StageSlot` coordinates are dense from zero, so placement is
deterministic from left to right and lanes read from top to bottom. The graph
namespace remains experimental and is deliberately not exported from the
top-level `coeftable` namespace yet.

```python
from coeftable.cards import Card
from coeftable.graph import EdgeStyle, EventFlow, FlowEdge, StageSlot

cards = (
    ("received", Card("Received")),
    ("reviewed", Card("Reviewed")),
    ("settled", Card("Settled")),
)
placements = (
    StageSlot("received", stage=0, lane=0),
    StageSlot("reviewed", stage=1, lane=0),
    StageSlot("settled", stage=2, lane=0),
)
edges = (
    FlowEdge("continue", "received", "reviewed", "forward", label="continue"),
    FlowEdge("fast-track", "received", "settled", "skip", label="fast-track"),
    FlowEdge("retry", "settled", "reviewed", "back", label="retry"),
)

flow = EventFlow(
    cards,
    placements,
    edges,
    collapsible=("received",),
    styles={
        "forward": EdgeStyle("#2F6B4F", width=2),
        "skip": EdgeStyle("#315A8A", width=2, dash=(6, 3)),
        "back": EdgeStyle("#8A4B3A", width=2, dash=(2, 3)),
    },
    dom_prefix="release-flow",
)
html = flow.as_raw_html()
```

`forward` edges advance to the next stage or to the next lane in the same
stage; `skip` edges advance to any later stage (adjacent stages included) or
to the next lane in the same stage; together they define downstream
visibility. `back` edges return to the same or an earlier stage but are
paint-only: they never change which cards are visible. A same-stage
forward/skip pill routes and centers inside the lane gap (`gap`) it crosses,
not the inter-stage `stage_gap`, and a `back` edge returning exactly one
stage *within its own lane* arcs under its own two cards with its pill
centered in that same lane gap; every cross-stage forward/adjacent-skip
pill packs into `stage_gap` instead, alongside exterior skip bows, back
sags (returns spanning two or more stages, or one stage across lanes),
same-stage back loops, and collapsible fold nubs. A card listed in
`collapsible` gets a
right-edge fold nub that hides downstream cards, every wire touching them,
and every wire leaving the folded card, back edges included. Per-kind
`EdgeStyle` values override the default stroke, width, and dash.

`EventFlow` also takes an optional `stage_inset` (0 by default): a measured
horizontal margin reserved inside each stage column, centering every
intrinsic-width card in it rather than left-aligning it to the column's
edge. `stage_gap` remains the empty distance between two adjacent *padded*
column bounds, so a stage boundary's actual physical clearance for routes,
pills, and fold nubs is `stage_gap + 2 * stage_inset` -- the inset margin is
real corridor space, not merely a card margin. Omitting `stage_gap` preserves
at least 108px of physical card-edge clearance, then subtracts the inset
already supplying that space; the visible gap stays at least 18px when fold
nubs are present and otherwise at least 1px. Rendering and folding use HTML
and CSS with zero JavaScript.

## Product-flow reports (experimental)

`coeftable.graph.ProductFlow` is the composition root over `EventFlow` for a
staged product funnel: give it stage names, `ProductStep`s, and `FlowEdge`s
and it builds every card's appearance, metric, trend, and diagnostics
popover itself, places them on a labeled staged canvas, and wraps the whole
thing in a `GraphReport` with a title, a per-edge-kind legend, and an
optional note. The API is experimental and deliberately not exported from
the top-level `coeftable` namespace yet.

```python
from coeftable.graph import FlowEdge, ProductFlow, ProductStep

stages = ("Viewed", "Checkout", "Purchased")
steps = (
    ProductStep(
        "viewed", "Viewed product", stage=0, lane=0,
        series=(1200.0, 1230.0, 1180.0, 1260.0),
    ),
    ProductStep(
        "checkout", "/checkout", stage=1, lane=0,
        kind="decision", note="Routes by cart size: a single item skips review.",
    ),
    ProductStep(
        "purchased", "Order placed", stage=2, lane=0,
        kind="terminal", series=(150.0, 158.0, 149.0, 165.0), share_of="viewed",
    ),
)
edges = (
    FlowEdge("viewed-checkout", "viewed", "checkout", "forward", label="continue"),
    FlowEdge("checkout-purchased", "checkout", "purchased", "forward"),
    FlowEdge("purchased-checkout", "purchased", "checkout", "back", label="amend order"),
)

report = ProductFlow(
    stages,
    steps,
    edges,
    title="Purchase funnel",
    note="Back edges show rework paths; they never change what is visible.",
)
html = report.as_raw_html()
```

`series` holds actual event volumes in declared order -- there is no fixed
period count, denominator step, or ×1000 scaling convention baked in; each
card's own metric, badge, and trend come straight from that step's series.
A `"decision"` step (like `checkout` above) carries no series at all: its
card renders `note` as explanatory text instead of a metric. The optional
`share_of` names another step whose current value this step's current value
is expressed as a percentage of, so `purchased` above also reports its share
of `viewed`; a step cannot reference itself, a decision step, or a step
whose current value is zero.

A step's `kind` and `muted` flag drive its card's appearance: `"decision"`
renders a dashed, transparent card; `"terminal"` renders a strong border;
`muted=True` dims every color role without changing layout. `stages` supply
the labeled columns steps sit in by `stage`/`lane`, exactly like `EventFlow`'s
`StageSlot`. The header's `RuleStrip` legend derives each edge kind's exact
resolved color and solid/dashed category from the graph's own `EdgeStyle`s
-- `forward` solid, `skip` dashed, and `back` (labeled "loop / back") dashed
by default -- so the legend can never drift from what is actually painted.
Back edges, like `purchased-checkout` above, are paint-only: they route and
label like any other edge but never change what is visible, exactly as in
`EventFlow`. `ProductFlow` matches the prototype's compact column rhythm by
default: `stage_inset=14` places each intrinsic-width card inside a padded
stage band, while `stage_gap=44` leaves 44px between bands and 72px between
card edges. Pass `stage_gap=None` for EventFlow's conservative automatic gap
derivation, or `stage_inset=0` for edge-to-edge bands. The ProductFlow default
theme matches `DEFAULT` except for the prototype's translucent neutral stage
fill (`rgba(20,24,31,.035)`); an explicit `theme` argument -- `DEFAULT`
included -- is used unchanged. The report uses the prototype's system font
stack: `-apple-system`, `"Segoe UI"`, Helvetica, Arial, then `sans-serif`.

Every step that originates a `"forward"` or `"skip"` edge automatically gets
a right-edge fold nub -- no `collapsible` list to maintain by hand -- so
folding `viewed` above hides `checkout`, `purchased`, and every wire between
them, back edge included. Each event/terminal card's own metric sits under
its title; its diagnostics (current value, start value, percent change, and
`share_of` when set) fold behind a "stats" chip and pop up on demand.
Rendering, folding, and the diagnostics popover use HTML and CSS only, with
zero JavaScript, exactly like a plain `EventFlow` graph.

`ProductFlow` returns a `GraphReport`, so `report.measure()`,
`report.as_raw_html()`, and its `_repr_html_` notebook display all work the
same way they do for a plain `Graph`. For the literal 9-card, 12-edge,
5-label checkout funnel this API is built to reproduce in full, see
`tests/test_product_flow_reference.py`.

## Plot annotations

`ct.Rule` draws a line and `ct.Band` shades an interval in a forest plot or
sparkline. A numeric, date, or datetime coordinate is a literal; a string is
the name of a scalar column on the main table frame. A missing field value
leaves that annotation out of that row, which makes row-specific marks
possible:

```python
import polars as pl
import coeftable as ct

annotated = pl.DataFrame(
    {
        "metric": ["Revenue", "Latency"],
        "estimate": [1.2, -0.4],
        "lower": [0.8, -0.8],
        "upper": [1.6, 0.1],
        # Only Revenue receives the second vertical rule.
        "target": [1.5, None],
        "trend": [[1.0, 1.2, 1.4], [-0.1, -0.3, -0.4]],
        "guard_low": [0.9, -0.6],
        "guard_high": [1.6, 0.0],
    }
)

(
    ct.CoefTable(annotated, rows="metric")
    .estimate("Effect", "estimate", ci=("lower", "upper"))
    .forest(
        "Effect plot",
        of="Effect",
        annotations=(ct.Rule("target", axis="x"),),
    )
    .sparkline(
        "Trend",
        value="trend",
        annotations=(ct.Band("guard_low", "guard_high", axis="y"),),
    )
)
```

Forest annotations use `axis="x"` only. Sparklines accept `axis="x"` and
`axis="y"`; use the former for a shared time or sequence position and the
latter for a value threshold or range. `layer="underlay"` (the default for
bands) draws before the plot; `layer="overlay"` (the default for rules) draws
after it. `affect_domain=True` by default expands an automatic axis domain to
include the annotation; set it to `False` to keep the existing domain and
allow the mark to be clipped. `ylim` overrides the Forest x-domain and the
Sparkline y-domain, so annotations on those axes do not expand them. Sparkline
x annotations still participate in their shared x-domain; `max_ylim` can cap
the Sparkline y-domain and clip or omit distant marks. Annotations supplement
rather than replace
`ref`: `ref` remains the built-in semantic reference that controls colors and
its optional dashed line.

On standalone plots and the card regions `Trend` and `QuantileDotplot`,
`annotations=` takes `ResolvedRule` and `ResolvedBand` from `coeftable.plots`.
These hold positions, not column names, and have no defaults:

```python
from datetime import date

from coeftable.plots import ResolvedRule, sparkline_bar

launch = ResolvedRule(
    at=date(2026, 1, 15),
    axis="x",
    layer="overlay",       # or "underlay"
    affect_domain=True,
    color="#C44E52",       # None uses the theme's axis color
    opacity=1.0,
    width=1.0,
    dash="dashed",         # or "solid", "dotted"
)
line = sparkline_bar(
    [date(2026, 1, 1), date(2026, 2, 1)], [1.0, 1.2], annotations=[launch]
)
```

On a `Trend`, `sparkline_bar` or `sparkline_multi` whose x values are dates,
give x-axis positions as dates too: `at` for a rule, `start` and `end` for a
band.

If you set the range yourself, a `Trend` raises `SpecError` for an annotation
outside it that has `affect_domain=True`. The plot functions leave it out, and
draw only the part of a band that is inside the range.

In a card, `Event(..., at=...)` takes a date in the same way, and
`Events.rules()` turns the events into rules for the plot. These rules never
widen the x range: an event outside it gets no line, but `Events` still lists it.

## Development checks

`make setup` installs development dependencies without enabling optional browser
tests. `make tests` runs the installed test selection. For plot interaction
checks, `make tests-browser` installs the optional Playwright package and
Chromium, then runs `tests/test_interactive.py`. Without the browser extra,
only browser-dependent cases skip; HTML assembly checks still run. An installed
Playwright package without Chromium is an error, not a passing skip.
