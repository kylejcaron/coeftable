"""Stable, exactly measured card and panel composition under ``coeftable.cards``."""

from coeftable.cards.adornments import (
    Adornment,
    Badge,
    Callout,
    CaptionRow,
    InlineSvg,
    KeyValuePopover,
    Legend,
    MetricValue,
    RuleStrip,
    SelectControl,
    TextBlock,
)
from coeftable.cards.appearance import DEFAULT_APPEARANCE, CardAppearance
from coeftable.cards.card import Card, CardGrid
from coeftable.cards.chrome import DEFAULT_CHROME, CardChrome
from coeftable.cards.fragments import render_adornment
from coeftable.cards.measure import Anchor, MeasuredCard
from coeftable.cards.panel import MeasuredPanel, Pane, Panel, Row
from coeftable.cards.regions import (
    Diagnostics,
    Event,
    Events,
    GroupedWaterfall,
    Interval,
    Metric,
    QuantileDotplot,
    Region,
    Trend,
    Waterfall,
    resolve_content,
)
from coeftable.cards.template import CardTemplate

__all__ = [
    "DEFAULT_APPEARANCE",
    "DEFAULT_CHROME",
    "Adornment",
    "Anchor",
    "Badge",
    "Callout",
    "CaptionRow",
    "Card",
    "CardAppearance",
    "CardChrome",
    "CardGrid",
    "CardTemplate",
    "Diagnostics",
    "Event",
    "Events",
    "GroupedWaterfall",
    "InlineSvg",
    "Interval",
    "KeyValuePopover",
    "Legend",
    "MeasuredCard",
    "MeasuredPanel",
    "Metric",
    "MetricValue",
    "Pane",
    "Panel",
    "QuantileDotplot",
    "Region",
    "Row",
    "RuleStrip",
    "SelectControl",
    "TextBlock",
    "Trend",
    "Waterfall",
    "render_adornment",
    "resolve_content",
]
