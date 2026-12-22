"""Contract tests for the staged graph layout's exact box placement."""

import re
from typing import cast

import pytest

from coeftable.cards import Card, CardChrome, TextBlock
from coeftable.cards.chrome import DEFAULT_CHROME, line_height
from coeftable.errors import SpecError
from coeftable.graph import (
    Atom,
    ControlRef,
    EdgeKind,
    EdgeStyle,
    EventFlow,
    FlowEdge,
    Graph,
    Slot,
    Slotted,
    Staged,
    StageSlot,
    StateRule,
    Wire,
)
from coeftable.graph._routes import (
    Route,
    route_across,
    route_back_sag,
    route_down,
    route_skip_bow,
)
from coeftable.graph.model import (
    _pack_forward_pills,
    _rects_intersect,
    _stage_extents,
    _stage_gap_midpoint,
    _stage_vertical_extents,
)
from coeftable.graph.model import (
    _painted_pill_rect as _model_painted_pill_rect,
)


def _rects_overlap(
    a: tuple[float, float, float, float], b: tuple[float, float, float, float]
) -> bool:
    """Return whether two (x, y, width, height) rects share any interior area."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return ax < bx + bw and bx < ax + aw and ay < by + bh and by < ay + ah


def _assert_pill_bounds_inside(graph: Graph) -> None:
    """Assert every flow pill's full rectangle, not just its anchor, fits the canvas."""
    measured = graph.measure()
    for _wire_id, (px, py, pw, ph) in graph._layout.flow_pills:
        assert px >= 0
        assert py >= 0
        assert px + pw <= measured.width
        assert py + ph <= measured.height


def _painted_pill_rect(
    rect: tuple[float, float, float, float], graph: Graph
) -> tuple[float, float, float, float]:
    """Expand a flow pill's nominal rect by its rendered border halo."""
    x, y, width, height = rect
    halo = graph.chrome.border_width / 2
    return (x - halo, y - halo, width + 2 * halo, height + 2 * halo)


def _nub_rect(anchor: tuple[float, float, str]) -> tuple[float, float, float, float]:
    """Return a staged collapsible card's 18x18 right-edge fold nub rect."""
    x, y, side = anchor
    assert side == "right"
    return (x, y - 9.0, 18.0, 18.0)


def _path_points(path_d: str) -> list[tuple[float, float]]:
    """Extract every (x, y) coordinate pair from a rendered SVG path string."""
    numbers = [float(token) for token in re.findall(r"-?\d+(?:\.\d+)?", path_d)]
    return list(zip(numbers[0::2], numbers[1::2], strict=True))


def _point_inside_box(point: tuple[float, float], box: tuple[float, float, float, float]) -> bool:
    """Return whether ``point`` lies strictly inside ``box``, not merely on its edge.

    A route's own endpoints sit exactly on their source/destination box's
    edge; a strict inequality excludes that expected touch while still
    catching a genuine interior crossing of an unrelated card.
    """
    px, py = point
    bx, by, bw, bh = box
    return bx < px < bx + bw and by < py < by + bh


_PATH_CMD_RE = re.compile(r"([MLC])\s*([^MLC]*)")


def _sample_path_points(path_d: str, steps: int = 200) -> list[tuple[float, float]]:
    """Densely sample every M/L/C segment of a rendered SVG path.

    Unlike `_path_points`, which only returns each segment's own anchor
    and control coordinates, this walks the actual curve at many ``t``
    values — a continuous cubic can dip well below its own control hull's
    extreme points partway through a segment, so only the sampled curve
    itself can prove no intersection with an intervening card.
    """
    points: list[tuple[float, float]] = []
    current = (0.0, 0.0)
    for letter, rest in _PATH_CMD_RE.findall(path_d):
        values = [float(token) for token in re.findall(r"-?\d+(?:\.\d+)?", rest)]
        if letter == "M":
            current = (values[0], values[1])
            points.append(current)
        elif letter == "L":
            current = (values[0], values[1])
            points.append(current)
        else:  # "C"
            p0 = current
            c1, c2, end = (values[0], values[1]), (values[2], values[3]), (values[4], values[5])
            for step in range(1, steps + 1):
                t = step / steps
                mt = 1 - t
                x = mt**3 * p0[0] + 3 * mt**2 * t * c1[0] + 3 * mt * t**2 * c2[0] + t**3 * end[0]
                y = mt**3 * p0[1] + 3 * mt**2 * t * c1[1] + 3 * mt * t**2 * c2[1] + t**3 * end[1]
                points.append((x, y))
            current = end
    return points


def test_staged_layout_places_cards_left_to_right_and_top_to_bottom():
    graph = Graph(
        (("a", Card("A", width=100)), ("b", Card("B", width=120)), ("c", Card("C", width=80))),
        Staged((StageSlot("a", 0, 0), StageSlot("b", 1, 0), StageSlot("c", 1, 1))),
        gap=20,
        layer_gap=40,
    )
    boxes = dict(graph.measure().boxes)
    assert boxes["b"][0] == boxes["a"][0] + boxes["a"][2] + 40
    assert boxes["c"][0] == boxes["b"][0]
    assert boxes["c"][1] == boxes["b"][1] + boxes["b"][3] + 20


@pytest.mark.parametrize(
    "slots, message",
    [
        ((StageSlot("a", 0, 0),), "cover graph node ids exactly once"),
        ((StageSlot("a", 1, 0), StageSlot("b", 1, 1)), "dense from zero"),
        ((StageSlot("a", 0, 1), StageSlot("b", 1, 1)), "dense from zero"),
        ((StageSlot("a", 0, 0), StageSlot("b", 0, 0)), "share a stage/lane"),
    ],
)
def test_staged_layout_rejects_invalid_positions(slots, message):
    with pytest.raises(SpecError, match=message):
        Graph((("a", Card("A")), ("b", Card("B"))), Staged(slots))


def test_staged_graph_wires_require_a_flow_kind_at_construction():
    """Graph is authoritative for staged wire kinds even without EventFlow."""
    with pytest.raises(SpecError, match="must declare a flow kind"):
        Graph(
            (("a", Card("A")), ("b", Card("B"))),
            Staged((StageSlot("a", 0, 0), StageSlot("b", 1, 0))),
            wires=(Wire("a-b", "a", "b"),),
        )


def test_flow_wire_kind_requires_a_staged_layout():
    with pytest.raises(SpecError, match="flow wire kinds require a Staged layout"):
        Graph(
            (("a", Card("A")), ("b", Card("B"))),
            Slotted((Slot("a", 0, 0), Slot("b", 1, 0))),
            wires=(Wire("a-b", "a", "b", kind="forward"),),
        )


def test_staged_layout_requires_minimum_layer_gap_for_collapsible_cards():
    with pytest.raises(SpecError, match=re.escape("Graph.layer_gap must be at least 18")):
        Graph(
            (("a", Card("A")), ("b", Card("B"))),
            Staged((StageSlot("a", 0, 0), StageSlot("b", 1, 0))),
            collapsible=("a",),
            layer_gap=17,
        )


def test_staged_layout_lane_gap_has_no_collapsible_minimum():
    """Every staged nub now folds along the right edge, so only layer_gap guards it."""
    assert Graph(
        (("a", Card("A")), ("b", Card("B"))),
        Staged((StageSlot("a", 0, 0), StageSlot("b", 1, 0))),
        collapsible=("a",),
        gap=1,
        layer_gap=18,
    )


def test_staged_layout_reserves_nub_width_only_for_last_stage_collapsible_cards():
    layout = Staged((StageSlot("a", 0, 0), StageSlot("b", 1, 0), StageSlot("c", 1, 1)))
    nodes = (
        ("a", Card("A", width=100)),
        ("b", Card("B", width=100)),
        ("c", Card("C", width=100)),
    )
    base_width = Graph(nodes, layout).measure().width
    non_last_stage_width = Graph(nodes, layout, collapsible=("a",)).measure().width
    last_stage_width = Graph(nodes, layout, collapsible=("b", "c")).measure().width

    assert non_last_stage_width == base_width
    # The canvas's trailing padding already absorbs most of the 18px nub
    # reservation; only the shortfall beyond it grows the canvas.
    assert last_stage_width == base_width + 2


def test_staged_layout_final_stage_nub_uses_actual_box_width_not_stage_max():
    layout = Staged((StageSlot("a", 0, 0), StageSlot("narrow", 1, 0), StageSlot("wide", 1, 1)))
    nodes = (
        ("a", Card("A")),
        ("narrow", Card("Narrow", width=90)),
        ("wide", Card("Wide", width=220)),
    )
    base = Graph(nodes, layout).measure()
    x, _y, box_width, _height = dict(base.boxes)["narrow"]
    assert x + box_width + 18 < base.width

    narrow_collapsed = Graph(nodes, layout, collapsible=("narrow",)).measure()
    assert narrow_collapsed.width == base.width


def test_wireless_staged_collapsible_uses_right_edge_nub_css():
    layout = Staged((StageSlot("a", 0, 0), StageSlot("b", 1, 0)))
    nodes = (("a", Card("A")), ("b", Card("B")))
    graph = Graph(nodes, layout, collapsible=("a", "b"), dom_prefix="wireless")
    html = graph.as_raw_html()
    assert "left:100%;top:50%;transform:translateY(-50%)" in html
    assert "left:50%;transform:translateX(-50%);top:100%" not in html


def _flow(*edges: FlowEdge):
    return EventFlow(
        (("a", Card("A")), ("b", Card("B")), ("c", Card("C"))),
        (StageSlot("a", 0, 0), StageSlot("b", 1, 0), StageSlot("c", 0, 1)),
        edges,
        collapsible=("a",),
        dom_prefix="flow",
    )


def test_event_flow_excludes_back_edges_from_visibility_topology():
    graph = _flow(
        FlowEdge("a-b", "a", "b", "forward", "next"),
        FlowEdge("b-c", "b", "c", "back", "retry"),
    )
    assert graph.visibility == ("a-b",)
    assert graph.wires[0].kind == "forward"
    assert graph.wires[1].kind == "back"


def test_event_flow_rejects_kind_geometry_mismatch():
    """A skip edge must reach a later stage; adjacent-stage skip is valid
    now (see `test_adjacent_stage_skip_is_accepted_and_routes_across`), so
    this exercises a still-invalid backward skip instead."""
    message = "skip edge must advance to a later stage or to the next lane in the same stage"
    with pytest.raises(SpecError, match=message):
        _flow(FlowEdge("b-a", "b", "a", "skip"))


@pytest.mark.parametrize(
    ("argument", "error_name"),
    [
        ("nodes", "EventFlow.nodes"),
        ("placements", "EventFlow.placements"),
        ("edges", "EventFlow.edges"),
    ],
)
def test_event_flow_rejects_non_iterable_collection_inputs(argument, error_name):
    nodes: object = (("a", Card("A")), ("b", Card("B")))
    placements: object = (StageSlot("a", 0, 0), StageSlot("b", 1, 0))
    edges: object = (FlowEdge("a-b", "a", "b", "forward"),)
    if argument == "nodes":
        nodes = object()
    elif argument == "placements":
        placements = object()
    else:
        edges = object()

    with pytest.raises(SpecError, match=rf"^{re.escape(error_name)} must be a sequence$"):
        EventFlow(
            cast(tuple[tuple[str, Card], ...], nodes),
            cast(tuple[StageSlot, ...], placements),
            cast(tuple[FlowEdge, ...], edges),
        )


def test_event_flow_rejects_a_non_string_collapsible_entry():
    with pytest.raises(SpecError, match="must be a non-empty str"):
        EventFlow(
            (("a", Card("A")), ("b", Card("B"))),
            (StageSlot("a", 0, 0), StageSlot("b", 1, 0)),
            (FlowEdge("a-b", "a", "b", "forward"),),
            collapsible=(1,),  # ty: ignore[invalid-argument-type]
        )


def test_event_flow_rejects_duplicate_collapsible_entries():
    with pytest.raises(SpecError, match=re.escape("EventFlow.collapsible entries must be unique")):
        EventFlow(
            (("a", Card("A")), ("b", Card("B"))),
            (StageSlot("a", 0, 0), StageSlot("b", 1, 0)),
            (FlowEdge("a-b", "a", "b", "forward"),),
            collapsible=("a", "a"),
        )


def test_event_flow_rejects_an_unknown_collapsible_card_id():
    """A collapsible id that names no node at all must not reach `_flow_offsets`."""
    with pytest.raises(
        SpecError, match=re.escape("EventFlow.collapsible references an unplaced card")
    ):
        EventFlow(
            (("a", Card("A")), ("b", Card("B"))),
            (StageSlot("a", 0, 0), StageSlot("b", 1, 0)),
            (FlowEdge("a-b", "a", "b", "forward"),),
            collapsible=("nope",),
        )


def test_event_flow_rejects_a_collapsible_card_missing_its_own_placement():
    """A real node id absent from `placements` must raise, not `KeyError`.

    `c` is a genuine node but has no `StageSlot`, so `_flow_offsets` and
    `_stage_gap_requirements` would otherwise index `slot_by_id["c"]` and
    raise a raw `KeyError` deep inside the derived-gap helper.
    """
    with pytest.raises(
        SpecError, match=re.escape("EventFlow.collapsible references an unplaced card")
    ):
        EventFlow(
            (("a", Card("A")), ("b", Card("B")), ("c", Card("C"))),
            (StageSlot("a", 0, 0), StageSlot("b", 1, 0)),
            (FlowEdge("a-b", "a", "b", "forward"),),
            collapsible=("c",),
        )


def test_event_flow_snapshots_custom_styles():
    styles = {"back": EdgeStyle("#123456", width=2.0, dash=(2.0, 3.0))}
    graph = _flow(FlowEdge("b-c", "b", "c", "back", "retry"))
    customized = EventFlow(
        graph.nodes,
        (StageSlot("a", 0, 0), StageSlot("b", 1, 0), StageSlot("c", 0, 1)),
        (FlowEdge("b-c", "b", "c", "back", "retry"),),
        styles=styles,  # ty: ignore[invalid-argument-type]
    )
    styles.clear()
    assert dict(customized.edge_styles)["back"].stroke == "#123456"


def test_unknown_wire_ids_are_rejected_from_explicit_visibility_and_hide_wires():
    with pytest.raises(SpecError, match=re.escape("Graph.visibility references an unknown wire")):
        Graph(
            (("a", Card("A")), ("b", Card("B"))),
            Staged((StageSlot("a", 0, 0), StageSlot("b", 1, 0))),
            wires=(Wire("a-b", "a", "b", kind="forward"),),
            visibility=("nope",),
        )
    with pytest.raises(
        SpecError, match=re.escape("Graph.rules hide_wires must reference known wires")
    ):
        Graph(
            (("a", Card("A")), ("b", Card("B"))),
            Staged((StageSlot("a", 0, 0), StageSlot("b", 1, 0))),
            wires=(Wire("a-b", "a", "b", kind="forward"),),
            collapsible=("a",),
            rules=(StateRule((Atom(ControlRef("a"), "checked"),), hide_wires=("nope",)),),
        )


def test_back_wire_ids_are_rejected_as_paint_only_from_visibility_and_hide_wires():
    with pytest.raises(
        SpecError, match=re.escape("Graph.visibility cannot select a paint-only back wire")
    ):
        Graph(
            (("a", Card("A")), ("b", Card("B")), ("c", Card("C"))),
            Staged((StageSlot("a", 0, 0), StageSlot("b", 1, 0), StageSlot("c", 0, 1))),
            wires=(
                Wire("a-b", "a", "b", kind="forward"),
                Wire("b-c", "b", "c", kind="back"),
            ),
            visibility=("a-b", "b-c"),
        )
    with pytest.raises(
        SpecError,
        match=re.escape("Graph.rules hide_wires cannot target a paint-only back wire"),
    ):
        Graph(
            (("a", Card("A")), ("b", Card("B")), ("c", Card("C"))),
            Staged((StageSlot("a", 0, 0), StageSlot("b", 1, 0), StageSlot("c", 0, 1))),
            wires=(
                Wire("a-b", "a", "b", kind="forward"),
                Wire("b-c", "b", "c", kind="back"),
            ),
            visibility=("a-b",),
            collapsible=("a",),
            rules=(StateRule((Atom(ControlRef("a"), "checked"),), hide_wires=("b-c",)),),
        )


def test_hide_cards_rule_hides_the_back_wire_touching_the_hidden_card():
    graph = Graph(
        (("a", Card("A")), ("b", Card("B")), ("c", Card("C"))),
        Staged((StageSlot("a", 0, 0), StageSlot("b", 1, 0), StageSlot("c", 0, 1))),
        wires=(
            Wire("a-b", "a", "b", kind="forward"),
            Wire("b-c", "b", "c", kind="back"),
        ),
        visibility=("a-b",),
        collapsible=("a",),
        rules=(StateRule((Atom(ControlRef("a"), "checked"),), hide_cards=("c",)),),
        dom_prefix="touch",
    )
    assert graph._compiled.rules == (
        (
            ("#touch-nub-0:checked",),
            ("touch-card-1", "touch-card-2", "touch-edge-0", "touch-edge-1"),
        ),
    )


def test_event_flow_renders_styles_pills_and_right_edge_nubs():
    graph = _flow(
        FlowEdge("a-b", "a", "b", "forward", "continue"),
        FlowEdge("b-c", "b", "c", "back", "retry"),
    )
    html = graph.as_raw_html()
    assert (
        f'text-anchor="middle" dominant-baseline="middle" fill="{graph.theme.axis}" '
        f'style="font-size:{graph.chrome.caption_size}px">continue</text>'
    ) in html
    assert ">retry</text>" in html
    assert 'stroke-dasharray="2 3"' in html
    assert "left:100%;top:50%;transform:translateY(-50%)" in html
    assert "<script" not in html


def test_event_flow_paths_and_pills_stay_inside_measured_canvas():
    graph = _flow(
        FlowEdge("a-b", "a", "b", "forward", "continue"),
        FlowEdge("b-c", "b", "c", "back", "retry"),
    )
    measured = graph.measure()
    for _wire_id, (_path, anchor) in graph._layout.wire_geometry:
        assert 0 <= anchor[0] <= measured.width
        assert 0 <= anchor[1] <= measured.height
    _assert_pill_bounds_inside(graph)


def test_event_flow_omits_the_legacy_marker_def():
    """Every flow wire declares a kind, so the unused legacy marker never renders."""
    graph = _flow(
        FlowEdge("a-b", "a", "b", "forward", "continue"),
        FlowEdge("b-c", "b", "c", "back", "retry"),
    )
    html = graph.as_raw_html()
    assert f'id="{graph.dom_prefix}-arrow"' not in html
    assert f'id="{graph.dom_prefix}-arrow-forward"' in html
    assert f'id="{graph.dom_prefix}-arrow-back"' in html


def test_back_wire_hides_via_either_collapsed_endpoint():
    """A back edge is endpoint-based paint suppression: either end can hide it.

    The back wire's own label pill renders as a separate group from its
    path (see `_wire_svg`), so every hide rule naming it must target both.
    """
    graph = EventFlow(
        (("a", Card("A")), ("b", Card("B")), ("c", Card("C"))),
        (StageSlot("a", 0, 0), StageSlot("b", 1, 0), StageSlot("c", 0, 1)),
        (
            FlowEdge("a-b", "a", "b", "forward"),
            FlowEdge("b-a", "b", "a", "back", "retry"),
        ),
        collapsible=("a", "b"),
        dom_prefix="collapse",
    )
    assert graph._compiled.rules == (
        (
            ("#collapse-nub-0:checked",),
            ("collapse-card-1", "collapse-edge-0", "collapse-edge-1", "collapse-edge-1-pill"),
        ),
        (
            ("#collapse-nub-1:checked",),
            ("collapse-edge-1", "collapse-edge-1-pill"),
        ),
    )


def test_forward_wire_label_pill_rejected_when_wider_than_layer_gap():
    edges = (FlowEdge("a-b", "a", "b", "forward", "hello"),)
    # Default chrome: pill half-width = (2*8 + 5*11*0.6)/2 = 24.5, painted +0.5px
    # border halo = 25.0. No loop pools on either side, so the centered pill
    # alone drives the requirement: 2*(0 + chip_gap(10) + 25.0) = 70 exactly.
    assert EventFlow(
        (("a", Card("A")), ("b", Card("B"))),
        (StageSlot("a", 0, 0), StageSlot("b", 1, 0)),
        edges,
        stage_gap=70,
    )
    with pytest.raises(
        SpecError,
        match=re.escape(
            "Graph.layer_gap must be at least 70px between stage 0 and stage 1 but is 69px"
        ),
    ):
        EventFlow(
            (("a", Card("A")), ("b", Card("B"))),
            (StageSlot("a", 0, 0), StageSlot("b", 1, 0)),
            edges,
            stage_gap=69,
        )


def test_forward_wire_label_pill_reserves_extra_width_for_a_collapsible_source():
    edges = (FlowEdge("a-b", "a", "b", "forward", "hello"),)
    # A collapsible source stage's right-edge nub reaches the shared
    # `_NUB_RESERVE` 18px regardless of any loop pool, so the centered pill
    # must clear whichever of {nub, opposing loop} reaches furthest:
    # 2*(18 + chip_gap(10) + 25.0) = 106 exactly.
    assert EventFlow(
        (("a", Card("A")), ("b", Card("B"))),
        (StageSlot("a", 0, 0), StageSlot("b", 1, 0)),
        edges,
        collapsible=("a",),
        stage_gap=106,
    )
    with pytest.raises(
        SpecError,
        match=re.escape(
            "Graph.layer_gap must be at least 106px between stage 0 and stage 1 but is 105px"
        ),
    ):
        EventFlow(
            (("a", Card("A")), ("b", Card("B"))),
            (StageSlot("a", 0, 0), StageSlot("b", 1, 0)),
            edges,
            collapsible=("a",),
            stage_gap=105,
        )


def test_forward_pill_clears_a_sibling_lanes_collapsible_nub():
    """A stage-wide nub reserve still applies to a pill from a non-collapsible sibling.

    The physical fold nub occupies the gap regardless of which lane's card
    sourced a given forward pill, so `b`'s outgoing pill must still clear
    `a`'s nub even though `b` itself is not collapsible — the historical
    bug only widened the gap for a collapsible wire's *own* pill.
    """
    nodes = (("a", Card("A")), ("b", Card("B")), ("c", Card("C")))
    slots = (StageSlot("a", 0, 0), StageSlot("b", 0, 1), StageSlot("c", 1, 0))
    edges = (FlowEdge("b-c", "b", "c", "forward", "go"),)
    # Pill half-width for "go" = (2*8 + 2*11*0.6)/2 = 14.6, painted 15.1.
    # 2*(18 + 10 + 15.1) = 86.2 exactly.
    graph = EventFlow(nodes, slots, edges, collapsible=("a",), dom_prefix="sib", stage_gap=87)
    pill = dict(graph._layout.flow_pills)["b-c"]
    nub_anchor = dict(graph._layout.nub_anchors)["a"]
    assert not _rects_overlap(_nub_rect(nub_anchor), _painted_pill_rect(pill, graph))
    with pytest.raises(
        SpecError,
        match=re.escape(
            "Graph.layer_gap must be at least 86.2px between stage 0 and stage 1 but is 86px"
        ),
    ):
        EventFlow(nodes, slots, edges, collapsible=("a",), dom_prefix="sibbad", stage_gap=86)


def test_event_flow_default_stage_gap_derives_enough_room_for_a_collapsible_source_pill():
    # Pill half-width for "continue" = (2*8 + 8*11*0.6)/2 = 34.4, painted 34.9.
    # 2*(18 + chip_gap(10) + 34.9) = 125.8, ceiled to 126 and floored at 108
    # only if smaller — 126 > 108, so the derived default is 126 exactly.
    graph = EventFlow(
        (("a", Card("A")), ("b", Card("B"))),
        (StageSlot("a", 0, 0), StageSlot("b", 1, 0)),
        (FlowEdge("a-b", "a", "b", "forward", "continue"),),
        collapsible=("a",),
    )
    assert graph.layer_gap == 126
    pill = dict(graph._layout.flow_pills)["a-b"]
    nub_anchor = dict(graph._layout.nub_anchors)["a"]
    assert not _rects_overlap(_nub_rect(nub_anchor), _painted_pill_rect(pill, graph))


def test_event_flow_default_stage_gap_is_never_smaller_than_108():
    # Nothing occupies the gap, so the planner requires 0 — the floor wins.
    graph = EventFlow(
        (("a", Card("A")), ("b", Card("B"))),
        (StageSlot("a", 0, 0), StageSlot("b", 1, 0)),
        (FlowEdge("a-b", "a", "b", "forward"),),
    )
    assert graph.layer_gap == 108


def test_event_flow_stage_inset_replaces_the_default_empty_gap_without_moving_cards():
    nodes = (("a", Card("A")), ("b", Card("B")))
    slots = (StageSlot("a", 0, 0), StageSlot("b", 1, 0))
    edges = (FlowEdge("a-b", "a", "b", "forward"),)
    compact = EventFlow(nodes, slots, edges)
    inset = EventFlow(nodes, slots, edges, stage_inset=16)
    assert compact.layer_gap == 108
    assert inset.layer_gap == 76
    compact_boxes = dict(compact.measure().boxes)
    inset_boxes = dict(inset.measure().boxes)
    compact_clearance = compact_boxes["b"][0] - sum((compact_boxes["a"][0], compact_boxes["a"][2]))
    inset_clearance = inset_boxes["b"][0] - sum((inset_boxes["a"][0], inset_boxes["a"][2]))
    assert inset_clearance == compact_clearance == 108


def test_event_flow_derived_gap_respects_the_collapsible_eighteen_pixel_floor():
    nodes = (("a", Card("A")), ("b", Card("B")))
    slots = (StageSlot("a", 0, 0), StageSlot("b", 1, 0))
    edges = (FlowEdge("a-b", "a", "b", "forward"),)
    plain = EventFlow(nodes, slots, edges, stage_inset=46)
    collapsible = EventFlow(nodes, slots, edges, stage_inset=46, collapsible=("a",))
    assert plain.layer_gap == 16
    assert collapsible.layer_gap == 18


def test_skip_route_offset_beyond_padding_expands_the_canvas():
    chrome = CardChrome(chip_gap=50)
    nodes = (
        ("a", Card("A", chrome=chrome)),
        ("b", Card("B", chrome=chrome)),
        ("c", Card("C", chrome=chrome)),
    )
    slots = (StageSlot("a", 0, 0), StageSlot("b", 1, 0), StageSlot("c", 2, 0))
    graph = EventFlow(
        nodes,
        slots,
        (FlowEdge("a-b", "a", "b", "forward"), FlowEdge("a-c", "a", "c", "skip")),
        gap=18,
        stage_gap=18,
        chrome=chrome,
        dom_prefix="tight",
    )
    baseline = EventFlow(
        nodes,
        slots,
        (FlowEdge("a-b", "a", "b", "forward"),),
        gap=18,
        stage_gap=18,
        chrome=chrome,
        dom_prefix="base",
    ).measure()
    measured = graph.measure()
    assert measured.height > baseline.height
    for _card_id, (x, y, _width, _height) in measured.boxes:
        assert x >= 0
        assert y >= 0
    for _wire_id, (_path, anchor) in graph._layout.wire_geometry:
        assert 0 <= anchor[0] <= measured.width
        assert 0 <= anchor[1] <= measured.height
    _assert_pill_bounds_inside(graph)


def test_back_route_offset_beyond_padding_expands_the_canvas():
    chrome = CardChrome(chip_gap=50)
    nodes = (
        ("a", Card("A", chrome=chrome)),
        ("b", Card("B", chrome=chrome)),
        ("c", Card("C", chrome=chrome)),
    )
    slots = (StageSlot("a", 0, 0), StageSlot("b", 1, 0), StageSlot("c", 2, 0))
    graph = EventFlow(
        nodes,
        slots,
        (
            FlowEdge("a-b", "a", "b", "forward"),
            FlowEdge("b-c", "b", "c", "forward"),
            FlowEdge("c-a", "c", "a", "back"),
        ),
        gap=18,
        stage_gap=18,
        chrome=chrome,
        dom_prefix="tightback",
    )
    baseline = EventFlow(
        nodes,
        slots,
        (FlowEdge("a-b", "a", "b", "forward"), FlowEdge("b-c", "b", "c", "forward")),
        gap=18,
        stage_gap=18,
        chrome=chrome,
        dom_prefix="base2",
    ).measure()
    measured = graph.measure()
    assert measured.height > baseline.height
    for _card_id, (x, y, _width, _height) in measured.boxes:
        assert x >= 0
        assert y >= 0
    for _wire_id, (_path, anchor) in graph._layout.wire_geometry:
        assert 0 <= anchor[0] <= measured.width
        assert 0 <= anchor[1] <= measured.height
    _assert_pill_bounds_inside(graph)


def test_adjacent_stage_back_edge_arcs_under_the_endpoint_row_not_below_the_stage():
    """A back edge returning exactly one stage within its own lane arcs
    under its own two endpoints -- leaving the source's bottom edge and
    entering the destination's bottom edge -- instead of sagging below every
    card in both stages and folding a hairpin into the single gap they
    share. A taller sibling in a lower lane of either stage must not push it
    down."""
    nodes = (
        ("cart", Card("Cart")),
        ("checkout", Card("Checkout")),
        ("tall", Card("Tall", content=(TextBlock("x", max_lines=6),))),
    )
    slots = (StageSlot("cart", 0, 0), StageSlot("checkout", 1, 0), StageSlot("tall", 1, 1))
    edges = (
        FlowEdge("cart-checkout", "cart", "checkout", "forward"),
        FlowEdge("checkout-tall", "checkout", "tall", "forward"),
        FlowEdge("checkout-cart", "checkout", "cart", "back", "edit cart"),
    )
    graph = EventFlow(nodes, slots, edges, dom_prefix="arc")
    boxes = dict(graph.measure().boxes)
    cart_x, cart_y, cart_w, cart_h = boxes["cart"]
    co_x, co_y, _co_w, co_h = boxes["checkout"]
    tall_bottom = boxes["tall"][1] + boxes["tall"][3]
    points = _path_points(dict(graph._layout.wire_geometry)["checkout-cart"][0])
    start, end = points[0], points[-1]
    assert start[1] == co_y + co_h  # leaves the source's bottom edge
    assert co_x < start[0] < co_x + graph.chrome.padding + 1
    assert end[1] == cart_y + cart_h  # enters the destination's bottom edge
    assert cart_x + cart_w - graph.chrome.padding - 1 < end[0] < cart_x + cart_w
    assert max(y for _x, y in points) < tall_bottom  # never sags below the taller sibling
    pill = dict(graph._layout.flow_pills)["checkout-cart"]
    gap_left, gap_right = cart_x + cart_w, co_x
    assert gap_left < pill[0] + pill[2] / 2 < gap_right  # pill sits in the shared gap
    for card_id, box in boxes.items():
        for point in _sample_path_points(dict(graph._layout.wire_geometry)["checkout-cart"][0]):
            assert not _point_inside_box(point, box), (card_id, point)
        assert not _rects_overlap(pill, box)
    _assert_pill_bounds_inside(graph)


def test_adjacent_back_arcs_and_same_stage_down_pills_share_the_lane_gap_disjointly():
    """The arc's pill sits in the lane gap beneath the endpoint row -- the
    same band a same-stage forward pill occupies -- so `Graph.gap` must hold
    both, and the two pills are packed apart rather than painted over one
    another."""
    nodes = (("a", Card("A")), ("b", Card("B")), ("c", Card("C")))
    slots = (StageSlot("a", 0, 0), StageSlot("b", 1, 0), StageSlot("c", 1, 1))
    edges = (
        FlowEdge("b-c", "b", "c", "forward", "continue to next"),
        FlowEdge("b-a", "b", "a", "back", "edit"),
    )
    graph = EventFlow(nodes, slots, edges, dom_prefix="arcpack")
    boxes = dict(graph.measure().boxes)
    pills = dict(graph._layout.flow_pills)
    assert not _rects_overlap(
        _painted_pill_rect(pills["b-c"], graph), _painted_pill_rect(pills["b-a"], graph)
    )
    for pill in pills.values():
        for box in boxes.values():
            assert not _rects_overlap(pill, box)
    _assert_pill_bounds_inside(graph)
    painted_height = (
        line_height(graph.chrome.caption_size, graph.chrome)
        + 2 * (graph.chrome.chip_padding_y)
        + graph.chrome.border_width
    )
    with pytest.raises(SpecError, match=r"Graph\.gap must be at least .* lane-gap flow pill"):
        EventFlow(
            nodes,
            slots,
            (FlowEdge("b-a", "b", "a", "back", "edit"),),
            dom_prefix="arcpack-tight",
            gap=int(painted_height) - 1,
        )


def test_thick_unlabeled_back_arc_stroke_must_fit_the_lane_gap():
    """An adjacent back arc's flat apex run paints `EdgeStyle.width` tall
    centered in the lane gap, labeled or not, so a stroke wider than
    `Graph.gap` would overlap the next lane's cards and is rejected."""
    nodes = (("a", Card("A")), ("b", Card("B")), ("a1", Card("A1")), ("b1", Card("B1")))
    slots = (
        StageSlot("a", 0, 0),
        StageSlot("b", 1, 0),
        StageSlot("a1", 0, 1),
        StageSlot("b1", 1, 1),
    )
    edges = (FlowEdge("b-a", "b", "a", "back"),)
    thick = {"back": EdgeStyle("#000000", width=40.0, dash=(2.0, 3.0))}
    graph = EventFlow(nodes, slots, edges, styles=thick, gap=40, dom_prefix="thickarc")  # ty: ignore[invalid-argument-type]
    boxes = dict(graph.measure().boxes)
    path, _anchor = dict(graph._layout.wire_geometry)["b-a"]
    apex = max(y for _x, y in _sample_path_points(path))
    next_row_top = min(boxes["a1"][1], boxes["b1"][1])
    assert apex + 20.0 <= next_row_top
    with pytest.raises(SpecError, match=r"Graph\.gap must be at least 40px .*back arc stroke"):
        EventFlow(nodes, slots, edges, styles=thick, gap=39, dom_prefix="thickarc-bad")  # ty: ignore[invalid-argument-type]


def test_adjacent_back_arc_centers_its_pill_under_unequal_endpoint_heights():
    """A taller source and a shorter destination share one arc apex: the
    pill sits at the lane-gap center below the *deeper* bottom, clear of
    both cards, and the route's measured depth is that same apex -- not a
    single cubic's height-dependent extremum."""
    tall = Card("Tall", content=(TextBlock("x", max_lines=6),))
    nodes = (("short", Card("Short")), ("tall", tall), ("below", Card("Below")))
    slots = (StageSlot("short", 0, 0), StageSlot("tall", 1, 0), StageSlot("below", 0, 1))
    edges = (FlowEdge("tall-short", "tall", "short", "back", "amend order"),)
    graph = EventFlow(nodes, slots, edges, dom_prefix="uneven")
    boxes = dict(graph.measure().boxes)
    tall_bottom = boxes["tall"][1] + boxes["tall"][3]
    short_bottom = boxes["short"][1] + boxes["short"][3]
    assert tall_bottom > short_bottom
    path, (_ax, apex_y) = dict(graph._layout.wire_geometry)["tall-short"]
    assert apex_y == tall_bottom + graph.gap / 2
    assert max(y for _x, y in _sample_path_points(path)) == pytest.approx(apex_y)
    pill = dict(graph._layout.flow_pills)["tall-short"]
    for box in boxes.values():
        assert not _rects_overlap(_painted_pill_rect(pill, graph), box)


def test_cross_lane_adjacent_back_edge_keeps_the_sag_and_clears_sibling_cards():
    """A one-stage return into a *different* lane would descend straight
    through its own column's lower siblings if it arced, so it stays on the
    pooled lower sag below both stages."""
    nodes = (("a", Card("A")), ("b0", Card("B0")), ("b1", Card("B1")), ("b2", Card("B2")))
    slots = (
        StageSlot("a", 0, 2),
        StageSlot("b0", 1, 0),
        StageSlot("b1", 1, 1),
        StageSlot("b2", 1, 2),
    )
    edges = (FlowEdge("b0-a", "b0", "a", "back", "redo"),)
    graph = EventFlow(nodes, slots, edges, dom_prefix="crosslane")
    boxes = dict(graph.measure().boxes)
    path, _anchor = dict(graph._layout.wire_geometry)["b0-a"]
    points = _sample_path_points(path)
    assert points[0][0] == boxes["b0"][0]  # leaves the source's left edge, not its bottom
    assert max(y for _x, y in points) > max(y + h for _x, y, _w, h in boxes.values())
    for card_id, box in boxes.items():
        for point in points:
            assert not _point_inside_box(point, box), (card_id, point)
    _assert_pill_bounds_inside(graph)


def test_same_stage_back_wires_loop_left_and_right_without_overlapping_cards():
    nodes = (("a", Card("A")), ("b", Card("B")), ("c", Card("C")))
    slots = (StageSlot("a", 0, 0), StageSlot("b", 0, 1), StageSlot("c", 0, 2))
    graph = EventFlow(
        nodes,
        slots,
        (
            FlowEdge("b-a", "b", "a", "back", "retry"),
            FlowEdge("a-c", "a", "c", "back", "resume"),
        ),
        dom_prefix="loops",
    )
    boxes = tuple(box for _card_id, box in graph.measure().boxes)
    pills = dict(graph._layout.flow_pills)
    left_pill = pills["b-a"]
    right_pill = pills["a-c"]
    left_of_cards = min(box[0] for box in boxes)
    right_of_cards = max(box[0] + box[2] for box in boxes)
    assert left_pill[0] + left_pill[2] <= left_of_cards
    assert right_pill[0] >= right_of_cards
    for box in boxes:
        assert not _rects_overlap(left_pill, box)
        assert not _rects_overlap(right_pill, box)
    _assert_pill_bounds_inside(graph)


def test_multiple_same_side_c_loops_pack_into_disjoint_tracks():
    nodes = (("a", Card("A")), ("b", Card("B")), ("c", Card("C")))
    slots = (StageSlot("a", 0, 0), StageSlot("b", 0, 1), StageSlot("c", 0, 2))
    graph = EventFlow(
        nodes,
        slots,
        (
            FlowEdge("b-a", "b", "a", "back", "retry"),
            FlowEdge("c-a", "c", "a", "back", "restart"),
        ),
        dom_prefix="stacked",
    )
    boxes = tuple(box for _card_id, box in graph.measure().boxes)
    pills = dict(graph._layout.flow_pills)
    first_pill = pills["b-a"]
    second_pill = pills["c-a"]
    assert not _rects_overlap(first_pill, second_pill)
    for box in boxes:
        assert not _rects_overlap(first_pill, box)
        assert not _rects_overlap(second_pill, box)
    _assert_pill_bounds_inside(graph)


def test_thick_edge_style_widths_stay_inside_the_measured_canvas():
    nodes = (("a", Card("A")), ("b", Card("B")), ("c", Card("C")))
    slots = (StageSlot("a", 0, 0), StageSlot("b", 1, 0), StageSlot("c", 2, 0))
    styles = {
        "forward": EdgeStyle("#000000", width=12.0),
        "skip": EdgeStyle("#000000", width=18.0, dash=(5.0, 3.0)),
        "back": EdgeStyle("#000000", width=24.0, dash=(2.0, 3.0)),
    }
    graph = EventFlow(
        nodes,
        slots,
        (
            FlowEdge("a-b", "a", "b", "forward"),
            FlowEdge("b-c", "b", "c", "forward"),
            FlowEdge("a-c", "a", "c", "skip", "jump"),
            FlowEdge("c-a", "c", "a", "back", "retry"),
        ),
        styles=styles,  # ty: ignore[invalid-argument-type]
        dom_prefix="thick",
    )
    measured = graph.measure()
    _assert_pill_bounds_inside(graph)
    wires_by_id = {wire.id: wire for wire in graph.wires}
    for wire_id, (path_d, _anchor) in graph._layout.wire_geometry:
        half = styles[cast(EdgeKind, wires_by_id[wire_id].kind)].width / 2
        for x, y in _path_points(path_d):
            assert x - half >= -1e-6
            assert x + half <= measured.width + 1e-6
            assert y - half >= -1e-6
            assert y + half <= measured.height + 1e-6


def test_back_sag_clears_a_taller_intervening_stage_card():
    """A back edge's sag must clear every stage it spans, not just its own two boxes."""
    tall = Card(
        "Middle",
        content=(
            TextBlock("one"),
            TextBlock("two"),
            TextBlock("three"),
            TextBlock("four"),
            TextBlock("five"),
        ),
    )
    nodes = (("start", Card("Start")), ("middle", tall), ("end", Card("End")))
    slots = (StageSlot("start", 0, 0), StageSlot("middle", 1, 0), StageSlot("end", 2, 0))
    graph = EventFlow(
        nodes,
        slots,
        (FlowEdge("end-start", "end", "start", "back", "retry"),),
        dom_prefix="span",
    )
    boxes = dict(graph.measure().boxes)
    middle_box = boxes["middle"]
    (path_d, _anchor) = dict(graph._layout.wire_geometry)["end-start"]
    points = _path_points(path_d)
    pill = dict(graph._layout.flow_pills)["end-start"]
    for box in boxes.values():
        for point in points:
            assert not _point_inside_box(point, box)
        assert not _rects_overlap(pill, box)
    # The taller intervening card is the binding constraint, not the wire's
    # own shorter endpoints: prove the sag actually reaches past it.
    corridor_y = max(y for _x, y in points)
    assert corridor_y > middle_box[1] + middle_box[3]
    _assert_pill_bounds_inside(graph)


def test_stacked_back_tracks_clear_a_taller_intervening_lane():
    """Packed offsets stack on top of a per-wire span bound, never inside it."""
    tall = Card(
        "B1",
        content=(
            TextBlock("one"),
            TextBlock("two"),
            TextBlock("three"),
            TextBlock("four"),
            TextBlock("five"),
        ),
    )
    nodes = (("a", Card("A")), ("b0", Card("B0")), ("b1", tall), ("c", Card("C")))
    slots = (
        StageSlot("a", 0, 0),
        StageSlot("b0", 1, 0),
        StageSlot("b1", 1, 1),
        StageSlot("c", 2, 0),
    )
    graph = EventFlow(
        nodes,
        slots,
        (
            FlowEdge("c-a", "c", "a", "back", "retry"),
            FlowEdge("b0-a", "b0", "a", "back", "reset"),
        ),
        dom_prefix="stack",
    )
    boxes = dict(graph.measure().boxes)
    wire_geometry = dict(graph._layout.wire_geometry)
    pills = dict(graph._layout.flow_pills)
    for wire_id in ("c-a", "b0-a"):
        points = _path_points(wire_geometry[wire_id][0])
        pill = pills[wire_id]
        for box in boxes.values():
            for point in points:
                assert not _point_inside_box(point, box)
            assert not _rects_overlap(pill, box)
    assert not _rects_overlap(pills["c-a"], pills["b0-a"])
    _assert_pill_bounds_inside(graph)


def test_positive_stage_inset_rejects_labeled_c_loop_stroke_entering_neighbor_card():
    nodes = (("a0", Card("A0")), ("a1", Card("A1")), ("b0", Card("B0")))
    slots = (
        StageSlot("a0", 0, 0),
        StageSlot("a1", 0, 1),
        StageSlot("b0", 1, 0),
    )
    edges = (
        FlowEdge("forward", "a0", "b0", "forward"),
        FlowEdge("loop", "a0", "a1", "back", "retry authorization after hold"),
    )
    with pytest.raises(
        SpecError,
        match=r"Graph\.layer_gap must be at least .* between stage 0 and stage 1 .*but is 44px",
    ):
        EventFlow(nodes, slots, edges, stage_inset=14, stage_gap=44)


def test_same_stage_c_loop_pill_rejected_when_wider_than_an_explicit_stage_gap_at_interior_stage():
    nodes = (("s", Card("S")), ("p", Card("P")), ("q", Card("Q")))
    slots = (StageSlot("s", 0, 0), StageSlot("p", 1, 0), StageSlot("q", 1, 1))
    edges = (FlowEdge("q-p", "q", "p", "back", "retry payment"),)
    # A lone left-loop pool has no opposing occupant, so it may touch its own
    # stage boundary exactly: offset(61.4) + painted half(51.4) = 112.8.
    # Omitting `stage_gap` would always derive enough room, so this must
    # pass an explicit, deliberately insufficient gap to trigger rejection.
    graph = EventFlow(nodes, slots, edges, dom_prefix="ok", stage_gap=113)
    _assert_pill_bounds_inside(graph)
    with pytest.raises(
        SpecError,
        match=re.escape(
            "Graph.layer_gap must be at least 112.8px between stage 0 and stage 1 but is 112px"
        ),
    ):
        EventFlow(nodes, slots, edges, dom_prefix="long", stage_gap=112)


def test_same_stage_c_loop_exterior_pool_ignores_the_stage_gap_bound():
    """The outermost pool (first stage's left loop) has open canvas, not a neighbor."""
    nodes = (("p", Card("P")), ("q", Card("Q")), ("s", Card("S")))
    slots = (StageSlot("p", 0, 0), StageSlot("q", 0, 1), StageSlot("s", 1, 0))
    graph = EventFlow(
        nodes,
        slots,
        (FlowEdge("q-p", "q", "p", "back", "retry payment"),),
        dom_prefix="ext",
    )
    _assert_pill_bounds_inside(graph)


def test_same_stage_c_loop_accumulated_tracks_exact_boundary_and_rejection():
    """Two 5-char-labeled tracks in one interior pool reach exactly 120px."""

    def build(stage_gap: int) -> Graph:
        nodes = (("s", Card("S")), ("p", Card("P")), ("q", Card("Q")), ("r", Card("R")))
        slots = (
            StageSlot("s", 0, 0),
            StageSlot("p", 1, 0),
            StageSlot("q", 1, 1),
            StageSlot("r", 1, 2),
        )
        return EventFlow(
            nodes,
            slots,
            (
                FlowEdge("q-p", "q", "p", "back", "abcde"),
                FlowEdge("r-q", "r", "q", "back", "fghij"),
            ),
            stage_gap=stage_gap,
            dom_prefix="acc",
        )

    graph = build(120)
    pills = dict(graph._layout.flow_pills)
    assert not _rects_overlap(
        _painted_pill_rect(pills["q-p"], graph), _painted_pill_rect(pills["r-q"], graph)
    )
    _assert_pill_bounds_inside(graph)
    with pytest.raises(
        SpecError,
        match=re.escape(
            "Graph.layer_gap must be at least 120px between stage 0 and stage 1 but is 119px"
        ),
    ):
        build(119)


def _coincident_y_fixture() -> tuple[
    tuple[tuple[str, Card], ...], tuple[StageSlot, ...], tuple[FlowEdge, ...]
]:
    """A forward pill and a right-loop pill share both a src card and a paint y.

    `a` (lane 0) sources both a same-stage right loop to `e` (lane 1) and a
    forward edge to `f` (lane 1, next stage): lane rows are shared across
    every stage, so both pills' y — the average of their own lane-0/lane-1
    endpoints — land on the exact same value, without either route knowing
    the other exists.
    """
    nodes = (("a", Card("A")), ("e", Card("E")), ("f", Card("F")))
    slots = (StageSlot("a", 0, 0), StageSlot("e", 0, 1), StageSlot("f", 1, 1))
    edges = (
        FlowEdge("a-f", "a", "f", "forward", "go now"),
        FlowEdge("a-e", "a", "e", "back", "retry"),
    )
    return nodes, slots, edges


def test_default_stage_gap_keeps_a_forward_pill_and_right_loop_disjoint_at_coincident_y():
    nodes, slots, edges = _coincident_y_fixture()
    graph = EventFlow(nodes, slots, edges, dom_prefix="coin")
    # The 197px derived default comes from the exact same private planner
    # `Graph` itself validates an explicit `stage_gap` against (asserted via
    # `graph.layer_gap` and the boundary test below, not hand-derived here).
    pills = dict(graph._layout.flow_pills)
    forward_pill, loop_pill = pills["a-f"], pills["a-e"]
    assert forward_pill[1] == loop_pill[1]  # the coincident y this fixture forces
    assert graph.layer_gap == 197
    assert not _rects_overlap(
        _painted_pill_rect(forward_pill, graph), _painted_pill_rect(loop_pill, graph)
    )
    _assert_pill_bounds_inside(graph)


def test_coincident_y_fixture_explicit_boundary_passes_and_one_pixel_fails():
    nodes, slots, edges = _coincident_y_fixture()
    graph = EventFlow(nodes, slots, edges, dom_prefix="coinok", stage_gap=197)
    assert graph.layer_gap == 197
    with pytest.raises(
        SpecError,
        match=re.escape(
            "Graph.layer_gap must be at least 196.6px between stage 0 and stage 1 but is 196px"
        ),
    ):
        EventFlow(nodes, slots, edges, dom_prefix="coinbad", stage_gap=196)


def test_stage_gap_enforces_chip_gap_between_a_neighboring_stage_nub_and_a_left_loop():
    """A collapsible source's nub and the *next* stage's own left loop share a gap."""
    nodes = (("a", Card("A")), ("p", Card("P")), ("q", Card("Q")))
    slots = (StageSlot("a", 0, 0), StageSlot("p", 1, 0), StageSlot("q", 1, 1))
    edges = (FlowEdge("q-p", "q", "p", "back", "retry"),)
    # The 88px requirement comes from the exact same private planner
    # `Graph` itself validates an explicit `stage_gap` against (asserted via
    # the boundary test below, not hand-derived here).
    graph = EventFlow(nodes, slots, edges, collapsible=("a",), dom_prefix="nubloop", stage_gap=88)
    pill = dict(graph._layout.flow_pills)["q-p"]
    nub_anchor = dict(graph._layout.nub_anchors)["a"]
    assert not _rects_overlap(_nub_rect(nub_anchor), _painted_pill_rect(pill, graph))
    with pytest.raises(
        SpecError,
        match=re.escape(
            "Graph.layer_gap must be at least 88px between stage 0 and stage 1 but is 87px"
        ),
    ):
        EventFlow(nodes, slots, edges, collapsible=("a",), dom_prefix="nubloopbad", stage_gap=87)


def test_stage_gap_enforces_chip_gap_between_opposing_left_and_right_loop_pools():
    """Stage 0's right loop and stage 1's left loop occupy the same physical gap."""
    nodes = (("a", Card("A")), ("b", Card("B")), ("c", Card("C")), ("d", Card("D")))
    slots = (
        StageSlot("a", 0, 0),
        StageSlot("b", 0, 1),
        StageSlot("c", 1, 0),
        StageSlot("d", 1, 1),
    )
    # "a-b" loops right within stage 0 (dst lane > src lane); "d-c" loops left
    # within stage 1 (dst lane < src lane) — both corridors bow into the exact
    # same physical gap between stage 0 and stage 1, so their reaches add
    # rather than double (no centered forward pill claims the gap's midpoint):
    # left(60.0) + chip_gap(10) + right(60.0) = 130 exactly.
    edges = (
        FlowEdge("a-b", "a", "b", "back", "retry"),
        FlowEdge("d-c", "d", "c", "back", "retry"),
    )
    graph = EventFlow(nodes, slots, edges, dom_prefix="opp", stage_gap=130)
    pills = dict(graph._layout.flow_pills)
    assert not _rects_overlap(
        _painted_pill_rect(pills["a-b"], graph), _painted_pill_rect(pills["d-c"], graph)
    )
    with pytest.raises(
        SpecError,
        match=re.escape(
            "Graph.layer_gap must be at least 130px between stage 0 and stage 1 but is 129px"
        ),
    ):
        EventFlow(nodes, slots, edges, dom_prefix="oppbad", stage_gap=129)

    unlabeled = (
        FlowEdge("a-b", "a", "b", "back"),
        FlowEdge("d-c", "d", "c", "back"),
    )
    compact = EventFlow(
        nodes,
        slots,
        unlabeled,
        dom_prefix="opp-inset",
        stage_gap=5,
        stage_inset=14,
    )
    assert isinstance(compact.layout, Staged)
    assert compact.layer_gap + 2 * compact.layout.stage_inset == 33
    with pytest.raises(
        SpecError,
        match=re.escape(
            "Graph.layer_gap must be at least 5px between stage 0 and stage 1 "
            "with stage_inset 14px but is 4px"
        ),
    ):
        EventFlow(
            nodes,
            slots,
            unlabeled,
            dom_prefix="opp-inset-bad",
            stage_gap=4,
            stage_inset=14,
        )


def test_stage_gap_uses_the_furthest_reaching_painted_extent_for_a_thick_labeled_style():
    """A thick back stroke paints past its own pill, so the stroke half-width wins."""
    chrome = CardChrome(border_width=8)
    styles = {"back": EdgeStyle("#000000", width=140.0)}
    nodes = (
        ("s", Card("S", chrome=chrome)),
        ("p", Card("P", chrome=chrome)),
        ("q", Card("Q", chrome=chrome)),
    )
    slots = (StageSlot("s", 0, 0), StageSlot("p", 1, 0), StageSlot("q", 1, 1))
    edges = (FlowEdge("q-p", "q", "p", "back", "x"),)
    # Pill half for "x" (1 char) is only (2*8+1*11*0.6)/2 = 11.3, painted with
    # the inflated 4px halo = 15.3 — dwarfed by half the 140px stroke (70), so
    # the packed offset itself also reserves the full stroke half-width:
    # offset(80) + max(15.3, 70) = 150.
    graph = EventFlow(
        nodes,
        slots,
        edges,
        styles=styles,  # ty: ignore[invalid-argument-type]
        chrome=chrome,
        dom_prefix="thick",
        stage_gap=150,
    )
    _assert_no_wire_samples_enter_any_card(graph)
    # The drawn curve bulges far enough for its whole stroke to clear the cards.
    stage_edge = dict(graph.measure().boxes)["p"][0]
    reach = stage_edge - min(x for x, _y in _all_wire_samples(graph)["q-p"])
    assert reach == pytest.approx(70.0, abs=0.01)
    with pytest.raises(
        SpecError,
        match=re.escape(
            "Graph.layer_gap must be at least 150px between stage 0 and stage 1 but is 149px"
        ),
    ):
        EventFlow(
            nodes,
            slots,
            edges,
            styles=styles,  # ty: ignore[invalid-argument-type]
            chrome=chrome,
            dom_prefix="thickbad",
            stage_gap=149,
        )


def _all_wire_samples(graph: Graph) -> dict[str, list[tuple[float, float]]]:
    """Densely sample every wire's actual rendered curve, not just its anchors."""
    wire_geometry = dict(graph._layout.wire_geometry)
    return {
        wire_id: _sample_path_points(path_d)
        for wire_id, (path_d, _anchor) in wire_geometry.items()
    }


def _assert_no_wire_samples_enter_any_card(graph: Graph) -> None:
    """Assert every wire's densely sampled curve never enters a card's interior."""
    boxes = dict(graph.measure().boxes)
    for wire_id, points in _all_wire_samples(graph).items():
        for card_id, box in boxes.items():
            for point in points:
                assert not _point_inside_box(point, box), (
                    f"wire {wire_id!r} sample {point} enters card {card_id!r} box {box}"
                )


def test_back_sag_gated_route_clears_a_taller_intervening_card_that_a_continuous_bow_grazes():
    """The historical bug: a continuous bow only touches its corridor at one
    instant, so an intervening card positioned off that instant can still be
    grazed even though the corridor height itself clears it. Confirm the
    same boxes actually graze under the old, continuous two-cubic bow, then
    confirm the graph-integrated (gated) route no longer does.
    """
    tall = Card(
        "Middle",
        content=(
            TextBlock("one"),
            TextBlock("two"),
            TextBlock("three"),
            TextBlock("four"),
            TextBlock("five"),
            TextBlock("six"),
            TextBlock("seven"),
            TextBlock("eight"),
        ),
    )
    nodes = (
        ("start", Card("Start")),
        ("mid1", Card("Mid1")),
        ("mid2", tall),
        ("end", Card("End")),
    )
    slots = (
        StageSlot("start", 0, 0),
        StageSlot("mid1", 1, 0),
        StageSlot("mid2", 2, 0),
        StageSlot("end", 3, 0),
    )
    graph = EventFlow(
        nodes, slots, (FlowEdge("end-start", "end", "start", "back", "retry"),), dom_prefix="graze"
    )
    boxes = dict(graph.measure().boxes)
    (path_d, _anchor) = dict(graph._layout.wire_geometry)["end-start"]

    # The fixed, graph-integrated route: no sampled point enters any card.
    for card_id, box in boxes.items():
        for point in _sample_path_points(path_d):
            assert not _point_inside_box(point, box), (
                f"gated sample {point} enters {card_id!r} box {box}"
            )
    _assert_pill_bounds_inside(graph)

    # The old, continuous bow (no gates) computed from the same resolved
    # boxes and bound: proves the graze this fix eliminates was real, not
    # a hypothetical worst case.
    low_stage, high_stage = 0, 3
    slot_by_id = {slot.card_id: slot for slot in slots}
    bottom = max(
        _stage_vertical_extents(boxes, slot_by_id)[stage][1]
        for stage in range(low_stage, high_stage + 1)
    )
    pure = route_back_sag(boxes["end"], boxes["start"], offset=24, bound=bottom)
    pure_hits = [
        point
        for point in _sample_path_points(pure.path)
        if _point_inside_box(point, boxes["mid2"])
    ]
    assert pure_hits, "expected the continuous bow to graze the tall intervening card"


def test_skip_bow_gated_route_clears_unequal_height_intervening_cards():
    """A skip's gated route stays clear even when an early intervening card
    towers over its later, shorter siblings.
    """
    tall = Card(
        "Tall",
        content=(
            TextBlock("one"),
            TextBlock("two"),
            TextBlock("three"),
            TextBlock("four"),
            TextBlock("five"),
            TextBlock("six"),
            TextBlock("seven"),
            TextBlock("eight"),
        ),
    )
    nodes = (
        ("start", Card("Start")),
        ("mid1", tall),
        ("mid2", Card("Mid2")),
        ("end", Card("End")),
    )
    slots = (
        StageSlot("start", 0, 0),
        StageSlot("mid1", 1, 0),
        StageSlot("mid2", 2, 0),
        StageSlot("end", 3, 0),
    )
    graph = EventFlow(
        nodes, slots, (FlowEdge("start-end", "start", "end", "skip", "jump"),), dom_prefix="sgraze"
    )
    _assert_no_wire_samples_enter_any_card(graph)
    _assert_pill_bounds_inside(graph)


def test_multiple_packed_tracks_gated_routes_clear_every_card_and_stay_disjoint():
    """Two packed back tracks around an unequal-height intervening lane: every
    wire's actual curve must clear every card, and their pills must stay
    disjoint from each other and from every card, at every packed offset.
    """
    tall = Card(
        "B1",
        content=(
            TextBlock("one"),
            TextBlock("two"),
            TextBlock("three"),
            TextBlock("four"),
            TextBlock("five"),
        ),
    )
    nodes = (("a", Card("A")), ("b0", Card("B0")), ("b1", tall), ("c", Card("C")))
    slots = (
        StageSlot("a", 0, 0),
        StageSlot("b0", 1, 0),
        StageSlot("b1", 1, 1),
        StageSlot("c", 2, 0),
    )
    graph = EventFlow(
        nodes,
        slots,
        (
            FlowEdge("c-a", "c", "a", "back", "retry"),
            FlowEdge("b0-a", "b0", "a", "back", "reset"),
        ),
        dom_prefix="packed",
    )
    _assert_no_wire_samples_enter_any_card(graph)
    pills = dict(graph._layout.flow_pills)
    assert not _rects_overlap(pills["c-a"], pills["b0-a"])
    _assert_pill_bounds_inside(graph)


def test_pooled_back_tracks_share_one_datum_across_different_stage_subsets():
    """Two back wires in the same pool span different stage subsets with
    distinct extrema: one skips the tall intervening stage entirely, the
    other spans it. Pooling both to one shared bottom base — not each
    wire's own narrower span — keeps `_flow_offsets`'s packed spacing
    honest: the deep-spanning wire is declared *first* (the smaller
    offset) and the shallow-spanning wire *second* (the larger offset),
    so a per-wire base would shrink their actual separation below what
    the pool's offsets were built to guarantee, even though every stage
    gap here is the tightest the public API itself allows.
    """
    tall = Card(
        "B1",
        content=(
            TextBlock("one"),
            TextBlock("two"),
            TextBlock("three"),
            TextBlock("four"),
            TextBlock("five"),
        ),
    )
    nodes = (("a", Card("A")), ("b", tall), ("c", Card("C")), ("d", Card("D")), ("e", Card("E")))
    slots = (
        StageSlot("a", 0, 0),
        StageSlot("b", 1, 0),
        StageSlot("c", 2, 0),
        StageSlot("d", 3, 0),
        StageSlot("e", 4, 0),
    )
    edges = (
        # Declared first (smaller offset): spans stages 1-3, so its own
        # span includes the tall stage-1 card.
        FlowEdge("d-b", "d", "b", "back", "retry"),
        # Declared second (larger offset): spans stages 2-4 only, so its
        # own span never touches the tall stage-1 card; it reaches back two
        # stages because a same-lane one-stage return would arc under its
        # own row instead of joining this sag pool.
        FlowEdge("e-c", "e", "c", "back", "reset"),
    )
    # A "public small gap": the narrowest stage_gap the public API itself
    # derives as sufficient, re-applied explicitly instead of left implicit.
    derived = EventFlow(nodes, slots, edges, dom_prefix="poolgap")
    graph = EventFlow(nodes, slots, edges, dom_prefix="poolgap", stage_gap=derived.layer_gap)
    _assert_no_wire_samples_enter_any_card(graph)
    _assert_every_painted_pill_pair_disjoint(graph)
    wire_geometry = dict(graph._layout.wire_geometry)
    pills = dict(graph._layout.flow_pills)
    assert not _rects_overlap(pills["d-b"], pills["e-c"])
    assert wire_geometry["d-b"][1][1] != wire_geometry["e-c"][1][1]
    # Packed `_flow_offsets` spacing is +28; per-wire bases inverted it.
    assert wire_geometry["e-c"][1][1] - wire_geometry["d-b"][1][1] == 28.0
    _assert_pill_bounds_inside(graph)


def _left_anchor(box: tuple[float, float, float, float]) -> tuple[float, float]:
    x, y, _width, height = box
    return (float(x), y + height / 2)


def _right_anchor(box: tuple[float, float, float, float]) -> tuple[float, float]:
    x, y, width, height = box
    return (float(x + width), y + height / 2)


def _assert_horizontal_destination_tangent(
    points: list[tuple[float, float]], dst_anchor: tuple[float, float]
) -> None:
    """A route's final approach into its destination anchor is (near-)flat.

    Every gated route's last real segment either is a straight horizontal
    line into the anchor (a trailing stage-edge run) or a cubic whose own
    final control point shares the anchor's own y — so its last sampled
    point before the anchor itself sits far closer to the anchor's own y
    than its x, proving a horizontal, not oblique, arrival.
    """
    dst_x, dst_y = dst_anchor
    assert points[-1] == pytest.approx((dst_x, dst_y))
    prev_x, prev_y = points[-2]
    if (prev_x, prev_y) == pytest.approx((dst_x, dst_y)):
        prev_x, prev_y = points[-3]
    assert abs(prev_y - dst_y) < 0.5
    assert abs(prev_x - dst_x) > abs(prev_y - dst_y)


def _assert_flow_geometry_gated_at_stage_edges(
    graph: Graph, wire_dst_anchors: dict[str, tuple[float, float]]
) -> None:
    """Assert every universal stage-gate guarantee for a graph's flow wires.

    No sampled curve point enters any card or any collapsible card's nub,
    no pill overlaps any card, any nub, or any other pill, every wire
    arrives at its own destination anchor with a horizontal tangent, and
    every pill sits fully inside the measured canvas.
    """
    boxes = dict(graph.measure().boxes)
    nub_boxes = {
        card_id: (nx, ny - 9.0, 18.0, 18.0)
        for card_id, (nx, ny, _side) in graph._layout.nub_anchors
    }
    pills = dict(graph._layout.flow_pills)
    for wire_id, points in _all_wire_samples(graph).items():
        for card_id, box in boxes.items():
            for point in points:
                assert not _point_inside_box(point, box), (
                    f"wire {wire_id!r} sample {point} enters card {card_id!r} box {box}"
                )
        for nub_owner, nub in nub_boxes.items():
            for point in points:
                assert not _point_inside_box(point, nub), (
                    f"wire {wire_id!r} sample {point} enters {nub_owner!r}'s nub {nub}"
                )
        _assert_horizontal_destination_tangent(points, wire_dst_anchors[wire_id])
    pill_ids = list(pills)
    for index, wire_id in enumerate(pill_ids):
        pill = pills[wire_id]
        for box in boxes.values():
            assert not _rects_overlap(pill, box)
        for nub in nub_boxes.values():
            assert not _rects_overlap(pill, nub)
        for other_id in pill_ids[index + 1 :]:
            assert not _rects_overlap(pill, pills[other_id])
    _assert_pill_bounds_inside(graph)


def test_right_c_loop_pill_clears_same_stage_collapsible_nubs():
    nodes = (
        ("source", Card("Source")),
        ("collapsible", Card("Collapsible")),
        ("destination", Card("Destination")),
    )
    slots = (
        StageSlot("source", 0, 0),
        StageSlot("collapsible", 0, 1),
        StageSlot("destination", 0, 2),
    )
    graph = EventFlow(
        nodes,
        slots,
        (FlowEdge("loop", "source", "destination", "back", "retry"),),
        collapsible=("collapsible",),
        dom_prefix="nub-loop",
    )
    measured = graph.measure()
    boxes = dict(measured.boxes)
    right_nubs = [
        (nx, ny - 9.0, 18.0, 18.0)
        for _card_id, (nx, ny, side) in graph._layout.nub_anchors
        if side == "right"
    ]
    pill = dict(graph._layout.flow_pills)["loop"]
    assert right_nubs
    for nub in right_nubs:
        assert not _rects_overlap(pill, nub)
    for x, y, width, height in boxes.values():
        assert 0 <= x <= x + width <= measured.width
        assert 0 <= y <= y + height <= measured.height
    for points in _all_wire_samples(graph).values():
        for x, y in points:
            assert 0 <= x <= measured.width
            assert 0 <= y <= measured.height
    _assert_flow_geometry_gated_at_stage_edges(
        graph, {"loop": _right_anchor(boxes["destination"])}
    )


def test_forward_and_skip_gated_routes_clear_a_wider_source_stage_sibling():
    """A forward or skip wire's source card can be far narrower than a
    sibling sharing its own stage on another lane. Without a flat run out
    to the stage's own outer edge first, the route's curve — still inside
    that stage's occupied column — drifts toward the destination's own
    height and grazes the wider sibling long before reaching the physical
    inter-stage gap.
    """
    wide = Card("Wide", width=280)
    narrow = Card("Narrow", width=60)
    midf = Card("MidF")
    end = Card("End")
    nodes = (("wide", wide), ("narrow", narrow), ("midf", midf), ("end", end))
    slots = (
        StageSlot("wide", 0, 0),
        StageSlot("narrow", 0, 1),
        StageSlot("midf", 1, 0),
        StageSlot("end", 2, 0),
    )
    graph = EventFlow(
        nodes,
        slots,
        (
            FlowEdge("narrow-midf", "narrow", "midf", "forward", "go"),
            FlowEdge("narrow-end", "narrow", "end", "skip", "jump"),
        ),
        collapsible=("wide",),
        dom_prefix="wsib",
    )
    boxes = dict(graph.measure().boxes)
    _assert_flow_geometry_gated_at_stage_edges(
        graph,
        {
            "narrow-midf": _left_anchor(boxes["midf"]),
            "narrow-end": _left_anchor(boxes["end"]),
        },
    )

    # Confirm the graze this fix eliminates was real: reconstruct the prior
    # (gated-but-not-edge-anchored) shape from the same resolved boxes and
    # prove it actually enters the wide sibling.
    wide_box = boxes["wide"]
    pure_forward = route_across(boxes["narrow"], boxes["midf"])
    forward_hits = [
        point
        for point in _sample_path_points(pure_forward.path)
        if _point_inside_box(point, wide_box)
    ]
    assert forward_hits, "expected the ungated forward cubic to graze the wider sibling"
    pure_skip = route_skip_bow(boxes["narrow"], boxes["end"], offset=24, bound=wide_box[1])
    skip_hits = [
        point
        for point in _sample_path_points(pure_skip.path)
        if _point_inside_box(point, wide_box)
    ]
    assert skip_hits, "expected the ungated skip bow to graze the wider sibling"


def test_back_gated_route_clears_a_wider_destination_stage_sibling():
    """A back wire's destination card can be far narrower than a sibling
    sharing its own stage on another lane. The sag's final approach must
    reach the stage's own outer edge before turning in, or it grazes the
    wider sibling while still inside that stage's occupied column.
    """
    narrow = Card("Narrow", width=60)
    wide = Card("Wide", width=280)
    mid = Card("Mid")
    src = Card("Src")
    nodes = (("narrow", narrow), ("wide", wide), ("mid", mid), ("src", src))
    slots = (
        StageSlot("narrow", 0, 0),
        StageSlot("wide", 0, 1),
        StageSlot("mid", 1, 0),
        StageSlot("src", 2, 0),
    )
    graph = EventFlow(
        nodes,
        slots,
        (FlowEdge("src-narrow", "src", "narrow", "back", "retry"),),
        collapsible=("wide",),
        dom_prefix="bsib",
    )
    boxes = dict(graph.measure().boxes)
    _assert_flow_geometry_gated_at_stage_edges(
        graph, {"src-narrow": _right_anchor(boxes["narrow"])}
    )

    wide_box = boxes["wide"]
    slot_by_id = {slot.card_id: slot for slot in slots}
    stage_extents = _stage_extents(boxes, slot_by_id)
    src_gate = _stage_gap_midpoint(stage_extents, 1, 2)
    dst_gate = _stage_gap_midpoint(stage_extents, 0, 1)
    gated_no_edges = route_back_sag(
        boxes["src"],
        boxes["narrow"],
        offset=24,
        bound=wide_box[1] + wide_box[3],
        src_gate=src_gate,
        dst_gate=dst_gate,
    )
    hits = [
        point
        for point in _sample_path_points(gated_no_edges.path)
        if _point_inside_box(point, wide_box)
    ]
    assert hits, "expected the edge-less gated sag to still graze the wider sibling"


def test_c_loop_gated_route_clears_a_wider_intervening_lane_sibling():
    """A same-stage back loop's own two endpoints can both be far narrower
    than a third card sharing the same stage between them on another
    lane. Both endpoint runs must reach the stage's own outer edge before
    the turning cubic, whose own hull must then stay entirely outside it.
    """
    a = Card("A", width=60)
    wide = Card("Wide", width=280)
    b = Card("B", width=60)
    nxt = Card("Next")
    nodes = (("a", a), ("wide", wide), ("b", b), ("nxt", nxt))
    slots = (
        StageSlot("a", 0, 0),
        StageSlot("wide", 0, 1),
        StageSlot("b", 0, 2),
        StageSlot("nxt", 1, 0),
    )
    graph = EventFlow(
        nodes,
        slots,
        (FlowEdge("a-b", "a", "b", "back", "loop"),),
        dom_prefix="csib",
    )
    boxes = dict(graph.measure().boxes)
    _assert_flow_geometry_gated_at_stage_edges(graph, {"a-b": _right_anchor(boxes["b"])})

    wide_box = boxes["wide"]
    corridor = boxes["wide"][0] + boxes["wide"][2] + 24
    sx, sy = _right_anchor(boxes["a"])
    dx, dy = _right_anchor(boxes["b"])
    old_path = f"M{sx:g},{sy:g} C{corridor:g},{sy:g} {corridor:g},{dy:g} {dx:g},{dy:g}"
    hits = [point for point in _sample_path_points(old_path) if _point_inside_box(point, wide_box)]
    assert hits, "expected the old single-cubic loop to graze the wider intervening sibling"


def test_two_thick_same_side_loops_keep_their_painted_stroke_corridors_disjoint():
    """Two thick-stroked back loops sharing one pool must clear each other by
    their real painted stroke width, not just their small label pill.

    Both labels are 2 characters (nominal pill half-width only 14.6px), but
    the custom 60px-wide back stroke paints 30px on either side of its own
    corridor — far past that nominal pill. Packing tracks by nominal extent
    alone would let the two thick strokes overlap by ~21px; painted-extent
    packing keeps them exactly one `chip_gap` apart instead.
    """
    nodes = (("a", Card("A")), ("b", Card("B")), ("c", Card("C")))
    slots = (StageSlot("a", 0, 0), StageSlot("b", 0, 1), StageSlot("c", 0, 2))
    styles = {"back": EdgeStyle("#000000", width=60.0)}
    edges = (
        FlowEdge("b-a", "b", "a", "back", "r1"),
        FlowEdge("c-a", "c", "a", "back", "r2"),
    )
    graph = EventFlow(
        nodes,
        slots,
        edges,
        styles=styles,  # ty: ignore[invalid-argument-type]
        dom_prefix="thickloop",
    )
    wire_geometry = dict(graph._layout.wire_geometry)
    stroke_half = 30.0  # custom back style width(60)/2
    corridor_first = wire_geometry["b-a"][1][0]
    corridor_second = wire_geometry["c-a"][1][0]
    # |100 - 30| = 70 == 2*stroke_half(60) + chip_gap(10): exactly one
    # chip_gap of real clearance between the two painted stroke corridors.
    assert abs(corridor_first - corridor_second) >= 2 * stroke_half + graph.chrome.chip_gap
    # The drawn curves stop short of those corridors, so measure them too.
    stage_edge = min(box[0] for _card_id, box in graph.measure().boxes)
    reach_first, reach_second = (
        stage_edge - min(x for x, _y in samples) for samples in _all_wire_samples(graph).values()
    )
    assert reach_second - reach_first > 2 * stroke_half
    pills = dict(graph._layout.flow_pills)
    assert not _rects_overlap(
        _painted_pill_rect(pills["b-a"], graph), _painted_pill_rect(pills["c-a"], graph)
    )
    _assert_no_wire_samples_enter_any_card(graph)
    _assert_pill_bounds_inside(graph)


def test_equal_height_crossing_forward_pills_pack_apart_in_the_same_gap():
    """Two forward wires crossing the same physical gap can land on the
    exact same anchor: they share a source stage (the same gap-midpoint x,
    `route_across`'s fixed anchor) and their lanes swap symmetrically, so
    the averaged endpoint y is identical too. Declaration order must still
    stack them into two distinct, visible pills, keeping the shared x.
    """
    nodes = (("a", Card("A")), ("b", Card("B")), ("c", Card("C")), ("d", Card("D")))
    slots = (
        StageSlot("a", 0, 0),
        StageSlot("b", 0, 1),
        StageSlot("c", 1, 0),
        StageSlot("d", 1, 1),
    )
    edges = (
        FlowEdge("a-d", "a", "d", "forward", "aaa"),
        FlowEdge("b-c", "b", "c", "forward", "bbb"),
    )
    graph = EventFlow(nodes, slots, edges, dom_prefix="cross", stage_gap=80)

    # Prove the *original* anchors this fixture forces are truly identical,
    # independent of any packing, by re-deriving each raw route the exact
    # way `_flow_route`'s forward branch does.
    boxes = dict(graph.measure().boxes)
    slot_by_id = {slot.card_id: slot for slot in slots}
    stage_extents = _stage_extents(boxes, slot_by_id)
    raw_ad = route_across(
        boxes["a"], boxes["d"], src_edge=stage_extents[0][1], dst_edge=stage_extents[1][0]
    )
    raw_bc = route_across(
        boxes["b"], boxes["c"], src_edge=stage_extents[0][1], dst_edge=stage_extents[1][0]
    )
    assert raw_ad.label_anchor == raw_bc.label_anchor

    pills = dict(graph._layout.flow_pills)
    first_pill, second_pill = pills["a-d"], pills["b-c"]
    assert first_pill != second_pill
    assert first_pill[0] == second_pill[0]  # gap-midpoint x is untouched by packing
    assert first_pill[2] == second_pill[2]  # identical labels' widths, for a clean diagonal check
    # Declared first, "a-d" is never shifted; "b-c" shifts by exactly one
    # pill height plus one chip_gap to clear it.
    assert second_pill[1] - first_pill[1] == first_pill[3] + graph.chrome.chip_gap
    assert not _rects_overlap(first_pill, second_pill)

    wire_geometry = dict(graph._layout.wire_geometry)
    first_anchor_x = first_pill[0] + first_pill[2] / 2
    first_anchor_y = first_pill[1] + first_pill[3] / 2
    assert wire_geometry["a-d"][1] == (first_anchor_x, first_anchor_y)
    assert wire_geometry["b-c"][1][1] == second_pill[1] + second_pill[3] / 2

    wires_by_id = {wire.id: wire for wire in graph.wires}
    assert wires_by_id["a-d"].label != wires_by_id["b-c"].label
    _assert_pill_bounds_inside(graph)


def _assert_every_painted_pill_pair_disjoint(graph: Graph) -> None:
    """Assert every two rendered flow pills' painted (border-expanded) rects
    are pairwise disjoint, across every wire kind in one graph at once."""
    pills = list(graph._layout.flow_pills)
    for i, (_id_a, rect_a) in enumerate(pills):
        for _id_b, rect_b in pills[i + 1 :]:
            assert not _rects_overlap(
                _painted_pill_rect(rect_a, graph), _painted_pill_rect(rect_b, graph)
            )


def test_thick_pill_border_forces_touching_forward_pills_apart():
    """`_pack_forward_pills` compares *painted* rects, not nominal ones: two
    forward pills that only nominally touch (a zero-width shared edge, not
    a real overlap) still collide once each pill's own border halo is
    added, and must be packed apart exactly like a real overlap would be.
    Comparing bare nominal rects (the pre-fix behavior) would have found
    this pair already disjoint and left them touching border-to-border.
    """
    chrome = CardChrome(border_width=2)
    slot_by_id = {
        "a": StageSlot("a", 0, 0),
        "b": StageSlot("b", 1, 0),
        "c": StageSlot("c", 0, 1),
        "d": StageSlot("d", 1, 1),
    }
    wires = (
        Wire("w1", "a", "b", label="x", kind="forward"),
        Wire("w2", "c", "d", label="y", kind="forward"),
    )
    routes = {
        "w1": Route("M0,0", (10.0, 5.0), (0.0, 0.0, 0.0, 0.0)),
        "w2": Route("M0,0", (10.0, 15.0), (0.0, 0.0, 0.0, 0.0)),
    }
    pills = {
        "w1": (0.0, 0.0, 20.0, 10.0),
        "w2": (0.0, 10.0, 20.0, 10.0),
    }
    assert not _rects_intersect(pills["w1"], pills["w2"])  # nominally already disjoint
    packed_routes, packed_pills = _pack_forward_pills(wires, routes, pills, slot_by_id, chrome)
    assert packed_pills["w1"] == pills["w1"]  # declared first, never moves
    assert packed_pills["w2"] == (0.0, 30.0, 20.0, 10.0)  # shifted one step past the touch
    halo = chrome.border_width / 2
    assert not _rects_intersect(
        _model_painted_pill_rect(packed_pills["w1"], halo),
        _model_painted_pill_rect(packed_pills["w2"], halo),
    )
    assert packed_routes["w2"].label_anchor == (10.0, 35.0)


def test_three_coincident_forward_pills_pack_around_a_same_gap_back_pill():
    """Non-forward obstacles are seeded once, up front, from every labeled
    non-forward wire regardless of declaration order: a same-gap back pill
    that happens to sit exactly where pure forward-vs-forward stacking
    would otherwise land the third pill must still push it one slot
    further, even though the back wire is declared last.
    """
    chrome = CardChrome(border_width=2)
    slot_by_id = {
        "a": StageSlot("a", 0, 0),
        "b": StageSlot("b", 1, 0),
        "c": StageSlot("c", 0, 1),
        "d": StageSlot("d", 1, 1),
        "e": StageSlot("e", 0, 2),
        "f": StageSlot("f", 1, 2),
    }
    wires = (
        Wire("fwd1", "a", "b", label="p1", kind="forward"),
        Wire("fwd2", "c", "d", label="p2", kind="forward"),
        Wire("fwd3", "e", "f", label="p3", kind="forward"),
        Wire("blocker", "b", "a", label="retry", kind="back"),
    )
    routes = {
        "fwd1": Route("M0,0", (10.0, 5.0), (0.0, 0.0, 0.0, 0.0)),
        "fwd2": Route("M0,0", (10.0, 5.0), (0.0, 0.0, 0.0, 0.0)),
        "fwd3": Route("M0,0", (10.0, 5.0), (0.0, 0.0, 0.0, 0.0)),
        "blocker": Route("M0,0", (10.0, 45.0), (0.0, 0.0, 0.0, 0.0)),
    }
    pills = {
        "fwd1": (0.0, 0.0, 20.0, 10.0),
        "fwd2": (0.0, 0.0, 20.0, 10.0),
        "fwd3": (0.0, 0.0, 20.0, 10.0),
        "blocker": (0.0, 40.0, 20.0, 10.0),
    }
    packed_routes, packed_pills = _pack_forward_pills(wires, routes, pills, slot_by_id, chrome)
    assert packed_pills["fwd1"] == (0.0, 0.0, 20.0, 10.0)
    assert packed_pills["fwd2"] == (0.0, 20.0, 20.0, 10.0)
    # Pure forward-vs-forward stacking alone would land "fwd3" at y=40,
    # exactly where the declared-last back pill already sits.
    assert packed_pills["fwd3"] == (0.0, 60.0, 20.0, 10.0)
    halo = chrome.border_width / 2
    all_rects = [
        packed_pills["fwd1"],
        packed_pills["fwd2"],
        packed_pills["fwd3"],
        packed_pills["blocker"],
    ]
    assert packed_pills["blocker"] == pills["blocker"]  # never a forward pill, never moves
    for i, rect_a in enumerate(all_rects):
        for rect_b in all_rects[i + 1 :]:
            assert not _rects_intersect(
                _model_painted_pill_rect(rect_a, halo), _model_painted_pill_rect(rect_b, halo)
            )
    assert packed_routes["fwd3"].label_anchor == (10.0, 65.0)


def test_every_painted_pill_pair_stays_disjoint_across_mixed_wire_kinds():
    """One graph with a coincident-crossing forward pair, a same-stage back
    loop, and a skip bow: every rendered pill's painted rect must clear
    every other one, whichever kind produced it."""
    nodes = (
        ("a", Card("A")),
        ("b", Card("B")),
        ("c", Card("C")),
        ("d", Card("D")),
        ("e", Card("E")),
    )
    slots = (
        StageSlot("a", 0, 0),
        StageSlot("b", 0, 1),
        StageSlot("c", 1, 0),
        StageSlot("d", 1, 1),
        StageSlot("e", 2, 0),
    )
    edges = (
        FlowEdge("a-d", "a", "d", "forward", "aaa"),
        FlowEdge("b-c", "b", "c", "forward", "bbb"),
        FlowEdge("b-a", "b", "a", "back", "loop"),
        FlowEdge("a-e", "a", "e", "skip", "skip"),
    )
    graph = EventFlow(nodes, slots, edges, dom_prefix="mix", stage_gap=200)
    assert len(graph._layout.flow_pills) == 4
    _assert_every_painted_pill_pair_disjoint(graph)
    _assert_no_wire_samples_enter_any_card(graph)
    _assert_pill_bounds_inside(graph)


def test_flow_wire_paths_render_before_every_pill_group_in_the_svg():
    """No later path can visually paint over an earlier pill: every flow
    wire's <path> lands before every flow wire's pill <g>, regardless of
    wire declaration order.
    """
    graph = _flow(
        FlowEdge("a-b", "a", "b", "forward", "go"),
        FlowEdge("b-a", "b", "a", "back", "retry"),
    )
    html = graph.as_raw_html()
    svg = html[: html.index("</svg>")]
    last_path_index = svg.rindex("<path ")
    pill_group_indices = [
        svg.index(f'<g id="{pill_dom_id}">')
        for pill_dom_id in graph._compiled.pill_dom_ids.values()
    ]
    assert len(pill_group_indices) == 2  # both flow wires are labeled here
    assert all(last_path_index < index for index in pill_group_indices)


def test_collapse_and_injected_hides_set_display_none_on_both_path_and_pill_groups():
    """A wire hidden by either a derived collapse rule or an injected
    `StateRule.hide_wires` entry must vanish entirely: the rendered CSS
    must target both its path group and its pill group, or the pill would
    be left floating with no wire drawn underneath it.
    """
    graph = Graph(
        (("a", Card("A")), ("b", Card("B")), ("c", Card("C"))),
        Staged((StageSlot("a", 0, 0), StageSlot("b", 1, 0), StageSlot("c", 0, 1))),
        wires=(
            Wire("a-b", "a", "b", label="go", kind="forward"),
            Wire("b-c", "b", "c", label="ret", kind="back"),
        ),
        visibility=("a-b",),
        collapsible=("a",),
        rules=(StateRule((Atom(ControlRef("a"), "checked"),), hide_wires=("a-b",)),),
        dom_prefix="inj",
        layer_gap=150,
    )
    # One merged rule: "a-b" is hidden by the injected rule naming it
    # directly, "b-c" by the derived collapse rule (it descends from "a"),
    # and both conditions happen to be identical so they share one bucket.
    assert graph._compiled.rules == (
        (
            ("#inj-nub-0:checked",),
            ("inj-card-1", "inj-edge-0", "inj-edge-0-pill", "inj-edge-1", "inj-edge-1-pill"),
        ),
    )
    style = graph.as_raw_html()
    style = style[style.rindex("<style>") :]
    prefix = ".inj-canvas:has(#inj-nub-0:checked)"
    for target in (
        "inj-card-1",
        "inj-edge-0",
        "inj-edge-0-pill",
        "inj-edge-1",
        "inj-edge-1-pill",
    ):
        assert f"{prefix} #{target}" in style


def test_thick_opposing_loop_tracks_keep_disjoint_painted_stroke_corridors():
    """Two independent single-occupant ("first track") loop pools sharing
    one physical stage boundary, both with a thick custom stroke, must
    still clear each other by their real painted stroke width — proving
    `_flow_offsets` applies `_painted_extent` to a pool's very first track,
    not only to later tracks stacked on top of it.
    """
    chrome = CardChrome(border_width=2)
    styles = {"back": EdgeStyle("#000000", width=50.0)}
    nodes = (
        ("a", Card("A", chrome=chrome)),
        ("b", Card("B", chrome=chrome)),
        ("c", Card("C", chrome=chrome)),
        ("d", Card("D", chrome=chrome)),
    )
    slots = (
        StageSlot("a", 0, 0),
        StageSlot("b", 0, 1),
        StageSlot("c", 1, 0),
        StageSlot("d", 1, 1),
    )
    edges = (
        FlowEdge("a-b", "a", "b", "back", "r1"),  # stage 0's right loop
        FlowEdge("d-c", "d", "c", "back", "r2"),  # stage 1's left loop
    )
    graph = EventFlow(
        nodes,
        slots,
        edges,
        styles=styles,  # ty: ignore[invalid-argument-type]
        chrome=chrome,
        dom_prefix="opploop",
        stage_gap=250,
    )
    wire_geometry = dict(graph._layout.wire_geometry)
    stroke_half = 25.0  # custom back style width(50)/2
    corridor_right = wire_geometry["a-b"][1][0]
    corridor_left = wire_geometry["d-c"][1][0]
    assert abs(corridor_right - corridor_left) >= 2 * stroke_half + graph.chrome.chip_gap
    _assert_every_painted_pill_pair_disjoint(graph)
    _assert_no_wire_samples_enter_any_card(graph)
    _assert_pill_bounds_inside(graph)


def test_staged_labels_are_snapshotted_and_must_match_dense_stages():
    labels = ["Browse", "Checkout"]
    layout = Staged(
        (StageSlot("a", 0, 0), StageSlot("b", 1, 0)),
        labels=labels,  # ty: ignore[invalid-argument-type]
    )
    labels.clear()
    assert layout.labels == ("Browse", "Checkout")
    with pytest.raises(SpecError, match="one label per stage"):
        Graph(
            (("a", Card("A")), ("b", Card("B"))),
            Staged(
                (StageSlot("a", 0, 0), StageSlot("b", 1, 0)),
                labels=("Browse",),
            ),
        )


def test_staged_labels_reserve_exact_header_and_render_behind_wires_and_cards():
    nodes = (("a", Card("A", width=120)), ("b", Card("B", width=120)))
    wires = (Wire("a-b", "a", "b", kind="forward"),)
    plain = Graph(
        nodes,
        Staged((StageSlot("a", 0, 0), StageSlot("b", 1, 0))),
        dom_prefix="plain-stages",
        wires=wires,
    )
    labeled = Graph(
        nodes,
        Staged(
            (StageSlot("a", 0, 0), StageSlot("b", 1, 0)),
            labels=("Browse", "Checkout"),
        ),
        dom_prefix="named-stages",
        wires=wires,
    )
    header = line_height(DEFAULT_CHROME.caption_size, DEFAULT_CHROME) + 2 * DEFAULT_CHROME.gap
    plain_boxes = dict(plain.measure().boxes)
    labeled_boxes = dict(labeled.measure().boxes)
    assert labeled.measure().height == plain.measure().height + header
    assert all(labeled_boxes[node][1] == plain_boxes[node][1] + header for node in plain_boxes)
    html = labeled.as_raw_html()
    assert (
        html.index("named-stages-stage-0") < html.index("<svg") < html.index("named-stages-card-0")
    )
    assert ">BROWSE<" in html and ">CHECKOUT<" in html
    explicit_empty = Graph(
        nodes,
        Staged((StageSlot("a", 0, 0), StageSlot("b", 1, 0)), labels=()),
        dom_prefix="plain-stages",
        wires=wires,
    )
    assert explicit_empty.measure() == plain.measure()
    assert explicit_empty.as_raw_html() == plain.as_raw_html()


def test_event_flow_stage_inset_zero_is_byte_identical_to_omitting_it():
    nodes = (("a", Card("A")), ("b", Card("B")))
    slots = (StageSlot("a", 0, 0), StageSlot("b", 1, 0))
    edges = (FlowEdge("a-b", "a", "b", "forward"),)
    omitted = EventFlow(nodes, slots, edges, dom_prefix="ei0")
    explicit_zero = EventFlow(nodes, slots, edges, dom_prefix="ei0", stage_inset=0)
    assert omitted.measure() == explicit_zero.measure()
    assert omitted.as_raw_html() == explicit_zero.as_raw_html()


def test_event_flow_stage_inset_passes_through_to_staged():
    graph = EventFlow(
        (("a", Card("A")), ("b", Card("B"))),
        (StageSlot("a", 0, 0), StageSlot("b", 1, 0)),
        (FlowEdge("a-b", "a", "b", "forward"),),
        dom_prefix="einset",
        stage_inset=16,
    )
    assert isinstance(graph.layout, Staged)
    assert graph.layout.stage_inset == 16


@pytest.mark.parametrize("stage_inset", [-1, True, 1.5, "16"])
def test_event_flow_rejects_a_malformed_stage_inset(stage_inset):
    with pytest.raises(
        SpecError, match=re.escape("Staged.stage_inset must be a non-negative int")
    ):
        EventFlow(
            (("a", Card("A")), ("b", Card("B"))),
            (StageSlot("a", 0, 0), StageSlot("b", 1, 0)),
            (FlowEdge("a-b", "a", "b", "forward"),),
            stage_inset=cast(int, stage_inset),
        )


def test_stage_inset_uses_exact_compact_validation_and_shrinks_the_derived_gap():
    """Positive inset validates final painted geometry instead of applying
    the zero-inset conservative boundary; automatic derivation still preserves
    the same physical card-edge clearance."""

    def build(stage_gap: int, stage_inset: int = 0) -> Graph:
        nodes = (("s", Card("S")), ("p", Card("P")), ("q", Card("Q")), ("r", Card("R")))
        slots = (
            StageSlot("s", 0, 0),
            StageSlot("p", 1, 0),
            StageSlot("q", 1, 1),
            StageSlot("r", 1, 2),
        )
        return EventFlow(
            nodes,
            slots,
            (
                FlowEdge("q-p", "q", "p", "back", "abcde"),
                FlowEdge("r-q", "r", "q", "back", "fghij"),
            ),
            stage_gap=stage_gap,
            stage_inset=stage_inset,
            dom_prefix="acc-inset",
        )

    baseline = build(120)  # the exact zero-inset boundary this mirrors
    inset_graph = build(88, stage_inset=16)  # 88 + 2 * 16 == 120: same physical clearance
    assert inset_graph.layer_gap == 88
    assert baseline.layer_gap == inset_graph.layer_gap + 2 * 16
    assert isinstance(inset_graph.layout, Staged)
    assert inset_graph.layout.stage_inset == 16
    pills = dict(inset_graph._layout.flow_pills)
    assert not _rects_overlap(
        _model_painted_pill_rect(pills["q-p"], inset_graph.chrome.border_width / 2),
        _model_painted_pill_rect(pills["r-q"], inset_graph.chrome.border_width / 2),
    )
    _assert_pill_bounds_inside(inset_graph)
    compact = build(44, stage_inset=16)
    assert compact.layer_gap == 44
    _assert_pill_bounds_inside(compact)

    # The auto-derived visible gap likewise shrinks by exactly
    # 2 * stage_inset while physical card-edge clearance retains its 108px floor.
    nodes2 = (("a", Card("A")), ("e", Card("E")), ("f", Card("F")))
    slots2 = (StageSlot("a", 0, 0), StageSlot("e", 0, 1), StageSlot("f", 1, 1))
    edges2 = (
        FlowEdge("a-f", "a", "f", "forward", "go now"),
        FlowEdge("a-e", "a", "e", "back", "retry"),
    )
    plain = EventFlow(nodes2, slots2, edges2, dom_prefix="coin-plain")
    derived_inset = EventFlow(nodes2, slots2, edges2, dom_prefix="coin-inset", stage_inset=16)
    assert plain.layer_gap == 197
    assert derived_inset.layer_gap == plain.layer_gap - 32
    assert derived_inset.layer_gap + 2 * 16 == plain.layer_gap


def test_event_flow_stage_labels_pass_through_to_staged_and_render():
    graph = EventFlow(
        (("a", Card("A")), ("b", Card("B"))),
        (StageSlot("a", 0, 0), StageSlot("b", 1, 0)),
        (FlowEdge("a-b", "a", "b", "forward"),),
        dom_prefix="flowlabels",
        stage_labels=["Discover", "Convert"],
    )
    assert isinstance(graph.layout, Staged)
    assert graph.layout.labels == ("Discover", "Convert")
    html = graph.as_raw_html()
    assert ">DISCOVER<" in html and ">CONVERT<" in html
    assert html.index("flowlabels-stage-0") < html.index("<svg") < html.index("flowlabels-card-0")


def test_staged_labels_keep_skip_route_and_pill_clear_of_the_header_band():
    """A skip edge's bow and its opaque label pill must clear the *entire*
    reserved header band, not merely the cards sitting below it.

    The header is occupied geometry from a routing perspective: a skip
    bow that would otherwise dodge into the plain top padding above an
    unlabeled row must instead dodge above the whole header, so a labeled
    staged graph needs strictly more canvas growth than the identical
    unlabeled one — exactly one header height's worth, never less.
    """
    nodes = (("a", Card("A")), ("b", Card("B")), ("c", Card("C")))
    slots = (StageSlot("a", 0, 0), StageSlot("b", 1, 0), StageSlot("c", 2, 0))
    edges = (
        FlowEdge("a-b", "a", "b", "forward"),
        FlowEdge("a-c", "a", "c", "skip", "skip-it"),
    )
    labeled = EventFlow(
        nodes,
        slots,
        edges,
        gap=18,
        stage_gap=18,
        dom_prefix="hdrskip",
        stage_labels=["Browse", "Cart", "Done"],
    )
    unlabeled = EventFlow(nodes, slots, edges, gap=18, stage_gap=18, dom_prefix="base")
    explicit_empty = EventFlow(
        nodes, slots, edges, gap=18, stage_gap=18, dom_prefix="base", stage_labels=()
    )
    assert explicit_empty.measure() == unlabeled.measure()
    assert explicit_empty.as_raw_html() == unlabeled.as_raw_html()

    layout = labeled._layout
    header_height = (
        line_height(DEFAULT_CHROME.caption_size, DEFAULT_CHROME) + 2 * DEFAULT_CHROME.gap
    )
    assert layout.measured.height == unlabeled._layout.measured.height + header_height

    boxes = dict(layout.measured.boxes)
    top_row_y = min(y for _x, y, _w, _h in boxes.values())
    label_boxes = []
    for _label, left, width, header_top in layout.stage_columns:
        # `header_top` must reflect the *final* shift wire routing applied,
        # not the pre-shift padding: cards always sit exactly one header
        # height below their own stage's header top.
        assert header_top == top_row_y - header_height
        caption_top = header_top + DEFAULT_CHROME.gap
        caption_height = line_height(DEFAULT_CHROME.caption_size, DEFAULT_CHROME)
        label_boxes.append((left, caption_top, width, caption_height))
    assert len(label_boxes) == 3

    pill_halo = labeled.chrome.border_width / 2
    for wire_id, pill in layout.flow_pills:
        painted = _model_painted_pill_rect(pill, pill_halo)
        for label_box in label_boxes:
            assert not _rects_overlap(painted, label_box), (
                f"pill for wire {wire_id!r} {painted} overlaps label box {label_box}"
            )

    for wire_id, points in _all_wire_samples(labeled).items():
        for label_box in label_boxes:
            for point in points:
                assert not _point_inside_box(point, label_box), (
                    f"wire {wire_id!r} sample {point} enters label box {label_box}"
                )
    _assert_no_wire_samples_enter_any_card(labeled)
    _assert_pill_bounds_inside(labeled)


def test_staged_labels_stage_columns_stay_padded_by_inset_after_a_route_shift():
    """Cached stage bands must expand to the padded column bounds using the
    *final* card boxes, after whatever canvas shift routing required --
    not the pre-shift padding -- exactly like the unlabeled header-shift
    invariant this mirrors."""
    nodes = (("a", Card("A")), ("b", Card("B")), ("c", Card("C")))
    slots = (StageSlot("a", 0, 0), StageSlot("b", 1, 0), StageSlot("c", 2, 0))
    edges = (
        FlowEdge("a-b", "a", "b", "forward"),
        FlowEdge("a-c", "a", "c", "skip", "skip-it"),
    )
    labeled = EventFlow(
        nodes,
        slots,
        edges,
        gap=18,
        stage_gap=18,
        stage_inset=16,
        dom_prefix="hdrskip-inset",
        stage_labels=["Browse", "Cart", "Done"],
    )
    assert isinstance(labeled.layout, Staged)
    layout = labeled._layout
    boxes = dict(layout.measured.boxes)
    by_stage: dict[int, list[str]] = {}
    for card_id, slot in ((s.card_id, s) for s in labeled.layout.slots):
        by_stage.setdefault(slot.stage, []).append(card_id)
    for stage, (_label, left, width, _header_top) in enumerate(layout.stage_columns):
        card_ids = by_stage[stage]
        min_left = min(boxes[cid][0] for cid in card_ids)
        max_right = max(boxes[cid][0] + boxes[cid][2] for cid in card_ids)
        assert left == min_left - 16
        assert width == (max_right - min_left) + 32
    _assert_pill_bounds_inside(labeled)
    _assert_no_wire_samples_enter_any_card(labeled)


def test_stage_label_with_long_text_and_custom_leading_stays_on_one_line():
    """A stage label longer than its column, paired with a non-default
    `CardChrome.leading`, must render with the caller's exact measured
    line-height plus `white-space:nowrap`, `overflow:hidden`, and
    `text-overflow:ellipsis` -- the only combination that guarantees a
    single clipped line regardless of text length or font metrics.
    """
    chrome = CardChrome(leading=1.8, caption_size=11)
    nodes = (("a", Card("A", width=80, chrome=chrome)), ("b", Card("B", width=80, chrome=chrome)))
    long_label = "A very long stage label that would definitely wrap onto multiple lines"
    graph = Graph(
        nodes,
        Staged(
            (StageSlot("a", 0, 0), StageSlot("b", 1, 0)),
            labels=(long_label, "Checkout"),
        ),
        chrome=chrome,
        dom_prefix="longlabel",
    )
    html = graph.as_raw_html()
    expected_line_height = line_height(chrome.caption_size, chrome)
    assert expected_line_height == 20  # ceil(11 * 1.8), sanity-checks the fixture is non-default
    header_height = expected_line_height + 2 * chrome.gap
    expected_style = (
        "box-sizing:border-box;"
        f"height:{header_height}px;"
        f"padding-top:{chrome.gap}px;text-align:center;text-transform:uppercase;"
        f"letter-spacing:0.12em;font-size:{chrome.caption_size}px;"
        f"line-height:{expected_line_height}px;white-space:nowrap;overflow:hidden;"
        "text-overflow:ellipsis;"
        f"font-weight:650;color:{graph.theme.muted}"
    )
    assert f'<div style="{expected_style}">{long_label.upper()}</div>' in html


def test_staged_labels_with_sparse_per_stage_lanes_keep_multiple_skip_tracks_clear_of_the_header():
    """Multiple packed skip tracks must clear the header band even when no
    single stage any of them spans reaches the layout's own global top
    lane row.

    Stages 0-2 each place their cards in lane 1 or lane 2 -- never lane
    0 -- while stage 3's card is the lone occupant of lane 0. Lane
    indices are only required to be dense from zero *across the whole
    layout* (`Graph.layout`), never within one stage, so this is a valid
    sparse per-stage-lane fixture. Both skip wires span only stages 0-2
    (never stage 3), sharing one packed track pool (`_flow_track_group`
    groups every skip wire together), so pooling the header base to only
    those spanned stages' own minimum top would land inside the header
    band above stage 3's actual lane-0 row -- the exact regression
    `_flow_vertical_bases` must avoid by using the layout's global top.
    """
    nodes = (
        ("a1", Card("A1")),
        ("a2", Card("A2")),
        ("b", Card("B")),
        ("c1", Card("C1")),
        ("c2", Card("C2")),
        ("d", Card("D")),
    )
    slots = (
        StageSlot("a1", 0, 1),
        StageSlot("a2", 0, 2),
        StageSlot("b", 1, 1),
        StageSlot("c1", 2, 1),
        StageSlot("c2", 2, 2),
        StageSlot("d", 3, 0),
    )
    edges = (
        FlowEdge("a1-c1", "a1", "c1", "skip", "skip-1"),
        FlowEdge("a2-c2", "a2", "c2", "skip", "skip-2"),
        FlowEdge("c1-d", "c1", "d", "forward"),
    )
    labeled = EventFlow(
        nodes,
        slots,
        edges,
        gap=18,
        stage_gap=18,
        dom_prefix="sparse",
        stage_labels=["Browse", "Compare", "Cart", "Done"],
    )
    unlabeled = EventFlow(nodes, slots, edges, gap=18, stage_gap=18, dom_prefix="base2")
    explicit_empty = EventFlow(
        nodes, slots, edges, gap=18, stage_gap=18, dom_prefix="base2", stage_labels=()
    )
    assert explicit_empty.measure() == unlabeled.measure()
    assert explicit_empty.as_raw_html() == unlabeled.as_raw_html()

    layout = labeled._layout
    header_height = (
        line_height(DEFAULT_CHROME.caption_size, DEFAULT_CHROME) + 2 * DEFAULT_CHROME.gap
    )
    # Two packed skip tracks (not just one) reserve more vertical room than
    # a single header height alone, but never less -- the header is always
    # at least one more obstacle the canvas-growth shift must clear.
    assert layout.measured.height >= unlabeled._layout.measured.height + header_height

    boxes = dict(layout.measured.boxes)
    top_row_y = min(y for _x, y, _w, _h in boxes.values())
    label_boxes = []
    for _label, left, width, header_top in layout.stage_columns:
        # `header_top` reflects the *final* shifted top padding, and must
        # stay the layout's one shared datum regardless of which stages
        # any given skip wire happens to span.
        assert header_top == top_row_y - header_height
        caption_top = header_top + DEFAULT_CHROME.gap
        caption_height = line_height(DEFAULT_CHROME.caption_size, DEFAULT_CHROME)
        label_boxes.append((left, caption_top, width, caption_height))
    assert len(label_boxes) == 4

    pill_halo = labeled.chrome.border_width / 2
    assert len(layout.flow_pills) == 2  # both skip tracks kept their pills
    for wire_id, pill in layout.flow_pills:
        painted = _model_painted_pill_rect(pill, pill_halo)
        for label_box in label_boxes:
            assert not _rects_overlap(painted, label_box), (
                f"pill for wire {wire_id!r} {painted} overlaps label box {label_box}"
            )

    for wire_id, points in _all_wire_samples(labeled).items():
        for label_box in label_boxes:
            for point in points:
                assert not _point_inside_box(point, label_box), (
                    f"wire {wire_id!r} sample {point} enters label box {label_box}"
                )
    _assert_no_wire_samples_enter_any_card(labeled)
    _assert_pill_bounds_inside(labeled)


@pytest.mark.parametrize("kind", ["forward", "skip"])
def test_same_stage_forward_and_skip_accept_only_the_next_lane(kind):
    graph = EventFlow(
        (("a", Card("A")), ("b", Card("B"))),
        (StageSlot("a", 0, 0), StageSlot("b", 0, 1)),
        (FlowEdge("a-b", "a", "b", kind),),
        dom_prefix="samelane",
    )
    assert graph.wires[0].kind == kind


def test_adjacent_stage_skip_is_accepted_and_routes_across():
    """A skip landing exactly one stage later used to be rejected outright
    (`skip edge must advance by more than one stage`); it now crosses the
    same single physical gap a forward wire would, using `route_across`
    with skip's own dashed styling instead of the exterior bow."""
    graph = EventFlow(
        (("a", Card("A")), ("b", Card("B"))),
        (StageSlot("a", 0, 0), StageSlot("b", 1, 0)),
        (FlowEdge("a-b", "a", "b", "skip"),),
        dom_prefix="adjskip",
    )
    assert graph.wires[0].kind == "skip"
    assert isinstance(graph.layout, Staged)
    boxes = dict(graph.measure().boxes)
    slots = {slot.card_id: slot for slot in graph.layout.slots}
    extents = _stage_extents(boxes, slots)
    expected = route_across(
        boxes["a"],
        boxes["b"],
        src_edge=extents[0][1],
        dst_edge=extents[1][0],
    )
    path_d, _anchor = dict(graph._layout.wire_geometry)["a-b"]
    assert path_d == expected.path


@pytest.mark.parametrize(
    ("kind", "src", "dst", "message"),
    [
        ("forward", "b", "a", "same-stage forward edge must advance to the next lane"),
        ("forward", "a", "c", "same-stage forward edge must advance to the next lane"),
        ("skip", "b", "a", "same-stage skip edge must advance to the next lane"),
        ("skip", "a", "c", "same-stage skip edge must advance to the next lane"),
    ],
)
def test_same_stage_forward_and_skip_reject_non_next_lane_targets(kind, src, dst, message):
    with pytest.raises(SpecError, match=re.escape(message)):
        EventFlow(
            (("a", Card("A")), ("b", Card("B")), ("c", Card("C"))),
            (StageSlot("a", 0, 0), StageSlot("b", 0, 1), StageSlot("c", 0, 2)),
            (FlowEdge(f"{src}-{dst}", src, dst, kind),),
            dom_prefix="samebad",
        )


def test_cross_stage_forward_still_requires_exactly_the_next_stage():
    message = (
        "forward edge must advance by exactly one stage or to the next lane in the same stage"
    )
    with pytest.raises(SpecError, match=re.escape(message)):
        EventFlow(
            (("a", Card("A")), ("b", Card("B"))),
            (StageSlot("a", 0, 0), StageSlot("b", 2, 0)),
            (FlowEdge("a-b", "a", "b", "forward"),),
            dom_prefix="fwdbad",
        )


def test_same_stage_forward_routes_bottom_center_to_top_center_in_the_lane_gap():
    graph = EventFlow(
        (("a", Card("A")), ("b", Card("B"))),
        (StageSlot("a", 0, 0), StageSlot("b", 0, 1)),
        (FlowEdge("a-b", "a", "b", "forward", "next"),),
        dom_prefix="downroute",
    )
    boxes = dict(graph.measure().boxes)
    ax, ay, aw, ah = boxes["a"]
    bx, by, bw, _bh = boxes["b"]
    path_d, _anchor = dict(graph._layout.wire_geometry)["a-b"]
    assert path_d == route_down(boxes["a"], boxes["b"]).path
    points = _path_points(path_d)
    assert points[0] == (ax + aw / 2, ay + ah)
    assert points[-1] == (bx + bw / 2, by)
    _px, py, _pw, ph = dict(graph._layout.flow_pills)["a-b"]
    assert ay + ah < py
    assert py + ph < by
    _assert_pill_bounds_inside(graph)


def test_same_stage_pill_height_rejected_one_pixel_below_boundary_and_accepted_at_it():
    chrome = CardChrome()
    nominal_height = line_height(chrome.caption_size, chrome) + 2 * chrome.chip_padding_y
    painted_height = int(nominal_height + chrome.border_width)
    nodes = (("a", Card("A")), ("b", Card("B")))
    slots = (StageSlot("a", 0, 0), StageSlot("b", 0, 1))
    edges = (FlowEdge("a-b", "a", "b", "forward", "next"),)
    message = re.escape(
        f"Graph.gap must be at least {painted_height:g}px for a labeled lane-gap flow pill"
    )
    with pytest.raises(SpecError, match=message):
        EventFlow(nodes, slots, edges, dom_prefix="gapbad", gap=painted_height - 1)
    accepted = EventFlow(nodes, slots, edges, dom_prefix="gapok", gap=painted_height)
    assert accepted.gap == painted_height


def test_stage_gap_requirements_exclude_same_stage_forward_pills():
    """A same-stage pill lives in the lane gap, not the physical inter-stage
    gap `_stage_gap_requirements` sizes: a long same-stage label must not
    inflate the derived default the way an equally long cross-stage label
    would."""
    long_label = "a very long same-stage label indeed"
    same_stage = EventFlow(
        (("a", Card("A")), ("b", Card("B")), ("c", Card("C"))),
        (StageSlot("a", 0, 0), StageSlot("b", 0, 1), StageSlot("c", 1, 0)),
        (FlowEdge("a-b", "a", "b", "forward", long_label),),
        dom_prefix="samequiet",
    )
    assert same_stage.layer_gap == 108

    cross_stage = EventFlow(
        (("a", Card("A")), ("b", Card("B"))),
        (StageSlot("a", 0, 0), StageSlot("b", 1, 0)),
        (FlowEdge("a-b", "a", "b", "forward", long_label),),
        dom_prefix="crossloud",
    )
    assert cross_stage.layer_gap > 108


def test_same_stage_forward_and_skip_participate_in_blocker_families():
    """A same-stage forward/skip edge sits in the same visibility topology
    as a cross-stage one, so a downstream card blocked only through a
    same-stage hop still gets a real blocker family."""
    graph = EventFlow(
        (("a", Card("A")), ("b", Card("B")), ("c", Card("C"))),
        (StageSlot("a", 0, 0), StageSlot("b", 0, 1), StageSlot("c", 1, 0)),
        (
            FlowEdge("a-b", "a", "b", "forward"),
            FlowEdge("b-c", "b", "c", "forward"),
        ),
        collapsible=("a", "b"),
        dom_prefix="sameblock",
    )
    assert graph.visibility == ("a-b", "b-c")
    assert graph._blocker_families["b"] == frozenset({frozenset({"a"})})
    assert graph._blocker_families["c"] == frozenset({frozenset({"a"}), frozenset({"b"})})


def test_adjacent_skip_pill_sizes_the_stage_gap_exactly_like_a_forward_pill():
    """An adjacent-stage skip crosses via `route_across` just like a forward
    wire, so its labeled pill must inflate `_stage_gap_requirements` (and
    therefore the derived default `layer_gap`) exactly the same amount a
    forward wire with the same label would \u2014 not zero, and not double."""
    long_label = "a very long adjacent skip label indeed"
    nodes = (("a", Card("A")), ("b", Card("B")))
    slots = (StageSlot("a", 0, 0), StageSlot("b", 1, 0))

    adjacent_skip = EventFlow(
        nodes, slots, (FlowEdge("a-b", "a", "b", "skip", long_label),), dom_prefix="adjgap"
    )
    forward = EventFlow(
        nodes, slots, (FlowEdge("a-b", "a", "b", "forward", long_label),), dom_prefix="fwdgap"
    )
    assert adjacent_skip.layer_gap == forward.layer_gap
    assert adjacent_skip.layer_gap > 108

    # The explicit boundary must reject one pixel below what forward would
    # require and accept exactly that many, proving the requirement is
    # real and shared, not merely coincidentally derived.
    with pytest.raises(SpecError, match=re.escape("Graph.layer_gap must be at least")):
        EventFlow(
            nodes,
            slots,
            (FlowEdge("a-b", "a", "b", "skip", long_label),),
            dom_prefix="adjgapbad",
            stage_gap=forward.layer_gap - 1,
        )
    ok = EventFlow(
        nodes,
        slots,
        (FlowEdge("a-b", "a", "b", "skip", long_label),),
        dom_prefix="adjgapok",
        stage_gap=forward.layer_gap,
    )
    assert ok.layer_gap == forward.layer_gap


def test_forward_and_adjacent_skip_pills_pack_apart_when_coincident():
    """A forward pill and an adjacent-stage skip pill sharing one physical
    gap can land on the exact same anchor, the same way two forward pills
    can (`test_equal_height_crossing_forward_pills_pack_apart_in_the_same_gap`).
    Mixing kinds must not reintroduce the self-collision the naive
    obstacle-only treatment of skip pills risked."""
    nodes = (("a", Card("A")), ("b", Card("B")), ("c", Card("C")), ("d", Card("D")))
    slots = (
        StageSlot("a", 0, 0),
        StageSlot("b", 0, 1),
        StageSlot("c", 1, 0),
        StageSlot("d", 1, 1),
    )
    edges = (
        FlowEdge("a-d", "a", "d", "forward", "aaa"),
        FlowEdge("b-c", "b", "c", "skip", "bbb"),
    )
    graph = EventFlow(nodes, slots, edges, dom_prefix="crossmix", stage_gap=80)

    boxes = dict(graph.measure().boxes)
    slot_by_id = {slot.card_id: slot for slot in slots}
    stage_extents = _stage_extents(boxes, slot_by_id)
    raw_ad = route_across(
        boxes["a"], boxes["d"], src_edge=stage_extents[0][1], dst_edge=stage_extents[1][0]
    )
    raw_bc = route_across(
        boxes["b"], boxes["c"], src_edge=stage_extents[0][1], dst_edge=stage_extents[1][0]
    )
    assert raw_ad.label_anchor == raw_bc.label_anchor

    pills = dict(graph._layout.flow_pills)
    first_pill, second_pill = pills["a-d"], pills["b-c"]
    assert first_pill != second_pill
    assert first_pill[0] == second_pill[0]
    assert second_pill[1] - first_pill[1] == first_pill[3] + graph.chrome.chip_gap
    assert not _rects_overlap(first_pill, second_pill)
    _assert_pill_bounds_inside(graph)
    _assert_no_wire_samples_enter_any_card(graph)


def test_event_flow_rejects_a_fixed_same_stage_pill_overlapping_a_back_loop_pill():
    with pytest.raises(
        SpecError,
        match=re.escape("flow pills 'forward' and 'back' overlap; adjust labels or spacing"),
    ):
        EventFlow(
            (("a", Card("A")), ("b", Card("B"))),
            (StageSlot("a", 0, 0), StageSlot("b", 0, 1)),
            (
                FlowEdge("forward", "a", "b", "forward", "vertical " * 30),
                FlowEdge("back", "b", "a", "back", "retry"),
            ),
        )
