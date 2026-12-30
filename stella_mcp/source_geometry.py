"""Append a passive accumulator to an existing single stock-flow view."""

from __future__ import annotations

import math
import re
from html import escape
from itertools import pairwise

from .equation_parser import is_stella_reserved_identifier
from .layout import segment_intersects_box
from .layout_quality import (
    LayoutBox,
    Point,
    _glyph_boxes,
    _label_boxes,
    _viewport,
    direct_segment_is_clear,
    estimate_label_box,
    label_font_points,
)
from .model import StellaModel
from .model_types import Flow, Stock, _finite_number, require_xml_text
from .render_svg import _CLOUD_R
from .xmile_export import _attribute


def _literal(text: str) -> bool:
    return bool(
        re.fullmatch(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", text.strip())
        and math.isfinite(float(text))
    )


def _declaration(kind: str, item: Stock | Flow) -> str:
    equation = item.initial_value if isinstance(item, Stock) else item.equation
    body = f"<eqn>{escape(equation)}</eqn>"
    if isinstance(item, Stock):
        body += "".join(f"<inflow>{escape(key)}</inflow>" for key in item.inflows)
    if item.non_negative:
        body += "<non_negative/>"
    if item.units:
        body += f"<units>{escape(item.units)}</units>"
    return f'<{kind} name="{_attribute(item.name)}">{body}</{kind}>'


def _check_space(
    original: StellaModel,
    new_boxes: list[LayoutBox],
    pipe: tuple[Point, ...],
    dependency: tuple[str, Point] | None,
) -> None:
    """Test only new geometry. Existing connector angles do not define straight lines."""
    glyphs, _ = _glyph_boxes(original)
    labels = _label_boxes(original, glyphs)
    obstacles = [*glyphs.values(), *labels.values()]
    routes = [tuple(item.points) for item in (*original.flows.values(), *original.connectors)]
    for flow in original.flows.values():
        if flow.points:
            if not flow.from_stock:
                obstacles.append(_cloud(flow.points[0]))
            if not flow.to_stock:
                obstacles.append(_cloud(flow.points[-1]))
    viewport = _viewport(original)
    for box in new_boxes:
        if (
            box.left < 0
            or box.top < 0
            or box.right > viewport.width
            or box.bottom > viewport.height
        ):
            raise ValueError(f"Place {box.name} within the existing page bounds")
        bounds = box.as_bounding_box()
        if any(bounds.intersects(other.as_bounding_box()) for other in obstacles):
            raise ValueError(f"Choose an open position for {box.name}: object or label overlap")
        if any(
            segment_intersects_box(a, b, bounds) for route in routes for a, b in pairwise(route)
        ):
            raise ValueError(f"Choose an open position for {box.name}: existing route overlap")
        obstacles.append(box)

    if pipe:
        fixed = tuple(obstacles[: -len(new_boxes)])
        if not direct_segment_is_clear(*pipe, fixed, tuple(routes)):
            raise ValueError("Inflow pipe is obstructed; choose a clear horizontal span")
    if dependency:
        key, target = dependency
        source = glyphs[key]
        avoid = tuple(box for box in obstacles if box is not source and (box.x, box.y) != target)
        if not direct_segment_is_clear((source.x, source.y), target, avoid, (*routes, pipe)):
            raise ValueError("Dependency connector is obstructed; choose a clear position")


def _cloud(position: Point) -> LayoutBox:
    # Bound the full rendered glyph including the two outer lobes.
    return LayoutBox("cloud", "cloud", *position, _CLOUD_R * 2, _CLOUD_R * 2)


def additions(original: StellaModel, model: StellaModel) -> tuple[str, str]:
    """Return declaration and diagram insertions without serializing old objects."""
    stocks = model.stocks.keys() - original.stocks.keys()
    flows = model.flows.keys() - original.flows.keys()
    connectors = model.connectors[len(original.connectors) :]
    if not (stocks or flows or connectors):
        return "", ""
    if original.modules or original.view_extra_children_xml or original.additional_model_xml:
        raise ValueError("Cannot place objects safely around preserved groups or view objects")
    if len(stocks) != 1 or len(flows) > 1 or len(connectors) > len(flows):
        raise ValueError("Append one stock, then at most one external inflow and one dependency")

    stock_key = next(iter(stocks))
    stock = model.stocks[stock_key]
    if not _literal(stock.initial_value) or stock.inflows != list(flows) or stock.outflows:
        raise ValueError("Use a constant initial value and only the new inflow on the new stock")
    if stock.size_locked or (stock.width, stock.height) != (Stock.width, Stock.height):
        raise ValueError("Only default stock dimensions are supported for source insertions")
    for key in stocks | flows:
        item = model.stocks[key] if key in stocks else model.flows[key]
        if is_stella_reserved_identifier(key):
            raise ValueError(f"Cannot add a reserved Stella identifier: {key}")
        if not _finite_number(item.x) or not _finite_number(item.y):
            raise ValueError(f"Provide finite x and y positions for {key}")
        if any(char in item.name for char in ("\n", "\r", "\t", "\\n")):
            raise ValueError("Use a single-line name for a new diagram object")
        default = (
            original.stock_non_negative_default
            if key in stocks
            else original.flow_non_negative_default
        )
        if default and not item.non_negative:
            raise ValueError(
                "Cannot override inherited non-negative settings in a source insertion"
            )

    boxes, _ = _glyph_boxes(model)
    tank = boxes[stock_key]
    new_boxes = [
        tank,
        estimate_label_box(tank, stock.name, "bottom", label_font_points(model, stock_key)),
    ]
    variables = _declaration("stock", stock)
    view = f'<stock name="{_attribute(stock.name)}" x="{tank.x}" y="{tank.y}" label_side="bottom"/>'
    pipe = ()
    dependency = None
    if flows:
        key = next(iter(flows))
        flow = model.flows[key]
        if flow.from_stock or flow.to_stock != stock_key or flow.graphical_function is not None:
            raise ValueError("Only a plain external inflow to the newly added stock is supported")
        valve = boxes[key]
        if valve.right >= tank.left or valve.y != tank.y:
            raise ValueError("Place the inflow valve left of its stock on the same horizontal line")
        source_key = flow.equation.strip()
        source = boxes.get(source_key)
        if not _literal(source_key) and (
            source is None
            or not original._has_variable(source_key)
            or original._extract_variable_refs(source_key) != {source_key}
        ):
            raise ValueError(
                "The inflow must copy a positioned source variable by key or be constant"
            )
        # Anchor the cloud at a stock-width left of the valve, not a fixed
        # distance from the stock: long pipes still have the valve on the line.
        pipe = ((valve.x - tank.width, valve.y), (tank.left, valve.y))
        side = "bottom" if source and source.y < valve.y else "top"
        new_boxes.extend(
            [
                valve,
                _cloud(pipe[0]),
                estimate_label_box(valve, flow.name, side, label_font_points(model, key)),
            ]
        )
        variables += _declaration("flow", flow)
        points = "".join(f'<pt x="{x}" y="{y}"/>' for x, y in pipe)
        view += (
            f'<flow name="{_attribute(flow.name)}" x="{valve.x}" y="{valve.y}" '
            f'label_side="{side}"><pts>{points}</pts></flow>'
        )
        if connectors:
            connector = connectors[0]
            if source is None or (connector.from_var, connector.to_var) != (source_key, key):
                raise ValueError("Connect the copied variable to the new inflow")
            if connector.uid <= 0 or any(c.uid == connector.uid for c in original.connectors):
                raise ValueError("Connector uid conflicts with an existing object")
            dependency = source_key, (valve.x, valve.y)
            angle = math.degrees(math.atan2(source.y - valve.y, valve.x - source.x)) % 360
            view += (
                f'<connector uid="{connector.uid}" angle="{angle}">'
                f"<from>{escape(source_key)}</from><to>{escape(key)}</to></connector>"
            )
    _check_space(original, new_boxes, pipe, dependency)
    return require_xml_text(variables), require_xml_text(view)
