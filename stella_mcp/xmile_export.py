"""XMILE serialization and XML formatting helpers."""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from html import escape

from . import __version__
from .equation_parser import (
    StellaReservedIdentifierError,
    find_stella_reserved_identifiers,
)
from .model_types import (
    ISEE_NS,
    XMILE_NS,
    Flow,
    GraphicalFunction,
    Stock,
    require_xml_text,
    xmile_name,
)

_XML_NS = "http://www.w3.org/XML/1998/namespace"

# Stella accepts GRAPH(input), while XMILE stores only the input expression
# when a graphical-function definition is present.
_GRAPH_CALL = re.compile(r"^\s*GRAPH\s*\((.*)\)\s*$", re.IGNORECASE | re.DOTALL)


def _xml_local_name(tag: str) -> str:
    """Extract local XML tag name from namespaced or plain tags."""
    if "}" in tag:
        return tag.split("}", 1)[1]
    return tag


def _xml_attr_parts(attr_key: str) -> tuple[str | None, str]:
    """Split ElementTree attr key into (namespace_uri, local_name)."""
    if attr_key.startswith("{") and "}" in attr_key:
        namespace, local = attr_key[1:].split("}", 1)
        return namespace, local
    return None, attr_key


def _xml_attr_name(self, attr_key: str) -> str:
    """Convert ElementTree attribute key to output-safe name."""
    namespace, local = self._xml_attr_parts(attr_key)
    if namespace is None:
        return local
    if namespace == _XML_NS:
        return f"xml:{local}"
    if namespace == ISEE_NS:
        return f"isee:{local}"
    prefix = self._export_ns_prefix_by_uri.get(namespace)
    if prefix:
        return f"{prefix}:{local}"
    # Fallback for robustness; prefix should normally be precomputed.
    return local


def _iter_all_extra_attrs(self):
    """Iterate over all preserved extra-attribute dictionaries."""
    yield from self.xml_section_attrs.values()
    yield self.header_smile_extra_attrs
    yield self.sim_specs.extra_attrs
    yield self.view_extra_attrs
    for stock in self.stocks.values():
        yield stock.extra_attrs
        yield stock.view_extra_attrs
    for flow in self.flows.values():
        yield flow.extra_attrs
        yield flow.view_extra_attrs
        if flow.graphical_function is not None:
            yield flow.graphical_function.extra_attrs
    for aux in self.auxs.values():
        yield aux.extra_attrs
        yield aux.view_extra_attrs
        if aux.graphical_function is not None:
            yield aux.graphical_function.extra_attrs
    for module in self.modules.values():
        yield module.extra_attrs
        yield module.view_extra_attrs
    for conn in self.connectors:
        yield conn.extra_attrs


def _build_export_ns_prefixes(self) -> dict[str, str]:
    """Build deterministic XML namespace prefixes for unknown attr namespaces."""
    uris: set[str] = set()
    for attrs in self._iter_all_extra_attrs():
        for raw_key in attrs:
            namespace, _ = self._xml_attr_parts(raw_key)
            # The default namespace does not apply to attributes.
            if namespace and namespace not in {_XML_NS, ISEE_NS}:
                uris.add(namespace)
    prefix_by_uri: dict[str, str] = {}
    for index, uri in enumerate(sorted(uris), start=1):
        prefix_by_uri[uri] = f"ns{index}"
    return prefix_by_uri


def _attribute(value: str) -> str:
    """Prevent XML attribute whitespace normalization from rewriting names."""
    return escape(value).replace("\n", "&#10;").replace("\r", "&#13;").replace("\t", "&#9;")


def _format_extra_attrs(
    self,
    attrs: dict[str, str],
    reserved_names: set[str] | None = None,
) -> str:
    """Format preserved extra XML attrs while avoiding known fields."""
    if not attrs:
        return ""
    reserved = reserved_names or set()
    rendered: list[str] = []
    for raw_key in sorted(attrs):
        key = self._xml_attr_name(raw_key)
        if key in reserved:
            continue
        rendered.append(f'{key}="{_attribute(attrs[raw_key])}"')
    return (" " + " ".join(rendered)) if rendered else ""


def _append_xml_fragment(self, lines: list[str], fragment: str, indent: str):
    """Append a preserved XML fragment with target indentation."""
    text = fragment.strip()
    if not text:
        return
    # Indenting every line would change multiline mixed content.
    lines.append(f"{indent}{text}")


def _format_number(value: float) -> str:
    """Shortest round-tripping decimal, keeping integer knots compact."""
    if not math.isfinite(value):
        raise ValueError("XMILE numbers must be finite")
    return repr(value).removesuffix(".0")


def _section_attrs(model, name: str) -> str:
    return model._format_extra_attrs(model.xml_section_attrs.get(name, {}))


def _dt_xml(self, dt: float | None = None) -> str:
    """Format dt for XMILE with compatibility-safe reciprocal usage.

    Stella commonly uses reciprocal dt when dt is an exact inverse integer
    (e.g., 0.25 -> reciprocal 4). For non-exact values, writing reciprocal
    with truncation can change dt on round-trip, so export plain dt instead.
    """
    dt = float(self.sim_specs.dt if dt is None else dt)
    if dt <= 0:
        raise ValueError("sim_specs.dt must be > 0")
    reciprocal = 1.0 / dt
    attrs = _section_attrs(self, "dt")
    if dt < 1.0 and reciprocal.is_integer() and 1.0 / reciprocal == dt:
        return f'<dt reciprocal="true"{attrs}>{int(reciprocal)}</dt>'
    return f"<dt{attrs}>{self._format_number(dt)}</dt>"


def _add_view_styles_str(self, lines: list[str]):
    """Add the default view styles as strings."""
    lines.append(
        '\t\t\t<style color="black" background="white" font_style="normal" font_weight="normal" text_decoration="none" text_align="center" vertical_text_align="center" font_color="black" font_family="Arial" font_size="10pt" padding="2" border_color="black" border_width="thin" border_style="none">'
    )
    lines.append(
        '\t\t\t\t<text_box color="black" background="white" text_align="left" vertical_text_align="top" font_size="12pt"/>'
    )
    lines.append("\t\t\t</style>")


def _add_inner_view_styles_str(self, lines: list[str]):
    """Add the inner view styles as strings."""
    stock_font = self._format_number(self.view_stock_font_points)
    flow_font = self._format_number(self.view_flow_font_points)
    aux_font = self._format_number(self.view_aux_font_points)
    lines.append(
        '\t\t\t\t<style color="black" background="white" font_style="normal" font_weight="normal" text_decoration="none" text_align="center" vertical_text_align="center" font_color="black" font_family="Arial" font_size="10pt" padding="2" border_color="black" border_width="thin" border_style="none">'
    )
    lines.append(
        '\t\t\t\t\t<stock color="blue" background="white" font_color="blue" '
        f'font_size="{stock_font}pt" label_side="top">'
    )
    lines.append('\t\t\t\t\t\t<shape type="rectangle" width="45" height="35"/>')
    lines.append("\t\t\t\t\t</stock>")
    lines.append(
        '\t\t\t\t\t<flow color="blue" background="white" font_color="blue" '
        f'font_size="{flow_font}pt" label_side="bottom"/>'
    )
    lines.append(
        '\t\t\t\t\t<aux color="blue" background="white" font_color="blue" '
        f'font_size="{aux_font}pt" label_side="bottom">'
    )
    lines.append('\t\t\t\t\t\t<shape type="circle" radius="18"/>')
    lines.append("\t\t\t\t\t</aux>")
    lines.append(
        '\t\t\t\t\t<group color="#666666" background="#F5F5F5" font_color="black" font_size="9pt" label_side="top"/>'
    )
    lines.append(
        '\t\t\t\t\t<connector color="#FF007F" background="white" font_color="#FF007F" font_size="9pt" isee:thickness="1"/>'
    )
    lines.append("\t\t\t\t</style>")


def _stella_connector_points(connector) -> tuple[tuple[float, float], ...]:
    """Add Bezier anchors that keep generated connectors near logical segments."""
    points = tuple(connector.points)
    if connector.points_locked or len(points) < 2:
        return points
    anchored = [points[0]]
    for start, end in zip(points, points[1:], strict=False):
        anchored.append(
            (
                (start[0] + end[0]) / 2,
                (start[1] + end[1]) / 2,
            )
        )
        anchored.append(end)
    return tuple(anchored)


def _format_point_list(self, points: list[float]) -> str:
    # XMILE defines point lists as comma-separated (the sep attribute can
    # override, but readers like Stella and PySD assume the spec default).
    return ",".join(_format_number(p) for p in points)


def _add_graphical_function_str(self, lines: list[str], gf: GraphicalFunction):
    gf.validate()  # Direct callers and mutable point lists can bypass the tool builder.
    attrs = f' type="{escape(gf.gf_type)}"' if gf.gf_type else ""
    if gf.name is not None:
        attrs += f' name="{_attribute(gf.name)}"'
    attrs += self._format_extra_attrs(gf.extra_attrs, {"type", "name"})
    lines.append(f"\t\t\t\t<gf{attrs}>")
    if gf.xpts is not None:
        lines.append(f"\t\t\t\t\t<xpts>{self._format_point_list(gf.xpts)}</xpts>")
    elif gf.xscale is not None:
        low, high = map(_format_number, gf.xscale)
        lines.append(f'\t\t\t\t\t<xscale min="{low}" max="{high}"/>')
    if gf.yscale is not None:
        low, high = map(_format_number, gf.yscale)
        lines.append(f'\t\t\t\t\t<yscale min="{low}" max="{high}"/>')
    lines.append(f"\t\t\t\t\t<ypts>{self._format_point_list(gf.ypts)}</ypts>")
    for fragment in gf.extra_children_xml:
        self._append_xml_fragment(lines, fragment, "\t\t\t\t\t")
    lines.append("\t\t\t\t</gf>")


def _remove_preserving_tail(parent: ET.Element, child: ET.Element) -> None:
    """ElementTree stores the text following a child on that child."""
    if child.tail:
        index = list(parent).index(child)
        if index:
            previous = parent[index - 1]
            previous.tail = (previous.tail or "") + child.tail
        else:
            parent.text = (parent.text or "") + child.tail
    parent.remove(child)


def _stella_behavior(fragment: str) -> str:
    """Remove only the defaults now represented on individual stocks and flows."""
    if "behavior" not in fragment or "non_negative" not in fragment:
        return fragment
    # A preserved fragment can include text after the closing element.
    behavior = ET.fromstring(f"<scope>{fragment}</scope>")[0]

    def matches(node: ET.Element, *names: str) -> bool:
        return xmile_name(node.tag) in names

    def empty(node: ET.Element) -> bool:
        return not (len(node) or node.attrib or (node.text or "").strip())

    if not matches(behavior, "behavior"):
        return fragment
    changed = False
    for scope in [behavior, *(n for n in behavior if matches(n, "stock", "flow"))]:
        for child in list(scope):
            if matches(child, "non_negative"):
                _remove_preserving_tail(scope, child)
                changed = True
                if scope is not behavior and empty(scope):
                    _remove_preserving_tail(behavior, scope)
    if not changed:
        return fragment
    if empty(behavior):
        return escape(behavior.tail or "", quote=False)
    return ET.tostring(behavior, encoding="unicode")


def _needs_marker(variable: Stock | Flow, for_stella: bool) -> bool:
    # Stella treats any local tag (even "false") as true, and absence as false.
    default = False if for_stella else variable.inherited_non_negative
    return variable.non_negative != default


def stella_constraint_warning(model) -> str | None:
    """Explain when Stella would interpret preserved XMILE markers differently."""
    affected = [
        repr(variable.name)
        for group in (model.stocks, model.flows)
        for variable in group.values()
        if _needs_marker(variable, for_stella=False) != _needs_marker(variable, for_stella=True)
    ]
    if not affected:
        return None
    warning = (
        "Stella treats any local non-negative marker as true and its absence as false. "
        "This differs from the XMILE settings for: " + ", ".join(affected) + ". "
    )
    if model.additional_model_xml:
        return warning + "Shared defaults are preserved. Additional models are not checked."
    return warning + "Save a new .stmx copy for Stella or use .xmile to keep the declarations."


def _append_non_negative(lines: list[str], variable: Stock | Flow, for_stella: bool) -> None:
    if _needs_marker(variable, for_stella):
        tag = "<non_negative/>" if variable.non_negative else "<non_negative>false</non_negative>"
        lines.append(f"\t\t\t\t{tag}")


def gf_eqn_text(equation: str) -> str:
    """Equation text to export for a gf-bearing variable (spec form)."""
    match = _GRAPH_CALL.match(equation)
    return match.group(1).strip() if match else equation


def model_to_xml(
    model,
    auto_layout: bool = True,
    resolve_layout_violations: bool = False,
    compat_mode: str = "permissive",
    *,
    include_views: bool = True,
    for_stella: bool = False,
) -> str:
    """Generate XMILE XML string for the model.

    Args:
        auto_layout: If True, run automatic layout before export.
        resolve_layout_violations: If True, run post-processing to reduce
            overlaps/crossings before export.
        compat_mode: "permissive" emits best-effort XML and records warnings;
            "strict" raises on compatibility issues.
        include_views: Omit diagram computation and views for simulation if False.
        for_stella: Encode effective non-negative constraints as local markers.
    """
    model.require_complete_import()
    mode = model._validate_compat_mode(compat_mode)
    export_warnings = list(model.xmile_feature_report.preservation_warnings)

    def compat_issue(message: str):
        if mode == "strict":
            raise ValueError(message)
        export_warnings.append(message)

    if model.xmile_feature_report.preserved_only:
        if mode == "strict":
            from .xmile_features import UnsupportedModelFeatureError

            raise UnsupportedModelFeatureError(model.xmile_feature_report.preserved_only)
        export_warnings.extend(
            finding.message for finding in model.xmile_feature_report.preserved_only
        )

    # File defaults may govern stocks in unmodeled sections too.
    if model.additional_model_xml:
        for_stella = False
    if not for_stella and include_views:
        warning = stella_constraint_warning(model)
        if warning:
            export_warnings.insert(0, warning)

    for message in model.identifier_collisions():
        compat_issue(message)

    reserved_identifiers = find_stella_reserved_identifiers(
        [
            *(stock.name for stock in model.stocks.values()),
            *(flow.name for flow in model.flows.values()),
            *(aux.name for aux in model.auxs.values()),
        ]
    )
    if reserved_identifiers:
        if mode == "strict":
            raise StellaReservedIdentifierError(reserved_identifiers)
        export_warnings.extend(
            f"Variable '{name}' conflicts with a Stella/XMILE built-in and may be renamed by Stella"
            for name in reserved_identifiers
        )

    if not math.isfinite(model.sim_specs.dt):
        raise ValueError("sim_specs.dt must be finite")
    if model.sim_specs.dt <= 0:
        compat_issue(
            f"sim_specs.dt={model.sim_specs.dt} is invalid; exporting with default dt=0.25"
        )

    for flow in model.flows.values():
        if flow.from_stock is not None and flow.from_stock not in model.stocks:
            compat_issue(f"Flow '{flow.name}' references missing from_stock '{flow.from_stock}'")
        if flow.to_stock is not None and flow.to_stock not in model.stocks:
            compat_issue(f"Flow '{flow.name}' references missing to_stock '{flow.to_stock}'")

    for stock in model.stocks.values():
        for inflow in stock.inflows:
            if inflow not in model.flows:
                compat_issue(f"Stock '{stock.name}' references missing inflow '{inflow}'")
        for outflow in stock.outflows:
            if outflow not in model.flows:
                compat_issue(f"Stock '{stock.name}' references missing outflow '{outflow}'")

    for connector in model.connectors:
        if (
            connector.from_var not in model.stocks
            and connector.from_var not in model.flows
            and connector.from_var not in model.auxs
        ):
            compat_issue(f"Connector uid={connector.uid} source '{connector.from_var}' is missing")
        if (
            connector.to_var not in model.stocks
            and connector.to_var not in model.flows
            and connector.to_var not in model.auxs
        ):
            compat_issue(f"Connector uid={connector.uid} target '{connector.to_var}' is missing")

    for module in model.modules.values():
        for member in module.members:
            if (
                member not in model.stocks
                and member not in model.flows
                and member not in model.auxs
            ):
                compat_issue(f"Module '{module.name}' references missing member '{member}'")

    model.last_export_warnings = export_warnings

    if include_views and auto_layout:
        model._auto_layout()
        if model.modules:
            model.auto_place_module_boxes(only_missing=True)
    elif include_views:
        # Even with fixed/manual positions, derive dependent visual metadata:
        # flow paths (when unlocked) and connector angles.
        model._recalculate_flow_points(only_missing=True)
        model._snap_auto_geometry()
        model._calculate_connector_angles()
    if include_views and resolve_layout_violations:
        model._resolve_layout_violations()

    model._export_ns_prefix_by_uri = model._build_export_ns_prefixes()
    extra_ns_decls = " ".join(
        f'xmlns:{prefix}="{escape(uri)}"'
        for uri, prefix in sorted(model._export_ns_prefix_by_uri.items())
    )
    ns_suffix = f" {extra_ns_decls}" if extra_ns_decls else ""

    lines = []
    lines.append('<?xml version="1.0" encoding="utf-8"?>')
    root_attrs = {"version": "1.0", **model.xml_section_attrs.get("xmile", {})}
    lines.append(
        f'<xmile{model._format_extra_attrs(root_attrs)} xmlns="{XMILE_NS}" xmlns:isee="{ISEE_NS}"{ns_suffix}>'
    )

    # Header
    lines.append(f"\t<header{_section_attrs(model, 'header')}>")
    smile_attrs = {"version": "1.0", "namespace": "std, isee", **model.header_smile_extra_attrs}
    lines.append(f"\t\t<smile{model._format_extra_attrs(smile_attrs)}/>")
    lines.append(f"\t\t<name{_section_attrs(model, 'name')}>{escape(model.name)}</name>")
    lines.append(f"\t\t<uuid{_section_attrs(model, 'uuid')}>{escape(model.uuid)}</uuid>")
    model._append_xml_fragment(
        lines, model.source_vendor_xml or "<vendor>stella-mcp</vendor>", "\t\t"
    )
    model._append_xml_fragment(
        lines,
        model.source_product_xml or f'<product version="{__version__}">stella-mcp</product>',
        "\t\t",
    )
    # Producer fields belong to the source. Record our writer separately, and
    # keep its lineage when a template is instantiated with a new UUID.
    source = ""
    if model.source_uuid and model.source_uuid != model.uuid:
        source = f' source_uuid="{_attribute(model.source_uuid)}"'
    lines.append(f'\t\t<mcp:writer xmlns:mcp="urn:stella-mcp" version="{__version__}"{source}/>')
    for fragment in model.header_extra_children_xml:
        model._append_xml_fragment(lines, fragment, "\t\t")
    lines.append("\t</header>")

    # Sim specs
    export_dt = model.sim_specs.dt if model.sim_specs.dt > 0 else 0.25
    dt_str = model._dt_xml(export_dt)
    sim_attrs = dict(model.sim_specs.extra_attrs)
    if "xmile" not in model.xml_section_attrs:
        sim_attrs.setdefault("isee:sim_duration", "1.5")
        sim_attrs.setdefault("isee:simulation_delay", "0.0015")
        sim_attrs.setdefault("isee:restore_on_start", "false")
        sim_attrs.setdefault("isee:instantaneous_flows", "false")
    sim_attrs.update(method=model.sim_specs.method, time_units=model.sim_specs.time_units)
    lines.append(f"\t<sim_specs{model._format_extra_attrs(sim_attrs)}>")
    lines.append(
        f"\t\t<start{_section_attrs(model, 'start')}>{model._format_number(model.sim_specs.start)}</start>"
    )
    lines.append(
        f"\t\t<stop{_section_attrs(model, 'stop')}>{model._format_number(model.sim_specs.stop)}</stop>"
    )
    lines.append(f"\t\t{dt_str}")
    for fragment in model.sim_specs.extra_children_xml:
        model._append_xml_fragment(lines, fragment, "\t\t")
    lines.append("\t</sim_specs>")

    # Preferences
    if model.prefs_xml:
        model._append_xml_fragment(lines, model.prefs_xml, "\t")
    else:
        lines.append(
            '\t<isee:prefs show_module_prefix="true" live_update_on_drag="true" show_restore_buttons="false" layer="model" interface_scale_ui="true" interface_max_page_width="10000" interface_max_page_height="10000" interface_min_page_width="0" interface_min_page_height="0" saved_runs="5" keep="false" rifp="true"/>'
        )

    for fragment in model.root_extra_children_xml:
        if for_stella:
            fragment = _stella_behavior(fragment)
        model._append_xml_fragment(lines, fragment, "\t")

    # Model
    lines.append(f"\t<model{_section_attrs(model, 'model')}>")
    lines.append(f"\t\t<variables{_section_attrs(model, 'variables')}>")

    # Stocks
    for name in sorted(model.stocks):
        stock = model.stocks[name]
        display = _attribute(stock.name)
        stock_extra_attrs = model._format_extra_attrs(
            stock.extra_attrs,
            reserved_names={"name"},
        )
        lines.append(f'\t\t\t<stock name="{display}"{stock_extra_attrs}>')
        lines.append(f"\t\t\t\t<eqn>{escape(stock.initial_value)}</eqn>")
        for inflow in stock.inflows:
            lines.append(f"\t\t\t\t<inflow>{escape(inflow)}</inflow>")
        for outflow in stock.outflows:
            lines.append(f"\t\t\t\t<outflow>{escape(outflow)}</outflow>")
        _append_non_negative(lines, stock, for_stella)
        if stock.units:
            lines.append(f"\t\t\t\t<units>{escape(stock.units)}</units>")
        for fragment in stock.extra_children_xml:
            model._append_xml_fragment(lines, fragment, "\t\t\t\t")
        lines.append("\t\t\t</stock>")

    # Flows
    for name in sorted(model.flows):
        flow = model.flows[name]
        display = _attribute(flow.name)
        flow_extra_attrs = model._format_extra_attrs(
            flow.extra_attrs,
            reserved_names={"name"},
        )
        lines.append(f'\t\t\t<flow name="{display}"{flow_extra_attrs}>')
        if flow.graphical_function is not None:
            lines.append(f"\t\t\t\t<eqn>{escape(gf_eqn_text(flow.equation))}</eqn>")
            model._add_graphical_function_str(lines, flow.graphical_function)
        elif not flow.implicit_equation or flow.equation != "0":
            lines.append(f"\t\t\t\t<eqn>{escape(flow.equation)}</eqn>")
        _append_non_negative(lines, flow, for_stella)
        if flow.units:
            lines.append(f"\t\t\t\t<units>{escape(flow.units)}</units>")
        for fragment in flow.extra_children_xml:
            model._append_xml_fragment(lines, fragment, "\t\t\t\t")
        lines.append("\t\t\t</flow>")

    # Auxiliaries
    for name in sorted(model.auxs):
        aux = model.auxs[name]
        display = _attribute(aux.name)
        aux_extra_attrs = model._format_extra_attrs(
            aux.extra_attrs,
            reserved_names={"name"},
        )
        lines.append(f'\t\t\t<aux name="{display}"{aux_extra_attrs}>')
        if aux.graphical_function is not None:
            lines.append(f"\t\t\t\t<eqn>{escape(gf_eqn_text(aux.equation))}</eqn>")
            model._add_graphical_function_str(lines, aux.graphical_function)
        else:
            lines.append(f"\t\t\t\t<eqn>{escape(aux.equation)}</eqn>")
        if aux.units:
            lines.append(f"\t\t\t\t<units>{escape(aux.units)}</units>")
        for fragment in aux.extra_children_xml:
            model._append_xml_fragment(lines, fragment, "\t\t\t\t")
        lines.append("\t\t\t</aux>")

    # Modules/groups
    for name in sorted(model.modules):
        module = model.modules[name]
        display = _attribute(module.name)
        module_extra_attrs = model._format_extra_attrs(
            module.extra_attrs,
            reserved_names={"name"},
        )
        lines.append(f'\t\t\t<group name="{display}"{module_extra_attrs}>')
        for member in sorted(module.members):
            member_display = _attribute(model._display_name(member))
            lines.append(f'\t\t\t\t<entity name="{member_display}"/>')
        for fragment in module.extra_children_xml:
            model._append_xml_fragment(lines, fragment, "\t\t\t\t")
        lines.append("\t\t\t</group>")

    for fragment in model.variables_extra_children_xml:
        model._append_xml_fragment(lines, fragment, "\t\t\t")

    lines.append("\t\t</variables>")

    if include_views:
        _append_views(model, lines)
    for fragment in model.model_extra_children_xml:
        if for_stella:
            fragment = _stella_behavior(fragment)
        model._append_xml_fragment(lines, fragment, "\t\t")
    lines.append("\t</model>")
    for fragment in model.additional_model_xml:
        model._append_xml_fragment(lines, fragment, "\t")
    lines.append("</xmile>")

    return require_xml_text("\n".join(lines))


def _append_views(model, lines: list[str]) -> None:
    """Serialize the diagram for a normal, user-visible XMILE export."""
    lines.append(f"\t\t<views{_section_attrs(model, 'views')}>")
    if model.views_style_xml:
        model._append_xml_fragment(lines, model.views_style_xml, "\t\t\t")
    else:
        model._add_view_styles_str(lines)

    # Main view
    view_attrs = dict(model.view_extra_attrs)
    if "views" not in model.xml_section_attrs:
        view_attrs.setdefault("isee:show_pages", "false")
        view_attrs.setdefault("background", "white")
        view_attrs.setdefault("isee:popup_graphs_are_comparative", "true")
    view_attrs.setdefault("type", "stock_flow")
    view_attrs["page_width"] = model._format_number(model.view_page_width)
    view_attrs["page_height"] = model._format_number(model.view_page_height)
    view_attrs["isee:page_cols"] = str(model.view_page_columns)
    view_attrs["isee:page_rows"] = str(model.view_page_rows)
    lines.append(f"\t\t\t<view{model._format_extra_attrs(view_attrs)}>")
    if model.inner_view_style_xml:
        model._append_xml_fragment(lines, model.inner_view_style_xml, "\t\t\t\t")
    else:
        model._add_inner_view_styles_str(lines)

    # Module/group visuals (if view geometry is set)
    for module_name in sorted(model.modules):
        module = model.modules[module_name]
        has_geometry = None not in (module.x, module.y, module.width, module.height)
        has_style = any(
            value is not None
            for value in (
                module.border_color,
                module.background,
                module.font_color,
                module.font_size,
                module.label_side,
            )
        )
        has_view_extras = bool(module.view_extra_attrs or module.view_extra_children_xml)
        if not has_geometry and not has_style and not has_view_extras:
            continue
        display = _attribute(module.name)
        attrs = [f'name="{display}"']
        if module.x is not None:
            attrs.append(f'x="{_format_number(module.x)}"')
        if module.y is not None:
            attrs.append(f'y="{_format_number(module.y)}"')
        if module.width is not None:
            attrs.append(f'width="{_format_number(module.width)}"')
        if module.height is not None:
            attrs.append(f'height="{_format_number(module.height)}"')
        if module.border_color is not None:
            attrs.append(f'color="{escape(module.border_color)}"')
        if module.background is not None:
            attrs.append(f'background="{escape(module.background)}"')
        if module.font_color is not None:
            attrs.append(f'font_color="{escape(module.font_color)}"')
        if module.font_size is not None:
            attrs.append(f'font_size="{escape(module.font_size)}"')
        if module.label_side is not None:
            attrs.append(f'label_side="{escape(module.label_side)}"')
        module_view_extra_attrs = model._format_extra_attrs(
            module.view_extra_attrs,
            reserved_names={
                "x",
                "y",
                "width",
                "height",
                "name",
                "color",
                "background",
                "font_color",
                "font_size",
                "label_side",
            },
        )
        if module.view_extra_children_xml:
            lines.append(f"\t\t\t\t<group {' '.join(attrs)}{module_view_extra_attrs}>")
            for fragment in module.view_extra_children_xml:
                model._append_xml_fragment(lines, fragment, "\t\t\t\t\t")
            lines.append("\t\t\t\t</group>")
        else:
            lines.append(
                f"\t\t\t\t<group {' '.join(attrs)}{module_view_extra_attrs}/>"
            )  # self-closing

    # Stock visuals (positions guaranteed by _auto_layout)
    for name in sorted(model.stocks):
        stock = model.stocks[name]
        display = _attribute(stock.name)
        # Explicit stock dimensions switch Stella's x/y interpretation from
        # center coordinates to the upper-left corner. Preserve that distinction
        # so an unlocked default size does not become locked after a round-trip.
        # Computed hub sizes must also survive: the pipe ports use these bounds.
        if stock.size_locked or (stock.width, stock.height) != (Stock.width, Stock.height):
            sx = stock.x - stock.width / 2 if stock.x is not None else 0
            sy = stock.y - stock.height / 2 if stock.y is not None else 0
            size_attrs = (
                f' width="{_format_number(stock.width)}" height="{_format_number(stock.height)}"'
            )
        else:
            sx = stock.x if stock.x is not None else 0
            sy = stock.y if stock.y is not None else 0
            size_attrs = ""
        label_side = f' label_side="{stock.label_side}"' if stock.label_side else ""
        stock_view_extra_attrs = model._format_extra_attrs(
            stock.view_extra_attrs,
            reserved_names={"x", "y", "width", "height", "name", "label_side"},
        )
        attrs_text = (
            f'x="{sx}" y="{sy}"{size_attrs} name="{display}"{label_side}{stock_view_extra_attrs}'
        )
        _append_view_node(model, lines, "stock", attrs_text, stock.view_extra_children_xml)

    # Flow visuals (positions guaranteed by _auto_layout)
    for name in sorted(model.flows):
        flow = model.flows[name]
        display = _attribute(flow.name)
        fx = flow.x if flow.x is not None else 0
        fy = flow.y if flow.y is not None else 0
        label_side = f' label_side="{flow.label_side}"' if flow.label_side else ""
        flow_view_extra_attrs = model._format_extra_attrs(
            flow.view_extra_attrs,
            reserved_names={"x", "y", "name", "label_side"},
        )
        if flow.points or flow.view_extra_children_xml:
            lines.append(
                f'\t\t\t\t<flow x="{fx}" y="{fy}" name="{display}"{label_side}{flow_view_extra_attrs}>'
            )
            if flow.points:
                lines.append("\t\t\t\t\t<pts>")
                for px, py in flow.points:
                    lines.append(f'\t\t\t\t\t\t<pt x="{px}" y="{py}"/>')
                lines.append("\t\t\t\t\t</pts>")
            for fragment in flow.view_extra_children_xml:
                model._append_xml_fragment(lines, fragment, "\t\t\t\t\t")
            lines.append("\t\t\t\t</flow>")
        else:
            lines.append(
                f'\t\t\t\t<flow x="{fx}" y="{fy}" name="{display}"{label_side}{flow_view_extra_attrs}/>'
            )

    # Aux visuals (positions guaranteed by _auto_layout)
    for name in sorted(model.auxs):
        aux = model.auxs[name]
        display = _attribute(aux.name)
        ax = aux.x if aux.x is not None else 0
        ay = aux.y if aux.y is not None else 0
        label_side = f' label_side="{aux.label_side}"' if aux.label_side else ""
        aux_view_extra_attrs = model._format_extra_attrs(
            aux.view_extra_attrs,
            reserved_names={"x", "y", "name", "label_side"},
        )
        attrs_text = f'x="{ax}" y="{ay}" name="{display}"{label_side}{aux_view_extra_attrs}'
        _append_view_node(model, lines, "aux", attrs_text, aux.view_extra_children_xml)

    # Connector visuals
    for conn in sorted(model.connectors, key=lambda c: c.uid):
        conn_extra_attrs = model._format_extra_attrs(
            conn.extra_attrs,
            reserved_names={"uid", "angle"},
        )
        lines.append(f'\t\t\t\t<connector uid="{conn.uid}" angle="{conn.angle}"{conn_extra_attrs}>')
        lines.append(f"\t\t\t\t\t<from>{escape(conn.from_var)}</from>")
        lines.append(f"\t\t\t\t\t<to>{escape(conn.to_var)}</to>")
        connector_points = _stella_connector_points(conn)
        if connector_points:
            lines.append("\t\t\t\t\t<pts>")
            for px, py in connector_points:
                lines.append(f'\t\t\t\t\t\t<pt x="{px}" y="{py}"/>')
            lines.append("\t\t\t\t\t</pts>")
        for fragment in conn.extra_children_xml:
            model._append_xml_fragment(lines, fragment, "\t\t\t\t\t")
        lines.append("\t\t\t\t</connector>")

    for fragment in model.view_extra_children_xml:
        model._append_xml_fragment(lines, fragment, "\t\t\t\t")
    lines.append("\t\t\t</view>")
    for fragment in model.views_extra_children_xml:
        model._append_xml_fragment(lines, fragment, "\t\t\t")
    lines.append("\t\t</views>")


def _append_view_node(model, lines: list[str], tag: str, attrs: str, fragments: list[str]) -> None:
    if not fragments:
        lines.append(f"\t\t\t\t<{tag} {attrs}/>")
        return
    lines.append(f"\t\t\t\t<{tag} {attrs}>")
    for fragment in fragments:
        model._append_xml_fragment(lines, fragment, "\t\t\t\t\t")
    lines.append(f"\t\t\t\t</{tag}>")
