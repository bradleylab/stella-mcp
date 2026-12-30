"""XMILE parsing and compatibility-preservation logic."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path

from .equation_parser import (
    StellaReservedIdentifierError,
    find_stella_reserved_identifiers,
    identifier_key,
)
from .model import StellaModel
from .model_types import (
    ISEE_NS,
    Aux,
    Connector,
    Flow,
    GraphicalFunction,
    Module,
    Stock,
    xmile_name,
)
from .xmile_export import stella_constraint_warning
from .xmile_features import (
    UnsupportedModelFeatureError,
    detect_xmile_features,
    find_child,
    findall_children,
)


def parse_stmx_file(
    filepath: str, compat_mode: str = "permissive", *, source_root: ET.Element | None = None,
) -> StellaModel:
    """Parse an existing .stmx file and return a StellaModel.

    Args:
        filepath: Path to .stmx file.
        compat_mode: "permissive" records compatibility warnings and keeps parsing.
            "strict" raises on compatibility issues.
    """
    mode = StellaModel._validate_compat_mode(compat_mode)
    compat_warnings: list[str] = []

    def compat_issue(message: str):
        if mode == "strict":
            raise ValueError(message)
        compat_warnings.append(message)

    root = ET.parse(filepath).getroot() if source_root is None else source_root
    model_elems = findall_children(root, "model", all_namespaces=True)
    if xmile_name(root.tag) != "xmile" or not model_elems:
        raise ValueError("Expected an XMILE document with an xmile root and a model")
    feature_report = detect_xmile_features(root)
    protected = {"xmile.arrays", "xmile.module_instances", "xmile.nested_models"}
    can_preserve = source_root is not None and set(feature_report.preserved_only_codes) <= protected
    if mode == "strict" and feature_report.preserved_only and not can_preserve:
        raise UnsupportedModelFeatureError(feature_report.preserved_only)
    compat_warnings.extend(finding.message for finding in feature_report.preserved_only)
    compat_warnings.extend(feature_report.preservation_warnings)

    isee = f"{{{ISEE_NS}}}"

    def collect_extra_attrs(elem: ET.Element, known_attr_names: set[str]) -> dict[str, str]:
        return {key: value for key, value in elem.items() if key not in known_attr_names}

    def collect_extra_children(elem: ET.Element, known_child_names: set[str]) -> list[str]:
        extras: list[str] = []
        for child in list(elem):
            if child.tag == "{urn:stella-mcp}writer" and xmile_name(elem.tag) == "header":
                continue
            name = xmile_name(child.tag)
            if name in known_child_names:
                if name in {
                    "variables",
                    "sim_specs",
                    "header",
                    "eqn",
                    "units",
                    "views",
                } and child is not find_child(elem, name):
                    extras.append(ET.tostring(child, encoding="unicode"))
                    compat_warnings.append(f"Additional {name} metadata preserved as opaque XML")
                continue
            extras.append(ET.tostring(child, encoding="unicode"))
        return extras

    def parse_point_list(text: str | None, context: str, sep: str | None = None) -> list[float]:
        if not text:
            return []
        # XMILE point lists are comma-separated by default, with an optional
        # sep attribute; exports from older versions of this package used
        # spaces, so whitespace splitting is kept as the fallback.
        if sep and sep.isspace():
            tokens = text.split()
        elif sep:
            tokens = text.split(sep)
        elif "," in text:
            tokens = text.split(",")
        else:
            tokens = text.split()
        values: list[float] = []
        for raw in tokens:
            raw = raw.strip()
            try:
                values.append(float(raw))
            except ValueError as exc:
                raise ValueError(f"Invalid numeric value '{raw}' in {context}") from exc
        return values

    def parse_optional_float(value: str | None, context: str) -> float | None:
        if value is None:
            return None
        try:
            number = float(value)
            if not math.isfinite(number):
                raise ValueError
            return number
        except ValueError:
            compat_issue(f"Invalid numeric value '{value}' for {context}")
            return None

    def parse_font_points(value: str | None, context: str) -> float | None:
        if value is None:
            return None
        normalized = value.strip().lower()
        try:
            if normalized.endswith("pt"):
                points = float(normalized[:-2])
            elif normalized.endswith("px"):
                points = float(normalized[:-2]) * 72.0 / 96.0
            else:
                points = float(normalized)
        except ValueError:
            compat_issue(f"Invalid font size '{value}' for {context}")
            return None
        if points <= 0:
            compat_issue(f"Font size for {context} must be > 0, got {value}")
            return None
        return points

    def single_child(parent: ET.Element, tag: str, context: str) -> ET.Element | None:
        children = findall_children(parent, tag, all_namespaces=True)
        if len(children) > 1:
            raise ValueError(f"Duplicate {tag} in {context}")
        return children[0] if children else None

    def parse_gf(parent: ET.Element, context: str) -> GraphicalFunction | None:
        elem = single_child(parent, "gf", context)
        if elem is None:
            return None
        gf_type = elem.get("type")
        xpts_elem = single_child(elem, "xpts", context)
        xscale_elem = single_child(elem, "xscale", context)
        yscale_elem = single_child(elem, "yscale", context)
        ypts_elem = single_child(elem, "ypts", context)

        xpts = (
            parse_point_list(xpts_elem.text, f"{context}.xpts", sep=xpts_elem.get("sep"))
            if xpts_elem is not None
            else None
        )

        def scale(node: ET.Element | None) -> tuple[float, float] | None:
            if node is None:
                return None
            try:
                return float(node.attrib["min"]), float(node.attrib["max"])
            except (KeyError, ValueError) as exc:
                raise ValueError(
                    f"{context}.{xmile_name(node.tag)} requires numeric min and max"
                ) from exc

        ypts = parse_point_list(
            ypts_elem.text if ypts_elem is not None else None,
            f"{context}.ypts",
            sep=ypts_elem.get("sep") if ypts_elem is not None else None,
        )
        # yscale controls the display only. A missing display range can be
        # inferred from the points without changing the numerical model.
        try:
            yscale = scale(yscale_elem)
            if yscale is not None:
                GraphicalFunction.validate_scale("yscale", yscale)
        except ValueError as exc:
            compat_issue(f"{context}: {exc}; ignoring invalid display yscale")
            yscale = None
        lookup_name = elem.get("name")
        if lookup_name is not None and not lookup_name.strip():
            compat_issue(f"{context}: ignoring blank lookup name")
            lookup_name = None
        gf = GraphicalFunction(
            ypts=ypts,
            xscale=scale(xscale_elem),
            xpts=xpts,
            yscale=yscale,
            gf_type=gf_type if gf_type else None,
            name=lookup_name,
            extra_attrs=collect_extra_attrs(elem, {"name", "type"}),
            extra_children_xml=collect_extra_children(elem, {"xpts", "xscale", "yscale", "ypts"}),
        )
        # Dropping a malformed lookup would turn its input into its output.
        try:
            gf.validate()
        except ValueError as exc:
            raise ValueError(f"{context}: {exc}") from exc
        return gf

    def parse_required_name(elem: ET.Element, context: str) -> tuple[str, str] | None:
        raw_name = elem.get("name")
        if raw_name is None or not raw_name.strip():
            compat_issue(f"{context} is missing required name attribute and was skipped")
            return None
        norm_name = model._normalize_name(raw_name)
        return raw_name, norm_name

    # Get model name
    header = find_child(root, "header")
    name_elem = find_child(header, "name") if header is not None else None
    model_name = name_elem.text if name_elem is not None and name_elem.text else "Untitled"
    model = StellaModel(name=model_name)
    model.xmile_feature_report = feature_report
    model.xml_section_attrs["xmile"] = dict(root.attrib)
    if header is not None:
        model.xml_section_attrs["header"] = dict(header.attrib)
        uuid_elem = find_child(header, "uuid")
        for tag, node in (("name", name_elem), ("uuid", uuid_elem)):
            if node is not None and node.attrib:
                model.xml_section_attrs[tag] = dict(node.attrib)
        if uuid_elem is not None and uuid_elem.text:
            model.uuid = model.source_uuid = uuid_elem.text
        writer = header.find("{urn:stella-mcp}writer")
        if writer is not None and writer.get("source_uuid"):
            model.source_uuid = writer.get("source_uuid")
        vendor = find_child(header, "vendor")
        product = find_child(header, "product")
        if vendor is not None:
            model.source_vendor_xml = ET.tostring(vendor, encoding="unicode")
        if product is not None:
            model.source_product_xml = ET.tostring(product, encoding="unicode")
        smile_elem = find_child(header, "smile")
        if smile_elem is not None:
            model.header_smile_extra_attrs = dict(smile_elem.attrib)
        model.header_extra_children_xml = collect_extra_children(
            header,
            known_child_names={"smile", "name", "uuid", "vendor", "product"},
        )

    # Parse sim_specs
    sim_specs = find_child(root, "sim_specs")
    if sim_specs is not None:
        model.sim_specs.extra_attrs = collect_extra_attrs(
            sim_specs,
            known_attr_names={"method", "time_units"},
        )
        model.sim_specs.extra_children_xml = collect_extra_children(
            sim_specs,
            known_child_names={"start", "stop", "dt"},
        )
        for field in ("start", "stop", "dt"):
            node = single_child(sim_specs, field, "sim_specs")
            if node is None:
                continue
            attrs = collect_extra_attrs(node, {"reciprocal"} if field == "dt" else set())
            if attrs:
                model.xml_section_attrs[field] = attrs
            model.invalid_settings.add(field)
            value = parse_optional_float(node.text or "", f"sim_specs.{field}")
            if value is None:
                continue
            if field == "dt":
                reciprocal = node.get("reciprocal", "false").strip().lower()
                if reciprocal not in {"true", "false", "1", "0"}:
                    compat_issue(f"Invalid sim_specs.dt reciprocal attribute: {reciprocal!r}")
                    continue
                if value <= 0:
                    suffix = " reciprocal value" if reciprocal in {"true", "1"} else ""
                    compat_issue(f"sim_specs.dt{suffix} must be > 0, got {value}")
                    continue
                if reciprocal in {"true", "1"}:
                    value = 1.0 / value
                    if not math.isfinite(value):
                        compat_issue("sim_specs.dt reciprocal produces a non-finite time step")
                        continue
            setattr(model.sim_specs, field, value)
            model.invalid_settings.remove(field)

        method = sim_specs.get("method")
        if method:
            model.sim_specs.method = method

        time_units = sim_specs.get("time_units")
        if time_units:
            model.sim_specs.time_units = time_units

    prefs_elem = find_child(root, "prefs")
    if prefs_elem is not None:
        model.prefs_xml = ET.tostring(prefs_elem, encoding="unicode")

    # Find variables section
    model_elem = model_elems[0]
    model.xml_section_attrs["model"] = dict(model_elem.attrib)
    model.root_extra_children_xml = collect_extra_children(
        root,
        known_child_names={"header", "sim_specs", "prefs", "model"},
    )
    model.additional_model_xml = [
        ET.tostring(extra_model, encoding="unicode") for extra_model in model_elems[1:]
    ]
    variables = find_child(model_elem, "variables")
    if variables is not None:
        model.xml_section_attrs["variables"] = dict(variables.attrib)
        model.check_import_declarations(
            [
                (kind, child.get("name", ""))
                for child in variables
                if (kind := xmile_name(child.tag)) in {"stock", "flow", "aux"}
            ]
        )
        model.variables_extra_children_xml = collect_extra_children(
            variables,
            known_child_names={"stock", "flow", "aux", "group"},
        )

    def name_collides(norm_name: str) -> bool:
        return norm_name in model.stocks or norm_name in model.flows or norm_name in model.auxs

    def read_non_negative(parent: ET.Element, context: str) -> bool | None:
        node = single_child(parent, "non_negative", context)
        if node is None:
            return None
        value = (node.text or "").strip().lower()
        if value in ("", "true", "1"):
            return True
        if value in ("false", "0"):
            return False
        raise ValueError(f"Invalid non_negative value {value!r} for {context}")

    def inherited_default(kind: str) -> bool | None:
        # XMILE §2.6: the first applicable behavior wins, from local to global.
        for scope in (model_elem, root):
            if scope is None:
                continue
            behavior = single_child(scope, "behavior", "XMILE scope")
            if behavior is None:
                continue
            for parent in (single_child(behavior, kind, "behavior"), behavior):
                if parent is not None:
                    value = read_non_negative(parent, f"{kind} behavior")
                    if value is not None:
                        return value
        return None

    # Defaults also govern variables added after importing an empty model.
    model.stock_non_negative_default = inherited_default("stock")
    model.flow_non_negative_default = inherited_default("flow")
    if variables is not None:
        stock_default = bool(model.stock_non_negative_default)
        flow_default = bool(model.flow_non_negative_default)
        # Parse stocks
        for stock_elem in findall_children(variables, "stock", all_namespaces=True):
            parsed_name = parse_required_name(stock_elem, "stock")
            if parsed_name is None:
                continue
            name, norm_name = parsed_name
            if name_collides(norm_name):
                compat_issue(
                    f"Duplicate variable name '{name}' encountered; later occurrence skipped"
                )
                continue

            eqn = find_child(stock_elem, "eqn")
            initial_value = eqn.text if eqn is not None and eqn.text is not None else "0"
            units_elem = find_child(stock_elem, "units")
            units = (
                units_elem.text if units_elem is not None and units_elem.text is not None else ""
            )

            inflows = [inf.text for inf in findall_children(stock_elem, "inflow") if inf.text]
            outflows = [outf.text for outf in findall_children(stock_elem, "outflow") if outf.text]
            non_negative = read_non_negative(stock_elem, f"stock '{name}'")

            model.stocks[norm_name] = Stock(
                name=name,
                initial_value=initial_value,
                units=units,
                inflows=inflows,
                outflows=outflows,
                non_negative=stock_default if non_negative is None else non_negative,
                inherited_non_negative=stock_default if non_negative is None else None,
                extra_attrs=collect_extra_attrs(stock_elem, {"name"}),
                extra_children_xml=collect_extra_children(
                    stock_elem,
                    {"eqn", "inflow", "outflow", "non_negative", "units"},
                ),
            )

        # Parse flows
        for flow_elem in findall_children(variables, "flow", all_namespaces=True):
            parsed_name = parse_required_name(flow_elem, "flow")
            if parsed_name is None:
                continue
            name, norm_name = parsed_name
            if name_collides(norm_name):
                compat_issue(
                    f"Duplicate variable name '{name}' encountered; later occurrence skipped"
                )
                continue

            eqn = find_child(flow_elem, "eqn")
            equation = eqn.text if eqn is not None and eqn.text is not None else "0"
            gf = parse_gf(flow_elem, f"flow '{name}'")
            units_elem = find_child(flow_elem, "units")
            units = (
                units_elem.text if units_elem is not None and units_elem.text is not None else ""
            )
            non_negative = read_non_negative(flow_elem, f"flow '{name}'")

            model.flows[norm_name] = Flow(
                name=name,
                equation=equation,
                implicit_equation=eqn is None,
                units=units,
                non_negative=flow_default if non_negative is None else non_negative,
                inherited_non_negative=flow_default if non_negative is None else None,
                graphical_function=gf,
                extra_attrs=collect_extra_attrs(flow_elem, {"name"}),
                extra_children_xml=collect_extra_children(
                    flow_elem,
                    {"eqn", "gf", "non_negative", "units"},
                ),
            )

        # Parse auxiliaries
        for aux_elem in findall_children(variables, "aux", all_namespaces=True):
            parsed_name = parse_required_name(aux_elem, "aux")
            if parsed_name is None:
                continue
            name, norm_name = parsed_name
            if name_collides(norm_name):
                compat_issue(
                    f"Duplicate variable name '{name}' encountered; later occurrence skipped"
                )
                continue

            eqn = find_child(aux_elem, "eqn")
            equation = eqn.text if eqn is not None and eqn.text is not None else "0"
            gf = parse_gf(aux_elem, f"aux '{name}'")
            units_elem = find_child(aux_elem, "units")
            units = (
                units_elem.text if units_elem is not None and units_elem.text is not None else ""
            )

            model.auxs[norm_name] = Aux(
                name=name,
                equation=equation,
                units=units,
                graphical_function=gf,
                extra_attrs=collect_extra_attrs(aux_elem, {"name"}),
                extra_children_xml=collect_extra_children(
                    aux_elem,
                    {"eqn", "gf", "units"},
                ),
            )

        # Parse modules/groups
        for group_elem in findall_children(variables, "group", all_namespaces=True):
            parsed_name = parse_required_name(group_elem, "group")
            if parsed_name is None:
                continue
            name, norm_name = parsed_name

            members: list[str] = []
            for entity_elem in findall_children(group_elem, "entity", all_namespaces=True):
                entity_name = entity_elem.get("name")
                if not entity_name:
                    compat_issue(f"Module '{name}' includes entity with missing name; skipped")
                    continue
                norm_member = model.reference_key(entity_name)
                if norm_member not in members:
                    members.append(norm_member)

            if norm_name in model.modules:
                compat_issue(f"Duplicate module '{name}' encountered; merging members")
                existing = model.modules[norm_name]
                merged = existing.members + [m for m in members if m not in existing.members]
                existing.members = merged
                existing.extra_attrs.update(collect_extra_attrs(group_elem, {"name"}))
                existing.extra_children_xml.extend(collect_extra_children(group_elem, {"entity"}))
            else:
                model.modules[norm_name] = Module(name=name, members=members)
                model.modules[norm_name].extra_attrs = collect_extra_attrs(group_elem, {"name"})
                model.modules[norm_name].extra_children_xml = collect_extra_children(
                    group_elem,
                    {"entity"},
                )

    # Determine flow from/to stocks based on stock inflows/outflows
    for stock_name, stock in model.stocks.items():
        # Unlike declarations, flow references can use case and separator
        # equivalents. Resolve only after all declarations have been indexed.
        stock.inflows = [model.reference_key(name) for name in stock.inflows]
        stock.outflows = [model.reference_key(name) for name in stock.outflows]
        for inflow in stock.inflows:
            if inflow in model.flows:
                model.flows[inflow].to_stock = stock_name
            else:
                compat_issue(
                    f"Stock '{stock.name}' references inflow '{inflow}' that does not exist"
                )
        for outflow in stock.outflows:
            if outflow in model.flows:
                model.flows[outflow].from_stock = stock_name
            else:
                compat_issue(
                    f"Stock '{stock.name}' references outflow '{outflow}' that does not exist"
                )

    # Parse visual positions and connectors from views
    model.model_extra_children_xml = collect_extra_children(
        model_elem,
        known_child_names={"variables", "views"},
    )
    views = find_child(model_elem, "views")
    if views is not None:
        model.xml_section_attrs["views"] = dict(views.attrib)
        styles = findall_children(views, "style", all_namespaces=True)
        view_elems = findall_children(views, "view", all_namespaces=True)
        if styles:
            model.views_style_xml = ET.tostring(styles[0], encoding="unicode")
        model.views_extra_children_xml = collect_extra_children(
            views,
            known_child_names={"style", "view"},
        )
        if len(styles) > 1:
            model.views_extra_children_xml.extend(
                ET.tostring(style_elem, encoding="unicode") for style_elem in styles[1:]
            )
        if len(view_elems) > 1:
            model.views_extra_children_xml.extend(
                ET.tostring(view_elem, encoding="unicode") for view_elem in view_elems[1:]
            )
    view = view_elems[0] if views is not None and view_elems else None

    if view is not None:
        page_width = parse_optional_float(view.get("page_width"), "view.page_width")
        page_height = parse_optional_float(view.get("page_height"), "view.page_height")
        page_columns = parse_optional_float(
            view.get(f"{isee}page_cols") or view.get("page_cols"),
            "view.page_cols",
        )
        page_rows = parse_optional_float(
            view.get(f"{isee}page_rows") or view.get("page_rows"),
            "view.page_rows",
        )
        if page_width is not None and page_width > 0:
            model.view_page_width = page_width
        elif page_width is not None:
            compat_issue(f"view.page_width must be > 0, got {page_width}")
        if page_height is not None and page_height > 0:
            model.view_page_height = page_height
        elif page_height is not None:
            compat_issue(f"view.page_height must be > 0, got {page_height}")
        if page_columns is not None and page_columns >= 1 and page_columns.is_integer():
            model.view_page_columns = int(page_columns)
        elif page_columns is not None:
            compat_issue(f"view.page_cols must be a positive integer, got {page_columns}")
        if page_rows is not None and page_rows >= 1 and page_rows.is_integer():
            model.view_page_rows = int(page_rows)
        elif page_rows is not None:
            compat_issue(f"view.page_rows must be a positive integer, got {page_rows}")

        inner_styles = findall_children(view, "style")
        if inner_styles:
            inner_style = inner_styles[0]
            model.inner_view_style_xml = ET.tostring(inner_style, encoding="unicode")
            for element_kind, attribute_name in (
                ("stock", "view_stock_font_points"),
                ("flow", "view_flow_font_points"),
                ("aux", "view_aux_font_points"),
            ):
                element_style = find_child(inner_style, element_kind)
                raw_font_size = (
                    element_style.get("font_size")
                    if element_style is not None and element_style.get("font_size") is not None
                    else inner_style.get("font_size")
                )
                font_points = parse_font_points(
                    raw_font_size,
                    f"view.style.{element_kind}.font_size",
                )
                if font_points is not None:
                    setattr(model, attribute_name, font_points)
        model.view_extra_attrs = collect_extra_attrs(
            view,
            known_attr_names={
                "page_width",
                "page_height",
                "page_cols",
                "page_rows",
                f"{isee}page_cols",
                f"{isee}page_rows",
            },
        )
        model.view_extra_children_xml = collect_extra_children(
            view,
            known_child_names={"style", "stock", "flow", "aux", "group", "connector"},
        )
        if len(inner_styles) > 1:
            model.view_extra_children_xml.extend(
                ET.tostring(style_elem, encoding="unicode") for style_elem in inner_styles[1:]
            )

        def view_key(name: str, variables: dict) -> str:
            key = model.reference_key(name)
            if key not in variables and any(identifier_key(k) == identifier_key(name) for k in variables):
                compat_issue(f"Ambiguous view reference {name!r}; use an exact variable name.")
            return key

        # Extract stock positions from view
        for stock_elem in findall_children(view, "stock", all_namespaces=True):
            parsed_name = parse_required_name(stock_elem, "view.stock")
            if parsed_name is None:
                continue
            norm_name = view_key(parsed_name[0], model.stocks)
            x_attr = parse_optional_float(stock_elem.get("x"), f"view.stock[{norm_name}].x")
            y_attr = parse_optional_float(stock_elem.get("y"), f"view.stock[{norm_name}].y")
            width_attr = parse_optional_float(
                stock_elem.get("width"), f"view.stock[{norm_name}].width"
            )
            height_attr = parse_optional_float(
                stock_elem.get("height"), f"view.stock[{norm_name}].height"
            )
            if norm_name in model.stocks:
                # Stella stores stock x/y at the upper-left corner when that
                # dimension is explicit, but at the center when it is omitted.
                center_x = (
                    x_attr + width_attr / 2
                    if x_attr is not None and width_attr is not None
                    else x_attr
                )
                center_y = (
                    y_attr + height_attr / 2
                    if y_attr is not None and height_attr is not None
                    else y_attr
                )
                if x_attr is not None:
                    model.stocks[norm_name].x = center_x
                if y_attr is not None:
                    model.stocks[norm_name].y = center_y
                if x_attr is not None or y_attr is not None:
                    model.stocks[norm_name].position_source = "user"
                if width_attr is not None:
                    model.stocks[norm_name].width = width_attr
                    model.stocks[norm_name].size_locked = True
                if height_attr is not None:
                    model.stocks[norm_name].height = height_attr
                    model.stocks[norm_name].size_locked = True
                model.stocks[norm_name].view_extra_attrs = collect_extra_attrs(
                    stock_elem,
                    {"x", "y", "width", "height", "name", "label_side"},
                )
                model.stocks[norm_name].view_extra_children_xml = collect_extra_children(
                    stock_elem, set()
                )
                label_side = stock_elem.get("label_side")
                if label_side in {"top", "bottom", "left", "right"}:
                    model.stocks[norm_name].label_side = label_side
                elif label_side is not None:
                    compat_issue(f"Invalid label_side '{label_side}' for view.stock[{norm_name}]")

        # Extract flow positions from view
        for flow_elem in findall_children(view, "flow", all_namespaces=True):
            parsed_name = parse_required_name(flow_elem, "view.flow")
            if parsed_name is None:
                continue
            norm_name = view_key(parsed_name[0], model.flows)
            x_attr = parse_optional_float(flow_elem.get("x"), f"view.flow[{norm_name}].x")
            y_attr = parse_optional_float(flow_elem.get("y"), f"view.flow[{norm_name}].y")
            if norm_name in model.flows:
                if x_attr is not None:
                    model.flows[norm_name].x = x_attr
                if y_attr is not None:
                    model.flows[norm_name].y = y_attr
                if x_attr is not None or y_attr is not None:
                    model.flows[norm_name].position_source = "user"
                pts = find_child(flow_elem, "pts")
                if pts is not None:
                    points: list[tuple[float, float]] = []
                    for pt in findall_children(pts, "pt"):
                        px = parse_optional_float(pt.get("x"), f"view.flow[{norm_name}].pt.x")
                        py = parse_optional_float(pt.get("y"), f"view.flow[{norm_name}].pt.y")
                        if px is None or py is None:
                            continue
                        points.append((px, py))
                    if len(points) >= 2:
                        model.flows[norm_name].points = points
                        model.flows[norm_name].points_locked = True
                model.flows[norm_name].view_extra_attrs = collect_extra_attrs(
                    flow_elem,
                    {"x", "y", "name", "label_side"},
                )
                label_side = flow_elem.get("label_side")
                if label_side in {"top", "bottom", "left", "right"}:
                    model.flows[norm_name].label_side = label_side
                elif label_side is not None:
                    compat_issue(f"Invalid label_side '{label_side}' for view.flow[{norm_name}]")
                model.flows[norm_name].view_extra_children_xml = collect_extra_children(
                    flow_elem,
                    {"pts"},
                )

        # Extract aux positions from view
        for aux_elem in findall_children(view, "aux", all_namespaces=True):
            parsed_name = parse_required_name(aux_elem, "view.aux")
            if parsed_name is None:
                continue
            norm_name = view_key(parsed_name[0], model.auxs)
            x_attr = parse_optional_float(aux_elem.get("x"), f"view.aux[{norm_name}].x")
            y_attr = parse_optional_float(aux_elem.get("y"), f"view.aux[{norm_name}].y")
            if norm_name in model.auxs:
                if x_attr is not None:
                    model.auxs[norm_name].x = x_attr
                if y_attr is not None:
                    model.auxs[norm_name].y = y_attr
                if x_attr is not None or y_attr is not None:
                    model.auxs[norm_name].position_source = "user"
                model.auxs[norm_name].view_extra_attrs = collect_extra_attrs(
                    aux_elem,
                    {"x", "y", "name", "label_side"},
                )
                model.auxs[norm_name].view_extra_children_xml = collect_extra_children(
                    aux_elem, set()
                )
                label_side = aux_elem.get("label_side")
                if label_side in {"top", "bottom", "left", "right"}:
                    model.auxs[norm_name].label_side = label_side
                elif label_side is not None:
                    compat_issue(f"Invalid label_side '{label_side}' for view.aux[{norm_name}]")

        # Extract module/group view geometry
        for group_elem in findall_children(view, "group", all_namespaces=True):
            parsed_name = parse_required_name(group_elem, "view.group")
            if parsed_name is None:
                continue
            name, norm_name = parsed_name
            module = model.modules.get(norm_name)
            if module is None:
                module = Module(name=name)
                model.modules[norm_name] = module

            x_attr = parse_optional_float(group_elem.get("x"), f"view.group[{norm_name}].x")
            y_attr = parse_optional_float(group_elem.get("y"), f"view.group[{norm_name}].y")
            width_attr = parse_optional_float(
                group_elem.get("width"), f"view.group[{norm_name}].width"
            )
            height_attr = parse_optional_float(
                group_elem.get("height"), f"view.group[{norm_name}].height"
            )
            color_attr = group_elem.get("color")
            border_color_attr = group_elem.get("border_color")
            background_attr = group_elem.get("background")
            font_color_attr = group_elem.get("font_color")
            font_size_attr = group_elem.get("font_size")
            label_side_attr = group_elem.get("label_side")
            if x_attr is not None:
                module.x = x_attr
            if y_attr is not None:
                module.y = y_attr
            if width_attr is not None:
                module.width = width_attr
            if height_attr is not None:
                module.height = height_attr
            if color_attr is not None:
                module.border_color = color_attr
            elif border_color_attr is not None:
                module.border_color = border_color_attr
            if background_attr is not None:
                module.background = background_attr
            if font_color_attr is not None:
                module.font_color = font_color_attr
            if font_size_attr is not None:
                module.font_size = font_size_attr
            if label_side_attr is not None:
                module.label_side = label_side_attr
            module.view_extra_attrs = collect_extra_attrs(
                group_elem,
                {
                    "x",
                    "y",
                    "width",
                    "height",
                    "name",
                    "color",
                    "border_color",
                    "background",
                    "font_color",
                    "font_size",
                    "label_side",
                },
            )
            module.view_extra_children_xml = collect_extra_children(group_elem, set())

        # Module ports are opaque endpoints, not editable variables.
        ports = {
            model._normalize_name(node.get("name", ""))
            for node in variables if xmile_name(node.tag) == "module" and node.get("name")
        } if source_root is not None and variables is not None else set()
        # Extract connectors
        for conn_elem in findall_children(view, "connector", all_namespaces=True):
            if any(xmile_name(node.tag) == "alias" for node in conn_elem.iter()):
                model.view_extra_children_xml.append(ET.tostring(conn_elem, encoding="unicode"))
                continue
            uid_text = conn_elem.get("uid", "0")
            angle_text = conn_elem.get("angle")
            try:
                uid = int(uid_text)
            except ValueError:
                compat_issue(f"Connector uid '{uid_text}' is invalid; using 0")
                uid = 0
            angle = parse_optional_float(angle_text, f"connector[{uid}].angle")

            from_elem = find_child(conn_elem, "from")
            to_elem = find_child(conn_elem, "to")
            if from_elem is None or to_elem is None or not from_elem.text or not to_elem.text:
                compat_issue(f"Connector uid={uid} missing from/to endpoint; skipped")
                continue

            from_norm = model.reference_key(from_elem.text)
            to_norm = model.reference_key(to_elem.text)
            if not model._has_variable(from_norm) and from_norm not in ports:
                compat_issue(
                    f"Connector uid={uid} source '{from_norm}' does not match a model variable"
                )
            if not model._has_variable(to_norm) and to_norm not in ports:
                compat_issue(
                    f"Connector uid={uid} target '{to_norm}' does not match a model variable"
                )

            connector = Connector(
                uid=uid,
                from_var=from_norm,
                to_var=to_norm,
                angle=angle if angle is not None else 0.0,
                angle_locked=angle is not None,
                extra_attrs=collect_extra_attrs(conn_elem, {"uid", "angle"}),
                extra_children_xml=collect_extra_children(conn_elem, {"from", "to", "pts"}),
            )
            pts_elem = find_child(conn_elem, "pts")
            if pts_elem is not None:
                points: list[tuple[float, float]] = []
                for pt_elem in findall_children(pts_elem, "pt"):
                    px = parse_optional_float(pt_elem.get("x"), f"connector[{uid}].pt.x")
                    py = parse_optional_float(pt_elem.get("y"), f"connector[{uid}].pt.y")
                    if px is None or py is None:
                        continue
                    points.append((px, py))
                if points:
                    connector.points = points
                    connector.points_locked = True
            model.connectors.append(connector)
            model._connector_uid = max(model._connector_uid, uid)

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
        compat_warnings.extend(
            f"Variable '{name}' conflicts with a Stella/XMILE built-in and may be renamed by Stella"
            for name in reserved_identifiers
        )

    if Path(filepath).suffix.lower() == ".stmx":
        warning = stella_constraint_warning(model)
        if warning:
            compat_warnings.insert(0, warning)
    model.compatibility_warnings = compat_warnings
    return model
