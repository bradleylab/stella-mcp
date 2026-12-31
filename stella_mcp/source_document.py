"""Preserve Stella documents while applying a deliberately small set of edits."""

from __future__ import annotations

import copy
import hashlib
import math
import os
import re
import secrets
import stat
from dataclasses import dataclass, field, replace
from pathlib import Path
from xml.sax.saxutils import escape

from .equation_parser import identifier_key
from .model import StellaModel
from .model_types import require_xml_text, xmile_name
from .source_xml import index_xml, insertion, unique
from .xmile_export import stella_constraint_warning
from .xmile_features import find_child, findall_children
from .xmile_parse import parse_stmx_file

EDIT_TOOLS = {"update_aux", "add_stock", "add_flow", "add_connector"}


def _capture(path: Path):
    if not stat.S_ISREG(path.stat().st_mode):
        raise ValueError("Expected a regular Stella file")
    with path.open("rb") as stream:
        info = os.fstat(stream.fileno())
        data = stream.read()
    return data, (info.st_dev, info.st_ino)


@dataclass(frozen=True)
class Document:
    path: Path
    identity: tuple[int, int]
    source: bytes
    baseline: StellaModel
    current: bytes
    changes: tuple[dict, ...] = ()
    strict: bool = False
    instance: str = field(default_factory=lambda: secrets.token_hex(16), compare=False, repr=False)

    def __deepcopy__(self, memo):
        # The baseline and source are never mutated. Each commit replaces this record.
        return self

    @property
    def revision(self) -> str:
        return hashlib.sha256(self.current).hexdigest()

    def check_source(self) -> None:
        data, identity = _capture(self.path)
        if identity != self.identity or data != self.source:
            raise ValueError("Source changed since read_model; reopen before editing or saving")

    def describe(self) -> dict:
        return {
            "source_sha256": hashlib.sha256(self.source).hexdigest(),
            "revision": self.revision,
            "changes": copy.deepcopy(list(self.changes)),
            "protected_features": list(self.baseline.xmile_feature_report.preserved_only_codes),
            "scope": "parent model only",
            "operations": sorted(EDIT_TOOLS) if _can_append(self.baseline) else ["update_aux"],
            "limits": "Simple scalar equations only; additions require a clear stock-flow view.",
        }


def _can_append(model: StellaModel) -> bool:
    return not (
        model.xmile_feature_report.preserved_only
        or model.modules
        or model.view_extra_children_xml
        or model.views_extra_children_xml
    )


def read_document(path: Path, mode: str) -> StellaModel:
    """Keep native source separate from XMILE conversion and model construction."""
    if path.suffix.lower() != ".stmx":
        return parse_stmx_file(str(path), mode)
    path = path.absolute()
    data, identity = _capture(path)
    root, _ = index_xml(data)
    model = parse_stmx_file(str(path), mode, source_root=root)
    # Preserve the repair/conversion path for plain interchange files and the
    # editable builder path for simple, MCP-authored imports.
    header = find_child(root, "header")
    generated = header is not None and header.find("{urn:stella-mcp}writer") is not None
    product = find_child(header, "product") if header is not None else None
    generated = generated and product is not None and product.text == "stella-mcp"
    rich = (
        model.xmile_feature_report.preserved_only
        or model.views_extra_children_xml
        or model.view_extra_children_xml
    )
    no_views = not any(xmile_name(n.tag) == "views" for n in root.iter())
    if not rich and (
        generated
        or (no_views and stella_constraint_warning(model))
        or (mode == "permissive" and model.invalid_settings)
    ):
        return model
    if model.invalid_settings or model.incomplete_declarations or model.identifier_collisions():
        raise ValueError("Cannot safely index incomplete or ambiguous source; repair the original")
    parent = findall_children(root, "model", all_namespaces=True)[0]
    declarations = [
        identifier_key(node.get("name"))
        for group in findall_children(parent, "variables", all_namespaces=True)
        for node in group
        if xmile_name(node.tag) in {"stock", "flow", "aux", "module"} and node.get("name")
    ]
    if len(declarations) != len(set(declarations)):
        raise ValueError("Ambiguous parent declarations; repair duplicate names before editing")
    model.document = Document(path, identity, data, copy.deepcopy(model), data, strict=mode == "strict")
    return model


_NUMBER = r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?"
_POLICY = re.compile(
    rf"IF\s+TIME\s*(?:>=|<=|<>|=|<|>)\s*({_NUMBER})\s+THEN\s+({_NUMBER})\s+ELSE\s+({_NUMBER})",
    re.IGNORECASE | re.ASCII,
)


def _validate_scalar(text: str) -> None:
    # A deliberately closed grammar: no new dependency, array index or port.
    match = _POLICY.fullmatch(text.strip())
    values = match.groups() if match else (text.strip(),)
    if not all(re.fullmatch(_NUMBER, n) and math.isfinite(float(n)) for n in values):
        raise ValueError("Use a finite scalar or IF TIME comparison with two literal branches")


def _field_edits(original, model, variables, spans, edits, changes, requested):
    if original.auxs.keys() != model.auxs.keys():
        raise ValueError("Source edits cannot add, delete or rename auxiliaries")
    for key, before in original.auxs.items():
        after = model.auxs[key]
        if before == after and key != requested:
            continue
        if before.graphical_function or replace(after, equation=before.equation) != before:
            raise ValueError("Only a plain auxiliary equation can change in a source document")
        targets = [
            n for n in variables if xmile_name(n.tag) == "aux" and n.get("name") == before.name
        ]
        if len(targets) != 1:
            raise ValueError(f"Ambiguous parent auxiliary: {key}")
        target = targets[0]
        if any(xmile_name(n.tag) in {"dimensions", "element", "gf"} for n in target):
            raise ValueError(f"Indexed or graphical equation is protected: {key}")
        eq = unique(target, "eqn")
        span = spans[eq]
        if not span.plain or eq.text != before.equation:
            raise ValueError(f"Not a simple text equation: {key}")
        _validate_scalar(before.equation)
        _validate_scalar(after.equation)
        if before == after:
            continue
        text = escape(require_xml_text(after.equation)).replace("\r", "&#13;")
        edits.append((span.start, span.end, text.encode()))
        changes.append(
            {
                "operation": "update_aux",
                "name": before.name,
                "before": before.equation,
                "after": after.equation,
            }
        )


def _append(original, model, data, spans, parent, variables, edits, changes):
    from .source_geometry import additions

    if not _can_append(original):
        raise ValueError("Cannot add objects across preserved model or diagram boundaries")
    views = unique(parent, "views")
    view = unique(views, "view")
    if view.get("type") != "stock_flow":
        raise ValueError("A single stock-flow view is required")
    for c in model.connectors[len(original.connectors) :]:
        if any(n.get("uid") == str(c.uid) for n in view.iter()):
            raise ValueError("Connector UID is already used")
    declarations, visuals = additions(original, model)
    edits.extend(
        [insertion(data, spans, variables, declarations), insertion(data, spans, view, visuals)]
    )
    for kind in ("stock", "flow"):
        group = getattr(model, kind + "s")
        for key in group.keys() - getattr(original, kind + "s").keys():
            changes.append({"operation": "add_" + kind, "name": group[key].name})
    for c in model.connectors[len(original.connectors) :]:
        changes.append({"operation": "add_connector", "from": c.from_var, "to": c.to_var})


def plan_edit(model: StellaModel, requested: str | None = None) -> None:
    """Validate the complete draft against its immutable parent, then re-index the result."""
    doc = model.document
    doc.check_source()
    original = doc.baseline
    for attribute, value in vars(original).items():
        if attribute not in {
            "document",
            "auxs",
            "stocks",
            "flows",
            "connectors",
            "_connector_uid",
            "last_export_warnings",
        }:
            if getattr(model, attribute) != value:
                raise ValueError(f"Unexpected change to {attribute}")
    for group in ("stocks", "flows"):
        if any(getattr(model, group).get(k) != v for k, v in getattr(original, group).items()):
            raise ValueError(f"Cannot change existing {group} in a source document")
    if model.connectors[: len(original.connectors)] != original.connectors:
        raise ValueError("Cannot rewrite existing connectors")
    data = doc.source
    root, spans = index_xml(data)
    parents = findall_children(root, "model", all_namespaces=True)
    parent = parents[0]
    if len(parents) > 1 and (parent.get("name") or any(not p.get("name") for p in parents[1:])):
        raise ValueError("Cannot uniquely identify the parent model")
    variables = unique(parent, "variables")
    edits, changes = [], []
    _field_edits(original, model, variables, spans, edits, changes, requested)
    if (
        model.stocks != original.stocks
        or model.flows != original.flows
        or model.connectors != original.connectors
    ):
        _append(original, model, data, spans, parent, variables, edits, changes)
    limit = len(data)
    for start, end, replacement in sorted(edits, reverse=True):
        if not 0 <= start <= end <= limit:
            raise ValueError("Overlapping or invalid source edits")
        data = data[:start] + replacement + data[end:]
        limit = start

    rebuilt = parse_stmx_file(str(doc.path), "strict", source_root=index_xml(data)[0])
    if (
        rebuilt.auxs != model.auxs
        or rebuilt.stocks.keys() != model.stocks.keys()
        or rebuilt.flows.keys() != model.flows.keys()
        or len(rebuilt.connectors) != len(model.connectors)
    ):
        raise ValueError("Patched XML does not match the requested changes")
    for k in model.stocks.keys() - original.stocks.keys():
        expected, actual = model.stocks[k], rebuilt.stocks[k]
        if (expected.initial_value, expected.inflows, expected.units, expected.non_negative) != (
            actual.initial_value,
            actual.inflows,
            actual.units,
            actual.non_negative,
        ):
            raise ValueError("Inserted stock does not round-trip")
        model.stocks[k] = actual
    for k in model.flows.keys() - original.flows.keys():
        expected, actual = model.flows[k], rebuilt.flows[k]
        if (expected.equation, expected.to_stock, expected.units, expected.non_negative) != (
            actual.equation,
            actual.to_stock,
            actual.units,
            actual.non_negative,
        ):
            raise ValueError("Inserted flow does not round-trip")
        model.flows[k] = actual
    model.connectors = rebuilt.connectors
    model.document = replace(doc, current=data, changes=tuple(changes))
