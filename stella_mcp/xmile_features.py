"""Detect XMILE constructs that require explicit compatibility handling."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Any

from .model_types import ISEE_NS, XMILE_NS, xmile_name

_PREFIXES = (f"{{{XMILE_NS}}}", f"{{{ISEE_NS}}}", "")


def find_child(parent: ET.Element, name: str) -> ET.Element | None:
    """Prefer standard XMILE fields over vendor-specific and bare fallbacks."""
    for prefix in _PREFIXES:
        node = parent.find(prefix + name)
        if node is not None:
            return node
    return None


def findall_children(
    parent: ET.Element, name: str, *, all_namespaces: bool = False
) -> list[ET.Element]:
    """Prefer a single namespace for lists: merging fallbacks can double a flow."""
    if all_namespaces:
        return [child for child in parent if xmile_name(child.tag) == name]
    for prefix in _PREFIXES:
        matches = parent.findall(prefix + name)
        if matches:
            return matches
    return []


def _truthy_flag(value: str | None) -> bool:
    return bool(value and value.strip().lower() not in {"0", "false", "no"})


@dataclass(frozen=True)
class XmileFeatureFinding:
    """One deterministic compatibility finding from an XMILE document."""

    code: str
    status: str
    message: str
    locations: tuple[str, ...]

    @property
    def count(self) -> int:
        return len(self.locations)

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "status": self.status,
            "message": self.message,
            "count": self.count,
            "locations": list(self.locations),
        }


@dataclass(frozen=True)
class XmileFeatureReport:
    """Feature support report retained with an imported model."""

    findings: tuple[XmileFeatureFinding, ...] = ()
    # Opaque presentation data warrants a warning, not a simulation refusal.
    preservation_warnings: tuple[str, ...] = ()

    @property
    def preserved_only(self) -> tuple[XmileFeatureFinding, ...]:
        return tuple(finding for finding in self.findings if finding.status == "preserved_only")

    @property
    def preserved_only_codes(self) -> tuple[str, ...]:
        return tuple(finding.code for finding in self.preserved_only)

    def to_dict(self) -> dict[str, Any]:
        return {
            "supported": not self.preserved_only,
            "findings": [finding.to_dict() for finding in self.findings],
        }


class UnsupportedModelFeatureError(ValueError):
    """Raised when strict or simulation behavior encounters preserved-only XMILE."""

    def __init__(self, findings: tuple[XmileFeatureFinding, ...]):
        self.findings = findings
        codes = ", ".join(finding.code for finding in findings)
        super().__init__(f"Unsupported XMILE model features: {codes}")

    @property
    def details(self) -> dict[str, Any]:
        return {
            "feature_codes": [finding.code for finding in self.findings],
            "findings": [finding.to_dict() for finding in self.findings],
        }


def detect_xmile_features(root: ET.Element) -> XmileFeatureReport:
    """Return preserved-only feature findings before model conversion."""
    findings: list[XmileFeatureFinding] = []
    models = findall_children(root, "model", all_namespaces=True)

    warnings: list[str] = []
    array_locations: list[str] = []
    lookup_locations: list[str] = []
    module_locations: list[str] = []
    unsupported: dict[str, list[str]] = {
        "conveyors": [],
        "queues": [],
        "aliases": [],
        "instantaneous_flows": [],
        "shadowed_variables": [],
    }
    if findall_children(root, "dimensions"):
        array_locations.append("/xmile/dimensions")
    for header in findall_children(root, "header", all_namespaces=True):
        for smile in findall_children(header, "smile", all_namespaces=True):
            if _truthy_flag(smile.get("uses_arrays")):
                array_locations.append("/xmile/header/smile/@uses_arrays")
    for specs in findall_children(root, "sim_specs", all_namespaces=True):
        for key, value in specs.items():
            if xmile_name(key) == "instantaneous_flows" and _truthy_flag(value):
                unsupported["instantaneous_flows"].append("/xmile/sim_specs/@instantaneous_flows")
    sections = [*models, *findall_children(root, "header", all_namespaces=True)]
    metadata = any(node.attrib for node in sections) or bool(set(root.attrib) - {"version"})
    for section in sections + findall_children(root, "sim_specs", all_namespaces=True):
        for node in section:
            name = xmile_name(node.tag)
            if name in {"name", "uuid", "variables", "views", "start", "stop", "dt"}:
                known = {"reciprocal"} if name == "dt" else set()
                if set(node.attrib) - known:
                    metadata = True
    if metadata:
        warnings.append("Additional XMILE model metadata is preserved but not interpreted")
    for model_index, model in enumerate(models):
        base = f"/xmile/model[{model_index}]"
        for views in findall_children(model, "views", all_namespaces=True):
            diagrams = findall_children(views, "view", all_namespaces=True)
            if len(diagrams) > 1:
                warnings.append(f"{base}: extra views are preserved but not rendered or edited")
            if any(xmile_name(n.tag) == "alias" for view in diagrams for n in view.iter()):
                warnings.append(f"{base}: diagram aliases are preserved but not rendered or edited")
        primary = find_child(model, "variables")
        for index, variables in enumerate(
            findall_children(model, "variables", all_namespaces=True)
        ):
            if variables is not primary and len(variables):
                unsupported["shadowed_variables"].append(f"{base}/variables[{index}]")
            for variable in variables:
                kind = xmile_name(variable.tag)
                if kind is None:
                    continue
                location = f"{base}/variables/{kind}[@name={variable.get('name', '')!r}]"
                if find_child(variable, "dimensions") is not None:
                    array_locations.append(f"{location}/dimensions")
                if kind == "gf":
                    lookup_locations.append(location)
                elif kind == "module":
                    module_locations.append(location)
                elif kind == "alias":
                    unsupported["aliases"].append(location)
                elif kind == "stock":
                    for marker in ("queue", "conveyor"):
                        if find_child(variable, marker) is not None:
                            unsupported[marker + "s"].append(f"{location}/{marker}")
    if array_locations:
        findings.append(
            XmileFeatureFinding(
                code="xmile.arrays",
                status="preserved_only",
                message=(
                    "XMILE arrays and dimensions are preserved for permissive "
                    "round-trips but are not modeled or simulated"
                ),
                locations=tuple(dict.fromkeys(array_locations)),
            )
        )

    if lookup_locations:
        findings.append(
            XmileFeatureFinding(
                code="xmile.standalone_lookups",
                status="preserved_only",
                message=(
                    "Standalone graphical functions are preserved for permissive "
                    "round-trips but are not modeled or simulated; use an inline lookup"
                ),
                locations=tuple(lookup_locations),
            )
        )
    if module_locations:
        findings.append(
            XmileFeatureFinding(
                code="xmile.module_instances",
                status="preserved_only",
                message=(
                    "XMILE module instances are preserved for permissive round-trips "
                    "but are not modeled or simulated"
                ),
                locations=tuple(module_locations),
            )
        )

    if len(models) > 1:
        findings.append(
            XmileFeatureFinding(
                code="xmile.nested_models",
                status="preserved_only",
                message=(
                    "Additional top-level XMILE models are preserved for permissive "
                    "round-trips but are not modeled or simulated"
                ),
                locations=tuple(
                    f"/xmile/model[{index}][@name={model.get('name', '')!r}]"
                    for index, model in enumerate(models[1:], start=1)
                ),
            )
        )

    for feature, locations in unsupported.items():
        if locations:
            findings.append(
                XmileFeatureFinding(
                    code=f"xmile.{feature}",
                    status="preserved_only",
                    message=(
                        f"XMILE {feature.replace('_', ' ')} are retained as XML only; "
                        "strict export and simulation are unavailable"
                    ),
                    locations=tuple(locations),
                )
            )
    return XmileFeatureReport(tuple(findings), tuple(warnings))


def ensure_supported_for_simulation(report: XmileFeatureReport) -> None:
    """Reject retained features that the PySD bridge cannot represent safely."""
    if report.preserved_only:
        raise UnsupportedModelFeatureError(report.preserved_only)
