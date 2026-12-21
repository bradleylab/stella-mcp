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
        return [child for prefix in _PREFIXES for child in parent.findall(prefix + name)]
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

    array_locations: list[str] = []
    if findall_children(root, "dimensions"):
        array_locations.append("/xmile/dimensions")
    headers = findall_children(root, "header")
    if headers:
        smiles = findall_children(headers[0], "smile")
        if smiles and _truthy_flag(smiles[0].get("uses_arrays")):
            array_locations.append("/xmile/header/smile/@uses_arrays")
    for model_index, model in enumerate(models):
        variables = findall_children(model, "variables")
        if not variables:
            continue
        for variable in list(variables[0]):
            kind = xmile_name(variable.tag)
            if kind is not None and findall_children(variable, "dimensions"):
                variable_name = variable.get("name", "")
                array_locations.append(
                    f"/xmile/model[{model_index}]/variables/{kind}"
                    f"[@name={variable_name!r}]/dimensions"
                )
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

    lookup_locations: list[str] = []
    module_locations: list[str] = []
    for model_index, model in enumerate(models):
        variables = findall_children(model, "variables")
        if not variables:
            continue
        for lookup in findall_children(variables[0], "gf"):
            lookup_locations.append(
                f"/xmile/model[{model_index}]/variables/gf[@name={lookup.get('name', '')!r}]"
            )
        for module in findall_children(variables[0], "module"):
            module_locations.append(
                f"/xmile/model[{model_index}]/variables/module"
                f"[@name={module.get('name', '')!r}]"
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

    return XmileFeatureReport(findings=tuple(findings))


def ensure_supported_for_simulation(report: XmileFeatureReport) -> None:
    """Reject retained features that the PySD bridge cannot represent safely."""
    if report.preserved_only:
        raise UnsupportedModelFeatureError(report.preserved_only)
