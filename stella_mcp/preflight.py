"""Static project policy, not a solver compatibility or validation result."""

import hashlib
import json
import re
import sys
from collections import Counter
from fractions import Fraction
from xml.parsers.expat import ExpatError

from mcp.types import Tool

from .model_types import xmile_name
from .source_xml import index_xml
from .tool_results import success_result

NAME = "preflight_simlin"
MAX_BYTES = 1024 * 1024


def tool():
    args = {
        "model_id": {"type": "string", "minLength": 1},
        "expected_revision": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
    }
    fields = {
        "revision": args["expected_revision"],
        "policy": {"const": "scalar-euler-screen-v1"},
        "compatibility": {"const": "not_assessed"},
        "execution_available": {"const": False},
        "engine_invoked": {"const": False},
        "execution_reason": {"enum": ["darwin_no_verified_memory_limit", "no_validated_worker"]},
        "settings": {"type": "object"},
        "findings": {
            "type": "array",
            "items": {"type": "object", "required": ["code", "count", "message"]},
        },
    }
    return Tool(
        name=NAME,
        description="Static source screen for grid and structural risks. Does not run Simlin or verify compatibility.",
        input_schema={
            "type": "object",
            "properties": args,
            "required": list(args),
            "additionalProperties": False,
        },
        output_schema={
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "properties": fields,
            "required": list(fields),
        },
    )


class Refusal(ValueError):
    def __init__(self, reason):
        self.details = {"reason": reason}
        super().__init__(reason)


def number(text):
    if len(text) > 32 or not re.fullmatch(
        r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[Ee][+-]?[0-9]{1,2})?", text
    ):
        return None
    return Fraction(text)


def screen(root, preserved):
    counts = Counter(xmile_name(n.tag) for n in root.iter())
    findings = []
    settings = {}

    def flag(code, message, count=1):
        if count:
            findings.append(dict(code=code, message=message, count=count))

    flag(
        "arrays", "Inspect indexed equations separately.", counts["dimensions"] + counts["element"]
    )
    # Only direct declarations instantiate modules; views can draw one repeatedly.
    models = [node for node in root if xmile_name(node.tag) == "model"]
    instances = sum(
        xmile_name(node.tag) == "module"
        for model in models
        for group in model
        if xmile_name(group.tag) == "variables"
        for node in group
    )
    flag("modules", "Review declared module instances before simulation.", instances)
    flag("additional_models", "Review additional model definitions.", max(0, len(models) - 1))
    flag(
        "nonnegative",
        "Check flow floors and stock constraints against native results; engines may differ.",
        counts["non_negative"],
    )
    flag("preserved", "Review preserved features in inspect_model.", preserved)
    specs = [n for n in root if xmile_name(n.tag) == "sim_specs"]
    if len(specs) != 1:
        flag("spec_count", "Require exactly one explicit simulation specification.")
        return settings, findings
    spec = specs[0]
    method = spec.get("method", "").lower()
    settings["method"] = method if method in ("euler", "rk4", "rk2") else "unknown"
    if method != "euler":
        flag("method", "Screen requires explicit Euler.")
    units = spec.get("time_units", "")
    if re.fullmatch("[A-Za-z]{1,24}", units):
        settings["time_units"] = units
    else:
        flag("time_units", "Check missing or non-simple time unit label.")
    values = {}
    for key in ("start", "stop", "dt", "save_step"):
        nodes = [n for n in spec if xmile_name(n.tag) == key]
        if not nodes and key == "save_step":
            continue
        if len(nodes) != 1 or len(nodes[0]):
            flag(key, "Require one plain numeric field.")
            continue
        node = nodes[0]
        if node.get("reciprocal", "false").lower() not in ("false", "0"):
            flag("reciprocal", "Use explicit intervals for this screen.")
            continue
        text = (node.text or "").strip()
        value = number(text)
        if value is None:
            flag(key, "Require a bounded finite decimal.")
            continue
        settings[key] = text
        values[key] = value
    if {"start", "stop", "dt"} <= values.keys():
        dt = values["dt"]
        span = values["stop"] - values["start"]
        if dt <= 0 or span <= 0:
            flag("range", "Require positive DT and increasing time.")
        else:
            steps = span / dt
            if steps.denominator != 1:
                flag("unaligned", "Choose DT dividing the time span exactly.")
            if steps > 1000:
                flag("step_limit", "Screen limited to 1000 steps.")
            elif steps.denominator == 1:
                settings["steps"] = int(steps)
        if values.get("save_step", dt) != dt:
            flag("save_interval", "Require save step equal to DT.")
    return settings, findings


def snapshot(model, expected):
    doc = model.document
    if not doc or not doc.strict:
        raise Refusal("strict_source_required")
    data = doc.current
    if len(data) > MAX_BYTES:
        raise Refusal("snapshot_too_large")
    revision = hashlib.sha256(data).hexdigest()
    if revision != expected:
        raise Refusal("stale_revision")
    try:
        doc.check_source()
    except (OSError, ValueError) as exc:
        raise Refusal("source_changed") from exc
    try:
        root, _ = index_xml(data)
    except (ValueError, ExpatError, LookupError) as exc:
        raise Refusal("invalid_snapshot") from exc
    return root, revision


def preflight(model, expected):
    root, revision = snapshot(model, expected)
    settings, findings = screen(root, len(model.document.baseline.xmile_feature_report.preserved_only_codes))
    result = dict(
        policy="scalar-euler-screen-v1",
        revision=revision,
        compatibility="not_assessed",
        execution_available=False,
        engine_invoked=False,
        execution_reason="darwin_no_verified_memory_limit"
        if sys.platform == "darwin"
        else "no_validated_worker",
        settings=settings,
        findings=findings,
    )
    return success_result(json.dumps(result), result)
