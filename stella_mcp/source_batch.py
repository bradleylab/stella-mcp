"""Bounded source reads and workspace-local compare-and-swap receipts."""

import copy
import hashlib
import json

from mcp.types import Tool

from .model_types import xmile_name
from .source_document import _validate_scalar, plan_edit
from .source_xml import index_xml, unique
from .tool_results import BatchItemError, success_result
from .xmile_features import findall_children

NAMES = ("query_scalars", "batch_edit")
MAX_RECEIPTS = 128
MAX_BYTES = 32768


def tools():
    text = {"type": "string", "minLength": 1, "maxLength": 512}
    fields = {"name": text, "before": text, "after": text}
    edit = {
        "type": "object",
        "properties": fields,
        "required": list(fields),
        "additionalProperties": False,
    }
    digest = {"type": "string", "pattern": "^[0-9a-f]{64}$"}

    def tool(name, description, inputs, required, outputs, keys):
        return Tool(
            name=name,
            description=description,
            input_schema={
                "type": "object",
                "properties": inputs,
                "required": required,
                "additionalProperties": False,
            },
            output_schema={
                "$schema": "https://json-schema.org/draft/2020-12/schema",
                "type": "object",
                "properties": outputs,
                "required": keys,
            },
        )

    return [
        tool(
            "query_scalars",
            "Page strict source parent auxiliaries by exact names; protected rows omit equations. Repeat filters with cursor.",
            {
                "model_id": text,
                "names": {
                    "type": "array",
                    "items": text,
                    "uniqueItems": True,
                    "minItems": 1,
                    "maxItems": 300,
                },
                "limit": {"type": "integer", "minimum": 1, "maximum": 50},
                "cursor": text,
            },
            ["model_id"],
            {
                "revision": digest,
                "rows": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "eligible": {"type": "boolean"},
                            "equation": text,
                            "units": {"type": ["string", "null"]},
                            "reason": {"type": "string"},
                        },
                        "required": ["name", "eligible"],
                        "oneOf": [{"required": ["equation", "units"]}, {"required": ["reason"]}],
                    },
                },
                "cursor": {"type": ["string", "null"]},
            },
            ["revision", "rows", "cursor"],
        ),
        tool(
            "batch_edit",
            "Preview 1–50 exact parent scalar replacements with expected_revision and unique request_id. Apply identical edits with preview_digest. Status by model_id and request_id. Never saves.",
            {
                "model_id": text,
                "request_id": text,
                "action": {
                    "type": "string",
                    "enum": ["preview", "apply", "status"],
                    "default": "preview",
                },
                "expected_revision": digest,
                "preview_digest": digest,
                "edits": {"type": "array", "minItems": 1, "maxItems": 50, "items": edit},
            },
            ["model_id", "request_id"],
            {
                "status": {"enum": ["preview", "committed", "unknown"]},
                "model_id": text,
                "request_id": text,
                "revision": digest,
                "previous_revision": digest,
                "preview_digest": digest,
                "diff": {"type": "array", "items": edit},
            },
            ["status", "model_id", "request_id"],
        ),
    ]


def _encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def _digest(value):
    return hashlib.sha256(_encode(value)).hexdigest()


def _result(data):
    raw = _encode(data)
    if len(raw) > MAX_BYTES:
        raise ValueError("Result too large; narrow the request")
    return success_result(raw.decode(), copy.deepcopy(data))


def _targets(model):
    doc = model.document
    doc.check_source()
    root, spans = index_xml(doc.source)
    parents = findall_children(root, "model", all_namespaces=True)
    if len(parents) > 1 and (parents[0].get("name") or any(not p.get("name") for p in parents[1:])):
        raise ValueError("Ambiguous parent model")
    nodes = {
        n.get("name"): n for n in unique(parents[0], "variables") if xmile_name(n.tag) == "aux"
    }
    return {
        aux.name: (aux, nodes.get(aux.name), spans, doc.baseline.auxs[key])
        for key, aux in model.auxs.items()
    }


def _scalar(target):
    if target is None:
        raise ValueError("Unknown parent auxiliary")
    aux, node, spans, baseline = target
    if (
        node is None
        or aux.graphical_function
        or any(xmile_name(n.tag) in {"dimensions", "element", "gf"} for n in node)
    ):
        raise ValueError("Protected auxiliary")
    eq = unique(node, "eqn")
    if not spans[eq].plain or eq.text is None or eq.text != baseline.equation:
        raise ValueError("Protected equation")
    if len(aux.name) > 512 or len(aux.equation) > 512:
        raise ValueError("Target exceeds batch input limits")
    _validate_scalar(eq.text)
    _validate_scalar(aux.equation)
    return aux


def _query(model, args):
    targets = _targets(model)
    names = args.get("names") or sorted(targets)
    revision = model.document.revision

    def cursor(offset):
        return f"{offset}:" + _digest(
            [
                model.document.instance,
                args["model_id"],
                revision,
                args.get("names"),
                args.get("limit"),
                offset,
            ]
        )

    start = 0
    if "cursor" in args:
        start = int(args["cursor"].split(":")[0])
        if not 0 < start < len(names) or args["cursor"] != cursor(start):
            raise ValueError("Invalid or stale cursor")
    rows = []
    size = 0
    for name in names[start : start + int(args.get("limit", 50))]:
        try:
            aux = _scalar(targets.get(name))
            row = dict(name=name, eligible=True, equation=aux.equation, units=aux.units)
        except ValueError as exc:
            row = dict(name=name, eligible=False, reason=str(exc))
        size += len(_encode(row)) + 1
        if size > MAX_BYTES - 256:
            if not rows:
                raise ValueError("Row too large")
            break
        rows.append(row)
    end = start + len(rows)
    return _result(
        dict(rows=rows, revision=revision, cursor=cursor(end) if end < len(names) else None)
    )


def handler(name, state_for_call):
    def run(args):
        state = state_for_call()
        key = args["model_id"]
        model = state.models.get(key)
        if name == "query_scalars":
            if not model or not model.document or not model.document.strict:
                raise ValueError("Strict source document required")
            return _query(model, args)
        action = args.get("action", "preview")
        rid = args["request_id"]
        receipt = state.receipts.get(rid)
        if action == "status":
            if set(args) != {"action", "model_id", "request_id"}:
                raise ValueError("Status takes only model_id and request_id")
            if receipt and receipt["model_id"] == key:
                return _result(receipt)
            return _result(dict(model_id=key, request_id=rid, status="unknown"))
        if not {"expected_revision", "edits"} <= args.keys():
            raise ValueError("Require edits and expected_revision")
        revision = args["expected_revision"]
        edits = args["edits"]
        if receipt:
            if (
                action == "apply"
                and receipt["preview_digest"] == args.get("preview_digest")
                and receipt["model_id"] == key
                and receipt["previous_revision"] == revision
                and receipt["diff"] == edits
            ):
                return _result(receipt)
            raise ValueError("Request ID already committed")
        if (
            not model
            or not model.document
            or not model.document.strict
            or model.document.revision != revision
        ):
            raise ValueError("Stale or missing source revision")
        digest = _digest([model.document.instance, key, rid, revision, edits])
        if action == "apply" and digest != args.get("preview_digest"):
            raise ValueError("Preview digest mismatch")
        if len(state.receipts) >= MAX_RECEIPTS:
            raise ValueError("Receipt capacity reached; start a new workspace")
        candidate = copy.deepcopy(model)
        targets = _targets(candidate)
        seen = set()
        for index, item in enumerate(edits):
            label = item["name"]
            try:
                if label in seen:
                    raise ValueError("Duplicate target")
                seen.add(label)
                aux = _scalar(targets.get(label))
                if aux.equation != item["before"]:
                    raise ValueError("Expected equation mismatch")
                _validate_scalar(item["after"])
                aux.equation = item["after"]
            except ValueError as exc:
                raise BatchItemError("edits", index, label, str(exc)) from exc
        plan_edit(candidate)
        data = dict(
            status="preview",
            request_id=rid,
            model_id=key,
            previous_revision=revision,
            revision=candidate.document.revision,
            preview_digest=digest,
            diff=copy.deepcopy(edits),
        )
        if action == "apply":
            data["status"] = "committed"
            state.models[key] = candidate
            state.receipts[rid] = data
        return _result(data)

    return run
