"""Bounded structural evidence, never simulation or feedback attribution."""

import json
import re
from collections import defaultdict

from mcp.types import Tool

from .equation_parser import STELLA_RESERVED_TOKENS, identifier_key
from .model_types import ISEE_NS, XMILE_NS, xmile_name
from .preflight import Refusal, snapshot
from .source_xml import unique
from .tool_results import success_result

NAME = "structural_evidence"
ID = r"[A-Za-z][A-Za-z0-9_]{0,47}"


def tool():
    args = {
        "model_id": {"type": "string", "minLength": 1},
        "expected_revision": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
    }
    fields = {
        "revision": args["expected_revision"],
        "scope": {"const": "partial_structure_only"},
        "engine_invoked": {"const": False},
        "nodes": {"type": "array", "maxItems": 128},
        "edges": {"type": "array", "maxItems": 256},
        "cycles": {"type": "array", "maxItems": 32},
        "cycle_limits": {"type": "array"},
        "omitted": {"type": "array"},
        "lookup_targets": {"type": "array", "items": {"type": "integer"}},
        "lookup_inputs": {
            "type": "array",
            "maxItems": 128,
            "items": {
                "type": "object",
                "required": ["target", "source", "locator", "status", "response", "sign"],
                "properties": {
                    "target": {"type": "integer"},
                    "source": {"type": ["integer", "null"]},
                    "locator": {"type": "string"},
                    "status": {"enum": ["direct", "unresolved", "opaque"]},
                    "reason": {"enum": ["unknown_identifier", "builtin", "not_single_identifier"]},
                    "response": {"const": "unknown"},
                    "sign": {"const": "unknown"},
                },
            },
        },
        "declared_inputs": {
            "type": "array",
            "maxItems": 256,
            "items": {
                "type": "object",
                "required": ["source", "target", "status", "origin", "sign"],
                "properties": {
                    "source": {"type": "integer"},
                    "target": {"type": "integer"},
                    "status": {"enum": ["observed", "unconfirmed", "not_assessable"]},
                    "origin": {"const": "isee:dependencies"},
                    "sign": {"const": "unknown"},
                },
            },
        },
        "unmatched_annotations": {"type": "integer"},
    }
    return Tool(
        name=NAME,
        description="Partial source graph only. Cycles do not establish feedback effects; missing cycles do not exclude loops.",
        input_schema={
            "type": "object",
            "properties": args,
            "required": list(args),
            "additionalProperties": False,
        },
        output_schema={"type": "object", "properties": fields, "required": list(fields)},
    )


def terms(text):
    """None omits the entire expression. A list holds nominal partial signs."""
    if re.fullmatch(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[Ee][+-]?[0-9]{1,2})?", text):
        return []
    linear = re.fullmatch(rf"(-?)\s*({ID})", text)
    if linear:
        return [(linear[2], linear[1] or "+", False)]
    binary = re.fullmatch(rf"({ID})\s*([+*-])\s*({ID})", text)
    if binary:
        x, op, y = binary.groups()
        if identifier_key(x) == identifier_key(y):
            return None
        if op == "*":
            return [(x, "contextual", False), (y, "contextual", False)]
        return [(x, "+", False), (y, op, False)]
    absolute = re.fullmatch(rf"ABS\s*\(\s*({ID})\s*\)", text, re.I | re.ASCII)
    if absolute:
        return [(absolute[1], "nonmonotone", False)]
    delay = re.fullmatch(
        rf"DELAY\s*\(\s*({ID})\s*,\s*[1-9][0-9]{{0,5}}\s*\)", text, re.I | re.ASCII
    )
    if delay:
        return [(delay[1], "unknown", True)]
    return None


def cycles(edges):
    graph = defaultdict(list)
    for x, y in sorted(edges):
        graph[x].append(y)
    found = []
    limits = set()
    visits = 0

    def walk(path):
        nonlocal visits
        for target in graph[path[-1]]:
            if visits >= 4096:
                limits.add("visits")
                return False
            visits += 1
            if target == path[0]:
                if len(found) == 32:
                    limits.add("count")
                    return False
                found.append(path.copy())
            elif target > path[0] and target not in path:
                if len(path) >= 12:
                    limits.add("depth")
                elif not walk(path + [target]):
                    return False
        return True

    for start in sorted(graph):
        if not walk([start]):
            break
    return found, sorted(limits)


def children(parent, kind):
    return [n for n in parent if xmile_name(n.tag) == kind]


def plain(node):
    if len(node) or not node.text:
        raise Refusal("nonplain_field")
    return node.text.strip()


def declarations(groups, ids, edges, omitted):
    if not groups:
        return []
    group = groups[0]
    if len(groups) != 1 or group.attrib or not len(group):
        raise Refusal("invalid_dependencies")
    if any((n.tail or "").strip() for n in group.iter()):
        raise Refusal("invalid_dependencies")
    if (group.text or "").strip():
        raise Refusal("invalid_dependencies")
    pairs = set()
    targets = set()
    for var in group:
        target = ids.get(identifier_key(var.get("name", "")))
        if (
            var.tag != f"{{{XMILE_NS}}}var"
            or set(var.attrib) != {"name"}
            or not len(var)
            or target is None
            or target in targets
            or (var.text or "").strip()
        ):
            raise Refusal("invalid_dependencies")
        targets.add(target)
        for item in var:
            if len(pairs) >= 256:
                raise Refusal("claim_limit")
            source = ids.get(identifier_key(plain(item)))
            if (
                item.tag != f"{{{XMILE_NS}}}in"
                or item.attrib
                or source is None
                or (source, target) in pairs
            ):
                raise Refusal("invalid_dependencies")
            pairs.add((source, target))
    return [
        dict(
            source=x,
            target=y,
            origin="isee:dependencies",
            sign="unknown",
            status="not_assessable"
            if y in omitted
            else "observed"
            if (x, y) in edges
            else "unconfirmed",
        )
        for x, y in sorted(pairs)
    ]


def lookup_input(ids, key, text):
    """Bind only the argument name, never the table's response or graph edges."""
    record = dict(
        target=ids[key],
        source=None,
        status="opaque",
        sign="unknown",
        response="unknown",
        locator=f"model/variables/aux:{key}/eqn",
    )
    if not re.fullmatch(ID, text):
        record["reason"] = "not_single_identifier"
    elif text.upper() in STELLA_RESERVED_TOKENS or text.upper() in {"TIME", "DT"}:
        record["reason"] = "builtin"
    elif (source := ids.get(identifier_key(text))) is None:
        record.update(status="unresolved", reason="unknown_identifier")
    else:
        record.update(status="direct", source=source)
    return record


def graph(root):
    model = unique(root, "model")
    variables = unique(model, "variables")
    if len(variables) > 129:
        raise Refusal("node_limit")
    allowed = set()
    for node in variables:
        if node.tag == f"{{{XMILE_NS}}}aux":
            curves = children(node, "gf")
            if len(curves) == 1 and curves[0].tag == f"{{{XMILE_NS}}}gf":
                allowed.add(curves[0])
    groups = [n for n in variables if n.tag == f"{{{ISEE_NS}}}dependencies"]
    for n in root.iter():
        if xmile_name(n.tag) == "dependencies" and n not in groups:
            raise Refusal("invalid_dependencies")
        if xmile_name(n.tag) in {"dimensions", "element", "conveyor", "queue"}:
            raise Refusal("unsupported_structure")
        if n.tag.rsplit("}", 1)[-1] == "gf" and n not in allowed:
            raise Refusal("unsupported_structure")
    if len(variables) - len(groups) > 128:
        raise Refusal("node_limit")
    records = {}
    for node in variables:
        if node.tag == f"{{{ISEE_NS}}}dependencies":
            continue
        kind = xmile_name(node.tag)
        name = node.get("name", "")
        key = identifier_key(name)
        if kind not in {"stock", "flow", "aux"} or (kind == "stock" and node.get("type")):
            raise Refusal("unsupported_declaration")
        if (
            len(name) > 48
            or not re.fullmatch("[A-Za-z][A-Za-z0-9_ ]{0,47}", name.replace("\\n", " "))
            or key in records
        ):
            raise Refusal("ambiguous_or_unsupported_name")
        records[key] = (kind, node)
    ids = {key: i for i, key in enumerate(sorted(records))}
    nodes = [dict(id=k, kind=records[k][0]) for k in ids]
    edges = {}
    omitted = []
    lookups = []
    bindings = []

    def link(name, target, sign, delay=False):
        key = identifier_key(name)
        incidence = nodes[target]["kind"] == "stock"
        if key not in ids or (incidence and records[key][0] != "flow"):
            raise Refusal("unresolved_reference")
        pair = (ids[key], target)
        if pair in edges:
            if edges[pair]["inferred"] != sign:
                edges[pair]["inferred"] = "conflict"
            return
        if len(edges) >= 256:
            raise Refusal("edge_limit")
        edges[pair] = dict(
            source=pair[0],
            target=target,
            basis="incidence" if incidence else "equation",
            inferred=sign,
            delay_syntax=delay,
            declared=set(),
            delay_mark=False,
        )

    for key, i in ids.items():
        kind, node = records[key]
        text = plain(unique(node, "eqn"))
        if len(text) > 256:
            raise Refusal("equation_limit")
        if kind == "stock":
            for role, sign in (("inflow", "+"), ("outflow", "-")):
                for ref in children(node, role):
                    link(plain(ref), i, sign)
            continue
        if any(child in allowed for child in node):
            omitted.append(i)
            lookups.append(i)
            bindings.append(lookup_input(ids, key, text))
            continue
        refs = terms(text)
        if refs is None or any(
            x.upper() in STELLA_RESERVED_TOKENS or x.upper() in {"TIME", "DT"} for x, _, _ in refs
        ):
            omitted.append(i)
            continue
        for x, sign, delay in refs:
            link(x, i, sign, delay)

    unmatched = 0
    connectors = (
        c
        for views in children(model, "views")
        for view in children(views, "view")
        for c in children(view, "connector")
    )
    for index, c in enumerate(connectors):
        if index >= 256:
            raise Refusal("connector_limit")
        endpoints = [children(c, k) for k in ("from", "to")]
        if any(len(group) != 1 or len(group[0]) or group[0].attrib for group in endpoints):
            unmatched += 1
            continue
        pair = tuple(ids.get(identifier_key(plain(group[0]))) for group in endpoints)
        edge = edges.get(pair)
        if edge is None:
            unmatched += 1
            continue
        polarity = c.get("polarity")
        if polarity in {"+", "-"}:
            edge["declared"].add(polarity)
        edge["delay_mark"] |= c.get("delay_mark") == "true"
    for edge in edges.values():
        signs = edge["declared"]
        inferred = edge["inferred"]
        edge["conflict"] = (
            inferred == "conflict"
            or len(signs) > 1
            or bool(signs and inferred in {"+", "-"} and inferred not in signs)
        )
        edge["declared"] = sorted(signs)
    loops, limits = cycles(edges)
    return dict(
        nodes=nodes,
        edges=[edges[k] for k in sorted(edges)],
        cycles=loops,
        cycle_limits=limits,
        omitted=omitted,
        lookup_targets=lookups,
        lookup_inputs=bindings,
        declared_inputs=declarations(groups, ids, edges, omitted),
        unmatched_annotations=unmatched,
    )


def analyze(model, expected):
    root, revision = snapshot(model, expected)
    result = dict(
        revision=revision, scope="partial_structure_only", engine_invoked=False, **graph(root)
    )
    encoded = json.dumps(result, separators=(",", ":"))
    if len(encoded) > 65536:
        raise Refusal("result_limit")
    return success_result(encoded, result)
