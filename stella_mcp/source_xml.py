"""Index safe XML edit boundaries without reserializing the original document."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from xml.parsers import expat

from .model_types import XMILE_NS, xmile_name


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    default_namespace: str
    plain: bool


def _reject(*args) -> None:
    raise ValueError("Source editing does not support DTDs or entities")


def index_xml(data: bytes) -> tuple[ET.Element, dict[ET.Element, Span]]:
    """Pair exact byte offsets with nodes from the same namespace-aware parse."""
    parser = expat.ParserCreate(namespace_separator="}")
    parser.StartDoctypeDeclHandler = _reject
    parser.ExternalEntityRefHandler = _reject
    builder = ET.TreeBuilder()
    spans = {}
    stack = []
    defaults = [""]
    pending = None

    def namespace(prefix, uri):
        nonlocal pending
        if prefix is None:
            pending = uri or ""

    def expanded(name):
        return "{" + name if "}" in name else name

    def begin(name, attrs):
        nonlocal pending
        defaults.append(defaults[-1] if pending is None else pending)
        pending = None
        node = builder.start(expanded(name), {expanded(k): v for k, v in attrs.items()})
        stack.append((node, parser.CurrentByteIndex))

    def end(name):
        node, offset = stack.pop()
        builder.end(expanded(name))
        stop = parser.CurrentByteIndex
        # Only simple <eqn>text</eqn> is replaceable. Attributes, comments,
        # nested markup, CDATA and self-closing elements are not plain spans.
        tag = re.compile(rb"<(?:[^\s<>/:]+:)?eqn\s*>").match(data, offset, stop)
        start = tag.end() if tag else offset
        plain = bool(tag and b"<" not in data[start:stop])
        spans[node] = Span(start, stop, defaults.pop(), plain)

    def declaration(version, encoding, standalone):
        if encoding and encoding.lower() not in {"utf-8", "utf8"}:
            raise ValueError("Only UTF-8 Stella documents support source editing")

    parser.XmlDeclHandler = declaration
    parser.StartNamespaceDeclHandler = namespace
    parser.StartElementHandler = begin
    parser.EndElementHandler = end
    parser.CharacterDataHandler = builder.data
    try:
        if b"\0" in data:
            raise ValueError("Expected UTF-8 Stella XML")
        data.decode("utf-8")
        parser.Parse(data, True)
    except (expat.ExpatError, UnicodeError) as exc:
        raise ValueError(f"Invalid UTF-8 Stella XML: {exc}") from exc
    return builder.close(), spans


def unique(parent: ET.Element, name: str) -> ET.Element:
    matches = [n for n in parent if xmile_name(n.tag) == name]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one {name} in the selected scope")
    return matches[0]


def insertion(data: bytes, spans: dict, parent: ET.Element, xml: str) -> tuple[int, int, bytes]:
    span = spans[parent]
    if (
        span.default_namespace != XMILE_NS
        or not parent.tag.startswith(f"{{{XMILE_NS}}}")
        or not data.startswith(b"</", span.end)
        or not len(parent)
    ):
        raise ValueError("Insertions require a populated, default-namespace XMILE section")
    return span.end, span.end, xml.encode("utf-8")
