"""Core Stella model data types and shared namespace constants."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field, replace
from itertools import pairwise
from typing import Literal

XMILE_NS = "http://docs.oasis-open.org/xmile/ns/XMILE/v1.0"
ISEE_NS = "http://iseesystems.com/XMILE"
GRAPHICAL_FUNCTION_TYPES = ("continuous", "discrete", "extrapolate")
AUX_RADIUS = 18
DEFAULT_VIEW_PAGE_WIDTH = 768.0
DEFAULT_VIEW_PAGE_HEIGHT = 596.0
DEFAULT_VIEW_PAGE_COLUMNS = 1
DEFAULT_VIEW_PAGE_ROWS = 1
DEFAULT_VIEW_FONT_POINTS = 9.0

LabelSide = Literal["top", "bottom", "left", "right"]
PositionSource = Literal["user", "auto"]


_INVALID_XML_CHAR = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff\ufffe\uffff]")


def require_xml_text(text: str) -> str:
    """XML 1.0 excludes these code points even after escaping."""
    if invalid := _INVALID_XML_CHAR.search(text):
        raise ValueError(f"Invalid XML character U+{ord(invalid[0]):04X}")
    return text


def xmile_name(tag: str) -> str | None:
    """Match bare, XMILE and isee names, never a foreign extension's local name."""
    if not tag.startswith("{"):
        return tag
    namespace, _, name = tag[1:].partition("}")
    return name if namespace in (XMILE_NS, ISEE_NS) else None


def _finite_number(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


@dataclass
class Stock:
    """Represents a stock (reservoir) in the model."""

    name: str
    initial_value: str
    units: str = ""
    inflows: list[str] = field(default_factory=list)
    outflows: list[str] = field(default_factory=list)
    non_negative: bool = True
    x: float | None = None
    y: float | None = None
    position_source: PositionSource = "auto"
    label_side: LabelSide | None = None
    width: float = 45
    height: float = 35
    size_locked: bool = False
    extra_attrs: dict[str, str] = field(default_factory=dict)
    extra_children_xml: list[str] = field(default_factory=list)
    view_extra_attrs: dict[str, str] = field(default_factory=dict)
    # None means an explicit local setting, otherwise record the inherited value.
    inherited_non_negative: bool | None = None
    view_extra_children_xml: list[str] = field(default_factory=list)


@dataclass
class GraphicalFunction:
    """Represents a graphical function (lookup table) definition."""

    ypts: list[float]
    xscale: tuple[float, float] | None = None
    xpts: list[float] | None = None
    yscale: tuple[float, float] | None = None
    gf_type: str | None = None
    name: str | None = None
    extra_attrs: dict[str, str] = field(default_factory=dict)
    extra_children_xml: list[str] = field(default_factory=list)

    def with_defaults_from(self, previous: GraphicalFunction | None) -> GraphicalFunction:
        """Replace the points and domain without resetting omitted lookup metadata."""
        if previous is None:
            return self
        return replace(
            self,
            name=self.name if self.name is not None else previous.name,
            gf_type=self.gf_type if self.gf_type is not None else previous.gf_type,
            yscale=self.yscale if self.yscale is not None else previous.yscale,
            extra_attrs=self.extra_attrs or previous.extra_attrs.copy(),
            extra_children_xml=self.extra_children_xml or previous.extra_children_xml.copy(),
        )

    def validate(self) -> None:
        """Validate a lookup with one unambiguous domain (XMILE §4.1.3)."""
        if self.name is not None and (
            not isinstance(self.name, str)
            or not self.name.strip()
            or any(c < " " or "\ud800" <= c <= "\udfff" or c in "\ufffe\uffff" for c in self.name)
        ):
            raise ValueError("graphical_function name must be a non-empty single-line XML string")
        if self.gf_type is not None and self.gf_type not in GRAPHICAL_FUNCTION_TYPES:
            raise ValueError(f"Unknown graphical function type: {self.gf_type!r}")
        if (self.xscale is None) == (self.xpts is None):
            raise ValueError("graphical_function requires exactly one of xscale or xpts")
        for name, points in (("ypts", self.ypts), ("xpts", self.xpts)):
            if name == "xpts" and points is None:
                continue
            if not isinstance(points, (list, tuple)) or len(points) < 2:
                raise ValueError(f"graphical_function requires at least 2 {name}")
            if not all(_finite_number(p) for p in points):
                raise ValueError(f"graphical_function {name} must be finite numbers")
        if self.xpts is not None:
            if len(self.xpts) != len(self.ypts):
                raise ValueError("graphical_function xpts and ypts must have the same length")
            if any(float(a) >= float(b) for a, b in pairwise(self.xpts)):
                raise ValueError(
                    "graphical_function xpts must be strictly increasing. "
                    "Restore the original <xpts> values in a copy of the file; "
                    "older exports may have rounded distinct points together."
                )
        for name, scale in (("xscale", self.xscale), ("yscale", self.yscale)):
            if scale is None:
                continue
            self.validate_scale(name, scale)

    @staticmethod
    def validate_scale(name: str, scale: tuple[float, float]) -> None:
        if (
            not isinstance(scale, (list, tuple))
            or len(scale) != 2
            or not all(_finite_number(v) for v in scale)
        ):
            raise ValueError(f"{name} requires two finite numbers")
        if float(scale[0]) >= float(scale[1]):
            raise ValueError(f"{name} must satisfy min < max")


@dataclass
class Flow:
    """Represents a flow between stocks."""

    name: str
    equation: str
    units: str = ""
    from_stock: str | None = None
    to_stock: str | None = None
    non_negative: bool = True
    x: float | None = None
    y: float | None = None
    position_source: PositionSource = "auto"
    label_side: LabelSide | None = None
    points: list[tuple[float, float]] = field(default_factory=list)
    points_locked: bool = False
    graphical_function: GraphicalFunction | None = None
    extra_attrs: dict[str, str] = field(default_factory=dict)
    extra_children_xml: list[str] = field(default_factory=list)
    view_extra_attrs: dict[str, str] = field(default_factory=dict)
    view_extra_children_xml: list[str] = field(default_factory=list)
    inherited_non_negative: bool | None = None
    # Conveyor outflows may be implicit; never turn them into zero-rate equations.
    implicit_equation: bool = False


@dataclass
class Aux:
    """Represents an auxiliary variable."""

    name: str
    equation: str
    units: str = ""
    x: float | None = None
    y: float | None = None
    position_source: PositionSource = "auto"
    label_side: LabelSide | None = None
    graphical_function: GraphicalFunction | None = None
    extra_attrs: dict[str, str] = field(default_factory=dict)
    extra_children_xml: list[str] = field(default_factory=list)
    view_extra_attrs: dict[str, str] = field(default_factory=dict)
    view_extra_children_xml: list[str] = field(default_factory=list)


@dataclass
class Connector:
    """Represents a dependency connector between variables."""

    uid: int
    from_var: str
    to_var: str
    angle: float = 0
    angle_locked: bool = False
    points: list[tuple[float, float]] = field(default_factory=list)
    points_locked: bool = False
    extra_attrs: dict[str, str] = field(default_factory=dict)
    extra_children_xml: list[str] = field(default_factory=list)


@dataclass
class Module:
    """Represents a logical module/group of model variables."""

    name: str
    members: list[str] = field(default_factory=list)
    x: float | None = None
    y: float | None = None
    width: float | None = None
    height: float | None = None
    border_color: str | None = None
    background: str | None = None
    font_color: str | None = None
    font_size: str | None = None
    label_side: str | None = None
    extra_attrs: dict[str, str] = field(default_factory=dict)
    extra_children_xml: list[str] = field(default_factory=list)
    view_extra_attrs: dict[str, str] = field(default_factory=dict)
    view_extra_children_xml: list[str] = field(default_factory=list)


@dataclass
class SimSpecs:
    """Simulation specifications."""

    start: float = 0
    stop: float = 100
    dt: float = 0.25
    method: str = "Euler"
    time_units: str = "Years"
    extra_attrs: dict[str, str] = field(default_factory=dict)
    extra_children_xml: list[str] = field(default_factory=list)
