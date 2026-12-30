"""Incremental writing must not relocate any existing model element."""

import xml.etree.ElementTree as ET
from copy import deepcopy

import pytest

from stella_mcp.source_geometry import additions
from stella_mcp.xmile import StellaModel


def _base():
    model = StellaModel("Acquisitions")
    model.add_stock("Customers", 100, x=386, y=430)
    source = model.add_flow("customer acquisition", 1, to_stock="Customers", x=300, y=430)
    source.points = [(236, 430), (363.5, 430)]
    return model


def _add_flow(model, x=300, y=195):
    model.add_flow(
        "Acquisition count",
        "customer_acquisition",
        "Customers/Months",
        to_stock="Cumulative acquisitions",
        x=x,
        y=y,
    )


def _inserted(original, model):
    declarations, view = additions(original, model)
    return ET.fromstring(f"<variables>{declarations}</variables>"), ET.fromstring(
        f"<view>{view}</view>"
    )


def test_passive_stock_additions_are_incremental_and_do_not_rebuild_existing_placement():
    original = _base()
    model = deepcopy(original)
    assert additions(original, model) == ("", "")
    model.add_stock("Cumulative acquisitions", 0, "Customers", x=577, y=195)
    declarations, view = _inserted(original, model)
    assert [n.tag for n in view] == ["stock"]
    assert declarations.findtext("stock/eqn") == "0"
    assert declarations.find("stock/inflow") is None

    _add_flow(model)
    declarations, view = _inserted(original, model)
    assert declarations.findtext("stock/inflow") == "Acquisition_count"
    assert declarations.findtext("flow/eqn") == "customer_acquisition"
    assert declarations.findtext("flow/units") == "Customers/Months"
    cloud, port = view.findall("flow/pts/pt")
    assert float(cloud.get("x")) < float(view.find("flow").get("x")) == 300
    assert float(port.get("x")) == 577 - model.stocks["Cumulative_acquisitions"].width / 2
    assert {float(n.get("y")) for n in (cloud, view.find("flow"), port)} == {195}
    assert view.find("connector") is None

    model.add_connector("customer acquisition", "Acquisition count")
    before = deepcopy(model)
    _, view = _inserted(original, model)
    assert [n.tag for n in view] == ["stock", "flow", "connector"]
    assert view.findtext("connector/from") == "customer_acquisition"
    assert view.findtext("connector/to") == "Acquisition_count"
    assert float(view.find("connector").get("angle")) == 90
    assert view.find("flow").get("label_side") == "top"
    assert (model.stocks, model.flows, model.connectors) == (
        before.stocks,
        before.flows,
        before.connectors,
    )


@pytest.mark.parametrize(
    "x,y",
    [
        (None, 100),
        (100, None),
        (float("nan"), 10),
        (float("inf"), 8),
        (386, 430),
        (230, 430),
        (4, 4),
    ],
)
def test_refuse_missing_outside_or_overlapping_positions(x, y):
    original = _base()
    model = deepcopy(original)
    model.add_stock("New", 0, x=x, y=y)
    with pytest.raises(ValueError, match="position|page"):
        additions(original, model)


@pytest.mark.parametrize("x,y", [(600, 195), (300, 220)])
def test_refuse_unroutable_valve(x, y):
    original = _base()
    model = deepcopy(original)
    model.add_stock("Cumulative acquisitions", 0, x=577, y=195)
    _add_flow(model, x, y)
    with pytest.raises(ValueError, match="valve"):
        additions(original, model)


def test_refuse_unrelated_dependency_or_pipe_obstacle():
    original = _base()
    model = deepcopy(original)
    model.add_stock("Cumulative acquisitions", 0, x=577, y=195)
    _add_flow(model)
    model.add_connector("Customers", "Acquisition count")
    with pytest.raises(ValueError, match="copied variable"):
        additions(original, model)
    model.connectors.clear()
    original.add_aux("Obstacle", 1, x=405, y=195)
    model.add_aux("Obstacle", 1, x=405, y=195)
    with pytest.raises(ValueError, match="obstructed"):
        additions(original, model)


def test_refuse_dependency_crossing_an_existing_pipe():
    original = _base()
    other = original.add_flow("Other", 1, x=470, y=310)
    other.points = [(170, 310), (520, 310)]
    model = deepcopy(original)
    model.add_stock("Cumulative acquisitions", 0, x=577, y=195)
    _add_flow(model)
    model.add_connector("customer acquisition", "Acquisition count")
    with pytest.raises(ValueError, match="Dependency connector"):
        additions(original, model)


def test_escape_declaration_and_view_text():
    original = _base()
    model = deepcopy(original)
    name = 'R&D "total"'
    model.add_stock(name, "1.5", "A&B", x=500, y=170)
    declarations, view = _inserted(original, model)
    assert view.find("stock").get("name") == declarations.find("stock").get("name") == name
    assert declarations.findtext("stock/units") == "A&B"
