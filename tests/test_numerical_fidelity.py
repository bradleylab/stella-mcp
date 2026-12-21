"""Regression controls for numerical fidelity through XMILE and PySD."""

import xml.etree.ElementTree as ET

import pytest

from stella_mcp import templates
from stella_mcp.analysis import compare_scenarios, sensitivity_analysis
from stella_mcp.calibrate import calibrate
from stella_mcp.server import build_graphical_function
from stella_mcp.simulate import run_simulation
from stella_mcp.validator import validate_model
from stella_mcp.xmile import GraphicalFunction, StellaModel, parse_stmx
from stella_mcp.xmile_export import model_to_xml


def _lookup_model(offset=1e-7):
    model = StellaModel("Lookup")
    model.set_sim_specs(start=0, stop=2, dt=1)
    model.add_stock("Amount", "0")
    model.add_aux(
        "Curve",
        "GRAPH(TIME)",
        graphical_function=GraphicalFunction(
            xpts=[0, 1 + offset, 1 + 2 * offset, 2], ypts=[0, 0, 100, 100]
        ),
    )
    model.add_flow("Inflow", "Curve", to_stock="Amount")
    return model


@pytest.mark.parametrize("views", [True, False])
def test_lookup_preserves_numbers_in_xml_and_templates(tmp_path, monkeypatch, views):
    model = _lookup_model()
    scaled = GraphicalFunction(
        xscale=(1.000000000000001, 1.000000000000002),
        yscale=(-0.12345678901234567, 3.141592653589793),
        ypts=[1.0e-19, 0.12345678901234567],
    )
    model.add_flow("Scaled", "GRAPH(TIME)", graphical_function=scaled)
    xml = model_to_xml(model, auto_layout=False, include_views=views, compat_mode="strict")
    assert "<xpts>0,1.0000001,1.0000002,2</xpts>" in xml
    path = tmp_path / "lookup.stmx"
    path.write_text(xml, encoding="utf-8")
    restored = parse_stmx(str(path), compat_mode="strict")
    assert restored.flows["Scaled"].graphical_function == scaled
    assert restored.auxs["Curve"].graphical_function == model.auxs["Curve"].graphical_function
    monkeypatch.setattr(templates, "user_template_dir", lambda: tmp_path)
    templates.save_user_template("precise", model)
    _, restored = templates.load_template_model("precise")
    assert restored.flows["Scaled"].graphical_function == scaled


@pytest.mark.parametrize("offset", [1e-7, 1e-10])
def test_two_euler_steps_before_lookup_jump(offset):
    np = pytest.importorskip("numpy")
    pytest.importorskip("pysd")
    options = np.get_printoptions()
    result = run_simulation(_lookup_model(offset), include=["Amount", "Curve"])
    assert np.get_printoptions() == options
    # Both Euler increments sample before the step, at t=0 and t=1.
    assert _series(result) == {"Amount": [0, 0, 0], "Curve": [0, 0, 100]}


def _series(result):
    return {s["name"]: [p["value"] for p in s["points"]] for s in result["series"]}


@pytest.mark.parametrize("points", [[1, 1], [2, 1], [0, float("inf")]])
def test_invalid_knots_rejected_at_construction_and_after_mutation(points):
    with pytest.raises(ValueError, match="xpts"):
        build_graphical_function({"xpts": points, "ypts": [0, 1]})
    model = _lookup_model()
    model.auxs["Curve"].graphical_function.xpts = [0, *points, 3]
    with pytest.raises(ValueError, match="xpts"):
        model_to_xml(model, include_views=False)


@pytest.mark.parametrize(
    "table",
    [
        "<xpts>1,1</xpts><ypts>1,2</ypts>",
        "<xpts>2,1</xpts><ypts>1,2</ypts>",
        "<xpts>0,1</xpts><ypts>NaN,2</ypts>",
        "<xpts>0,1</xpts><ypts>1,,2</ypts>",
        "<xpts>0,1</xpts><ypts>1,2,3</ypts>",
        '<xscale min="0" max="inf"/><ypts>1,2</ypts>',
        '<xscale min="0"/><ypts>1,2</ypts>',
    ],
)
def test_bad_lookup_cannot_be_silently_reinterpreted(tmp_path, table):
    path = tmp_path / "bad.stmx"
    path.write_text(
        '<xmile><model><variables><aux name="Curve"><eqn>TIME</eqn>'
        f"<gf>{table}</gf></aux></variables></model></xmile>",
        encoding="utf-8",
    )
    for mode in ("strict", "permissive"):
        with pytest.raises(ValueError, match="Curve"):
            parse_stmx(str(path), compat_mode=mode)


def test_unrepresentable_even_spacing_refuses_simulation():
    pytest.importorskip("pysd")
    model = _lookup_model()
    model.auxs["Curve"].graphical_function = GraphicalFunction(
        xscale=(1.0, 1.0000000000000002),
        ypts=[0, 0, 100],
    )
    with pytest.raises(ValueError, match="Curve.*xscale"):
        run_simulation(model)


def test_explicit_knots_take_precedence_over_display_scale(tmp_path):
    path = tmp_path / "both.stmx"
    xml = _lookup_model().to_xml(auto_layout=False)
    path.write_text(xml.replace("<xpts>", '<xscale min="0" max="2"/><xpts>'), encoding="utf-8")
    model = parse_stmx(str(path), compat_mode="strict")
    assert '<xscale min="0" max="2"/>' in model.to_xml(auto_layout=False)
    pytest.importorskip("pysd")
    assert _series(run_simulation(model))["Amount"] == [0, 0, 0]
    assert model.auxs["Curve"].graphical_function.xscale == (0, 2)


@pytest.mark.parametrize("order", [("K", "k"), ("k", "K")])
def test_case_variants_require_repair_before_analysis(tmp_path, order):
    model = StellaModel("Ambiguous")
    model.set_sim_specs(start=0, stop=2, dt=1)
    model.add_stock("Amount", "0")
    for name in order:
        model.add_aux(name, "1" if name == "K" else "2")
    model.add_flow("Inflow", "K + k", to_stock="Amount")
    [error] = [e for e in validate_model(model) if e.category == "ambiguous_identifier"]
    assert error.severity == "error" and "'K', 'k'" in error.message
    with pytest.raises(ValueError, match="'K', 'k'"):
        model.to_xml(compat_mode="strict")
    path = tmp_path / "case.stmx"
    path.write_text(model.to_xml(auto_layout=False), encoding="utf-8")
    assert error.message in model.last_export_warnings
    with pytest.raises(ValueError, match="'K', 'k'"):
        parse_stmx(str(path), compat_mode="strict")
    editable = parse_stmx(str(path))
    assert error.message in editable.compatibility_warnings
    assert {k: v.equation for k, v in editable.auxs.items()} == {"K": "1", "k": "2"}
    with pytest.raises(ValueError, match="'K', 'k'"):
        run_simulation(editable)
    editable.rename_variable("k", "L")
    assert editable.flows["Inflow"].equation == "K + L"
    assert not any(e.severity == "error" for e in validate_model(editable))
    editable.to_xml(compat_mode="strict")
    pytest.importorskip("pysd")
    assert _series(run_simulation(editable)) == {"Amount": [0, 3, 6]}


def test_all_analysis_tools_refuse_cross_kind_collision_before_backend(monkeypatch):
    pytest.importorskip("pysd")
    model = StellaModel("Collision")
    model.add_stock("Amount", "0")
    model.add_aux("Rate", "1")
    model.add_flow("rate", "Rate", to_stock="Amount")
    model.add_aux("factor", "1")
    monkeypatch.setattr("stella_mcp.simulate._import_pysd", lambda: pytest.fail("unsafe compile"))
    for analyze, args in [
        (run_simulation, ()),
        (compare_scenarios, ([{"name": "test", "overrides": {"factor": 1}}],)),
        (sensitivity_analysis, ([{"name": "factor", "values": [1, 2]}], {"variable": "Amount"})),
        (calibrate, ({"time": [0, 1], "targets": {"Amount": [0, 1]}}, [{"name": "factor"}])),
    ]:
        with pytest.raises(ValueError, match="'Rate', 'rate'"):
            analyze(model, *args)


OVERRIDE_XML = """<?xml version="1.0" encoding="utf-8"?>
<xmile xmlns="http://docs.oasis-open.org/xmile/ns/XMILE/v1.0" version="1.0">
  <header><name>OverrideCheck</name></header>
  <sim_specs method="Euler" time_units="Years"><start>0</start><stop>2</stop><dt>1</dt></sim_specs>
  <behavior><non_negative/></behavior>
  <model>
    <variables>
      <stock name="Water"><eqn>1</eqn><outflow>Drain</outflow><non_negative>false</non_negative></stock>
      <flow name="Drain"><eqn>2</eqn></flow>
      <stock name="Level"><eqn>10</eqn><inflow>Change</inflow></stock>
      <flow name="Change"><eqn>-1</eqn><non_negative>false</non_negative></flow>
    </variables>
  </model>
</xmile>"""


def test_explicit_false_survives_round_trip_and_matches_original_pysd(tmp_path):
    original = tmp_path / "original.stmx"
    original.write_text(OVERRIDE_XML, encoding="utf-8")
    model = parse_stmx(str(original), compat_mode="strict")
    assert not model.stocks["Water"].non_negative and not model.flows["Change"].non_negative
    assert model.stocks["Level"].non_negative and model.flows["Drain"].non_negative
    saved = tmp_path / "saved.stmx"
    xml = model.to_xml(auto_layout=False, compat_mode="strict")
    assert xml.count("<non_negative>false</non_negative>") == 2
    saved.write_text(xml, encoding="utf-8")
    restored = parse_stmx(str(saved), compat_mode="strict")
    pysd = pytest.importorskip("pysd")
    direct = pysd.read_xmile(str(original)).run()
    expected = {"Water": [1, -1, -3], "Level": [10, 9, 8], "Change": [-1, -1, -1]}
    assert {k: direct[k].tolist() for k in expected} == expected
    assert _series(run_simulation(restored, include=list(expected))) == expected


@pytest.mark.parametrize(
    ("global_rule", "model_rule", "local", "stock", "flow"),
    [
        ("", "", "", False, False),
        ("<non_negative/>", "", "", True, True),
        ("<stock><non_negative/></stock>", "", "", True, False),
        ("", "<flow><non_negative/></flow>", "", False, True),
        ("<non_negative/>", "<flow><non_negative>false</non_negative></flow>", "", True, False),
        ("<non_negative/>", "<non_negative>false</non_negative>", "", False, False),
        ("", "", "<non_negative>true</non_negative>", True, True),
        ("", "", "<non_negative>false</non_negative>", False, False),
        ("<non_negative/>", "", "<non_negative> 0 </non_negative>", False, False),
    ],
)
def test_non_negative_cascade_and_edits(tmp_path, global_rule, model_rule, local, stock, flow):
    xml = OVERRIDE_XML.replace(
        "<behavior><non_negative/></behavior>", f"<behavior>{global_rule}</behavior>"
    )
    xml = xml.replace("<model>", f"<model><behavior>{model_rule}</behavior>")
    xml = xml.replace("<non_negative>false</non_negative></stock>", f"{local}</stock>")
    xml = xml.replace(
        "<non_negative>false</non_negative></flow>\n    </variables>",
        f"{local}</flow>\n    </variables>",
    )
    path = tmp_path / "cascade.stmx"
    path.write_text(xml, encoding="utf-8")
    for _ in range(2):
        model = parse_stmx(str(path), compat_mode="strict")
        assert model.stocks["Water"].non_negative is stock
        assert model.flows["Change"].non_negative is flow
        exported = model.to_xml(auto_layout=False)
        node = ET.fromstring(exported).find(".//{*}stock[@name='Water']/{*}non_negative")
        assert (node is not None) == bool(local)
        path.write_text(exported, encoding="utf-8")

    model.update_stock("Water", non_negative=not stock)
    model.update_flow("Change", non_negative=not flow)
    path.write_text(model.to_xml(auto_layout=False), encoding="utf-8")
    changed = parse_stmx(str(path))
    assert changed.stocks["Water"].non_negative is not stock
    assert changed.flows["Change"].non_negative is not flow


def test_model_behavior_overrides_file_default_for_simulation_only(tmp_path):
    pytest.importorskip("pysd")
    xml = OVERRIDE_XML.replace("<non_negative>false</non_negative>", "")
    xml = xml.replace("<model>", "<model><behavior><non_negative>false</non_negative></behavior>")
    path = tmp_path / "behavior.stmx"
    path.write_text(xml, encoding="utf-8")
    model = parse_stmx(str(path))
    before = model.to_xml(auto_layout=False)
    assert _series(run_simulation(model)) == {"Water": [1, -1, -3], "Level": [10, 9, 8]}
    assert model.to_xml(auto_layout=False) == before
