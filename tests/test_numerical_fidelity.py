"""Regression controls for numerical fidelity through XMILE and PySD."""

import asyncio
import xml.etree.ElementTree as ET
from types import SimpleNamespace

import pytest
from mcp import MCPError
from mcp.types import LATEST_PROTOCOL_VERSION, ReadResourceRequestParams

from stella_mcp import server, templates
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
        '<xscale min="0" max="1"/><xpts>0,1</xpts><ypts>1,2</ypts>',
        "<xpts>0,1</xpts><ypts>1,2</ypts><ypts>3,4</ypts>",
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


def test_named_inline_lookup_retains_identity_and_detects_collisions(tmp_path):
    path = tmp_path / "inline.stmx"
    xml = _lookup_model().to_xml(auto_layout=False)
    path.write_text(xml.replace("<gf>", '<gf name="amount">'), encoding="utf-8")
    model = parse_stmx(str(path))
    assert '<gf name="amount">' in model.to_xml(auto_layout=False)
    with pytest.raises(ValueError, match="'Amount', 'amount'"):
        run_simulation(model)
    path.write_text(xml.replace("<gf>", '<gf type="unknown">'), encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown graphical function type"):
        parse_stmx(str(path))


@pytest.mark.parametrize("name", ["Curve", 'Table "A"'])
def test_named_inline_lookup_with_distinct_owner_or_same_name(tmp_path, name):
    model = _lookup_model()
    model.auxs["Curve"].graphical_function.name = name
    path = tmp_path / "named.stmx"
    path.write_text(model.to_xml(auto_layout=False, compat_mode="strict"), encoding="utf-8")
    restored = parse_stmx(str(path), compat_mode="strict")
    assert restored.auxs["Curve"].graphical_function.name == name
    pytest.importorskip("pysd")
    assert _series(run_simulation(restored)) == {"Amount": [0, 0, 0]}


def test_unrepresentable_even_spacing_refuses_simulation():
    pytest.importorskip("pysd")
    model = _lookup_model()
    model.auxs["Curve"].graphical_function = GraphicalFunction(
        xscale=(1.0, 1.0000000000000002),
        ypts=[0, 0, 100],
    )
    with pytest.raises(ValueError, match="Curve.*xscale"):
        run_simulation(model)


@pytest.mark.parametrize("order", [("K", "k"), ("k", "K")])
def test_case_variants_require_repair_before_analysis(tmp_path, order):
    path = tmp_path / "source.xmile"
    auxs = "".join(f'<aux name="{n}"><eqn>{1 if n == "K" else 2}</eqn></aux>' for n in order)
    path.write_text(f"""<xmile>
        <sim_specs method="Euler"><start>0</start><stop>2</stop><dt>1</dt></sim_specs>
        <model><variables>
        <stock name="Amount"><eqn>0</eqn><inflow>Inflow</inflow></stock>
        {auxs}<flow name="Inflow"><eqn>K + k</eqn></flow>
        </variables></model></xmile>""")
    model = parse_stmx(str(path))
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
    assert any(
        "'K', 'k' (aux[1], aux[2])" in message for message in editable.compatibility_warnings
    )
    sites = "(aux[1], aux[2])" if order[0] == "K" else "(aux[2], aux[1])"
    assert sites in error.message
    assert {k: v.equation for k, v in editable.auxs.items()} == {"K": "1", "k": "2"}
    with pytest.raises(ValueError, match="'K', 'k'"):
        run_simulation(editable)
    editable.rename_variable("k", "L")
    assert editable.flows["Inflow"].equation == "K + L"
    assert not any(e.severity == "error" for e in validate_model(editable))
    editable.to_xml(compat_mode="strict")
    pytest.importorskip("pysd")
    assert _series(run_simulation(editable, include=["Amount", "Inflow"])) == {
        "Amount": [0, 3, 6], "Inflow": [3, 3, 3],
    }


@pytest.mark.parametrize("kind,name", [
    ("aux", "Final  Time"), ("aux", "Fínal Time!"), ("flow", "Time Step?"),
    ("stock", "INITIAL__TIME"), ("aux", "SavePer!"),
])
def test_backend_clock_is_not_a_model_variable(monkeypatch, kind, name):
    model = StellaModel("Clock")
    model.set_sim_specs(start=0, stop=10, dt=1)
    model.add_stock("Water", "0")
    model.add_flow("inlet", "1", to_stock="Water")
    getattr(model, f"add_{kind}")(name, "3")
    monkeypatch.setattr("stella_mcp.simulate._import_pysd", lambda: pytest.fail("unsafe compile"))
    with pytest.raises(ValueError, match="PySD control"):
        run_simulation(model)


@pytest.mark.parametrize("kind", ["aux", "flow"])
def test_numeric_lookup_input_is_not_a_constant_parameter(kind):
    from stella_mcp.analysis import _baseline_param_value
    from stella_mcp.calibrate import _setup_parameters

    model = StellaModel("Lookup baseline")
    model.add_stock("Water", "0")
    getattr(model, f"add_{kind}")("Rate", "1", graphical_function=GraphicalFunction(
        xpts=[0, 1], ypts=[0, 10],
    ))
    assert _baseline_param_value(model, "Rate") is None
    with pytest.raises(ValueError, match="not calibratable"):
        _setup_parameters(model, [{"name": "Rate"}], "least_squares")


def test_all_analysis_tools_refuse_cross_kind_collision_before_backend(monkeypatch, tmp_path):
    path = tmp_path / "collision.xmile"
    path.write_text("""<xmile><model><variables>
        <stock name="Amount"><eqn>0</eqn><inflow>rate</inflow></stock>
        <aux name="Rate"><eqn>1</eqn></aux>
        <flow name="rate"><eqn>Rate</eqn></flow>
        <aux name="factor"><eqn>1</eqn></aux>
        </variables></model></xmile>""")
    model = parse_stmx(str(path))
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


@pytest.mark.parametrize("override", [True, False])
def test_stella_exports_use_local_markers_without_changing_xmile(tmp_path, monkeypatch, override):
    source = tmp_path / "source.xmile"
    xml = OVERRIDE_XML if override else OVERRIDE_XML.replace("<non_negative>false</non_negative>", "")
    source.write_text(xml, encoding="utf-8")
    monkeypatch.setattr(templates, "user_template_dir", lambda: tmp_path / "templates")
    server._clear_session_store()

    def call(tool, **args):
        result = asyncio.run(server.call_tool(tool, {"model_id": "probe", **args}))
        assert not result.is_error, result.content
        return result.structured_content

    call("read_model", filepath=str(source), compat_mode="strict")
    preview = call("get_model_xml")["xml"]
    resource = asyncio.run(server.read_resource("stella://models/probe"))[0].text
    saved = call("save_model", filepath=str(tmp_path / "probe"), compat_mode="strict")
    call("save_as_template", template_name="probe")
    template = templates.resolve_template("probe").path
    expected = {"Level", "Drain"} if override else {"Level", "Drain", "Water", "Change"}
    for root in (
        ET.parse(saved["filepath"]).getroot(),
        ET.fromstring(preview),
        ET.fromstring(resource),
        ET.parse(template).getroot(),
    ):
        # Stella 4.4.1 tests presence, not the text of a local non_negative.
        assert root.find(".//{*}behavior/{*}non_negative") is None
        variables = root.find("{*}model/{*}variables")
        assert {v.get("name") for v in variables if v.find("{*}non_negative") is not None} == expected
        assert all(not n.text for n in variables.findall("*/{*}non_negative"))

    raw = tmp_path / "roundtrip.xmile"
    call("save_model", filepath=str(raw))
    assert ET.parse(raw).find("{*}behavior/{*}non_negative") is not None
    count = raw.read_text(encoding="utf-8").count("<non_negative>false</non_negative>")
    assert count == (2 if override else 0)


def test_stella_preserves_unrelated_behavior_and_xmile_defaults(tmp_path):
    source = tmp_path / "scoped.xmile"
    xml = OVERRIDE_XML.replace("<non_negative>false</non_negative>", "")
    xml = xml.replace("<model>", """<model>
        <behavior xmlns:ext="urn:extra">
          <flow><non_negative>false</non_negative><ext:mode>fast</ext:mode></flow>
          <ext:stock><ext:non_negative/></ext:stock>
        </behavior>""")
    source.write_text(xml, encoding="utf-8")
    model = parse_stmx(str(source), compat_mode="strict")
    before = model.to_xml(auto_layout=False)
    saved = tmp_path / "scoped.stmx"
    saved.write_text(model.to_xml(auto_layout=False, for_stella=True), encoding="utf-8")
    root = ET.parse(saved)
    assert root.find("{*}behavior") is None
    assert root.findtext("{*}model/{*}behavior/{*}flow/{urn:extra}mode") == "fast"
    assert root.find(".//{urn:extra}stock/{urn:extra}non_negative") is not None
    restored = parse_stmx(str(saved), compat_mode="strict")
    assert restored.stock_non_negative_default is restored.flow_non_negative_default is None
    assert all(s.non_negative for s in restored.stocks.values())
    assert not any(f.non_negative for f in restored.flows.values())
    assert model.to_xml(auto_layout=False) == before


def test_stella_retains_text_around_scoped_markers(tmp_path):
    source = tmp_path / "mixed.xmile"
    source.write_text(OVERRIDE_XML.replace(
        "<non_negative/></behavior>",
        "<stock><non_negative/></stock>after stock<non_negative/>after rule</behavior>",
    ))
    model = parse_stmx(str(source))
    native = ET.fromstring(model.to_xml(auto_layout=False, for_stella=True))
    assert native.findtext("{*}behavior") == "after stockafter rule"


def test_stella_escapes_text_after_removed_behavior(tmp_path):
    source = tmp_path / "tail.xmile"
    source.write_text(OVERRIDE_XML.replace("</behavior>", "</behavior>a &amp; b &lt; c"))
    model = parse_stmx(str(source))
    native = ET.fromstring(model.to_xml(auto_layout=False, for_stella=True))
    assert native.find("{*}behavior") is None
    assert "a & b < c" in "".join(native.itertext())


def test_stella_preserves_shared_defaults_for_unmodeled_content(tmp_path):
    source = tmp_path / "multiple.xmile"
    source.write_text(OVERRIDE_XML.replace("</xmile>", '<model name="Other"/></xmile>'))
    model = parse_stmx(str(source))
    xml = model.to_xml(auto_layout=False, for_stella=True)
    assert ET.fromstring(xml).find("{*}behavior/{*}non_negative") is not None
    assert xml.count("<non_negative>false</non_negative>") == 2
    assert any("non-negative" in warning for warning in model.last_export_warnings)


@pytest.mark.parametrize("mode", ["conflict", "none", "local_true"])
def test_multi_model_constraint_warning_reaches_mcp(tmp_path, monkeypatch, mode):
    source = tmp_path / "multiple.xmile"
    xml = OVERRIDE_XML.replace("</xmile>", '<model name="Other"/></xmile>')
    conflict = mode == "conflict"
    if not conflict:
        xml = xml.replace("<behavior><non_negative/></behavior>", "")
        marker = "<non_negative/>" if mode == "local_true" else ""
        xml = xml.replace("<non_negative>false</non_negative>", marker)
    source.write_text(xml)
    monkeypatch.setattr(templates, "user_template_dir", lambda: tmp_path / "templates")
    server._clear_session_store()

    def call(tool, **args):
        return asyncio.run(server.call_tool(tool, {"model_id": "multi", **args}))

    assert not call("read_model", filepath=str(source)).is_error
    path = tmp_path / "multiple.STMX"
    assert call("save_model", filepath=str(path), compat_mode="strict").is_error
    assert not path.exists()
    saved = call("save_model", filepath=str(path))
    preview = call("get_model_xml")
    template = call("save_as_template", template_name="multi")
    for result in (saved, preview, template):
        assert not result.is_error
        text = " ".join(item.text for item in result.content)
        assert ("non-negative" in text) is conflict
    for result in (saved, preview):
        warnings = result.structured_content["compatibility_warnings"]
        assert any("Additional top-level" in w for w in warnings)
        if conflict:
            assert all(name in warnings[0] for name in ("Water", "Change", "Level", "Drain"))
        else:
            assert not any("non-negative" in w for w in warnings)


@pytest.mark.parametrize("modern", [False, True])
@pytest.mark.parametrize("conflict", [False, True])
def test_resource_cannot_hide_multi_model_constraint_warning(tmp_path, modern, conflict):
    path = tmp_path / "multiple.stmx"
    xml = OVERRIDE_XML.replace("</xmile>", '<model name="Other"/></xmile>')
    if not conflict:
        xml = xml.replace("<behavior><non_negative/></behavior>", "")
        xml = xml.replace("<non_negative>false</non_negative>", "<non_negative/>")
    path.write_text(xml)
    server._clear_session_store()
    protocol = LATEST_PROTOCOL_VERSION if modern else "2025-11-25"
    args = {"model_id": "multi", "filepath": str(path)}
    uri = "stella://models/multi"
    if modern:
        workspace = asyncio.run(server.call_tool("create_workspace", {})).structured_content
        args.update(workspace)
        uri = f"stella://workspaces/{workspace['workspace_id']}/models/multi"
    loaded = asyncio.run(server.call_tool("read_model", args, protocol_version=protocol))
    assert not loaded.is_error
    assert ("non-negative" in loaded.content[0].text) is conflict
    request = server._on_read_resource(
        SimpleNamespace(protocol_version=protocol), ReadResourceRequestParams(uri=uri)
    )
    if conflict:
        with pytest.raises(MCPError, match="non-negative.*Water.*get_model_xml"):
            asyncio.run(request)
        preview = asyncio.run(server.call_tool(
            "get_model_xml", {k: v for k, v in args.items() if k != "filepath"},
            protocol_version=protocol,
        ))
        assert "Water" in preview.structured_content["compatibility_warnings"][0]
        ET.fromstring(preview.structured_content["xml"])
    else:
        [resource] = asyncio.run(request).contents
        assert resource.mime_type == "application/xml"
        assert len(ET.fromstring(resource.text).findall("{*}model")) == 2


@pytest.mark.parametrize("mode", ["strict", "permissive"])
def test_constraint_advisory_follows_file_format(tmp_path, mode):
    server._clear_session_store()

    def transfer(tool, filename, expected):
        result = asyncio.run(server.call_tool(tool, {
            "filepath": str(tmp_path / filename), "compat_mode": mode,
        }))
        assert not result.is_error, result.content
        warnings = result.structured_content["compatibility_warnings"]
        assert bool(warnings) is expected
        if expected:
            assert warnings[0] in result.content[0].text
            assert all(s in warnings[0] for s in ("Stella", "non-negative", "Water", "Change"))
            assert all(s in warnings[0] for s in ("Level", "Drain", ".stmx"))

    for name in ("in.xmile", "in.STMX"):
        (tmp_path / name).write_text(OVERRIDE_XML)
        transfer("read_model", name, name.endswith(".STMX"))
    for name in ("out.xmile", "out.xml"):
        transfer("save_model", name, True)
        assert "<non_negative>false</non_negative>" in (tmp_path / name).read_text()
    for name in ("native.STMX", "default"):
        transfer("save_model", name, False)
        transfer("read_model", name if "." in name else name + ".stmx", False)
        transfer("save_model", f"{name}-safe.xmile", False)


@pytest.mark.parametrize("global_default", [True, False])
def test_explicit_false_survives_round_trip_and_matches_original_pysd(tmp_path, global_default):
    original = tmp_path / "original.stmx"
    xml = (
        OVERRIDE_XML
        if global_default
        else OVERRIDE_XML.replace("<behavior><non_negative/></behavior>", "")
    )
    original.write_text(xml, encoding="utf-8")
    model = parse_stmx(str(original), compat_mode="strict")
    assert not model.stocks["Water"].non_negative and not model.flows["Change"].non_negative
    assert model.stocks["Level"].non_negative is global_default
    assert model.flows["Drain"].non_negative is global_default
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
        native = ET.fromstring(model.to_xml(auto_layout=False, for_stella=True))
        assert (native.find(".//{*}stock[@name='Water']/{*}non_negative") is not None) is stock
        assert (native.find(".//{*}flow[@name='Change']/{*}non_negative") is not None) is flow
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


def test_inherited_non_negative_actually_limits_negative_values(tmp_path):
    pysd = pytest.importorskip("pysd")
    path = tmp_path / "inherited.stmx"
    path.write_text(
        OVERRIDE_XML.replace("<non_negative>false</non_negative>", ""), encoding="utf-8"
    )
    model = parse_stmx(str(path), compat_mode="strict")
    expected = {"Water": [1, 0, 0], "Level": [10, 10, 10], "Change": [0, 0, 0]}
    direct = pysd.read_xmile(str(path)).run()
    assert {k: direct[k].tolist() for k in expected} == expected
    assert _series(run_simulation(model, include=list(expected))) == expected


@pytest.mark.parametrize(
    "source",
    [
        OVERRIDE_XML,
        "<xmile><behavior><non_negative/></behavior><model/></xmile>",
        "<xmile><model><behavior><non_negative/></behavior></model></xmile>",
    ],
)
def test_false_on_a_new_variable_only_needs_a_tag_under_a_constraint(tmp_path, source):
    plain = StellaModel()
    plain.add_stock("Tank", "1", non_negative=False)
    plain.add_flow("Loss", "1", from_stock="Tank", non_negative=False)
    assert "<non_negative" not in plain.to_xml(auto_layout=False)
    path = tmp_path / "global.stmx"
    path.write_text(source, encoding="utf-8")
    scoped = parse_stmx(str(path), compat_mode="strict")
    scoped.add_stock("Tank", "1", non_negative=False)
    scoped.add_flow("Loss", "1", from_stock="Tank", non_negative=False)
    path.write_text(scoped.to_xml(auto_layout=False), encoding="utf-8")
    saved = parse_stmx(str(path))
    assert not saved.stocks["Tank"].non_negative
    assert not saved.flows["Loss"].non_negative


def test_invalid_display_range_only_warns_in_permissive_mode(tmp_path):
    path = tmp_path / "display.stmx"
    xml = _lookup_model().to_xml(auto_layout=False)
    path.write_text(xml.replace("<ypts>", '<yscale min="0" max="0"/><ypts>'), encoding="utf-8")
    with pytest.raises(ValueError, match="yscale"):
        parse_stmx(str(path), compat_mode="strict")
    restored = parse_stmx(str(path))
    assert any("yscale" in warning for warning in restored.compatibility_warnings)
    assert (
        restored.auxs["Curve"].graphical_function
        == _lookup_model().auxs["Curve"].graphical_function
    )


@pytest.mark.parametrize(
    "body",
    [
        '<aux name="Curve"><eqn>TIME</eqn><gf/><gf/></aux>',
        '<flow name="Curve"><eqn>TIME</eqn><gf/><gf/></flow>',
        '<aux name="Curve"><gf/><gf xmlns="http://iseesystems.com/XMILE"/></aux>',
        '<stock name="Tank"><eqn>0</eqn><non_negative/><non_negative>false</non_negative></stock>',
    ],
)
def test_conflicting_declarations_are_not_silently_dropped(tmp_path, body):
    path = tmp_path / "duplicate.stmx"
    path.write_text(
        f"<xmile><model><variables>{body}</variables></model></xmile>", encoding="utf-8"
    )
    for mode in ("permissive", "strict"):
        with pytest.raises(ValueError, match="Duplicate"):
            parse_stmx(str(path), compat_mode=mode)


@pytest.mark.parametrize("mode", ["strict", "permissive"])
def test_foreign_namesakes_are_preserved_but_not_interpreted(tmp_path, mode):
    path = tmp_path / "extensions.xmile"
    path.write_text("""<xmile xmlns="http://docs.oasis-open.org/xmile/ns/XMILE/v1.0"
        xmlns:i="http://iseesystems.com/XMILE" xmlns:e="urn:other"
        xmlns:x="http://docs.oasis-open.org/xmile/ns/XMILE/v1.0">
      <behavior><e:non_negative>false</e:non_negative><i:non_negative/></behavior>
      <model><variables>
        <stock name="Water" e:name="external"><eqn>1</eqn><e:non_negative/></stock>
        <aux name="Curve"><eqn>TIME</eqn><e:gf>note</e:gf>
          <gf e:type="info" xml:lang="en" note="one" x:note="two">
            <e:xpts>note</e:xpts><xpts>0,1</xpts><ypts>2,3</ypts>
          </gf>
        </aux>
        <e:gf name="Other"/>
      </variables></model>
    </xmile>""")
    model = parse_stmx(str(path), compat_mode=mode)
    assert model.stocks["Water"].non_negative
    assert model.auxs["Curve"].graphical_function.xpts == [0, 1]
    model.update_aux("Curve", graphical_function=GraphicalFunction([4, 5], xpts=[0, 1]))
    for native in (True, False):
        xml = model.to_xml(for_stella=native, auto_layout=False, compat_mode=mode)
        root = ET.fromstring(xml)
        assert root.find(".//{*}stock").get("{urn:other}name") == "external"
        assert len(root.findall(".//{urn:other}non_negative")) == 2
        assert len(root.findall(".//{urn:other}gf")) == 2
        gf = root.find(".//{http://docs.oasis-open.org/xmile/ns/XMILE/v1.0}gf")
        assert gf.get("{urn:other}type") == "info"
        assert gf.get("{http://www.w3.org/XML/1998/namespace}lang") == "en"
        assert gf.get("note") == "one"
        assert gf.get("{http://docs.oasis-open.org/xmile/ns/XMILE/v1.0}note") == "two"
        assert gf.find("{urn:other}xpts").text == "note"
        path.write_text(xml)
        assert parse_stmx(str(path), compat_mode=mode).auxs["Curve"].graphical_function.ypts == [4, 5]


@pytest.mark.parametrize("name", ["", "  ", "&#9;"])
def test_blank_lookup_name_is_recoverable_in_permissive_import(tmp_path, name):
    path = tmp_path / "blank.xmile"
    xml = _lookup_model().to_xml(auto_layout=False)
    path.write_text(xml.replace("<gf>", f'<gf name="{name}">'))
    with pytest.raises(ValueError, match="blank lookup name"):
        parse_stmx(str(path), compat_mode="strict")
    model = parse_stmx(str(path))
    assert any("blank lookup name" in warning for warning in model.compatibility_warnings)
    assert model.auxs["Curve"].graphical_function == _lookup_model().auxs["Curve"].graphical_function


def test_xmile_precedence_matches_feature_detection(tmp_path):
    path = tmp_path / "mixed.xmile"
    xml = """<xmile xmlns="http://docs.oasis-open.org/xmile/ns/XMILE/v1.0"
        xmlns:i="http://iseesystems.com/XMILE">
        <model><i:variables/><variables>
          <stock name="Tank"><i:eqn>99</i:eqn><eqn>1</eqn></stock>
        </variables></model></xmile>"""
    path.write_text(xml)
    assert parse_stmx(str(path), compat_mode="strict").stocks["Tank"].initial_value == "1"
    path.write_text(xml.replace("</variables>", '<gf name="Ramp"/></variables>'))
    with pytest.raises(ValueError, match="standalone_lookups"):
        parse_stmx(str(path), compat_mode="strict")


@pytest.mark.parametrize("tag", ["inflow", "outflow"])
def test_fallback_namespace_does_not_double_count_stock_flows(tmp_path, tag):
    path = tmp_path / "flows.xmile"
    path.write_text(f"""<xmile xmlns="http://docs.oasis-open.org/xmile/ns/XMILE/v1.0"
        xmlns:i="http://iseesystems.com/XMILE">
        <model><variables>
          <stock name="Tank"><eqn>1</eqn>
            <i:{tag}>Change</i:{tag}><{tag}>Change</{tag}>
          </stock>
          <flow name="Change"><eqn>1</eqn></flow>
        </variables></model></xmile>""")
    model = parse_stmx(str(path), compat_mode="strict")
    assert getattr(model.stocks["Tank"], tag + "s") == ["Change"]
    xml = ET.fromstring(model.to_xml(auto_layout=False, compat_mode="strict"))
    assert [elem.text for elem in xml.findall(f".//{{*}}stock/{{*}}{tag}")] == ["Change"]


def test_standalone_tables_cannot_bypass_numerical_checks(tmp_path):
    path = tmp_path / "standalone.stmx"
    body = '<gf name="k"><xpts>0,1</xpts><ypts>NaN,2</ypts></gf>'
    xml = _lookup_model().to_xml(auto_layout=False)
    path.write_text(
        xml.replace("<variables>", '<variables><aux name="K"><eqn>1</eqn></aux>' + body),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="standalone_lookups"):
        parse_stmx(str(path), compat_mode="strict")
    model = parse_stmx(str(path))
    assert model.compatibility_warnings
    saved = ET.fromstring(model.to_xml(auto_layout=False))
    assert saved.find(".//{*}gf[@name='k']/{*}ypts").text == "NaN,2"
    with pytest.raises(ValueError, match="standalone_lookups"):
        model.to_xml(compat_mode="strict")
    with pytest.raises(ValueError, match="standalone_lookups"):
        run_simulation(model)


def test_same_spelling_for_another_owners_table_cannot_be_repaired_by_guessing(tmp_path):
    file = tmp_path / "ambiguous.stmx"
    file.write_text("""<xmile><model><variables>
        <aux name="Rate"><eqn>1</eqn></aux>
        <aux name="Curve"><eqn>TIME</eqn><gf name="Rate"><xpts>1,2</xpts>
        <ypts>2,3</ypts></gf></aux><aux name="Output"><eqn>RATE</eqn></aux>
        </variables></model></xmile>""")
    model = parse_stmx(str(file))
    message = " ".join(model.identifier_collisions())
    assert "aux[1]" in message and "aux[2].gf" in message
    with pytest.raises(ValueError, match="reimport"):
        model.rename_variable("Rate", "Price")
    with pytest.raises(ValueError, match="Ambiguous reference"):
        model.delete_variable("Curve")
    assert "Curve" in model.auxs
    assert model.auxs["Output"].equation == "RATE"
    with pytest.raises(ValueError, match="reimport"):
        model.to_xml()


@pytest.mark.parametrize("kind", ["aux", "flow", "stock"])
def test_view_uses_unique_equivalent_spelling(tmp_path, kind):
    file = tmp_path / "view.stmx"
    file.write_text(f"""<xmile><model><variables>
        <{kind} name="Flow Rate"><eqn>1</eqn></{kind}></variables>
        <views><view><{kind} name="flow__rate" x="93" y="58"/></view></views>
        </model></xmile>""")
    model = parse_stmx(str(file), compat_mode="strict")
    item = getattr(model, kind + "s")["Flow_Rate"]
    assert (item.x, item.y, item.position_source) == (93, 58, "user")


def test_permissive_time_repair_requires_explicit_values(tmp_path):
    from stella_mcp.simulate import check_simulation_model

    file = tmp_path / "bad-step.stmx"
    file.write_text("""<xmile><sim_specs><start>bad</start><dt>NaN</dt></sim_specs>
        <model><variables><stock name="S"><eqn>1</eqn></stock></variables></model></xmile>""")
    model = parse_stmx(str(file))
    assert any(e.category == "invalid_sim_specs" for e in validate_model(model))
    model.set_sim_specs(start=0)
    for operation in [lambda: check_simulation_model(model), lambda: model.to_xml(compat_mode="strict"),
                      lambda: model.to_xml()]:
        with pytest.raises(ValueError, match="dt"):
            operation()
    model.set_sim_specs(dt=1)
    check_simulation_model(model)
    assert not any(e.category == "invalid_sim_specs" for e in validate_model(model))
    assert model.to_xml(compat_mode="strict")


def test_backend_display_names_do_not_change_authored_spelling():
    pytest.importorskip("pysd")
    model = StellaModel("Names")
    model.set_sim_specs(start=0, stop=2, dt=1)
    model.add_stock("Stored_water", "1")
    model.add_aux("growth_rate", "1")
    model.add_flow("flow_in", "growth_rate", to_stock="Stored_water")
    assert _series(run_simulation(model))["Stored water"] == [1, 2, 3]
    assert _series(run_simulation(model, overrides={"growth_rate": 2}))["Stored water"] == [1, 3, 5]
    assert 'name="Stored_water"' in model.to_xml()
    assert 'name="growth_rate"' in model.to_xml()
