"""Regression tests for model selection and destructive edit safety."""

import asyncio
import xml.etree.ElementTree as ET

import pytest
from jsonschema import Draft202012Validator
from mcp.types import LATEST_PROTOCOL_VERSION

from stella_mcp import server
from stella_mcp.templates import save_user_template
from stella_mcp.tool_schemas import build_tool_definitions
from stella_mcp.xmile import StellaModel


@pytest.fixture
def call(tmp_path, monkeypatch):
    monkeypatch.setenv("STELLA_MCP_TEMPLATE_DIR", str(tmp_path))
    server._clear_session_store()
    workspace = asyncio.run(server.call_tool("create_workspace", {})).structured_content

    def invoke(tool, **args):
        return asyncio.run(
            server.call_tool(tool, workspace | args, protocol_version=LATEST_PROTOCOL_VERSION)
        )

    assert not invoke(
        "build_model",
        model_id="a",
        name="First",
        stocks=[{"name": "Tank", "initial_value": "1"}],
        flows=[{"name": "input", "equation": "2", "to_stock": "Tank"}],
    ).is_error
    assert not invoke("create_model", model_id="b", name="Second").is_error
    return invoke


@pytest.mark.parametrize(
    "tool",
    [
        "inspect_model",
        "validate_model",
        "list_variables",
        "list_modules",
        "list_connectors",
        "get_model_xml",
    ],
)
def test_read_preserves_implicit_edit_target(call, tool):
    assert not call(tool, model_id="a").is_error
    edit = call("add_stock", name="Other", initial_value="5")
    assert edit.structured_content["model_id"] == "b"
    assert not call("add_aux", model_id="a", name="rate", equation="0.1").is_error
    assert call("list_variables").structured_content["model_id"] == "a"


def test_failed_identifier_edit_preserves_selection(call):
    assert call("add_aux", model_id="a", name="tank", equation="1").is_error
    assert call("list_variables").structured_content["model_id"] == "b"


@pytest.mark.parametrize("bad", [
    {"ypts": "12"}, {"ypts": {"1": 0, "2": 0}}, {"ypts": [False, True]},
    {"xpts": [0, None]}, {"xpts": [0, 10**400]}, {"yscale": {"min": False, "max": 2}},
    {"name": "  "}, {"name": 42}, {"name": "a\nb"}, {"xpts": None, "xscale": None},
    {"xscale": {"min": 0, "max": 1}}, {"ypts": None},
])
def test_bad_lookup_input_does_not_add_a_variable(call, bad):
    table = {"xpts": [0, 1], "ypts": [1, 2]} | bad
    result = call("add_aux", name="Curve", equation="GRAPH(TIME)", graphical_function=table)
    assert result.is_error
    assert result.structured_content["error"]["code"] == "invalid_input"
    assert not call("add_aux", name="Curve", equation="1").is_error


@pytest.mark.parametrize("kind,group,domain,mode", [
    ("aux", "auxiliaries", "<xpts>0,1</xpts>", "discrete"),
    ("flow", "flows", '<xscale min="0" max="1"/>', "extrapolate"),
])
def test_edit_imported_lookup_keeps_identity_and_mode(call, tmp_path, kind, group, domain, mode):
    path = tmp_path / "lookup.xmile"
    path.write_text(f"""<xmile><model><variables>
        <stock name="Water"><eqn>1</eqn></stock>
        <{kind} name="Curve"><eqn>GRAPH(TIME)</eqn>
          <gf name="Water" type="{mode}" xmlns:e="urn:test" e:label="note">{domain}
            <e:info>extra</e:info>
            <yscale min="0" max="10"/><ypts>1,2</ypts>
          </gf>
        </{kind}>
    </variables></model></xmile>""")
    assert not call("read_model", filepath=str(path)).is_error
    edit = f"update_{kind}"
    schema = next(t.input_schema for t in build_tool_definitions() if t.name == edit)
    validate = Draft202012Validator(schema["properties"]["graphical_function"]).validate

    def snapshot():
        variables = call("list_variables").structured_content["variables"]
        return variables[group][0]["graphical_function"]

    original = snapshot()
    validate(original)
    assert not call(edit, name="Curve", graphical_function=original).is_error
    assert original["name"] == "Water" and original["type"] == mode
    points = {"xpts": [0, 1], "ypts": [2, 3]}
    assert not call(edit, name="Curve", graphical_function=points).is_error
    assert snapshot() == original | points | {"xscale": None}
    assert "ambiguous_identifier" in str(call("validate_model").structured_content)
    assert call("get_model_xml", compat_mode="strict").is_error

    renamed = points | {"name": 'Ramp "A"', "type": "continuous"}
    assert not call(edit, name="Curve", graphical_function=renamed).is_error
    xml = call("get_model_xml", compat_mode="strict").structured_content["xml"]
    gf = ET.fromstring(xml).find(".//{*}gf")
    assert gf.attrib == {"name": 'Ramp "A"', "type": "continuous", "{urn:test}label": "note"}
    assert gf.find("{urn:test}info").text == "extra"
    assert gf.find("{*}yscale").get("max") == "10"


def test_nullable_lookup_snapshot_is_valid_tool_input(call):
    table = {"xpts": [0, 1], "ypts": [1, 2]}
    assert not call("add_aux", name="Curve", equation="TIME").is_error
    assert not call("update_aux", name="Curve", graphical_function=table).is_error
    result = call("list_variables").structured_content
    snapshot = result["variables"]["auxiliaries"][0]["graphical_function"]
    schema = next(t.input_schema for t in build_tool_definitions() if t.name == "update_aux")
    validator = Draft202012Validator(schema["properties"]["graphical_function"])
    validator.validate(snapshot)
    assert not validator.is_valid(snapshot | {"xscale": {"min": 0, "max": 1}})
    assert not validator.is_valid(snapshot | {"xpts": None})
    assert not call("update_aux", name="Curve", graphical_function=snapshot).is_error


@pytest.mark.parametrize(
    "tool, args",
    [
        ("add_stock", {"model_id": None, "name": "Other", "initial_value": "5"}),
        (
            "update_stock",
            {"model_id": "a", "name": "Tank", "initial_value": "5", "non_negative": None},
        ),
        ("add_variables", {"model_id": "a", "stocks": None}),
        ("add_variables", {"model_id": "a", "flows": None}),
    ],
)
def test_null_is_not_an_omitted_edit_argument(call, tool, args):
    before = {
        mid: call("get_model_xml", model_id=mid).structured_content["xml"] for mid in ("a", "b")
    }
    result = call(tool, **args)
    assert result.is_error
    assert result.structured_content["error"]["code"] == "invalid_input"
    assert call("list_variables").structured_content["model_id"] == "b"
    for mid, xml in before.items():
        assert call("get_model_xml", model_id=mid).structured_content["xml"] == xml
    assert call("add_stock", name="Other", initial_value="5").structured_content["model_id"] == "b"


@pytest.mark.parametrize("flag", ["false", "true", 1, 0, None, []])
def test_destructive_flags_require_booleans_before_model_selection(call, flag):
    for tool, args in [
        ("delete_variable", {"name": "Tank", "force": flag}),
        ("save_as_template", {"template_name": "demo", "overwrite": flag}),
    ]:
        result = call(tool, model_id="a", **args)
        assert result.is_error
        assert result.structured_content["error"]["code"] == "invalid_input"
        assert "boolean" in result.content[0].text
        assert call("list_variables").structured_content["model_id"] == "b"
    assert call("delete_variable", model_id="a", name="Tank", force=False).is_error
    assert not call("delete_variable", model_id="a", name="Tank", force=True).is_error


@pytest.mark.parametrize("tool", ["build_model", "add_variables"])
@pytest.mark.parametrize("stage", ["stocks", "flows"])
def test_invalid_batch_flags_do_not_select_or_edit_models(call, tool, stage):
    args = {"name": "Replace"} if tool == "build_model" else {}
    field = "initial_value" if stage == "stocks" else "equation"
    args[stage] = [
        {"name": "first", field: "0", "non_negative": False},
        {"name": "second", field: "1", "non_negative": "false"},
    ]
    result = call(tool, model_id="new" if tool == "build_model" else "a", **args)
    assert result.is_error
    error = result.structured_content["error"]
    assert error["code"] == "invalid_input" and "non_negative" in error["message"]
    assert (error["stage"], error["index"], error["item_name"]) == (stage, 1, "second")
    assert call("list_variables").structured_content["model_id"] == "b"
    xml = call("get_model_xml", model_id="a").structured_content["xml"]
    assert "Tank" in xml and "first" not in xml and "second" not in xml


def test_direct_calls_also_reject_string_flags(monkeypatch, tmp_path):
    monkeypatch.setenv("STELLA_MCP_TEMPLATE_DIR", str(tmp_path))
    model = StellaModel()
    model.add_stock("Tank", "1")
    model.add_flow("input", "2", to_stock="Tank")
    with pytest.raises(ValueError, match="boolean"):
        model.delete_variable("Tank", force="false")
    with pytest.raises(ValueError, match="boolean"):
        save_user_template("demo", model, overwrite="false")
    assert "Tank" in model.stocks
    assert not list(tmp_path.iterdir())


def test_equation_literals_survive_individual_and_batch_edits(call):
    value = 1.23456789123456
    assert not call("add_stock", name="Tank", initial_value=100).is_error
    assert not call("add_aux", name="rate", equation=value).is_error
    assert not call("add_flow", name="output", equation=value, from_stock="Tank").is_error
    assert not call("add_variables", auxs=[{"name": "other", "equation": value}]).is_error
    result = call("get_model_xml")
    assert not result.is_error
    assert result.structured_content["xml"].count(f"<eqn>{value}</eqn>") == 3


@pytest.mark.parametrize("bad", [True, {}, [], float("inf"), float("nan")])
def test_invalid_equations_never_corrupt_a_model(call, bad):
    assert call("add_aux", name="k", equation=bad).is_error
    assert not call("add_aux", name="k", equation="1").is_error
    assert call("update_aux", name="k", equation=bad).is_error
    assert "<eqn>1</eqn>" in call("get_model_xml").structured_content["xml"]


def test_missing_input_names_the_field(call):
    result = call("add_stock", name="S")
    assert result.structured_content["error"]["code"] == "invalid_input"
    assert "initial_value" in result.content[0].text


@pytest.mark.parametrize("tool,suffix", [("save_model", ".stmx"), ("render_diagram", ".svg")])
def test_only_explicit_replacement_and_nonselecting_export(call, tmp_path, tool, suffix):
    path = tmp_path / ("saved" + suffix)
    args = {"model_id": "a", "filepath": str(tmp_path / "saved")}
    first = call(tool, **args)
    assert not first.is_error
    assert first.structured_content["outputs"] == [{"path": str(path), "action": "created"}]
    assert str(path) in first.content[0].text
    path.write_text("preserve me")
    for flags in ({}, {"overwrite": False}, {"overwrite": "true"}, {"overwrite": 1}):
        refused = call(tool, **args, **flags)
        assert refused.is_error and "outputs" not in refused.structured_content
        assert path.read_text() == "preserve me"
    second = call(tool, **args, overwrite=True)
    assert second.structured_content["outputs"] == [{"path": str(path), "action": "replaced"}]
    assert path.read_text() != "preserve me"
    assert call("list_variables").structured_content["model_id"] == "b"
    assert not call("delete_model", model_id="b").is_error
    assert not call(tool, **args, overwrite=True).is_error
    assert call("add_aux", name="Other", equation="1").is_error


def test_illegal_xml_names_fail_before_edit(call):
    assert call("create_model", name="A\x0b", model_id="bad").is_error
    assert call("build_model", name="A\x0b", model_id="bad",
                stocks=[{"name": "Tank", "initial_value": "0"}]).is_error
    assert call("add_stock", model_id="a", name="S\x0b", initial_value="0").is_error
    assert not call("get_model_xml", model_id="a").is_error


def test_invalid_xml_cannot_replace_a_model(call, tmp_path):
    path = tmp_path / "good.stmx"
    assert not call("save_model", model_id="a", filepath=str(path)).is_error
    original = path.read_bytes()
    assert not call("build_model", model_id="bad", name="Bad units",
                    stocks=[{"name": "Tank", "initial_value": "0", "units": "m\x0b"}]).is_error
    assert call("get_model_xml", model_id="bad", compat_mode="strict").is_error
    assert call("save_model", model_id="bad", filepath=str(path), overwrite=True).is_error
    assert path.read_bytes() == original


def test_invalid_response_never_publishes(call, tmp_path, monkeypatch):
    def fail(*args):
        raise ValueError("response mismatch")

    path = tmp_path / "saved.stmx"
    monkeypatch.setattr(server, "_validate_success_result", fail)
    result = call("save_model", model_id="a", filepath=str(path))
    assert result.is_error
    assert not path.exists() and not list(tmp_path.iterdir())


def test_invalid_module_addition_leaves_members_unchanged():
    model = StellaModel()
    model.add_stock("Tank", "1")
    group = model.create_module("Group")
    with pytest.raises(ValueError, match="missing"):
        model.add_to_module("Group", ["Tank", "missing"])
    assert not group.members
    model.add_to_module("Group", ["Tank", "Tank"])
    assert group.members == ["Tank"]
