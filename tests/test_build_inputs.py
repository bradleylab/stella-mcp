"""Build-tool schemas and preflight failures at the MCP call boundary."""

import asyncio

import pytest
from jsonschema import Draft202012Validator

from stella_mcp import server


@pytest.fixture
def call():
    server._clear_session_store()

    def invoke(tool, **args):
        return asyncio.run(server.call_tool(tool, args))

    assert not invoke("create_model", name="Existing", model_id="existing").is_error
    return invoke


@pytest.mark.parametrize(
    "kind,stage,field",
    [
        ("stock", "stocks", "initial_value"),
        ("aux", "auxs", "equation"),
        ("flow", "flows", "equation"),
    ],
)
def test_equation_schemas_and_storage(call, kind, stage, field):
    values = (1.125, "1.234567890123456789e-3", "TIME + 1", "INF", "-INF")
    for index, value in enumerate(values):
        item = {"name": f"Item{index}", field: value}
        for action in ("add", "update"):
            tool = f"{action}_{kind}"
            args = item if action == "add" else item | {field: values[index - 1]}
            Draft202012Validator(server._TOOLS[tool].input_schema).validate(args)
            result = call(tool, **args)
            assert not result.is_error
            key = "auxiliary" if kind == "aux" else kind
            assert result.structured_content[key][field] == str(args[field])
        for tool in ("add_variables", "build_model"):
            args = {stage: [item | {"name": f"Batch{index}"}]}
            if tool == "build_model":
                args["name"] = f"Model{index}"
            Draft202012Validator(server._TOOLS[tool].input_schema).validate(args)
            result = call(tool, **args)
            assert not result.is_error
            key = "auxiliaries" if kind == "aux" else stage
            variables = result.structured_content["model"]["variables"][key]
            added = next(v for v in variables if v["name"] == f"Batch{index}")
            assert added[field] == str(value)


def test_bad_domain_and_time_text_say_how_to_fix_input(call):
    table = {"xpts": [0, 1], "xscale": {"min": 0, "max": 1}, "ypts": [0, 1]}
    lookup = call("add_aux", name="Curve", equation="TIME", graphical_function=table)
    timing = call("set_sim_specs", dt="tomorrow")
    assert timing.is_error and "finite number" in timing.content[0].text
    assert lookup.is_error and "exactly one of xscale or xpts" in lookup.content[0].text


@pytest.mark.parametrize("tool", ["build_model", "add_variables"])
@pytest.mark.parametrize(
    "stage,item,label,field",
    [
        ("stocks", {"name": "S", "initial_value": "NaN"}, "S", "initial_value"),
        ("flows", {"name": "F", "equation": "1e999"}, "F", "equation"),
        ("auxs", {"name": "A", "equation": 1, "x": float("inf")}, "A", "x"),
        ("auxs", 42, None, "object"),
        ("connectors", {"from_var": [], "to_var": "Rate"}, "Rate", "from_var"),
        ("modules", {"name": "M", "members": ["Tank", 4]}, "M", "members[1]"),
        ("modules", {"name": "M", "view": []}, "M", "view"),
        ("modules", {"name": "M", "style": 1}, "M", "style"),
    ],
)
def test_malformed_batch_identifies_bad_item_and_does_not_commit(call, tool, stage, item, label, field):
    args = {
        "stocks": [{"name": "Tank", "initial_value": 1}],
        "auxs": [{"name": "Rate", "equation": "Tank"}],
        "flows": [{"name": "Drain", "equation": 1}],
        "connectors": [{"from_var": "Tank", "to_var": "Rate"}],
        "modules": [{"name": "Group", "members": ["Tank"]}],
    }
    args[stage].append(item)
    if tool == "build_model":
        args["name"] = "New"
    result = call(tool, **args)
    assert result.is_error
    error = result.structured_content["error"]
    assert error["code"] == "invalid_input"
    assert (error["stage"], error["index"], error["item_name"]) == (stage, 1, label)
    assert field in result.content[0].text and f"{stage}[1]" in result.content[0].text
    assert len(call("list_models").structured_content["models"]) == 1
    assert not call("add_stock", name="Tank", initial_value=3).is_error


@pytest.mark.parametrize("stage", ["stocks", "flows", "auxs", "connectors", "modules"])
def test_invalid_arrays_are_refused_before_model_lookup(call, stage):
    result = call("add_variables", model_id="absent", **{stage: {}})
    assert result.structured_content["error"]["code"] == "invalid_input"
    assert stage in result.content[0].text and "array" in result.content[0].text


@pytest.mark.parametrize("bad", [None, False, "-Infinity", "nan", "1e+400", float("inf")])
def test_bad_literal_never_changes_equation(call, bad):
    assert not call("add_aux", name="Rate", equation="3").is_error
    result = call("update_aux", name="Rate", equation=bad)
    assert result.is_error and "equation" in result.content[0].text
    assert call("list_variables").structured_content["variables"]["auxiliaries"][0]["equation"] == "3"


@pytest.mark.parametrize("bad", ["bad", True, float("nan"), pytest.param(10**400, id="overflow")])
def test_bad_coordinate_cannot_partially_update_stock(call, bad):
    assert not call("add_stock", name="Tank", initial_value=3).is_error
    result = call("update_stock", name="Tank", initial_value=7, y=bad)
    assert result.is_error and result.structured_content["error"]["code"] == "invalid_input"
    assert "y" in result.content[0].text
    assert call("list_variables").structured_content["variables"]["stocks"][0]["initial_value"] == "3"


@pytest.mark.parametrize("tool", ["create_model", "build_model", "set_sim_specs"])
def test_numeric_time_strings_are_supported_by_schema_and_handler(call, tool):
    times = {"start": "-1", "stop": 5, "dt": "2.5e-1"}
    args = {"sim_specs": times} if tool == "build_model" else times
    if tool != "set_sim_specs":
        args["name"] = "Timed"
    Draft202012Validator(server._TOOLS[tool].input_schema).validate(args)
    result = call(tool, **args)
    assert not result.is_error
    specs = result.structured_content.get("model", result.structured_content)["sim_specs"]
    assert (specs["start"], specs["stop"], specs["dt"]) == (-1, 5, 0.25)


@pytest.mark.parametrize(
    "tool,args,field",
    [
        ("create_model", {"name": "Bad", "start": "-inf"}, "start"),
        ("build_model", {"name": "Bad", "sim_specs": []}, "sim_specs"),
        ("build_model", {"name": "Bad", "sim_specs": {"dt": True}}, "dt"),
        ("set_sim_specs", {"stop": "1e309"}, "stop"),
        ("set_sim_specs", {"dt": float("nan")}, "dt"),
        ("set_sim_specs", {"method": []}, "method"),
        ("create_module", {"name": "Group", "members": ""}, "members"),
        ("add_to_module", {"module_name": "Group", "members": [None]}, "members[0]"),
        ("set_module_view", {"module_name": "G", "x": 0, "y": 0, "width": True, "height": 1}, "width"),
    ],
)
def test_bad_settings_do_not_create_or_change_models(call, tool, args, field):
    before = call("inspect_model").structured_content["model"]
    result = call(tool, **args)
    assert result.is_error and result.structured_content["error"]["code"] == "invalid_input"
    assert field in result.content[0].text
    assert len(call("list_models").structured_content["models"]) == 1
    assert call("inspect_model").structured_content["model"] == before
