"""Check advertised success schemas against serialized MCP tool responses."""

import asyncio
import json
from copy import deepcopy
from typing import Any

import pytest
from jsonschema import Draft202012Validator

from stella_mcp import server
from stella_mcp.tool_schemas import build_tool_definitions


def _call(tool_name: str, **args: Any) -> dict[str, Any]:
    result = asyncio.run(server.call_tool(tool_name, args))
    assert not result.is_error, result.content
    return json.loads(result.model_dump_json(by_alias=True))["structuredContent"]


def _check_contract(
    name: str, payload: dict[str, Any], required: dict[str | tuple, Any]
) -> Draft202012Validator:
    tool = next(tool for tool in build_tool_definitions() if tool.name == name)
    schema = json.loads(tool.model_dump_json(by_alias=True))["outputSchema"]
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema)
    validator.validate(payload)
    validator.validate({**payload, "future_field": True})
    for path, wrong_type in required.items():
        broken = deepcopy(payload)
        parent = broken
        *prefix, field = (path,) if isinstance(path, str) else path
        for key in prefix:
            parent = parent[key]
        del parent[field]
        assert not validator.is_valid(broken), f"{name}: missing {path}"
        for value in (None, wrong_type):
            parent[field] = value
            assert not validator.is_valid(broken), f"{name}: invalid {path}={value!r}"
    return validator


def test_failed_validation_is_a_success_with_typed_issues() -> None:
    server._clear_session_store()
    model = _call("build_model", name="Broken", auxs=[{"name": "rate", "equation": "unknown"}])
    payload = _call("validate_model", model_id=model["model_id"])
    assert payload["passed"] is False
    validator = _check_contract(
        "validate_model", payload, {"model_id": 1, "passed": "false", "issues": ["error"]}
    )
    payload["issues"][0]["variable"] = None
    validator.validate(payload)
    payload["issues"][0]["message"] = []
    assert not validator.is_valid(payload)


@pytest.fixture
def accumulator() -> str:
    pytest.importorskip("pysd")
    server._clear_session_store()
    model = _call(
        "build_model",
        name="Accumulator",
        sim_specs={"start": 0, "stop": 2, "dt": 1},
        stocks=[{"name": "Volume", "initial_value": "0"}],
        auxs=[{"name": "rate", "equation": "1"}],
        flows=[{"name": "inflow", "equation": "rate", "to_stock": "Volume"}],
    )
    return model["model_id"]


def _check_analysis(name: str, payload: dict[str, Any], required: dict) -> Draft202012Validator:
    validator = _check_contract(name, payload, {"model_id": 1, "backend": "PySD", **required})
    assert payload.pop("csv_path", None) is None
    payload["backend"]["future_field"] = 1
    validator.validate(payload)
    validator.validate({**payload, "csv_path": None})
    assert not validator.is_valid({**payload, "csv_path": False})
    assert not validator.is_valid({**payload, "backend": {"warnings": [False]}})
    return validator


def test_simulation_contract(accumulator: str) -> None:
    payload = _call("simulate", model_id=accumulator)
    validator = _check_analysis(
        "simulate", payload, {"sim_specs": [], "series": ["Volume"], "warnings": [1]}
    )
    assert not validator.is_valid({**payload, "sim_specs": {"dt": "1"}})
    point = payload["series"][0]["points"][0]
    point["value"] = None
    validator.validate(payload)
    point["value"] = "0"
    assert not validator.is_valid(payload)


def test_scenario_contract(accumulator: str) -> None:
    payload = _call(
        "compare_scenarios",
        model_id=accumulator,
        scenarios=[{"name": "double", "overrides": {"rate": 2}}],
    )
    _check_analysis(
        "compare_scenarios",
        payload,
        {
            "sim_specs": [],
            "baseline": [],
            ("baseline", "warnings"): [False],
            "scenarios": [1],
            ("scenarios", 0, "warnings"): "warning",
        },
    )


def test_sensitivity_contract(accumulator: str) -> None:
    payload = _call(
        "sensitivity_analysis",
        model_id=accumulator,
        output={"variable": "Volume", "metric": "time_to_threshold", "threshold": 10},
        parameters=[{"name": "rate", "values": [1, 2]}],
    )
    assert payload["baseline"]["metric_value"] is None
    assert "series" not in payload["parameters"][0]["points"][0]
    _check_analysis(
        "sensitivity_analysis",
        payload,
        {
            "output": "Volume",
            "baseline": 0,
            "parameters": [None],
            ("parameters", 0, "warnings"): [1],
            "total_runs": 1.5,
            "warnings": [None],
        },
    )


def test_unconverged_calibration_is_a_success(accumulator: str) -> None:
    payload = _call(
        "calibrate",
        model_id=accumulator,
        observations={"time": [0, 1, 2], "targets": {"Volume": [0, 2, 4]}},
        parameters=[{"name": "rate"}],
        max_nfev=1,
    )
    assert payload["optimizer"]["converged"] is False
    assert payload["fit_series"] is None
    validator = _check_analysis(
        "calibrate",
        payload,
        {
            "objective": 0,
            "optimizer": [],
            ("optimizer", "converged"): 0,
            "parameters": ["rate"],
            "targets": [1],
            "target_metrics": [1],
            "warnings": [1],
        },
    )
    del payload["fit_series"]
    validator.validate(payload)
    payload["target_metrics"][0]["rmse"] = "0"
    assert not validator.is_valid(payload)
