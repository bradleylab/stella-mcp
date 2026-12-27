"""Tests for the batch construction tools (build_model, add_variables)."""

import asyncio

from stella_mcp import server as server_mod

SIR_BATCH = {
    "name": "SIR",
    "model_id": "sir",
    "sim_specs": {"start": 0, "stop": 100, "dt": 0.125, "time_units": "Days"},
    "stocks": [
        {"name": "Susceptible", "initial_value": "9999", "units": "people"},
        {"name": "Infected", "initial_value": "1", "units": "people"},
        {"name": "Recovered", "initial_value": "0", "units": "people"},
    ],
    "auxs": [
        {"name": "contact_rate", "equation": "6"},
        {"name": "infectivity", "equation": "0.25"},
        {"name": "recovery_time", "equation": "2", "units": "days"},
        {"name": "total_population", "equation": "Susceptible + Infected + Recovered"},
    ],
    "flows": [
        {
            "name": "infection",
            "equation": "Susceptible * contact_rate * infectivity * Infected / total_population",
            "from_stock": "Susceptible",
            "to_stock": "Infected",
        },
        {
            "name": "recovery",
            "equation": "Infected / recovery_time",
            "from_stock": "Infected",
            "to_stock": "Recovered",
        },
    ],
    "modules": [
        {"name": "Disease Dynamics", "members": ["Susceptible", "Infected", "Recovered"]}
    ],
}


def _call(name, arguments):
    return asyncio.run(server_mod.call_tool(name, arguments))


def _fresh_session(monkeypatch, key):
    server_mod._clear_session_store()
    monkeypatch.setattr(server_mod, "_get_session_key", lambda: key)


def test_build_model_creates_full_model_in_one_call(monkeypatch):
    _fresh_session(monkeypatch, 3001)

    result = _call("build_model", SIR_BATCH)

    assert not result.is_error
    sc = result.structured_content
    assert sc["model_id"] == "sir"
    assert sc["added"] == {
        "stocks": 3, "flows": 2, "auxiliaries": 4, "connectors": 0, "modules": 1,
    }
    # Connector sync ran by default and wired the equation dependencies.
    assert sc["connector_sync"]["added"] > 0
    assert sc["validation"]["passed"] is True
    assert sc["model"]["counts"]["stocks"] == 3
    # The built model is registered and current.
    listed = _call("list_models", {})
    assert [m["model_id"] for m in listed.structured_content["models"]] == ["sir"]
    assert listed.structured_content["models"][0]["current"] is True


def test_build_reports_validation_failure_in_text_and_data(monkeypatch):
    _fresh_session(monkeypatch, 3012)
    result = _call("build_model", {
        "name": "Broken",
        "stocks": [{"name": "Tank", "initial_value": "Missing"}],
    })
    assert not result.is_error  # the model remains available for repair
    assert not result.structured_content["validation"]["passed"]
    assert "Validation failed" in result.content[0].text
    assert "Missing" in result.content[0].text


def test_build_model_failure_is_atomic(monkeypatch):
    """An invalid item must leave the session without the model."""
    _fresh_session(monkeypatch, 3002)
    bad = {
        "name": "Broken",
        "model_id": "broken",
        "stocks": [{"name": "S", "initial_value": "1"}],
        "flows": [
            {"name": "ok_flow", "equation": "1", "from_stock": "S"},
            {"name": "bad_flow", "equation": "1", "from_stock": "NoSuchStock"},
        ],
    }

    result = _call("build_model", bad)

    assert result.is_error
    err = result.structured_content["error"]
    assert err["code"] == "invalid_input"
    assert err["stage"] == "flows"
    assert err["index"] == 1
    assert err["item_name"] == "bad_flow"
    listed = _call("list_models", {})
    assert listed.structured_content["models"] == []


def test_add_variables_extends_existing_model(monkeypatch):
    _fresh_session(monkeypatch, 3003)
    _call("create_model", {"name": "Pop", "model_id": "pop"})
    _call("add_stock", {"model_id": "pop", "name": "Population", "initial_value": "100"})

    result = _call("add_variables", {
        "model_id": "pop",
        "auxs": [{"name": "growth_rate", "equation": "0.1"}],
        "flows": [
            {
                "name": "growth",
                "equation": "Population * growth_rate",
                "to_stock": "Population",
            }
        ],
    })

    assert not result.is_error
    sc = result.structured_content
    assert sc["added"]["flows"] == 1
    assert sc["added"]["auxiliaries"] == 1
    assert sc["connector_sync"]["added"] == 2
    assert sc["validation"]["passed"] is True


def test_add_variables_failure_leaves_model_unchanged(monkeypatch):
    _fresh_session(monkeypatch, 3004)
    _call("create_model", {"name": "Pop", "model_id": "pop"})
    _call("add_stock", {"model_id": "pop", "name": "Population", "initial_value": "100"})

    result = _call("add_variables", {
        "model_id": "pop",
        "auxs": [
            {"name": "good_aux", "equation": "1"},
            {"name": "population", "equation": "2"},  # duplicate XMILE name -> error
        ],
    })

    assert result.is_error
    err = result.structured_content["error"]
    assert err["stage"] == "auxs"
    assert err["index"] == 1
    inspected = _call("inspect_model", {"model_id": "pop", "include_validation": False})
    counts = inspected.structured_content["model"]["counts"]
    # Neither aux landed: the partial batch was rolled back wholesale.
    assert counts["auxiliaries"] == 0
    assert counts["stocks"] == 1


def test_build_model_sync_connectors_false_respected(monkeypatch):
    _fresh_session(monkeypatch, 3005)
    args = {
        "name": "NoSync",
        "model_id": "nosync",
        "sync_connectors": False,
        "stocks": [{"name": "S", "initial_value": "1"}],
        "auxs": [{"name": "k", "equation": "0.5"}],
        "flows": [{"name": "out", "equation": "S * k", "from_stock": "S"}],
    }

    result = _call("build_model", args)

    sc = result.structured_content
    assert "connector_sync" not in sc
    assert sc["model"]["counts"]["connectors"] == 0


def test_build_model_accepts_graphical_function_items(monkeypatch):
    _fresh_session(monkeypatch, 3006)
    args = {
        "name": "GF",
        "model_id": "gf",
        "auxs": [
            {
                "name": "lookup_rate",
                "equation": "GRAPH(TIME)",
                "graphical_function": {
                    "xscale": {"min": 0, "max": 100},
                    "ypts": [0.1, 0.2, 0.4, 0.6],
                    "type": "continuous",
                },
            }
        ],
    }

    result = _call("build_model", args)

    assert not result.is_error
    aux = result.structured_content["model"]["variables"]["auxiliaries"][0]
    assert aux["graphical_function"]["ypts"] == [0.1, 0.2, 0.4, 0.6]


def test_build_model_missing_required_field_names_item(monkeypatch):
    _fresh_session(monkeypatch, 3007)
    args = {
        "name": "Missing",
        "stocks": [{"name": "S"}],  # missing initial_value
    }

    result = _call("build_model", args)

    assert result.is_error
    err = result.structured_content["error"]
    assert err["stage"] == "stocks"
    assert err["index"] == 0
    assert "initial_value" in err["message"]


def test_build_model_module_view_and_style_applied(monkeypatch):
    _fresh_session(monkeypatch, 3008)
    args = {
        "name": "Mods",
        "model_id": "mods",
        "stocks": [{"name": "S", "initial_value": "1"}],
        "modules": [
            {
                "name": "Core",
                "members": ["S"],
                "view": {"x": 100, "y": 100, "width": 300, "height": 200},
                "style": {"background": "#FFF7E6", "label_side": "top"},
            }
        ],
    }

    result = _call("build_model", args)

    assert not result.is_error
    module = result.structured_content["model"]["modules"][0]
    assert module["box"] == {"x": 100, "y": 100, "width": 300, "height": 200}
    assert module["style"]["background"] == "#FFF7E6"
    assert module["style"]["label_side"] == "top"


def test_build_model_non_string_equation_fails_atomically(monkeypatch):
    """A non-string equation must fail at item validation, before registration.

    Regression: connector sync previously ran after registration, so a
    value that only exploded during sync left the broken model in the
    session with an internal_error.
    """
    _fresh_session(monkeypatch, 3009)
    args = {
        "name": "BadEq",
        "model_id": "badeq",
        "stocks": [{"name": "S", "initial_value": "1"}],
        "auxs": [{"name": "k", "equation": ["not", "a", "string"]}],
    }

    result = _call("build_model", args)

    assert result.is_error
    err = result.structured_content["error"]
    assert err["code"] == "invalid_input"
    assert err["stage"] == "auxs"
    assert err["index"] == 0
    listed = _call("list_models", {})
    assert listed.structured_content["models"] == []


def test_add_variables_non_string_equation_leaves_model_unchanged(monkeypatch):
    _fresh_session(monkeypatch, 3010)
    _call("create_model", {"name": "Pop", "model_id": "pop"})
    _call("add_stock", {"model_id": "pop", "name": "Population", "initial_value": "100"})

    result = _call("add_variables", {
        "model_id": "pop",
        "auxs": [{"name": "k", "equation": {"bad": True}}],
    })

    assert result.is_error
    assert result.structured_content["error"]["stage"] == "auxs"
    inspected = _call("inspect_model", {"model_id": "pop", "include_validation": False})
    assert inspected.structured_content["model"]["counts"]["auxiliaries"] == 0


def test_build_model_numeric_equation_coerced(monkeypatch):
    """Plain numbers are common for constant parameters; coerce, don't reject."""
    _fresh_session(monkeypatch, 3011)
    args = {
        "name": "Num",
        "model_id": "num",
        "stocks": [{"name": "S", "initial_value": 100}],
        "auxs": [{"name": "k", "equation": 0.1}],
    }

    result = _call("build_model", args)

    assert not result.is_error
    model = result.structured_content["model"]
    assert model["variables"]["stocks"][0]["initial_value"] == "100"
    assert model["variables"]["auxiliaries"][0]["equation"] == "0.1"


def test_error_details_cannot_clobber_envelope_keys():
    """Exception .details with reserved keys must not corrupt the envelope."""
    from stella_mcp.server import _error_result

    result = _error_result(
        code="invalid_input",
        message="real message",
        category="user_input",
        details={"code": "spoofed", "message": "spoofed", "stage": "flows"},
    )

    err = result.structured_content["error"]
    assert err["code"] == "invalid_input"
    assert err["message"] == "real message"
    assert err["stage"] == "flows"
