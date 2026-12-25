"""Tests for the simulate tool (pysd-backed, optional extra).

The whole module is skipped when pysd is not installed; the
dependency-missing error path is covered in test_server_state_and_gf.py,
which runs without the sim extra.
"""

import asyncio
import tempfile
import warnings
from pathlib import Path

import pytest

pysd = pytest.importorskip("pysd")

from stella_mcp import server as server_mod  # noqa: E402
from stella_mcp.simulate import _compile_runner, run_simulation  # noqa: E402
from stella_mcp.xmile import StellaModel  # noqa: E402


def _call(name, arguments):
    return asyncio.run(server_mod.call_tool(name, arguments))


def _fresh_session(monkeypatch, key):
    server_mod._clear_session_store()
    monkeypatch.setattr(server_mod, "_get_session_key", lambda: key)


def _build_growth_model(monkeypatch, key):
    _fresh_session(monkeypatch, key)
    _call("build_model", {
        "name": "Growth",
        "model_id": "g",
        "sim_specs": {"start": 0, "stop": 10, "dt": 0.25},
        "stocks": [{"name": "Population", "initial_value": "100"}],
        "auxs": [{"name": "growth rate", "equation": "0.1"}],
        "flows": [
            {
                "name": "growth",
                "equation": 'Population * "growth rate"',
                "to_stock": "Population",
            }
        ],
    })


def test_simulate_growth_model(monkeypatch):
    _build_growth_model(monkeypatch, 4001)

    result = _call("simulate", {"model_id": "g", "max_points": 20})

    assert not result.is_error
    sc = result.structured_content
    assert sc["model_id"] == "g"
    assert sc["backend"]["name"] == "PySD"
    assert sc["backend"]["actual_integration_method"] == "Euler"
    assert sc["backend"]["unsupported_feature_preflight"] == {
        "status": "passed",
        "feature_codes": [],
    }
    [series] = sc["series"]
    assert series["name"] == "Population"
    assert len(series["points"]) <= 20
    assert series["points"][0]["t"] == 0
    assert series["points"][-1]["t"] == 10
    assert series["summary"]["initial"] == 100.0
    assert series["summary"]["final"] > 100.0


def test_simulate_override_flattens_growth(monkeypatch):
    _build_growth_model(monkeypatch, 4002)

    result = _call("simulate", {
        "model_id": "g",
        "overrides": {"growth_rate": 0},
    })

    [series] = result.structured_content["series"]
    assert series["summary"]["final"] == 100.0


def test_simulate_unknown_override_lists_candidates(monkeypatch):
    _build_growth_model(monkeypatch, 4003)

    result = _call("simulate", {"model_id": "g", "overrides": {"nope": 1}})

    assert result.is_error
    err = result.structured_content["error"]
    assert err["code"] == "invalid_input"
    assert "growth rate" in err["message"]


def test_simulate_rk4_model_warns_euler_only(monkeypatch):
    _fresh_session(monkeypatch, 4004)
    _call("build_model", {
        "name": "RK",
        "model_id": "rk",
        "sim_specs": {"start": 0, "stop": 5, "dt": 0.25, "method": "RK4"},
        "stocks": [{"name": "S", "initial_value": "1"}],
        "flows": [{"name": "f", "equation": "S * 0.1", "to_stock": "S"}],
    })

    result = _call("simulate", {"model_id": "rk"})

    assert not result.is_error
    assert any("Euler" in w for w in result.structured_content["warnings"])
    assert result.structured_content["backend"]["actual_integration_method"] == "Euler"
    assert result.structured_content["sim_specs"]["method"] == "RK4"
    assert "RK4" in result.content[0].text and "Euler" in result.content[0].text
    assert result.structured_content["backend"]["model_integration_method"] == "RK4"
    assert result.structured_content["backend"]["warnings"] == result.structured_content[
        "warnings"
    ]


def test_text_summaries_disclose_constant_stocks_and_actual_endpoint(monkeypatch):
    _build_growth_model(monkeypatch, 4040)
    assert not _call("set_sim_specs", {"stop": 1, "dt": 0.3, "method": "RK4"}).is_error
    for name, args in [
        ("simulate", {"overrides": {"Population": 5}}),
        ("compare_scenarios", {"scenarios": [{"name": "fixed", "overrides": {"Population": 5}}]}),
        ("sensitivity_analysis", {
            "parameters": [{"name": "Population", "values": [5, 10]}],
            "output": {"variable": "Population", "metric": "final"},
        }),
    ]:
        response = _call(name, args)
        assert not response.is_error
        assert "model_id=g" in response.content[0].text
        assert "RK4" in response.content[0].text and "Euler" in response.content[0].text
        assert "constant" in response.content[0].text
        assert "1.2" in response.content[0].text


def test_simulate_does_not_mutate_session_model(monkeypatch):
    """The session model's layout state and equations must be untouched."""
    _fresh_session(monkeypatch, 4005)
    _call("build_model", {
        "name": "GF",
        "model_id": "gf",
        "sim_specs": {"start": 0, "stop": 10, "dt": 0.25},
        "stocks": [{"name": "Population", "initial_value": "100"}],
        "auxs": [
            {"name": "rate", "equation": "0.05"},
            {
                "name": "seasonal",
                "equation": "GRAPH(TIME)",
                "graphical_function": {
                    "xscale": {"min": 0, "max": 10},
                    "ypts": [1.0, 1.2, 0.8, 1.0],
                },
            },
        ],
        "flows": [
            {
                "name": "growth",
                "equation": "Population * rate * seasonal",
                "to_stock": "Population",
            }
        ],
    })
    _, model = server_mod.get_model("gf")
    export_warnings_before = list(model.last_export_warnings)

    result = _call("simulate", {"model_id": "gf"})

    assert not result.is_error
    # GRAPH shim applied only to the simulation copy.
    assert model.auxs["seasonal"].equation == "GRAPH(TIME)"
    # to_xml() ran on a deep copy: no layout positions appeared on the
    # session model and export warnings did not change.
    assert model.stocks["Population"].x is None
    assert model.last_export_warnings == export_warnings_before


def test_simulate_saves_csv_with_time_column(monkeypatch, tmp_path):
    _build_growth_model(monkeypatch, 4006)
    csv_path = tmp_path / "results.csv"

    result = _call("simulate", {"model_id": "g", "save_results_csv": str(csv_path)})

    assert not result.is_error
    assert result.structured_content["csv_path"] == str(csv_path)
    header = csv_path.read_text().splitlines()[0]
    assert header.startswith("time,")
    assert "Population" in header


def test_simulate_include_selects_variables(monkeypatch):
    _build_growth_model(monkeypatch, 4007)

    result = _call("simulate", {"model_id": "g", "include": ["growth"]})

    names = [s["name"] for s in result.structured_content["series"]]
    assert names == ["growth"]


def test_rename_preserves_results_for_unicode_and_operator_names():
    model = StellaModel("Rename")
    model.sim_specs.start, model.sim_specs.stop, model.sim_specs.dt = 0, 1, 1
    model.add_stock("Tank", "0")
    model.add_aux("β", "7")
    model.add_aux("a", "5")
    model.add_aux("b", "3")
    model.add_flow("supply", "β + 1", to_stock="Tank")
    assert run_simulation(model)["series"][0]["summary"]["final"] == 8
    model.rename_variable("β", "a-b")
    assert run_simulation(model)["series"][0]["summary"]["final"] == 8


def test_duplicate_override_aliases_are_rejected():
    model = StellaModel("Alias")
    model.add_stock("Stored volume", "0")
    with pytest.raises(ValueError, match="duplicate override"):
        run_simulation(model, overrides={"Stored volume": 1, "STORED__volume": 2})


def test_stock_override_and_off_grid_endpoint_are_disclosed():
    model = StellaModel("Volume")
    model.sim_specs.start, model.sim_specs.stop, model.sim_specs.dt = 0, 1, 0.3
    model.add_stock("Stored water", "0")
    model.add_flow("supply", "2", to_stock="Stored water")
    result = run_simulation(model, overrides={"Stored_water": 3})
    points = result["series"][0]["points"]
    assert {p["value"] for p in points} == {3}
    assert points[-1]["t"] == 1.2 and result["sim_specs"]["stop"] == 1
    assert any("Stored water" in w and "constant" in w for w in result["warnings"])
    assert any("1.2" in w and "stop" in w for w in result["warnings"])
    model.sim_specs.dt = 0.1
    assert run_simulation(model, overrides={"supply": 3})["warnings"] == []


def test_only_simulation_skips_diagram_generation(monkeypatch):
    model = StellaModel("Layout")
    model.add_stock("Volume", "10")
    layout_calls = []
    for method in ("_auto_layout", "_recalculate_flow_points", "_snap_auto_geometry",
                   "_calculate_connector_angles"):
        monkeypatch.setattr(
            StellaModel, method, lambda self, **kwargs: layout_calls.append(self)
        )
    read_xmile = pysd.read_xmile

    def translate(path):
        assert "<views>" not in Path(path).read_text(encoding="utf-8")
        return read_xmile(path)

    monkeypatch.setattr(pysd, "read_xmile", translate)
    run_simulation(model)
    assert layout_calls == []
    assert "<views>" in model.to_xml()
    assert layout_calls == [model]


@pytest.mark.parametrize("failure", [None, "translate", "run"])
def test_compile_runner_cleans_generated_files(monkeypatch, tmp_path, failure):
    model = StellaModel("Cleanup")
    model.add_stock("Volume", "10")
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    read_xmile = pysd.read_xmile

    def translate(path):
        runner = read_xmile(path)
        assert Path(path).exists() and Path(path).with_suffix(".py").exists()
        if failure == "translate":
            raise RuntimeError("translate")
        return runner

    def exercise():
        with _compile_runner(model) as runner:
            runner.run(reload=True)
            if failure == "run":
                raise RuntimeError("run")

    monkeypatch.setattr(pysd, "read_xmile", translate)
    before = warnings.showwarning, list(warnings.filters)
    if failure:
        with pytest.raises(RuntimeError, match=failure):
            exercise()
    else:
        exercise()
    assert list(tmp_path.iterdir()) == []
    assert (warnings.showwarning, warnings.filters) == before


def test_series_summary_excludes_non_finite_values():
    """Summaries must not silently absorb NaN/inf (min/max are NaN-order-dependent)."""
    from stella_mcp.simulate import _series_summary

    summary, flagged = _series_summary([1.0, float("nan"), 5.0, float("inf"), 2.0])
    assert flagged is True
    assert summary == {"initial": 1.0, "final": 2.0, "min": 1.0, "max": 5.0}

    summary, flagged = _series_summary([float("nan"), float("nan")])
    assert flagged is True
    assert summary == {"initial": None, "final": None, "min": None, "max": None}

    summary, flagged = _series_summary([3.0, 4.0])
    assert flagged is False
    assert summary == {"initial": 3.0, "final": 4.0, "min": 3.0, "max": 4.0}


@pytest.mark.parametrize("name,equation", [("Flow Rate", "FLOW__RATE"), ("Straße", "STRASSE")])
def test_simulation_aliases_match_the_declared_spelling(name, equation):
    model = StellaModel()
    model.set_sim_specs(start=0, stop=1, dt=1)
    model.add_stock("Amount", 0)
    model.add_aux(name, 4)
    model.add_flow("Growth", equation, to_stock="Amount")
    assert run_simulation(model)["series"][0]["summary"]["final"] == 4
    assert model.flows["Growth"].equation == equation
