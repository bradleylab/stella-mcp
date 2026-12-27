"""Scientific caveats must follow the originating PySD run, not its neighbors."""

import warnings
from concurrent.futures import ThreadPoolExecutor

import pytest

pysd = pytest.importorskip("pysd")

from stella_mcp.analysis import compare_scenarios, sensitivity_analysis  # noqa: E402
from stella_mcp.calibrate import calibrate  # noqa: E402
from stella_mcp.simulate import run_simulation  # noqa: E402
from stella_mcp.xmile import StellaModel  # noqa: E402


def _tank() -> StellaModel:
    model = StellaModel("Tank")
    model.set_sim_specs(start=0, stop=4, dt=1)
    model.add_stock("Stored water", "2", non_negative=True)
    model.add_aux("rate", "1")
    model.add_flow("Drain", "rate", from_stock="Stored water")
    return model


def test_draining_stock_warns_without_adjusting_flows():
    model = _tank()
    result = run_simulation(model, include=["Stored water", "Drain"])
    water, drain = result["series"]
    assert [p["value"] for p in water["points"]] == [2, 1, 0, 0, 0]
    assert [p["value"] for p in drain["points"]] == [1, 1, 1, 1, 1]
    [warning] = [w for w in result["warnings"] if "outflow" in w]
    assert all(s in warning for s in ("Stored water", "Drain", "zero", "positive"))
    # The full frame matters even when neither flow nor intermediate times are shown.
    assert warning in run_simulation(model, max_points=2)["warnings"]
    model.update_stock("Stored water", non_negative=False)
    unconstrained = run_simulation(model)
    assert unconstrained["series"][0]["summary"]["final"] == -2
    assert not any("outflow" in w for w in unconstrained["warnings"])


def test_balanced_zero_stock_not_flagged_as_drain():
    model = _tank()
    model.update_stock("Stored water", initial_value="0")
    model.add_flow("Supply", "1", to_stock="Stored water")
    result = run_simulation(model)
    assert result["series"][0]["summary"]["max"] == 0
    assert not any("outflow" in w for w in result["warnings"])


def test_runtime_warning_is_scoped_per_run():
    model = _tank()
    # PySD evaluates this auxiliary at every time step, even if not requested.
    model.add_aux("Diagnostic", "SQRT(1 - rate * TIME / 4)")
    comparison = compare_scenarios(model, [
        {"name": "outside", "overrides": {"rate": 2}},
        {"name": "inside", "overrides": {"rate": 0.25}},
    ])
    outside, inside = comparison["scenarios"]
    assert sum("sqrt" in w for w in outside["warnings"]) == 1
    assert any("outflow" in w for w in outside["warnings"])
    assert not any("sqrt" in w for w in comparison["baseline"]["warnings"])
    assert not any("sqrt" in w or "outflow" in w for w in inside["warnings"])
    sweep = sensitivity_analysis(
        model, [{"name": "rate", "values": [2, 0.25]}], output={"variable": "Stored water"}
    )
    assert not any("sqrt" in w for w in sweep["warnings"])
    [warning] = [w for w in sweep["parameters"][0]["warnings"] if "sqrt" in w]
    assert "rate=2" in warning
    assert any("outflow" in w and "rate=2" in w for w in sweep["parameters"][0]["warnings"])


def test_translation_and_fit_warnings_are_deduplicated(monkeypatch):
    read_xmile = pysd.read_xmile

    def translate(path):
        for _ in range(2):
            warnings.warn("translation caveat", UserWarning, stacklevel=1)
        return read_xmile(path)

    monkeypatch.setattr(pysd, "read_xmile", translate)
    model = _tank()
    model.add_aux("Diagnostic", "SQRT(1 - TIME)")
    result = calibrate(
        model,
        {"time": [0, 1, 2], "targets": {"Stored water": [2, 1, 0]}},
        [{"name": "rate"}],
    )
    for call in (result, run_simulation(model)):
        for message in ("translation caveat", "sqrt", "outflow"):
            assert sum(message in w for w in call["warnings"]) == 1


def test_trial_warning_is_distinguished_from_best_fit():
    model = _tank()
    model.add_aux("Diagnostic", "SQRT(0.5 - rate)")
    result = calibrate(
        model,
        {"time": [0, 1], "targets": {"Stored water": [2, 1.75]}},
        [{"name": "rate", "initial": 1}],
    )
    assert result["parameters"][0]["fitted"] == pytest.approx(0.25)
    [warning] = [w for w in result["warnings"] if "sqrt" in w]
    assert "trial" in warning.lower()
    assert not any("sqrt" in w for w in result["backend"]["warnings"])


def test_unrelated_thread_warnings_are_not_attributed_to_pysd(monkeypatch):
    read_xmile = pysd.read_xmile

    def translate(path):
        with ThreadPoolExecutor(max_workers=1) as executor:
            executor.submit(warnings.warn, "unrelated worker").result()
        return read_xmile(path)

    monkeypatch.setattr(pysd, "read_xmile", translate)
    with pytest.warns(UserWarning, match="unrelated worker"):
        result = run_simulation(_tank())
    assert not any("unrelated worker" in w for w in result["warnings"])
