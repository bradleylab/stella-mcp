"""Tests for parameter calibration (pysd-backed).

The whole module is skipped when pysd is not installed, matching
test_simulate.py / test_analysis.py; the sim stack (numpy/scipy/pandas) arrives
with pysd.
"""

import asyncio
import math

import pytest

pysd = pytest.importorskip("pysd")

import numpy as np  # noqa: E402

from stella_mcp import server as server_mod  # noqa: E402
from stella_mcp.calibrate import (  # noqa: E402
    _check_obs_window,
    _interp_onto,
    _load_observations,
    _make_residual_fn,
    _residual_vector,
    _resolve_weights,
    _target_fit_metrics,
    calibrate,
)
from stella_mcp.simulate import _resolve_key, constant_parameter_value  # noqa: E402
from stella_mcp.xmile import StellaModel  # noqa: E402


def _accumulator_model() -> StellaModel:
    """Linear integrator: Accumulator(stop) = rate * stop, so the final value is
    exactly linear in `rate` (slope == stop). Ideal for truth recovery."""
    model = StellaModel("Accumulator")
    model.sim_specs.start, model.sim_specs.stop, model.sim_specs.dt = 0.0, 10.0, 1.0
    model.add_stock("Accumulator", "0", units="widgets")
    model.add_aux("rate", "1")
    model.add_flow("inflow", "rate", to_stock="Accumulator")
    return model


# --- eligibility primitive (BLOCKER fix) -------------------------------------

def test_constant_parameter_value_classifies_variables():
    model = _accumulator_model()
    # constant aux -> its value
    assert constant_parameter_value(model, _resolve_key(model, "rate")) == 1.0
    # stock -> None (pinning a stock would flatten it; not calibratable)
    assert constant_parameter_value(model, _resolve_key(model, "Accumulator")) is None
    # non-constant flow equation ("rate" references an aux) -> None
    assert constant_parameter_value(model, _resolve_key(model, "inflow")) is None
    # a genuinely non-constant aux -> None
    model.add_aux("derived", "rate * 2")
    assert constant_parameter_value(model, _resolve_key(model, "derived")) is None
    # unknown key
    assert constant_parameter_value(model, None) is None


# --- observation loading -----------------------------------------------------

def test_inline_and_csv_observations_match(tmp_path):
    model = _accumulator_model()
    inline = _load_observations(
        {"time": [0, 1, 2], "targets": {"Accumulator": [0.0, 1.0, 2.0]}}, model
    )
    csv_path = tmp_path / "obs.csv"
    csv_path.write_text("time,Accumulator\n0,0.0\n1,1.0\n2,2.0\n", encoding="utf-8")
    from_csv = _load_observations({"csv_path": str(csv_path)}, model)

    assert np.array_equal(inline["times"], from_csv["times"])
    assert [d for _, d, _ in inline["targets"]] == [d for _, d, _ in from_csv["targets"]]
    assert np.array_equal(inline["targets"][0][2], from_csv["targets"][0][2])


def test_duplicate_weight_aliases_are_rejected():
    model = StellaModel("Alias")
    model.add_stock("Stored volume", "0")
    with pytest.raises(ValueError, match="duplicate weight"):
        _resolve_weights(model, {"Stored volume": 1, "Stored_volume": 2}, ["Stored volume"])


@pytest.mark.parametrize("source", ["inline", "csv", "csv_duplicate_header"])
def test_duplicate_observation_target_rejected(source, tmp_path):
    model = StellaModel("Alias")
    model.add_stock("Stored volume", "0")
    if source == "inline":
        obs = {"time": [0, 1], "targets": {"Stored volume": [0, 1], "Stored_volume": [0, 2]}}
    else:
        csv_path = tmp_path / "obs.csv"
        alias = "Stored_volume" if source == "csv" else "Stored volume"
        csv_path.write_text(f"time,Stored volume,{alias}\n0,0,0\n1,1,2\n", encoding="utf-8")
        obs = {"csv_path": str(csv_path)}
    with pytest.raises(ValueError, match="duplicate.*target.*Stored"):
        _load_observations(obs, model)


def test_observation_target_typo_raises_naming_valid():
    with pytest.raises(ValueError, match="matches no model variable"):
        _load_observations(
            {"time": [0, 1], "targets": {"Acumulator": [0.0, 1.0]}}, _accumulator_model()
        )


def test_observation_validation_guards():
    model = _accumulator_model()
    with pytest.raises(ValueError, match="strictly increasing"):
        _load_observations({"time": [0, 1, 1], "targets": {"Accumulator": [0, 1, 2]}}, model)
    with pytest.raises(ValueError, match="time points"):
        _load_observations({"time": [0, 1, 2], "targets": {"Accumulator": [0, 1]}}, model)
    with pytest.raises(ValueError, match="finite"):
        _load_observations(
            {"time": [0, 1, 2], "targets": {"Accumulator": [0, float("nan"), 2]}}, model
        )
    with pytest.raises(ValueError, match="at least 2"):
        _load_observations({"time": [0], "targets": {"Accumulator": [0]}}, model)


# --- window + interpolation --------------------------------------------------

def test_window_boundary_and_extrapolation_guard():
    times = np.asarray([0.0, 5.0, 10.0])
    # exactly at the window edges -> ok (no extrapolation), returns a list
    assert _check_obs_window(times, 0.0, 10.0, 1.0) == []
    # just past final_time -> raises (numpy.interp would silently clamp)
    with pytest.raises(ValueError, match="extrapolate"):
        _check_obs_window(np.asarray([0.0, 10.0001]), 0.0, 10.0, 1.0)
    with pytest.raises(ValueError, match="extrapolate"):
        _check_obs_window(np.asarray([-0.5, 5.0]), 0.0, 10.0, 1.0)


def test_calibration_warns_about_off_grid_final_time():
    model = _accumulator_model()
    model.sim_specs.dt = 3
    result = calibrate(model, _obs_for_rate(2, times=(0, 5, 10)), [{"name": "rate"}])
    assert any("10" in w and "12" in w for w in result["warnings"])
    assert result["parameters"][0]["fitted"] == pytest.approx(2)


def test_window_warns_when_obs_denser_than_dt():
    warnings = _check_obs_window(np.asarray([0.0, 0.1, 0.2]), 0.0, 10.0, 1.0)
    assert any("denser" in w for w in warnings)


def test_interp_onto_exact_grid_and_midpoint():
    sim_times = np.asarray([0.0, 1.0, 2.0])
    sim_values = np.asarray([10.0, 20.0, 30.0])
    # exact grid reproduces values
    assert np.array_equal(_interp_onto(sim_times, sim_values, sim_times), sim_values)
    # midpoint linearly interpolated
    assert _interp_onto(sim_times, sim_values, np.asarray([0.5])).tolist() == [15.0]


# --- residual builder + penalty ----------------------------------------------

class _StubRunner:
    """Minimal pysd-runner stand-in: returns a finite frame unless x[0] < 0,
    in which case it injects NaN (an infeasible trial)."""

    def __init__(self, times):
        self._times = times

    def run(self, params):
        import pandas as pd

        x0 = next(iter(params.values()))
        col = np.full(len(self._times), float("nan")) if x0 < 0 else np.asarray(self._times, dtype=float)
        return pd.DataFrame({"X": col}, index=self._times)


def test_residual_vector_weights_and_missing_column():
    import pandas as pd

    times = np.asarray([0.0, 1.0, 2.0])
    frame = pd.DataFrame({"X": [0.0, 1.0, 2.0]}, index=times)
    obs = np.asarray([0.0, 0.5, 1.0])
    res = _residual_vector(frame, times, [("X", 2.0, obs)])
    # weight 2 * (sim - obs) = 2 * (0, 0.5, 1.0)
    assert np.allclose(res, [0.0, 1.0, 2.0])
    # missing target column -> None (caller penalizes)
    assert _residual_vector(frame, times, [("Y", 1.0, obs)]) is None


def test_penalty_is_distance_aware_not_flat():
    times = [0.0, 1.0, 2.0]
    obs = np.asarray([0.0, 1.0, 2.0])
    targets = [("X", 1.0, obs)]
    fn, state = _make_residual_fn(_StubRunner(times), ["X"], np.asarray(times), targets, 3)

    feasible = fn(np.asarray([1.0]))  # finite run -> sets last_feasible
    assert np.all(np.isfinite(feasible))
    assert state["last_feasible"] is not None

    near = fn(np.asarray([-1.0]))  # infeasible, distance 2 from last feasible
    far = fn(np.asarray([-5.0]))   # infeasible, larger distance
    assert np.all(np.isfinite(near)) and np.all(np.isfinite(far))
    assert float(np.linalg.norm(far)) > float(np.linalg.norm(near))  # grows with distance
    assert state["penalty_count"] == 2


# === calibrate core ==========================================================

def _obs_for_rate(truth: float, times=(0, 2, 4, 6, 8, 10)) -> dict:
    """Analytic observed Accumulator series: Euler integral of a constant rate
    gives Accumulator(t) = rate * t exactly at dt=1."""
    return {"time": list(times), "targets": {"Accumulator": [truth * t for t in times]}}


def test_recovers_truth_least_squares():
    result = calibrate(
        _accumulator_model(), _obs_for_rate(3.0), [{"name": "rate", "initial": 1.0}]
    )
    assert result["optimizer"]["converged"]
    assert result["optimizer"]["method"] == "least_squares"
    assert result["optimizer"]["status"] > 0
    assert result["optimizer"]["message"]
    assert result["optimizer"]["n_function_evals"] > 0
    assert result["optimizer"]["config"] == {
        "max_nfev": 1000,
        "maxiter": None,
        "popsize": None,
        "seed": None,
    }
    fitted = result["parameters"][0]["fitted"]
    assert math.isclose(fitted, 3.0, rel_tol=1e-4)
    assert result["objective"]["metric"] == "weighted_sse"
    assert result["objective"]["final"] < 1e-6  # near-perfect fit
    assert "rmse" not in result["objective"]
    assert result["target_metrics"][0]["units"] == "widgets"
    assert result["parameters"][0]["std_error"] is not None  # well-posed


def test_recovers_truth_differential_evolution():
    result = calibrate(
        _accumulator_model(),
        _obs_for_rate(3.0),
        [{"name": "rate", "min": 0.0, "max": 10.0}],
        method="differential_evolution",
        seed=0,
    )
    assert math.isclose(result["parameters"][0]["fitted"], 3.0, rel_tol=1e-3)
    assert result["parameters"][0]["std_error"] is None  # DE has no Jacobian
    assert result["optimizer"]["config"] == {
        "max_nfev": None,
        "maxiter": 100,
        "popsize": 15,
        "seed": 0,
    }


def test_weighted_objective_and_native_target_rmse_are_distinct():
    observations = {
        "time": [0, 2, 4, 6, 8, 10],
        "targets": {"Accumulator": [0.0, 6.2, 11.8, 18.3, 23.7, 30.2]},
    }
    unweighted = calibrate(
        _accumulator_model(),
        observations,
        [{"name": "rate", "initial": 1.0}],
        max_nfev=1,
    )
    weighted = calibrate(
        _accumulator_model(),
        observations,
        [{"name": "rate", "initial": 1.0}],
        weights={"Accumulator": 3.0},
        max_nfev=1,
    )

    assert math.isclose(
        unweighted["target_metrics"][0]["rmse"],
        unweighted["objective"]["weighted_rmse"],
    )
    assert math.isclose(
        weighted["target_metrics"][0]["rmse"],
        unweighted["target_metrics"][0]["rmse"],
    )
    assert math.isclose(
        weighted["objective"]["weighted_rmse"],
        3.0 * weighted["target_metrics"][0]["rmse"],
    )
    assert math.isclose(
        weighted["objective"]["initial"],
        9.0 * unweighted["objective"]["initial"],
    )


def test_target_metrics_keep_each_targets_exact_units():
    model = _two_param_model()
    times = [0, 2, 4, 6, 8, 10]
    observations = {
        "time": times,
        "targets": {
            "Acc1": [2.0 * t for t in times],
            "Acc2": [5.0 * t for t in times],
        },
    }

    result = calibrate(
        model,
        observations,
        [{"name": "rate1", "initial": 1.0}, {"name": "rate2", "initial": 1.0}],
    )

    metrics = {metric["name"]: metric for metric in result["target_metrics"]}
    assert metrics["Acc1"]["units"] == "kg"
    assert metrics["Acc2"]["units"] == "meters"
    assert all(metric["n"] == len(times) for metric in metrics.values())
    assert "rmse" not in result["objective"]


def test_target_metrics_reject_non_finite_final_output():
    import pandas as pd

    model = _accumulator_model()
    obs = _load_observations(_obs_for_rate(1.0, times=(0, 1, 2)), model)
    fit_results = pd.DataFrame(
        {"Accumulator": [0.0, float("nan"), 2.0]}, index=[0.0, 1.0, 2.0]
    )

    with pytest.raises(ValueError, match="non-finite"):
        _target_fit_metrics(fit_results, obs, model)


def test_stock_parameter_rejected():
    with pytest.raises(ValueError, match="not calibratable"):
        calibrate(
            _accumulator_model(),
            {"time": [0, 1], "targets": {"Accumulator": [0, 1]}},
            [{"name": "Accumulator"}],  # a stock
        )


def test_infeasible_initial_guess_raises_not_false_converge():
    model = StellaModel("Div")
    model.sim_specs.start, model.sim_specs.stop, model.sim_specs.dt = 0.0, 5.0, 1.0
    model.add_stock("X", "1")
    model.add_aux("denom", "0")  # zero -> 1/denom is non-finite
    model.add_flow("inflow", "1 / denom", to_stock="X")
    with pytest.raises(ValueError, match="non-finite"):
        calibrate(model, {"time": [0, 1, 2], "targets": {"X": [1, 1, 1]}},
                  [{"name": "denom", "initial": 0.0}])


def _two_param_model() -> StellaModel:
    model = StellaModel("Two")
    model.sim_specs.start, model.sim_specs.stop, model.sim_specs.dt = 0.0, 10.0, 1.0
    model.add_stock("Acc1", "0", units="kg")
    model.add_stock("Acc2", "0", units="meters")
    model.add_aux("rate1", "1")
    model.add_aux("rate2", "1")
    model.add_flow("in1", "rate1", to_stock="Acc1")
    model.add_flow("in2", "rate2", to_stock="Acc2")
    return model


def test_multi_target_recovery_with_weights():
    times = [0, 2, 4, 6, 8, 10]
    obs = {"time": times, "targets": {
        "Acc1": [2.0 * t for t in times],
        "Acc2": [5.0 * t for t in times],
    }}
    result = calibrate(
        _two_param_model(), obs,
        [{"name": "rate1", "initial": 1.0}, {"name": "rate2", "initial": 1.0}],
        weights={"Acc1": 1.0, "Acc2": 1.0},
    )
    fitted = {p["name"]: p["fitted"] for p in result["parameters"]}
    assert math.isclose(fitted["rate1"], 2.0, rel_tol=1e-3)
    assert math.isclose(fitted["rate2"], 5.0, rel_tol=1e-3)


def test_multi_scale_targets_warn_without_weights():
    times = [0, 2, 4, 6, 8, 10]
    obs = {"time": times, "targets": {
        "Acc1": [1.0 * t for t in times],       # ~10
        "Acc2": [1000.0 * t for t in times],    # ~10000
    }}
    result = calibrate(
        _two_param_model(), obs,
        [{"name": "rate1", "initial": 1.0}, {"name": "rate2", "initial": 1.0}],
    )
    assert any("order of magnitude" in w for w in result["warnings"])


def test_parameter_pinned_at_bound():
    # truth rate is 3 but max is 2 -> fit pinned at the bound
    result = calibrate(
        _accumulator_model(), _obs_for_rate(3.0),
        [{"name": "rate", "initial": 1.0, "min": 0.0, "max": 2.0}],
    )
    param = result["parameters"][0]
    assert param["at_bound"] is True
    assert math.isclose(param["fitted"], 2.0, rel_tol=1e-3)
    assert param["std_error"] is None  # active bound removes a DOF
    assert any("bound" in w for w in result["warnings"])


def test_max_nfev_exhaustion_reports_not_converged():
    result = calibrate(
        _accumulator_model(), _obs_for_rate(3.0),
        [{"name": "rate", "initial": 1.0}], max_nfev=1,
    )
    assert result["optimizer"]["converged"] is False  # did not raise


def test_de_honors_maxiter_budget():
    result = calibrate(
        _accumulator_model(), _obs_for_rate(3.0),
        [{"name": "rate", "min": 0.0, "max": 10.0}],
        method="differential_evolution", maxiter=2, popsize=5, seed=0,
    )
    assert result["optimizer"]["n_function_evals"] > 0
    assert result["optimizer"]["config"] == {
        "max_nfev": None,
        "maxiter": 2,
        "popsize": 5,
        "seed": 0,
    }
    assert isinstance(result["optimizer"]["status"], bool)
    assert result["optimizer"]["message"]


@pytest.mark.parametrize(
    ("control", "value"),
    [
        ("max_nfev", 0),
        ("max_nfev", -1),
        ("max_nfev", True),
        ("max_nfev", "1"),
        ("max_nfev", []),
        ("max_nfev", None),
        ("maxiter", 0),
        ("maxiter", False),
        ("maxiter", "1"),
        ("popsize", 0),
        ("popsize", True),
        ("popsize", 2.5),
        ("seed", None),
        ("seed", True),
        ("seed", 1.5),
        ("seed", "0"),
        ("seed", []),
    ],
)
def test_optimizer_controls_are_validated_before_execution(control, value):
    kwargs = {control: value}

    with pytest.raises(ValueError, match=control):
        calibrate(
            _accumulator_model(),
            _obs_for_rate(3.0),
            [{"name": "rate", "initial": 1.0}],
            **kwargs,
        )


def test_bound_and_method_guards():
    model = _accumulator_model()
    obs = _obs_for_rate(3.0)
    with pytest.raises(ValueError, match="requires finite"):
        calibrate(model, obs, [{"name": "rate", "min": 0.0}], method="differential_evolution")
    with pytest.raises(ValueError, match="min must be < max"):
        calibrate(model, obs, [{"name": "rate", "min": 5.0, "max": 5.0}])
    with pytest.raises(ValueError, match="outside"):
        calibrate(model, obs, [{"name": "rate", "initial": 10.0, "min": 0.0, "max": 5.0}])
    with pytest.raises(ValueError, match="method"):
        calibrate(model, obs, [{"name": "rate"}], method="bogus")
    with pytest.raises(ValueError, match="objective"):
        calibrate(model, obs, [{"name": "rate"}], objective="mae")
    with pytest.raises(ValueError, match="seed"):
        calibrate(model, obs, [{"name": "rate"}], seed=None)
    with pytest.raises(ValueError, match="at least one parameter"):
        calibrate(model, obs, [])
    with pytest.raises(ValueError, match="duplicate parameter"):
        calibrate(model, obs, [{"name": "rate"}, {"name": "rate"}])


def test_duplicate_parameter_alias_rejected():
    """Display and underscore forms of one variable alias the same PySD param;
    listing both would silently collapse to one optimizer dimension."""
    model = StellaModel("Alias")
    model.sim_specs.start, model.sim_specs.stop, model.sim_specs.dt = 0.0, 10.0, 1.0
    model.add_stock("Accumulator", "0")
    model.add_aux("growth rate", "1")
    model.add_flow("inflow", "growth rate", to_stock="Accumulator")
    obs = {"time": [0, 2, 4], "targets": {"Accumulator": [0, 2, 4]}}
    with pytest.raises(ValueError, match="duplicate parameter"):
        calibrate(model, obs, [{"name": "growth rate"}, {"name": "growth_rate"}])


def test_std_error_positive_on_imperfect_fit():
    # observed ~ 3*t with small offsets -> nonzero residual -> positive finite SE
    times = [0, 2, 4, 6, 8, 10]
    noisy = [0.0, 6.2, 11.8, 18.3, 23.7, 30.2]
    result = calibrate(
        _accumulator_model(), {"time": times, "targets": {"Accumulator": noisy}},
        [{"name": "rate", "initial": 1.0}],
    )
    se = result["parameters"][0]["std_error"]
    assert se is not None and math.isfinite(se) and se > 0
    assert result["objective"]["final"] > 0  # imperfect fit, nonzero SSE


def test_optimal_initial_guess_still_reports_converged():
    # initial == truth: the optimizer terminates fast but this is a GOOD fit,
    # not a false convergence (regression for the removed heuristic).
    result = calibrate(
        _accumulator_model(), _obs_for_rate(3.0), [{"name": "rate", "initial": 3.0}]
    )
    assert result["optimizer"]["converged"]
    assert math.isclose(result["parameters"][0]["fitted"], 3.0, rel_tol=1e-4)


def test_malformed_observation_values_raise_value_error():
    model = _accumulator_model()
    with pytest.raises(ValueError, match="array of numbers"):
        calibrate(model, {"time": 5, "targets": {"Accumulator": [0, 1]}},
                  [{"name": "rate"}])
    with pytest.raises(ValueError, match="array of numbers"):
        calibrate(model, {"time": [0, 1], "targets": {"Accumulator": 7}},
                  [{"name": "rate"}])
    with pytest.raises(ValueError, match="finite"):
        calibrate(model, {"time": [0, 1], "targets": {"Accumulator": [0, [1]]}},
                  [{"name": "rate"}])


# --- tool wiring -------------------------------------------------------------

def _build_accumulator_tool(model_id: str) -> None:
    server_mod._clear_session_store()
    asyncio.run(server_mod.call_tool("build_model", {
        "name": "Accumulator", "model_id": model_id,
        "sim_specs": {"start": 0, "stop": 10, "dt": 1.0},
        "stocks": [{"name": "Accumulator", "initial_value": "0"}],
        "auxs": [{"name": "rate", "equation": "1"}],
        "flows": [{"name": "inflow", "equation": "rate", "to_stock": "Accumulator"}],
    }))


def test_calibrate_tool(monkeypatch):
    monkeypatch.setattr(server_mod, "_get_session_key", lambda: 7003)
    _build_accumulator_tool("cal")
    times = [0, 2, 4, 6, 8, 10]
    result = asyncio.run(server_mod.call_tool("calibrate", {
        "model_id": "cal",
        "observations": {"time": times, "targets": {"Accumulator": [3.0 * t for t in times]}},
        "parameters": [{"name": "rate", "initial": 1.0}],
    }))
    assert not result.is_error
    sc = result.structured_content
    assert sc["model_id"] == "cal"
    assert sc["backend"]["actual_integration_method"] == "Euler"
    assert sc["optimizer"]["converged"]
    assert sc["objective"]["metric"] == "weighted_sse"
    assert "weighted RMSE" in result.content[0].text
    assert math.isclose(sc["parameters"][0]["fitted"], 3.0, rel_tol=1e-3)


def test_calibrate_tool_nonconvergence_is_a_result_with_a_reason(monkeypatch):
    monkeypatch.setattr(server_mod, "_get_session_key", lambda: 7005)
    _build_accumulator_tool("limited")
    result = asyncio.run(server_mod.call_tool("calibrate", {
        "model_id": "limited", "observations": _obs_for_rate(3),
        "parameters": [{"name": "rate", "initial": 1.0}], "max_nfev": 1,
    }))
    assert not result.is_error
    optimizer = result.structured_content["optimizer"]
    assert optimizer["converged"] is False
    text = result.content[0].text
    assert "model_id=limited" in text and "did not converge" in text.lower()
    assert optimizer["message"] in text and "max_nfev" in text


def test_calibrate_tool_malformed_args_is_clean_error(monkeypatch):
    monkeypatch.setattr(server_mod, "_get_session_key", lambda: 7004)
    _build_accumulator_tool("cal2")
    # No parameters -> a clean ValueError (invalid_input), not an internal_error.
    result = asyncio.run(server_mod.call_tool("calibrate", {"model_id": "cal2"}))
    assert result.is_error
    assert "parameter" in result.content[0].text.lower()
