"""Numerical admission must precede allocating sweeps, running PySD, or publishing."""

import asyncio
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
from mcp.types import LATEST_PROTOCOL_VERSION

from stella_mcp import analysis, jobs, server, simulate
from stella_mcp.calibrate import calibrate
from stella_mcp.tool_schemas import build_tool_definitions
from stella_mcp.xmile import StellaModel

OUTPUT = {"variable": "Volume"}
OBSERVATIONS = {"time": [0, 1], "targets": {"Volume": [0, 1]}}
RATE = {"name": "rate", "min": 0, "max": 2}
OTHER = {"name": "other", "min": 0, "max": 2}
DE = "differential_evolution"


@pytest.fixture
def model() -> StellaModel:
    model = StellaModel("Tank")
    model.add_stock("Volume", "0")
    model.add_aux("rate", "1")
    model.add_aux("other", "1")
    model.add_flow("supply", "rate * other", to_stock="Volume")
    return model


class BackendStarted(BaseException):
    """Stop at the optional import: never actually run a boundary-size job."""


@pytest.fixture
def guarded(monkeypatch, model):
    def stop():
        raise BackendStarted

    monkeypatch.setattr(simulate, "_import_pysd", stop)
    return model


def _sweep(steps: int) -> dict:
    return {"name": "rate", "start": 1, "stop": 2, "steps": steps}


def _cases(count: int) -> list[dict]:
    return [{"name": f"case{i}", "overrides": {}} for i in range(count)]


def test_comparison_limit_excludes_baseline(guarded, tmp_path):
    with pytest.raises(BackendStarted):
        analysis.compare_scenarios(guarded, _cases(200))
    with pytest.raises(ValueError, match="200"):
        analysis.compare_scenarios(
            guarded, _cases(201), save_comparison_csv=str(tmp_path / "cases.csv")
        )
    assert not list(tmp_path.iterdir())


def test_sweep_bounds_exclude_baseline_and_count_all_parameters(guarded):
    with pytest.raises(BackendStarted):
        analysis.sensitivity_analysis(guarded, [_sweep(200)], OUTPUT)
    with pytest.raises(BackendStarted):
        analysis.sensitivity_analysis(
            guarded, [_sweep(1998), {"name": "other", "values": [0, 1]}], OUTPUT, max_runs=2000
        )
    with pytest.raises(ValueError, match="max_runs.*2000"):
        analysis.sensitivity_analysis(guarded, [_sweep(2)], OUTPUT, max_runs=2001)


@pytest.mark.parametrize(
    "parameters,options",
    [
        ([_sweep(201)], {}),
        ([_sweep(10**18)], {}),
        ([_sweep(1999), {"name": "other", "values": [1, 2]}], {"max_runs": 2000}),
        ([{"name": "rate", "values": [None] * 2001}], {"max_runs": 2000}),
    ],
)
def test_count_before_expanding_any_sweep(guarded, monkeypatch, tmp_path, parameters, options):
    def no_expansion(*args):
        pytest.fail("allocated an oversized sweep before checking its size")

    monkeypatch.setattr(analysis, "range", no_expansion, raising=False)
    with pytest.raises(ValueError, match="max_runs"):
        analysis.sensitivity_analysis(
            guarded, parameters, OUTPUT, save_sweep_csv=str(tmp_path / "sweep.csv"), **options
        )
    assert not list(tmp_path.iterdir())


def test_time_interval_limit_excludes_initial_point(guarded):
    guarded.set_sim_specs(start=0, stop=1_000_000, dt=1)
    with pytest.raises(BackendStarted):
        simulate.run_simulation(guarded)
    guarded.set_sim_specs(stop=1_000_001)
    with pytest.raises(ValueError, match="1000000"):
        simulate.run_simulation(guarded)


def test_tiny_step_cannot_stall_pysd_at_a_large_start(guarded):
    # The nominal grid is just four steps, but float(start + dt) == start.
    guarded.set_sim_specs(start=1e16, stop=1e16 + 4, dt=1)
    with pytest.raises(ValueError, match="dt"):
        simulate.run_simulation(guarded)


@pytest.mark.parametrize(
    "operation,options",
    [
        (simulate.run_simulation, {}),
        (analysis.compare_scenarios, {"scenarios": _cases(1)}),
        (analysis.sensitivity_analysis, {"parameters": [_sweep(2)], "output": OUTPUT}),
        (calibrate, {"observations": OBSERVATIONS, "parameters": [RATE]}),
    ],
)
def test_overflowing_grid_rejected_before_backend(guarded, monkeypatch, operation, options):
    def premature_work(*args, **kwargs):
        pytest.fail("expanded a sweep or staged an output before checking the time grid")

    monkeypatch.setattr(analysis, "range", premature_work, raising=False)
    monkeypatch.setattr(f"{operation.__module__}.staged_output", premature_work)
    guarded.set_sim_specs(dt=1e-320)
    with pytest.raises(ValueError, match="1000000"):
        operation(guarded, **options)


@pytest.mark.parametrize(
    "controls",
    [
        {"max_nfev": 10_000},
        {"method": DE, "maxiter": 1000, "popsize": 1},
        {"method": DE, "maxiter": 499, "popsize": 100},  # 500 * 100 * 2 = 100000
    ],
)
def test_optimizer_controls_at_limit(guarded, controls):
    pytest.importorskip("scipy")
    with pytest.raises(BackendStarted):
        calibrate(guarded, OBSERVATIONS, [RATE, OTHER], **controls)


@pytest.mark.parametrize(
    "controls,limit",
    [
        ({"max_nfev": 10_001}, "10000"),
        ({"method": DE, "maxiter": 1001}, "1000"),
        ({"method": DE, "popsize": 101}, "100"),
        ({"method": DE, "popsize": 100, "maxiter": 500}, "100000"),
    ],
)
def test_optimizer_limits_before_observation_io(guarded, tmp_path, controls, limit):
    source = {"csv_path": str(tmp_path / "missing.csv")}
    with pytest.raises(ValueError, match=limit):
        calibrate(
            guarded, source, [RATE, OTHER], save_fit_csv=str(tmp_path / "fit.csv"), **controls
        )
    assert not list(tmp_path.iterdir())


def test_de_one_evaluation_above_limit_precedes_parameter_expansion(guarded):
    # Only a list of references. 11 populations of 9091 candidates cost 100001.
    with pytest.raises(ValueError, match="100000"):
        calibrate(guarded, OBSERVATIONS, [RATE] * 9091, method=DE, popsize=1, maxiter=10)


def test_tool_schemas_advertise_work_limits():
    inputs = {tool.name: tool.input_schema["properties"] for tool in build_tool_definitions()}
    assert inputs["compare_scenarios"]["scenarios"]["maxItems"] == 200
    sweep = inputs["sensitivity_analysis"]
    assert sweep["max_runs"]["default"] == 200
    assert sweep["max_runs"]["maximum"] == 2000
    spec = sweep["parameters"]["items"]["properties"]
    assert spec["steps"]["maximum"] == spec["values"]["maxItems"] == 2000
    for control, limit in [("max_nfev", 10_000), ("maxiter", 1000), ("popsize", 100)]:
        assert inputs["calibrate"][control]["maximum"] == limit


@pytest.mark.parametrize(
    "operation,options,expire_at",
    [
        (simulate.run_simulation, {}, 1),  # translation
        (simulate.run_simulation, {}, 2),  # first run
        (analysis.compare_scenarios, {"scenarios": _cases(1)}, 3),
        (analysis.sensitivity_analysis, {"parameters": [_sweep(2)], "output": OUTPUT}, 3),
        (calibrate, {"observations": OBSERVATIONS, "parameters": [RATE]}, 3),
    ],
)
def test_expiry_during_warning_lock_wait_stops_next_unit(
    model, monkeypatch, operation, options, expire_at
):
    pysd = pytest.importorskip("pysd")
    read_xmile = pysd.read_xmile
    acquisitions = 0

    class Gate(nullcontext):
        def __enter__(self):
            nonlocal acquisitions
            acquisitions += 1

    def expired():
        return acquisitions >= expire_at

    def translate(path):
        assert not expired(), "late translation"
        runner = read_xmile(path)

        def run(**kwargs):
            if expired():
                pytest.fail("a cancelled simulation or fit evaluation ran")
            return runner.run(**kwargs)

        return SimpleNamespace(run=run)

    model.set_sim_specs(start=0, stop=2, dt=1)
    monkeypatch.setattr(simulate, "_WARNING_LOCK", Gate())
    monkeypatch.setattr(pysd, "read_xmile", translate)
    with pytest.raises(jobs.JobStopped):
        asyncio.run(jobs.compute(lambda: operation(model, **options), expired))


@pytest.mark.parametrize("protocol", ["legacy", LATEST_PROTOCOL_VERSION])
def test_tool_limit_errors_are_actionable_and_do_not_publish(guarded, protocol, tmp_path):
    async def exercise():
        server._clear_session_store()
        workspace = {}
        if protocol == LATEST_PROTOCOL_VERSION:
            created = await server.call_tool("create_workspace", {}, protocol_version=protocol)
            workspace = created.structured_content

        async def call(tool, **args):
            return await server.call_tool(tool, {**args, **workspace}, protocol_version=protocol)

        built = await call(
            "build_model",
            name="Tank",
            stocks=[{"name": "Volume", "initial_value": "0"}],
            auxs=[{"name": "rate", "equation": "1"}],
        )
        assert not built.is_error
        path = str(tmp_path / "denied.csv")
        requests = [
            ("compare_scenarios", {"scenarios": _cases(201), "save_comparison_csv": path}, "200"),
            (
                "sensitivity_analysis",
                {"parameters": [_sweep(201)], "output": OUTPUT, "save_sweep_csv": path},
                "200",
            ),
            (
                "calibrate",
                {
                    "parameters": [RATE],
                    "observations": OBSERVATIONS,
                    "max_nfev": 10_001,
                    "save_fit_csv": path,
                },
                "10000",
            ),
        ]
        for tool, args, limit in requests:
            response = await call(tool, **args)
            assert response.is_error
            error = response.structured_content["error"]
            assert error["code"] == "invalid_input"
            assert limit in error["message"] and error["message"] in response.content[0].text
        assert not (await call("set_sim_specs", dt=1e-10)).is_error
        simulation = await call("simulate", save_results_csv=path)
        assert simulation.is_error
        assert simulation.structured_content["error"]["code"] == "invalid_input"
        assert "1000000" in simulation.content[0].text
        assert not list(tmp_path.iterdir())

    asyncio.run(exercise())
