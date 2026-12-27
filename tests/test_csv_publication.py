"""The direct APIs and MCP handlers must apply the same CSV write policy."""

import asyncio

import pytest

from stella_mcp import server
from stella_mcp.analysis import compare_scenarios, sensitivity_analysis
from stella_mcp.calibrate import calibrate
from stella_mcp.simulate import run_simulation
from stella_mcp.xmile import StellaModel

WRITERS = [
    ("simulate", run_simulation, "save_results_csv", {}, "time,"),
    (
        "compare_scenarios",
        compare_scenarios,
        "save_comparison_csv",
        {"scenarios": [{"name": "fast", "overrides": {"rate": 2}}]},
        "time,Volume__baseline,Volume__fast",
    ),
    (
        "sensitivity_analysis",
        sensitivity_analysis,
        "save_sweep_csv",
        {"parameters": [{"name": "rate", "values": [1, 2]}], "output": {"variable": "Volume"}},
        "parameter,value,final",
    ),
    (
        "calibrate",
        calibrate,
        "save_fit_csv",
        {
            "observations": {"time": [0, 1, 2], "targets": {"Volume": [0, 2, 4]}},
            "parameters": [{"name": "rate"}],
        },
        "time,target,observed,fitted",
    ),
]


@pytest.fixture
def model():
    model = StellaModel("Supply")
    model.sim_specs.start, model.sim_specs.stop, model.sim_specs.dt = 0, 2, 1
    model.add_stock("Volume", "0")
    model.add_aux("rate", "1")
    model.add_flow("inflow", "rate", to_stock="Volume")
    server._clear_session_store()
    server._set_current_model(model, "supply")
    yield model
    server._clear_session_store()


@pytest.mark.parametrize("tool,writer,key,args,header", WRITERS)
def test_refusal_precedes_simulation(model, tmp_path, monkeypatch, tool, writer, key, args, header):
    def unexpected_run(*args, **kwargs):
        pytest.fail("compiled the model before refusing an unsafe output")

    monkeypatch.setattr(f"{writer.__module__}._compile_runner", unexpected_run)
    path = tmp_path / "existing.csv"
    path.write_text("keep", encoding="utf-8")
    for flags in ({}, {"overwrite": False}, {"overwrite": 1}, {"overwrite": "true"}):
        request = {**args, key: str(path), **flags}
        with pytest.raises(ValueError) as exc:
            writer(model, **request)
        refused = asyncio.run(server.call_tool(tool, request))
        assert refused.is_error and "outputs" not in refused.structured_content
        message = str(path) if flags.get("overwrite", False) is False else "overwrite"
        assert message in str(exc.value)
        assert message in refused.content[0].text
        assert path.read_text(encoding="utf-8") == "keep"
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("tool,writer,key,args,header", WRITERS)
def test_csv_publication(model, tmp_path, monkeypatch, tool, writer, key, args, header):
    pytest.importorskip("pysd")
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "result.csv"
    absent = asyncio.run(server.call_tool(tool, {**args, "overwrite": True}))
    assert not absent.is_error and absent.structured_content["csv_path"] is None
    assert "outputs" not in absent.structured_content and not list(tmp_path.iterdir())

    request = {**args, key: path.name}
    direct = writer(model, **request)
    assert direct["csv_path"] == str(path)
    expected = path.read_bytes()
    assert expected.decode().startswith(header)
    path.write_text("keep", encoding="utf-8")
    writer(model, **request, overwrite=True)
    assert path.read_bytes() == expected

    path.unlink()
    for flags, action in [({}, "created"), ({"overwrite": True}, "replaced")]:
        if action == "replaced":
            path.write_text("keep", encoding="utf-8")
        result = asyncio.run(server.call_tool(tool, {**request, **flags}))
        assert not result.is_error
        assert result.structured_content["outputs"] == [{"path": str(path), "action": action}]
        assert result.structured_content["csv_path"] == str(path)
        assert str(path) in result.content[0].text
        assert path.read_bytes() == expected
        assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("tool,key,args", [(t, k, a) for t, _, k, a, _ in WRITERS])
def test_invalid_csv_result_preserves_destination(model, tmp_path, monkeypatch, tool, key, args):
    pytest.importorskip("pysd")
    path = tmp_path / "existing.csv"
    path.write_text("keep", encoding="utf-8")

    def reject_result(name, result):
        assert name == tool and result.structured_content["csv_path"] == str(path)
        assert path.read_text(encoding="utf-8") == "keep"
        raise ValueError("invalid CSV result")

    monkeypatch.setattr(server, "_validate_success_result", reject_result)
    response = asyncio.run(server.call_tool(tool, {**args, key: str(path), "overwrite": True}))
    assert response.is_error and "invalid CSV result" in response.content[0].text
    assert "outputs" not in response.structured_content
    assert path.read_text(encoding="utf-8") == "keep"
    assert list(tmp_path.iterdir()) == [path]


def test_baseline_is_valid_scenario_name_without_csv(model):
    pytest.importorskip("pysd")
    result = compare_scenarios(model, scenarios=[{"name": "baseline", "overrides": {"rate": 2}}])
    assert result["scenarios"][0]["name"] == "baseline"
    assert result["csv_path"] is None


@pytest.mark.parametrize("alias", ["same", "hardlink", "symlink"])
def test_observations_cannot_be_fit_destination(model, tmp_path, alias):
    source = tmp_path / "observations.csv"
    original = "time,Volume\n0,0\n1,2\n2,4\n"
    source.write_text(original, encoding="utf-8")
    target = tmp_path / "fit.csv"
    if alias == "hardlink":
        target.hardlink_to(source)
    elif alias == "symlink":
        try:
            target.symlink_to(source)
        except OSError as exc:
            pytest.skip(f"cannot create symlink: {exc}")
    else:
        target = source
    request = {
        "observations": {"csv_path": str(source)},
        "parameters": [{"name": "rate"}],
        "save_fit_csv": str(target),
        "overwrite": True,
    }
    with pytest.raises(ValueError) as exc:
        calibrate(model, **request)
    assert str(target) in str(exc.value)
    refused = asyncio.run(server.call_tool("calibrate", request))
    assert refused.is_error and str(target) in refused.content[0].text
    assert source.samefile(target)
    assert source.read_text(encoding="utf-8") == original


@pytest.mark.parametrize("tool,key,args", [
    ("save_model", "filepath", {}),
    ("render_diagram", "filepath", {}),
    ("save_as_template", "template_name", {}),
    *((tool, key, args) for tool, _, key, args, _ in WRITERS),
])
def test_workspaces_compete_for_same_destination(model, tmp_path, monkeypatch, tool, key, args):
    import threading

    if key.startswith("save_"):
        pytest.importorskip("pysd")
    monkeypatch.setenv("STELLA_MCP_TEMPLATE_DIR", str(tmp_path))
    dest = {"save_model": "test.stmx", "render_diagram": "test.svg"}.get(tool, "test.csv")
    target = "mine" if key == "template_name" else str(tmp_path / dest)
    registry = server._workspace_store
    ready = threading.Barrier(2, timeout=20)
    validate = server._validate_success_result

    def both_staged(name, result):
        validate(name, result)
        ready.wait()

    monkeypatch.setattr(server, "_validate_success_result", both_staged)

    async def exercise():
        requests = []
        for _ in range(2):
            wid = registry.create()
            registry.set_current(wid, model, "supply")
            requests.append(server.call_tool(tool, dict(args, workspace_id=wid, **{key: target})))
        return await asyncio.gather(*requests)

    winner, refused = sorted(asyncio.run(exercise()), key=lambda result: result.is_error)
    assert not winner.is_error and refused.is_error
    assert "outputs" not in refused.structured_content
    assert refused.structured_content["error"]["code"] == "invalid_input"
    assert "choose a new path" in refused.content[0].text
    for item in winner.structured_content["outputs"]:
        assert (tmp_path / item["path"]).is_file()
    assert all(item["action"] == "created" for item in winner.structured_content["outputs"])
