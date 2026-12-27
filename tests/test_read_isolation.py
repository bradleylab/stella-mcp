"""Observe the real model and edit target across both successful and refused reads."""

import asyncio
import copy

import pytest

from stella_mcp import server
from stella_mcp.xmile import StellaModel
from tests.test_csv_publication import WRITERS


@pytest.mark.parametrize("current", [True, False])
def test_every_read_is_nonselecting_and_preserves_geometry(monkeypatch, tmp_path, current):
    monkeypatch.setenv("STELLA_MCP_TEMPLATE_DIR", str(tmp_path))
    server._clear_session_store()
    model = StellaModel("Supply")
    model.set_sim_specs(start=0, stop=2, dt=1)
    model.add_stock("Volume", "0")
    model.add_aux("rate", "1")
    model.add_flow("inflow", "rate", to_stock="Volume")
    server._set_current_model(model, "a")
    server._set_current_model(StellaModel("B"), "b")
    if not current:
        server._delete_session_model("b")
    original = copy.deepcopy(vars(model))
    for tool, args in [
        ("inspect_model", {}), ("validate_model", {}), ("get_model_xml", {}),
        ("render_diagram", {}), ("save_model", {"filepath": str(tmp_path / "test")}),
        ("save_as_template", {"template_name": "mine"}),
        *((tool, args) for tool, _, _, args, _ in WRITERS),
    ]:
        result = asyncio.run(server.call_tool(tool, {"model_id": "a", **args}))
        if result.is_error:
            assert result.structured_content["error"]["code"] == "sim_dependency_missing", result
        assert vars(model) == original
        assert [entry.model_id for entry in server._list_session_models() if entry.current] == (
            ["b"] if current else []
        )
    asyncio.run(server.read_resource("stella://models/a"))
    assert vars(model) == original
    edit = asyncio.run(server.call_tool("add_aux", {"name": "other", "equation": "1"}))
    assert edit.is_error == (not current)
    assert "other" not in model.auxs
    server._clear_session_store()


def test_revocation_at_schema_validation_denies_publication(tmp_path, monkeypatch):
    workspace = server._workspace_store.create()
    args = {"workspace_id": workspace, "model_id": "m"}
    asyncio.run(server.call_tool("create_model", {**args, "name": "M"}))
    validate = server._validate_success_result

    def revoke(name, response):
        validate(name, response)
        server._workspace_store.revoke(workspace)

    monkeypatch.setattr(server, "_validate_success_result", revoke)
    path = tmp_path / "saved.stmx"
    result = asyncio.run(server.call_tool("save_model", {**args, "filepath": str(path)}))
    assert result.structured_content["error"]["code"] == "workspace_revoked"
    assert not list(tmp_path.iterdir())


def test_cancellation_before_commit_discards_stage(tmp_path, monkeypatch):
    server._clear_session_store()
    server._set_current_model(StellaModel("A"), "a")
    path = tmp_path / "cancelled.stmx"
    validate = server._validate_success_result

    async def exercise():
        loop = asyncio.get_running_loop()

        def cancel(name, response):
            validate(name, response)
            loop.call_soon_threadsafe(task.cancel)

        monkeypatch.setattr(server, "_validate_success_result", cancel)
        task = asyncio.create_task(server.call_tool("save_model", {"filepath": str(path)}))
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(exercise())
    assert not list(tmp_path.iterdir())
    server._clear_session_store()
