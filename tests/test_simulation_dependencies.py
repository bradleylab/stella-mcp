"""Core-only installs must give actionable errors without importing the sim extra."""

import asyncio
import sys

import pytest

from stella_mcp import server


@pytest.mark.parametrize("missing", ["numpy", "scipy", "pandas", "pysd"])
def test_calibrate_without_sim_dependency(monkeypatch, missing, tmp_path):
    server._clear_session_store()
    monkeypatch.setattr(server, "_get_session_key", lambda: 7005)
    model = {
        "model_id": "volume",
        "name": "Volume",
        "stocks": [{"name": "Storage", "initial_value": "0"}],
        "flows": [{"name": "supply", "equation": "1", "to_stock": "Storage"}],
    }
    assert not asyncio.run(server.call_tool("build_model", model)).is_error
    csv_path = tmp_path / "observations.csv"
    csv_path.write_text("time,Storage\n0,0\n1,1\n", encoding="utf-8")
    args = {
        "model_id": "volume",
        "observations": {"csv_path": str(csv_path)},
        "parameters": [{"name": "supply"}],
    }
    monkeypatch.setitem(sys.modules, missing, None)
    result = asyncio.run(server.call_tool("calibrate", args))
    assert result.is_error
    error = result.structured_content["error"]
    assert error["code"] == "sim_dependency_missing"
    assert "stella-mcp[sim]" in error["message"]
