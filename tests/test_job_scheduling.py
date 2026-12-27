"""Synchronization at real request, worker and file boundaries."""

import asyncio
import threading

import pytest

from stella_mcp import server
from stella_mcp.session_store import WorkspaceStore
from stella_mcp.xmile import StellaModel


@pytest.fixture
def store(monkeypatch):
    clock = [10]
    store = WorkspaceStore(clock=lambda: clock[0])
    monkeypatch.setattr(server, "_workspace_store", store)
    return store, clock


def workspace(store, ttl=None):
    key = store.create(ttl_seconds=ttl)
    model = StellaModel("Tank")
    model.add_stock("Water", "100")
    store.set_current(key, model, "tank")
    return {"workspace_id": key}


@pytest.mark.parametrize("tool", ["render_diagram", "calibrate"])
def test_busy_workspace_allows_other_clients_but_orders_its_own_requests(store, monkeypatch, tool):
    registry, clock = store
    a, b = workspace(registry), workspace(registry)
    old = workspace(registry, 1)
    clock[0] += 2

    async def exercise():
        loop = asyncio.get_running_loop()
        entered, finish = asyncio.Event(), threading.Event()
        original = server._TOOL_HANDLERS["render_diagram"]

        def hold(args):
            loop.call_soon_threadsafe(entered.set)
            assert finish.wait(3), "request loop blocked"
            return original({})

        monkeypatch.setitem(server._TOOL_HANDLERS, tool, hold)
        monkeypatch.setitem(server._OUTPUT_SCHEMAS, tool, server._OUTPUT_SCHEMAS["render_diagram"])
        args = (
            {}
            if tool == "render_diagram"
            else {"parameters": [{"name": "x"}], "observations": {"csv_path": "not-read.csv"}}
        )
        busy = asyncio.create_task(server.call_tool(tool, a | args))
        try:
            await asyncio.wait_for(entered.wait(), 5)
            later = asyncio.create_task(server.call_tool("list_models", a))
            other = await asyncio.wait_for(server.call_tool("list_models", b), 1)
            assert not other.is_error and not later.done() and not busy.done()
            assert old["workspace_id"] not in registry._workspaces
        finally:
            finish.set()
        assert not (await busy).is_error
        assert not (await later).is_error

    asyncio.run(exercise())


@pytest.mark.parametrize("phase", ["queued", "running", "staged", "committing"])
@pytest.mark.parametrize("stop", ["cancel", "expired", "revoked"])
def test_publication_boundary(store, monkeypatch, tmp_path, phase, stop):
    from stella_mcp.publication import Output

    registry, clock = store
    a = workspace(registry, 1 if stop == "expired" else None)
    path = tmp_path / "out.stmx"
    lock = registry.lock_for(a["workspace_id"])

    async def exercise():
        loop = asyncio.get_running_loop()
        entered, finish = asyncio.Event(), threading.Event()

        def hold(*args):
            loop.call_soon_threadsafe(entered.set)
            assert finish.wait(5)
            return original(*args)

        if phase == "queued":
            await lock.acquire()
        elif phase == "running":
            original = server._TOOL_HANDLERS["save_model"]
            monkeypatch.setitem(server._TOOL_HANDLERS, "save_model", hold)
        elif phase == "staged":
            original = server._validate_success_result
            monkeypatch.setattr(
                server,
                "_validate_success_result",
                lambda name, r: hold(name, r) if name == "save_model" else original(name, r),
            )
        else:
            original = Output.publish
            monkeypatch.setattr(Output, "publish", hold)
        task = asyncio.create_task(server.call_tool("save_model", a | {"filepath": str(path)}))
        try:
            if phase == "queued":
                await asyncio.sleep(0)
                assert registry.jobs._waiting == 1
            else:
                await asyncio.wait_for(entered.wait(), 5)
            assert not path.exists()
            if stop == "cancel":
                task.cancel()
                await asyncio.sleep(0)
                if phase != "queued":
                    assert not task.done() and lock.locked()
            elif stop == "expired":
                clock[0] += 1
            else:
                assert not (await server.call_tool("revoke_workspace", a)).is_error
        finally:
            if phase == "queued":
                lock.release()
            finish.set()

        if phase == "committing":
            result = await task
            assert not result.is_error and path.is_file()
            assert result.structured_content["outputs"][0]["action"] == "created"
        elif stop == "cancel":
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            assert (await task).structured_content["error"]["code"] == "workspace_" + stop
        assert not lock.locked() and registry.jobs._waiting == 0
        assert registry.jobs._slots._value == server.jobs.WORKERS
        assert list(tmp_path.iterdir()) == ([path] if phase == "committing" else [])

    asyncio.run(exercise())


def test_queue_counts_same_workspace_waits_and_recovers(store):
    registry, _ = store
    a, b, c = (workspace(registry) for _ in range(3))

    async def exercise():
        jobs = registry.jobs
        async with jobs.admit(registry.lock_for(a["workspace_id"])), jobs.admit(None):
            tasks = [
                asyncio.create_task(server.call_tool("render_diagram", a))
                for _ in range(server.jobs.MAX_WAITING)
            ]
            await asyncio.sleep(0)
            refused = await server.call_tool("render_diagram", b)
            assert refused.structured_content["error"]["code"] == "queue_full"
            assert not (await server.call_tool("list_models", c)).is_error
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            assert jobs._waiting == 0
        assert not (await server.call_tool("render_diagram", b)).is_error

    asyncio.run(exercise())
