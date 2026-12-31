"""End-to-end tests for both protocol eras at the published stdio boundary."""

from __future__ import annotations

import asyncio
import base64
import importlib.util
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import anyio
import pytest
from mcp import StdioServerParameters
from mcp.client import Client
from mcp.client.stdio import stdio_client
from mcp.shared.exceptions import MCPError

ROOT = Path(__file__).resolve().parents[1]

GROWTH_MODEL = {
    "name": "Protocol Growth",
    "model_id": "stdio_growth",
    "sim_specs": {
        "start": 0,
        "stop": 5,
        "dt": 1,
        "method": "Euler",
        "time_units": "Years",
    },
    "stocks": [{"name": "Population", "initial_value": "100", "units": "people"}],
    "flows": [
        {
            "name": "growth",
            "equation": "Population * growth_rate",
            "to_stock": "Population",
            "units": "people/Year",
        }
    ],
    "auxs": [{"name": "growth_rate", "equation": "0.1", "units": "1/Year"}],
}


async def _exercise_stdio_server(output_path: Path, *, mode: str) -> None:
    parameters = StdioServerParameters(
        command=sys.executable,
        args=["-m", "stella_mcp.server"],
        cwd=ROOT,
    )

    with anyio.fail_after(30):
        async with Client(stdio_client(parameters), mode=mode) as client:
            assert client.server_info is not None
            assert client.server_info.name == "stella-mcp"
            if mode == "legacy":
                assert client.protocol_version == "2025-11-25"
                workspace: dict[str, str] = {}
            else:
                assert client.protocol_version == "2026-07-28"
                missing = await client.call_tool("build_model", GROWTH_MODEL)
                assert missing.is_error is True
                assert missing.structured_content["error"]["code"] == "workspace_not_found"
                created = await client.call_tool("create_workspace", {})
                assert created.is_error is False
                workspace = {"workspace_id": created.structured_content["workspace_id"]}

            for bad in (None, "", "invalid"):
                rejected = await client.call_tool("list_models", {"workspace_id": bad})
                assert rejected.structured_content["error"]["code"] == "workspace_not_found"
            expired = await client.call_tool("create_workspace", {"ttl_seconds": 1e-9})
            # The next request may still land in the same monotonic clock tick on Windows.
            with anyio.fail_after(3):
                while True:
                    stale = await client.call_tool("list_models", expired.structured_content)
                    if stale.is_error:
                        break
            assert stale.structured_content["error"]["code"] == "workspace_expired"

            tools = await client.list_tools()
            tool_names = {tool.name for tool in tools.tools}
            tool_catalog = {tool.name: tool for tool in tools.tools}
            assert len(tool_names) == 48
            assert {"batch_edit","query_scalars"} <= tool_names
            assert {
                "build_model",
                "validate_model",
                "render_diagram",
                "create_workspace",
            } <= tool_names
            build_required = set(
                tool_catalog["build_model"].input_schema.get("required", [])
            )
            assert "workspace_id" in tool_catalog["build_model"].input_schema[
                "properties"
            ]
            if mode == "legacy":
                assert "workspace_id" not in build_required
            else:
                assert "workspace_id" in build_required
            assert "workspace_id" not in tool_catalog[
                "list_templates"
            ].input_schema.get("properties", {})

            resources = await client.list_resources()
            resource_uris = {str(resource.uri) for resource in resources.resources}
            assert "stella://templates/sir" in resource_uris

            with pytest.raises(MCPError, match="Unknown template resource"):
                await client.read_resource("stella://templates/no-such-template")
            for value in ("10", True, 0, None):
                invalid = await client.call_tool("create_workspace", {"ttl_seconds": value})
                assert invalid.is_error and "ttl_seconds" in invalid.content[0].text

            prompts = await client.list_prompts()
            assert [prompt.name for prompt in prompts.prompts] == ["build-stella-model"]
            prompt = await client.get_prompt(
                "build-stella-model",
                {"description": "an exponential population growth model"},
            )
            assert prompt.messages

            built = await client.call_tool("build_model", {**GROWTH_MODEL, **workspace})
            assert built.is_error is False
            assert built.structured_content["model_id"] == "stdio_growth"
            assert built.structured_content["validation"]["passed"] is True

            other = (await client.call_tool("create_workspace", {})).structured_content
            created = await client.call_tool("create_model", {
                "model_id": "stdio_growth", "name": "Separate", **other,
            })
            assert not created.is_error
            separate = await client.call_tool("inspect_model", other)
            assert separate.structured_content["model"]["name"] == "Separate"
            assert not (await client.call_tool("revoke_workspace", other)).is_error
            revoked = await client.call_tool("list_models", other)
            assert revoked.structured_content["error"]["code"] == "workspace_revoked"

            validated = await client.call_tool(
                "validate_model", {"model_id": "stdio_growth", **workspace}
            )
            assert validated.is_error is False
            assert validated.structured_content == {
                "model_id": "stdio_growth",
                "passed": True,
                "issues": [],
            }

            simulation = await client.call_tool("simulate", {"include": ["Population"], **workspace})
            if importlib.util.find_spec("pysd") is None:
                assert simulation.structured_content["error"]["code"] == "sim_dependency_missing"
                assert "stella-mcp[sim]" in simulation.content[0].text
            else:
                assert not simulation.is_error
                points = simulation.structured_content["series"][0]["points"]
                assert [pt["value"] for pt in points] == pytest.approx(
                    [100, 110, 121, 133.1, 146.41, 161.051]
                )

            events = []

            async def progress(current, total, message):
                events.append((current, total, message))

            limited = await client.call_tool("calibrate", {
                "max_nfev": 10001, "observations": {"csv_path": "not-read.csv"},
                "parameters": [{"name": "growth_rate"}], **workspace,
            })
            assert limited.structured_content["error"]["code"] == "invalid_input"
            assert "10000" in limited.content[0].text

            rendered = await client.call_tool(
                "render_diagram", {"model_id": "stdio_growth", **workspace},
                progress_callback=progress,
            )
            assert events == [(0, 1, "Starting render_diagram"), (1, 1, "Validated render_diagram")]
            assert rendered.is_error is False
            assert rendered.structured_content["svg"].startswith("<svg")
            assert [block.type for block in rendered.content] == ["text"]
            image = await client.call_tool("render_diagram", {"include_image": True, **workspace})
            assert [block.type for block in image.content] == ["text", "image"]
            assert image.content[1].mime_type == "image/svg+xml"
            assert base64.b64decode(image.content[1].data).decode() == image.structured_content["svg"]
            for value in ("10", 1, True, 3.5):
                invalid = await client.call_tool("simulate", {"max_points": value, **workspace})
                assert invalid.is_error and "max_points" in invalid.content[0].text

            saved = await client.call_tool(
                "save_model",
                {"model_id": "stdio_growth", "filepath": str(output_path), **workspace},
            )
            assert saved.is_error is False
            assert output_path.exists()
            assert saved.structured_content["outputs"] == [
                {"path": str(output_path.resolve()), "action": "created"}
            ]

            loaded = await client.call_tool(
                "read_model",
                {"filepath": str(output_path), "model_id": "stdio_roundtrip", **workspace},
            )
            assert loaded.is_error is False

            same_path = {"model_id": "stdio_growth", "filepath": str(output_path), **workspace}
            original = output_path.read_bytes()
            for flags in ({}, {"overwrite": False}, {"overwrite": "true"}):
                denied = await client.call_tool("save_model", same_path | flags)
                assert denied.is_error
                assert output_path.read_bytes() == original
            replaced = await client.call_tool("save_model", same_path | {"overwrite": True})
            assert replaced.structured_content["outputs"][0]["action"] == "replaced"
            duplicate = await client.call_tool("read_model", same_path)
            assert duplicate.is_error and "already exists" in duplicate.content[0].text

            inspected = await client.call_tool(
                "inspect_model", {"model_id": "stdio_growth", **workspace}
            )
            assert inspected.structured_content["model"]["model_id"] == "stdio_growth"
            refused = await client.call_tool(
                "delete_variable",
                {"model_id": "stdio_growth", "name": "growth", "force": "false", **workspace},
            )
            assert refused.is_error
            assert refused.structured_content["error"]["code"] == "invalid_input"
            edited = await client.call_tool(
                "add_aux", {"name": "test_rate", "equation": "0.1", **workspace}
            )
            assert edited.structured_content["model_id"] == "stdio_roundtrip"

            if mode == "legacy":
                session_resources = await client.list_resources()
                session_uris = {str(resource.uri) for resource in session_resources.resources}
                assert "stella://models/stdio_growth" in session_uris
                assert "stella://models/stdio_roundtrip" in session_uris
                legacy_resource = await client.read_resource(
                    "stella://models/stdio_growth"
                )
                ET.fromstring(legacy_resource.contents[0].text)
            else:
                workspace_id = workspace["workspace_id"]
                model_resource_uri = (
                    f"stella://workspaces/{workspace_id}/models/stdio_growth"
                )
                modern_resource = await client.read_resource(model_resource_uri)
                ET.fromstring(modern_resource.contents[0].text)

                current = await client.call_tool(
                    "inspect_model", {"workspace_id": workspace_id}
                )
                assert current.structured_content["model"]["model_id"] == "stdio_roundtrip"

            large = await client.call_tool("add_aux", {
                "name": "note", "equation": "1", "units": "x" * 11000, **workspace,
            })
            assert not large.is_error
            preview = await client.call_tool("get_model_xml", workspace)
            assert preview.structured_content["truncated"] is True
            uri = preview.structured_content["resource_uri"]
            assert uri in " ".join(block.text for block in preview.content)
            full = (await client.read_resource(uri)).contents[0].text
            assert full[:10000] == preview.structured_content["xml"][:10000]

            assert ET.fromstring(full) is not None
            other = await client.call_tool("get_model_xml", {"auto_layout": False, **workspace})
            assert "resource_uri" not in other.structured_content
            assert "save_model" in " ".join(block.text for block in other.content)
            changed = await client.call_tool("update_aux", {"name": "note", "equation": "2", **workspace})
            assert not changed.is_error
            with pytest.raises(MCPError, match="changed"):
                await client.read_resource(uri)

            await _check_readme(client, output_path.parent, mode)
            compatible = await client.call_tool("add_variables", {
                **workspace,
                "auxs": [
                    {"name": "plain", "equation": 2, "graphical_function": None},
                    {"name": "curve", "equation": "GRAPH(TIME)", "graphical_function": {
                        "type": "CONTINUOUS", "xpts": [0, 1], "ypts": [1, 2],
                    }},
                ],
            })
            assert not compatible.is_error, compatible.content

            native = output_path.with_name("scalar.stmx")
            native.write_text('<xmile xmlns="http://docs.oasis-open.org/xmile/ns/XMILE/v1.0">'
                              '<model><variables><aux name="cost"><eqn>1</eqn></aux>'
                              '</variables></model></xmile>')
            target = {"model_id": "scalar", **workspace}
            opened = await client.call_tool("read_model", dict(target, filepath=str(native), compat_mode="strict"))
            assert not opened.is_error, opened.content
            page = await client.call_tool("query_scalars", target)
            assert not page.is_error, page.content
            check = await client.call_tool("preflight_simlin", dict(target, expected_revision=page.structured_content["revision"]))
            assert not check.is_error, check.content
            assert check.structured_content["compatibility"] == "not_assessed"
            assert check.structured_content["engine_invoked"] is False
            graph = await client.call_tool("structural_evidence", dict(
                target, expected_revision=page.structured_content["revision"]))
            assert not graph.is_error, graph.content
            assert graph.structured_content["nodes"] == [{"id": "cost", "kind": "aux"}]
            assert graph.structured_content["engine_invoked"] is False
            req = dict(target, request_id="first", expected_revision=page.structured_content["revision"],
                       edits=[{"name":"cost","before":"1","after":"2"}])
            preview = await client.call_tool("batch_edit", req)
            assert not preview.is_error, preview.content
            done = await client.call_tool("batch_edit", dict(req, action="apply",
                preview_digest=preview.structured_content["preview_digest"]))
            assert done.structured_content["status"] == "committed"

            multi = output_path.with_name("multi.stmx")
            multi.write_text(
                '<xmile><model><variables><stock name="Tank"><eqn>1</eqn>'
                '<non_negative>false</non_negative></stock></variables></model>'
                '<model name="Other"/></xmile>', encoding="utf-8",
            )
            loaded = await client.call_tool(
                "read_model", {"model_id": "multi", "filepath": str(multi), **workspace},
            )
            assert not loaded.is_error
            prefix = f"workspaces/{workspace['workspace_id']}/" if workspace else ""
            with pytest.raises(MCPError, match="non-negative.*Tank.*get_model_xml.*save_model"):
                await client.read_resource(f"stella://{prefix}models/multi")

            unknown = await client.call_tool("not_a_stella_tool", {})
            assert unknown.is_error is True
            assert unknown.structured_content["error"]["code"] == "unknown_tool"

            if mode != "legacy":
                revoked = await client.call_tool(
                    "revoke_workspace", {"workspace_id": workspace["workspace_id"]}
                )
                assert revoked.is_error is False
                with pytest.raises(MCPError, match="revoked"):
                    await client.read_resource(model_resource_uri)


def _example(heading):
    section = (ROOT / "README.md").read_text(encoding="utf-8").split(heading, 1)[1]
    return json.loads(section.split("```json", 1)[1].split("```", 1)[0])


async def _check_readme(client, directory, mode):
    calls = _example("### Modern stdio:")
    if mode == "legacy":
        calls = calls[1:] + [_example("### Legacy stdio (")]
    workspace = {}
    for call in calls:
        args = call["arguments"]
        if call["name"] != "create_workspace" and mode != "legacy":
            assert args["workspace_id"] == "$workspace"
        args.pop("workspace_id", None)
        if "filepath" in args:
            args["filepath"] = str(directory / args["filepath"])
        result = await client.call_tool(call["name"], args | workspace)
        assert not result.is_error, result.content
        if call["name"] == "create_workspace":
            workspace = result.structured_content
        if call["name"] == "validate_model":
            assert result.structured_content["passed"]
    assert result.structured_content["model"]["model_id"] == "copy"
    invalid = _example("Invalid graphical function payload")
    failure = await client.call_tool(invalid["name"], invalid["arguments"] | workspace)
    assert failure.is_error and "xpts" in failure.content[0].text


def test_modern_stdio_lifecycle_and_model_workflow(tmp_path: Path) -> None:
    asyncio.run(_exercise_stdio_server(tmp_path / "modern_growth.stmx", mode="auto"))


def test_legacy_stdio_lifecycle_and_model_workflow(tmp_path: Path) -> None:
    asyncio.run(_exercise_stdio_server(tmp_path / "legacy_growth.stmx", mode="legacy"))


@pytest.mark.parametrize("mode", ["auto", "legacy"])
def test_peer_cancellation_before_publication(tmp_path, mode):
    # Notify the real client only once the worker has staged its output.
    child = """
import asyncio
import time
from stella_mcp import server, jobs

run = server._run_tool
validate = server._validate_success_result

async def instrument(name, handler, args, workspace_id, progress=None):
    if name == "save_model":
        loop = asyncio.get_running_loop()
        def staged(name, result):
            validate(name, result)
            asyncio.run_coroutine_threadsafe(progress(0.5, 1, "staged"), loop).result(5)
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                jobs.checkpoint()
                time.sleep(0.005)
            raise RuntimeError("did not receive cancellation")
        server._validate_success_result = staged
    try:
        return await run(name, handler, args, workspace_id, progress)
    finally:
        server._validate_success_result = validate

server._run_tool = instrument
server.main()
"""

    async def exercise():
        params = StdioServerParameters(command=sys.executable, args=["-c", child], cwd=ROOT)
        async with Client(stdio_client(params), mode=mode) as client:
            wid = {} if mode == "legacy" else (await client.call_tool("create_workspace", {})).structured_content
            assert not (await client.call_tool("build_model", GROWTH_MODEL | wid)).is_error
            staged = asyncio.Event()

            async def progress(current, total, message):
                if message == "staged":
                    staged.set()

            path = tmp_path / "peer.stmx"
            request = asyncio.create_task(client.call_tool(
                "save_model", {"filepath": str(path), **wid}, progress_callback=progress,
            ))
            await asyncio.wait_for(staged.wait(), timeout=8)
            assert not path.exists() and list(tmp_path.glob(".stella-*"))
            request.cancel()
            with pytest.raises(asyncio.CancelledError):
                await request
            follow_up = await asyncio.wait_for(client.call_tool("list_models", wid), timeout=5)
            assert not follow_up.is_error
            assert not list(tmp_path.iterdir())

    asyncio.run(exercise())
