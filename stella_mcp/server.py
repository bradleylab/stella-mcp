"""MCP server for Stella system dynamics models."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from typing import Any

from jsonschema import Draft202012Validator
from mcp import MCPError
from mcp.server import Server, ServerRequestContext
from mcp.server.stdio import stdio_server
from mcp.types import (
    INVALID_PARAMS,
    CallToolRequestParams,
    CallToolResult,
    GetPromptRequestParams,
    GetPromptResult,
    ListPromptsResult,
    ListResourcesResult,
    ListToolsResult,
    PaginatedRequestParams,
    Prompt,
    ReadResourceRequestParams,
    ReadResourceResult,
    Resource,
    TextContent,
    TextResourceContents,
    Tool,
)

from . import __version__, jobs, preflight, source_batch, structure
from .mcp_resources import (
    build_model_prompt,
    list_all_resources,
    list_prompt_definitions,
    read_resource_content,
    resource_workspace,
)
from .model_types import GRAPHICAL_FUNCTION_TYPES, _finite_number
from .publication import publication
from .session_store import (
    LEGACY_WORKSPACE_ID,
    SessionDeleteResult,
    SessionModelEntry,
    WorkspaceError,
    WorkspaceExpiredError,
    WorkspaceNotFoundError,
    WorkspaceRevokedError,
    WorkspaceStore,
    current_workspace_id,
    worker_state,
)
from .source_document import EDIT_TOOLS, plan_edit
from .tool_handlers import register_tool_handlers
from .tool_results import success_result
from .tool_schemas import _MUTATING_TOOLS, build_tool_definitions
from .tools.shared import InputValidator, check_tool_arguments
from .xmile import GraphicalFunction, StellaModel

_workspace_store = WorkspaceStore()
_WORKSPACE_FREE_TOOLS = {
    "create_workspace",
    "revoke_workspace",
    "list_templates",
    "get_template_info",
}


def _get_workspace_id() -> str:
    """Return the application workspace bound to the current tool call."""
    return current_workspace_id.get()


def _get_session_key() -> str:
    """Deprecated direct-test alias for the current application workspace."""
    return _get_workspace_id()


def _active_workspace_id() -> str:
    """Normalize the retained direct-test seam without affecting wire routing."""
    value = _get_session_key()
    if isinstance(value, str):
        return value
    workspace_id = f"test_workspace_{value}"
    _workspace_store.ensure_test_workspace(workspace_id)
    return workspace_id


def _list_session_models() -> tuple[SessionModelEntry, ...]:
    return _workspace_store.list(_active_workspace_id())


def _delete_session_model(model_id: str) -> SessionDeleteResult:
    return _workspace_store.delete(_active_workspace_id(), model_id)


def _contains_session_model(model_id: str) -> bool:
    return _workspace_store.contains(_active_workspace_id(), model_id)


def _replace_session_model(model_id: str, model: StellaModel) -> None:
    _workspace_store.replace(_active_workspace_id(), model_id, model)


def _clear_session_store(workspace_id: str | None = None) -> None:
    """Explicit test/lifecycle hook for clearing workspace state."""
    _workspace_store.clear(workspace_id)


def _set_current_model(model: StellaModel, model_id: str | None = None) -> str:
    return _workspace_store.set_current(_active_workspace_id(), model, model_id)


def get_model(model_id: str | None = None) -> tuple[str, StellaModel]:
    return _workspace_store.get(_active_workspace_id(), model_id)


def _get_model_for_read(model_id: str | None = None) -> tuple[str, StellaModel]:
    """An explicit inspection must not select the target of the next edit."""
    return _workspace_store.snapshot(_active_workspace_id(), model_id)


def _lookup_value(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"graphical_function {name} requires numeric values")
    try:
        return float(value)
    except OverflowError as exc:
        raise ValueError(f"graphical_function {name} exceeds the numeric range") from exc


def build_graphical_function(data: dict | None) -> GraphicalFunction | None:
    """Build a GraphicalFunction from tool input."""
    if data is None:
        return None

    if not isinstance(data, dict):
        raise ValueError("graphical_function must be an object")

    def points(name: str) -> list[float]:
        raw = data.get(name)
        if not isinstance(raw, list):
            raise ValueError(f"graphical_function {name} must be an array")
        return [_lookup_value(name, v) for v in raw]

    def scale(name: str) -> tuple[float, float] | None:
        raw = data.get(name)
        if raw is None:
            return None
        if not isinstance(raw, dict) or "min" not in raw or "max" not in raw:
            raise ValueError(f"{name} requires both min and max")
        return _lookup_value(name, raw["min"]), _lookup_value(name, raw["max"])

    gf_type = data.get("type")
    if gf_type is not None:
        gf_type = str(gf_type).lower()
        if gf_type not in GRAPHICAL_FUNCTION_TYPES:
            raise ValueError(f"graphical_function type must be one of {GRAPHICAL_FUNCTION_TYPES}")

    gf = GraphicalFunction(
        ypts=points("ypts"),
        xscale=scale("xscale"),
        xpts=points("xpts") if data.get("xpts") is not None else None,
        yscale=scale("yscale"),
        gf_type=gf_type,
        name=data.get("name"),
    )
    gf.validate()
    return gf


def _error_result(
    code: str,
    message: str,
    category: str,
    details: dict[str, Any] | None = None,
) -> CallToolResult:
    """Build a structured MCP tool error result."""
    error: dict[str, Any] = {"code": code, "message": message, "category": category}
    if details:
        for key, value in details.items():
            if key not in error:
                error[key] = value
    return CallToolResult(
        is_error=True,
        content=[TextContent(type="text", text=f"[{code}] {message}")],
        structured_content={"error": error},
    )


def _classify_error(exc: Exception) -> tuple[str, str]:
    from .equation_parser import StellaReservedIdentifierError
    from .simulate import SimulationDependencyError
    from .xmile_features import UnsupportedModelFeatureError

    if isinstance(exc, jobs.QueueFull):
        return ("queue_full", "capacity")
    if isinstance(exc, UnsupportedModelFeatureError):
        return ("unsupported_model_feature", "compatibility")
    if isinstance(exc, StellaReservedIdentifierError):
        return ("reserved_identifier", "compatibility")
    if isinstance(exc, WorkspaceExpiredError):
        return ("workspace_expired", "workspace")
    if isinstance(exc, WorkspaceRevokedError):
        return ("workspace_revoked", "workspace")
    if isinstance(exc, WorkspaceNotFoundError):
        return ("workspace_not_found", "workspace")
    if isinstance(exc, WorkspaceError):
        return ("invalid_workspace", "workspace")
    message = str(exc)
    if isinstance(exc, SimulationDependencyError):
        return ("sim_dependency_missing", "environment")
    if isinstance(exc, FileNotFoundError):
        return ("not_found", "user_input")
    if isinstance(exc, ValueError):
        if "No model created" in message or "Unknown model_id" in message:
            return ("model_not_found", "user_input")
        return ("invalid_input", "user_input")
    return ("internal_error", "internal")


def _compat_warning_suffix(warnings: list[str]) -> str:
    if not warnings:
        return ""
    return f" (compatibility warnings: {len(warnings)}; first: {warnings[0]})"


ToolResponse = list[TextContent] | CallToolResult
ToolHandler = Callable[[dict[str, Any]], ToolResponse]
_TOOL_HANDLERS: dict[str, ToolHandler] = {}
_TOOLS = {tool.name: tool for tool in build_tool_definitions()}
_INPUT_VALIDATORS = {name: InputValidator(tool.input_schema) for name, tool in _TOOLS.items()}
_OUTPUT_SCHEMAS = {name: tool.output_schema for name, tool in _TOOLS.items()}


def _check_call_arguments(name: str, args: dict[str, Any]) -> None:
    """Check required fields and flags before resolving a mutable model.

    Nested items retain their domain-specific diagnostics (stage, index, name).
    """
    schema = _TOOLS[name].input_schema
    missing = [field for field in schema.get("required", ()) if field not in args]
    if missing:
        raise ValueError(f"{name} missing required fields: {', '.join(missing)}")
    properties = schema.get("properties", {})
    for field, value in args.items():
        if properties.get(field, {}).get("type") == "boolean" and not isinstance(value, bool):
            raise ValueError(f"{field} must be a boolean")
    check_tool_arguments(name, args, _INPUT_VALIDATORS[name])
    if "model_id" in args and (
        not isinstance(args["model_id"], str) or not args["model_id"].strip()
    ):
        raise ValueError("model_id must be a non-empty string")
    if "filepath" in args and (not isinstance(args["filepath"], str) or not args["filepath"].strip()):
        raise ValueError("filepath must be a non-empty string")


def _register_tool_handler(name: str):
    def decorator(func: ToolHandler) -> ToolHandler:
        _TOOL_HANDLERS[name] = func
        return func

    return decorator


register_tool_handlers(
    _register_tool_handler,
    get_model=get_model,
    get_model_for_read=_get_model_for_read,
    set_current_model=_set_current_model,
    list_session_models=_list_session_models,
    delete_session_model=_delete_session_model,
    contains_session_model=_contains_session_model,
    replace_session_model=_replace_session_model,
    build_graphical_function=build_graphical_function,
    compat_warning_suffix=_compat_warning_suffix,
)

# Lifecycle calls bypass the queue. Keep sentinels for schema/handler parity checks.
_TOOL_HANDLERS["create_workspace"] = lambda arguments: []
_TOOL_HANDLERS["revoke_workspace"] = lambda arguments: []
_TOOL_HANDLERS[structure.NAME] = lambda args: structure.analyze(
    _workspace_store.require(_active_workspace_id()).models[args["model_id"]],
    args["expected_revision"],
)
_TOOL_HANDLERS[preflight.NAME] = lambda args: preflight.preflight(
    _workspace_store.require(_active_workspace_id()).models[args["model_id"]],
    args["expected_revision"],
)
for _name in source_batch.NAMES:
    _TOOL_HANDLERS[_name] = source_batch.handler(_name, lambda: _workspace_store.require(_active_workspace_id()))


def _validate_success_result(name: str, result: CallToolResult) -> None:
    """Validate every successful result, including workspace lifecycle tools."""
    schema = _OUTPUT_SCHEMAS.get(name)
    if schema is None:
        raise RuntimeError(f"Tool '{name}' has no output schema")
    Draft202012Validator(schema).validate(result.structured_content)


def _explicit_workspaces(protocol_version: str) -> bool:
    # MCP negotiates ISO date versions. A future SDK default must not make
    # a 2026-07-28 caller fall back to the shared compatibility workspace.
    return protocol_version != "legacy" and protocol_version >= "2026-07-28"


def _resolve_workspace(
    name: str,
    arguments: dict[str, Any],
    *,
    protocol_version: str,
) -> str:
    """Resolve explicit modern routing or the documented legacy fallback."""
    supplied = arguments.get("workspace_id")
    modern = _explicit_workspaces(protocol_version)
    if name in _WORKSPACE_FREE_TOOLS:
        return LEGACY_WORKSPACE_ID
    if "workspace_id" not in arguments:
        if modern:
            raise WorkspaceNotFoundError(
                "workspace_id is required for stateful MCP 2026-07-28 tool calls"
            )
        return LEGACY_WORKSPACE_ID
    if not isinstance(supplied, str):
        raise WorkspaceNotFoundError("workspace_id must be a string")
    if modern and supplied == LEGACY_WORKSPACE_ID:
        raise WorkspaceNotFoundError("Use a workspace_id returned by create_workspace")
    _workspace_store.require(supplied)
    return supplied


_BACKGROUND = {
    preflight.NAME,
    structure.NAME,
    *source_batch.NAMES,
    "get_model_xml", "save_model", "render_diagram", "save_as_template",
    "simulate", "compare_scenarios", "sensitivity_analysis", "calibrate",
    "inspect_model", "validate_model", "build_model", "add_variables",
    "read_model", "load_template", "list_templates", "get_template_info",
}


async def _compute(store, workspace_id, state, work, *, draft=None):
    """Bind the worker's view while monitoring the original workspace."""
    token = worker_state.set((workspace_id, draft or state) if state else None)
    try:
        return await jobs.compute(work, lambda: state is not None and store.inactive(state))
    except jobs.JobStopped:
        # Recheck the live registry outside the worker to classify the stop.
        pass
    finally:
        worker_state.reset(token)
    store.require(workspace_id)
    raise asyncio.CancelledError


async def _run_tool(
    name: str, handler: ToolHandler, args: dict, workspace_id: str | None, progress=None,
) -> CallToolResult:
    store = _workspace_store
    state = store.require(workspace_id) if workspace_id else None
    key = args.get("model_id") or (state.current_model_id if state else None)
    model = state.models.get(key) if state else None
    document = model.document if model else None
    if name in {preflight.NAME, structure.NAME} and not model:
        raise ValueError("Unknown source model")
    if name not in {"batch_edit", preflight.NAME, structure.NAME} and "expected_revision" in args and (not document or document.revision != args["expected_revision"]):
        raise ValueError("Stale or missing document revision; inspect the current model")
    if document and name in {"delete_variable", "delete_module", "save_as_template"}:
        raise ValueError(f"{name} is not supported on a source-backed document")
    if document and name in {"save_model", "get_model_xml"} and args.get("auto_layout"):
        raise ValueError("Source documents require auto_layout=false")
    if args.get("dry_run") and not document:
        raise ValueError("dry_run requires a source-backed document")
    editing = document and name in _MUTATING_TOOLS and name not in {
        "read_model", "load_template", "build_model", "create_model", "batch_edit",
    }
    if editing and name not in EDIT_TOOLS:
        raise ValueError(f"{name} is not supported on a source-backed document")
    background = name in _BACKGROUND or bool(editing)
    draft = state.fork() if state and background else None

    with publication() as pending:
        def prepare():
            if editing:
                draft.models[key] = store.snapshot(workspace_id, key)[1]
            response = handler(args)
            result = response if isinstance(response, CallToolResult) else CallToolResult(content=response)
            if result.is_error:
                return result
            if editing:
                candidate = draft.models[key]
                requested = candidate._normalize_name(args["name"]) if name == "update_aux" else None
                plan_edit(candidate, requested)
                if args.get("dry_run"):
                    result.structured_content["dry_run"] = True
                    result.content[0].text = "Preview only: " + result.content[0].text
                result.structured_content["document"] = candidate.document.describe()
            if pending.commit:
                outputs = pending.describe()
                result.structured_content["outputs"] = outputs
                result.content[0].text += "\n" + "\n".join(
                    f"{item['action'].capitalize()}: {item['path']}" for item in outputs
                )
            _validate_success_result(name, result)
            return result

        if not background:
            return prepare()
        if progress:
            await progress(0, 1, f"Starting {name}")
        result = await _compute(store, workspace_id, state, prepare, draft=draft)
        if progress and not result.is_error:
            await progress(1, 1, f"Validated {name}")
        await asyncio.sleep(0)
        if state:
            store.require(workspace_id)
        if result.is_error:
            return result
        if pending.commit:
            async with store.jobs.publication_lock:
                store.require(workspace_id)
                try:
                    await jobs.commit(pending.commit)
                except Exception:
                    logging.getLogger(__name__).warning("%s publication failed", name)
                    raise
                logging.getLogger(__name__).info(
                    "%s published: %s", name, [item["action"] for item in pending.describe()]
                )
        # Only a newly staged receipt can publish a batch. No await between
        # final source check and workspace acceptance under the workspace lock.
        if name in {"query_scalars", preflight.NAME, structure.NAME} or (
            name == "batch_edit" and len(draft.receipts) == len(state.receipts)
        ):
            return result
        if editing or name == "batch_edit":
            document.check_source()
        if draft and not args.get("dry_run"):
            state.accept(draft)
        return result


async def call_tool(
    name: str,
    arguments: dict[str, Any] | None,
    *,
    protocol_version: str = "legacy",
    progress=None,
) -> CallToolResult:
    """Call one registered tool; retained as a direct-test compatibility seam."""
    _workspace_store.cleanup_expired()
    args = dict(arguments or {})
    try:
        if name == "create_workspace":
            if "ttl_seconds" in args and not _finite_number(args["ttl_seconds"]):
                raise WorkspaceError("ttl_seconds must be a finite positive number; omit for no expiry")
            workspace_id = _workspace_store.create(ttl_seconds=args.get("ttl_seconds"))
            result = success_result(
                f"Created workspace {workspace_id}",
                {"workspace_id": workspace_id},
            )
        elif name == "revoke_workspace":
            workspace_id = args.get("workspace_id")
            if not isinstance(workspace_id, str):
                raise WorkspaceNotFoundError("workspace_id is required")
            _workspace_store.revoke(workspace_id)
            result = success_result(
                f"Revoked workspace {workspace_id}",
                {"workspace_id": workspace_id, "revoked": True},
            )
        else:
            handler = _TOOL_HANDLERS.get(name)
            if handler is None:
                return _error_result(
                    "unknown_tool", f"Unknown tool: {name}", "user_input"
                )
            workspace_id = _resolve_workspace(
                name, args, protocol_version=protocol_version
            )
            args.pop("workspace_id", None)
            _check_call_arguments(name, args)
            if name in _WORKSPACE_FREE_TOOLS:
                async with _workspace_store.jobs.admit(None):
                    return await _run_tool(name, handler, args, None, progress)
            lock = _workspace_store.lock_for(workspace_id)
            admission = _workspace_store.jobs.admit(lock) if name in _BACKGROUND else lock
            async with admission:
                state = _workspace_store.require(workspace_id)
                previous = state.current_model_id
                token = current_workspace_id.set(workspace_id)
                try:
                    if name in EDIT_TOOLS:
                        target = state.models.get(args.get("model_id") or previous)
                        if target and target.document:
                            async with _workspace_store.jobs.admit(None):
                                return await _run_tool(name, handler, args, workspace_id, progress)
                    return await _run_tool(name, handler, args, workspace_id, progress)
                except Exception:
                    state.current_model_id = previous
                    raise
                finally:
                    current_workspace_id.reset(token)
        if not result.is_error:
            _validate_success_result(name, result)
        return result
    except OSError as exc:
        code = "not_found" if isinstance(exc, FileNotFoundError) else "file_error"
        return _error_result(code, str(exc), "user_input")
    except Exception as exc:
        code, category = _classify_error(exc)
        internal = category == "internal"
        return _error_result(
            code=code,
            message="Internal server error" if internal else str(exc),
            category=category,
            details=None if internal else getattr(exc, "details", None),
        )


async def _on_list_tools(
    ctx: ServerRequestContext[Any], params: PaginatedRequestParams | None
) -> ListToolsResult:
    del params
    return ListToolsResult(
        tools=build_tool_definitions(
            require_workspace_id=_explicit_workspaces(ctx.protocol_version)
        )
    )


async def _on_call_tool(
    ctx: ServerRequestContext[Any], params: CallToolRequestParams
) -> CallToolResult:
    return await call_tool(
        params.name,
        params.arguments,
        protocol_version=ctx.protocol_version,
        progress=ctx.session.report_progress,
    )


async def _resource_job(key: str | None, read: Callable):
    store = _workspace_store
    store.cleanup_expired()
    async with store.jobs.admit(store.lock_for(key) if key else None):
        state = store.require(key) if key else None
        result = await _compute(store, key, state, read)
        if key:
            store.require(key)
        return result


async def _on_list_resources(
    ctx: ServerRequestContext[Any], params: PaginatedRequestParams | None
) -> ListResourcesResult:
    del params
    key = None if _explicit_workspaces(ctx.protocol_version) else LEGACY_WORKSPACE_ID
    try:
        resources = await _resource_job(
            key, lambda: list_all_resources(_workspace_store.list(key) if key else ())
        )
    except jobs.QueueFull as exc:
        raise MCPError(code=INVALID_PARAMS, message=str(exc)) from exc
    return ListResourcesResult(resources=resources)


async def _on_read_resource(
    ctx: ServerRequestContext[Any], params: ReadResourceRequestParams
) -> ReadResourceResult:
    try:
        uri = str(params.uri)
        key = resource_workspace(uri, legacy=not _explicit_workspaces(ctx.protocol_version))
        content, mime_type = await _resource_job(
            key, lambda: read_resource_content(
                uri,
                workspace_store=_workspace_store,
                legacy_models=_workspace_store.list(key) if key == LEGACY_WORKSPACE_ID else (),
            ),
        )
    except (ValueError, FileNotFoundError) as exc:
        raise MCPError(code=INVALID_PARAMS, message=str(exc)) from exc
    return ReadResourceResult(
        contents=[TextResourceContents(uri=str(params.uri), mime_type=mime_type, text=content)]
    )


async def _on_list_prompts(
    ctx: ServerRequestContext[Any], params: PaginatedRequestParams | None
) -> ListPromptsResult:
    del ctx, params
    return ListPromptsResult(prompts=list_prompt_definitions())


async def _on_get_prompt(
    ctx: ServerRequestContext[Any], params: GetPromptRequestParams
) -> GetPromptResult:
    del ctx
    if params.name != "build-stella-model":
        raise ValueError(f"Unknown prompt '{params.name}'")
    return build_model_prompt((params.arguments or {}).get("description"))


server = Server(
    "stella-mcp",
    version=__version__,
    on_list_tools=_on_list_tools,
    on_call_tool=_on_call_tool,
    on_list_resources=_on_list_resources,
    on_read_resource=_on_read_resource,
    on_list_prompts=_on_list_prompts,
    on_get_prompt=_on_get_prompt,
)


# Direct helpers remain useful to domain tests; they model legacy compatibility
# behavior while the low-level handlers above exercise the real wire boundary.
async def list_tools() -> list[Tool]:
    return build_tool_definitions()


async def list_resources() -> list[Resource]:
    workspace_id = _active_workspace_id()
    return list_all_resources(
        _workspace_store.list(workspace_id), workspace_id=workspace_id
    )


async def read_resource(uri: Any) -> list[TextResourceContents]:
    workspace_id = _active_workspace_id()
    content, mime_type = read_resource_content(
        str(uri),
        workspace_store=_workspace_store,
        legacy_models=(
            _workspace_store.list(workspace_id)
            if workspace_id == LEGACY_WORKSPACE_ID
            else ()
        ),
    )
    return [TextResourceContents(uri=str(uri), mime_type=mime_type, text=content)]


async def list_prompts() -> list[Prompt]:
    return list_prompt_definitions()


async def get_prompt(name: str, arguments: dict[str, str] | None) -> GetPromptResult:
    if name != "build-stella-model":
        raise ValueError(f"Unknown prompt '{name}'")
    return build_model_prompt((arguments or {}).get("description"))


async def run_server() -> None:
    """Run the dual-era stdio server."""
    async with stdio_server() as (read_stream, write_stream):
        await server.run(read_stream, write_stream, server.create_initialization_options())


def main() -> None:
    asyncio.run(run_server())


if __name__ == "__main__":
    main()
