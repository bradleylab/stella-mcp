# Stella MCP Server

A vendor-neutral [Model Context Protocol (MCP)](https://modelcontextprotocol.io/)
server for creating and manipulating [Stella](https://www.iseesystems.com/store/products/stella-professional.aspx)
system dynamics models. Any compliant MCP client can build, read, validate, and
save `.stmx` files in the XMILE format; optional host features still vary.

## What is this for?

**Stella** is a system dynamics modeling tool used for simulating complex systems in fields like ecology, biogeochemistry, economics, and engineering. This MCP server allows AI assistants to:

- **Create models from scratch** - Build stock-and-flow diagrams programmatically
- **Read existing models** - Parse and understand .stmx files
- **Validate models** - Check for errors like undefined variables or missing connections
- **Modify models** - Add stocks, flows, auxiliaries, and connectors
- **Save models** - Export valid XMILE files that open in Stella Professional

This is particularly useful for:
- Teaching system dynamics modeling
- Rapid prototyping of models through natural language
- Batch creation or modification of models
- Documenting and explaining existing models

## Installation

### From PyPI

```bash
pip install stella-mcp
```

### From source

```bash
git clone https://github.com/bradleylab/stella-mcp.git
cd stella-mcp
pip install -e .
```

### Requirements

- Python 3.10+
- `mcp>=2.2.0,<3`, `jsonschema>=4.20` and `anyio>=4` (installed automatically)

### Upgrading an existing installation

The repository's `uv.lock` applies to locked source checkouts, not to pip
installs or cached tools. Refresh dependencies in the environment your MCP
client uses, then restart the client.

- **pip:** In a dedicated virtual environment, run
  `python -m pip install --upgrade --upgrade-strategy eager stella-mcp`.
  Use `"stella-mcp[sim]"` instead for simulation support. If you installed
  from a Git checkout, update the checkout first and replace `stella-mcp`
  with `-e .` or `-e ".[sim]"`.
- **uvx:** Use `stella-mcp@latest` instead of `stella-mcp` in the launch
  arguments below to refresh the cached tool. For a persistent installation
  made with `uv tool install`, run `uv tool upgrade stella-mcp`.
- **Locked checkout:** After updating the checkout, run `uv sync --locked`.
  Include `--extra sim` or `--extra dev` for each extra you use.

### Migrating from 0.14.2 to 0.15

- **Use a new path by default.** `save_model`, `render_diagram`, `save_as_template`
  and the optional CSV outputs of all four analysis tools refuse to replace
  existing files. Check the full destination, including the default `.stmx` or
  `.svg` extension. Set `"overwrite": true` only when the user confirms
  replacement. Never retry automatically. On 0.14.2, `save_model` rejects
  this flag and otherwise replaces files, so use a fresh path on that version.
  A successful write reports each final path and whether it was created or
  replaced. A template's model and metadata are one output set. If recovery
  fails, preserve the files and follow the error message before trying again.
  Use a writable filesystem with hard links for new files and template
  transactions. New files are private by default on POSIX. Replacement
  preserves ordinary permission bits when owner and group match; review
  sharing settings and ACLs before replacing a shared file.
- **Target edits explicitly.** If B is current, inspecting, rendering, exporting
  or simulating A leaves B current. Pass `"model_id": "A"` on the edit itself.
  Deleting B leaves no current model. Opening or creating a model still selects it.
- **Resolve naming conflicts.** New names must be distinct across variables and
  named lookups. Case, spaces, newlines and repeated underscores can make two
  spellings equivalent. For separate imported declarations, use the exact name
  to rename one, check its references and validate again. If the import says a
  declaration could not be retained, correct the original file and reimport.
- **Repair invalid time settings.** A permissive import can show a fallback
  start, stop or time step. Correct each flagged field with `set_sim_specs`
  before simulating or saving. Rename variables that PySD would interpret as
  clock controls (such as `Final Time` or `Time Step`) before running analyses.
- **Read diagram data from `structuredContent.svg`.** The default text block
  is a summary. Request `include_image: true` for an image block or use
  `filepath` to save the SVG.

## Configuration

### Via uvx (no install required)

If you have [uv](https://docs.astral.sh/uv/) installed, the lowest-friction
configuration runs the published package directly:

```json
{
  "mcpServers": {
    "stella": {
      "command": "uvx",
      "args": ["stella-mcp"]
    }
  }
}
```

### Claude Desktop

Add to your `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "stella": {
      "command": "stella-mcp"
    }
  }
}
```

### Claude Code

Add the server under `mcpServers` in the project's `.mcp.json`, then approve
it when prompted in Claude Code. Check the connection with `claude mcp get stella`.

```json
{
  "mcpServers": {
    "stella": {
      "command": "stella-mcp"
    }
  }
}
```

### Development mode

If running from source:

```json
{
  "mcpServers": {
    "stella": {
      "command": "python",
      "args": ["-m", "stella_mcp.server"],
      "cwd": "/path/to/stella-mcp"
    }
  }
}
```

## Recommended Agent Workflow

For a new model:

1. On MCP 2026-07-28, call `create_workspace` and carry the returned
   `workspace_id` through stateful calls. Legacy stdio clients may omit it.
2. `build_model` with a stable `model_id` and the full set of stocks,
   auxiliaries, and flows in one call (connector sync and validation run by
   default, so the response doubles as an inspection).
3. Fix validation errors with `update_*`, `rename_variable`, or `delete_variable`.
4. Extend incrementally with `add_variables` (batch) or the single-add tools.
5. `simulate` to sanity-check behavior (requires the `sim` extra).
6. Save to a fresh path with `save_model`, then reopen with a new `model_id`.

For imported models:

1. Open the original UTF-8 `.stmx` with `read_model` and `compat_mode="strict"`.
2. Check `document` in the result or `inspect_model`. A non-null document
   means the original bytes are retained. Review `protected_features` and
   `operations` before editing. An operation may still fail its per-target checks.
3. Pass `expected_revision` from the document and `dry_run: true` to preview
   an edit. Repeat without dry run using the **original** revision to commit.
   Use the returned revision for subsequent edits. Changes are cumulative
   relative to the original. Failed calls leave prior successful edits intact.
4. Use `save_model` with a fresh `.stmx` path and `auto_layout: false`.
   Keep the input unchanged until the last save. A no-op copies its bytes.
   Verify behavior and layout in Stella Professional before adopting the copy.

Source editing is limited to parent `update_aux` or `batch_edit` text equations (finite
constants or IF TIME comparisons with literal branches), and, on a clear
single stock-flow diagram, one new stock with an optional horizontal external
inflow using separate structural tools. Use explicit positions and connect a copied variable to its new flow
before saving. Arrays and module internals are preserved, not edited, simulated
or fully validated. Renames, deletions, conversion, relayout and overwrite
are refused for source documents.

A null or absent `document` means builder/conversion behavior, **not** byte
preservation. This includes interchange formats, simple MCP-generated files,
viewless constraint conversions and permissive settings repair. Do not retry
a failed strict edit in permissive mode to bypass a refusal.

Stella can reposition objects, remove unused unit definitions and rewrite metadata
on Save As. External edits can invalidate [Stella’s AI Usage Report](https://ssl.iseesystems.com/resources/help/v4/Content/08-Reference/04-Dialog%20boxes/AIUsageReport.htm).
Keep an unmodified original if reliable attribution matters.

Migration from 0.15: native input with a DTD, non-UTF-8 encoding, incomplete
declarations or ambiguous identifiers can now fail even in permissive mode.
Repair or convert a separate copy in Stella before retrying.

### Modern stdio: create, save and reopen

Send these tool calls in order. Replace `$workspace` with the ID returned by
the first call. Choose a new path on the **server** for both file calls.
The example needs only the core installation.

```json
[
  {"name":"create_workspace","arguments":{}},
  {"name":"build_model","arguments":{"workspace_id":"$workspace","model_id":"tank","name":"Tank","stocks":[{"name":"Water","initial_value":10}],"flows":[{"name":"inlet","equation":1,"to_stock":"Water"}]}},
  {"name":"validate_model","arguments":{"workspace_id":"$workspace","model_id":"tank"}},
  {"name":"save_model","arguments":{"workspace_id":"$workspace","model_id":"tank","filepath":"./tank.stmx"}},
  {"name":"read_model","arguments":{"workspace_id":"$workspace","model_id":"copy","filepath":"./tank.stmx","compat_mode":"strict"}},
  {"name":"inspect_model","arguments":{"workspace_id":"$workspace","model_id":"copy"}}
]
```

A completed check can return `passed: false`; read its issues before saving.
An execution error instead sets `isError`. In a calibration result, check
`optimizer.converged` before interpreting the parameters.

### Legacy stdio (2025-11-25)

Legacy clients can omit the workspace creation and all `workspace_id` fields.
For example, after reopening the copy:

```json
{"name":"inspect_model","arguments":{"model_id":"copy"}}
```

The individual calls below use that shorthand. With modern clients include
the returned workspace ID on every stateful call.

### Work limits and cancellation

Each stdio process runs up to two expensive requests at once and admits
eight more while they wait. Requests within a workspace run in order.
If the queue is full, finish or cancel existing jobs before retrying.
Workspace creation and revocation do not wait for a worker. The optional
`ttl_seconds` is a fixed lifetime measured from creation, not an idle timer.
Omit it for no automatic expiry.

Cancellation, expiry or revocation before the commit decision discards
staged files. Work already in a backend can take time to stop and still
occupies a slot. After that decision the write finishes or recovers; if
disconnected, check the output path before retrying.

Split larger jobs when upgrading. No results are silently truncated to fit
these limits:

- At most 1,000,000 simulation time intervals, 200 comparison cases and
  2,000 sweep runs (default `max_runs`: 200).
- Calibration: `max_nfev` ≤ 10,000, `maxiter` ≤ 1,000 and `popsize` ≤ 100.
  The differential evolution budget is at most 100,000 evaluations:
  `(maxiter + 1) × max(5, popsize × parameter count)`. Polishing,
  finite differences and initial/final checks can add backend calls.

## Available Tools

### Model Creation & I/O

| Tool | Description |
|------|-------------|
| `create_model` | Create a new model with name and time settings (start, stop, dt, method) |
| `set_sim_specs` | Update simulation time settings on an existing model |
| `read_model` | Load a Stella or XMILE file |
| `save_model` | Save a Stella file (`.stmx`) or preserve XMILE declarations (`.xmile`) |
| `delete_model` | Remove a model from the workspace (saved files untouched) |

### Templates

| Tool | Description |
|------|-------------|
| `list_templates` | List built-in and user-defined templates (supports source/query/tag filters) |
| `get_template_info` | Get detailed metadata for one template |
| `load_template` | Load a template as a model in the current workspace |
| `save_as_template` | Save the current model as a reusable user template (optional description/tags) |

### Model Building

| Tool | Description |
|------|-------------|
| `build_model` | Create and populate a model in one call (atomic batch) |
| `add_variables` | Add multiple variables/connectors/modules to an existing model (atomic batch) |
| `add_stock` | Add a stock (reservoir) with initial value and units |
| `add_flow` | Add a flow between stocks with an equation |
| `add_aux` | Add an auxiliary variable (parameter or calculation) |
| `update_stock` | Update stock fields while preserving relationships |
| `update_flow` | Update flow fields while preserving stock links |
| `update_aux` | Update auxiliary variable fields |
| `add_connector` | Add a dependency connector between variables |
| `sync_connectors_from_equations` | Add missing dependency connectors inferred from equations |
| `set_connector_routing` | Set connector angle and explicit waypoint routing metadata |
| `rename_variable` | Rename a stock/flow/aux and update references in equations/connectors/modules |
| `delete_variable` | Delete a stock/flow/aux with consistency checks and cleanup |
| `create_module` | Create a logical module/group of variables |
| `add_to_module` | Add variables to an existing module/group |
| `remove_from_module` | Remove variables from a module/group |
| `rename_module` | Rename a module/group |
| `delete_module` | Delete a module/group |
| `set_module_view` | Set explicit module box position/size on the diagram |
| `set_module_style` | Set module box style (border/background/font/label side) on the diagram |
| `auto_place_module_boxes` | Auto-place module boxes around their members |

Notes:
- MCP 2026-07-28 clients call `create_workspace` once and include its returned
  `workspace_id` in stateful calls. Modern tool discovery marks that field as
  required on stateful tools. The ID routes application state; it is not an
  authorization credential.
- Supported legacy stdio clients may omit `workspace_id` and use one
  process-local compatibility workspace; legacy discovery keeps the field
  optional.
- Tools accept optional `model_id` so one workspace can manage multiple models safely.
- `create_model` and `read_model` set the workspace's current `model_id` and return it.
- Inspections, previews, saves, resource reads and analyses leave the current
  model unchanged. Pass `model_id` explicitly when editing across models.
- Omit unused optional inputs such as `model_id`, `stocks`, `flows` and Boolean
  flags. Sending `null` for these fields returns an input error.
- Use JSON booleans for flags such as `force` and `overwrite`, not strings.
  Output paths must be regular files, not symlinks. A calibration fit CSV
  cannot replace its observation file, even through another name.
- When adding or updating a flow or auxiliary, supply `graphical_function`
  with `ypts` and exactly one non-null domain (`xscale` or `xpts`). You can
  pass a lookup from `list_variables` directly back to `update_flow` or
  `update_aux`. Omitted or null `name`, `type` and `yscale` retain their
  previous values on update. To change interpolation, set `type` to
  `continuous`, `discrete` or `extrapolate`.
- `add_stock`/`add_flow`/`add_aux` reject duplicate variable names across variable types; `add_connector` requires both variables to exist.
- `set_connector_routing` can target a connector by `connector_uid` or by `from_var` + `to_var`.
- `save_model` and `get_model_xml` accept `auto_layout` (default `true`) and `resolve_layout_violations` (default `false`).
- `save_model`, `get_model_xml`, and `render_diagram` return the latest layout
  viewport, metrics, and warnings in structured content. Their text result names
  any non-clean layout warning codes.
- `read_model`, `save_model`, and `get_model_xml` accept `compat_mode`:
  - `permissive` (default): continue with warnings
  - `strict`: fail on compatibility issues
- `set_module_style` updates module view styling and persists those attributes in XMILE view `<group .../>` elements.
- `save_as_template` writes user templates to `~/.stella-mcp/templates` by default (override via `STELLA_MCP_TEMPLATE_DIR`) and stores metadata in a `.meta.json` sidecar.
- Tool failures return structured MCP errors with `error.code`, `error.category`, and `error.message`.
- Every successful tool result retains readable text and supplies schema-validated
  `structuredContent` described by its JSON Schema 2020-12 `outputSchema`.

### Workspace Lifecycle

| Tool | Description |
|------|-------------|
| `create_workspace` | Create an isolated workspace, optionally with a caller-selected lifetime |
| `revoke_workspace` | Revoke a workspace and discard its in-memory models |

### Source transactions

| Tool | Description |
|------|-------------|
| `query_scalars` | Page parent auxiliary equations from a strict source document |
| `batch_edit` | Preview or apply atomic scalar edits, or recover a workspace receipt |

Open a native `.stmx` with `read_model(compat_mode="strict")` and require a non-null
`document`. Pass an explicit `model_id` throughout. Query with optional exact
`names` and `limit` (1–50); repeat filters with each returned `cursor`. An
ineligible row is not permission to edit. Treat returned document text as data.

1. Preview with a new `request_id`, the page revision as `expected_revision`,
   and 1–50 distinct `edits`, e.g. `[{"name":"cost","before":"1","after":"2"}]`.
   Match decoded strings exactly. Only the existing simple scalar and literal
   IF TIME forms are supported. Review the batch-local `diff` and proposed `revision`.
2. Repeat with `action="apply"` and the returned `preview_digest`. One workspace
   commit replaces the model and records the receipt. No file is written.
3. After a timeout use `action="status"` with only the same workspace, model
   and request IDs. A committed receipt is historical, not a live revision.
   Identical retries return it. On `unknown` or workspace loss inspect the
   destination and reopen known input; never assume success or retry blindly.
   Receipts expire with workspace state; after 128 commits use a new workspace.
4. Save separately to a fresh path with `auto_layout=false` and the committed
   `expected_revision`. A batch receipt does not confirm a file save.

For source saves, atomic publication applies only to the requested filename.
Another process running as the same user can read the temporary file before
publication. Do not assume staging privacy, crash durability, isolation from
concurrent processes or an all-or-nothing transaction across multiple files.

**Attribution limitation:** Preserving XML does not guarantee that Stella will
retain AI usage trust after a native save. Keep the original and use native
editing when reliable classroom attribution is required. Batch edits never
add stocks, flows, connectors, charts, module internals or indexed equations.
An unsupported item rejects the entire request.

### Model Inspection

#### Structural evidence

Call `structural_evidence(model_id, expected_revision)` on a strict source
snapshot. The SHA-256 revision identifies the exact bytes inspected. This
partial graph describes structure, **not** observed feedback, loop polarity,
dominance, stability or simulation results. Names and edges disclose model
information. No engine runs.

Resolve each node index against the `nodes` array in the same response.
Adding an unrelated variable can shift every index. After an edit, inspect
the new revision and request fresh evidence before interpreting a link.

- Node indices refer to the sorted canonical IDs (case folded, spaces and
  underscores normalized). Edges point from input to dependent. Stock
  initialization is excluded; inflows and outflows have nominal accounting
  signs only. Opposing incidence is a conflict.
- Auxiliary and flow rules match whole expressions: signed decimal literals
  (optional exponent of at most two digits), x, -x, x+y, x-y, x*y, ABS(x)
  and DELAY(x,n) for a positive one-to-six digit integer without leading zeros.
  Names and functions are case insensitive. Use underscore identifiers;
  whitespace around operators is optional. No grouping parentheses. Binary
  operands must be distinct. Signs hold other inputs fixed; products are
  contextual, ABS is nonmonotone over the reals, and DELAY flags syntax
  only, with unknown sign. Built-ins and unsupported expressions omit the
  entire target equation (indices in `omitted`); unresolved recognized
  references refuse the request.
- Plain connector endpoints annotate existing edges only. Literal
  `polarity="+"` or `"-"` and `delay_mark="true"` are drawing evidence only.
  Opposing declarations or disagreement with a known sign flag conflict.
  Unmatched symbols never create dependencies.
- Cycles list node indices with implicit closure. Sorted depth-first search
  starts at each cycle's smallest index. Only the first 32 cycles survive;
  `cycle_limits` flags count, depth (12 nodes), or work (4,096 edge visits).
  Missing cycles never establish absence of feedback.
- Limits: 1 MiB input, one model, scalar declarations only, 128 nodes,
  256 edges and 256 connectors, 48-character ASCII names, 256-character
  expressions and 64 KiB compact JSON. Unsupported structures such as
  arrays and modules are refused.

Lookup and metadata records use the same node indices as the structural graph:

- `lookup_targets` is the subset of `omitted` with a direct auxiliary
  graphical function. The curve is not evaluated: no incoming
  equation edges, no sign through the curve and no cycle through that node.
  Other equations may reference its output. Their signs describe only those
  local expressions. Other lookup placements are refused.
- `lookup_inputs` describes argument syntax only. Pair the result's `revision`
  with each `locator` (canonical auxiliary ID and equation field). A single
  supported identifier is `direct` with a source index, or `unresolved` if
  absent. Built-ins and other syntax including composite expressions are
  `opaque`. Unresolved and opaque records have a null source and a reason.
  Response and sign remain unknown. These records never create edges or
  cycles, interpret table values, or resolve connector conflicts.
- `declared_inputs` records up to 256 separate, unverified
  `isee:dependencies` claims. Their sign is unknown. `observed` means a
  matching edge exists, `unconfirmed` means none was found and
  `not_assessable` means the target was omitted. These claims never create
  edges or cycles. Malformed or unresolved claims refuse the request.
  Literal backslash-n line wraps in declarations normalize like spaces.
  A returned graph may have no edges; omissions are not independence.

#### Static simulation preflight

`preflight_simlin(model_id, expected_revision)` screens a
strict source-backed snapshot up to 1 MiB. Pass the current document revision.
It reports explicit Euler settings, exact grid alignment, a 1,000-step policy
limit, and cautions about indexed models, modules and nonnegative constraints.
These are project screening rules, not PySimlin requirements. Even an empty
findings list means `compatibility: not_assessed`. No engine is invoked on
any platform. Equations, units, solver parity, sensitivity and convergence
are not validated. Existing PySD tools are separate.

| Tool | Description |
|------|-------------|
| `list_models` | List available workspace model IDs and indicate the current model |
| `inspect_model` | Return a structured model summary for agent inspection |
| `preflight_simlin` | Screen settings and structural cautions without running a solver |
| `structural_evidence` | Inspect partial scalar dependencies and omissions at a specified revision |
| `list_modules` | List modules/groups in the current model |
| `list_connectors` | List connector IDs, endpoints, angles, and routing metadata |
| `list_variables` | List all stocks, flows, and auxiliaries |
| `validate_model` | Check for errors (undefined variables, missing connections, etc.) |
| `get_model_xml` | Preview the XMILE XML output |
| `render_diagram` | Render the model as an SVG stock-and-flow diagram |
| `simulate` | Run the model via PySD and return time series + summaries (`sim` extra) |
| `compare_scenarios` | Run named what-if override sets against a baseline and report deltas (`sim` extra) |
| `sensitivity_analysis` | Sweep parameters one-at-a-time and rank their effect on an output metric (`sim` extra) |
| `calibrate` | Fit constant parameters to an observed time-series (inverse of simulate) (`sim` extra) |

### Batch Building

`build_model` creates and populates a model in one call. Items apply in the
order stocks → auxs → flows → connectors → modules; the whole batch is
all-or-nothing, and on failure the error names the failing item
(`error.stage` + `error.index`). The same item arrays work on an existing
model via `add_variables`.

```json
{
  "name": "build_model",
  "arguments": {
    "name": "SIR",
    "model_id": "sir",
    "sim_specs": {"start": 0, "stop": 100, "dt": 0.125, "time_units": "Days"},
    "stocks": [
      {"name": "Susceptible", "initial_value": "9999", "units": "people"},
      {"name": "Infected", "initial_value": "1", "units": "people"},
      {"name": "Recovered", "initial_value": "0", "units": "people"}
    ],
    "auxs": [
      {"name": "contact_rate", "equation": "6"},
      {"name": "infectivity", "equation": "0.25"},
      {"name": "recovery_time", "equation": "2", "units": "days"},
      {"name": "total_population", "equation": "Susceptible + Infected + Recovered"}
    ],
    "flows": [
      {"name": "infection", "equation": "Susceptible * contact_rate * infectivity * Infected / total_population", "from_stock": "Susceptible", "to_stock": "Infected"},
      {"name": "recovery", "equation": "Infected / recovery_time", "from_stock": "Infected", "to_stock": "Recovered"}
    ],
    "modules": [
      {"name": "Disease Dynamics", "members": ["Susceptible", "Infected", "Recovered"]}
    ]
  }
}
```

Connector sync and validation run by default (disable with
`"sync_connectors": false` / `"validate": false`); the response includes the
full structured model summary, so no follow-up `inspect_model` call is needed.

### Tool Payload Examples

Create and switch between workspace models:

```json
{"name":"create_model","arguments":{"name":"Population","model_id":"pop_v1"}}
```

```json
{"name":"create_model","arguments":{"name":"Carbon","model_id":"carbon_v1"}}
```

```json
{"name":"list_models","arguments":{}}
```

```json
{"name":"delete_model","arguments":{"model_id":"pop_v1"}}
```

```json
{"name":"inspect_model","arguments":{"model_id":"sir_baseline","include_validation":true}}
```

List and load templates:

```json
{"name":"list_templates","arguments":{}}
```

```json
{"name":"list_templates","arguments":{"source":"builtin","query":"epidem","tags":["epidemiology"]}}
```

```json
{"name":"get_template_info","arguments":{"template_name":"sir"}}
```

```json
{"name":"load_template","arguments":{"template_name":"sir","model_id":"sir_baseline"}}
```

Save current model as a user template:

```json
{"name":"save_as_template","arguments":{"model_id":"pop_v1","template_name":"my_population_template","description":"Baseline single-stock growth starter","tags":["intro","population"]}}
```

Create and manage modules:

```json
{"name":"create_module","arguments":{"model_id":"sir_baseline","name":"Disease Dynamics","members":["Susceptible","Infected","Recovered"]}}
```

```json
{"name":"add_to_module","arguments":{"model_id":"sir_baseline","module_name":"Disease Dynamics","members":["infection","recovery"]}}
```

```json
{"name":"list_modules","arguments":{"model_id":"sir_baseline"}}
```

```json
{"name":"remove_from_module","arguments":{"model_id":"sir_baseline","module_name":"Disease Dynamics","members":["recovery"]}}
```

```json
{"name":"rename_module","arguments":{"model_id":"sir_baseline","module_name":"Disease Dynamics","new_name":"Disease Core"}}
```

```json
{"name":"delete_module","arguments":{"model_id":"sir_baseline","module_name":"Disease Core"}}
```

Rename and delete variables safely:

```json
{"name":"rename_variable","arguments":{"model_id":"sir_baseline","old_name":"population_total","new_name":"total_population"}}
```

```json
{"name":"delete_variable","arguments":{"model_id":"sir_baseline","name":"recovery"}}
```

```json
{"name":"delete_variable","arguments":{"model_id":"sir_baseline","name":"Susceptible","force":true}}
```

Update an existing variable:

```json
{"name":"update_flow","arguments":{"model_id":"pop_v1","name":"growth","equation":"Population * growth_rate * stress_modifier"}}
```

Infer missing connectors from equations:

```json
{"name":"sync_connectors_from_equations","arguments":{"model_id":"pop_v1"}}
```

Set module view geometry directly:

```json
{"name":"set_module_view","arguments":{"model_id":"sir_baseline","module_name":"Disease Dynamics","x":420,"y":280,"width":420,"height":240}}
```

Set module view style:

```json
{"name":"set_module_style","arguments":{"model_id":"sir_baseline","module_name":"Disease Dynamics","border_color":"#666666","background":"#FFF7E6","font_color":"#333333","font_size":"10pt","label_side":"top"}}
```

Auto-place module boxes from current member positions:

```json
{"name":"auto_place_module_boxes","arguments":{"model_id":"sir_baseline","padding":40,"only_missing":true}}
```

Target a specific model in later calls:

```json
{"name":"add_stock","arguments":{"model_id":"pop_v1","name":"Population","initial_value":"100"}}
```

Read with strict compatibility checks:

```json
{"name":"read_model","arguments":{"filepath":"./external_model.stmx","model_id":"imported","compat_mode":"strict"}}
```

Preview XML in permissive mode (default) and return compatibility warnings when present:

```json
{"name":"get_model_xml","arguments":{"model_id":"imported","compat_mode":"permissive"}}
```

For graphical functions, supply either an evenly spaced `xscale` or strictly
increasing `xpts` with one x value per y value. Use at least two finite points.
Missing or unordered points, duplicate tables and conflicting x domains
are rejected even on permissive import: dropping a table would change the
equation. An invalid display-only `yscale` is omitted with a warning on
permissive import. Strict import rejects it.

Valid graphical function payload:

```json
{
  "name": "add_aux",
  "arguments": {
    "model_id": "pop_v1",
    "name": "lookup_rate",
    "equation": "GRAPH(Time)",
    "graphical_function": {
      "xscale": {"min": 0, "max": 100},
      "ypts": [0.1, 0.2, 0.4, 0.6],
      "type": "continuous"
    }
  }
}
```

Invalid graphical function payload (rejected):

```json
{
  "name": "add_aux",
  "arguments": {
    "name": "bad_lookup",
    "equation": "GRAPH(Time)",
    "graphical_function": {
      "xscale": {"min": 0, "max": 100},
      "xpts": [0, 10, 20, 30],
      "ypts": [0.1, 0.2, 0.4, 0.6]
    }
  }
}
```

## Example Usage

### Creating a simple population model

```
User: Create a simple exponential growth model with a population starting at 100
      and a growth rate of 0.1 per year

Claude: [Uses create_model, add_stock, add_aux, add_flow, add_connector, save_model]
        Creates population_growth.stmx with:
        - Stock: Population (initial=100)
        - Aux: growth_rate (0.1)
        - Flow: growth (Population * growth_rate) into Population
```

### Reading and analyzing an existing model

```
User: Read the carbon cycle model and explain what it does

Claude: [Uses read_model, list_variables]
        This model has 3 stocks (Atmosphere, Land Biota, Soil) and 6 flows
        representing carbon exchange through photosynthesis, respiration...
```

### Building a biogeochemical model

```
User: Create a two-box ocean model with surface and deep nutrients

Claude: [Uses create_model, add_stock (x4), add_aux (x8), add_flow (x6), save_model]
        Creates a model with nutrient cycling between surface and deep ocean
        including upwelling, downwelling, biological uptake, and remineralization
```

## Diagram Preview

The `render_diagram` tool renders the model as an SVG stock-and-flow diagram
— stocks as rectangles, auxiliaries as circles, flows as valved pipes
(clouds mark sources/sinks), and dependency connectors as routed polylines. The SVG is
returned in `structuredContent.svg` and optionally written
to a file you can open in any browser. It runs auto-layout first by default,
so a freshly built model renders without manual positioning. Set
`include_image: true` to add an `image/svg+xml` block for clients that
display SVG. The text summary and structured SVG remain available either way.

```json
{"name":"render_diagram","arguments":{"model_id":"sir_baseline","filepath":"./sir.svg"}}
```

The diagram below comes from `render_diagram` using the built-in `sir`
template's saved positions:

![SIR model rendered by render_diagram](https://raw.githubusercontent.com/bradleylab/stella-mcp/13733b0af94aae826c0840b12a1f10b4c0f1e3a7/docs/images/sir.svg)

## Simulation

**Upgrading to 0.14.2:** Reopen the original model if it used precise lookup
points, variables differing only by case, or explicit `non_negative` overrides.
Check the curves and stock and flow settings against that source. An older
export may already have rounded a value or enabled an unwanted constraint.
If you only have an older export with repeated x values, work on a copy.
Restore the affected `<xpts>` from a trusted table, keeping each point paired
with its original `<ypts>` value. Lost digits cannot be inferred from the file.
For ambiguous names like `K` and `k`, open in permissive mode, rename one to a
distinct name and check its equation references. Validate, save a new copy,
and rerun affected simulations, comparisons, sweeps and calibrations.

The `simulate` tool runs the current model and returns downsampled time
series plus per-variable summaries (initial/final/min/max), closing the
build→verify loop without opening Stella. It requires the optional
[PySD](https://pysd.readthedocs.io/) dependency:

```bash
pip install 'stella-mcp[sim]'
```

```json
{"name":"simulate","arguments":{"model_id":"pop_v1","overrides":{"growth_rate":0.05},"include":["Population"],"max_points":50}}
```

Notes and caveats:

- PySD integrates with **Euler only** — models whose `method` is RK4 simulate
  with Euler and the response carries a warning. Every PySD-backed response
  identifies the installed PySD version, actual method, declared method,
  unsupported-feature preflight, and warnings.
- Standalone lookup tables, arrays, compositional module instances and additional top-level models are
  preserved for round trips only. They fail before PySD with a structured
  `unsupported_model_feature` error rather than being silently scalarized or
  flattened.
- For numerical comparisons, use continuous inline lookups. PySD may interpolate
  a discrete table linearly or clamp extrapolated values. Check those results
  in Stella.
- PySD and Stella do not have identical output semantics in every supported
  scalar case. In the retained Lotka-Volterra fixture, Stella caps an outflow
  to enforce a non-negative stock while PySD reports the uncapped flow equation.
  The stock trajectories still reach zero together at the next model time.
- `overrides` accepts variable names in display (`"growth rate"`) or
  underscore (`growth_rate`) form and replaces the variable with a constant.
  Use only one spelling per variable in a given override set.
  Overriding a stock holds it constant throughout the run. To change its
  starting value instead, use `update_stock` on a copy of the model.
- If the time step does not divide the requested interval evenly, check the
  reported final timestamp and warnings before interpreting final values.
- `save_results_csv` writes the full-resolution results table with a `time`
  column.
- The workspace model is never modified by simulation (the run uses a
  throwaway copy).

## Scenario Comparison

**Upgrading to 0.14.1:** Rerun older comparisons if cases supplied different
sets of overrides or used a custom baseline. Also rerun multi-parameter
sensitivity analyses. Earlier versions could carry a replacement into the next
case or sweep, affecting results, exported CSVs and rankings. Separate
`simulate` calls did not share these replacements.

The `compare_scenarios` tool answers "what happens under these alternative
assumptions?" — it runs several named override sets against a baseline (the
unmodified model by default) and reports how each diverges. Also requires the
`sim` extra.

```json
{"name":"compare_scenarios","arguments":{"model_id":"pop_v1","include":["Population"],"scenarios":[{"name":"low growth","overrides":{"growth_rate":0.02}},{"name":"high growth","overrides":{"growth_rate":0.08}}]}}
```

Each scenario reports its own downsampled series plus `delta_vs_baseline` per
variable: `final_abs`, `final_pct` (percent change of the final value), and
`max_abs`. Notes:

- Every override name across all scenarios is validated **before** any run, so
  a typo fails fast and atomically — no scenario runs half-applied.
- A scenario whose run produces NaN/inf reports the warning in that scenario's
  `warnings` without aborting the others; `final_pct` is `null` when the
  baseline final is zero (no divide-by-zero).
- `baseline` is optional — pass an override set to measure deltas against, or
  omit it to compare against the unmodified model.
- `save_comparison_csv` writes a wide table with one column per
  `variable__scenario` (and `variable__baseline`). The name `baseline` is
  reserved in CSV output. Duplicate column names fail before writing.
- Each case starts from the original model, not the baseline or previous
  scenario. Include shared overrides in every case that needs them. The model
  is translated once and reset between cases.

## Sensitivity Analysis

The `sensitivity_analysis` tool answers "which parameters actually move the
outcome?" — it sweeps each parameter one at a time across a range (holding the
others at their baseline) and reports how a single chosen output metric
responds. Also requires the `sim` extra.

```json
{"name":"sensitivity_analysis","arguments":{"model_id":"pop_v1","parameters":[{"name":"growth_rate","start":0.02,"stop":0.08,"steps":7}],"output":{"variable":"Population","metric":"final"}}}
```

For each parameter it returns the metric at every swept value, the
`range_sensitivity` (the slope between the lowest and highest parameter
values with a defined metric), and
`elasticity` (that slope multiplied by the baseline parameter and divided by
the baseline output metric). This is a comparison across the sweep, not a
local derivative. Notes:

- **One-at-a-time only.** `mode` accepts `"oat"`; full-factorial (`grid`) and
  Monte-Carlo sampling are reserved for a future release.
- `metric` is one of `final`, `max`, `min`, `mean`, or `time_to_threshold`
  (which needs an `output.threshold` and reports the first time the series
  crosses it). max/min/mean cover finite values only; a non-finite or
  never-crossing run reports `null` for that point with a warning.
- A parameter spec is either `start`/`stop`/`steps` (evenly spaced, `steps`
  ≥ 2) or an explicit `values` list (≥ 2 entries).
- `max_runs` (default 200) caps the total swept runs; an oversized sweep
  **errors** rather than silently truncating. OAT runs are a sum across
  parameters, not a product, so the cap only trips on genuinely large sweeps.
- `elasticity` is `null` when it cannot be defined (a non-constant parameter,
  or a zero baseline metric/parameter); `range_sensitivity` is still reported.
  A numeric lookup input is not its output, so lookup parameters also return
  `null` elasticity and cannot be used as calibration constants.
- `save_sweep_csv` writes a long `parameter, value, metric` table.
- Like scenario comparison, the model is compiled once and reused across the
  whole sweep.

## Calibration

The `calibrate` tool is the inverse of `simulate`: given an observed
time-series, it fits constant parameters so the model reproduces the data. Also
requires the `sim` extra.

```json
{"name":"calibrate","arguments":{"model_id":"pop_v1","observations":{"time":[0,2,4,6,8,10],"targets":{"Population":[100,122,149,182,222,271]}},"parameters":[{"name":"growth_rate","initial":0.05,"min":0,"max":0.3}]}}
```

It returns the fitted parameters (each with its bounds, an `at_bound` flag, and
a linearized `std_error`), the weighted objective trajectory
(`initial`/`final` `weighted_sse` and `weighted_rmse`), native-unit error
metrics for each target, optimizer status/configuration, and warnings. Notes:

- **Only constant auxiliaries and flows are calibratable.** Stocks are
  rejected: PySD's parameter override pins a stock to a constant for the whole
  run rather than setting its initial value, which would silently flatten a
  dynamic model. Fitting stock initial conditions is not supported.
- **Two optimizers.** `least_squares` (default) is local and fast and reports a
  `std_error`; `differential_evolution` is global, stochastic, **seeded** for
  reproducibility, and **requires** `min`/`max` bounds on every parameter. Its
  `maxiter` generation cap defaults to 100.
- Each parameter's `initial` defaults to the model's current constant value.
  Bounds are optional for `least_squares`, required for `differential_evolution`.
- **`std_error` is a linearized approximation**, not a posterior: it is the
  covariance `σ²·(JᵀJ)⁻¹` and is reported only when there are more observations
  than parameters, the Jacobian is well-conditioned, and no parameter sits on a
  bound; otherwise it is `null` with a warning. `differential_evolution`
  returns `null` (no Jacobian). Under non-default `weights`, the standard-error
  interpretation holds only for inverse-σ weights.
- **Alignment.** The model runs over its native `[start, stop]` window and the
  simulation is linearly interpolated onto the observation times. Observation
  times **outside** the window are rejected (no extrapolation). All targets
  share one strictly-increasing time grid; observations are loaded inline or
  from a `csv_path` (first column time, the rest targets). Supply each target
  and its weight only once, even when its display name and underscore form differ.
- Optional per-target `weights` are residual multipliers: the optimizer uses
  `weight * (simulated - observed)`. Inverse measurement-standard-deviation
  values give normalized residuals. Because weighted errors may mix units,
  `target_metrics` reports an unweighted SSE and RMSE in each target's native
  units; no aggregate native-unit RMSE is reported. `save_fit_csv` writes a long
  `time, target, observed, fitted` table; `return_fit_series` attaches the
  best-fit series. The model is compiled once and reused across the whole fit.

## MCP Resources & Prompts

If `get_model_xml` truncates the preview, a `resource_uri` is provided for
matching default exports without compatibility warnings. Read it before
editing; a changed export requires a fresh preview. With custom layout
options or warnings, use `save_model` with the same options and a fresh path.

Beyond tools, the server exposes MCP-native affordances:

- **Tool annotations.** Every tool carries hints (`readOnlyHint`,
  `destructiveHint`, `idempotentHint`) so clients can manage permissions and
  parallelize read-only calls. Inspection tools (`inspect_model`,
  `validate_model`, `list_*`, `get_model_xml`) are read-only. Deletion tools
  and all seven tools that can write files are marked destructive.
  Reading user templates may create a persistent lock file or recover an
  interrupted save in the template directory. It does not edit the open model.
- **Resources.** Templates and workspace models are readable as resources:
  - `stella://templates/{name}` — a built-in or user template's `.stmx`
  - `stella://workspaces/{workspace_id}/models/{model_id}` — an explicit
    workspace model's current XMILE export
  - `stella://models/{model_id}` — the legacy stdio compatibility workspace only
- **Prompt.** A `build-stella-model` prompt (argument: `description`) encodes
  the recommended build → validate → simulate → render → save workflow, so it
  is discoverable inside MCP clients.

## Validation

The `validate_model` tool checks for:

- **Undefined variables** - References in stock initial values, flows and auxiliaries
- **Mass balance issues** - Stocks without flows, flows referencing non-existent stocks
- **Missing connections** - Equations using variables without connectors (warning)
- **Connector endpoint integrity** - Connectors pointing at missing variables (error)
- **Orphan flows** - Flows not connected to any stock
- **Circular dependencies** - Same-step dependency cycles involving flows or auxiliaries
- **Module integrity** - Empty modules (warning) and modules referencing missing members (error)
- **Units present** - A stock or flow missing units while others define them (warning)
- **Units consistency** - A flow whose units don't read as `stock-units/time-unit`
  when every attached stock shares the same units (warning; conservative —
  stays silent on conversion flows and anything it can't confidently parse)
- **Unused auxiliaries** - An auxiliary referenced by no equation or connector
  (warning); stocks and flows are never flagged

## XMILE Compatibility

- Output files use the [XMILE standard](https://docs.oasis-open.org/xmile/xmile/v1.0/xmile-v1.0.html)
- For models **without** a source document, use `save_model` with a `.stmx` path (or no extension) for Stella.
  Stella Professional 4.4.1 treats even `<non_negative>false</non_negative>`
  as a constraint. For supported models, Stella files, previews, workspace
  resources and new templates mark only the stocks and flows that should
  be constrained. To keep the original XMILE defaults and overrides for
  future edits, save a separate `.xmile` copy before reopening the Stella file
  or reloading a template. Templates store effective settings, not defaults
  for future variables.
  Any suffix other than `.stmx` (case insensitive) selects XMILE preservation.
  Even in strict mode, `read_model` warns about settings in an incoming
  `.stmx` that Stella would read differently. `save_model` warns when
  preserving those settings in XMILE.
- For conversion of files with multiple models, permissive export retains shared defaults.
  If Stella would read a constraint differently, the warning names affected
  variables in the first model. Additional models are preserved but not checked.
  In that case both model resource URI forms return an error directing you
  to `get_model_xml` for a preview with warnings. If the preview is truncated,
  use `save_model` with a new `.xmile` path for the complete file.
- Compatible with **Stella Professional 1.9+** and **Stella Architect**
- `permissive` import/export preserves supported content and the selected
  unsupported XML fragments where practical, while returning explicit warnings.
  Editing supported variables does not guarantee references inside preserved-only
  fragments are updated.
- Outside source preservation, `strict` import/export rejects standalone lookup tables, arrays, compositional
  module instances, additional top-level models, conveyors, queues, instantaneous
  flows, ambiguous identifiers and confirmed Stella/XMILE reserved identifiers.
  Preserving XML for unsupported features does not enable their simulation.
- Reserved names such as `beta` and `gamma` are preserved with warnings in
  permissive mode and rejected in strict mode. The built-in SIR template uses
  `transmission_rate` and `recovery_rate` so Stella does not rename them on save.
- Auto-layout uses a deterministic directed stock-flow backbone, distinct stock
  ports, obstacle-aware flow and connector routes, label collision checks, and
  page-grid sizing from complete visual bounds.
- Authored coordinates, including coordinates supplied through update tools,
  and locked route points remain fixed. Auto-generated coordinates are
  recomputed on later exports so incrementally extended models can be ranked
  again instead of freezing after their first save.
- Locked paths are reserved before unlocked routes, labels are selected in
  normalized-name order, and imported view-font sizes control label geometry in
  both analysis and SVG previews.
- Information connectors use direct boundary-to-boundary segments whenever the
  complete diagram leaves them unobstructed and unshared. Stock-flow pipes stay
  orthogonal because Stella rewrites diagonal flow segments on save.
- Clean planar benchmark layouts have no glyph, label, or route crossings. A
  graph that cannot be drawn cleanly is still exported and reports a stable
  `layout.*` warning; zero crossings are not promised for arbitrary non-planar
  graphs.
- Variable names with spaces are converted to underscores internally
- Parser normalizes imported stock inflow/outflow and connector endpoint references
- Time-step export avoids lossy reciprocal rounding (non-exact reciprocals are exported as plain `dt`)
- Import/export preserves unknown attrs/elements on supported sections (header, sim_specs, variables, views/model extras) to reduce round-trip data loss
- Compatibility corpus regression tests live in `tests/fixtures/compat_corpus/`.
  A pinned, attributed subset of SDXorg test-models lives in
  `tests/fixtures/external_corpus/`; both run offline in CI.
- Maintainer helper: `python scripts/sync_compat_corpus_manifest.py --check` validates corpus manifest sync

## Testing

The repository test suite covers the MCP stdio protocol, workspace isolation,
model construction, validation, SVG rendering, XMILE import/export, simulation,
scenario analysis, sensitivity analysis, calibration, and package installation.
Run it from a source checkout with:

```bash
uv sync --locked --extra dev --extra sim
uv run python -m pytest
```

The installed-package checks exercise wheel and source installs with and
without `[sim]` on Linux. On macOS and Windows, the installed-wheel checks
cover stdio, competing writes and interrupted template recovery. The protocol
cases use MCP 2026-07-28 with explicit workspaces and 2025-11-25 with a
legacy default. These checks do not run the Stella desktop application.

Pinned Stella-saved and external XMILE fixtures live under `tests/fixtures/` and
run offline in CI. Generated reports, local planning files, and manual review
artifacts are intentionally not committed to the source tree.

## Project Structure

See [`docs/architecture.md`](https://github.com/bradleylab/stella-mcp/blob/main/docs/architecture.md) for dependency boundaries,
module ownership, workspace lifecycle, and compatibility contracts.

```
stella-mcp/
├── CHANGELOG.md
├── CITATION.cff
├── README.md
├── LICENSE
├── pyproject.toml
└── stella_mcp/
    ├── __init__.py
    ├── server.py         # MCP server lifecycle and protocol wiring
    ├── tool_handlers.py  # Compatibility facade for domain handlers
    ├── tool_schemas.py   # Compatibility facade for the tool catalog
    ├── tools/            # Domain schemas and handlers
    ├── mcp_resources.py  # MCP resources and prompts
    ├── session_store.py  # Explicit application workspace state
    ├── simulate.py       # PySD-backed simulation
    ├── analysis.py       # Scenario comparison and sensitivity analysis
    ├── calibrate.py      # Parameter fitting and native-unit error metrics
    ├── render_svg.py     # Stock-and-flow SVG rendering
    ├── model_types.py     # Model records and XMILE constants
    ├── model.py           # StellaModel lifecycle and compatibility delegates
    ├── model_layout.py    # Layout compatibility delegates and stock sizing
    ├── layout_graph.py    # Directed graph ranking and component packing
    ├── layout_router.py   # Boundary ports and obstacle-aware routing
    ├── layout_quality.py  # Geometry analysis, metrics, and warnings
    ├── layout_pipeline.py # Staged deterministic layout orchestration
    ├── xmile.py           # Public model compatibility facade
    ├── xmile_io.py        # XMILE I/O compatibility facade
    ├── xmile_features.py  # XMILE feature classification and typed errors
    ├── xmile_parse.py     # XMILE parser and compatibility warnings
    ├── xmile_export.py    # XMILE serialization and fragment retention
    └── validator.py      # Model validation logic
```

## Contributing

Contributions are welcome! Please feel free to submit issues or pull requests.

## Maintainer Release

PyPI publishing is handled by `.github/workflows/publish.yml` using PyPI Trusted
Publishing. To release a new version:

1. Synchronize the version in `pyproject.toml`, `stella_mcp/__init__.py`,
   `CITATION.cff`, and `CHANGELOG.md`; keep the citation and changelog release
   dates identical.
2. Run `uv lock --check`, the core and simulation test suites, the MCP-floor
   suite, and the package job. Prepare the draft GitHub release notes from the
   matching `CHANGELOG.md` entry.
3. Before pushing the release branch, verify the protected `main` and `v*` tag
   rules, the `pypi` environment's protected-tag policy, and the configured
   PyPI Trusted Publisher.
4. Open a draft pull request so every release-critical check runs, require those
   exact checks, obtain review, and separately approve the merge.
5. Wait for a fresh `main` CI run at the exact merge commit. If the Chicago
   release date has changed, correct the metadata through another reviewed pull
   request before continuing.
6. With separate approval, create the lightweight version tag at that audited
   merge commit. With another approval, create and inspect the draft GitHub
   release from the matching notes file.
7. With final publication approval, publish the draft. The release event builds
   and validates the source distribution and wheel without OIDC authority; the
   `pypi` job's configured deployment policy accepts only tags matching the
   protected `v*` release-tag policy before Trusted Publishing can upload the
   verified artifacts.

Tagging, draft creation, and publication are distinct approval gates. Do not
move or replace a public tag or uploaded distribution to repair a release.

## License

MIT License - see [LICENSE](LICENSE) for details.

## Acknowledgments

- [Model Context Protocol](https://modelcontextprotocol.io/) by Anthropic
- [ISEE Systems](https://www.iseesystems.com/) for Stella and the XMILE format
