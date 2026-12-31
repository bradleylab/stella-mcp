# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.19.0] - 2026-12-31

### Read-only inspection of existing Stella documents

- `preflight_simlin` screens simulation settings and flags structural
  cautions. It does not run a solver or establish compatibility.
- `structural_evidence` returns a bounded, partial graph for supported
  scalar documents. It separates equation dependencies, stock-flow
  connections, declarations and drawing annotations. Lookup arguments
  can be direct, unresolved or opaque; no curve response is inferred.

Both tools require the current source revision. The graph excludes modules
and arrays. Empty or truncated results cannot rule out feedback. Neither
tool measures loop dominance or changes the existing optional PySD tools.

## [0.17.0] - 2026-12-30

### Editing existing Stella documents

- `query_scalars` pages selected parent auxiliaries from strict source documents.
- `batch_edit` previews up to 50 scalar equation replacements and applies them
  together in memory or rejects the entire request. Recover a committed receipt
  in the same workspace. Saving to a fresh filename remains a separate step.
- Source saves publish a complete file at the requested filename. Temporary
  files can be read by other processes running as the same user. This does not
  guarantee crash durability, concurrent isolation or multi-file transactions.
- Edited source saves warn that native Stella may invalidate AI usage trust.
  Preserved XML and matching simulation results do not establish attribution
  or human editability. Structural additions remain outside batch editing.

## [0.16.0] - 2026-12-30

### Editing existing Stella documents

- Patch supported UTF-8 `.stmx` files without rebuilding their diagrams. No-op saves copy the original bytes. Module connections and array equations are preserved, not directly editable or fully validated.
- Update simple parent-level auxiliary equations or add a passive accumulator to a suitable stock-flow view. Preview changes with `dry_run` and guard against stale edits with `expected_revision`.
- Open in strict mode and check that `document` is non-null. Save to a fresh path with `auto_layout: false`. Keep the original and verify the copy in Stella. Some ambiguous or incomplete files previously accepted in permissive mode now require repair.

### Validation and limits

The release candidate passed 12/12 offline checks and 8/8 observable Stella Professional 4.4.1 tasks on four test models. Across 13 distinct files in the comparative evaluation, all 11,860 selected native values matched exactly after saving and reopening.

- The Sales example preserved native customer and acquisition trajectories and all 80 documentation entries. The untouched source already differed from PySimlin 0.8.5. Check nonnegative flow constraints when comparing engines.
- Stella Save As can reposition objects, drop unused unit definitions and rewrite metadata, even on untouched originals. This is not a guarantee of lossless native saves.
- External edits can invalidate Stella’s AI usage reporting. The Sales structural edit retained the AI log but lost trusted status on native save. Do not rely on an externally edited file for classroom attribution. See [isee systems’ AI Usage Report](https://ssl.iseesystems.com/resources/help/v4/Content/08-Reference/04-Dialog%20boxes/AIUsageReport.htm).

## [0.15.0] - 2026-12-27

### Migration

- File outputs are create-only by default. Confirm the destination before
  passing `overwrite: true`. This applies to models, diagrams, templates
  and all four optional CSV outputs. Template pairs recover on restart.
- Inspecting, exporting or analyzing a named model no longer selects it.
  Deleting the current model leaves no selection. Pass the ID on edits.
- New declarations reject ambiguous names. Imported conflicts must be
  resolved before strict export or simulation. See the README for repair guidance.
- Diagram previews return a text summary and `structuredContent.svg`.
  Set `include_image: true` for a separate image block.

### Fixed

- Reject simulation names that would override the PySD clock. Recheck past
  runs if a variable name resembled a time control, such as `Final Time`.
- Do not use numeric lookup inputs as calibration constants or elasticity
  baselines. Recheck affected fits and elasticities; lookup sweeps still
  report their endpoint slopes.
- Reject XML-invalid characters before saving or replacing a model.

### Changed

- Preserve authored geometry, stock dimensions and flow attachments in
  saved files, template previews and SVG. Rendered images are opt-in.
- Return validated analysis results, output paths, actionable text warnings
  and versioned resources for long XML previews.
- Bound numerical requests and queued work. Expensive operations run off
  the request loop, with cancellation and fixed workspace expiry checked
  before committing. See the README for limits and migration examples.

## [0.14.2] - 2026-12-21

**Rerun affected analyses from original models.** Check graphical functions,
variables that differ only by case, and stocks or flows that override
non-negative defaults. Earlier exports may already have lost digits or
changed a setting. Upgrading cannot reconstruct those values.

### Fixed

- Preserve lookup points and scale limits through XML, template saves and
  simulation. Reject malformed tables and non-increasing knots instead of
  silently changing a curve. Standalone lookups are preserved in permissive
  mode but cannot be simulated or exported in strict mode.
- Keep lookup names, interpolation and display ranges when editing points.
  Accept lookup snapshots with null optional fields and support explicit
  extrapolation in tool calls.
- Preserve foreign XML extensions that share names with model settings
  without treating them as duplicate declarations.
- Report ambiguous case variants by name. Keep them editable in permissive
  mode, but block strict import, strict export and PySD analyses until repaired.
- Apply inherited non-negative settings and local overrides to stocks and
  flows in simulations and Stella exports. Use `.stmx` for Stella or
  `.xmile` to preserve the declarations for further editing.
- Warn when Stella interprets preserved constraints differently. Model
  resources direct clients to `get_model_xml` when a multi-model file
  needs a constraint warning that plain XML cannot carry.

## [0.14.1] - 2026-12-20

**Rerun affected analyses.** In earlier versions, a parameter set in one
scenario or sweep could remain active in the next. Recheck comparisons with
different override keys, empty cases or custom baselines, and sensitivity
analyses that varied more than one parameter. Regenerate any affected CSVs,
deltas and rankings. Independent calls to `simulate` did not share this state.

### Fixed

- Scenarios now start from the original model. The baseline is used only
  for comparison. One-at-a-time sweeps reset parameters between curves.
- Duplicate aliases for overrides, calibration targets and weights no longer
  silently conflict. Comparison CSVs reject duplicate column names.
- Calibration reports how to install missing simulation dependencies. Results flag stock
  overrides that hold a stock constant and runs ending off the requested grid.
- Inspection tools such as `inspect_model` and `get_model_xml` no longer
  redirect later edits. Simulations and analyses can still select a model.
- Invalid Boolean flags fail before dispatch, failed module additions leave
  membership intact, and individual and batch edits preserve numeric equation precision.
- Renaming preserves quoted names, Unicode identifiers and names containing
  operators. Dependency checks recognize declared names such as `e`, undefined
  stock initializers, instantaneous flow cycles and implicit delay initializers.
  Batch tool summaries now show validation failures.
- SVG previews now use an opaque white canvas, Stella-style double-line flow
  pipes, and distinct arrowheads for flows and information connectors.
- The built-in SIR template's flow routes now meet the adjacent stock
  boundaries instead of leaving visible gaps.

### Changed

- Internal simulation exports skip diagram generation. Temporary
  translated models are cleaned up after use, including on failure.
- Omit unused optional inputs. Explicit `null` now fails for `model_id`,
  Boolean flags and batch `stocks` and `flows` arrays.
- Clients now receive destructive-operation hints for model and template saves.
  `save_model` rejects the unsupported `overwrite` argument instead of ignoring
  it. As before, use a new path to preserve an existing file.

### Security

- Stella MCP now requires Python SDK `mcp>=2.2.0,<3`. Both modern and legacy
  stdio clients remain supported.
- Updated the locked runtime, simulation and development dependencies. For an
  existing installation, follow the README upgrade steps to refresh indirect
  dependencies too. Installing the wheel does not apply the repository lockfile.

## [0.14.0] - 2026-08-09

This is the cumulative public successor to `0.12.0`. It includes both the
compatibility and evaluation hardening developed under the unpublished
`0.13.0` internal candidate and the MCP-v2 migration described below.

### Added

- Explicit application workspaces with opaque routing handles, caller-selected
  expiry, revocation, per-workspace serialization, and workspace-scoped model
  resource URIs.
- Additive structured success results for every previously text-only tool and
  JSON Schema 2020-12 `outputSchema` contracts for the complete tool catalog.
- Dual-era stdio acceptance tests covering MCP 2026-07-28 discovery and calls
  alongside the supported legacy initialization workflow.
- A pinned, attributed subset of the MIT-licensed SDXorg test-models corpus,
  with offline validation, deterministic XMILE feature reports, supported-
  semantic signatures, stable JSON Pointer differences, and synchronized
  capability evidence.
- Numeric-comparison schema v2 with exact or explicitly declared rounded-label
  alignment, finite/grid validation, backend metadata, raw discrepancies, and
  no scientific pass threshold.
- Retained Stella Professional 4.1.1 open, run, export, save, strict re-import,
  layout-review, and numeric evidence for the five built-in templates plus a
  scalar graphical-function case.
- Agent evaluation protocol v2 with three fresh runs per scenario and separate
  workflow, semantic, artifact, completion, and tool-health outcomes.

### Changed

- Migrated the protocol adapter to the stable MCP Python SDK v2 line and the
  stateless MCP 2026-07-28 request/response core.
- Stateful modern calls require `workspace_id`; supported legacy stdio calls
  that omit it use one documented process-local compatibility workspace.
  Discovery advertises the field as required to modern clients and optional to
  legacy clients.
- Python-facing MCP fields and handlers use SDK v2 naming and explicit request
  context while preserving SDK-owned camelCase wire serialization.
- Permissive XMILE import/export warns and structurally preserves selected
  unsupported constructs where practical; strict import/export rejects them.
- PySD-backed results identify the PySD version, actual Euler integration,
  model-declared method, unsupported-feature preflight, and simulation warnings.
- The built-in SIR template uses `transmission_rate` and `recovery_rate` instead
  of Stella-reserved `beta` and `gamma`, without changing parameter values,
  equations' mathematical meaning, simulation settings, or stock-flow structure.
- Four built-in layouts were regenerated as compact one-page diagrams and
  passed the retained automated layout gates and Stella desktop visual review.

### Compatibility

- Existing 42 tool names, ordering, text responses, scientific methods, XMILE
  behavior, and evaluation thresholds are retained. The two workspace lifecycle
  tools are appended, producing a 44-tool catalog.
- Model resources for modern workflows use
  `stella://workspaces/{workspace_id}/models/{model_id}`. Legacy stdio retains
  `stella://models/{model_id}` inside its compatibility workspace.
- Code Mode, `StellaAPI`, and any model-generated code executor are not included.

### Fixed

- Workspace model-resource reads no longer change the current-model pointer.
- Repeated and concurrently waiting calls retain expired/revoked workspace
  classification through bounded lifecycle tombstones.
- Workspace lifecycle successes use the same runtime output-schema validation
  path as all other successful tool calls.
- Unexpected internal failures return a generic message without exposing
  exception details; classified user and workspace errors remain actionable.
- Arrays, nested models, and compositional module instances cannot pass strict
  compatibility checks or reach PySD as partially scalarized models.
- Strict import/export rejects confirmed Stella/XMILE reserved identifiers;
  permissive workflows preserve the requested name and emit a warning.
- Stella-saved package candidates retain all identifiers and effective
  computational semantics. The graphical-function case records two
  semantically equivalent Stella serialization rewrites separately from
  computational changes.

### Known Limitations

- Arrays, nested models, and compositional module instances remain
  preserved-only and cannot be edited or simulated as supported semantics.
- In the retained Lotka-Volterra case, Stella caps `predation` to enforce a
  non-negative stock while PySD reports the uncapped flow equation before both
  trajectories reach zero prey at the next time step. The raw discrepancy is
  retained as a backend-semantic limitation and is not accepted through a
  tolerance.

## [0.13.0] - 2026-07-18

**Unpublished internal candidate.** This milestone was never tagged, released
on GitHub, or published to PyPI. Its dated entry and measurements are retained
as development provenance; its user-visible changes are included in `0.14.0`.

### Added

- A pinned, MIT-licensed subset of the independently maintained SDXorg test-models
  corpus, with source commit, per-file hashes, attribution, expected capability
  classifications, and offline CI validation.
- Deterministic XMILE feature reports for arrays, module instances, and additional
  top-level models, plus typed `unsupported_model_feature` errors and retained
  feature metadata in model inspection results.
- Reusable supported-semantic signatures, separate UUID metadata signatures, and
  stable JSON Pointer differences for round-trip and targeted-edit fidelity checks.
- Numeric-comparison schema v2 with exact and explicit rounded-reference-label
  alignment, finite/grid validation, backend metadata, raw discrepancies, and no
  scientific pass threshold.
- Retained Stella Professional 4.1.1 open, run, export, save, strict re-import,
  layout-review, and numeric evidence for all five built-in templates plus a scalar
  graphical-function case.
- Agent evaluation protocol v2 with three fresh runs per scenario, explicit
  expectation operators, separate workflow/semantic/artifact/completion/tool-health
  dimensions, and raw aggregate counts.
- Generated capability and numeric-fidelity reports that limit claims to the
  retained external, package, desktop, and simulation fixtures.

### Changed

- Permissive XMILE import/export warns and structurally preserves the selected
  unsupported constructs where practical; strict import/export rejects them.
- Every PySD-backed result now identifies the PySD version, actual Euler integration,
  model-declared method, unsupported-feature preflight, and simulation warnings.
- The built-in SIR template uses `transmission_rate` and `recovery_rate` instead of
  Stella-reserved `beta` and `gamma`, without changing parameter values, equations'
  mathematical meaning, simulation settings, or the stock-flow structure.
- Carbon-cycle, exponential-growth, Lotka-Volterra, and nutrient-box template layouts
  were regenerated into compact one-page diagrams that passed automated layout gates
  and Stella desktop visual review.

### Fixed

- Arrays, nested models, and compositional module instances can no longer pass strict
  compatibility checks or reach PySD as partially scalarized models.
- Strict import/export now rejects confirmed Stella/XMILE reserved identifiers;
  permissive workflows preserve the requested name and emit a validation warning.
- Stella-saved package candidates retain all identifiers and effective computational
  semantics. The graphical-function case records Stella's two semantically equivalent
  serialization rewrites separately from computational changes.

### Known Limitations

- Arrays, nested models, and compositional module instances remain preserved-only and
  cannot be edited or simulated as supported semantics.
- In the retained Lotka-Volterra case, Stella caps `predation` to enforce a
  non-negative stock while PySD reports the uncapped flow equation before both
  trajectories reach zero prey at the next time step. The raw discrepancy is retained
  as a backend-semantic limitation and is not accepted through a tolerance.

## [0.12.0] - 2026-07-15

### Added

- A deterministic directed layout pipeline with strongly connected component
  placement, distinct stock ports, obstacle-aware flow and connector routing,
  target-aware auxiliary placement, label-side selection, and dynamic page grids.
- Typed imported view-font sizes shared by label layout and SVG rendering, with
  locked routes reserved before deterministic unlocked-route and label passes.
- Structured layout metrics and stable `layout.*` warnings on `save_model`,
  `get_model_xml`, and `render_diagram`, plus a reproducible benchmark corpus
  covering built-in templates, branching, feedback, disconnected, pinned,
  self-loop, long-label, planar, non-planar, and incremental cases.
- Deterministic native-stdio evaluation scenarios covering model construction,
  strict round-trips, structured error recovery, simulation, scenario analysis,
  sensitivity analysis, and calibration, with machine-readable evidence.
- Stella Professional 4.1.1-saved compatibility fixtures with desktop open,
  run, save, provenance, and semantic round-trip checks.
- A no-interpolation Stella-versus-PySD comparison workflow with versioned CSV
  and JSON evidence. The linear accumulator fixture matched exactly at every
  saved time point for the three compared variables.
- A separately versioned free-form tool-use evaluation protocol, OpenAI-compatible
  backend, deterministic postchecks, preserved tool traces, and checksummed
  artifacts. The recorded sample completed all three scenarios without an MCP
  tool error and passed every preregistered criterion in two scenarios. The
  construction workflow completed but retained a failed exact check because it
  used `Year` where the protocol required `Years`.

### Changed

- Auto-generated coordinates are recomputed deterministically on each layout
  run; user-authored coordinates and locked flow or connector points remain
  fixed. Coordinates supplied through update operations are now marked as
  user-authored. This allows an incrementally extended model to be ranked again
  after an earlier export without moving explicit edits.
- SVG previews now use the same routed connector points and label sides as the
  XMILE view instead of drawing unlocked connectors as approximate arcs.
- XMILE stock coordinates now round-trip Stella's dimension-dependent
  upper-left/center convention, flow routes remain intact during fixed-layout
  export, and generated connector routes receive Stella-compatible Bezier
  anchors.
- The supported MCP SDK range is now `>=1.19.0,<2`. Native stdio testing found
  that 1.18.0 and older cannot transport the server's direct structured
  `CallToolResult` responses; 1.19.0 is the first tested working floor.
- The simulation CI job now runs the complete deterministic MCP evaluation.
- Refreshed the locked MCP and web-stack dependencies to versions outside all
  16 Dependabot advisory ranges while retaining MCP 1.19.0 as the tested
  compatibility floor.

### Fixed

- Eliminated avoidable glyph overlaps, label overlaps, route-through-glyph
  errors, shared route segments, and line crossings across every planar layout
  benchmark and built-in template. The known non-planar benchmark retains one
  deterministic crossing and reports `layout.unavoidable_crossing`.
- Prefer direct information-connector segments whenever the completed diagram
  leaves them unobstructed and unshared; the release analyzer gates avoidable
  detours explicitly.
- Reworked the built-in SIR layout into a compact, one-page left-to-right model
  so its connectors remain on the visible canvas in Stella Professional 4.1.1.

## [0.11.0] - 2026-07-13

### Added

- Architecture documentation covering dependency boundaries, module ownership,
  session lifecycle assumptions, compatibility facades, extension points, and
  the release contract.
- Focused regression coverage for tool-catalog composition, model snapshots,
  XMILE parsing and export, and session-store lifecycle behavior.

### Changed

- Split MCP tool schemas and handlers into build, I/O, inspection, module, and
  simulation domains while retaining the existing `tool_schemas` and
  `tool_handlers` compatibility facades.
- Separated model types and lifecycle operations from layout calculations while
  retaining the public imports and method delegates exposed by `xmile` and
  `StellaModel`.
- Separated XMILE parsing and export behind the existing `xmile_io` facade,
  preserving strict and permissive import behavior, unknown XML content, and
  generated output.
- Encapsulated per-session model registries and current-model state in a tested
  `SessionStore` with explicit cleanup support.

This release is intended to preserve the public tool, XMILE, simulation, and
calibration behavior of 0.10.0.

## [0.10.0] - 2026-07-09

### Added

- `calibrate` tool: fit constant model parameters to an observed time-series
  (the inverse of `simulate`). Supports a local `least_squares` optimizer
  (default, with a linearized `std_error` from the Jacobian) and a global,
  seeded `differential_evolution` optimizer; a weighted sum-of-squares
  objective with optional residual multipliers; native-unit SSE and RMSE for
  each target; observations supplied inline or from a CSV.
  Only constant auxiliaries and flows are calibratable — stocks are rejected
  because a parameter override pins a stock to a constant for the whole run
  rather than setting its initial value. Observation times outside the model's
  window are rejected (no extrapolation). Requires the optional `sim` extra.

### Changed

- `numpy`, `pandas`, and `scipy` are now declared explicitly in the `sim`
  extra because the simulation, analysis, and calibration modules import them
  directly rather than relying on PySD's transitive dependency declarations.
- Calibration results now distinguish the weighted optimizer diagnostic from
  per-target errors in native units and include the effective optimizer
  configuration and backend termination details.

## [0.9.0] - 2026-06-11

### Added

- `compare_scenarios` tool: run several named what-if scenarios (each a set
  of constant parameter overrides) against a baseline and report how each
  diverges — per-variable final/max absolute deltas and final percent change.
  Override names are validated up front so a typo fails fast and atomically;
  a per-scenario blow-up is reported as a warning without aborting the others.
  Requires the optional `sim` extra.
- `sensitivity_analysis` tool: sweep parameters one at a time across a range
  (holding the others at their baseline) and report how a chosen output
  metric (`final`, `max`, `min`, `mean`, or `time_to_threshold`) responds,
  with a range slope and a baseline-normalized elasticity for ranking
  parameters by influence. A `max_runs` cap errors rather than truncating an
  oversized sweep, non-finite inputs are rejected, and undefined metrics are
  reported as warnings. Requires the optional `sim` extra.

### Changed

- The PySD model is now compiled once per call and reused across a scenario
  comparison or sensitivity sweep, so a multi-run analysis no longer
  recompiles the XMILE for every run.

## [0.8.0] - 2026-06-11

### Added

- `render_diagram` tool: render the model as an SVG stock-and-flow diagram
  (stocks as rectangles, auxiliaries as circles, flows as valved pipes with
  source/sink clouds, dependency connectors as arcs), returned inline and
  optionally written to a file. Pure stdlib — no rasterization dependency.
  Runs auto-layout first by default.
- Units validation (warning-tier, conservative): `units_missing` flags a
  stock or flow with no units while others define them; `units_inconsistent`
  flags a flow whose units don't read as stock-units-per-time-unit when every
  attached stock shares the same units. Both stay silent when uncertain.
- `unused_variable` validation warning for an auxiliary referenced by no
  equation or connector.
- MCP tool annotations (`readOnlyHint`/`destructiveHint`/`idempotentHint`) on
  every tool.
- MCP resources: `stella://templates/{name}` and `stella://models/{model_id}`.
- MCP prompt `build-stella-model` encoding the recommended modeling workflow.

### Changed

- Auto-layout produces much tighter diagrams. The force-directed engine's
  ideal edge length is now a fixed, readable distance instead of scaling with
  the canvas area (which made small models sprawl across the whole canvas).
  Overlap prevention is now size-aware (larger stocks are kept proportionally
  farther apart) and runs after the canvas-fit rescale, so a downscale can no
  longer compress elements back into overlap.
- `get_model_xml` is now read-only: it exports from a copy, so previewing XML
  no longer rewrites the model's layout state.
- Minimum `mcp` dependency raised to `>=1.7.0` (introduces `ToolAnnotations`);
  a CI job exercises the suite pinned at that floor.

## [0.7.0] - 2026-06-10

### Added

- `simulate` tool: run the model through [PySD](https://pysd.readthedocs.io/)
  and return downsampled time series with per-variable summaries, parameter
  overrides, variable selection, and optional CSV export. PySD is an
  optional extra: `pip install 'stella-mcp[sim]'`. Integration is Euler
  regardless of the model's method setting (a warning is included for
  RK4 models).
- Batch construction tools: `build_model` (create and populate a model in
  one call) and `add_variables` (batch-extend an existing model). Both are
  all-or-nothing; item failures report the failing stage, index, and item
  name in the structured error.
- `delete_model` tool to remove a model from the session.
- Quoted identifiers in equations (`"net growth rate" * Population`) are
  now recognized as variable references by validation and connector sync;
  quoted spans matching no variable produce an
  `unresolved_quoted_reference` warning instead of an undefined-variable
  error.
- `CHANGELOG.md` and a uvx-based client configuration example.

### Fixed

- Reserved-token list now covers the full XMILE v1.0 builtin set and the
  isee Stella extensions, so functions like `SINWAVE`, `ARCTAN`, or
  `CLOCKTIME` are no longer misread as undefined variables (which also
  caused `sync_connectors_from_equations` to fabricate connectors).
- Graphical-function point lists are exported comma-separated per the
  XMILE spec (previously space-separated, which broke downstream XMILE
  readers such as PySD). Import now accepts comma-separated values, the
  `sep` attribute, and the legacy space-separated form — real Stella
  files with comma-separated `ypts` previously lost their graphical
  functions silently on import.
- Graphical-function equations written as `GRAPH(input)` (the documented
  tool-input convention) are exported in spec form — only the input
  expression in `<eqn>` — since both Stella and PySD reject the
  `GRAPH()` wrapper. The in-memory equation and tool input are
  unchanged; only the XMILE output differs.

### Changed

- CI installs from the committed `uv.lock` (`uv sync --locked`) and fails
  when the lockfile drifts.

## [0.6.0] - 2026-05-22

### Added

- `inspect_model` tool returning a complete structured model summary
  (variables, connectors, modules, sim specs, counts, validation).
- Explicit update tools: `set_sim_specs`, `update_stock`, `update_flow`,
  `update_aux` — change individual fields while preserving relationships.
- `sync_connectors_from_equations` tool that adds missing dependency
  connectors inferred from flow and auxiliary equations.
- Structured `structuredContent` payloads on inspection tools
  (`list_models`, `list_templates`, `get_template_info`, `load_template`,
  `save_as_template`, `list_modules`, `list_connectors`, `list_variables`,
  `validate_model`).
- "Recommended Agent Workflow" documentation in the README.

### Changed

- Lint (ruff) enforced in CI alongside the test suite.

## [0.5.0] - 2026-05-13

### Added

- Built-in model templates (exponential growth, SIR, Lotka-Volterra,
  2-box carbon cycle, 2-box ocean nutrient) with `list_templates`,
  `get_template_info`, `load_template`, and `save_as_template` tools.
- Module/group tools: `create_module`, `add_to_module`,
  `remove_from_module`, `rename_module`, `delete_module`,
  `set_module_view`, `set_module_style`, `auto_place_module_boxes`.
- Variable lifecycle tools: `rename_variable` (updates references in
  equations, connectors, and modules) and `delete_variable` (with
  consistency checks).
- Multi-model sessions: tools accept an optional `model_id`;
  `list_models` shows session state.
- XMILE compatibility modes (`permissive`/`strict`) on `read_model`,
  `save_model`, and `get_model_xml`, with round-trip preservation of
  unknown attributes/elements and a compatibility regression corpus
  (`tests/fixtures/compat_corpus/`) run in CI.
- Graphical function support on flows and auxiliaries.
- Structured tool errors with stable `error.code`/`error.category`.

### Changed

- Server split into focused modules (`tool_schemas.py`,
  `tool_handlers.py`, `xmile_io.py`, `equation_parser.py`,
  `templates.py`).

[Unreleased]: https://github.com/bradleylab/stella-mcp/compare/v0.19.0...HEAD
[0.19.0]: https://github.com/bradleylab/stella-mcp/compare/v0.17.0...v0.19.0
[0.17.0]: https://github.com/bradleylab/stella-mcp/compare/v0.16.0...v0.17.0
[0.16.0]: https://github.com/bradleylab/stella-mcp/compare/v0.15.0...v0.16.0
[0.15.0]: https://github.com/bradleylab/stella-mcp/compare/v0.14.2...v0.15.0
[0.14.2]: https://github.com/bradleylab/stella-mcp/compare/v0.14.1...v0.14.2
[0.14.1]: https://github.com/bradleylab/stella-mcp/compare/v0.14.0...v0.14.1
[0.14.0]: https://github.com/bradleylab/stella-mcp/compare/v0.12.0...v0.14.0
[0.12.0]: https://github.com/bradleylab/stella-mcp/compare/v0.11.0...v0.12.0
[0.11.0]: https://github.com/bradleylab/stella-mcp/compare/v0.10.0...v0.11.0
[0.10.0]: https://github.com/bradleylab/stella-mcp/compare/v0.9.0...v0.10.0
[0.9.0]: https://github.com/bradleylab/stella-mcp/compare/v0.8.0...v0.9.0
[0.8.0]: https://github.com/bradleylab/stella-mcp/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/bradleylab/stella-mcp/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/bradleylab/stella-mcp/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/bradleylab/stella-mcp/compare/v0.4.0...v0.5.0
