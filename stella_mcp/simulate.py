"""Simulation bridge backed by PySD (optional dependency).

PySD is the established open-source XMILE runner; it is deliberately an
optional extra (``stella-mcp[sim]``). Internal exports omit diagram generation and use a
copy to isolate export warnings and namespace state from the user's model.
"""

from __future__ import annotations

import copy
import math
import re
import tempfile
import threading
import unicodedata
import warnings
from collections.abc import Iterable
from contextlib import contextmanager
from importlib.metadata import version as package_version
from pathlib import Path
from typing import Any

from .equation_parser import extract_variable_references, identifier_key, replace_identifier
from .jobs import checkpoint
from .model_types import _finite_number
from .publication import staged_output
from .xmile import StellaModel
from .xmile_export import model_to_xml
from .xmile_features import ensure_supported_for_simulation

DEFAULT_MAX_POINTS = 101
MAX_TIME_INTERVALS = 1_000_000
_WARNING_LOCK = threading.RLock()


class SimulationDependencyError(RuntimeError):
    """Raised when an optional simulation dependency is not installed."""


def _import_pysd():
    try:
        import pysd
    except ImportError as exc:
        raise SimulationDependencyError(
            "Simulation requires the optional pysd dependency. "
            "Install with: pip install 'stella-mcp[sim]'"
        ) from exc
    return pysd


def _json_safe(value: float) -> float | None:
    return None if (math.isnan(value) or math.isinf(value)) else float(value)


def _series_summary(values: list[float]) -> tuple[dict[str, float | None], bool]:
    """Summarize a series over its finite values only.

    Python's min/max are order-dependent in the presence of NaN, so
    summaries computed over raw values could look finite while hiding bad
    points. Returns (summary, had_non_finite).
    """
    finite = [v for v in values if math.isfinite(v)]
    had_non_finite = len(finite) != len(values)
    if not finite:
        return (
            {"initial": None, "final": None, "min": None, "max": None},
            had_non_finite,
        )
    return (
        {
            "initial": _json_safe(values[0]),
            "final": _json_safe(values[-1]),
            "min": min(finite),
            "max": max(finite),
        },
        had_non_finite,
    )


def _downsample_indices(n: int, max_points: int) -> list[int]:
    """Evenly strided indices keeping the first and last point."""
    if n <= max_points:
        return list(range(n))
    stride = (n - 1) / (max_points - 1)
    indices = {round(i * stride) for i in range(max_points)}
    indices.add(n - 1)
    return sorted(indices)


def _resolve_key(model: StellaModel, name: str) -> str | None:
    """Map a user-supplied name (display or underscore form) to a normalized
    model variable key, or None if it matches no stock/flow/aux."""
    key = model.reference_key(name)
    for registry in (model.stocks, model.flows, model.auxs):
        if key in registry:
            return key
    return None


def resolve_overrides(
    model: StellaModel, overrides: dict[str, float] | None
) -> dict[str, float]:
    """Validate override names and return them keyed by display name (the form
    PySD's ``params=`` expects), with float values.

    Raises ValueError naming the offending entry and the valid variable names.
    """
    all_keys = [*model.stocks, *model.flows, *model.auxs]
    resolved: dict[str, float] = {}
    for name, value in (overrides or {}).items():
        key = _resolve_key(model, name)
        if key is None:
            candidates = ", ".join(sorted(model._display_name(k) for k in all_keys))
            raise ValueError(
                f"Override '{name}' matches no model variable. "
                f"Valid names: {candidates}"
            )
        display = model._display_name(key)
        if display in resolved:
            raise ValueError(f"duplicate override for '{display}'; use only one spelling")
        numeric = float(value)
        if not math.isfinite(numeric):
            raise ValueError(f"override '{name}' must be a finite number")
        resolved[display] = numeric
    return resolved


def constant_parameter_value(model: StellaModel, key: str | None) -> float | None:
    """The defining numeric constant of a *constant aux or flow*, or None for a
    stock or any non-constant equation.

    Deliberately returns None for stocks: PySD's ``run(params={name: x})`` pins
    a stock to the constant ``x`` for the entire run rather than setting its
    initial condition (verified 2026-06-14), so stocks are not overridable as
    fit parameters. Callers (e.g. calibrate) use a None return to reject a
    variable as non-calibratable. This is intentionally stricter than a stock's
    initial value, which is why it is separate from analysis's
    ``_baseline_param_value``.
    """
    if key is None:
        return None
    variable = model.auxs.get(key) or model.flows.get(key)
    # A literal on a graphical function is its input, not its output.
    if variable is None or variable.graphical_function is not None:
        return None
    try:
        return float(variable.equation)
    except (TypeError, ValueError):
        return None


def resolve_report_keys(
    model: StellaModel, include: list[str] | None
) -> list[str]:
    """Resolve the list of variables to report to normalized keys. Defaults to
    all stocks when ``include`` is None. Raises ValueError on an unknown name."""
    if include is None:
        return list(model.stocks)
    report_keys = []
    for name in include:
        key = _resolve_key(model, name)
        if key is None:
            raise ValueError(f"include entry '{name}' matches no model variable")
        report_keys.append(key)
    return report_keys


def method_warnings(model: StellaModel) -> list[str]:
    """Warn when the model's integration method is not Euler (PySD is Euler-only)."""
    method = (model.sim_specs.method or "").strip()
    if method.upper() not in ("", "EULER"):
        return [
            f"Model integration method is '{method}' but PySD integrates with "
            "Euler only; results may differ from Stella."
        ]
    return []


def stock_override_warnings(model: StellaModel, names: Iterable[str]) -> list[str]:
    """Distinguish PySD's constant replacement from setting an initial stock."""
    return [
        f"PySD holds stock '{model._display_name(name)}' constant for the entire run; "
        "this override does not set just its initial value."
        for name in names
        if model.reference_key(name) in model.stocks
    ]


def draining_stock_warnings(
    model: StellaModel, results: Any, overrides: Iterable[str] = ()
) -> list[str]:
    """Check the full frame for uncapped outflows, including unrequested columns."""
    pinned = {model.reference_key(name) for name in overrides}
    messages = []
    for key, stock in model.stocks.items():
        if not stock.non_negative or not stock.outflows or key in pinned:
            continue
        name = model._display_name(key)
        if name not in results:
            continue
        empty = results[name].eq(0)
        if not empty.any():
            continue
        incoming = [model._display_name(f) for f in stock.inflows]
        outgoing = [model._display_name(f) for f in stock.outflows]
        if any(f not in results for f in incoming + outgoing):
            continue
        # A positive outflow can be supplied in full by simultaneous inflows.
        draining = empty & (sum(results[f] for f in outgoing) > sum(results[f] for f in incoming))
        for flow in outgoing:
            hits = draining & (results[flow] > 0)
            if hits.any():
                messages.append(
                    f"Non-negative stock '{name}' is zero at t={hits.idxmax()} but PySD "
                    f"reports positive outflow '{flow}' with net loss. The reported flow "
                    "may be uncapped; check it in Stella before using it in a balance."
                )
    return messages


def simulation_backend_metadata(model: StellaModel, results: Any = None) -> dict[str, Any]:
    """Return additive provenance for a successful PySD-backed operation."""
    warnings_out = method_warnings(model)
    specs = model.sim_specs
    if results is not None and len(results.index) and specs.dt > 0:
        final_time = float(results.index[-1])
        # PySD rounds timestamps. Ignore nominally aligned fractional steps
        # even when the reported timestamp has fewer decimal places.
        steps = (specs.stop - specs.start) / specs.dt
        if final_time != specs.stop and abs(steps - round(steps)) > math.ulp(steps):
            warnings_out.append(
                f"Requested stop={specs.stop} is off the simulation time grid "
                f"(start={specs.start}, dt={specs.dt}). PySD's final point is at "
                f"t={final_time}; summaries use that point."
            )
    return {
        "name": "PySD",
        "version": package_version("pysd"),
        "actual_integration_method": "Euler",
        "model_integration_method": model.sim_specs.method,
        "unsupported_feature_preflight": {
            "status": "passed",
            "feature_codes": [],
        },
        "warnings": warnings_out,
    }


def check_simulation_model(model: StellaModel) -> None:
    """Reject unsupported semantics before loading any optional dependencies."""
    ensure_supported_for_simulation(model.xmile_feature_report)
    if collisions := model.identifier_collisions():
        raise ValueError(" ".join(collisions))
    # PySD identifies clock controls by generated Python name, not XMILE spelling.
    # Check before translation: a shadowed dt or stop also bypasses the grid limit.
    for registry in (model.stocks, model.flows, model.auxs):
        for key in registry:
            name = re.sub(r"\s+", "_", key.replace("\\n", " ").lower())
            ascii_name = unicodedata.normalize("NFD", name).encode("ascii", "ignore").decode()
            identifier = re.sub("_+", "_", re.sub("[^a-z0-9_]", "", ascii_name))
            if identifier in {"initial_time", "final_time", "time_step", "saveper", "time"}:
                raise ValueError(
                    f"Rename {registry[key].name!r} before simulation: "
                    f"it conflicts with the PySD control {identifier!r}."
                )
    check_time_grid(model)


def check_time_grid(model: StellaModel) -> None:
    """Reject oversized grids before expanding sweeps or reserving any output."""
    model.require_valid_settings()
    specs = model.sim_specs
    grid = (specs.start, specs.stop, specs.dt)
    if not all(map(_finite_number, grid)):
        raise ValueError("Simulation needs finite start, stop and dt")
    start, stop, dt = map(float, grid)
    if stop <= start or dt <= 0:
        raise ValueError("Simulation needs stop > start and dt > 0")
    # Compare before rounding or converting to int: a subnormal dt can give inf.
    if (stop - start) / dt > MAX_TIME_INTERVALS:
        raise ValueError(
            f"Simulation exceeds {MAX_TIME_INTERVALS} time intervals; "
            "increase dt or shorten the time window"
        )
    # PySD advances time by repeated addition. At half a float spacing or
    # less the clock can stop advancing, even on a nominally short grid.
    spacing = max(math.nextafter(start, stop) - start, stop - math.nextafter(stop, start))
    if dt <= spacing / 2:
        raise ValueError("dt is too small to reliably advance time at this start/stop scale")


@contextmanager
def _capture_pysd_warnings(messages: dict[str, None]):
    """Deduplicate as warnings arrive; repeated time steps can emit millions."""
    checkpoint()
    # Python 3.10–3.13 change process-wide hooks in catch_warnings. Serialize
    # PySD calls and leave warnings from unrelated worker threads with their owner.
    with _WARNING_LOCK, warnings.catch_warnings():
        # Translation and every run (including optimizer trials) may have
        # waited here behind another workspace past the job's deadline.
        checkpoint()
        owner = threading.get_ident()
        previous = warnings.showwarning

        def capture(message, category, filename, lineno, file=None, line=None):
            if threading.get_ident() != owner:
                return previous(message, category, filename, lineno, file, line)
            messages[f"PySD: {message}"] = None

        warnings.simplefilter("always", UserWarning)
        warnings.simplefilter("always", RuntimeWarning)
        warnings.showwarning = capture
        try:
            yield
        finally:
            warnings.showwarning = previous
    checkpoint()


def _run_pysd(runner: Any, messages: dict[str, None], **kwargs: Any) -> Any:
    with _capture_pysd_warnings(messages):
        return runner.run(**kwargs)


@contextmanager
def _compile_runner(model: StellaModel, messages: dict[str, None] | None = None):
    """Compile ``model`` into a PySD runner once, yielding the runner.

    Keep the translated Python module alongside its view-free XMILE until
    the last run: PySD retains overrides, and independent cases need
    ``runner.run(reload=True, ...)`` to restore the original equations.
    """
    checkpoint()
    check_simulation_model(model)
    pysd = _import_pysd()
    import numpy as np

    sim_model = copy.deepcopy(model)
    # PySD matches its parameter keys and result columns to declaration names.
    # Keep the historical display names in the backend copy only.
    registries = (sim_model.stocks, sim_model.flows, sim_model.auxs)
    keys = {identifier_key(k): k for registry in registries for k in registry}
    for variables in registries:
        for key, variable in variables.items():
            variable.name = sim_model._display_name(key)
            attr = "initial_value" if variables is sim_model.stocks else "equation"
            text = getattr(variable, attr)
            for token in extract_variable_references(text):
                actual = keys.get(identifier_key(token))
                if actual and token.replace(" ", "_") != actual:
                    text = replace_identifier(text, token, actual)
            setattr(variable, attr, text)
    # PySD does not implement the full behavior cascade. Flatten only its input.
    if sim_model.stock_non_negative_default is not None:
        for stock in sim_model.stocks.values():
            stock.inherited_non_negative = None
    if sim_model.flow_non_negative_default is not None:
        for flow in sim_model.flows.values():
            flow.inherited_non_negative = None
    for variable in (*sim_model.flows.values(), *sim_model.auxs.values()):
        gf = variable.graphical_function
        if gf is not None and gf.xscale is not None:
            gf.validate()
            # PySD expands a scale to evenly spaced floating-point knots.
            with np.errstate(over="ignore", invalid="ignore"):
                knots = np.linspace(*gf.xscale, len(gf.ypts))
            if not np.all(np.isfinite(knots)) or not np.all(knots[1:] > knots[:-1]):
                raise ValueError(
                    f"'{variable.name}' xscale cannot produce finite, strictly increasing "
                    "lookup points; widen the interval or supply explicit xpts"
                )
    with tempfile.TemporaryDirectory(prefix="stella-mcp-") as directory:
        tmp_path = Path(directory) / "model.stmx"
        tmp_path.write_text(model_to_xml(sim_model, include_views=False), encoding="utf-8")
        with _capture_pysd_warnings(messages if messages is not None else {}):
            # PySD generates Python lookup literals via numpy.array2string.
            # Default display precision can collapse distinct knots a second time.
            with np.printoptions(floatmode="unique", suppress=False, formatter=None):
                runner = pysd.read_xmile(str(tmp_path))
        yield runner


def summarize_run(
    results: Any,
    report_keys: list[str],
    model: StellaModel,
    max_points: int,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Reduce a PySD results DataFrame to downsampled, NaN-aware series.

    Returns ``(series, warnings)``. A report key absent from the results
    columns yields a warning rather than a series entry. Shared by
    ``run_simulation`` and the scenario/sensitivity analyses so every tool
    produces an identical series structure.
    """
    times = [float(t) for t in results.index]
    indices = _downsample_indices(len(times), max_points)

    series: list[dict[str, Any]] = []
    warnings_out: list[str] = []
    for key in report_keys:
        display = model._display_name(key)
        if display not in results.columns:
            warnings_out.append(
                f"Variable '{display}' was not reported by the simulation backend"
            )
            continue
        values = [float(v) for v in results[display]]
        summary, had_non_finite = _series_summary(values)
        if had_non_finite:
            warnings_out.append(
                f"Series '{display}' contains non-finite values (NaN/inf); "
                "summary covers finite points only"
            )
        series.append({
            "name": display,
            "points": [
                {"t": times[i], "value": _json_safe(values[i])} for i in indices
            ],
            "summary": summary,
        })
    return series, warnings_out


def run_simulation(
    model: StellaModel,
    overrides: dict[str, float] | None = None,
    max_points: int = DEFAULT_MAX_POINTS,
    include: list[str] | None = None,
    save_results_csv: str | None = None,
    *,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Run the model through PySD and return downsampled, summarized series.

    Parameters
    ----------
    model : StellaModel
        Session model; never mutated (all work happens on a deep copy).
    overrides : dict, optional
        Constant parameter overrides keyed by variable name (display or
        underscore form). Validated against model variables before running.
    max_points : int
        Maximum points per returned series (first and last always kept).
    include : list of str, optional
        Variables to report. Defaults to all stocks.
    save_results_csv : str, optional
        Write the full (non-downsampled) results table to this CSV path.
    overwrite : bool
        Allow replacing an existing CSV. Defaults to create only.
    """
    if max_points < 2:
        raise ValueError("max_points must be >= 2")

    check_time_grid(model)
    resolved_overrides = resolve_overrides(model, overrides)
    report_keys = resolve_report_keys(model, include)

    messages: dict[str, None] = {}
    with (
        staged_output(save_results_csv, overwrite) as output,
        _compile_runner(model, messages) as runner,
    ):
        results = _run_pysd(runner, messages, params=resolved_overrides or None)

        series, series_warnings = summarize_run(results, report_keys, model, max_points)
        backend = simulation_backend_metadata(model, results)
        backend["warnings"].extend(stock_override_warnings(model, resolved_overrides))
        backend["warnings"].extend(draining_stock_warnings(model, results, resolved_overrides))
        backend["warnings"].extend(messages)

        if output is not None:
            with output.open_text() as handle:
                results.to_csv(handle, index_label="time")

        return {
            "backend": backend,
            "sim_specs": {
                "start": model.sim_specs.start,
                "stop": model.sim_specs.stop,
                "dt": model.sim_specs.dt,
                "method": model.sim_specs.method,
                "time_units": model.sim_specs.time_units,
            },
            "overrides": resolved_overrides,
            "warnings": backend["warnings"] + series_warnings,
            "series": series,
            "csv_path": str(output.path) if output is not None else None,
        }
