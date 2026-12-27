"""Shared equation parsing helpers for Stella-style expressions."""

import re
import unicodedata
from collections.abc import Callable
from typing import Any

# Reserved tokens that must not be treated as variable references.
#
# Sources (each token verified against one of these; do not add tokens
# from memory):
# - XMILE v1.0 OASIS spec section 3.5 "Built-In Functions" plus reserved
#   keywords/constants:
#   https://docs.oasis-open.org/xmile/xmile/v1.0/os/xmile-v1.0-os.html
# - isee systems Stella builtin reference (Stella-specific extensions):
#   https://iseesystems.com/resources/help/v2/Content/08-Reference/07-Builtins/Overview_Builtins.htm

# XMILE v1.0 spec: operators/keywords, constants, and built-in functions.
_BARE_BUILTINS = {
    "IF", "THEN", "ELSE", "AND", "OR", "NOT", "MOD", "PI", "INF",
    "DT", "STARTTIME", "STOPTIME", "TIME", "SELF",
}
_XMILE_SPEC_TOKENS = _BARE_BUILTINS | {
    # Mathematical
    "ABS", "ARCCOS", "ARCSIN", "ARCTAN", "COS", "EXP", "INT",
    "LN", "LOG10", "MAX", "MIN", "SIN", "SQRT", "TAN",
    # Statistical
    "EXPRND", "LOGNORMAL", "NORMAL", "POISSON", "RANDOM",
    # Delay
    "DELAY", "DELAY1", "DELAY3", "DELAYN", "FORCST",
    "SMTH1", "SMTH3", "SMTHN", "TREND",
    # Test input
    "PULSE", "RAMP", "STEP",
    # Miscellaneous
    "INIT", "PREVIOUS",
}

# Stella builtins beyond the XMILE spec (isee builtin reference, v2).
_STELLA_EXTENSION_TOKENS = {
    "ALLOCATE", "ATTRCOUNT", "ATTRMAX", "ATTRMEAN", "ATTRMIN",
    "ATTRSTDDEV", "BETA", "BINOMIAL", "CAPACITY", "CGROWTH",
    "CLOCKTIME", "COMBINATIONS", "COSWAVE", "COUNTER", "CTFLOW",
    "CTMAX", "CTMEAN", "CTMIN", "CTSTDDEV", "CYCLETIME", "DERIVN",
    "ENDVAL", "FACTORIAL", "FV", "GAMMA", "GAMMALN", "GEOMETRIC",
    "HISTORY", "INTERPOLATE", "INVNORM", "LOGISTIC", "LOOKUP",
    "LOOKUPAREA", "LOOKUPINV", "LOOKUPMEAN", "MEAN", "MLPANN",
    "MONTECARLO", "NAN", "NEGBINOMIAL", "NORMALCDF", "NPV", "OSTATE",
    "PARETO", "PERCENT", "PERMUTATIONS", "PMT", "PROCTIME", "PROD",
    "PV", "RANK", "REWORK", "ROOTN", "ROUND", "RUNCOUNT",
    "SENSIRUNCOUNT", "SINWAVE", "SIZE", "STDDEV", "SUM", "THROUGHPUT",
    "TRIANGULAR", "UNIFORM", "WEIBULL",
}

# Tokens carried over from earlier releases of this package that are not in
# either reference above (Vensim-style aliases and literals this parser has
# always treated as reserved, e.g. GRAPH(...) emitted for graphical
# functions). Kept for backward compatibility with existing models.
_LEGACY_COMPAT_TOKENS = {
    "LOG", "SMOOTH", "SMOOTH3", "SMOOTHN", "GRAPH", "SAFEDIV", "IRR",
    "TRUE", "FALSE", "E",
}

STELLA_IDENTIFIER_RESERVED_TOKENS = _XMILE_SPEC_TOKENS | _STELLA_EXTENSION_TOKENS
STELLA_RESERVED_TOKENS = STELLA_IDENTIFIER_RESERVED_TOKENS | _LEGACY_COMPAT_TOKENS

_QUOTED_SPAN_PATTERN = re.compile(r'"([^"]*)"')
_BARE = re.compile(r"[^\W\d][\w'$]*")
_TOKEN = re.compile(rf'"(?P<quoted>[^"]*)"|\b(?P<word>{_BARE.pattern})|[(),]')
_CALL = re.compile(r"\s*\(")
# Argument position (one-based) of the explicit initial value. Without it
# the input is also needed at initialization, so a loop is still possible.
_INITIAL_ARG = {
    "PREVIOUS": 2, "DELAY": 3, "DELAY1": 3, "DELAY3": 3, "DELAYN": 4,
    "SMTH1": 3, "SMTH3": 3, "SMTHN": 4,
}


class StellaReservedIdentifierError(ValueError):
    """Raised when strict compatibility encounters reserved variable names."""

    def __init__(self, identifiers: tuple[str, ...]):
        self.identifiers = identifiers
        super().__init__(
            "Stella-reserved variable identifiers: " + ", ".join(identifiers)
        )

    @property
    def details(self) -> dict[str, Any]:
        return {"identifiers": list(self.identifiers)}


def is_stella_reserved_identifier(name: str) -> bool:
    """Return whether Stella documents ``name`` as a reserved token."""
    return name.strip().upper() in STELLA_IDENTIFIER_RESERVED_TOKENS


def find_stella_reserved_identifiers(names: list[str]) -> tuple[str, ...]:
    """Return unique reserved names in deterministic case-insensitive order."""
    return tuple(
        sorted(
            {name for name in names if is_stella_reserved_identifier(name)},
            key=lambda value: (value.casefold(), value),
        )
    )


def _is_reserved_or_numeric(token: str) -> bool:
    if token.upper() in STELLA_RESERVED_TOKENS:
        return True
    try:
        float(token)
        return True
    except ValueError:
        return False


def extract_quoted_references(equation: str) -> set[str]:
    """Extract quoted identifiers from an equation.

    XMILE allows variables whose names contain spaces or other specials to
    be referenced in quoted form (e.g. ``"net growth rate" * Population``).
    Returns the inner text of each non-empty quoted span, quotes stripped,
    case preserved. A quoted span may also be a genuine string argument
    (e.g. a label) — callers decide by checking membership against model
    variables.
    """
    if not equation:
        return set()
    return {
        span
        for span in _QUOTED_SPAN_PATTERN.findall(equation)
        if span.strip() and not _is_reserved_or_numeric(span)
    }


def _is_builtin(match: re.Match[str]) -> bool:
    word = match["word"]
    return bool(
        word and (word.upper() in _BARE_BUILTINS or (
            word.upper() in STELLA_RESERVED_TOKENS and _CALL.match(match.string, match.end())
        ))
    )


def identifier_key(name: str) -> str:
    """XMILE 3.2.2.2 comparison only; never replace the source spelling."""
    if len(name) > 1 and name[0] == name[-1] == '"':
        name = name[1:-1]
    name = re.sub(r"(?:[ _\n\r\u00a0]|\\n)+", "_", name)
    return unicodedata.normalize("NFC", name.casefold())


def replace_identifier(
    equation: str, old_key: str, new_key: str, *, exact_only: bool = False,
) -> str:
    """Rename complete references, retaining display quotes and built-in calls."""
    if old_key == new_key:
        return equation
    quoted = '"' + new_key.replace("_", " ") + '"'
    bare = _BARE.fullmatch(new_key) and not is_stella_reserved_identifier(new_key)

    def replace(match: re.Match[str]) -> str:
        token = match["word"] or match["quoted"]
        if token and not _is_builtin(match):
            if token.replace(" ", "_") == old_key or (
                not exact_only and identifier_key(token) == identifier_key(old_key)
            ):
                return new_key if match["word"] and bare else quoted
        return match[0]

    return _TOKEN.sub(replace, equation)


def _initialized_calls(equation: str) -> set[int]:
    """Locate opening parentheses of delays with a separate initial value."""
    starts = set()
    stack: list[tuple[int, int | None, int]] = []
    initial_arg = None
    for match in _TOKEN.finditer(equation):
        if match[0] == "(":
            stack.append((match.start(), initial_arg, 1))
        elif match[0] == "," and stack:
            start, position, count = stack[-1]
            stack[-1] = start, position, count + 1
        elif match[0] == ")" and stack:
            start, position, count = stack.pop()
            if count == position:
                starts.add(start)
        initial_arg = _INITIAL_ARG.get(match[0].upper()) if _is_builtin(match) else None
    return starts


def extract_variable_references(
    equation: str,
    *,
    is_declared: Callable[[str], bool] | None = None,
    instantaneous: bool = False,
) -> set[str]:
    """Extract variable-like identifiers from an equation.

    Returns identifiers exactly as they appear (case preserved), including
    the inner text of quoted identifiers. Declared variables may share
    names with reserved tokens, but built-in calls remain functions.
    For cycle checks only, omit references to previous state.
    """
    if not equation:
        return set()

    refs: set[str] = set()
    delayed: list[bool] = []
    initialized = _initialized_calls(equation) if instantaneous and "(" in equation else set()
    for match in _TOKEN.finditer(equation):
        if match[0] == "(":
            delayed.append(match.start() in initialized)
        elif match[0] == ")":
            if delayed:
                delayed.pop()
        elif match[0] == ",":
            if delayed:
                delayed[-1] = False
        elif not _is_builtin(match) and not any(delayed):
            token = match["word"] or match["quoted"]
            if not token.strip():
                continue
            if not _is_reserved_or_numeric(token) or (
                is_declared and is_declared(token.replace(" ", "_"))
            ):
                refs.add(token)
    return refs
