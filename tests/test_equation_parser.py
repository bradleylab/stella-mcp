"""Tests for shared equation parsing logic."""

import pytest

from stella_mcp.equation_parser import (
    extract_quoted_references,
    extract_variable_references,
)
from stella_mcp.validator import ModelValidator, validate_model
from stella_mcp.xmile import StellaModel


def test_extract_variable_references_filters_reserved_tokens():
    refs = extract_variable_references("IF Population > 100 THEN rate ELSE 0")
    assert refs == {"Population", "rate"}


def test_extended_builtins_are_not_variable_refs():
    eq = "SINWAVE(amplitude, period) + ARCTAN(x) + EXPRND(rate) + CLOCKTIME"
    refs = extract_variable_references(eq)
    assert refs == {"amplitude", "period", "x", "rate"}


def test_quoted_spans_returned_as_candidate_refs():
    # Quoted spans are candidate variable references (XMILE quoted
    # identifiers); callers filter against actual model variables.
    refs = extract_variable_references('LOOKUP("some label", Population)')
    assert refs == {"some label", "Population"}


def test_quoted_identifiers_extracted_as_refs():
    refs = extract_variable_references('"net growth rate" * Population')
    assert refs == {"net growth rate", "Population"}


def test_quoted_identifier_with_function_call():
    refs = extract_variable_references('MAX("carrying capacity" - Population, 0)')
    assert "carrying capacity" in refs


def test_extract_quoted_references_skips_reserved_and_numeric():
    assert extract_quoted_references('"TIME" + "100" + "real var"') == {"real var"}


def test_unresolved_quoted_ref_is_warning_not_error():
    model = StellaModel("Quoted")
    model.add_stock("Population", "100")
    model.add_aux("k", '"no such variable" * 2')
    issues = validate_model(model)
    quoted_issues = [e for e in issues if e.category == "unresolved_quoted_reference"]
    assert len(quoted_issues) == 1
    assert quoted_issues[0].severity == "warning"
    assert not any(e.category == "undefined_variable" for e in issues)


def test_resolved_quoted_ref_participates_in_validation():
    model = StellaModel("Quoted")
    model.add_stock("Population", "100")
    model.add_aux("net growth rate", "0.1")
    model.add_flow("growth", '"net growth rate" * Population', to_stock="Population")
    issues = validate_model(model)
    # The quoted ref resolves to a real variable: no undefined/unresolved
    # issues, but the missing-connection warnings fire for it like any ref.
    assert not any(
        e.category in ("undefined_variable", "unresolved_quoted_reference")
        for e in issues
    )
    missing = [e for e in issues if e.category == "missing_connection"]
    assert any("net growth rate" in e.message for e in missing)


def test_circular_dependency_check_ignores_unresolved_quoted_refs():
    model = StellaModel("Quoted")
    model.add_aux("a", '"not a variable" + 1')
    issues = validate_model(model)
    assert not any(e.category == "circular_dependency" for e in issues)


def test_sync_connectors_handles_quoted_refs():
    model = StellaModel("QuotedSync")
    model.add_stock("Population", "100")
    model.add_aux("net growth rate", "0.1")
    model.add_flow(
        "growth", '"net growth rate" * Population + "ignore me"',
        to_stock="Population",
    )
    summary = model.sync_connectors_from_equations()
    endpoints = {(c.from_var, c.to_var) for c in model.connectors}
    assert ("net_growth_rate", "growth") in endpoints
    assert ("Population", "growth") in endpoints
    assert not any("ignore" in f for f, _ in endpoints)
    assert summary["added"] == 2


def test_xmile_and_validator_use_same_reference_extraction():
    model = StellaModel("ParserConsistency")
    equation = 'MAX(Stock_A, "net growth rate") + aux_1'

    xmile_refs = model._extract_variable_refs(equation)
    validator_refs = ModelValidator(model)._extract_variable_references(equation)

    # Both layers see the same candidates; the xmile layer normalizes
    # quoted display names to internal keys, the validator returns raw
    # refs and normalizes at membership-check time.
    assert xmile_refs == {"Stock_A", "net_growth_rate", "aux_1"}
    assert validator_refs == {"Stock_A", "net growth rate", "aux_1"}


def test_sync_connectors_from_equations_adds_missing_and_preserves_existing():
    """Connector sync should add missing equation dependencies without duplicating."""
    model = StellaModel("Sync")
    model.add_stock("S", "100")
    model.add_aux("k", "0.1")
    model.add_aux("modifier", "2")
    model.add_flow("loss", "S * k * modifier", from_stock="S")
    existing = model.add_connector("S", "loss")

    summary = model.sync_connectors_from_equations()

    endpoints = {(connector.from_var, connector.to_var) for connector in model.connectors}
    assert endpoints == {("S", "loss"), ("k", "loss"), ("modifier", "loss")}
    assert existing.uid == 1
    assert summary == {"added": 2, "existing": 1}


def test_rename_matches_whole_references_and_preserves_labels():
    model = StellaModel()
    model.add_aux("rate", "2")
    model.add_aux("growth rate", "0.1")
    model.add_stock("X", '"growth rate"')
    model.add_flow("input", '"growth rate" + growth_rate + rate', to_stock="X")
    model.add_aux("label", 'LOOKUP("rate description", rate)')
    model.rename_variable("rate", "k")
    assert model.flows["input"].equation == '"growth rate" + growth_rate + k'
    assert model.auxs["label"].equation == 'LOOKUP("rate description", k)'
    model.rename_variable("growth_rate", "base value")
    assert model.stocks["X"].initial_value == '"base value"'
    assert model.flows["input"].equation == '"base value" + base_value + k'
    with pytest.raises(ValueError, match="referenced"):
        model.delete_variable("base value")


def test_declared_names_win_over_legacy_tokens_but_not_function_calls():
    model = StellaModel()
    model.add_aux("e", "1")
    model.add_aux("LOG", "0.1")
    model.add_aux("q", "LOG(2) + e + 1e-5")
    model.sync_connectors_from_equations()
    assert [(c.from_var, c.to_var) for c in model.connectors] == [("e", "q")]
    assert not any(i.category == "unused_variable" and i.variable == "e" for i in validate_model(model))
    with pytest.raises(ValueError, match="referenced"):
        model.delete_variable("e")
    model.rename_variable("LOG", "k")
    assert model.auxs["q"].equation == "LOG(2) + e + 1e-5"
    model.rename_variable("e", "factor")
    assert model.auxs["q"].equation == "LOG(2) + factor + 1e-5"


def test_initializers_and_instantaneous_flow_loops_are_checked():
    model = StellaModel()
    model.add_stock("Tank", "Missing")
    model.add_flow("input", "factor", to_stock="Tank")
    model.add_aux("factor", "input + 1")
    errors = [e for e in validate_model(model) if e.severity == "error"]
    assert {e.category for e in errors} == {"undefined_variable", "circular_dependency"}
    assert any(e.variable == "Tank" and "Missing" in e.message for e in errors)
    model.update_stock("Tank", initial_value="0")
    model.update_aux("factor", equation="Tank + 1")
    assert not any(e.severity == "error" for e in validate_model(model))


@pytest.mark.parametrize("name", ["β", "δ18O"])
def test_unicode_renames_and_operators_preserve_references(name):
    model = StellaModel()
    model.add_aux(name, "7")
    model.add_aux("a", "5")
    model.add_aux("b", "3")
    output = model.add_aux("output", f"{name} + 1")
    assert model._extract_variable_refs(output.equation) == {name}
    model.rename_variable(name, "a-b")
    assert output.equation == '"a-b" + 1'
    with pytest.raises(ValueError, match="referenced"):
        model.delete_variable("a-b")
    model.rename_variable("a-b", name)
    assert model._extract_variable_refs(output.equation) == {name}
    with pytest.raises(ValueError, match="new_name"):
        model.rename_variable(name, 'bad"name')
    assert name in model.auxs


@pytest.mark.parametrize("function", ["DELAY", "DELAY1", "DELAY3", "SMTH1", "SMTH3",
                                      "SMTHN", "DELAYN"])
def test_implicit_initial_value_keeps_dependency(function):
    model = StellaModel()
    args = "MAX(y, 1), 2" + (", 3" if function.endswith("N") else "")
    model.add_aux("x", f"{function}({args})")
    model.add_aux("y", "x + 1")
    assert any(e.category == "circular_dependency" for e in validate_model(model))
    model.update_aux("x", equation=f"{function}({args}, 0)")
    assert not any(e.category == "circular_dependency" for e in validate_model(model))
    model.update_aux("x", equation=f"{function}({args}, y)")
    assert any(e.category == "circular_dependency" for e in validate_model(model))


def test_previous_is_not_an_instantaneous_dependency():
    model = StellaModel()
    model.add_stock("Tank", "0")
    model.add_flow("input", "factor", to_stock="Tank")
    model.add_aux("factor", "PREVIOUS(MAX(input, 0), 0)")
    assert not any(e.category == "circular_dependency" for e in validate_model(model))
    with pytest.raises(ValueError, match="referenced"):
        model.delete_variable("input")
    model.update_aux("factor", equation="PREVIOUS(input, 0) + input")
    assert any(e.category == "circular_dependency" for e in validate_model(model))
