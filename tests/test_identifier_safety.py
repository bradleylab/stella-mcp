"""Stella reserved-identifier validation and compatibility behavior."""

from __future__ import annotations

import asyncio

import pytest

from stella_mcp import server as server_mod
from stella_mcp.equation_parser import (
    StellaReservedIdentifierError,
    is_stella_reserved_identifier,
)
from stella_mcp.templates import load_template_model
from stella_mcp.validator import validate_model
from stella_mcp.xmile import GraphicalFunction, StellaModel, parse_stmx


@pytest.mark.parametrize("variant", [
    "flow_rate", "FLOW__RATE", "Flow\nRate", "Flow\\nRate", '"Flow Rate"', "Flow\u00a0Rate",
])
def test_ambiguous_edit_is_atomic(variant):
    model = StellaModel()
    model.add_stock("Flow Rate", "1")
    model.add_aux("Scale", "2")
    with pytest.raises(ValueError, match="already exists"):
        model.add_flow(variant, "0", from_stock="Flow Rate")
    with pytest.raises(ValueError):
        model.rename_variable("Scale", variant)
    table = GraphicalFunction(name=variant, xpts=[0, 1], ypts=[1, 2])
    with pytest.raises(ValueError):
        model.update_aux("Scale", equation="3", graphical_function=table)
    assert not model.flows and not model.stocks["Flow_Rate"].outflows
    assert model.auxs["Scale"].equation == "2"


def test_named_lookup_and_unicode_references():
    model = StellaModel()
    gf = GraphicalFunction(name="Straße", xpts=[0, 1], ypts=[1, 2])
    model.add_aux("Curve", "TIME", graphical_function=gf)
    with pytest.raises(ValueError):
        model.add_aux("STRASSE", "1")
    model.add_aux("Café Rate", "1")
    model.add_aux("Other", '"CAFÉ rate" + Café_Rate + Café_Rate_2')
    model.add_connector("CAFÉ__Rate", "Other")
    model.rename_variable("Café Rate", "Price")
    assert model.auxs["Other"].equation == '"Price" + Price + Café_Rate_2'
    assert model.connectors[0].from_var == "Price"


def test_ambiguous_reference_blocks_repair(tmp_path):
    path = tmp_path / "ambiguous.xmile"
    path.write_text("""<xmile><model><variables>
        <aux name="Rate"><eqn>1</eqn></aux><aux name="rate"><eqn>2</eqn></aux>
        <aux name="Price"><eqn>Rate + "rate" + RATE</eqn></aux>
        </variables></model></xmile>""")
    m = parse_stmx(str(path))
    with pytest.raises(ValueError, match="RATE"):
        m.rename_variable("rate", "Cost")
    assert m.auxs["Price"].equation == 'Rate + "rate" + RATE' and "rate" in m.auxs
    m.update_aux("Price", equation='Rate + "rate"')
    m.rename_variable("rate", "Cost")
    assert m.auxs["Price"].equation == 'Rate + "Cost"'
    assert not m.identifier_collisions()


@pytest.mark.parametrize("first, second", [
    ("Flow Rate", "Flow_Rate"), ("Flow_Rate", "Flow Rate"), ("Rate", "Rate"),
])
def test_collapsed_import_stays_incomplete_after_rename(tmp_path, first, second):
    path = tmp_path / "duplicate.xmile"
    path.write_text(f"""<xmile><model><variables>
        <aux name="{first}"><eqn>1</eqn></aux><aux name="{second}"><eqn>2</eqn></aux>
        </variables></model></xmile>""")
    m = parse_stmx(str(path))
    warnings = str(m.compatibility_warnings)
    assert all(name in warnings for name in [first, second, "aux[1]", "aux[2]"])
    m.rename_variable(first, "New")
    assert any(e.severity == "error" for e in validate_model(m))
    with pytest.raises(ValueError, match="original"):
        m.to_xml(auto_layout=False)


def test_incomplete_source_refuses_all_model_outputs(tmp_path, monkeypatch):
    monkeypatch.setenv("STELLA_MCP_TEMPLATE_DIR", str(tmp_path))
    path = tmp_path / "source.xmile"
    path.write_text("""<xmile><model><variables>
        <aux name="K"><eqn>1</eqn></aux><aux name="K"><eqn>2</eqn></aux>
        </variables></model></xmile>""")
    server_mod._clear_session_store()

    def call(tool, **args):
        return asyncio.run(server_mod.call_tool(tool, {"model_id": "broken", **args}))

    assert call("read_model", filepath=str(path), compat_mode="strict").is_error
    assert not call("read_model", filepath=str(path)).is_error
    assert not call("validate_model").structured_content["passed"]
    for tool, kwargs in [
        ("get_model_xml", {}), ("save_model", {"filepath": str(tmp_path / "bad.stmx")}),
        ("save_as_template", {"template_name": "bad"}), ("simulate", {}),
    ]:
        result = call(tool, **kwargs)
        assert result.is_error and "original" in result.content[0].text
    assert not (tmp_path / "bad.stmx").exists()
    with pytest.raises(ValueError, match="original"):
        asyncio.run(server_mod.read_resource("stella://models/broken"))
    server_mod._clear_session_store()


def test_identifier_predicate_excludes_legacy_parser_only_aliases():
    assert is_stella_reserved_identifier("beta") is True
    assert is_stella_reserved_identifier("GAMMA") is True
    assert is_stella_reserved_identifier("time") is True
    assert is_stella_reserved_identifier("GRAPH") is False
    assert is_stella_reserved_identifier("beta_1") is False


def test_model_resource_must_not_hide_import_conflict(tmp_path):
    path = tmp_path / "conflict.xmile"
    path.write_text("""<xmile><model><variables>
        <aux name="K"><eqn>1</eqn></aux><aux name="k"><eqn>2</eqn></aux>
        </variables></model></xmile>""")
    server_mod._clear_session_store()
    server_mod._set_current_model(parse_stmx(str(path)), "ambiguous")
    with pytest.raises(ValueError, match="Ambiguous"):
        asyncio.run(server_mod.read_resource("stella://models/ambiguous"))
    server_mod._clear_session_store()
    assert is_stella_reserved_identifier("transmission rate") is False


def test_validator_warns_for_reserved_identifiers():
    model = StellaModel("Reserved")
    model.add_aux("beta", "0.3")
    model.add_aux("safe rate", "0.1")

    issues = validate_model(model)

    reserved = [issue for issue in issues if issue.category == "reserved_identifier"]
    assert [(issue.severity, issue.variable) for issue in reserved] == [("warning", "beta")]


def test_permissive_export_warns_but_strict_export_rejects(tmp_path):
    model = StellaModel("Reserved")
    model.add_aux("beta", "0.3")

    xml = model.to_xml(auto_layout=False, compat_mode="permissive")
    assert 'aux name="beta"' in xml
    assert any("may be renamed by Stella" in warning for warning in model.last_export_warnings)

    with pytest.raises(StellaReservedIdentifierError) as caught:
        model.to_xml(auto_layout=False, compat_mode="strict")
    assert caught.value.details == {"identifiers": ["beta"]}

    path = tmp_path / "reserved.stmx"
    path.write_text(xml, encoding="utf-8")
    permissive = parse_stmx(str(path), compat_mode="permissive")
    assert any("may be renamed by Stella" in warning for warning in permissive.compatibility_warnings)
    with pytest.raises(StellaReservedIdentifierError):
        parse_stmx(str(path), compat_mode="strict")


def test_mcp_strict_export_returns_structured_reserved_identifier_error(tmp_path):
    server_mod._clear_session_store()
    model = StellaModel("Reserved")
    model.add_aux("gamma", "0.1")
    server_mod._set_current_model(model, "reserved")

    result = asyncio.run(
        server_mod.call_tool(
            "save_model",
            {
                "model_id": "reserved",
                "filepath": str(tmp_path / "reserved.stmx"),
                "auto_layout": False,
                "compat_mode": "strict",
            },
        )
    )

    assert result.is_error is True
    assert result.structured_content["error"] == {
        "code": "reserved_identifier",
        "message": "Stella-reserved variable identifiers: gamma",
        "category": "compatibility",
        "identifiers": ["gamma"],
    }


def test_builtin_sir_uses_stella_safe_parameter_names():
    _, model = load_template_model("sir")

    assert set(model.auxs) == {"transmission_rate", "recovery_rate", "population_total"}
    assert model.flows["infection"].equation == (
        "transmission_rate * Susceptible * Infected / population_total"
    )
    assert model.flows["recovery"].equation == "recovery_rate * Infected"
    assert not [
        issue for issue in validate_model(model) if issue.category == "reserved_identifier"
    ]
    model.to_xml(auto_layout=False, compat_mode="strict")


@pytest.mark.parametrize("force", [False, True])
def test_delete_must_not_bind_ambiguous_equation_to_survivor(tmp_path, force):
    path = tmp_path / "ambiguous.xmile"
    path.write_text("""<xmile><model><variables>
        <aux name="Rate"><eqn>1</eqn></aux><aux name="rate"><eqn>2</eqn></aux>
        <aux name="Total"><eqn>RATE</eqn></aux></variables></model></xmile>""")
    model = parse_stmx(str(path))
    with pytest.raises(ValueError, match="Ambiguous reference"):
        model.delete_variable("Rate", force=force)
    assert "Rate" in model.auxs and model.identifier_collisions()


@pytest.mark.parametrize("name", ["if", "time", "PI"])
def test_renaming_reserved_names_preserves_operators_and_constants(name):
    m = StellaModel()
    m.add_aux(name, "3")
    m.add_aux("Value", f'IF TIME > PI THEN "{name}" ELSE 0')
    m.rename_variable(name, "Price")
    assert m.auxs["Value"].equation == 'IF TIME > PI THEN "Price" ELSE 0'
