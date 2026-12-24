"""Semantic round-trip and structured-difference evaluation tests."""

from __future__ import annotations

import copy
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from stella_mcp import __version__
from stella_mcp.model_types import ISEE_NS, XMILE_NS
from stella_mcp.xmile import StellaModel, parse_stmx
from stella_mcp.xmile_export import model_to_xml
from tests.support.corpus_manifest import load_external_corpus_manifest
from tests.support.model_fidelity import (
    compare_model_fidelity,
    model_semantic_signature,
    structured_diff,
)

_CORPUS_ROOT = Path(__file__).parent / "fixtures" / "external_corpus"


@pytest.mark.parametrize(
    "xml", ["<html/>", "<xmile/>", '<xmile xmlns="urn:other"><model/></xmile>']
)
@pytest.mark.parametrize("mode", ["strict", "permissive"])
def test_unrelated_xml_is_not_an_empty_model(tmp_path, xml, mode):
    source = tmp_path / "unrelated.xml"
    source.write_text(xml)
    with pytest.raises(ValueError, match="XMILE"):
        parse_stmx(str(source), compat_mode=mode)


def test_generated_header_identifies_actual_product():
    root = ET.fromstring(StellaModel().to_xml(auto_layout=False))
    product = root.find("{*}header/{*}product")
    assert (product.text, product.get("version")) == ("stella-mcp", __version__)
    assert root.findtext("{*}header/{*}vendor") != "isee systems, inc."


def test_native_producer_uuid_and_settings_are_not_replaced_on_save(tmp_path):
    source = _CORPUS_ROOT.parent / "compat_corpus" / "stella_4_1_1_growth.stmx"
    original = ET.parse(source)
    model = parse_stmx(str(source), compat_mode="strict")
    assert model.source_uuid == model.uuid == original.findtext("{*}header/{*}uuid")
    for native in (False, True):
        saved = ET.fromstring(
            model.to_xml(auto_layout=False, for_stella=native, compat_mode="strict")
        )
        for path in (
            "{*}header/{*}uuid",
            "{*}header/{*}vendor",
            "{*}header/{*}product",
            "{*}sim_specs",
        ):
            before, after = original.find(path), saved.find(path)
            assert (before.text.strip(), before.attrib) == (after.text.strip(), after.attrib)
        assert saved.find("{*}header/{urn:stella-mcp}writer").get("version") == __version__
    model.uuid = "new-copy"
    copy_path = tmp_path / "copy.stmx"
    copy_path.write_text(model.to_xml(auto_layout=False))
    reopened = parse_stmx(str(copy_path))
    assert reopened.uuid == "new-copy"
    assert reopened.source_uuid == model.source_uuid
    assert (
        len(
            ET.fromstring(reopened.to_xml(auto_layout=False)).findall(
                "{*}header/{urn:stella-mcp}writer"
            )
        )
        == 1
    )


def test_view_metadata_aliases_and_fractional_geometry_survive(tmp_path):
    source = tmp_path / "metadata.xmile"
    source.write_text(f"""<xmile xmlns="{XMILE_NS}" xmlns:i="{ISEE_NS}" xmlns:e="urn:extra" e:flag="yes">
      <header e:id="abc"><smile version="1.0" namespace="std"/><name>T</name></header>
      <sim_specs i:sim_duration="7" i:restore_on_start="true" i:simulation_delay="0.03" />
      <model name="Primary"><variables e:info="detail">
        <stock name="S" i:name="shadow"><eqn>1</eqn></stock>
        <aux name="My_rate"><eqn>3</eqn></aux>
      </variables><views e:version="2">
        <view type="stock_flow" background="blue" i:show_pages="true" i:popup_graphs_are_comparative="false">
          <stock name="S" x="10.25" y="12.5" width="21.75" height="18.5"><e:info>abc</e:info></stock>
          <aux name="My_rate" x="10" y="20"><e:info>def</e:info></aux>
          <group name="G" x="0.5" y="1.125" width="4.5" height="10.25"/>
          <alias uid="9"><of>S</of></alias>
          <connector uid="10"><from><alias uid="9"/></from><to>My_rate</to></connector>
        </view>
        <view type="interface"><e:note>line one
line two</e:note></view>
      </views></model></xmile>""")
    original = ET.parse(source)
    model = parse_stmx(str(source))
    saved = ET.fromstring(model.to_xml(auto_layout=False))
    for warnings in (model.compatibility_warnings, model.last_export_warnings):
        assert "alias" in " ".join(warnings).lower()
        assert "view" in " ".join(warnings).lower()
        assert "metadata" in " ".join(warnings).lower()
    assert saved.get("{urn:extra}flag") == "yes"
    for path in (
        "{*}header",
        "{*}header/{*}smile",
        "{*}sim_specs",
        "{*}model",
        "{*}model/{*}variables",
        ".//{*}views",
        ".//{*}view",
        ".//{*}variables/{*}stock",
        ".//{*}variables/{*}aux",
    ):
        assert original.find(path).attrib.items() <= saved.find(path).attrib.items()
    for tag in ("stock", "group"):
        path = f".//{{*}}view/{{*}}{tag}"
        for key in ("x", "y", "width", "height"):
            assert float(saved.find(path).get(key)) == float(original.find(path).get(key))
    assert [node.text for node in saved.findall(".//{urn:extra}info")] == ["abc", "def"]
    assert saved.find(".//{*}connector/{*}from/{*}alias").get("uid") == "9"
    assert saved.findtext(".//{urn:extra}note") == "line one\nline two"


@pytest.mark.parametrize("dt", [0.2500000000001, 0.30000000000000004])
def test_simulation_and_output_settings_keep_representable_precision(dt):
    model = StellaModel()
    model.sim_specs.start = 0.12345678901234567
    model.sim_specs.stop = 123.12345678901234
    model.sim_specs.dt = dt
    model.view_page_width = 777.1234567890123
    for views in (True, False):
        root = ET.fromstring(model_to_xml(model, auto_layout=False, include_views=views))
        for field in ("start", "stop", "dt"):
            assert float(root.findtext(f"{{*}}sim_specs/{{*}}{field}")) == getattr(
                model.sim_specs, field
            )
        if views:
            assert float(root.find(".//{*}view").get("page_width")) == model.view_page_width


def test_import_resolves_only_unambiguous_references(tmp_path):
    source = tmp_path / "references.xmile"
    source.write_text("""<xmile><model><variables>
       <stock name="Tank"><eqn>0</eqn><inflow>INFLOW_rate</inflow></stock>
       <flow name="Inflow rate"><eqn>1</eqn></flow>
       <group name="G"><entity name="TANK"/></group>
     </variables><views><view>
       <connector uid="1"><from>tank</from><to>INFLOW RATE</to></connector>
     </view></views></model></xmile>""")
    model = parse_stmx(str(source), compat_mode="strict")
    assert model.modules["G"].members == ["Tank"]
    assert model.stocks["Tank"].inflows == ["Inflow_rate"]
    assert model.flows["Inflow_rate"].to_stock == "Tank"
    assert (model.connectors[0].from_var, model.connectors[0].to_var) == ("Tank", "Inflow_rate")


def test_preserve_nested_source_metadata_and_reciprocal_attributes(tmp_path):
    source = tmp_path / "source.xmile"
    source.write_text("""<xmile xmlns:e="urn:extra">
      <header><name xml:lang="en">T</name><uuid e:flag="Y">abc&amp;def</uuid></header>
      <sim_specs><start e:id="origin">0</start><stop e:id="end">1</stop>
        <dt reciprocal="1" e:id="step">4</dt></sim_specs>
      <model><variables><aux name="one&#10;two"><eqn>2</eqn></aux></variables></model>
    </xmile>""")
    model = parse_stmx(str(source), compat_mode="strict")
    assert model.sim_specs.dt == 0.25
    root = ET.fromstring(model.to_xml(auto_layout=False, compat_mode="strict"))
    assert root.find(".//{*}variables/{*}aux").get("name") == "one\ntwo"
    assert root.findtext("{*}header/{*}uuid") == "abc&def"
    assert root.find("{*}header/{*}uuid").get("{urn:extra}flag") == "Y"
    assert root.find("{*}header/{*}name").get("{http://www.w3.org/XML/1998/namespace}lang") == "en"
    for tag, value in (("start", "origin"), ("stop", "end"), ("dt", "step")):
        assert root.find(f"{{*}}sim_specs/{{*}}{tag}").get("{urn:extra}id") == value
    assert any("metadata" in message for message in model.compatibility_warnings)


@pytest.mark.parametrize(
    "specs",
    [
        "<start>NaN</start>",
        "<stop>Infinity</stop>",
        "<dt>-inf</dt>",
        '<dt reciprocal="maybe">4</dt>',
        "<dt/>",
        "<dt>1</dt><dt>2</dt>",
    ],
)
def test_invalid_declared_time_settings_cannot_pass_strict_import(tmp_path, specs):
    source = tmp_path / "bad-time.xmile"
    source.write_text(f"<xmile><sim_specs>{specs}</sim_specs><model/></xmile>")
    with pytest.raises(ValueError, match="sim_specs"):
        parse_stmx(str(source), compat_mode="strict")


def _fixture_path(fixture):
    return _CORPUS_ROOT / fixture["model"]["path"]


def test_structured_diff_uses_stable_json_pointer_paths():
    before = {"a/b": {"tilde~key": 1}, "removed": [1]}
    after = {"a/b": {"tilde~key": 2}, "added": True}

    assert structured_diff(before, after) == [
        {"path": "/a~1b/tilde~0key", "kind": "changed", "before": 1, "after": 2},
        {"path": "/added", "kind": "added", "before": None, "after": True},
        {"path": "/removed", "kind": "removed", "before": [1], "after": None},
    ]


def test_model_semantic_signature_is_independent_of_uuid():
    manifest = load_external_corpus_manifest()
    fixture = manifest["fixtures"][0]
    model = parse_stmx(str(_fixture_path(fixture)), compat_mode="strict")
    copied = copy.deepcopy(model)
    copied.uuid = "different-metadata-uuid"

    assert model_semantic_signature(copied) == model_semantic_signature(model)
    comparison = compare_model_fidelity(model, copied)
    assert comparison["semantic_equal"] is True
    assert comparison["metadata_changes"] == [
        {
            "path": "/uuid",
            "kind": "changed",
            "before": model.uuid,
            "after": "different-metadata-uuid",
        }
    ]


def test_model_semantic_signature_covers_supported_view_semantics():
    manifest = load_external_corpus_manifest()
    fixture = next(item for item in manifest["fixtures"] if item["id"] == "sdx_teacup")
    before = parse_stmx(str(_fixture_path(fixture)), compat_mode="strict")
    after = copy.deepcopy(before)
    after.view_page_width += 1
    after.stocks["teacup_temperature"].label_side = "left"

    changes = compare_model_fidelity(before, after)["semantic_changes"]

    assert changes == [
        {
            "path": "/variables/stocks/0/label_side",
            "kind": "changed",
            "before": before.stocks["teacup_temperature"].label_side,
            "after": "left",
        },
        {
            "path": "/view/page_width",
            "kind": "changed",
            "before": before.view_page_width,
            "after": before.view_page_width + 1,
        },
    ]


@pytest.mark.parametrize("fixture_id", ["sdx_sir", "sdx_teacup"])
def test_supported_external_fixture_preserves_semantics(fixture_id, tmp_path):
    manifest = load_external_corpus_manifest()
    fixture = next(item for item in manifest["fixtures"] if item["id"] == fixture_id)
    model = parse_stmx(str(_fixture_path(fixture)), compat_mode="strict")
    output = tmp_path / f"{fixture_id}.stmx"
    output.write_text(model.to_xml(auto_layout=False, compat_mode="strict"), encoding="utf-8")
    roundtripped = parse_stmx(str(output), compat_mode="strict")

    comparison = compare_model_fidelity(model, roundtripped)

    assert comparison["semantic_equal"] is True, comparison["semantic_changes"]


def test_targeted_edit_changes_only_requested_supported_fields(tmp_path):
    manifest = load_external_corpus_manifest()
    fixture = next(item for item in manifest["fixtures"] if item["id"] == "sdx_teacup")
    original = parse_stmx(str(_fixture_path(fixture)), compat_mode="strict")
    edited = copy.deepcopy(original)
    edited.auxs["room_temperature"].equation = "70 + 0"
    edited.sim_specs.stop = 100
    output = tmp_path / "edited-teacup.stmx"
    output.write_text(edited.to_xml(auto_layout=False, compat_mode="strict"), encoding="utf-8")
    roundtripped = parse_stmx(str(output), compat_mode="strict")

    comparison = compare_model_fidelity(original, roundtripped)

    assert comparison["semantic_changes"] == [
        {
            "path": "/sim_specs/stop",
            "kind": "changed",
            "before": 30.0,
            "after": 100.0,
        },
        {
            "path": "/variables/auxiliaries/1/equation",
            "kind": "changed",
            "before": "70",
            "after": "70 + 0",
        },
    ]
