"""Source-backed workflows at the actual MCP boundary, using synthetic files."""

import asyncio
from hashlib import sha256

import pytest

from stella_mcp import server
from stella_mcp.model_types import XMILE_NS
from stella_mcp.source_xml import index_xml


def call(tool, *, reject=False, **args):
    result = asyncio.run(server.call_tool(tool, args))
    assert result.is_error == reject, result.content
    return result.structured_content


@pytest.fixture
def source(tmp_path):
    server._clear_session_store()
    path = tmp_path / "input.stmx"
    text = f'''<xmile xmlns="{XMILE_NS}" xmlns:x="{XMILE_NS}" xmlns:v="urn:test">
<!-- café --><v:metadata a="&amp;"/><model><variables>
<aux name="area"><v:eqn>9</v:eqn><x:eqn>1</x:eqn></aux>
</variables></model></xmile>'''
    path.write_bytes(text.replace("\n", "\r\n").encode("utf-8-sig"))
    return path


def load(path):
    return call("read_model", filepath=str(path), compat_mode="strict")["document"]


def audit(source, expected):
    output = source.with_name("copy.stmx")
    call("save_model", filepath=str(output), auto_layout=False)
    assert output.read_bytes() == expected


def test_revision_preview_and_atomic_patch(source):
    before = source.read_bytes()
    rev = load(source)["revision"]
    assert rev == sha256(before).hexdigest()
    args = dict(name="area", equation="IF TIME < 5 THEN 2 ELSE 3", expected_revision=rev)
    preview = call("update_aux", dry_run=True, **args)
    assert preview["dry_run"]
    assert call("inspect_model")["document"]["revision"] == rev
    change = call("update_aux", **args)["document"]
    assert change == preview["document"]
    assert change["changes"][0]["before"] == "1"
    call("update_aux", reject=True, **args)
    output = source.with_name("preview.stmx")
    call("save_model", filepath=str(output), dry_run=True)
    call("save_model", filepath=str(output), expected_revision=rev, reject=True)
    call("save_model", filepath=str(output), auto_layout=True, reject=True)
    assert not output.exists()
    audit(source, before.replace(b">1<", b">IF TIME &lt; 5 THEN 2 ELSE 3<"))
    assert source.read_bytes() == before


def test_duplicate_in_same_scope_refused(source):
    source.write_bytes(
        source.read_bytes().replace(
            b"</variables>", b'<aux name="area"><eqn>7</eqn></aux></variables>'
        )
    )
    call("read_model", filepath=str(source), compat_mode="strict", reject=True)


def test_module_preserves_duplicate_internal_name(source):
    data = source.read_bytes().replace(
        b"</xmile>",
        b'<model name="Inner"><variables>'
        b'<aux name="area"><eqn>1</eqn></aux></variables></model></xmile>',
    )
    source.write_bytes(data)
    assert "xmile.nested_models" in load(source)["protected_features"]
    call("get_model_xml")
    assert not call("validate_model")["passed"]
    call("update_aux", name="area", equation="4")
    call("update_aux", name="Inner.area", equation="2", reject=True)
    audit(source, data.replace(b">1<", b">4<", 1))


def test_indexed_equation_cannot_be_replaced_by_scalar(source):
    data = (
        source.read_bytes()
        .replace(b"<model>", b'<dimensions><dim name="D" size="2"/></dimensions><model>')
        .replace(
            b"</variables>",
            b'<aux name="indexed"><dimensions><dim name="D"/></dimensions>'
            b'<element subscript="1"><eqn>1</eqn></element>'
            b'<element subscript="2"><eqn>2</eqn></element></aux></variables>',
        )
    )
    source.write_bytes(data)
    assert "xmile.arrays" in load(source)["protected_features"]
    for value in ("0", "4"):
        call("update_aux", name="indexed", equation=value, reject=True)
    call("update_aux", name="area", equation="2")
    audit(source, data.replace(b">1<", b">2<", 1))


@pytest.mark.parametrize(
    "replacement",
    [b"", b"<eqn>1<!--keep--></eqn>", b"<eqn><![CDATA[1]]></eqn>", b"<eqn>1</eqn><eqn>1</eqn>"],
)
def test_non_plain_target_refusal(source, replacement):
    data = source.read_bytes().replace(b"<x:eqn>1</x:eqn>", replacement)
    source.write_bytes(data)
    load(source)
    call("update_aux", name="area", equation="3", reject=True)
    audit(source, data)


def test_refusal_keeps_last_successful_edit(source):
    load(source)
    call("update_aux", name="area", equation="3")
    for bad in ("1e999", "area + 1", "1</eqn>", "IF TIME > 4 THEN 5"):
        call("update_aux", name="area", equation=bad, reject=True)
    call("delete_variable", name="area", reject=True)
    call("rename_variable", old_name="area", new_name="other", reject=True)
    call("update_aux", name="missing", equation="42", reject=True)
    audit(source, source.read_bytes().replace(b">1<", b">3<"))


@pytest.mark.parametrize("race", ["input", "output", "cancel", "failure"])
def test_prepublication_race(source, race, monkeypatch):
    load(source)
    out = source.with_name("new.stmx")

    async def progress(done, total, message):
        if done:
            if race == "cancel":
                raise asyncio.CancelledError
            if race == "input":
                source.write_bytes(b"changed")
            if race == "output":
                out.write_bytes(b"competing")

    async def fail(fn):
        raise OSError("injected")

    if race == "failure":
        monkeypatch.setattr(server.jobs, "commit", fail)
    job = server.call_tool("save_model", {"filepath": str(out)}, progress=progress)
    if race == "cancel":
        with pytest.raises(asyncio.CancelledError):
            asyncio.run(job)
    else:
        assert asyncio.run(job).is_error
    assert not list(source.parent.glob(".stella-*"))
    if race == "output":
        assert out.read_bytes() == b"competing"
    else:
        assert not out.exists()


@pytest.mark.parametrize("xml", [b"<!DOCTYPE xmile><xmile/>", b"<xmile>", b"\x00x", b"<x>\xff</x>"])
def test_reject_unsafe_xml(xml):
    with pytest.raises(ValueError):
        index_xml(xml)


def test_passive_append_only_changes_two_sections(source):
    before = source.read_bytes().replace(
        b"</model>",
        b'<views><view type="stock_flow"><aux name="area" x="300" y="430"/></view></views></model>',
    )
    source.write_bytes(before)
    load(source)
    call("add_stock", name="Count", initial_value=0, x=577, y=195)
    call("add_flow", name="Inlet", equation="area", to_stock="Count", x=300, y=195)
    out = source.with_name("copy.stmx")
    call("save_model", filepath=str(out), reject=True)
    assert not out.exists()
    call("add_connector", from_var="area", to_var="Inlet")
    call("save_model", filepath=str(out))
    call("save_model", filepath=str(out), dry_run=True, reject=True)
    data = out.read_bytes()
    assert data.count(b"<inflow>Inlet</inflow>") == 1
    assert data.count(b"<from>area</from><to>Inlet</to>") == 1
    for end in [b"</variables>", b"</view>"]:
        start = data.index(b'<stock name="Count"')
        data = data[:start] + data[data.index(end, start) :]
    assert data == before == source.read_bytes()


def test_builder_edits_bypass_busy_workers(monkeypatch):
    server._clear_session_store()
    call("create_model", name="Simple")

    def denied(*args):
        pytest.fail("builder entered worker queue")

    monkeypatch.setattr(server._workspace_store.jobs, "admit", denied)
    call("add_stock", name="Water", initial_value=0)
