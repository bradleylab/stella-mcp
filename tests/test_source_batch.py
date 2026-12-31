"""Synthetic source transactions at the public dispatch boundary."""

import asyncio
import hashlib
import subprocess
import sys

import pytest

from stella_mcp import server, source_batch
from stella_mcp.model_types import XMILE_NS


def call(tool="batch_edit", reject=False, **args):
    result = asyncio.run(server.call_tool(tool, dict(model_id="m", **args)))
    assert result.is_error == reject, result.content
    return result.structured_content


@pytest.fixture
def doc(tmp_path):
    server._clear_session_store()
    path = tmp_path / "test.stmx"
    costs = "".join(f'<aux name="cost{i}"><eqn>{i}</eqn></aux>' for i in range(300))
    path.write_text(f"""<xmile xmlns="{XMILE_NS}" xmlns:v="urn:test">
    <v:metadata><!-- unchanged --></v:metadata>
    <dimensions><dim name="D" size="2"/></dimensions>
    <model><variables>{costs}
    <aux name="indexed"><dimensions><dim name="D"/></dimensions>
    <element subscript="1"><eqn>1</eqn></element>
    <element subscript="2"><eqn>2</eqn></element></aux>
    </variables></model>
    <model name="Inner"><variables><aux name="cost1"><eqn>1</eqn></aux></variables></model>
    </xmile>""")
    rev = call("read_model", filepath=str(path), compat_mode="strict")["document"]["revision"]
    return path, dict(
        request_id="r",
        expected_revision=rev,
        edits=[dict(name=f"cost{i}", before=str(i), after="999") for i in range(10)],
    )


def status():
    return call(action="status", request_id="r")


def test_external_visibility_and_rollback(doc):
    path, req = doc
    out = path.with_name("new.stmx")
    journal = path.with_name("observations")
    probe = """
import hashlib, pathlib, sys
source, target, journal = map(pathlib.Path, sys.argv[1:])
def observe(p):
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else 'absent'
with journal.open('a') as log:
    print(observe(source), observe(target), file=log)
"""
    def observe():
        subprocess.run([sys.executable, "-I", "-c", probe, path, out, journal], check=True)

    # Positive control: the independent reader must detect an exposed prefix.
    out.write_bytes(b"prefix")
    observe()
    out.unlink()
    bad = req["edits"] + [{"operation": "add_stock", "name": "New"}]
    error = call(**dict(req, edits=bad), reject=True)["error"]
    assert error["index"] == 10 and "Only parent scalar" in error["message"]
    assert call("query_scalars")["revision"] == req["expected_revision"]
    observe()
    receipt = call(**apply(req))
    save = dict(model_id="m", filepath=str(out), auto_layout=False,
                expected_revision=receipt["revision"])

    async def interrupt(done, *_):
        if done:
            observe()
            raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(server.call_tool("save_model", save, progress=interrupt))
    observe()
    assert status() == receipt
    result = asyncio.run(server.call_tool("save_model", save))
    assert "AI usage trust" in result.content[0].text
    observe()
    assert journal.read_text().splitlines() == [
        req["expected_revision"] + " " + value for value in (
            hashlib.sha256(b"prefix").hexdigest(), "absent", "absent", "absent",
            receipt["revision"]
        )
    ]
    server._clear_session_store()
    reopened = call("read_model", filepath=str(out), compat_mode="strict")
    assert reopened["document"]["revision"] == receipt["revision"]


def apply(req):
    return dict(req, action="apply", preview_digest=call(**req)["preview_digest"])


def test_atomic_recovery(doc):
    path, req = doc
    original = path.read_bytes()
    page = call("query_scalars")
    assert len(page["rows"]) == 50
    assert len(call("query_scalars", cursor=page["cursor"])["rows"]) == 50
    call("query_scalars", cursor=page["cursor"], names=["cost1"], reject=True)
    rows = call("query_scalars", names=["cost1", "indexed", "Inner.cost1"])["rows"]
    assert [r["eligible"] for r in rows] == [True, False, False]
    commit = apply(req)
    assert status()["status"] == "unknown"
    assert call("query_scalars") == page
    call(**commit)  # lose the response
    receipt = status()
    assert receipt["status"] == "committed" and receipt["diff"] == req["edits"]
    receipt["diff"].clear()
    assert call(**commit) == status()
    assert len(status()["diff"]) == 10
    call("query_scalars", cursor=page["cursor"], reject=True)
    call(**dict(commit, edits=req["edits"][:1]), reject=True)
    call(**dict(req, request_id="other"), reject=True)
    out = path.with_name("output.stmx")
    call("save_model", filepath=str(out), auto_layout=False, expected_revision=status()["revision"])
    expected = original
    for i in range(10):
        expected = expected.replace(f"<eqn>{i}</eqn>".encode(), b"<eqn>999</eqn>", 1)
    assert path.read_bytes() == original and out.read_bytes() == expected
    server._clear_session_store()
    assert status()["status"] == "unknown"


@pytest.mark.parametrize(
    "last",
    [
        dict(name="indexed"),
        dict(name="missing"),
        dict(after="1e999"),
        dict(before="9 "),
        dict(name="cost0", before="999", after="0"),
    ],
)
def test_last_failure_no_hidden_repair(doc, last):
    path, req = doc
    original = path.read_bytes()
    req["edits"][-1].update(last)
    assert call(**req, reject=True)["error"]["index"] == 9
    assert status()["status"] == "unknown"
    assert call("query_scalars")["revision"] == req["expected_revision"]
    assert path.read_bytes() == original


def test_cancel_before_swap(doc):
    _, req = doc
    args = dict(apply(req), model_id="m")

    async def cancel(done, *_):
        if done:
            raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(server.call_tool("batch_edit", args, progress=cancel))
    assert status()["status"] == "unknown"
    assert call("query_scalars")["revision"] == req["expected_revision"]


def test_replay_after_later_edit_is_historical(doc):
    _, req = doc
    commit = apply(req)
    receipt = call(**commit)
    call("update_aux", name="cost0", equation="5")
    assert call(**commit) == receipt
    assert call("query_scalars", names=["cost0"])["rows"][0]["equation"] == "5"
    assert status() == receipt


def test_capacity_and_stale_apply(doc, monkeypatch):
    _, req = doc
    commit = apply(req)
    monkeypatch.setattr(source_batch, "MAX_RECEIPTS", 0)
    call(**commit, reject=True)
    monkeypatch.setattr(source_batch, "MAX_RECEIPTS", 1)
    call("update_aux", name="cost50", equation="9")
    call(**commit, reject=True)
    assert status()["status"] == "unknown"


def test_no_permissive_bypass(doc):
    path, req = doc
    server._clear_session_store()
    call("read_model", filepath=str(path), compat_mode="permissive")
    call("query_scalars", reject=True)
    call(**req, reject=True)


def test_reopened_instance_rejects_old_apply(doc):
    path, req = doc
    commit = apply(req)
    server._clear_session_store()
    call("read_model", filepath=str(path), compat_mode="strict")
    call(**commit, reject=True)
    assert status()["status"] == "unknown"


def test_competing_apply_and_read(doc):
    _, req = doc
    first = apply(req)
    second = apply(dict(req, request_id="second"))

    async def race():
        return await asyncio.gather(
            server.call_tool("batch_edit", dict(first, model_id="m")),
            server.call_tool("query_scalars", dict(model_id="m", names=["cost0", "cost9"])),
            server.call_tool("batch_edit", dict(second, model_id="m")),
        )

    one, read, two = asyncio.run(race())
    assert one.is_error != two.is_error
    assert [r["equation"] for r in read.structured_content["rows"]] in [["0", "9"], ["999", "999"]]
