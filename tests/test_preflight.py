import asyncio
import hashlib
import json
import sys
from dataclasses import replace
from xml.etree.ElementTree import fromstring

import pytest

from stella_mcp import preflight, server
from stella_mcp.model_types import XMILE_NS

SPEC = '<sim_specs method="Euler" time_units="Years"><start>0</start><stop>0.3</stop><dt>0.1</dt></sim_specs>'


@pytest.mark.parametrize(
    "spec,code",
    [
        ("", "spec_count"),
        (SPEC * 2, "spec_count"),
        (SPEC.replace("Euler", "RK4"), "method"),
        (SPEC.replace("0.1", "1e999999"), "dt"),
        (SPEC.replace("0.1", "NaN"), "dt"),
        (SPEC.replace("0.1", "0"), "range"),
        (SPEC.replace("0.1", "0.2"), "unaligned"),
        (SPEC.replace("0.1", "0.0001"), "step_limit"),
        (SPEC.replace("<dt>", '<dt reciprocal="true">'), "reciprocal"),
        (SPEC.replace("</dt>", "</dt><save_step>2</save_step>"), "save_interval"),
        (SPEC.replace("Years", "secret/path").replace("Euler", "secret/path"), "time_units"),
    ],
)
def test_policy(spec, code):
    result = preflight.screen(fromstring("<xmile>" + spec + "</xmile>"), 0)
    assert code in {f["code"] for f in result[1]}
    assert "secret" not in json.dumps(result)


def test_structure():
    root = fromstring(
        "<xmile><model><variables><module/><dimensions/><non_negative/></variables></model></xmile>"
    )
    assert {f["code"] for f in preflight.screen(root, 1)[1]} == {
        "modules",
        "arrays",
        "nonnegative",
        "preserved",
        "spec_count",
    }


@pytest.mark.parametrize(
    "body,extra,expected",
    [
        ("<views><style><module/></style></views>", "", {}),
        ('<views><view><module name="a"/></view></views>', "", {}),
        ('<variables><module name="a"/></variables>', "", {"modules": 1}),
        ("", '<model name="a"/>', {"additional_models": 1}),
        (
            '<variables><module name="a"/><module name="b"/></variables>'
            "<views><style><module/></style><view><module/><module/></view></views>",
            '<model name="a"><style><module/></style></model>'
            '<model name="b"><style><module/></style></model>',
            {"modules": 2, "additional_models": 2},
        ),
        (
            "<variables><x:module/></variables><x:variables><module/></x:variables>",
            "<x:model><variables><module/></variables></x:model>",
            {},
        ),
        (
            '<variables><module name="a"/></variables><views><view><module name="a"/>'
            '</view><view><module name="a"/></view></views>',
            "",
            {"modules": 1},
        ),
    ],
    ids=["style", "view", "declaration", "definition", "combined", "foreign", "repeated"],
)
def test_module_counts(body, extra, expected):
    root = fromstring(
        f'<xmile xmlns="{XMILE_NS}" xmlns:x="urn:foreign">{SPEC}'
        f"<model>{body}</model>{extra}</xmile>"
    )
    assert {f["code"]: f["count"] for f in preflight.screen(root, 0)[1]} == expected


def test_revision_and_refusals(tmp_path, monkeypatch):
    server._clear_session_store()
    path = tmp_path / "test.stmx"
    data = f'<xmile xmlns="{XMILE_NS}">{SPEC}<model><variables><aux name="cost"><eqn>2</eqn></aux></variables></model></xmile>'.encode()
    path.write_bytes(data)

    def call(tool, **args):
        return asyncio.run(server.call_tool(tool, dict(model_id="a", **args))).structured_content

    rev = call("read_model", filepath=str(path), compat_mode="strict")["document"]["revision"]

    def check():
        return call(preflight.NAME, expected_revision=rev)

    result = check()
    assert result["settings"]["steps"] == 3 and result["findings"] == []
    assert not result["execution_available"] and result["compatibility"] == "not_assessed"
    assert "simlin" not in sys.modules
    assert result["revision"] == hashlib.sha256(data).hexdigest()
    new = call("update_aux", name="cost", equation="3")["document"]["revision"]
    assert check()["error"]["reason"] == "stale_revision"
    rev = new
    assert check()["revision"] == rev and path.read_bytes() == data
    model = server.get_model("a")[1]
    original = model.document
    for payload, code in [
        (b"<bad", "invalid_snapshot"),
        (b"x" * (2**20 + 1), "snapshot_too_large"),
    ]:
        monkeypatch.setattr(model, "document", replace(original, current=payload))
        rev = hashlib.sha256(payload).hexdigest()
        assert check()["error"]["reason"] == code
    monkeypatch.setattr(model, "document", replace(original, strict=False))
    assert check()["error"]["reason"] == "strict_source_required"
    monkeypatch.setattr(model, "document", original)
    rev = new
    path.write_bytes(b"changed")
    assert check()["error"]["reason"] == "source_changed"
