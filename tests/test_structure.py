import asyncio
import hashlib
import json
from xml.etree.ElementTree import fromstring

import pytest

from stella_mcp import server
from stella_mcp.model_types import XMILE_NS
from stella_mcp.structure import cycles, graph


def xml(body, drawings=""):
    return f'<xmile xmlns="{XMILE_NS}"><model><variables>{body}</variables><views><view type="stock_flow">{drawings}</view></views></model></xmile>'


def aux(name, eq):
    return f'<aux name="{name}"><eqn>{eq}</eqn></aux>'


def inspect(body, drawings=""):
    return graph(fromstring(xml(body, drawings)))


def test_cycle_annotations():
    body = '<stock name="Tank"><eqn>1</eqn><outflow>Loss</outflow></stock><flow name="Loss"><eqn>Tank</eqn></flow>'
    c = '<connector polarity="-" delay_mark="true"><from>Tank</from><to>Loss</to></connector>'
    result = inspect(
        body,
        c + c.replace('"-"', '"+"') + c.replace("Tank", "Loss") + c.replace("Tank", "<alias/>"),
    )
    assert result["cycles"] == [[0, 1]]
    nominal, link = result["edges"]
    assert nominal["basis"] == "incidence" and nominal["inferred"] == "-"
    assert link["declared"] == ["+", "-"] and link["conflict"]
    assert link["delay_mark"] and not link["delay_syntax"]
    assert result["unmatched_annotations"] == 2
    assert inspect(body, c)["edges"][1]["conflict"]
    both = body.replace("</stock>", "<inflow>Loss</inflow></stock>")
    assert inspect(both)["edges"][0]["inferred"] == "conflict"


@pytest.mark.parametrize(
    "eq,signs",
    [
        ("x", ["+"]),
        ("-x", ["-"]),
        ("x+y", ["+", "+"]),
        ("x-y", ["+", "-"]),
        ("x*y", ["contextual"] * 2),
        ("abs(x)", ["nonmonotone"]),
        ("DELAY(x, 2)", ["unknown"]),
    ],
)
def test_signs(eq, signs):
    result = inspect(aux("x", "1") + aux("y", "2") + aux("z", eq))
    assert [e["inferred"] for e in result["edges"]] == signs
    assert result["edges"][0]["delay_syntax"] == eq.startswith("DELAY")


@pytest.mark.parametrize(
    "eq", ["x*x", "x+TIME", "x+DT", "IF x THEN y ELSE z", "x/0", "__import__('os')", "(x)"]
)
def test_no_partial_expression(eq):
    result = inspect(aux("x", "1") + aux("z", eq))
    assert result["edges"] == [] and result["omitted"] == [1]


@pytest.mark.parametrize(
    "body",
    [
        aux("x", "absent"),
        aux("x", "1") + aux("X", "2"),
        aux("x", "1") * 129,
        '<module name="m"/>',
        '<stock name="s"><queue/><eqn>2</eqn></stock>',
        aux("x", "1" * 257),
        aux("x" * 49, "1"),
        '<aux name="x"><dimensions/></aux>',
        '<aux name="x"><eqn>1</eqn><eqn>2</eqn></aux>',
    ],
)
def test_refuse(body):
    with pytest.raises(ValueError):
        inspect(body)


def test_limits():
    names = [f"n{i:047}" for i in range(128)]
    body = "".join(aux(name, name + "+" + names[(i + 1) % 128]) for i, name in enumerate(names))
    result = inspect(body)
    assert len(result["edges"]) == 256 and len(result["nodes"]) == 128
    assert len(json.dumps(result)) < 65000
    assert result == inspect(body)
    assert result["cycles"] == [[i] for i in range(32)]
    assert set(result["cycle_limits"]) == {"depth", "count"}
    assert cycles([(i, j) for i in range(22) for j in range(i + 1, 22)])[1] == ["depth", "visits"]
    with pytest.raises(ValueError, match="connector_limit"):
        inspect(aux("x", "1"), "<connector/>" * 257)


def test_dispatch(tmp_path):
    server._clear_session_store()
    path = tmp_path / "source.stmx"
    data = xml(aux("x", "2") + aux("y", "x")).encode()
    path.write_bytes(data)

    def call(tool, **args):
        return asyncio.run(server.call_tool(tool, dict(model_id="m", **args))).structured_content

    rev = call("read_model", filepath=str(path), compat_mode="strict")["document"]["revision"]
    assert rev == hashlib.sha256(data).hexdigest()
    result = call("structural_evidence", expected_revision=rev)
    assert result["revision"] == rev and result["scope"] == "partial_structure_only"
    assert not result["engine_invoked"] and len(result["edges"]) == 1
    assert call("inspect_model")["document"]["revision"] == rev
    dest = tmp_path / "copy.stmx"
    call("save_model", filepath=str(dest), auto_layout=False)
    assert dest.read_bytes() == path.read_bytes() == data
    call("update_aux", name="x", equation="3")
    assert call("structural_evidence", expected_revision=rev)["error"]["reason"] == "stale_revision"
