import json
from xml.etree.ElementTree import fromstring

import pytest

from stella_mcp.model_types import ISEE_NS
from stella_mcp.structure import graph
from tests.test_structure import aux, xml


def claims(target="y", source="x"):
    return f'<v:dependencies xmlns:v="{ISEE_NS}"><var name="{target}"><in>{source}</in></var></v:dependencies>'


def read(body):
    return graph(fromstring(xml(body)))


def lookup(name, text):
    return aux(name, text).replace("</aux>", "<gf/></aux>")


def test_lookup_binding_and_reorder():
    x = aux("x", "y")
    known = read(x + lookup("y", "X"))
    assert known == read(lookup("y", "X") + x)
    record = known["lookup_inputs"][0]
    assert record == dict(
        target=1,
        source=0,
        status="direct",
        sign="unknown",
        response="unknown",
        locator="model/variables/aux:y/eqn",
    )
    assert known["cycles"] == []
    for expr, status in [("missing", "unresolved"), ("x/2", "opaque"), ("TIME", "opaque")]:
        result = read(x + lookup("y", expr))
        item = result["lookup_inputs"][0]
        assert item["status"] == status and item["source"] is None and item["reason"]
        assert result["edges"] == known["edges"] and not result["cycles"]


def test_drawing_conflicts_do_not_resolve_lookup():
    body = aux("x", "1") + lookup("y", "x") + claims()
    mark = '<connector polarity="+"><from>x</from><to>y</to></connector>'
    result = graph(fromstring(xml(body, mark + mark.replace("+", "-"))))
    assert result["unmatched_annotations"] == 2 and not result["edges"]
    assert result["lookup_inputs"] == read(body)["lookup_inputs"]
    assert result["declared_inputs"][0]["status"] == "not_assessable"


def test_lookup_saturation_and_placement():
    body = "".join(lookup(f"x{i}", "x0") for i in range(128))
    assert len(read(body)["lookup_inputs"]) == 128
    with pytest.raises(ValueError, match="node_limit"):
        read(body + lookup("extra", "x0"))
    for bad in [
        lookup("x", "1").replace("<gf/>", "<gf/><gf/>"),
        lookup("x", "1").replace("aux", "stock"),
        aux("x", "1") + "<gf/>",
    ]:
        with pytest.raises(ValueError):
            read(bad)


def test_separate():
    body = aux("x", "y") + aux("y", "1")
    result = read(body + claims())
    assert result["declared_inputs"][0]["status"] == "unconfirmed"
    assert not result["cycles"]
    result["declared_inputs"] = []
    assert json.dumps(result) == json.dumps(read(body))
    assert read(body + claims("x", "y"))["declared_inputs"][0]["status"] == "observed"


def test_lookup_breaks_cycle():
    body = aux("x", "y") + aux("y", "x").replace("</aux>", "<gf/></aux>")
    r = read(body + claims())
    assert r["lookup_targets"] == r["omitted"] == [1]
    assert r["declared_inputs"][0]["status"] == "not_assessable"
    assert not r["cycles"] and len(r["edges"]) == 1
    assert r["edges"][0]["source"] == 1
    assert (
        read(aux("x", "1") + aux("y", "x/2") + claims())["declared_inputs"][0]["status"]
        == "not_assessable"
    )


@pytest.mark.parametrize(
    "bad",
    [
        claims("missing"),
        claims() + claims(),
        claims().replace(ISEE_NS, "urn:foreign"),
        claims().replace("<in>", "<in extra='1'>"),
        claims().replace("</var>", "<in>x</in></var>"),
        "<flow name='z'><eqn>x</eqn><gf/></flow>",
    ],
)
def test_fail_closed(bad):
    with pytest.raises(ValueError):
        read(aux("x", "1") + aux("y", "x") + bad)


@pytest.mark.parametrize("name", ["a b", "a_b"])
def test_collision(name):
    with pytest.raises(ValueError):
        read(aux(r"a\nb", "1") + aux(name, "2"))


def test_claim_limit():
    body = "".join(aux(f"x{i}", "1") for i in range(17))
    rows = "".join(
        f'<var name="x{i}">' + "".join(f"<in>x{j}</in>" for j in range(16)) + "</var>"
        for i in range(16)
    )
    wrap = f'<v:dependencies xmlns:v="{ISEE_NS}">' + rows
    assert len(read(body + wrap + "</v:dependencies>")["declared_inputs"]) == 256
    with pytest.raises(ValueError, match="claim_limit"):
        read(body + wrap + '<var name="x16"><in>x0</in></var></v:dependencies>')
