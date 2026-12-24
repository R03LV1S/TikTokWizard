import json

from tw_worker.__main__ import PROTOCOL, handle


def _req(method, **kw):
    return json.dumps({"protocol": PROTOCOL, "correlation_id": "c-1", "kind": "request",
                       "method": method, **kw})


def test_ping_roundtrip_preserves_correlation_id():
    r = handle(_req("ping", payload={"x": 1}))
    assert r["kind"] == "response" and r["correlation_id"] == "c-1" and r["payload"]["echo"] == {"x": 1}


def test_unknown_method_fails_closed():
    assert handle(_req("nope"))["kind"] == "error"


def test_foreign_protocol_rejected():
    r = handle(json.dumps({"protocol": "x/9", "correlation_id": "c", "method": "ping"}))
    assert r["kind"] == "error" and "protocol" in r["payload"]["message"]


def test_capabilities_always_lists_cpu():
    assert "cpu" in handle(_req("capabilities"))["payload"]["backends"]
