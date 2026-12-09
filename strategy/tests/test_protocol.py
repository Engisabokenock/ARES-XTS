"""Contract 2: the wire protocol. Same fixtures as gateway/src/tests/protocol.test.ts,
plus a cross-language session against the real TypeScript gateway link."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from ares.core.paths import CONTRACTS_DIR, REPO_ROOT
from ares.live import protocol as P

VALID = [json.loads(line) for line in (CONTRACTS_DIR / "wire_valid.jsonl").read_text().splitlines() if line]
INVALID = [json.loads(line) for line in (CONTRACTS_DIR / "wire_invalid.jsonl").read_text().splitlines() if line]


def test_fixtures_cover_every_message_type():
    schema = json.loads((CONTRACTS_DIR / "wire.schema.json").read_text())
    assert {m["type"] for m in VALID} == set(schema["properties"]["type"]["enum"])


@pytest.mark.parametrize("msg", VALID, ids=lambda m: m["type"])
def test_valid_messages_pass(msg):
    assert P.errors(msg) == []
    assert P.decode(P.encode(msg)) == msg


@pytest.mark.parametrize("case", INVALID, ids=lambda c: c["why"])
def test_invalid_messages_fail(case):
    assert P.errors(case["msg"]) != []
    with pytest.raises(P.ProtocolError):
        P.encode(case["msg"])


def test_message_builder_stamps_latency_and_validates():
    m = P.message("place", 1, 2, clientId="q-1", side="BUY", price="1.5", qty="0.1", postOnly=True)
    assert len(m["lat"]) == 1 and m["lat"][0] > 0
    with pytest.raises(P.ProtocolError):
        P.message("place", 1, 2, clientId="q-1", side="BUY", price="1.5", qty="0.1", postOnly=False)
    with pytest.raises(P.ProtocolError):
        P.decode(b"not json\n")


def test_link_client_refuses_non_local_hosts():
    with pytest.raises(ValueError):
        P.LinkClient("10.0.0.1", 1)


GATEWAY = REPO_ROOT / "gateway"
TSX = GATEWAY / "node_modules" / "tsx" / "dist" / "cli.mjs"


@pytest.mark.skipif(shutil.which("node") is None or not TSX.exists(), reason="node or gateway dependencies missing")
def test_cross_language_session_with_the_gateway():
    """The TypeScript link server speaks to the Python client: every message either side
    sends passes the other's validation, a place is acknowledged exactly once even if
    repeated, and heartbeats flow."""
    proc = subprocess.Popen(
        ["node", str(TSX), "src/index.ts", "link-selftest", "--port", "0"],
        cwd=Path(GATEWAY),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        line = proc.stdout.readline()  # "listening <port>"
        assert line.startswith("listening"), proc.stderr.read()
        port = int(line.split()[1])
        with P.LinkClient("127.0.0.1", port) as c:
            hello = c.recv()
            assert hello["type"] == "status" and hello["connected"] is True
            received = [c.recv() for _ in range(3)]  # snapshot, depth, trade from the gateway
            assert [m["type"] for m in received] == ["snapshot", "depth", "trade"]
            assert all(len(m["lat"]) >= 2 for m in received)  # hops appended on the gateway side
            place = P.message(
                "place", 1, 1, clientId="q-xl-1", side="BUY", price="66990.00", qty="0.0001", postOnly=True
            )
            c.send(place)
            c.send(place)  # repeated: must be acknowledged once only
            c.send(P.message("heartbeat", 1, 1))
            c.send(P.message("cancel_all", 1, 1))
            seen = []
            while True:
                m = c.recv()
                seen.append(m["type"])
                if m["type"] == "status" and m["message"] == "selftest done":
                    break
            assert seen.count("order_ack") == 1
            assert "heartbeat" in seen
            assert "cancel_ack" in seen
    finally:
        proc.terminate()
        proc.wait(timeout=10)


def _mutations(msg):
    """Each valid message with one field dropped, retyped, or given a bad value, plus extras."""
    yield {**msg, "extra": 1}
    for k, v in msg.items():
        yield {x: y for x, y in msg.items() if x != k}
        for bad in (None, True, -1, 1.5, "", "x", "-0.1", "1e5", [], {}):
            if bad != v or type(bad) is not type(v):
                yield {**msg, k: bad}
        if isinstance(v, str):
            yield {**msg, k: v + " "}
            yield {**msg, k: "0"}
        if isinstance(v, list):
            yield {**msg, k: v + [v[0]] if v else [1]}
            yield {**msg, k: v + ["x"]}


def test_fast_check_agrees_with_the_schema_on_fixtures_and_mutations():
    # check() is the hot-path validator; jsonschema is the reference. They must agree on
    # whether a message is valid for every fixture and thousands of near misses.
    cases = VALID + [c["msg"] for c in INVALID] + [m for msg in VALID for m in _mutations(msg)]
    assert len(cases) > 1000
    disagree = [(m, P.check(m), P.errors(m)) for m in cases if (P.check(m) is None) != (P.errors(m) == [])]
    assert disagree == [], disagree[:3]
