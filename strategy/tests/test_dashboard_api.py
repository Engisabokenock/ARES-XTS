"""Contract 4: the dashboard API. Responses validate against the contract schemas."""

import json
import time
import urllib.error
import urllib.request

import pytest
from jsonschema import Draft202012Validator

from ares.api.server import DashboardServer
from ares.core.paths import CONTRACTS_DIR

STATE = json.loads((CONTRACTS_DIR / "dashboard_state.example.json").read_text())
STATE_SCHEMA = Draft202012Validator(json.loads((CONTRACTS_DIR / "dashboard_state.schema.json").read_text()))
PARAMS_SCHEMA = Draft202012Validator(json.loads((CONTRACTS_DIR / "dashboard_params.schema.json").read_text()))
PARAMS = {
    "v": 1,
    "version": "2026-12-04_v1",
    "symbol": "BTCUSDT",
    "fitted_on": {"from": "2026-11-09", "to": "2026-12-02"},
    "validation": {"report": "data/reports/2026-12-04_v1.html", "dsr": 0.97, "pbo": 0.12},
    "live_ready": True,
}
TOKEN = "test-token-0123456789"


@pytest.fixture()
def server():
    calls = []
    s = DashboardServer(
        lambda: STATE,
        lambda: PARAMS,
        lambda r: calls.append(("kill", r)),
        lambda: calls.append(("resume", None)),
        TOKEN,
        stream_hz=10,
    ).start()
    s.calls = calls
    yield s
    s.stop()


def get(url):
    with urllib.request.urlopen(url, timeout=5) as r:
        return r.status, json.loads(r.read())


def post(url, token=None, body=None):
    req = urllib.request.Request(
        url, data=json.dumps(body or {}).encode(), method="POST", headers={"Content-Type": "application/json"}
    )
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status
    except urllib.error.HTTPError as e:
        return e.code


def test_example_fixture_matches_the_schema():
    assert not list(STATE_SCHEMA.iter_errors(STATE))
    assert not list(PARAMS_SCHEMA.iter_errors(PARAMS))


def test_state_and_params_endpoints(server):
    code, body = get(server.url + "/api/state")
    assert code == 200 and not list(STATE_SCHEMA.iter_errors(body))
    code, body = get(server.url + "/api/params")
    assert code == 200 and not list(PARAMS_SCHEMA.iter_errors(body))
    with pytest.raises(urllib.error.HTTPError):
        get(server.url + "/api/nothing")


def test_stream_sends_state_events_at_the_configured_rate(server):
    t0 = time.monotonic()
    events = []
    with urllib.request.urlopen(server.url + "/api/stream", timeout=5) as r:
        assert r.headers["Content-Type"] == "text/event-stream"
        while len(events) < 5:
            line = r.readline().decode()
            if line.startswith("data: "):
                events.append(json.loads(line[6:]))
    elapsed = time.monotonic() - t0
    assert all(not list(STATE_SCHEMA.iter_errors(e)) for e in events)
    assert 0.3 < elapsed < 2.0  # 5 events at 10 Hz


def test_kill_and_resume_need_the_bearer_token(server):
    assert post(server.url + "/api/kill") == 401
    assert post(server.url + "/api/kill", token="wrong-token-0123456789") == 401
    assert server.calls == []
    assert post(server.url + "/api/kill", token=TOKEN, body={"reason": "test"}) == 200
    assert post(server.url + "/api/resume", token=TOKEN) == 200
    assert server.calls == [("kill", "test"), ("resume", None)]


def test_refuses_public_binding_and_weak_tokens():
    with pytest.raises(ValueError, match="localhost"):
        DashboardServer(dict, dict, print, print, TOKEN, host="0.0.0.0")
    with pytest.raises(ValueError, match="token"):
        DashboardServer(dict, dict, print, print, "short")
