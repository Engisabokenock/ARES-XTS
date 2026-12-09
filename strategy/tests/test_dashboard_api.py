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


def raw_get(url, path):
    """GET a path exactly as given (urllib would not send '..' through untouched)."""
    import http.client
    from urllib.parse import urlsplit

    u = urlsplit(url)
    c = http.client.HTTPConnection(u.hostname, u.port, timeout=5)
    try:
        c.request("GET", path)
        r = c.getresponse()
        return r.status, r.getheader("Content-Type"), r.read()
    finally:
        c.close()


def test_metrics_endpoint_serves_prometheus_text():
    s = DashboardServer(
        lambda: STATE,
        lambda: PARAMS,
        print,
        print,
        TOKEN,
        metrics=lambda: "# TYPE ares_decisions_total counter\nares_decisions_total 3\n",
    ).start()
    try:
        code, ctype, body = raw_get(s.url, "/metrics")
        assert code == 200 and ctype.startswith("text/plain; version=0.0.4")
        assert b"ares_decisions_total 3" in body
    finally:
        s.stop()


def test_no_metrics_or_static_files_unless_configured(server):
    assert raw_get(server.url, "/metrics")[0] == 404
    assert raw_get(server.url, "/")[0] == 404


def test_static_files_stay_inside_their_directory(tmp_path):
    static = tmp_path / "dist"
    (static / "ui").mkdir(parents=True)
    (static / "index.html").write_text("<!doctype html><title>ares</title>")
    (static / "ui" / "app.js").write_text("export {};")
    (static / "notes.txt").write_text("not a served type")
    (tmp_path / "secret.html").write_text("outside")
    s = DashboardServer(lambda: STATE, lambda: PARAMS, print, print, TOKEN, static_dir=static).start()
    try:
        code, ctype, body = raw_get(s.url, "/")
        assert (code, ctype) == (200, "text/html; charset=utf-8") and b"<title>ares</title>" in body
        code, ctype, _ = raw_get(s.url, "/ui/app.js?v=1")
        assert (code, ctype) == (200, "text/javascript; charset=utf-8")
        assert raw_get(s.url, "/ui/../index.html")[0] == 200  # resolves inside: fine
        for bad in (
            "/../secret.html",
            "/ui/../../secret.html",
            "/" + (tmp_path / "secret.html").as_posix(),
            "//" + (tmp_path / "secret.html").as_posix().lstrip("/"),
            "/notes.txt",
            "/ui",
            "/missing.js",
        ):
            code, _, body = raw_get(s.url, bad)
            assert code == 404 and b"outside" not in body, bad
        # The API keeps its own routes; an unknown /api/ path is a 404, not a file lookup.
        assert raw_get(s.url, "/api/state")[0] == 200
        assert raw_get(s.url, "/api/index.html")[0] == 404
    finally:
        s.stop()
