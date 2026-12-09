"""The live runner's message handling, without a gateway (M7): every venue report maps to
exactly the Trader report the backtest's exchange would have produced, and the operator
commands, refusals, state and metrics behave as documented in ares/live/runner.py.

The Trader's report() is wrapped so each test can assert the exact report sequence."""

import json
from types import SimpleNamespace

import pytest
from jsonschema import Draft202012Validator
from test_mm_backtest import tight_params, zero_fee_config, zero_latency_sim

from ares.core import engine as E
from ares.core.paths import CONTRACTS_DIR
from ares.live import protocol as P
from ares.live.runner import BLOCKING_PLAN_FLAGS, LiveRefused, LiveRunner, RunnerSettings, dec, quote_reason

STATE_SCHEMA = Draft202012Validator(json.loads((CONTRACTS_DIR / "dashboard_state.schema.json").read_text()))
T0 = 1_793_600_000_000
BUY, SELL = 1, -1
ACK, REJECT, FILL, CANCELLED, CANCEL_REJECT, MARKET_DONE = (
    E.REP_ACK,
    E.REP_REJECT,
    E.REP_FILL,
    E.REP_CANCELLED,
    E.REP_CANCEL_REJECT,
    E.REP_MARKET_DONE,
)


def config(**live):
    cfg = zero_fee_config(orders_per_min=10_000)
    cfg["live"]["require_validation"] = False
    cfg["live"].update(live)
    return cfg


def params():
    return tight_params(gamma=0.001, tau=1.0, k=(100.0, 100.0, 100.0))


def make_runner(library, tmp_path, warm=True, **settings):
    """A runner with the Trader's reports recorded. warm: one book 200 ms before T0, so the
    first regime vector is in and the next book quotes (the very first decision is "pulled")."""
    s = RunnerSettings(session="t1", log_dir=tmp_path, fill_check=False, **settings)
    r = LiveRunner(library, config(), params(), zero_latency_sim(), s)
    r.reports = []  # (type, order id, side, px, qty, fee) as the Trader received them
    inner = r.trader.report

    def report(type_, oid, side, px=0.0, qty=0.0, fee=0.0):
        r.reports.append((type_, oid, side, px, qty, fee))
        return inner(type_, oid, side, px, qty, fee)

    r.trader.report = report
    if warm:
        assert placed(book(r, T0 - 200)) == {}
    return r


@pytest.fixture()
def runner(library, tmp_path):
    r = make_runner(library, tmp_path)
    yield r
    r.close()


def msg(type_, ts=T0, **fields):
    return P.message(type_, ts, ts, **fields)


def book(r, ts=T0, bid=67000.00, ask=67000.10):
    """A full book snapshot around bid/ask; returns what the runner sends back."""
    out = r.handle(
        msg(
            "snapshot",
            ts,
            lastUpdateId=1,
            bids=[[f"{bid:.2f}", "1.5"], [f"{bid - 0.01:.2f}", "3"]],
            asks=[[f"{ask:.2f}", "1.5"], [f"{ask + 0.01:.2f}", "3"]],
        )
    )
    for m in out:
        assert P.check(m) is None, m
    return out


def placed(out):
    return {m["side"]: m for m in out if m["type"] == "place"}


def quoting(r):
    """Quote both sides and acknowledge them; returns {side: clientId}."""
    p = placed(book(r))
    assert set(p) == {"BUY", "SELL"}, "the tight test parameters quote both sides"
    for m in p.values():
        r.handle(msg("order_ack", clientId=m["clientId"], exchangeId="1", status="NEW"))
    return {s: m["clientId"] for s, m in p.items()}


def oid(cid):
    return int(cid.rsplit("-", 1)[1])


# ---------------------------------------------------------------- orders out


def test_a_book_places_two_post_only_quotes_with_session_ids(runner):
    p = placed(book(runner))
    assert set(p) == {"BUY", "SELL"}
    for m in p.values():
        assert m["postOnly"] is True and m["clientId"].startswith("q-t1-")
        assert float(m["qty"]) > 0
    assert float(p["BUY"]["price"]) < float(p["SELL"]["price"])
    assert runner.reports == []  # nothing is reported to the engine before the venue answers


def test_an_order_ack_is_reported_once(runner):
    cids = quoting(runner)
    acks = [r for r in runner.reports if r[0] == ACK]
    assert sorted(a[1] for a in acks) == sorted(oid(c) for c in cids.values())
    runner.handle(msg("order_ack", clientId=cids["BUY"], exchangeId="1", status="NEW"))
    assert [r for r in runner.reports if r[0] == ACK] == acks
    assert all(o.state == 1 for o in runner.trader.orders())  # both live on the book


def test_fills_carry_the_absolute_size_the_order_side_and_the_fee_in_usdt(runner):
    cids = quoting(runner)
    buy, sell = runner.orders[cids["BUY"]], runner.orders[cids["SELL"]]
    runner.handle(
        msg(
            "fill",
            clientId=cids["BUY"],
            qty="0.00004",
            price=f"{buy.px:.2f}",
            fee="0.000000008",
            feeAsset="BTC",
            final=False,
        )
    )
    runner.handle(
        msg(
            "fill",
            clientId=cids["SELL"],
            qty="-0.00003",
            price=f"{sell.px:.2f}",
            fee="0.0004",
            feeAsset="USDT",
            final=False,
        )
    )
    fills = [r for r in runner.reports if r[0] == FILL]
    assert fills[0][1:5] == (oid(cids["BUY"]), BUY, pytest.approx(buy.px), pytest.approx(0.00004))
    assert fills[0][5] == pytest.approx(0.000000008 * buy.px)  # base-asset fee times the price
    assert fills[1][1:6] == (
        oid(cids["SELL"]),
        SELL,
        pytest.approx(sell.px),
        pytest.approx(0.00003),
        pytest.approx(0.0004),
    )
    p = runner.trader.portfolio()
    assert p.inventory_btc == pytest.approx(0.00001)
    assert p.fees_usdt == pytest.approx(0.000000008 * buy.px + 0.0004)
    assert cids["BUY"] in runner.orders  # a partial fill leaves the quote working


def test_fees_in_other_assets_are_charged_at_the_configured_rate(runner):
    runner.config["exchange"]["maker_fee_rate"] = (
        0.0002  # read per fill; zero elsewhere so tight quotes clear the fee floor
    )
    assert runner._fee_usdt(0.5, "USDT", 67000.0, 0.001) == 0.5
    assert runner._fee_usdt(1e-7, "BTC", 67000.0, 0.001) == pytest.approx(0.0067)
    assert runner._fee_usdt(0.0, "BNB", 67000.0, 0.001) == 0.0
    assert runner._fee_usdt(0.0001, "BNB", 67000.0, 0.001) == pytest.approx(0.0002 * 67.0)
    assert runner.metrics.counters["fee_estimated"] == 1


def test_a_final_fill_closes_the_quote(runner):
    cids = quoting(runner)
    o = runner.orders[cids["BUY"]]
    runner.handle(
        msg("fill", clientId=cids["BUY"], qty=dec(o.qty), price=f"{o.px:.2f}", fee="0", feeAsset="USDT", final=True)
    )
    assert cids["BUY"] not in runner.orders and runner.closed[cids["BUY"]].done
    assert [r[0] for r in runner.reports if r[1] == oid(cids["BUY"])] == [ACK, FILL]


@pytest.mark.parametrize(
    "reason,expected,still_open",
    [
        ("", CANCELLED, False),
        ("expired: EXPIRED", CANCELLED, False),
        ("unknown order", CANCEL_REJECT, True),
        ("already closed: FILLED", CANCEL_REJECT, True),
        ("cancel failed: -1021 timestamp", CANCEL_REJECT, True),
    ],
)
def test_cancel_acks_map_to_cancelled_or_cancel_reject(runner, reason, expected, still_open):
    cids = quoting(runner)
    runner.handle(msg("cancel_ack", clientId=cids["SELL"], reason=reason))
    assert runner.reports[-1][:3] == (expected, oid(cids["SELL"]), SELL)
    assert (cids["SELL"] in runner.orders) is still_open


def test_a_rejected_quote_is_reported_and_closed(runner):
    p = placed(book(runner))
    cid = p["BUY"]["clientId"]
    runner.handle(msg("order_reject", clientId=cid, reason="Order would immediately match and take."))
    assert runner.reports == [(REJECT, oid(cid), BUY, 0.0, 0.0, 0.0)]
    assert cid not in runner.orders
    assert runner.metrics.counters["rejects"] == 1


def test_reports_for_unknown_orders_are_counted_not_raised(runner):
    for m in (
        msg("order_ack", clientId="web_1", exchangeId="9", status="NEW"),
        msg("fill", clientId="web_1", qty="0.1", price="1", fee="0", feeAsset="USDT", final=True),
        msg("cancel_ack", clientId="web_1", reason=""),
    ):
        assert runner.handle(m) == []
    assert runner.reports == [] and runner.metrics.counters["report_unknown_order"] == 3


# ---------------------------------------------------------------- unwinds (market orders)


def unwinding(runner):
    """Buy some inventory, then kill: the runner cancels the quotes and sends a market sell."""
    cids = quoting(runner)
    o = runner.orders[cids["BUY"]]
    runner.handle(
        msg("fill", clientId=cids["BUY"], qty=dec(o.qty), price=f"{o.px:.2f}", fee="0", feeAsset="USDT", final=True)
    )
    runner.kill("test")
    out = runner.run_commands()
    markets = [m for m in out if m["type"] == "market"]
    assert len(markets) == 1 and markets[0]["side"] == "SELL" and markets[0]["clientId"].startswith("u-t1-")
    assert {m["clientId"] for m in out if m["type"] == "cancel"} == {cids["SELL"]}
    return markets[0]["clientId"], o.qty


@pytest.mark.parametrize("ending", ["fill", "fill_then_expiry", "expiry", "reject", "reconcile"])
def test_a_market_order_is_done_exactly_once(runner, ending):
    cid, qty = unwinding(runner)
    before = len(runner.reports)
    fill = msg("fill", clientId=cid, qty=f"-{dec(qty)}", price="67000.00", fee="0.006", feeAsset="USDT", final=True)
    expiry = msg("cancel_ack", clientId=cid, reason="expired: EXPIRED")
    seq = {
        "fill": [fill],
        "fill_then_expiry": [fill, expiry, expiry],
        "expiry": [expiry],
        "reject": [msg("order_reject", clientId=cid, reason="insufficient balance"), expiry],
        "reconcile": [msg("reconcile", reason="user-data reconnect", orders=[], balances=[]), expiry],
    }[ending]
    for m in seq:
        runner.handle(m)
    mine = [r[0] for r in runner.reports[before:] if r[1] == oid(cid)]
    assert mine.count(MARKET_DONE) == 1 and mine[-1] == MARKET_DONE
    assert ACK not in mine  # market orders are never acknowledged to the engine
    assert cid not in runner.orders
    if ending == "fill":
        assert runner.trader.portfolio().inventory_btc == pytest.approx(0.0)


# ---------------------------------------------------------------- reconciliation


def test_reconcile_keeps_known_quotes_and_cancels_the_ones_that_vanished(runner):
    cids = quoting(runner)
    resting = [
        {"clientId": cids["BUY"], "exchangeId": "1", "side": "BUY", "price": "1", "qty": "1", "filled": "0"},
        {"clientId": "web_7ad1", "exchangeId": "2", "side": "SELL", "price": "1", "qty": "1", "filled": "0"},
    ]
    out = runner.handle(msg("reconcile", reason="user-data reconnect", orders=resting, balances=[]))
    assert [m["type"] for m in out] == ["reconcile_ack"] and out[0]["keep"] == [cids["BUY"]]
    assert runner.reports[-1][:2] == (CANCELLED, oid(cids["SELL"]))
    assert runner.closed[cids["SELL"]].reconciled_away
    # The vanished order turns out to rest after all: nobody tracks it, so it is cancelled,
    # and the engine hears nothing more about it.
    n = len(runner.reports)
    out = runner.handle(msg("order_ack", clientId=cids["SELL"], exchangeId="3", status="NEW"))
    assert [(m["type"], m["clientId"]) for m in out] == [("cancel", cids["SELL"])]
    assert len(runner.reports) == n and runner.metrics.counters["late_ack_cancelled"] == 1


def test_startup_reconcile_with_nothing_open(runner):
    out = runner.handle(msg("reconcile", reason="startup", orders=[], balances=[]))
    assert [(m["type"], m["keep"]) for m in out] == [("reconcile_ack", [])]
    assert runner.reports == []


# ---------------------------------------------------------------- heartbeats


def test_heartbeats_are_echoed_and_tick_the_clock_only_in_sync_mode(library, tmp_path):
    live = make_runner(library, tmp_path / "live")
    sync = make_runner(library, tmp_path / "sync", sync=True)
    try:
        for r in (live, sync):
            book(r)
        assert live.handle(msg("heartbeat", T0 + 5000, lat=[])) == []
        assert live.clock_ms == T0
        out = sync.handle(msg("heartbeat", T0 + 5000, lat=[]))
        assert [m["type"] for m in out if m["type"] == "heartbeat"] == ["heartbeat"]
        assert out[-1]["type"] == "heartbeat" and out[-1]["ts"] == T0 + 5000
        assert sync.clock_ms == T0 + 5000
        assert sync.metrics.counters["decisions"] > live.metrics.counters["decisions"]  # grid points ran
    finally:
        live.close()
        sync.close()


# ---------------------------------------------------------------- operator commands


def test_kill_pulls_quotes_and_resume_quotes_again(runner):
    quoting(runner)
    runner.kill("drill")
    runner.run_commands()
    assert runner.state()["risk_state"] == "killed"
    runner.resume()
    out = runner.run_commands()
    assert runner.state()["risk_state"] == "ok"
    assert {m["side"] for m in out if m["type"] == "place"} | {
        m["side"] for m in book(runner, T0 + 100) if m["type"] == "place"
    } == {"BUY", "SELL"}


def test_set_alarm_walks_the_health_ladder(runner):
    quoting(runner)
    runner.set_alarm("market_w1", True)
    out = runner.run_commands()
    st = runner.state()
    assert st["health"] == "amber" and st["alarms"]["market_w1"] is True
    # Amber re-quotes smaller: the venue confirms the old cancels and acknowledges the new quotes
    # (the quote manager cancels an order only once it is acknowledged, as in the backtest).
    for m in out:
        if m["type"] == "cancel":
            runner.handle(msg("cancel_ack", clientId=m["clientId"], reason=""))
        elif m["type"] == "place":
            assert float(m["qty"]) < runner.closed[next(iter(runner.closed))].qty
            runner.handle(msg("order_ack", clientId=m["clientId"], exchangeId="2", status="NEW"))
    working = {cid for cid, o in runner.orders.items() if o.kind == "q"}  # amber's narrower, smaller quotes
    assert working
    runner.set_alarm("hmm_cusum", True)  # an HMM alarm is red on its own
    out = runner.run_commands()
    assert runner.state()["health"] == "red"
    assert {m["clientId"] for m in out if m["type"] == "cancel"} == working  # red pulls every quote
    assert not [m for m in out if m["type"] == "place"]
    runner.set_alarm("hmm_cusum", False)
    runner.set_alarm("market_w1", False)
    runner.run_commands()
    assert runner.state()["health"] == "green" and runner.state()["reds_today"] == 1
    assert [a[1:] for a in runner.alarm_log] == [
        ("market_w1", True),
        ("hmm_cusum", True),
        ("hmm_cusum", False),
        ("market_w1", False),
    ]


def test_a_second_red_in_a_day_stops_until_resumed(runner):
    book(runner)
    for _ in range(2):
        runner.set_alarm("hmm_pit", True)
        runner.set_alarm("hmm_pit", False)
        runner.run_commands()
    assert runner.state()["health"] == "stop"
    runner.resume()
    runner.run_commands()
    assert runner.state()["health"] == "green" and runner.state()["reds_today"] == 0


def test_parameter_files_that_fail_validation_are_refused(library, tmp_path):
    p = params()
    p["validation"].update(dsr=0.1)
    with pytest.raises(LiveRefused, match="dsr"):
        LiveRunner(
            library,
            config(require_validation=True),
            p,
            zero_latency_sim(),
            RunnerSettings(session="t1", log_dir=tmp_path),
        )


def test_reload_is_atomic_and_refuses_bad_files(runner):
    book(runner)
    bad = params()
    bad["version"] = "2026-12-05_v2"
    del bad["quoting"]["gamma"]
    runner.reload(bad)
    runner.run_commands()
    assert runner.metrics.counters["reload_refused"] == 1
    assert runner.state()["params_version"] == params()["version"]
    good = params()
    good["version"] = "2026-12-05_v2"
    good["quoting"]["gamma"] = 0.002
    runner.reload(good)
    runner.run_commands()
    assert runner.metrics.counters["reloads"] == 1
    assert runner.state()["params_version"] == "2026-12-05_v2"


# ---------------------------------------------------------------- state and metrics


def test_state_follows_the_dashboard_contract(library, tmp_path, runner):
    cold = make_runner(library, tmp_path / "cold", warm=False)
    assert not list(STATE_SCHEMA.iter_errors(cold.state()))  # before any market data
    cold.close()
    cids = quoting(runner)
    runner.set_alarm("fill_brier", True)
    runner.run_commands()
    st = runner.state()
    assert not list(STATE_SCHEMA.iter_errors(st)), list(STATE_SCHEMA.iter_errors(st))[:1]
    assert st["v"] == 3 and st["ts_ms"] == T0 and st["shadow"] is None
    assert st["alarms"] == {"fill_brier": True} or st["alarms"]["fill_brier"] is True
    # Amber re-quoted smaller: the old quotes stay listed until the venue confirms their cancel.
    assert len(st["orders"]) == len(runner.trader.orders()) >= len(cids)
    assert {o["side"] for o in st["orders"]} == {"BUY", "SELL"}
    assert st["counters"]["decisions"] == runner.metrics.counters["decisions"]
    st["inventory_btc"] = 99.0  # state() hands out a copy
    assert runner.state()["inventory_btc"] == 0.0


def test_metrics_text_is_prometheus_exposition(runner):
    quoting(runner)
    runner.run_commands()  # publishes the state the gauges read (the loop does this at state_hz)
    text = runner.metrics_text()
    lines = text.splitlines()
    assert text.endswith("\n")
    assert "# TYPE ares_decisions_total counter" in lines
    assert f"ares_decisions_total {runner.metrics.counters['decisions']}" in lines
    assert "ares_open_orders 2" in lines and "ares_health_level 0" in lines
    assert any(ln.startswith('ares_handle_latency_us_bucket{le="+Inf"} ') for ln in lines)
    count = next(int(ln.split()[-1]) for ln in lines if ln.startswith("ares_handle_latency_us_count"))
    assert count == sum(v for k, v in runner.metrics.counters.items() if k.startswith("recv_"))
    for ln in lines:
        assert ln.startswith("# TYPE ares_") or ln.startswith("ares_"), ln


def test_the_quote_reason_names_flags_that_keep_quotes_off_the_book():
    names = {n: b for b, n in E.PLAN_FLAG_NAMES.items()}
    rec = lambda flags: SimpleNamespace(reason=0, plan_flags=flags)  # noqa: E731
    assert quote_reason(rec(0)) == E.REASON_NAMES[0]
    assert quote_reason(rec(names["kept"] | names["awaiting_ack"] | names["exposure_cap"])) == E.REASON_NAMES[0]
    assert quote_reason(rec(names["min_size"] | names["kept"])) == f"{E.REASON_NAMES[0]} (min_size)"
    assert quote_reason(rec(names["stale"] | names["fee_floor"])) == f"{E.REASON_NAMES[0]} (stale, fee_floor)"
    assert set(BLOCKING_PLAN_FLAGS) <= set(names)
    assert quote_reason(SimpleNamespace(reason=999, plan_flags=0)) == "999"
    # A decision that pulls quotes anyway is named alone: "health_red", not "health_red (cancel_all)".
    for code in range(1, len(E.REASON_NAMES)):
        assert quote_reason(SimpleNamespace(reason=code, plan_flags=names["cancel_all"])) == E.REASON_NAMES[code]


def test_params_summary_follows_the_dashboard_contract(library, tmp_path, runner):
    schema = Draft202012Validator(json.loads((CONTRACTS_DIR / "dashboard_params.schema.json").read_text()))
    s = runner.params_summary()
    assert not list(schema.iter_errors(s)), list(schema.iter_errors(s))[:1]
    assert s["version"] == params()["version"] and s["live_ready"] is True and "refusal" not in s
    runner.config["live"]["require_validation"] = True  # the file's dsr/pbo now face the thresholds
    runner.params["validation"]["dsr"] = 0.0
    s = runner.params_summary()
    assert not list(schema.iter_errors(s))
    assert s["live_ready"] is False and "dsr" in s["refusal"]
