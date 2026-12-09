# Contracts between the three languages

Four interfaces connect C++, Python and TypeScript. Each one is written down
here, implemented on both sides, and checked by contract tests that read the
same fixtures. A contract changes only by a pull request that updates both
sides, the fixtures and the version together.

| # | Interface | Version | Definition | Implemented in | Contract tests |
| --- | --- | --- | --- | --- | --- |
| 1 | C interface, engine ↔ Python | `ARES_ABI_VERSION 6` | [engine/include/ares/capi.h](../../engine/include/ares/capi.h) | `engine/src/capi.cpp`, `strategy/ares/core/engine.py` | `engine/tests/test_engine.cpp`, `strategy/tests/test_engine_abi.py` |
| 2 | Wire protocol, gateway ↔ engine | `v: 1` | [wire.schema.json](wire.schema.json) | `gateway/src/protocol.ts`, `gateway/src/engineLink.ts`, `strategy/ares/live/protocol.py` | `gateway/src/tests/protocol.test.ts`, `strategy/tests/test_protocol.py` |
| 3 | Parameter file | `schema: 2` | [config/params/schema.json](../../config/params/schema.json) | `engine/include/ares/params.hpp`, `strategy/ares/core/params.py` | `engine/tests/test_params.cpp`, `strategy/tests/test_params.py` |
| 4 | Dashboard API | state `v: 3`, params `v: 1` | [dashboard_state.schema.json](dashboard_state.schema.json), [dashboard_params.schema.json](dashboard_params.schema.json) | `strategy/ares/api/server.py`, `dashboard/src/api.ts` | `strategy/tests/test_dashboard_api.py`, `dashboard/src/tests/api.test.ts` |

## 1. C interface

Plain C functions over fixed-layout structs, loaded with ctypes. No exception
crosses the boundary: every entry point catches everything, and calls that can
fail return a status code (`ARES_OK` = 0, negative on error, message from
`ares_last_error`). Python refuses to start when `ares_abi_version()` differs
from its own constant, and a test compares every struct's size and field
offsets (reported by `ares_struct_layout`) with the ctypes mirror.

`ares_on_depth` (ABI 4) is the live book path: one exchange depth message per
call, carrying its event time, and the features are updated once per message.
`replace = 1` marks a full snapshot (resync): the book is rebuilt, and no OFI is
computed across the snapshot. The single-level `ares_on_book`/`ares_on_clear` and
the regime call carry no timestamp, so the engine stamps them with the time of
the next `ares_decide` call. An engine uses one book path, not both. Staleness
is measured to within one decision interval.

ABI 5 (M3/M4): the regime vector has K entries, K being the loaded parameter
file's number of states (2 to 4; `ARES_MAX_REGIMES` 4); a vector of another
length is ignored, so the staleness guard takes over. `AresQuoteIn` carries
`n_states` and arrays of 4. `ares_sim_run(events, config, params, sim, buffers,
result)` runs a whole day in the simulator: events are columnar (book level,
book clear, trade, regime row, health; see `capi.h`), `sim` is `config/sim.json`
(schema `config/sim.schema.json`), and fills (`AresFill`) and the equity curve
(`AresEquityPoint`) are written into caller-owned buffers; the result counts
everything even when a buffer is full.

ABI 6 (M7): the live loop runs the backtest's own code.

- `ares_trader_*` is the object `ares_sim_run` drives: the engine, the quote manager and the
  pre-trade check. The live runner feeds it depth, trades, regime vectors and health, reports
  venue answers back with `ares_trader_report` (ack, reject, fill, cancelled, cancel reject,
  market done), and sends the actions `ares_trader_step` returns. Order ids are the trader's
  (1, 2, ...); the runner turns them into wire `clientId`s (`q-<session>-<id>` for quotes,
  `u-<session>-<id>` for unwind slices). `ares_trader_orders` and `ares_trader_book` are
  read-only views for the dashboard and the fill-model check.
- `ares_xsim_*` exposes the simulator's exchange (queue positions, latency, fees, rate limits)
  on its own. The replay gateway answers the live runner with it, and the shadow engine trades
  against it on live market data; it is how the live/backtest parity test is exact.
- `ares_rf_*` is the online regime filter (`hmm.hpp` `OnlineFilter`), one causal step per grid
  interval with the step's log predictive density and PIT for the model-health monitors. The
  backtest's event builder and the live loop share it, so both see the same regime vectors.
- `ares_book_tops` replays a day's book events and returns the top of book after each
  message, which the backtest's regime stream reads in place of the live loop's book.
- `ares_ac_kappa` and `ares_ac_fraction` are the Almgren–Chriss schedule (`unwind.hpp`) that
  slices kill-switch, cap-breach and health-red unwinds; `AresDecision.market_cause` and the
  decision record say which one caused a market order.
- `AresEvents` kind 4 is a model-health row (side = level), so a backtest replays the health
  ladder exactly as the live loop applies it.

## 2. Wire protocol

Newline-delimited JSON over TCP on localhost; the gateway listens, the engine
connects. Every message carries `v`, `type`, `ts` (exchange time, ms), `rts`
(gateway receive time, ms) and `lat` (monotonic nanosecond timestamps appended
at each hop). Prices and quantities are decimal strings. Rules:

- `clientId`s are unique and idempotent: a repeated `place` is acknowledged once and never sent twice.
- The gateway never invents an order: it only forwards `place`, `cancel`, `cancel_all` and `market` it received.
- `place` always has `postOnly: true` (quotes are maker-only); `market` is for unwind slices only.
- Both sides send `heartbeat` every `wire.heartbeat_s` (1 s); after `wire.missed_heartbeats` (3) missed, the gateway cancels everything.
- `replace` (M6) is Binance's cancel-replace: `clientId` is the new order, `cancelClientId` the resting one. No new order rests unless the old one was cancelled. The engine hears `cancel_ack` for the old order and `order_ack` (or `order_reject`) for the new one. A repeated `clientId` is forwarded once, as for `place`.
- Reconciliation (M6): at start, after any user-data reconnect and whenever the engine (re)connects, the gateway sends `reconcile`. It carries every open order on the symbol (its `clientId` is whatever the exchange holds and may not match the clientId pattern) and the account balances. The engine answers `reconcile_ack` with the `clientId`s it recognises. The gateway cancels every other open order. If the engine is not connected or does not answer within `gateway.reconcile_ack_timeout_s`, nothing is kept. Outcomes missed while disconnected (fills, by trade id, and cancels) are delivered before `reconcile`, each exactly once.
- `fill.fee` is never negative (`fill.qty` carries the sign: SELL negative). A venue rebate is not representable on the wire (a fill carrying one fails validation), and the mock venue takes fees in [0, 0.01] only. The runner converts the fee to USDT: as is in the quote asset, times the fill price in the base asset, and at the configured rate for any other asset (BNB), counted in the `fee_estimated` metric.
- Every engine order gets an answer: `order_ack` or `order_reject` for `place`/`replace`/`market`, and `cancel_ack` for `cancel` (with a reason such as `already closed: filled` or `unknown order` when nothing was resting).

The additions in M6 (`replace`, `reconcile`, `reconcile_ack`) are new message
types inside `v: 1`. Messages that already existed are unchanged, so a peer
built before M6 only needs to learn the new types.

Fixtures: `wire_valid.jsonl` (one message per line, every type) and
`wire_invalid.jsonl` (`{"why", "msg"}` per line, each breaking one rule).

## 3. Parameter file

One versioned JSON file in `config/params/` carries every fitted number. Schema
2 allows 2 to 4 regimes. Both sides validate it against the schema plus the
rules the schema cannot express: every per-state array (and `hmm.pi0`,
`hmm.labels` when present) has K = len(`hmm.sigma`) entries and `hmm.A` is
K x K; each row of `hmm.A`, and `hmm.pi0`, sums to 1 (within 1e-6);
`hmm.sigma` is sorted ascending, so state K-1 is the liquidation regime. An
optional `fit` object records how the file was produced and is ignored by the
engine. A file whose `validation` block does not pass the thresholds in
`config/base.json` (`live.dsr_min`, `live.pbo_max`) parses but is refused by
the live loop; `python -m ares fit` writes `dsr 0`, `pbo 1` until the backtest
gates have run.

Fixtures, regenerated from the example by `strategy/tools/make_params_fixtures.py`:
`params_invalid/` (each file breaks exactly one rule; both sides must reject
all of them), `params_live_refused/` (valid, but refused live) and
`params_valid/` (2 and 4 states; both sides must accept them).

## 4. Dashboard API

| Endpoint | Purpose |
| --- | --- |
| `GET /api/state` | Full snapshot: book, quotes, inventory, PnL, regime, health, limits |
| `GET /api/stream` | Server-sent events, `dashboard.stream_hz` (2) per second, same body as `/api/state` |
| `GET /api/params` | Active parameter version and its validation summary |
| `POST /api/kill`, `POST /api/resume` | Kill switch; `Authorization: Bearer <token>` required |
| `GET /metrics` | Prometheus text: counters, gauges and the handling-latency histogram (when the live loop runs the server) |
| `GET /`, `GET /<file>` | The built dashboard (`dashboard/dist`), when the server is given a static directory: `.html`, `.js`, `.css`, `.map` and `.svg` files inside it only |

The server binds to localhost only and refuses any other address; it is
reached over an SSH tunnel or a TLS reverse proxy, never exposed directly.
Fixture: `dashboard_state.example.json`. State `v: 2`: `regime.pi` has one
entry per regime of the active parameter file (2 to 4) and may come with
`regime.labels` of the same length.

State `v: 3` (M7) adds five required fields:

- `alarms`: health monitor name to active (`hmm_cusum`, `hmm_pit`, `market_w1`, `fill_brier`).
- `reds_today`: red levels so far in the UTC day; the second one stops trading.
- `orders`: the working orders (at most 64) as `{side, price_usdt, remaining_btc}`.
- `counters`: `decisions`, `fills`, `rejects`, `reconciles` and `heartbeats_missed`.
- `shadow`: `null`, or the shadow engine's paper results (`params_version`, `decisions`, `fills`, `inventory_btc`, `equity_usdt`).

`quotes.reason` is the decision's reason. When the engine decided to quote but the order
plan kept the quotes off the book, the plan flags follow in brackets, e.g. `quote (min_size)`
when amber's halved size is under the venue minimum.
