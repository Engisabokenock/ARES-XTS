# Contracts between the three languages

Four interfaces connect C++, Python and TypeScript. Each one is written down
here, implemented on both sides, and checked by contract tests that read the
same fixtures. A contract changes only by a pull request that updates both
sides, the fixtures and the version together.

| # | Interface | Version | Definition | Implemented in | Contract tests |
| --- | --- | --- | --- | --- | --- |
| 1 | C interface, engine ↔ Python | `ARES_ABI_VERSION 3` | [engine/include/ares/capi.h](../../engine/include/ares/capi.h) | `engine/src/capi.cpp`, `strategy/ares/core/engine.py` | `engine/tests/test_engine.cpp`, `strategy/tests/test_engine_abi.py` |
| 2 | Wire protocol, gateway ↔ engine | `v: 1` | [wire.schema.json](wire.schema.json) | `gateway/src/protocol.ts`, `gateway/src/engineLink.ts`, `strategy/ares/live/protocol.py` | `gateway/src/tests/protocol.test.ts`, `strategy/tests/test_protocol.py` |
| 3 | Parameter file | `schema: 1` | [config/params/schema.json](../../config/params/schema.json) | `engine/include/ares/config.hpp`, `strategy/ares/core/params.py` | `engine/tests/test_config.cpp`, `strategy/tests/test_params.py` |
| 4 | Dashboard API | `v: 1` | [dashboard_state.schema.json](dashboard_state.schema.json), [dashboard_params.schema.json](dashboard_params.schema.json) | `strategy/ares/api/server.py`, `dashboard/src/api.ts` | `strategy/tests/test_dashboard_api.py`, `dashboard/src/tests/api.test.ts` |

## 1. C interface

Plain C functions over fixed-layout structs, loaded with ctypes. No exception
crosses the boundary: every entry point catches everything, and calls that can
fail return a status code (`ARES_OK` = 0, negative on error, message from
`ares_last_error`). Python refuses to start when `ares_abi_version()` differs
from its own constant, and a test compares every struct's size and field
offsets (reported by `ares_struct_layout`) with the ctypes mirror.

Book and regime calls carry no timestamp, so the engine stamps them with the
time of the next `ares_decide` call: staleness is measured to within one
decision interval. `ares_sim_run` returns `ARES_ERR_NOT_IMPLEMENTED` until the
simulator milestone.

## 2. Wire protocol

Newline-delimited JSON over TCP on localhost; the gateway listens, the engine
connects. Every message carries `v`, `type`, `ts` (exchange time, ms), `rts`
(gateway receive time, ms) and `lat` (monotonic nanosecond timestamps appended
at each hop). Prices and quantities are decimal strings. Rules:

- `clientId`s are unique and idempotent: a repeated `place` is acknowledged once and never sent twice.
- The gateway never invents an order: it only forwards `place`, `cancel`, `cancel_all` and `market` it received.
- `place` always has `postOnly: true` (quotes are maker-only); `market` is for unwind slices only.
- Both sides send `heartbeat` every `wire.heartbeat_s` (1 s); after `wire.missed_heartbeats` (3) missed, the gateway cancels everything.

Fixtures: `wire_valid.jsonl` (one message per line, every type) and
`wire_invalid.jsonl` (`{"why", "msg"}` per line, each breaking one rule).

## 3. Parameter file

One versioned JSON file in `config/params/` carries every fitted number. Both
sides validate it against the schema plus one rule the schema cannot express:
each row of `hmm.A` sums to 1 (within 1e-6). A file whose `validation` block
does not pass the thresholds in `config/base.json` (`live.dsr_min`,
`live.pbo_max`) parses but is refused by the live loop.

Fixtures: `params_invalid/` (each file breaks exactly one rule; both sides
must reject all of them) and `params_live_refused/` (valid, but refused live).

## 4. Dashboard API

| Endpoint | Purpose |
| --- | --- |
| `GET /api/state` | Full snapshot: book, quotes, inventory, PnL, regime, health, limits |
| `GET /api/stream` | Server-sent events, `dashboard.stream_hz` (2) per second, same body as `/api/state` |
| `GET /api/params` | Active parameter version and its validation summary |
| `POST /api/kill`, `POST /api/resume` | Kill switch; `Authorization: Bearer <token>` required |

The server binds to localhost only and refuses any other address; it is
reached over an SSH tunnel or a TLS reverse proxy, never exposed directly.
Fixture: `dashboard_state.example.json`.
