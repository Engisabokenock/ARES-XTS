"""Wire protocol, gateway <-> engine (contract 2, docs/contracts/wire.schema.json).

Newline-delimited JSON over TCP on localhost; the gateway listens and the
engine connects. Every message is validated against the schema on the way in
and on the way out. The TypeScript side is gateway/src/protocol.ts.
"""

from __future__ import annotations

import json
import re
import socket
import time
from collections.abc import Mapping
from typing import Any

from jsonschema import Draft202012Validator

from ares.core.paths import CONTRACTS_DIR

PROTOCOL_VERSION = 1
MAX_LINE_BYTES = 1 << 20

_VALIDATOR: Draft202012Validator | None = None


class ProtocolError(ValueError):
    """A message that breaks the wire contract."""


def _validator() -> Draft202012Validator:
    global _VALIDATOR
    if _VALIDATOR is None:
        schema = json.loads((CONTRACTS_DIR / "wire.schema.json").read_text(encoding="utf-8"))
        _VALIDATOR = Draft202012Validator(schema)
    return _VALIDATOR


def errors(msg: Any) -> list[str]:
    """Every rule the message breaks; empty when it is valid."""
    out = []
    for e in _validator().iter_errors(msg):
        where = ".".join(str(p) for p in e.path) or "(root)"
        out.append(f"{where}: {e.message}")
    return out


# ---------------------------------------------------------------- fast check
#
# The same rules as wire.schema.json, written out by hand: jsonschema takes 1 to 4 ms a
# message, too slow for a book every 100 ms plus its orders. tests/test_protocol.py checks
# that check() and the schema agree on every fixture and on thousands of mutated messages.

_DECIMAL = re.compile(r"^\d+(\.\d+)?$")
_POSITIVE = re.compile(r"^(?!0+(\.0+)?$)\d+(\.\d+)?$")
_SIGNED = re.compile(r"^-?(?!0+(\.0+)?$)\d+(\.\d+)?$")
_CLIENT_ID = re.compile(r"^[.A-Z:/a-z0-9_-]{1,36}$")
TYPES = frozenset(
    [
        "status",
        "snapshot",
        "depth",
        "trade",
        "order_ack",
        "fill",
        "order_reject",
        "cancel_ack",
        "place",
        "cancel",
        "cancel_all",
        "market",
        "heartbeat",
        "replace",
        "reconcile",
        "reconcile_ack",
    ]
)
_ORDER_STATUS = frozenset(["NEW", "PARTIALLY_FILLED", "FILLED", "CANCELED", "EXPIRED", "REJECTED"])
_BASE = frozenset(["v", "type", "ts", "rts", "lat"])


def _int(x: Any) -> bool:
    """JSON Schema "integer": a number with no fractional part (not a boolean)."""
    if isinstance(x, bool):
        return False
    return isinstance(x, int) or (isinstance(x, float) and bool(x.is_integer()))


def _str(x: Any, pattern: re.Pattern[str] | None = None, min_len: int = 0, max_len: int | None = None) -> bool:
    if not isinstance(x, str) or len(x) < min_len or (max_len is not None and len(x) > max_len):
        return False
    return pattern is None or pattern.search(x) is not None


def _level(x: Any) -> bool:
    return isinstance(x, list) and len(x) == 2 and _str(x[0], _POSITIVE) and _str(x[1], _DECIMAL)


def _levels(x: Any) -> bool:
    return isinstance(x, list) and all(_level(v) for v in x)


def _side(x: Any) -> bool:
    return isinstance(x, str) and x in ("BUY", "SELL")


def _open_order(x: Any) -> bool:
    return (
        isinstance(x, dict)
        and set(x) == {"clientId", "exchangeId", "side", "price", "qty", "filled"}
        and _str(x["clientId"], None, 1, 36)
        and _str(x["exchangeId"], None, 1)
        and _side(x["side"])
        and _str(x["price"], _POSITIVE)
        and _str(x["qty"], _POSITIVE)
        and _str(x["filled"], _DECIMAL)
    )


def _balance(x: Any) -> bool:
    return (
        isinstance(x, dict)
        and set(x) == {"asset", "free", "locked"}
        and _str(x["asset"], None, 1)
        and _str(x["free"], _DECIMAL)
        and _str(x["locked"], _DECIMAL)
    )


def _unique_ids(x: Any) -> bool:
    return isinstance(x, list) and len(x) <= 1000 and all(_str(v, _CLIENT_ID) for v in x) and len(set(x)) == len(x)


_cid = lambda x: _str(x, _CLIENT_ID)  # noqa: E731
_pos = lambda x: _str(x, _POSITIVE)  # noqa: E731
# type -> (required fields with their rule, optional fields with their rule)
_FIELDS: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {
    "status": (
        {
            "connected": lambda x: isinstance(x, bool),
            "venue": lambda x: _str(x, None, 1),
            "symbol": lambda x: _str(x, None, 1),
            "message": _str,
        },
        {},
    ),
    "snapshot": ({"bids": _levels, "asks": _levels}, {"lastUpdateId": lambda x: _int(x) and x >= 0}),
    "depth": ({"bids": _levels, "asks": _levels}, {"lastUpdateId": lambda x: _int(x) and x >= 0}),
    "trade": ({"price": _pos, "qty": _pos, "side": lambda x: not isinstance(x, bool) and x in (1, -1)}, {}),
    "order_ack": (
        {
            "clientId": _cid,
            "exchangeId": lambda x: _str(x, None, 1),
            "status": lambda x: isinstance(x, str) and x in _ORDER_STATUS,
        },
        {},
    ),
    "fill": (
        {
            "clientId": _cid,
            "qty": lambda x: _str(x, _SIGNED),
            "price": _pos,
            "fee": lambda x: _str(x, _DECIMAL),
            "feeAsset": lambda x: _str(x, None, 1),
            "final": lambda x: isinstance(x, bool),
        },
        {},
    ),
    "order_reject": ({"clientId": _cid, "reason": _str}, {}),
    "cancel_ack": ({"clientId": _cid, "reason": _str}, {}),
    "place": ({"clientId": _cid, "side": _side, "price": _pos, "qty": _pos, "postOnly": lambda x: x is True}, {}),
    "cancel": ({"clientId": _cid}, {}),
    "cancel_all": ({}, {}),
    "market": ({"clientId": _cid, "side": _side, "qty": _pos}, {}),
    "heartbeat": ({}, {}),
    "replace": (
        {
            "clientId": _cid,
            "cancelClientId": _cid,
            "side": _side,
            "price": _pos,
            "qty": _pos,
            "postOnly": lambda x: x is True,
        },
        {},
    ),
    "reconcile": (
        {
            "reason": _str,
            "orders": lambda x: isinstance(x, list) and len(x) <= 1000 and all(_open_order(o) for o in x),
            "balances": lambda x: isinstance(x, list) and len(x) <= 1000 and all(_balance(b) for b in x),
        },
        {},
    ),
    "reconcile_ack": ({"keep": _unique_ids}, {}),
}


def check(msg: Any) -> str | None:
    """The first rule the message breaks, or None when it is valid (the schema's rules, fast)."""
    if not isinstance(msg, dict):
        return "(root): not an object"
    for k in ("v", "type", "ts", "rts", "lat"):
        if k not in msg:
            return f"(root): '{k}' is a required property"
    v = msg["v"]
    if isinstance(v, bool) or v != 1:
        return "v: must be 1"
    t = msg["type"]
    if not isinstance(t, str) or t not in TYPES:
        return "type: unknown message type"
    for k in ("ts", "rts"):
        if not _int(msg[k]) or msg[k] < 0:
            return f"{k}: must be an integer >= 0"
    lat = msg["lat"]
    if not isinstance(lat, list) or len(lat) > 16 or not all(_int(x) and x >= 0 for x in lat):
        return "lat: must be at most 16 integers >= 0"
    req, opt = _FIELDS[t]
    for k, rule in req.items():
        if k not in msg:
            return f"(root): '{k}' is a required property"
        if not rule(msg[k]):
            return f"{k}: invalid"
    for k in msg:
        if k in _BASE or k in req:
            continue
        rule = opt.get(k)
        if rule is None:
            return f"(root): unexpected property '{k}'"
        if not rule(msg[k]):
            return f"{k}: invalid"
    return None


def validate(msg: Any) -> None:
    why = check(msg)
    if why is not None:
        errs = errors(msg)  # the schema's own wording when it is available
        raise ProtocolError(errs[0] if errs else why)


def monotonic_ns() -> int:
    return time.monotonic_ns()


def message(type_: str, ts_ms: int, rts_ms: int, lat: list[int] | None = None, **fields: Any) -> dict[str, Any]:
    """Build and validate a message; `lat` starts with this hop's monotonic timestamp if not given."""
    msg: dict[str, Any] = {
        "v": PROTOCOL_VERSION,
        "type": type_,
        "ts": ts_ms,
        "rts": rts_ms,
        "lat": lat if lat is not None else [monotonic_ns()],
        **fields,
    }
    validate(msg)
    return msg


def encode(msg: Mapping[str, Any]) -> bytes:
    validate(msg)
    return (json.dumps(msg, separators=(",", ":")) + "\n").encode("utf-8")


def decode(line: bytes | str) -> dict[str, Any]:
    if isinstance(line, bytes):
        if len(line) > MAX_LINE_BYTES:
            raise ProtocolError("message too long")
        line = line.decode("utf-8")
    try:
        msg = json.loads(line)
    except json.JSONDecodeError as exc:
        raise ProtocolError(f"not JSON: {exc}") from exc
    validate(msg)
    if not isinstance(msg, dict):
        raise ProtocolError("message must be an object")
    return msg


class LinkClient:
    """Blocking engine-side connection to the gateway (localhost only)."""

    def __init__(self, host: str, port: int, timeout_s: float = 5.0):
        if host not in ("127.0.0.1", "::1", "localhost"):
            raise ValueError("the wire protocol runs on localhost only")
        self._sock = socket.create_connection((host, port), timeout=timeout_s)
        self._sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)  # small messages, sent at once
        self._buf = b""

    def send(self, msg: Mapping[str, Any]) -> None:
        self._sock.sendall(encode(msg))

    def recv(self) -> dict[str, Any]:
        while b"\n" not in self._buf:
            chunk = self._sock.recv(65536)
            if not chunk:
                raise ConnectionError("gateway closed the connection")
            self._buf += chunk
            if len(self._buf) > MAX_LINE_BYTES:
                raise ProtocolError("message too long")
        line, self._buf = self._buf.split(b"\n", 1)
        return decode(line)

    def poll(self, timeout_s: float) -> dict[str, Any] | None:
        """The next message, or None if none arrived within timeout_s (a partial line is kept)."""
        if b"\n" not in self._buf:
            self._sock.settimeout(max(1e-4, timeout_s))
            try:
                chunk = self._sock.recv(65536)
            except TimeoutError:
                return None
            finally:
                self._sock.settimeout(None)
            if not chunk:
                raise ConnectionError("gateway closed the connection")
            self._buf += chunk
            if len(self._buf) > MAX_LINE_BYTES and b"\n" not in self._buf:
                raise ProtocolError("message too long")
            if b"\n" not in self._buf:
                return None
        line, self._buf = self._buf.split(b"\n", 1)
        return decode(line)

    def close(self) -> None:
        self._sock.close()

    def __enter__(self) -> LinkClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
