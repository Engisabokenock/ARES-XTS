"""Wire protocol, gateway <-> engine (contract 2, docs/contracts/wire.schema.json).

Newline-delimited JSON over TCP on localhost; the gateway listens and the
engine connects. Every message is validated against the schema on the way in
and on the way out. The TypeScript side is gateway/src/protocol.ts.
"""

from __future__ import annotations

import json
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


def validate(msg: Any) -> None:
    errs = errors(msg)
    if errs:
        raise ProtocolError(errs[0])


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

    def close(self) -> None:
        self._sock.close()

    def __enter__(self) -> LinkClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
