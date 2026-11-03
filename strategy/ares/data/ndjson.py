"""Reader for gateway recordings (data/raw/<SYMBOL>/<YYYY-MM-DD>.ndjson.gz).

A file can hold several gzip members (one per gateway session that day) and
can end mid-member if the gateway was killed between sync-flushes. Both are
read without error; a truncated tail is reported, not raised.
"""

from __future__ import annotations

import json
import zlib
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

CHUNK = 1 << 20


@dataclass
class ReadStats:
    records: int = 0
    bad_lines: int = 0
    members: int = 0
    truncated: bool = False  # the last gzip member did not end cleanly


def _decompressed_chunks(path: Path, stats: ReadStats) -> Iterator[bytes]:
    d = zlib.decompressobj(wbits=31)
    fed = False  # has the current member received any bytes?
    with path.open("rb") as f:
        while True:
            data = f.read(CHUNK)
            if not data:
                break
            while data:
                if not fed:
                    stats.members += 1
                    fed = True
                out = d.decompress(data)
                if out:
                    yield out
                if d.eof:
                    data = d.unused_data
                    d = zlib.decompressobj(wbits=31)
                    fed = False
                else:
                    data = b""
    if fed:
        tail = d.flush()
        if tail:
            yield tail
        # The last member received bytes but never reached its end-of-stream marker.
        stats.truncated = not d.eof


def iter_records(path: str | Path, stats: ReadStats | None = None) -> Iterator[dict]:
    """Yield one dict per recorded line, in file order."""
    path = Path(path)
    stats = stats if stats is not None else ReadStats()
    pending = b""
    for chunk in _decompressed_chunks(path, stats):
        pending += chunk
        lines = pending.split(b"\n")
        pending = lines.pop()
        for line in lines:
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                stats.bad_lines += 1
                continue
            stats.records += 1
            yield rec
    if pending.strip():
        # A final line without its newline is a partial write.
        stats.bad_lines += 1
        stats.truncated = True


# ---------------------------------------------------------------- event arrays

_I8 = np.int64


@dataclass
class Events:
    """A recording as columnar arrays. `*_seq` is each record's position in the
    file, so the original interleaving of kinds can always be restored.

    Depth levels are flattened: event i owns lvl_*[offsets[i]:offsets[i + 1]],
    bids first (side 0) then asks (side 1), in the order received.
    """

    depth_seq: np.ndarray
    depth_t: np.ndarray
    depth_E: np.ndarray
    depth_U: np.ndarray
    depth_u: np.ndarray
    depth_offsets: np.ndarray
    lvl_side: np.ndarray
    lvl_px: np.ndarray
    lvl_qty: np.ndarray
    trade_seq: np.ndarray
    trade_t: np.ndarray
    trade_E: np.ndarray
    trade_T: np.ndarray
    trade_a: np.ndarray
    trade_f: np.ndarray
    trade_l: np.ndarray
    trade_px: np.ndarray
    trade_qty: np.ndarray
    trade_m: np.ndarray
    books: list[dict] = field(default_factory=list)  # snapshot and checkpoint records, levels as (n, 2) arrays
    other: list[dict] = field(default_factory=list)  # meta, status and gap records, unchanged
    stats: ReadStats = field(default_factory=ReadStats)

    @property
    def n_depth(self) -> int:
        return len(self.depth_t)

    def depth_levels(self, i: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        s = slice(self.depth_offsets[i], self.depth_offsets[i + 1])
        return self.lvl_side[s], self.lvl_px[s], self.lvl_qty[s]


def _levels(levels) -> np.ndarray:
    return np.asarray([(float(p), float(q)) for p, q in levels], dtype=float).reshape(-1, 2)


def load_events(path: str | Path) -> Events:
    """Read a recording into event arrays (prices and quantities as float64)."""
    stats = ReadStats()
    d_seq, d_t, d_E, d_U, d_u, offsets = [], [], [], [], [], [0]
    l_side, l_px, l_qty = [], [], []
    trades: list[tuple] = []
    books, other = [], []
    for seq, r in enumerate(iter_records(path, stats)):
        k = r["k"]
        if k == "depth":
            d_seq.append(seq)
            d_t.append(r["t"])
            d_E.append(r["E"])
            d_U.append(r["U"])
            d_u.append(r["u"])
            for side, key in ((0, "b"), (1, "a")):
                for p, q in r[key]:
                    l_side.append(side)
                    l_px.append(float(p))
                    l_qty.append(float(q))
            offsets.append(len(l_px))
        elif k == "trade":
            trades.append(
                (seq, r["t"], r["E"], r["T"], r["a"], r["f"], r["l"], float(r["p"]), float(r["q"]), bool(r["m"]))
            )
        elif k in ("snapshot", "checkpoint"):
            books.append({**r, "seq": seq, "bids": _levels(r["bids"]), "asks": _levels(r["asks"])})
        else:
            other.append({**r, "seq": seq})
    tr = list(zip(*trades, strict=True)) if trades else [[]] * 10
    return Events(
        depth_seq=np.asarray(d_seq, _I8),
        depth_t=np.asarray(d_t, _I8),
        depth_E=np.asarray(d_E, _I8),
        depth_U=np.asarray(d_U, _I8),
        depth_u=np.asarray(d_u, _I8),
        depth_offsets=np.asarray(offsets, _I8),
        lvl_side=np.asarray(l_side, np.int8),
        lvl_px=np.asarray(l_px, float),
        lvl_qty=np.asarray(l_qty, float),
        trade_seq=np.asarray(tr[0], _I8),
        trade_t=np.asarray(tr[1], _I8),
        trade_E=np.asarray(tr[2], _I8),
        trade_T=np.asarray(tr[3], _I8),
        trade_a=np.asarray(tr[4], _I8),
        trade_f=np.asarray(tr[5], _I8),
        trade_l=np.asarray(tr[6], _I8),
        trade_px=np.asarray(tr[7], float),
        trade_qty=np.asarray(tr[8], float),
        trade_m=np.asarray(tr[9], bool),
        books=books,
        other=other,
        stats=stats,
    )


def normalize_record(r: dict) -> dict:
    """A record with every price and quantity string as a float: the form load_events preserves."""
    r = dict(r)
    if r["k"] == "depth":
        r["b"] = [[float(p), float(q)] for p, q in r["b"]]
        r["a"] = [[float(p), float(q)] for p, q in r["a"]]
    elif r["k"] == "trade":
        r["p"], r["q"] = float(r["p"]), float(r["q"])
    elif r["k"] in ("snapshot", "checkpoint"):
        r["bids"] = [[float(p), float(q)] for p, q in r["bids"]]
        r["asks"] = [[float(p), float(q)] for p, q in r["asks"]]
    return r


def events_to_records(ev: Events) -> list[dict]:
    """Inverse of load_events: records in file order, normalised (see normalize_record)."""
    out: list[tuple[int, dict]] = []
    for i in range(ev.n_depth):
        side, px, qty = ev.depth_levels(i)
        out.append(
            (
                int(ev.depth_seq[i]),
                {
                    "k": "depth",
                    "t": int(ev.depth_t[i]),
                    "E": int(ev.depth_E[i]),
                    "U": int(ev.depth_U[i]),
                    "u": int(ev.depth_u[i]),
                    "b": [[float(p), float(q)] for p, q in zip(px[side == 0], qty[side == 0], strict=True)],
                    "a": [[float(p), float(q)] for p, q in zip(px[side == 1], qty[side == 1], strict=True)],
                },
            )
        )
    for j in range(len(ev.trade_t)):
        out.append(
            (
                int(ev.trade_seq[j]),
                {
                    "k": "trade",
                    "t": int(ev.trade_t[j]),
                    "E": int(ev.trade_E[j]),
                    "T": int(ev.trade_T[j]),
                    "a": int(ev.trade_a[j]),
                    "f": int(ev.trade_f[j]),
                    "l": int(ev.trade_l[j]),
                    "p": float(ev.trade_px[j]),
                    "q": float(ev.trade_qty[j]),
                    "m": bool(ev.trade_m[j]),
                },
            )
        )
    for b in ev.books:
        rec = {k: v for k, v in b.items() if k != "seq"}
        rec["bids"], rec["asks"] = b["bids"].tolist(), b["asks"].tolist()
        out.append((b["seq"], rec))
    out += [(o["seq"], {k: v for k, v in o.items() if k != "seq"}) for o in ev.other]
    return [r for _, r in sorted(out, key=lambda x: x[0])]
