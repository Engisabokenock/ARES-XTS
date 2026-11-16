"""ctypes bridge to the C++ engine (contract 1, engine/include/ares/capi.h).

Each Structure mirrors a C struct field for field; `check_layout` compares
sizes and offsets with what the library reports, and Python refuses to use a
library whose ABI version differs from ABI_VERSION.
"""

from __future__ import annotations

import ctypes
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from ares.control.avellaneda import MarketInputs, QuoteConfig, Quotes, RegimeInputs
from ares.core.paths import REPO_ROOT

ABI_VERSION = 5
MAX_REGIMES = 4  # ARES_MAX_REGIMES

OK = 0
ERR_NULL = -1
ERR_JSON = -2
ERR_SCHEMA = -3
ERR_VALIDATION = -4
ERR_SYMBOL = -5
ERR_NOT_IMPLEMENTED = -6
ERR_INTERNAL = -7

# DecisionReason (engine/include/ares/engine.hpp)
(
    REASON_QUOTE,
    REASON_NO_PARAMS,
    REASON_BOOK_INVALID,
    REASON_PULLED,
    REASON_KILLED,
    REASON_HEALTH_RED,
    REASON_NO_QUOTE,
) = range(7)
REASON_NAMES = ["quote", "no_params", "book_invalid", "pulled", "killed", "health_red", "no_quote"]

_DK = ctypes.c_double * MAX_REGIMES


class AresDecision(ctypes.Structure):
    _fields_ = [
        ("bid_px_usdt", ctypes.c_double),
        ("bid_qty_btc", ctypes.c_double),
        ("ask_px_usdt", ctypes.c_double),
        ("ask_qty_btc", ctypes.c_double),
        ("market_qty_btc", ctypes.c_double),
        ("cancel_all", ctypes.c_int32),
        ("market_side", ctypes.c_int32),
        ("reason", ctypes.c_int32),
        ("quote_flags", ctypes.c_int32),
    ]


class AresPortfolio(ctypes.Structure):
    _fields_ = [
        ("inventory_btc", ctypes.c_double),
        ("cash_usdt", ctypes.c_double),
        ("avg_entry_usdt", ctypes.c_double),
        ("realized_pnl_usdt", ctypes.c_double),
        ("unrealized_pnl_usdt", ctypes.c_double),
        ("fees_usdt", ctypes.c_double),
        ("equity_usdt", ctypes.c_double),
        ("peak_equity_usdt", ctypes.c_double),
        ("drawdown", ctypes.c_double),
        ("risk_state", ctypes.c_int32),
        ("kill_reason", ctypes.c_int32),
    ]


class AresEvents(ctypes.Structure):
    _fields_ = [
        ("n", ctypes.c_int64),
        ("ts_ns", ctypes.POINTER(ctypes.c_int64)),
        ("kind", ctypes.POINTER(ctypes.c_int32)),
        ("side", ctypes.POINTER(ctypes.c_int32)),
        ("px_usdt", ctypes.POINTER(ctypes.c_double)),
        ("qty_btc", ctypes.POINTER(ctypes.c_double)),
    ]


class AresFill(ctypes.Structure):
    _fields_ = [
        ("ts_ns", ctypes.c_int64),
        ("order_id", ctypes.c_int64),
        ("px_usdt", ctypes.c_double),
        ("qty_btc", ctypes.c_double),
        ("fee_usdt", ctypes.c_double),
        ("mid_usdt", ctypes.c_double),
        ("limit_px_usdt", ctypes.c_double),
        ("queue_ahead_btc", ctypes.c_double),
        ("side", ctypes.c_int32),
        ("liquidity", ctypes.c_int32),
        ("cause", ctypes.c_int32),
        ("regime", ctypes.c_int32),
    ]


class AresEquityPoint(ctypes.Structure):
    _fields_ = [
        ("ts_ns", ctypes.c_int64),
        ("equity_usdt", ctypes.c_double),
        ("cash_usdt", ctypes.c_double),
        ("inventory_btc", ctypes.c_double),
        ("mid_usdt", ctypes.c_double),
    ]


class AresSimBuffers(ctypes.Structure):
    _fields_ = [
        ("fills", ctypes.POINTER(AresFill)),
        ("fills_cap", ctypes.c_int64),
        ("equity", ctypes.POINTER(AresEquityPoint)),
        ("equity_cap", ctypes.c_int64),
    ]


class AresSimResult(ctypes.Structure):
    _fields_ = [
        ("pnl_usdt", ctypes.c_double),
        ("fees_usdt", ctypes.c_double),
        ("max_drawdown", ctypes.c_double),
        ("final_inventory_btc", ctypes.c_double),
        ("final_cash_usdt", ctypes.c_double),
        ("final_mid_usdt", ctypes.c_double),
        ("volume_btc", ctypes.c_double),
        ("max_abs_inventory_btc", ctypes.c_double),
        ("n_fills", ctypes.c_int64),
        ("n_maker_fills", ctypes.c_int64),
        ("n_taker_fills", ctypes.c_int64),
        ("n_orders", ctypes.c_int64),
        ("n_cancels", ctypes.c_int64),
        ("n_post_only_rejects", ctypes.c_int64),
        ("n_rate_limited", ctypes.c_int64),
        ("n_decisions", ctypes.c_int64),
        ("n_events", ctypes.c_int64),
        ("n_fills_written", ctypes.c_int64),
        ("n_equity_written", ctypes.c_int64),
        ("killed", ctypes.c_int32),
        ("status", ctypes.c_int32),
    ]


# Fill causes and liquidity (AresFill, ares/simulator.hpp).
FILL_AT_PRICE, FILL_THROUGH, FILL_BOOK_CROSS, FILL_MARKET = range(4)
MAKER, TAKER = 0, 1
# Event kinds (AresEvents).
EV_BOOK_LEVEL, EV_BOOK_CLEAR, EV_TRADE, EV_REGIME, EV_HEALTH = range(5)

FILL_DTYPE = np.dtype(AresFill)
EQUITY_DTYPE = np.dtype(AresEquityPoint)


class AresQuoteIn(ctypes.Structure):
    _fields_ = [
        ("s", ctypes.c_double),
        ("q", ctypes.c_double),
        ("sigma_live", ctypes.c_double),
        ("best_bid", ctypes.c_double),
        ("best_ask", ctypes.c_double),
        ("pi", _DK),
        ("sigma_bps", _DK),
        ("k", _DK),
        ("alpha", ctypes.c_double),
        ("gamma", ctypes.c_double),
        ("tau_s", ctypes.c_double),
        ("tick", ctypes.c_double),
        ("lot", ctypes.c_double),
        ("base_size", ctypes.c_double),
        ("q_max", ctypes.c_double),
        ("maker_fee", ctypes.c_double),
        ("pull_threshold", ctypes.c_double),
        ("c_entropy_spread", ctypes.c_double),
        ("c_entropy_size", ctypes.c_double),
        ("c_alpha", ctypes.c_double),
        ("spread_multiplier", ctypes.c_double),
        ("size_multiplier", ctypes.c_double),
        ("n_states", ctypes.c_int32),
    ]


class AresQuoteOut(ctypes.Structure):
    _fields_ = [
        ("bid", ctypes.c_double),
        ("ask", ctypes.c_double),
        ("bid_size", ctypes.c_double),
        ("ask_size", ctypes.c_double),
        ("reservation", ctypes.c_double),
        ("total_spread", ctypes.c_double),
        ("sigma", ctypes.c_double),
        ("k_eff", ctypes.c_double),
        ("entropy", ctypes.c_double),
        ("bid_on", ctypes.c_int32),
        ("ask_on", ctypes.c_int32),
        ("reason", ctypes.c_int32),
    ]


# Struct ids for ares_struct_layout, in the order of capi.h.
STRUCTS: dict[int, type[ctypes.Structure]] = {
    0: AresDecision,
    1: AresPortfolio,
    2: AresEvents,
    3: AresSimResult,
    4: AresQuoteIn,
    5: AresQuoteOut,
    6: AresFill,
    7: AresEquityPoint,
    8: AresSimBuffers,
}


class EngineError(RuntimeError):
    def __init__(self, status: int, message: str):
        super().__init__(f"engine error {status}: {message}")
        self.status = status


def _candidate_paths() -> list[Path]:
    env = os.environ.get("ARES_ENGINE_LIB")
    if env:
        return [Path(env)]
    build = REPO_ROOT / "engine" / "build"
    names = {"win32": ["libares_engine.dll", "ares_engine.dll"], "darwin": ["libares_engine.dylib"]}
    found = names.get(sys.platform, ["libares_engine.so"])
    return [build / n for n in found] + [build / "Release" / n for n in found]


def find_library() -> Path | None:
    return next((p for p in _candidate_paths() if p.exists()), None)


def _declare(lib: ctypes.CDLL) -> None:
    c_void_p, c_int, c_double, c_char_p, c_int64 = (
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_char_p,
        ctypes.c_int64,
    )
    dp = ctypes.POINTER(ctypes.c_double)
    sig: dict[str, tuple[Any, list[Any]]] = {
        "ares_abi_version": (c_int, []),
        "ares_last_error": (c_int, [ctypes.c_char_p, c_int]),
        "ares_struct_layout": (c_int, [c_int, ctypes.POINTER(c_int64), c_int]),
        "ares_engine_new": (c_void_p, [c_char_p]),
        "ares_engine_free": (None, [c_void_p]),
        "ares_load_params": (c_int, [c_void_p, c_char_p]),
        "ares_on_depth": (c_int, [c_void_p, c_int64, c_int, dp, dp, c_int, dp, dp, c_int]),
        "ares_on_book": (None, [c_void_p, c_int, c_double, c_double]),
        "ares_on_clear": (None, [c_void_p, c_int]),
        "ares_on_trade": (None, [c_void_p, c_int64, c_double, c_double, c_int]),
        "ares_set_regime": (None, [c_void_p, dp, c_int, c_double, c_int]),
        "ares_decide": (c_int, [c_void_p, c_int64, ctypes.POINTER(AresDecision)]),
        "ares_on_fill": (None, [c_void_p, c_double, c_double, c_double]),
        "ares_portfolio": (None, [c_void_p, ctypes.POINTER(AresPortfolio)]),
        "ares_kill": (None, [c_void_p, c_int]),
        "ares_resume": (None, [c_void_p]),
        "ares_sim_run": (
            c_int,
            [
                ctypes.POINTER(AresEvents),
                c_char_p,
                c_char_p,
                c_char_p,
                ctypes.POINTER(AresSimBuffers),
                ctypes.POINTER(AresSimResult),
            ],
        ),
        "ares_reservation": (c_double, [c_double] * 5),
        "ares_total_spread": (c_double, [c_double] * 4),
        "ares_microprice": (c_double, [c_double] * 4),
        "ares_compute_quotes": (c_int, [ctypes.POINTER(AresQuoteIn), ctypes.POINTER(AresQuoteOut)]),
        "ares_fe_new": (c_void_p, [c_int, c_double, c_double, c_double, c_int]),
        "ares_fe_free": (None, [c_void_p]),
        "ares_fe_update": (c_int, [c_void_p, dp, dp, c_int, dp, dp, c_int, c_double, dp]),
        "ares_hmm_forward": (c_int, [c_int64, c_int, dp, dp, dp, dp, dp]),
        "ares_hmm_backward": (c_int, [c_int64, c_int, dp, dp, dp, dp]),
    }
    for name, (res, args) in sig.items():
        fn = getattr(lib, name)
        fn.restype = res
        fn.argtypes = args


class Library:
    """The loaded engine library. Refuses an ABI mismatch or a struct-layout mismatch."""

    def __init__(self, path: str | Path | None = None):
        p = Path(path) if path else find_library()
        if p is None:
            raise FileNotFoundError("C++ engine library not found; build engine/ or set ARES_ENGINE_LIB")
        self.path = p
        self.lib = ctypes.CDLL(str(p))
        self.lib.ares_abi_version.restype = ctypes.c_int
        version = int(self.lib.ares_abi_version())
        if version != ABI_VERSION:
            raise RuntimeError(f"engine ABI {version} does not match the Python side ({ABI_VERSION})")
        _declare(self.lib)
        self.check_layout()

    def last_error(self) -> str:
        buf = ctypes.create_string_buffer(1024)
        self.lib.ares_last_error(buf, len(buf))
        return buf.value.decode("utf-8", "replace")

    def layout(self, which: int) -> list[int]:
        out = (ctypes.c_int64 * 64)()
        n = int(self.lib.ares_struct_layout(which, out, 64))
        if n < 0:
            raise ValueError(f"unknown struct id {which}")
        return [int(out[i]) for i in range(n)]

    def check_layout(self) -> None:
        for which, cls in STRUCTS.items():
            mine = [ctypes.sizeof(cls)] + [getattr(cls, f[0]).offset for f in cls._fields_]
            theirs = self.layout(which)
            if mine != theirs:
                raise RuntimeError(f"{cls.__name__} layout mismatch: Python {mine}, engine {theirs}")

    # Research helpers --------------------------------------------------------

    def reservation(
        self, s_usdt: float, q_btc: float, gamma_per_usdt: float, sigma_usdt_per_sqrt_s: float, tau_s: float
    ) -> float:
        return float(self.lib.ares_reservation(s_usdt, q_btc, gamma_per_usdt, sigma_usdt_per_sqrt_s, tau_s))

    def total_spread(
        self, gamma_per_usdt: float, sigma_usdt_per_sqrt_s: float, tau_s: float, k_per_usdt: float
    ) -> float:
        return float(self.lib.ares_total_spread(gamma_per_usdt, sigma_usdt_per_sqrt_s, tau_s, k_per_usdt))

    def microprice(self, p_bid_usdt: float, q_bid_btc: float, p_ask_usdt: float, q_ask_btc: float) -> float:
        return float(self.lib.ares_microprice(p_bid_usdt, q_bid_btc, p_ask_usdt, q_ask_btc))

    def compute_quotes(self, m: MarketInputs, reg: RegimeInputs, cfg: QuoteConfig) -> Quotes:
        n = len(reg.pi)
        if not 1 <= n <= MAX_REGIMES or len(reg.sigma_bps) != n or len(reg.k) != n:
            n = 0  # the engine reports bad input, like the Python reference

        def pad(v: list[float]) -> Any:
            return _DK(*(list(v)[:MAX_REGIMES] + [0.0] * (MAX_REGIMES - min(len(v), MAX_REGIMES))))

        qin = AresQuoteIn(
            m.s,
            m.q,
            m.sigma_live,
            m.best_bid,
            m.best_ask,
            pad(reg.pi),
            pad(reg.sigma_bps),
            pad(reg.k),
            reg.alpha,
            cfg.gamma,
            cfg.tau_s,
            cfg.tick,
            cfg.lot,
            cfg.base_size,
            cfg.q_max,
            cfg.maker_fee,
            cfg.pull_threshold,
            cfg.c_entropy_spread,
            cfg.c_entropy_size,
            cfg.c_alpha,
            cfg.spread_multiplier,
            cfg.size_multiplier,
            n,
        )
        o = AresQuoteOut()
        st = int(self.lib.ares_compute_quotes(ctypes.byref(qin), ctypes.byref(o)))
        if st != OK:
            raise EngineError(st, self.last_error())
        return Quotes(
            bool(o.bid_on),
            bool(o.ask_on),
            o.bid,
            o.ask,
            o.bid_size,
            o.ask_size,
            o.reservation,
            o.total_spread,
            o.sigma,
            o.k_eff,
            o.entropy,
            int(o.reason),
        )

    def feature_engine(
        self,
        levels: int = 10,
        ofi_level_decay: float = 0.7,
        ofi_norm_halflife_s: float = 30.0,
        vol_halflife_s: float = 60.0,
        imbalance_levels: int = 5,
    ) -> FeatureEngine:
        return FeatureEngine(self, levels, ofi_level_decay, ofi_norm_halflife_s, vol_halflife_s, imbalance_levels)

    def trading_engine(self, config: dict[str, Any]) -> TradingEngine:
        return TradingEngine(self, config)

    # Regime HMM recursions (ares/hmm.hpp) ------------------------------------

    def hmm_forward(
        self, B: npt.ArrayLike, pi0: npt.ArrayLike, A: npt.ArrayLike
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Filtered probabilities (T, K) and per-step normalisers (T,) from scaled likelihoods B (T, K)."""
        b, p, a = _f64(B), _f64(pi0), _f64(A)
        T, K = b.shape
        if p.shape != (K,) or a.shape != (K, K):
            raise ValueError(f"pi0 {p.shape} and A {a.shape} do not match K = {K}")
        alpha, c = np.empty((T, K)), np.empty(T)
        st = int(self.lib.ares_hmm_forward(T, K, _ptr(p), _ptr(a), _ptr(b), _ptr(alpha), _ptr(c)))
        if st != OK:
            raise EngineError(st, self.last_error())
        return alpha, c

    def hmm_backward(self, B: npt.ArrayLike, A: npt.ArrayLike, c: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """Scaled backward variables (T, K), using the normalisers from hmm_forward."""
        b, a, cc = _f64(B), _f64(A), _f64(c)
        T, K = b.shape
        if a.shape != (K, K) or cc.shape != (T,):
            raise ValueError(f"A {a.shape} and c {cc.shape} do not match B {b.shape}")
        beta = np.empty((T, K))
        st = int(self.lib.ares_hmm_backward(T, K, _ptr(a), _ptr(b), _ptr(cc), _ptr(beta)))
        if st != OK:
            raise EngineError(st, self.last_error())
        return beta


def _f64(x: npt.ArrayLike) -> npt.NDArray[np.float64]:
    return np.ascontiguousarray(x, dtype=np.float64)


def _ptr(x: npt.NDArray[np.float64]) -> Any:
    return x.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


class FeatureEngine:
    """The C++ FeatureEngine, fed one book snapshot at a time (research replay uses the live code)."""

    FIELDS = ("ofi", "ofi_norm", "microprice", "imbalance", "var_rate", "sigma", "ready")

    def __init__(
        self,
        library: Library,
        levels: int,
        ofi_level_decay: float,
        ofi_norm_halflife_s: float,
        vol_halflife_s: float,
        imbalance_levels: int,
    ):
        self._lib = library.lib
        self._h: int | None = self._lib.ares_fe_new(
            levels, ofi_level_decay, ofi_norm_halflife_s, vol_halflife_s, imbalance_levels
        )
        if not self._h:
            raise MemoryError("ares_fe_new failed")

    def update(self, bids: npt.ArrayLike, asks: npt.ArrayLike, t_sec: float) -> dict[str, float | bool]:
        """bids/asks: (n, 2) arrays of (price USDT, qty BTC)."""
        b = np.ascontiguousarray(bids, dtype=float)
        a = np.ascontiguousarray(asks, dtype=float)
        bp, bq = np.ascontiguousarray(b[:, 0]), np.ascontiguousarray(b[:, 1])
        ap, aq = np.ascontiguousarray(a[:, 0]), np.ascontiguousarray(a[:, 1])
        out = np.zeros(7)
        dp = ctypes.POINTER(ctypes.c_double)
        self._lib.ares_fe_update(
            self._h,
            bp.ctypes.data_as(dp),
            bq.ctypes.data_as(dp),
            len(bp),
            ap.ctypes.data_as(dp),
            aq.ctypes.data_as(dp),
            len(ap),
            t_sec,
            out.ctypes.data_as(dp),
        )
        res: dict[str, float | bool] = dict(zip(self.FIELDS, out.tolist(), strict=True))
        res["ready"] = bool(res["ready"])
        return res

    def close(self) -> None:
        if self._h:
            self._lib.ares_fe_free(self._h)
            self._h = None

    def __del__(self) -> None:
        self.close()


class TradingEngine:
    """One engine instance behind the C interface: book, features, portfolio, risk, decision."""

    def __init__(self, library: Library, config: dict[str, Any]):
        self._L = library
        self._lib = library.lib
        self._h: int | None = self._lib.ares_engine_new(json.dumps(config).encode())
        if not self._h:
            raise EngineError(ERR_SCHEMA, library.last_error())

    def load_params(self, params: dict[str, Any] | str) -> None:
        text = params if isinstance(params, str) else json.dumps(params)
        st = int(self._lib.ares_load_params(self._h, text.encode()))
        if st != OK:
            raise EngineError(st, self._L.last_error())

    def on_depth(self, ts_ns: int, bids: npt.ArrayLike, asks: npt.ArrayLike, replace: bool = False) -> None:
        """One exchange depth event in a single call (the live path).

        bids/asks: (n, 2) arrays of (price USDT, qty BTC), qty 0 removes a level. replace=True
        means a full snapshot (resync): both sides are rebuilt and no OFI is computed across it.
        """
        b = np.asarray(bids, dtype=float).reshape(-1, 2)
        a = np.asarray(asks, dtype=float).reshape(-1, 2)
        bp, bq = np.ascontiguousarray(b[:, 0]), np.ascontiguousarray(b[:, 1])
        ap, aq = np.ascontiguousarray(a[:, 0]), np.ascontiguousarray(a[:, 1])
        st = int(
            self._lib.ares_on_depth(
                self._h, ts_ns, int(replace), _ptr(bp), _ptr(bq), len(bp), _ptr(ap), _ptr(aq), len(ap)
            )
        )
        if st != OK:
            raise EngineError(st, self._L.last_error())

    def on_book(self, side: int, px_usdt: float, qty_btc: float) -> None:
        """Single level; the features catch up at the next decide(). Prefer on_depth."""
        self._lib.ares_on_book(self._h, side, px_usdt, qty_btc)

    def on_clear(self, side: int) -> None:
        """Start a resync of one side: the next book is not diffed against this one."""
        self._lib.ares_on_clear(self._h, side)

    def on_trade(self, ts_ns: int, px_usdt: float, qty_btc: float, aggressor: int) -> None:
        self._lib.ares_on_trade(self._h, ts_ns, px_usdt, qty_btc, aggressor)

    def set_regime(self, pi: npt.ArrayLike, entropy: float, health: int) -> None:
        """Regime vector of the loaded file's K states (ignored by the engine if K differs)."""
        arr = np.ascontiguousarray(pi, dtype=float)
        self._lib.ares_set_regime(
            self._h, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), len(arr), entropy, health
        )

    def decide(self, ts_ns: int) -> AresDecision:
        d = AresDecision()
        st = int(self._lib.ares_decide(self._h, ts_ns, ctypes.byref(d)))
        if st != OK:
            raise EngineError(st, self._L.last_error())
        return d

    def on_fill(self, qty_btc: float, px_usdt: float, fee_usdt: float) -> None:
        self._lib.ares_on_fill(self._h, qty_btc, px_usdt, fee_usdt)

    def portfolio(self) -> AresPortfolio:
        p = AresPortfolio()
        self._lib.ares_portfolio(self._h, ctypes.byref(p))
        return p

    def kill(self, reason: int = 1) -> None:
        self._lib.ares_kill(self._h, reason)

    def resume(self) -> None:
        self._lib.ares_resume(self._h)

    def close(self) -> None:
        if self._h:
            self._lib.ares_engine_free(self._h)
            self._h = None

    def __del__(self) -> None:
        self.close()


@dataclass
class EventArrays:
    """Columnar events for ares_sim_run (see AresEvents in capi.h for the kinds)."""

    ts_ns: npt.NDArray[np.int64]
    kind: npt.NDArray[np.int32]
    side: npt.NDArray[np.int32]
    px: npt.NDArray[np.float64]
    qty: npt.NDArray[np.float64]

    def __post_init__(self) -> None:
        self.ts_ns = np.ascontiguousarray(self.ts_ns, dtype=np.int64)
        self.kind = np.ascontiguousarray(self.kind, dtype=np.int32)
        self.side = np.ascontiguousarray(self.side, dtype=np.int32)
        self.px = np.ascontiguousarray(self.px, dtype=np.float64)
        self.qty = np.ascontiguousarray(self.qty, dtype=np.float64)
        n = len(self.ts_ns)
        if not (len(self.kind) == len(self.side) == len(self.px) == len(self.qty) == n):
            raise ValueError("event columns must have the same length")

    def __len__(self) -> int:
        return len(self.ts_ns)


@dataclass
class SimRun:
    """One ares_sim_run: the summary (every AresSimResult field), the fills and the equity curve."""

    result: dict[str, float | int]
    fills: npt.NDArray[np.void]  # FILL_DTYPE records
    equity: npt.NDArray[np.void]  # EQUITY_DTYPE records


def sim_run(
    library: Library,
    events: EventArrays,
    config: dict[str, Any],
    params: dict[str, Any],
    sim: dict[str, Any],
    fills_cap: int | None = None,
    equity_cap: int | None = None,
) -> SimRun:
    """Whole backtest in one C++ call. Buffers grow and the run repeats if they were too small."""
    n = len(events)
    if equity_cap is None:
        span_s = float(events.ts_ns[-1] - events.ts_ns[0]) * 1e-9 if n else 0.0
        equity_cap = int(span_s * 1000.0 / float(sim["equity_sample_ms"])) + 2
    fcap = max(1024, n // 8) if fills_cap is None else max(1, fills_cap)
    ev = AresEvents(
        n,
        events.ts_ns.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        events.kind.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        events.side.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        events.px.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        events.qty.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    texts = [json.dumps(config).encode(), json.dumps(params).encode(), json.dumps(sim).encode()]
    while True:
        fills = np.zeros(fcap, dtype=FILL_DTYPE)
        equity = np.zeros(max(1, equity_cap), dtype=EQUITY_DTYPE)
        buf = AresSimBuffers(
            fills.ctypes.data_as(ctypes.POINTER(AresFill)),
            fcap,
            equity.ctypes.data_as(ctypes.POINTER(AresEquityPoint)),
            len(equity),
        )
        out = AresSimResult()
        st = int(library.lib.ares_sim_run(ctypes.byref(ev), *texts, ctypes.byref(buf), ctypes.byref(out)))
        if st != OK:
            raise EngineError(st, library.last_error())
        if out.n_fills > out.n_fills_written and fills_cap is None:
            fcap = int(out.n_fills)
            continue
        result: dict[str, float | int] = {f[0]: getattr(out, f[0]) for f in AresSimResult._fields_}
        return SimRun(result, fills[: out.n_fills_written].copy(), equity[: out.n_equity_written].copy())
