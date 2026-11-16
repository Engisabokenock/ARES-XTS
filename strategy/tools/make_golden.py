"""Record the golden-replay values for this platform (tests/golden/mm_backtest.json).

    python tools/make_golden.py          (run from strategy/, with the engine built)

The golden day is built from integer arithmetic (data/synthetic.py::lcg_day), so its
events are identical everywhere; the simulator's floating point is deterministic on
one platform but libm and compilers may differ in the last bit across platforms, so
each platform keeps its own entry. Rerun after a deliberate change to the simulator,
the engine or the quote formula, and say why in the commit.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

from test_mm_backtest import GOLDEN, _golden_run  # noqa: E402

from ares.core.engine import Library  # noqa: E402


def main() -> int:
    res = _golden_run(Library())
    r = res.run.result
    gold = json.loads(GOLDEN.read_text(encoding="utf-8")) if GOLDEN.exists() else {}
    gold[sys.platform] = {
        "pnl": r["pnl_usdt"],
        "pnl_hex": float(r["pnl_usdt"]).hex(),
        "n_fills": int(r["n_fills"]),
        "n_orders": int(r["n_orders"]),
        "fees_usdt": r["fees_usdt"],
    }
    GOLDEN.write_text(json.dumps(gold, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"{sys.platform}: pnl {r['pnl_usdt']!r} USDT, {r['n_fills']} fills, {r['n_orders']} orders -> {GOLDEN}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
