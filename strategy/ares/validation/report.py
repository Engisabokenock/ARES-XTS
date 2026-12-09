"""The validation report: one self-contained HTML file rendered from one registry record.

`render_html` is a pure function of the record (no clock, no file reads, fixed
number formats, keys in a fixed order), so `python -m ares report --run <id>`
regenerates the archived report byte for byte from the registry.
"""

from __future__ import annotations

import html
import json
from typing import Any

CSS = """
:root { --fg:#1d232b; --muted:#5b6672; --bg:#ffffff; --line:#d9dee4; --pass:#1a7f37; --fail:#c62828; --card:#f6f8fa; }
@media (prefers-color-scheme: dark) { :root { --fg:#e6e9ed; --muted:#9aa5b1; --bg:#0f1318; --line:#2a3139;
  --pass:#3fb950; --fail:#ff6b6b; --card:#161b22; } }
body { font: 14px/1.5 system-ui, -apple-system, Segoe UI, sans-serif; color: var(--fg); background: var(--bg);
  margin: 0 auto; max-width: 1100px; padding: 24px 16px; }
h1 { font-size: 22px; margin: 0 0 4px; } h2 { font-size: 17px; margin: 28px 0 8px; }
.muted { color: var(--muted); } .pass { color: var(--pass); font-weight: 600; } .fail { color: var(--fail); font-weight: 600; }
.verdict { font-size: 18px; padding: 12px 16px; border: 1px solid var(--line); border-radius: 8px; background: var(--card); }
table { border-collapse: collapse; width: 100%; margin: 6px 0 12px; font-variant-numeric: tabular-nums; }
th, td { border-bottom: 1px solid var(--line); padding: 5px 8px; text-align: left; vertical-align: top; }
th { color: var(--muted); font-weight: 600; } td.num { text-align: right; }
.wrap { overflow-x: auto; } svg { width: 100%; height: 140px; } code { font-size: 12px; }
"""


def _e(x: Any) -> str:
    return html.escape(str(x), quote=True)


def _n(x: Any, nd: int = 6) -> str:
    if x is None:
        return "–"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, int):
        return str(x)
    if isinstance(x, float):
        return f"{x:.{nd}g}"
    return _e(x)


def _ok(v: bool) -> str:
    return '<span class="pass">pass</span>' if v else '<span class="fail">FAIL</span>'


def _table(head: list[str], rows: list[list[str]], numeric: set[int] | None = None) -> str:
    numeric = numeric or set()
    h = "".join(f"<th>{_e(c)}</th>" for c in head)
    body = "".join(
        "<tr>"
        + "".join(f'<td class="num">{c}</td>' if i in numeric else f"<td>{c}</td>" for i, c in enumerate(r))
        + "</tr>"
        for r in rows
    )
    return f'<div class="wrap"><table><thead><tr>{h}</tr></thead><tbody>{body}</tbody></table></div>'


def _curve(daily: list[float]) -> str:
    """Cumulative PnL by day as an inline SVG polyline (no script, no external asset)."""
    if not daily:
        return ""
    cum, s = [0.0], 0.0
    for d in daily:
        s += d
        cum.append(s)
    lo, hi = min(cum), max(cum)
    span = hi - lo or 1.0
    n = len(cum) - 1 or 1
    pts = " ".join(f"{i * 1000 / n:.1f},{130 - (v - lo) / span * 120:.1f}" for i, v in enumerate(cum))
    zero = 130 - (0 - lo) / span * 120
    return (
        '<svg viewBox="0 0 1000 140" preserveAspectRatio="none" role="img" aria-label="cumulative PnL">'
        f'<line x1="0" y1="{zero:.1f}" x2="1000" y2="{zero:.1f}" stroke="currentColor" stroke-opacity="0.25"/>'
        f'<polyline fill="none" stroke="currentColor" stroke-width="2" points="{pts}"/></svg>'
    )


def render_html(record: dict[str, Any]) -> str:
    m = record
    p = m["params"]
    g1, g2 = m["gate1"], m["gate2"]
    passed = bool(m["passed"])
    title = f"Validation — {m['params_version']}"
    parts = [
        "<!doctype html>",
        '<html lang="en"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f"<title>{_e(title)}</title><style>{CSS}</style></head><body>",
        f"<h1>{_e(title)}</h1>",
        f'<p class="muted">Registry run {m["id"]} ({_e(m["experiment"])}); test days {_e(m["window"]["from"])} to '
        f"{_e(m['window']['to'])}; tuned on {_e(m['tuning']['window']['from'])} to {_e(m['tuning']['window']['to'])} "
        f"({m['n_trials']} trials, experiment <code>{_e(m['tuning']['experiment'])}</code>); regime model fitted on "
        f"{_e(p['fitted_on']['from'])} to {_e(p['fitted_on']['to'])}.</p>",
        f'<p class="verdict">{"<span class=pass>PASSED</span> — frozen for testnet" if passed else "<span class=fail>NOT PASSED</span> — not frozen"}</p>',
        "<h2>Gate 1 — backtest on the test period</h2>",
        _table(["Rule", "Result"], [[_e(k.replace("_", " ")), _ok(v)] for k, v in g1.items()]),
        _table(
            [
                "Total PnL USDT",
                "Sharpe (1-min, annualised)",
                "Max drawdown",
                "PnL without best day",
                "DSR",
                "PBO",
                "CSCV blocks",
            ],  # fmt: skip
            [
                [
                    _n(m["total_pnl"]),
                    _n(m["sharpe_annualised"], 4),
                    _n(m["max_drawdown"], 4),
                    _n(m["profit_without_best_day"]),
                    _n(m["dsr"], 4),
                    _n(m["pbo"], 4),
                    _n(m["pbo_blocks"]),
                ]
            ],  # fmt: skip
            set(range(7)),
        ),
        "<h2>Gate 2 — stress</h2>",
        _table(["Rule", "Result"], [[_e(k.replace("_", " ")), _ok(v)] for k, v in g2.items()]),
        "<h2>Days</h2>",
        _curve(m["daily_pnl"]),
        _table(
            ["Date", "PnL USDT", "Fees USDT", "Max drawdown", "Fills", "Kill switch"],
            [
                [_e(d["date"]), _n(d["pnl"]), _n(d["fees"]), _n(d["max_drawdown"], 4), _n(d["fills"]), _n(d["killed"])]
                for d in m["days"]
            ],  # fmt: skip
            {1, 2, 3, 4},
        ),
        "<h2>Adversarial scenarios (min-max)</h2>",
    ]
    for day in m["stress"]:
        rows = []
        for r in day["results"]:
            broken = [k for k, v in r["must_hold"].items() if not v]
            rows.append(
                [
                    _e(r["name"]),
                    _n(r["pnl_usdt"]),
                    _n(r["objective"]),
                    _n(r["fills"]),
                    _n(r["max_abs_inventory_btc"]),
                    _n(r["killed"]),
                    _ok(r["ok"]) + ("" if r["ok"] else " " + _e(", ".join(broken))),
                ]  # fmt: skip
            )
        parts.append(
            f"<p><b>{_e(day['date'])}</b> — worst scenario <b>{_e(day['worst'])}</b>, score {_n(day['score'])}; "
            f"{'every rule held' if day['all_hold'] else '<span class=fail>a rule broke</span>'}.</p>"
        )
        parts.append(
            _table(
                ["Scenario", "PnL USDT", "Objective", "Fills", "Max |q| BTC", "Killed", "Must hold"], rows, {1, 2, 3, 4}
            )
        )
    parts += [
        "<h2>Parameters</h2>",
        _table(
            ["Section", "Values"],
            [[_e(k), f"<code>{_e(json.dumps(p[k], sort_keys=True))}</code>"] for k in ("quoting", "risk", "fills")]
            + [
                [
                    "hmm",
                    f"<code>{_e(json.dumps({k: p['hmm'][k] for k in ('sigma', 'lam', 'A')}, sort_keys=True))}</code>",
                ]
            ],
        ),
        '<p class="muted">The gates cannot promise a future without losses; they promise that this file never lost on '
        "an unseen day and kept every stress rule, and live the C++ risk manager stops the day at the daily loss "
        "limit whatever happens.</p>",
        "</body></html>",
        "",
    ]
    return "\n".join(parts)
