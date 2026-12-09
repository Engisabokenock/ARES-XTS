"""ARES-XTS research command line.

    python -m ares convert [RAW_FILES_OR_DIRS ...] [--levels 10]
    python -m ares quality [--min-consecutive 7]
    python -m ares fit --from 2026-11-09 --to 2026-12-02 [--states 2 3 4] [--starts 20]
    python -m ares backtest --day 2026-11-10 [--params FILE] [--sim config/sim.json]
    python -m ares tune --params FITTED --from D --to D [--trials 32]      (validation days only)
    python -m ares validate --params TUNED --from D --to D                 (test days; one HTML report)
    python -m ares report --run ID [--registry data/registry.sqlite] --out FILE

Defaults read data/raw and write data/clean and data/reports at the repository root.
`fit` writes config/params/<date>_v<N>.json and data/reports/params/<version>.md; it
exits 0 when the historical validation passes and 3 when the file was written but a
gate failed (the report says which). `tune` exits 3 when no candidate keeps every
rule (nothing written); `validate` exits 3 when a gate fails (report written, nothing
frozen) and 0 when the parameter file is frozen and archived with its report.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ares.data.quality import dataset_gate, render_markdown
from ares.data.store import DATA_DIR, convert_day, load_reports


def _raw_files(paths: list[str]) -> list[Path]:
    out: list[Path] = []
    for p in map(Path, paths or [str(DATA_DIR / "raw")]):
        out += sorted(p.rglob("*.ndjson.gz")) if p.is_dir() else [p]
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m ares")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("convert", help="replay raw recordings into daily columnar files and quality reports")
    c.add_argument("paths", nargs="*")
    c.add_argument("--levels", type=int, default=10)
    c.add_argument("--clean-dir", default=None)
    c.add_argument("--report-dir", default=None)
    q = sub.add_parser("quality", help="summarise quality reports and check the M1 exit gate")
    q.add_argument("--report-dir", default=str(DATA_DIR / "reports"))
    q.add_argument("--min-consecutive", type=int, default=7)
    q.add_argument("--max-lost", type=float, default=0.001)
    f = sub.add_parser("fit", help="fit the regime model and fill curves; write a parameter file and a regime report")
    f.add_argument("--from", dest="date_from", required=True, help="first recorded day, YYYY-MM-DD")
    f.add_argument("--to", dest="date_to", required=True, help="last recorded day, YYYY-MM-DD")
    f.add_argument("--symbol", default="BTCUSDT")
    f.add_argument("--clean-dir", default=None, help="daily files (default data/clean/<SYMBOL>)")
    f.add_argument("--params-dir", default=None, help="where the parameter file goes (default config/params)")
    f.add_argument("--report-dir", default=None, help="where the regime report goes (default data/reports/params)")
    f.add_argument("--date", dest="release_date", default=None, help="date in the file name (default today, UTC)")
    f.add_argument("--states", type=int, nargs="+", default=[2, 3, 4], choices=[2, 3, 4])
    f.add_argument("--starts", type=int, default=20, help="starts for the identifiability check")
    f.add_argument("--holdout-days", type=int, default=None, help="latest days kept out of the fit (default 1/4)")
    f.add_argument("--sample-hours", type=float, default=24.0, help="hours sampled for state selection and starts")
    f.add_argument("--max-iter", type=int, default=200)
    f.add_argument("--final-max-iter", type=int, default=100)
    f.add_argument("--policy-from", default=None, help="parameter file whose quoting/risk numbers are carried over")
    f.add_argument("--seed", type=int, default=0)
    b = sub.add_parser("backtest", help="market-making backtest of one recorded day in the C++ simulator")
    b.add_argument("--day", required=True, help="YYYY-MM-DD")
    b.add_argument("--symbol", default="BTCUSDT")
    b.add_argument("--clean-dir", default=None)
    b.add_argument("--params", default=None, help="parameter file (default: newest in config/params)")
    b.add_argument("--sim", default=None, help="simulator settings (default config/sim.json)")
    b.add_argument("--report-dir", default=None, help="default data/reports/backtest")
    b.add_argument("--markout-s", type=float, default=5.0, help="horizon of the adverse-selection term")
    t = sub.add_parser("tune", help="tune gamma, tau, pull threshold, entropy widening on validation days")
    t.add_argument("--params", required=True, help="parameter file from `fit`")
    t.add_argument("--from", dest="date_from", required=True)
    t.add_argument("--to", dest="date_to", required=True)
    t.add_argument("--symbol", default="BTCUSDT")
    t.add_argument("--clean-dir", default=None)
    t.add_argument("--params-dir", default=None)
    t.add_argument("--registry", default=None, help="SQLite trial registry (default data/registry.sqlite)")
    t.add_argument("--trials", type=int, default=32)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--cvar-weight", type=float, default=1.0, help="lambda1, fixed before tuning")
    t.add_argument("--inventory-weight", type=float, default=0.0, help="lambda2 per BTC^2")
    t.add_argument("--cost-weight", type=float, default=0.0, help="lambda3 on fees")
    t.add_argument("--sim", default=None)
    t.add_argument(
        "--config", default=None, help="operational config (default config/base.json), e.g. another fee tier"
    )
    v = sub.add_parser("validate", help="gates 1 and 2 on the test period; freeze and archive when they pass")
    v.add_argument("--params", required=True, help="parameter file from `tune`")
    v.add_argument("--from", dest="date_from", required=True)
    v.add_argument("--to", dest="date_to", required=True)
    v.add_argument("--symbol", default="BTCUSDT")
    v.add_argument("--clean-dir", default=None)
    v.add_argument("--params-dir", default=None)
    v.add_argument("--registry", default=None, help="default: the one recorded in the tuned file")
    v.add_argument("--report-dir", default=None)
    v.add_argument("--archive-dir", default=None)
    v.add_argument("--seed", type=int, default=0)
    v.add_argument("--allow-losing-day", action="store_true", help="drop the no-losing-day rule (not recommended)")
    v.add_argument("--sim", default=None)
    v.add_argument("--config", default=None, help="must be the config the tuning used")
    r = sub.add_parser("report", help="regenerate a validation report from the registry")
    r.add_argument("--run", type=int, required=True)
    r.add_argument("--registry", default=None)
    r.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    if args.cmd in ("tune", "validate"):
        from ares.core.config import load_config
    if args.cmd == "tune":
        from ares.backtest.mm_backtest import load_sim_config
        from ares.control.objective import ObjectiveWeights
        from ares.tuning import TuneSettings, run_tune

        tout = run_tune(
            TuneSettings(
                params=Path(args.params),
                date_from=args.date_from,
                date_to=args.date_to,
                symbol=args.symbol,
                clean_dir=Path(args.clean_dir) if args.clean_dir else None,
                params_dir=Path(args.params_dir) if args.params_dir else None,
                registry=Path(args.registry) if args.registry else None,
                n_trials=args.trials,
                seed=args.seed,
                weights=ObjectiveWeights(args.cvar_weight, args.inventory_weight, args.cost_weight),
                sim=load_sim_config(args.sim) if args.sim else None,
                config=load_config(args.config) if args.config else None,
            )
        )
        return 0 if tout.params_path is not None else 3

    if args.cmd == "validate":
        from ares.backtest.mm_backtest import load_sim_config
        from ares.tuning import Gates, ValidateSettings, run_validate

        vout = run_validate(
            ValidateSettings(
                params=Path(args.params),
                date_from=args.date_from,
                date_to=args.date_to,
                symbol=args.symbol,
                clean_dir=Path(args.clean_dir) if args.clean_dir else None,
                params_dir=Path(args.params_dir) if args.params_dir else None,
                registry=Path(args.registry) if args.registry else None,
                report_dir=Path(args.report_dir) if args.report_dir else None,
                archive_dir=Path(args.archive_dir) if args.archive_dir else None,
                seed=args.seed,
                gates=Gates(no_losing_day=not args.allow_losing_day),
                sim=load_sim_config(args.sim) if args.sim else None,
                config=load_config(args.config) if args.config else None,
            )
        )
        return 0 if vout.passed else 3

    if args.cmd == "report":
        from ares.tuning import default_registry
        from ares.validation.registry import TrialRegistry
        from ares.validation.report import render_html

        reg = TrialRegistry(Path(args.registry) if args.registry else default_registry())
        Path(args.out).write_text(render_html(reg.get(args.run)), encoding="utf-8", newline="\n")
        print(f"written to {args.out}")
        return 0

    if args.cmd == "fit":
        from ares.calibration import FitSettings, run_fit

        out = run_fit(
            FitSettings(
                date_from=args.date_from,
                date_to=args.date_to,
                symbol=args.symbol,
                clean_dir=Path(args.clean_dir) if args.clean_dir else None,
                params_dir=Path(args.params_dir) if args.params_dir else None,
                report_dir=Path(args.report_dir) if args.report_dir else None,
                release_date=args.release_date,
                candidates=tuple(sorted(set(args.states))),
                n_starts=args.starts,
                holdout_days=args.holdout_days,
                sample_hours=args.sample_hours,
                max_iter=args.max_iter,
                final_max_iter=args.final_max_iter,
                policy_from=Path(args.policy_from) if args.policy_from else None,
                seed=args.seed,
            )
        )
        return 0 if out.passed else 3

    if args.cmd == "backtest":
        from ares.backtest.mm_backtest import cli_backtest

        return cli_backtest(args)

    if args.cmd == "convert":
        files = _raw_files(args.paths)
        if not files:
            print("no recordings found", file=sys.stderr)
            return 1
        for f in files:
            r = convert_day(f, args.clean_dir, args.report_dir, args.levels)
            print(
                f"{r['symbol']} {r['date']}: {r['book_rows']} book rows, {r['trades']} trades, "
                f"lost {100 * r['lost_fraction_of_recording']:.3f}% of recording, {r['replay_gaps']} gaps"
            )
        return 0

    reports = load_reports(args.report_dir)
    if not reports:
        print(f"no quality reports under {args.report_dir}", file=sys.stderr)
        return 1
    gate = dataset_gate(reports, args.min_consecutive, args.max_lost)
    md = render_markdown(reports, gate)
    out = Path(args.report_dir) / "quality_summary.md"
    out.write_text(md, encoding="utf-8")
    print(md)
    print(f"written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
