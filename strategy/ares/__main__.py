"""ARES-XTS research command line.

    python -m ares convert [RAW_FILES_OR_DIRS ...] [--levels 10]
    python -m ares quality [--min-consecutive 7]

Defaults read data/raw and write data/clean and data/reports at the repository root.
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
    args = ap.parse_args(argv)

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
