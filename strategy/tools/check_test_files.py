"""CI rule: every module in ares/{models,control,execution,adaptive,features,backtest,simulation}/ has a tests/test_<module>.py.

Run from strategy/:  python tools/check_test_files.py
Exits 1 and lists the modules that lack a test file.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ("models", "control", "execution", "adaptive", "features", "backtest", "simulation")


def missing() -> list[str]:
    out = []
    for pkg in PACKAGES:
        d = ROOT / "ares" / pkg
        if not d.is_dir():
            continue
        for mod in sorted(d.glob("*.py")):
            if mod.name == "__init__.py":
                continue
            if not (ROOT / "tests" / f"test_{mod.stem}.py").exists():
                out.append(f"ares/{pkg}/{mod.name} -> tests/test_{mod.stem}.py")
    return out


def main() -> int:
    gaps = missing()
    if gaps:
        print("modules without a matching test file:")
        for g in gaps:
            print(f"  {g}")
        return 1
    print(f"every module in ares/{{{','.join(PACKAGES)}}} has a test file")
    return 0


if __name__ == "__main__":
    sys.exit(main())
