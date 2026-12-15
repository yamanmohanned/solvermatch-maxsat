#!/usr/bin/env python3
"""Run the unit-test suite and record the outcome in ``outputs/test_report.json``.

The report keeps one entry per ``--label`` (for example the primary library stack and the older one), so the
README can state exactly which environments the tests were run in.

    python scripts/record_tests.py --label primary_stack
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "outputs" / "test_report.json"
PACKAGES = ("numpy", "pandas", "scikit-learn", "scipy", "joblib", "matplotlib", "pytest", "xgboost", "xgboost-cpu")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--label", required=True)
    args = ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        xml_path = Path(tmp) / "junit.xml"
        t0 = time.perf_counter()
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", f"--junitxml={xml_path}",
             str(ROOT / "tests")],
            cwd=ROOT, capture_output=True, text=True)
        seconds = time.perf_counter() - t0
        suite = ET.parse(xml_path).getroot()
        suite = suite if suite.tag == "testsuite" else suite.find("testsuite")
        counts = {k: int(suite.get(k, 0)) for k in ("tests", "failures", "errors", "skipped")}
    tail = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()][-1]
    versions = {}
    for pkg in PACKAGES:
        try:
            versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            versions[pkg] = None
    entry = {"label": args.label, "python": platform.python_version(), "platform": platform.platform(),
             "libraries": versions, **counts, "passed": counts["tests"] - counts["failures"] - counts["errors"]
             - counts["skipped"], "wall_clock_seconds": round(seconds, 2), "pytest_summary_line": tail,
             "command": "python -m pytest -q tests", "exit_code": proc.returncode}
    report = json.loads(REPORT.read_text()) if REPORT.exists() else {"runs": []}
    report["runs"] = [r for r in report["runs"] if r["label"] != args.label] + [entry]
    report["note"] = "Tests include real-data checks that read the pinned ASlib files (cached or downloaded)."
    REPORT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(entry, indent=2))
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
