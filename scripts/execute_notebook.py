#!/usr/bin/env python3
"""Execute the Colab notebook end to end in an EMPTY temporary directory (no project files available).

    python scripts/execute_notebook.py [--keep-outputs DIR] [--notebook PATH] [--no-save]

Stores the executed notebook (with outputs) over the deliverable unless ``--no-save`` is given, and copies the
notebook run's ``outputs/`` to ``--keep-outputs`` so it can be compared with a CLI run via
``python scripts/verify_outputs.py --compare``.
"""
from __future__ import annotations

import argparse
import platform
import shutil
import sys
import tempfile
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--notebook", default=str(ROOT / "Algorithm_Selection_MAXSAT_Colab.ipynb"))
    ap.add_argument("--keep-outputs", default=None)
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()
    nb_path = Path(args.notebook)
    nb = nbformat.read(nb_path, as_version=4)
    for cell in nb.cells:                          # start from a clean, output-free copy
        if cell.cell_type == "code":
            cell.outputs, cell.execution_count = [], None
    tmp = Path(tempfile.mkdtemp(prefix="solvermatch_nb_run_"))
    assert not any(tmp.iterdir()), "working directory must start empty"
    t0 = time.perf_counter()
    NotebookClient(nb, timeout=1200, kernel_name="python3", resources={"metadata": {"path": str(tmp)}}).execute()
    elapsed = time.perf_counter() - t0
    print(f"executed {len(nb.cells)} cells in an empty directory in {elapsed:.1f} s wall-clock (python {platform.python_version()})")
    nb.metadata["solvermatch_execution"] = {
        "environment": f"local CPU, python {platform.python_version()}, {platform.system()} (not Colab)",
        "wall_clock_seconds_including_download": round(elapsed, 1),
        "working_directory": "empty temporary directory (no project files)",
    }
    if not args.no_save:
        nbformat.write(nb, nb_path)
        print("saved executed notebook ->", nb_path)
    if args.keep_outputs:
        dest = Path(args.keep_outputs)
        shutil.rmtree(dest, ignore_errors=True)
        shutil.copytree(tmp / "solvermatch_work" / "outputs", dest)
        print("notebook-run outputs copied to", dest)
    # A notebook-run data cache lets verify_outputs.py find the raw files for this run.
    if args.keep_outputs:
        shutil.rmtree(Path(args.keep_outputs).parent / "nb_data_cache", ignore_errors=True)
        shutil.copytree(tmp / "solvermatch_work" / "data_cache", Path(args.keep_outputs).parent / "nb_data_cache")
    shutil.rmtree(tmp, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
