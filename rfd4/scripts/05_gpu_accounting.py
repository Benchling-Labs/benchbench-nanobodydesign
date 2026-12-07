"""Per-target GPU-hours for rfd4, from each target's run_manifest.json.

A worker's time used is the sum over its rounds of the generate call's whole container time (model
load included) plus the round's OpenFold3 cofold time. A round whose cofold failed counts its
generation time and writes no design; the time the worker waited on the failed cofold call (retries
and container starts included) is not design time and is reported apart, as failed-cofold hours. A
generate call that fails on every retry is not counted.

This is the count the per-target budget is spent in. 03_collect_results.py writes it to run_manifest.json
beside designs.jsonl, per worker and in total.

  python scripts/05_gpu_accounting.py --designs-dir results/<run_id> [--out-csv gpu_hours.csv]

--designs-dir holds <TARGET>/run_manifest.json for each target (the 03_collect_results.py output).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common"))
import settings  # noqa: E402

CSV_COLUMNS = ["target_id", "n_designs", "n_workers", "gpu_h", "failed_cofold_h"]


def target_rows(designs_dir: Path, targets: list[str]) -> list[list]:
    """[target, n_designs, n_workers, gpu_h, failed_cofold_h] for each target; exits if a target has no run_manifest.json."""
    rows = []
    for t in targets:
        path = designs_dir / t / "run_manifest.json"
        if not path.is_file():
            sys.exit(f"{path} not found; run 03_collect_results.py for this run to write it")
        m = json.loads(path.read_text())
        rows.append([t, m["designs"], m["workers"], m["gpu_hours"], m.get("failed_cofold_hours", 0.0)])
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--designs-dir", required=True, type=Path, help="dir of <TARGET>/run_manifest.json")
    ap.add_argument("--targets", nargs="*", default=None,
                    help="default: every target with results in --designs-dir, alphabetically")
    ap.add_argument("--out-csv", type=Path, default=None, help="also write the per-target table as CSV")
    a = ap.parse_args()
    a.targets = a.targets or settings.targets_in(a.designs_dir)
    rows = target_rows(a.designs_dir, a.targets)
    print("%-8s %9s %9s %10s %15s" % ("target", "n_designs", "n_workers", "GPU-h", "failed-cofold-h"))
    for row in rows + [["TOTAL"] + [sum(r[i] for r in rows) for i in range(1, 5)]]:
        print("%-8s %9d %9d %10.3f %15.3f" % tuple(row))
    if a.out_csv is not None:
        with open(a.out_csv, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(CSV_COLUMNS)
            w.writerows([t, n, k, f"{h:.3f}", f"{f:.3f}"] for t, n, k, h, f in rows)


if __name__ == "__main__":
    main()
