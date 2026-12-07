"""Per-target GPU-hours for esmfold2, from each target's run_manifest.json.

A worker's time used is the sum of `trajectory_s` over its saved designs: the wall time of each
design (the design loop plus the four critic folds). Model loading and a design cut short by a killed
container are not counted. Every saved design is counted, including each worker's last one, which
finishes slightly past its budget.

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

CSV_COLUMNS = ["target_id", "n_designs", "n_workers", "gpu_h"]


def target_rows(designs_dir: Path, targets: list[str]) -> list[list]:
    """[target, n_designs, n_workers, gpu_h] for each target; exits if a target has no run_manifest.json."""
    rows = []
    for t in targets:
        path = designs_dir / t / "run_manifest.json"
        if not path.is_file():
            sys.exit(f"{path} not found; run 03_collect_results.py for this run to write it")
        m = json.loads(path.read_text())
        rows.append([t, m["designs"], m["workers"], m["gpu_hours"]])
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
    print("%-8s %9s %9s %10s" % ("target", "n_designs", "n_workers", "GPU-h"))
    for t, n, w, h in rows:
        print("%-8s %9d %9d %10.3f" % (t, n, w, h))
    print("%-8s %9d %9d %10.3f" % ("TOTAL", sum(r[1] for r in rows), sum(r[2] for r in rows), sum(r[3] for r in rows)))
    if a.out_csv is not None:
        with open(a.out_csv, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(CSV_COLUMNS)
            w.writerows([t, n, k, f"{h:.3f}"] for t, n, k, h in rows)


if __name__ == "__main__":
    main()
