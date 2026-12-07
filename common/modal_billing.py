"""What Modal billed for a run, in dollars, per method and target.

Every app the launchers start carries the tags method, phase, target and run_id. This reads the
workspace billing report (`modal billing report`), keeps the rows whose tags match, and prints the
cost of each method and target split by resource (GPU type, CPU, Memory, ...).

  python common/modal_billing.py --run-id my-run --start 2026-01-01 [--end 2026-01-08]
      [--phase benchmark] [--method esmfold2] [--out-csv billing.csv]

The report holds dollars only, not hours; each method's scripts/05_gpu_accounting.py reports GPU-hours.
The billed amount covers everything the apps ran, including model loading, input preparation
and collection. --start is inclusive and --end exclusive, in UTC;
--end defaults to now. Needs the modal CLI signed in to the workspace that ran the apps.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from collections import defaultdict


def billed(run_id: str, start: str, end: str | None, phase: str | None, method: str | None) -> dict:
    """{(method, target): {resource: dollars}} for the billing rows tagged with this run."""
    cmd = ["modal", "billing", "report", "--start", start, "--tag-names", "method,phase,target,run_id",
           "--show-resources", "--json"] + (["--end", end] if end else [])
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        sys.exit(f"modal billing report failed:\n{res.stderr}")
    out: dict = defaultdict(lambda: defaultdict(float))
    for row in json.loads(res.stdout):
        tags = row.get("tags") or {}
        tags = json.loads(tags) if isinstance(tags, str) else tags
        if tags.get("run_id") != run_id or (phase and tags.get("phase") != phase) \
                or (method and tags.get("method") != method):
            continue
        out[(tags.get("method", ""), tags.get("target", ""))][row["resource"]] += float(row["cost"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--start", required=True, help="first day, YYYY-MM-DD (UTC)")
    ap.add_argument("--end", default=None, help="day after the last, YYYY-MM-DD (UTC); default now")
    ap.add_argument("--phase", default=None)
    ap.add_argument("--method", default=None)
    ap.add_argument("--out-csv", default=None, help="also write the table as CSV")
    a = ap.parse_args()
    table = billed(a.run_id, a.start, a.end, a.phase, a.method)
    resources = sorted({r for costs in table.values() for r in costs})
    header = ["method", "target", *resources, "total"]
    rows = [[m, t, *[round(table[(m, t)].get(r, 0.0), 2) for r in resources], round(sum(table[(m, t)].values()), 2)]
            for m, t in sorted(table)]
    for line in [header, *rows]:
        print("  ".join(f"{str(v):>12}" for v in line))
    print(f"TOTAL ${sum(r[-1] for r in rows):,.2f}")
    if a.out_csv:
        with open(a.out_csv, "w", newline="") as fh:
            csv.writer(fh).writerows([header, *rows])


if __name__ == "__main__":
    main()
