"""Build the germinal panel CSVs: the top-N designs per target.

Reads each target's designs.jsonl and writes `germinal_<T>_top<N>.csv`
per target plus the consolidated `germinal_selected_top<N>.csv`.

Per target: order the designs by `external_iptm` (Protenix's interface pTM for the design with its
target), highest first; designs without a value go last, and ties go to the later design (higher
worker number, then later table and row within the worker). Keep one design per distinct `vhh_sequence` (the first
in that order) and take the first N. A target with fewer than N distinct sequences gets a shorter
panel.

--redesign-candidates-only ranks only the records whose `germinal_table` is redesign_candidates: the
redesigned sequences that failed Germinal's final filters.

  python scripts/04_build_panel.py --designs-dir results/<run_id> --out-dir panels [--top-n 24]
      [--redesign-candidates-only]

--designs-dir holds <T>/designs.jsonl (the 03_collect_results.py output) or <T>.jsonl per target.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common"))
import settings  # noqa: E402

CSV_COLUMNS = ["target_id", "design_id", "vhh_sequence", "external_iptm", "rank"]


def _iptm(rec: dict):
    v = (rec.get("method_confidence") or {}).get("external_iptm")
    return v if isinstance(v, (int, float)) else None


TABLE_ORDER = ["redesign_candidates", "accepted", "trajectories"]


def _position(rec: dict) -> tuple[int, int, int]:
    """(worker, table, row within the table) of a design, from its design_id
    <target>-germinal-w<k>-<table letter><n> and its germinal_table."""
    worker, n = rec["design_id"].rsplit("-", 2)[-2:]
    return int(worker[1:]), TABLE_ORDER.index(rec["germinal_table"]), int(n[1:])


def select_panel(records: list[dict], top_n: int) -> list[dict]:
    """The top-N panel for one target, best first (see the module docstring)."""
    ranked = sorted(records, key=lambda r: (_iptm(r) is not None, _iptm(r) or 0.0, _position(r)), reverse=True)
    seen: set = set()
    out: list[dict] = []
    for r in ranked:
        if len(out) >= top_n:
            break
        if r["vhh_sequence"] in seen:
            continue
        seen.add(r["vhh_sequence"])
        out.append(r)
    return out


def write_csv(path: Path, panel_by_target: dict[str, list[dict]], targets: list[str]) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(CSV_COLUMNS)
        for t in targets:
            for rank, d in enumerate(panel_by_target.get(t, []), 1):
                v = _iptm(d)
                w.writerow([d["target_id"], d["design_id"], d["vhh_sequence"], "" if v is None else f"{v:.4f}", rank])


def _load_designs(designs_dir: Path, t: str) -> list[dict]:
    flat = designs_dir / f"{t}.jsonl"
    path = flat if flat.is_file() else designs_dir / t / "designs.jsonl"
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def build(designs_dir: Path, out_dir: Path, *, top_n: int, targets: list[str],
          redesign_candidates_only: bool = False) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    panel_by_target: dict[str, list[dict]] = {}
    report: dict = {"top_n": top_n, "per_target": {}}
    for t in targets:
        recs = _load_designs(designs_dir, t)
        if redesign_candidates_only:
            recs = [r for r in recs if r["germinal_table"] == "redesign_candidates"]
        panel = select_panel(recs, top_n)
        panel_by_target[t] = panel
        report["per_target"][t] = {"pool": len(recs), "panel": len(panel)}
        write_csv(out_dir / f"germinal_{t}_top{top_n}.csv", {t: panel}, [t])
    consolidated = out_dir / f"germinal_selected_top{top_n}.csv"
    write_csv(consolidated, panel_by_target, targets)
    report["consolidated"] = str(consolidated)
    report["panel_total"] = sum(len(v) for v in panel_by_target.values())
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--designs-dir", required=True, type=Path, help="dir of <T>/designs.jsonl or <T>.jsonl")
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--top-n", type=int, default=24)
    ap.add_argument("--targets", nargs="*", default=None,
                    help="default: every target with results in --designs-dir, alphabetically")
    ap.add_argument("--redesign-candidates-only", action="store_true",
                    help="rank only the designs that failed Germinal's final filters")
    a = ap.parse_args()
    a.targets = a.targets or settings.targets_in(a.designs_dir)
    print(json.dumps(build(a.designs_dir, a.out_dir, top_n=a.top_n, targets=a.targets,
                           redesign_candidates_only=a.redesign_candidates_only), indent=2))


if __name__ == "__main__":
    main()
