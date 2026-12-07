"""Build the mber panel CSVs: the top-N designs per target.

Reads each target's designs.jsonl and writes `mber_<T>_top<N>.csv` per
target plus the consolidated `mber_selected_top<N>.csv`.

Per target: take the designs that passed mBER's accept gate (`passed_gate`), order them by `iptm`
(mBER's interface pTM from its evaluation refold), highest first, with ties in file order. Keep one
design per distinct `vhh_sequence` (the first in that order) and take the first N. A target with
fewer than N such designs gets a shorter panel.

  python scripts/04_build_panel.py --designs-dir results/<run_id> --out-dir panels [--top-n 24]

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

CSV_COLUMNS = ["target_id", "design_id", "vhh_sequence", "iptm", "rank"]


def _iptm(rec: dict) -> float:
    return (rec.get("method_confidence") or {}).get("iptm") or -1.0


def select_panel(records: list[dict], top_n: int) -> list[dict]:
    """The top-N panel for one target, best first (see the module docstring)."""
    ranked = sorted((r for r in records if r.get("passed_gate")), key=_iptm, reverse=True)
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
                w.writerow([d["target_id"], d["design_id"], d["vhh_sequence"], _iptm(d), rank])


def _load_designs(designs_dir: Path, t: str) -> list[dict]:
    flat = designs_dir / f"{t}.jsonl"
    path = flat if flat.is_file() else designs_dir / t / "designs.jsonl"
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def build(designs_dir: Path, out_dir: Path, *, top_n: int, targets: list[str]) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    panel_by_target: dict[str, list[dict]] = {}
    report: dict = {"top_n": top_n, "per_target": {}}
    for t in targets:
        recs = _load_designs(designs_dir, t)
        panel = select_panel(recs, top_n)
        panel_by_target[t] = panel
        report["per_target"][t] = {"pool": len(recs), "passed_gate": sum(bool(r.get("passed_gate")) for r in recs),
                                   "panel": len(panel)}
        write_csv(out_dir / f"mber_{t}_top{top_n}.csv", {t: panel}, [t])
    consolidated = out_dir / f"mber_selected_top{top_n}.csv"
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
    a = ap.parse_args()
    a.targets = a.targets or settings.targets_in(a.designs_dir)
    print(json.dumps(build(a.designs_dir, a.out_dir, top_n=a.top_n, targets=a.targets), indent=2))


if __name__ == "__main__":
    main()
