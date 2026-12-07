"""Build the esmfold2 panel CSVs: the top-N designs per target.

Reads each target's designs.jsonl and writes `esmfold2_<T>_top<N>.csv`
per target plus the consolidated `esmfold2_selected_top<N>.csv`.

Per target:
  1. Drop each worker's last design. A worker starts a design only while under its budget, so its
     last design is the one that finished past it.
  2. Rank the rest by `method_confidence.hero_iptm_mean` (mean ipTM of the four Hero critics),
     descending. Designs without a mean are dropped. Ties: design_id, then file order.
  3. Keep one design per distinct `vhh_sequence` (the highest ranked).
  4. Take the first N.

  python scripts/04_build_panel.py --designs-dir results/<run_id> --out-dir panels [--top-n 24]

--designs-dir holds <T>/designs.jsonl (the 03_collect_results.py output) or <T>.jsonl per target.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common"))
import settings  # noqa: E402

CSV_COLUMNS = ["target_id", "design_id", "vhh_sequence", "hero_iptm_mean", "rank"]


def hero_mean(rec: dict):
    return (rec.get("method_confidence") or {}).get("hero_iptm_mean")


def drop_last_per_worker(records: list[dict]) -> list[dict]:
    """`records` without each worker's highest-`order` design."""
    last: dict[str, int] = {}
    for r in records:
        last[r["worker"]] = max(last.get(r["worker"], -1), r["order"])
    return [r for r in records if r["order"] != last[r["worker"]]]


def select_panel(records: list[dict], top_n: int) -> list[dict]:
    """The top-N panel for one target, highest rank first (steps 1-4 of the module docstring)."""
    pos = {id(r): i for i, r in enumerate(records)}
    kept = [r for r in drop_last_per_worker(records) if hero_mean(r) is not None]
    ordered = sorted(kept, key=lambda r: (-hero_mean(r), str(r.get("design_id", "")), pos[id(r)]))
    seen: set = set()
    out: list[dict] = []
    for r in ordered:
        if len(out) >= max(0, int(top_n)):
            break
        seq = r.get("vhh_sequence")
        key = seq if seq else ("\0noseq", pos[id(r)])        # a record without a sequence is never a duplicate
        if key in seen:
            continue
        seen.add(key)
        out.append(r)
    return out


def panel_csv(panel_by_target: dict[str, list[dict]], targets: list[str]) -> bytes:
    """Serialize {target: [records]} to the panel CSV (CRLF line endings)."""
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\r\n")
    w.writerow(CSV_COLUMNS)
    for t in targets:
        for rank, d in enumerate(panel_by_target.get(t, []), 1):
            w.writerow([d["target_id"], d["design_id"], d["vhh_sequence"], f"{hero_mean(d):.6f}", rank])
    return buf.getvalue().encode()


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
        report["per_target"][t] = {"pool": len(recs), "panel": len(panel)}
        (out_dir / f"esmfold2_{t}_top{top_n}.csv").write_bytes(panel_csv({t: panel}, [t]))
    consolidated = out_dir / f"esmfold2_selected_top{top_n}.csv"
    consolidated.write_bytes(panel_csv(panel_by_target, targets))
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
