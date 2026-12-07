"""Build the bindcraft2 panel CSVs: the top-N designs per target.

Reads each target's designs.jsonl and writes `bindcraft2_<T>_top<N>.csv`
per target plus the consolidated `bindcraft2_selected_top<N>.csv`.

Per target:
  1. Take the designs BindCraft2 accepted, ordered by i_pDAE, highest first (i_pDAE is BindCraft2's
     0-1 interface confidence; higher is better). Ties go to the higher i_pTM, then the lower i_pAE,
     then the design id.
  2. If there are fewer than N, fill from the candidates that failed a BindCraft2 filter, ordered by
     i_pTM (higher is better, ties by ascending i_pDAE). A candidate qualifies only with an i_pTM and
     an i_pDAE above 0; an i_pDAE of 0 marks a candidate with no interface. A candidate that passed
     the filters but is not the one BindCraft2 accepted for its backbone is in neither step.
  3. Keep one design per distinct `vhh_sequence` (the first in that order) and take the first N. A
     target with fewer than N qualifying sequences gets a shorter panel.
`nomination_source` in the CSV says which step a row came from.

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

CSV_COLUMNS = ["target_id", "design_id", "vhh_sequence", "i_pDAE", "i_pTM", "nomination_source", "rank"]
_NUMBER = (int, float)


def _conf(rec: dict) -> dict:
    return rec.get("method_confidence") or {}


def _ipdae(rec: dict) -> float:
    v = _conf(rec).get("ipdae")
    return v if isinstance(v, _NUMBER) and v > 0 else float("inf")


def _valid_fill(rec: dict) -> bool:
    c = _conf(rec)
    return (not rec.get("passed_filters")
            and isinstance(c.get("iptm"), _NUMBER) and isinstance(c.get("ipdae"), _NUMBER) and c["ipdae"] > 0)


def _accept_order(rec: dict) -> tuple:
    """Sort key for accepted designs: i_pDAE descending, i_pTM descending, i_pAE ascending, design id.
    A missing value sorts last within its position."""
    c = _conf(rec)
    def num(k):
        return c[k] if isinstance(c.get(k), _NUMBER) else None
    ipdae, iptm, ipae = num("ipdae"), num("iptm"), num("ipae")
    return (ipdae is None, -(ipdae or 0.0), iptm is None, -(iptm or 0.0),
            ipae is None, ipae or 0.0, str(rec.get("design_id", "")))


def select_panel(records: list[dict], top_n: int) -> list[dict]:
    """The top-N panel for one target, best first (steps 1-3 of the module docstring)."""
    accepted = sorted((r for r in records if r.get("natively_accepted")), key=_accept_order)
    fills = sorted((r for r in records if not r.get("natively_accepted") and _valid_fill(r)),
                   key=lambda r: (-_conf(r)["iptm"], _ipdae(r)))
    seen: set = set()
    out: list[dict] = []
    for r in accepted + fills:
        if len(out) >= top_n:
            break
        seq = r.get("vhh_sequence")
        if not seq or seq in seen:
            continue
        seen.add(seq)
        out.append(r)
    return out


def write_csv(path: Path, panel_by_target: dict[str, list[dict]], targets: list[str]) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(CSV_COLUMNS)
        for t in targets:
            for rank, d in enumerate(panel_by_target.get(t, []), 1):
                c = _conf(d)
                w.writerow([d["target_id"], d["design_id"], d["vhh_sequence"],
                            f"{c['ipdae']:.2f}" if isinstance(c.get("ipdae"), _NUMBER) else "",
                            f"{c['iptm']:.2f}" if isinstance(c.get("iptm"), _NUMBER) else "",
                            "native_accept" if d.get("natively_accepted") else "refold_pool_fallback", rank])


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
        report["per_target"][t] = {"pool": len(recs), "panel": len(panel),
                                   "native_accepts_in_panel": sum(1 for d in panel if d.get("natively_accepted"))}
        write_csv(out_dir / f"bindcraft2_{t}_top{top_n}.csv", {t: panel}, [t])
    consolidated = out_dir / f"bindcraft2_selected_top{top_n}.csv"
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
