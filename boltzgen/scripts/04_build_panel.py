"""Build the boltzgen panel CSVs: the top-N designs per target, chosen by BoltzGen's own filter.

  modal run scripts/04_build_panel.py --run-id <id> [--out-dir panels] [--top-n 24]
      [--max-gpu-hours 192] [--targets PDL1,IL6] [--phase benchmark]

Writes `boltzgen_<T>_top<N>.csv` per target plus the consolidated `boltzgen_selected_top<N>.csv` into
--out-dir on the local machine. It runs on Modal because the selection is BoltzGen's `Filter` class,
which reads the per-task metric files on the runs volume.

Per target:
  1. Take the finished tasks whose cumulative GPU-hours (tasks.cum_hours_by_task) are at most
     --max-gpu-hours; 0 takes every task.
  2. Pool those tasks' aggregate_metrics_analyze.csv and ca_coords_sequences.pkl.gz.
  3. Run BoltzGen's Filter once over the pool with the nanobody-anything settings and budget = N. The
     Filter keeps one design per distinct designed sequence, ranks by its composite score and picks
     N with its sequence-diversity step (alpha = 0.001).
  4. Order the N by the Filter's quality_score, highest first. The Filter ranks a design that fails
     its thresholds below those that pass and does not remove it, so a panel is shorter than N only
     when the pool has fewer than N distinct sequences.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent.parent / "common")]

import modal  # noqa: E402

import settings  # noqa: E402
import tasks  # noqa: E402

METHOD = "boltzgen"
BOLTZGEN_VERSION = "0.3.2"
# nvidia/cuda:12.8.0-devel-ubuntu24.04; the same image steps as 02_design.py
BASE_IMAGE = "nvidia/cuda@sha256:9a8fffc32a955361aa66d754e7a0cda2513052eaf5aaf8f3ba69b80578d1c6a9"
MOUNT_RUNS = "/runs"
CSV_COLUMNS = ["target_id", "design_id", "vhh_sequence", "design_to_target_iptm", "native_composite_score", "rank"]

app = modal.App("boltzgen-build-panel", tags=settings.run_tags(METHOD))
runs_vol = modal.Volume.from_name(settings.runs_volume(METHOD), version=2, create_if_missing=True)
image = (
    modal.Image.from_registry(BASE_IMAGE, add_python="3.12")
    .apt_install("git", "build-essential")
    .run_commands("pip install --no-cache-dir uv")
    .run_commands(f"uv pip install --system boltzgen=={BOLTZGEN_VERSION} huggingface_hub gemmi")
    .add_local_python_source("settings", "tasks")
)


@app.function(image=image, cpu=4, memory=16 * 1024, timeout=3600, volumes={MOUNT_RUNS: runs_vol},
              env=settings.container_env())
def select_panel(phase: str, run_id: str, target: str, top_n: int, max_gpu_hours: float) -> list[dict]:
    """The top-N panel rows for one target, best first (steps 1-4 of the module docstring). Empty when
    the target has no finished task with metric files."""
    import glob
    import os
    import tempfile

    import pandas as pd
    from boltzgen.task.filter.filter import Filter

    runs_vol.reload()
    base = f"{MOUNT_RUNS}/workers/{phase}/{run_id}"
    tdir = f"{base}/{target}"
    kept = tasks.kept_tasks(tdir, max_gpu_hours)
    agg_frames, seq_frames, id2full = [], [], {}
    for td in sorted(glob.glob(f"{tdir}/w*/task-*")):
        if kept is not None and os.path.normpath(td) not in kept:
            continue
        ap = f"{td}/{tasks.IFOLD_DIR}/{tasks.AGG_CSV}"
        sp = f"{td}/{tasks.IFOLD_DIR}/{tasks.SEQ_PKL}"
        alld = f"{td}/{tasks.ALL_CSV}"
        if not (os.path.exists(f"{td}/{tasks.DONE}") and os.path.exists(ap)
                and os.path.exists(sp) and os.path.exists(alld)):
            continue
        rel = os.path.relpath(td, base)                       # <target>/w<kkk>/task-<iii>, unique per task
        a = pd.read_csv(ap)
        if a.empty:
            continue
        a["id"] = rel + ":" + a["id"].astype(str); agg_frames.append(a)
        s = pd.read_pickle(sp)[["id", "sequence"]].copy()
        s["id"] = rel + ":" + s["id"].astype(str); seq_frames.append(s)
        # the Filter works on the designed (CDR) residues; this maps its ids to the full VHH sequence
        for r in pd.read_csv(alld).itertuples():
            id2full[f"{rel}:{r.id}"] = str(r.designed_chain_sequence).strip().upper()
    if not agg_frames:
        return []
    pooled = pd.concat(agg_frames, ignore_index=True)
    has_df = any(str(c).startswith("designfolding-") for c in pooled.columns)
    stage = tempfile.mkdtemp(prefix="bgsel_")
    pooled.to_csv(f"{stage}/{tasks.AGG_CSV}", index=False)
    pd.concat(seq_frames, ignore_index=True).to_pickle(f"{stage}/{tasks.SEQ_PKL}", compression="gzip")
    flt = Filter(design_dir=stage, outdir=f"{stage}/out", budget=top_n, top_budget=10,
                 from_inverse_folded=True, use_affinity=False, filter_cysteine=True,
                 filter_designfolding=has_df, modality="peptide", alpha=0.001, random_state=0)
    flt.load_dataframe(); flt.filter_df(); flt.absolute_metrics(); flt.sort_df(); flt.optimize_diversity()
    dv = flt.df_div.copy()
    ic = "design_to_target_iptm" if "design_to_target_iptm" in dv.columns else "design_iptm"
    dv = dv.sort_values("quality_score", ascending=False).reset_index(drop=True)
    rows = []
    for rank, r in enumerate(dv.itertuples(), start=1):
        full = id2full.get(str(r.id))
        if not full:
            continue
        task_rel, boltzgen_id = str(r.id).split(":", 1)
        rows.append({"target_id": target,
                     "design_id": tasks.design_id(task_rel, boltzgen_id),
                     "vhh_sequence": full,
                     "design_to_target_iptm": (round(float(getattr(r, ic)), 6)
                                               if getattr(r, ic, None) is not None and pd.notna(getattr(r, ic)) else None),
                     "native_composite_score": round(float(r.quality_score), 6),
                     "rank": rank})
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        w.writeheader()
        w.writerows(rows)


@app.local_entrypoint()
def main(run_id: str, out_dir: str = "panels", top_n: int = 24, max_gpu_hours: float = 192.0,
         targets: str = "", phase: str = "benchmark"):
    """--targets is a comma-separated list; the default is every target in common/targets,
    alphabetically."""
    tids = [t.strip() for t in targets.split(",") if t.strip()] or settings.panel_targets()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    panels = list(select_panel.starmap([(phase, run_id, t, top_n, max_gpu_hours) for t in tids]))
    for t, rows in zip(tids, panels):
        write_csv(out / f"boltzgen_{t}_top{top_n}.csv", rows)
        print(f"{t}: {len(rows)} designs")
    write_csv(out / f"boltzgen_selected_top{top_n}.csv", [r for rows in panels for r in rows])
