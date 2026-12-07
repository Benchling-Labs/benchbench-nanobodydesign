"""Collect boltzgen results: one record per design from every finished task of a target.

Runs in a Modal CPU container against the runs volume, after the workers finish:
  modal run scripts/03_collect_results.py::collect --run-id <id> --targets PDL1,IL6,...

Per target it writes, on the runs volume:
  results/<phase>/<run_id>/<target>/designs.jsonl     one record per design
  results/<phase>/<run_id>/<target>/run_manifest.json counts and GPU time used, per worker and in total
  results/<phase>/<run_id>/<target>/MANIFEST.sha256   sha256 of designs.jsonl
Fetch them with `modal volume get <runs volume> results/<phase>/<run_id> .`

Every row of every finished task's all_designs_metrics.csv becomes a record, in worker and task
order; repeated sequences are kept. `backbone_cif` is the path of the design's Boltz-2 refolded
complex on the runs volume; structures are not copied. Choosing a panel is 04_build_panel.py's job.

When config.yaml sets s3.bucket, the folder is also uploaded to
s3://<bucket>/<prefix>/boltzgen/<phase>/<run_id>/<target>/ and checked. Nothing is deleted.
"""
from __future__ import annotations

import csv
import datetime
import hashlib
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent.parent / "common")]

import modal  # noqa: E402

import settings  # noqa: E402
import tasks  # noqa: E402

METHOD = "boltzgen"
TOOL_VERSION = "boltzgen==0.3.2@31d9d9b"
MOUNT_RUNS = "/vol/runs"
# columns of all_designs_metrics.csv copied into each record's method_confidence
CONF_KEYS = ("design_to_target_iptm", "min_design_to_target_pae", "design_ptm", "iptm", "ptm",
             "pass_filters", "quality_score", "final_rank")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return v


def framework_of(sequence: str, patterns: dict) -> str | None:
    """The name of the pool framework a VHH sequence is built on: the one whose framework residues
    and CDR lengths it matches. None if it matches none or more than one. BoltzGen does not record
    which scaffold it drew for a design."""
    hits = [name for name, pat in patterns.items() if pat.fullmatch(sequence)]
    return hits[0] if len(hits) == 1 else None


def task_records(task_dir: Path, target_dir: Path, patterns: dict, cum_hours: float, now: str) -> list[dict]:
    """The records of one finished task: one per row of its all_designs_metrics.csv that has a
    sequence. gpu_seconds is the task's time divided evenly over those rows."""
    csv_path = task_dir / tasks.ALL_CSV
    if not csv_path.exists():
        return []
    task_s = float(json.loads((task_dir / tasks.DONE).read_text()).get("gpu_seconds") or 0.0)
    rows = [r for r in csv.DictReader(open(csv_path)) if (r.get("designed_chain_sequence") or "").strip()]
    rel = str(task_dir.relative_to(target_dir.parent))                  # <target>/w<kkk>/task-<iii>
    vol_rel = str(task_dir.relative_to(target_dir.parents[3]))          # workers/<phase>/<run_id>/<target>/...
    records = []
    for r in rows:
        cid = (r.get("id") or "").strip()
        conf = {}
        for ck in CONF_KEYS:
            v = r.get(ck)
            if v in (None, ""):
                continue
            conf[ck] = (v == "True") if ck == "pass_filters" else _num(v)
        seq = r["designed_chain_sequence"].strip().upper()
        records.append({
            "method": METHOD, "target_id": target_dir.name, "design_id": tasks.design_id(rel, cid),
            "vhh_sequence": seq, "binder_chain": "B", "framework": framework_of(seq, patterns),
            "method_confidence": conf or None,
            "backbone_cif": f"{vol_rel}/{tasks.IFOLD_DIR}/refold_cif/{cid}.cif",
            "gpu_seconds": round(task_s / len(rows), 2),
            "cumulative_gpu_hours": cum_hours,
            "tool_version": TOOL_VERSION, "created_utc": now,
        })
    return records


def merge_target(mount: str, phase: str, run_id: str, tid: str) -> dict:
    """Write one target's designs.jsonl from its finished tasks
    (workers/<phase>/<run_id>/<tid>/w<kkk>/task-<iii>/) and return a receipt."""
    target_dir = Path(mount) / "workers" / phase / run_id / tid
    out = Path(mount) / "results" / phase / run_id / tid
    out.mkdir(parents=True, exist_ok=True)
    pool = json.loads((target_dir / "inputs" / "scaffolds" / "_framework_pool.json").read_text())
    patterns = {name: re.compile(pat) for name, pat in pool["patterns"].items()}
    cumh = tasks.cum_hours_by_task(str(target_dir))
    now = datetime.datetime.now(datetime.timezone.utc).isoformat()
    done = sorted(target_dir.glob(f"w*/task-*/{tasks.DONE}"))
    records, worker_seconds = [], {}
    for meta_path in done:
        # a worker's time used: its finished tasks' times minus its first task's model load
        meta = json.loads(meta_path.read_text())
        load_s = float(meta.get("model_load_seconds") or 0.0) if int(meta.get("task_idx", -1)) == 0 else 0.0
        worker = meta_path.parent.parent.name
        worker_seconds[worker] = round(worker_seconds.get(worker, 0.0) + float(meta.get("gpu_seconds") or 0.0) - load_s, 1)
        records += task_records(meta_path.parent, target_dir, patterns, cumh.get(os.path.normpath(meta_path.parent), 0.0), now)
    (out / "designs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    gpu_hours = round(sum(worker_seconds.values()) / 3600, 3)
    (out / "run_manifest.json").write_text(json.dumps({
        "method": METHOD, "phase": phase, "run_id": run_id, "target_id": tid,
        "designs": len(records), "workers": len(worker_seconds),
        "gpu_hours": gpu_hours, "worker_gpu_seconds": worker_seconds}, indent=2))
    (out / "MANIFEST.sha256").write_text(json.dumps({"designs.jsonl": _sha256(out / "designs.jsonl")}, indent=2))
    return {"designs": len(records), "tasks": len(done),
            "tasks_failed": len(list(target_dir.glob("w*/task-*/_task_failed.json"))),
            "tasks_oom": len(list(target_dir.glob("w*/task-*/_task_oom.json"))),
            "gpu_hours": gpu_hours, "folder": str(out.relative_to(mount)), "verified": True}


def upload_target(mount: str, phase: str, run_id: str, tid: str) -> dict:
    """Upload one target's results folder to S3 and check designs.jsonl downloads back with the
    manifest's sha256."""
    import boto3
    s3 = boto3.client("s3")
    out = Path(mount) / "results" / phase / run_id / tid
    prefix = f"{settings.S3_PREFIX}/{METHOD}/{phase}/{run_id}/{tid}/"
    for name in ("designs.jsonl", "run_manifest.json", "MANIFEST.sha256"):
        s3.upload_file(str(out / name), settings.S3_BUCKET, prefix + name)
    tmp = Path("/tmp/boltzgen-restore-check")
    s3.download_file(settings.S3_BUCKET, prefix + "designs.jsonl", str(tmp))
    ok = _sha256(tmp) == json.loads((out / "MANIFEST.sha256").read_text())["designs.jsonl"]
    return {"s3_prefix": f"s3://{settings.S3_BUCKET}/{prefix}", "verified": ok}


def merge_targets(mount: str, phase: str, run_id: str, targets: list[str]) -> dict:
    """Merge (and, with a bucket configured, upload) every target. Returns
    {verified, per_target: {tid: {designs, tasks, gpu_hours, folder, verified, ...}}}."""
    per_target = {}
    for tid in targets:
        receipt = merge_target(mount, phase, run_id, tid)
        if settings.S3_BUCKET:
            receipt.update(upload_target(mount, phase, run_id, tid))
        per_target[tid] = receipt
    return {"phase": phase, "run_id": run_id, "per_target": per_target,
            "verified": all(r["verified"] for r in per_target.values())}


app = modal.App("boltzgen-collect-results", tags=settings.run_tags(METHOD))
runs_vol = modal.Volume.from_name(settings.runs_volume(METHOD), version=2, create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.12").pip_install("boto3")
         .add_local_python_source("settings", "tasks"))


@app.function(image=image, timeout=2 * 60 * 60, cpu=4.0, memory=16384, volumes={MOUNT_RUNS: runs_vol},
              secrets=settings.aws_secrets(), env=settings.container_env())
def collect_fn(phase: str, run_id: str, targets: list[str]) -> dict:
    receipt = merge_targets(MOUNT_RUNS, phase, run_id, targets)
    runs_vol.commit()
    return receipt


@app.local_entrypoint()
def collect(phase: str = "benchmark", run_id: str = "", targets: str = ""):
    tids = [t.strip() for t in targets.split(",") if t.strip()]
    if not run_id or not tids:
        raise SystemExit("usage: --run-id <id> --targets T1,T2,... [--phase benchmark]")
    receipt = collect_fn.remote(phase, run_id, tids)
    print(json.dumps(receipt, indent=2))
    print("RECEIPT " + json.dumps(receipt))                        # one-line sentinel the launcher parses
