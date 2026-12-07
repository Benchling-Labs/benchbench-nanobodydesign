"""Collect esmfold2 results: merge each target's worker output into one results folder.

Runs in a Modal CPU container against the runs volume, after the GPU workers finish:
  modal run scripts/03_collect_results.py::collect --run-id <id> --targets PDL1,IL6,...

Per target it writes, on the runs volume:
  results/<phase>/<run_id>/<target>/designs.jsonl       one record per design
  results/<phase>/<run_id>/<target>/run_manifest.json   counts and GPU time used, per worker and in total
  results/<phase>/<run_id>/<target>/MANIFEST.sha256     sha256 of the two files above
Fetch them with `modal volume get <runs volume> results/<phase>/<run_id> .`

`backbone_cif` is the path on the runs volume of the design's structure from its best critic (the one
with the highest Hero ipTM); structures are not copied.

When config.yaml sets s3.bucket, the same folder is uploaded to
s3://<bucket>/<prefix>/esmfold2/<phase>/<run_id>/<target>/ and checked. Nothing is deleted, on the
volume or in S3.
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent.parent / "common")]

import modal  # noqa: E402

import settings  # noqa: E402

METHOD = "esmfold2"
BINDER_CHAIN = "B"
TOOL_VERSION = "esm-cookbook@v3.4.1.post1+public-direct"
MOUNT_RUNS = "/vol/runs"


# ---------- worker rows -> designs.jsonl records ----------

def read_rows(worker_dir: str | Path) -> list[dict]:
    """A worker's rows.jsonl as a list, in file order. An undecodable line is skipped with a
    warning."""
    rows, skipped = [], 0
    path = Path(worker_dir) / "rows.jsonl"
    for line in path.read_text().splitlines() if path.exists() else []:
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            skipped += 1
    if skipped:
        print(f"WARNING: skipped {skipped} undecodable line(s) in {path}", flush=True)
    return rows


def _hero_mean(iptm: dict) -> float | None:
    vals = [v for v in (iptm or {}).values() if v is not None]
    return sum(vals) / len(vals) if vals else None


def to_contract(row: dict, *, tool_version: str, target_id: str | None = None, now: str | None = None,
                gpu_seconds_per_seq: float | None = None, worker: str | None = None,
                order: int | None = None) -> dict:
    """One design row -> one designs.jsonl record."""
    tid = target_id or row["target"]
    seed, rep = int(row["seed"]), int(row["row"])
    iptm = row.get("iptm") or {}                                     # per-critic Hero ipTM
    return {
        "method": METHOD,
        "target_id": tid,
        "design_id": f"{tid}-{METHOD}-s{seed}-r{rep}",
        "vhh_sequence": row["binder"],                               # the full VHH, not only the CDRs
        "binder_chain": BINDER_CHAIN,
        "framework": row.get("framework"),
        "seed": seed,
        "method_confidence": {"hero_iptm": iptm, "hero_iptm_mean": _hero_mean(iptm)},
        "backbone_cif": None,                                        # set by merge_target
        # the worker's GPU time (model load included) split evenly over its designs; this design's own
        # trajectory_s when the worker left no timing summary
        "gpu_seconds": round(gpu_seconds_per_seq, 3) if gpu_seconds_per_seq is not None else row.get("trajectory_s"),
        "trajectory_s": row.get("trajectory_s"),                     # seconds this design took (design loop + critic folds)
        "tool_version": tool_version,
        "worker": worker,                                            # <target>-w<k>
        "order": order,                                              # position of this design in its worker's output
        "created_utc": now or datetime.now(timezone.utc).isoformat(),
    }


# ---------- merge and upload ----------

def best_critic(iptm: dict | None) -> str | None:
    """The critic with the highest Hero ipTM for a design (the structure to keep). None if unscored."""
    scored = {k: v for k, v in (iptm or {}).items() if v is not None}
    return max(scored, key=scored.get) if scored else None


def cif_name(design_idx: int, row: int, critic: str) -> str:
    """The CIF filename the design worker writes under structures/."""
    return f"design{int(design_idx):07d}_r{int(row)}_{critic}.cif"


def worker_gpu_seconds_per_seq(meta_paths: list) -> float | None:
    """GPU seconds per emitted design for one worker: the predict window plus model load, summed over
    the worker's run_meta files (one per attempt that ended cleanly), divided by the designs those
    attempts emitted (n_emitted). run_meta files without n_emitted divide by the worker's total row
    count instead."""
    metas = [json.loads(Path(mp).read_text()) for mp in meta_paths]
    tot = sum((float(m["predict_end_epoch"]) - float(m["predict_start_epoch"])) + float(m.get("model_load_s", 0.0))
              for m in metas)
    if metas and all("n_emitted" in m for m in metas):
        n = sum(int(m["n_emitted"]) for m in metas)
    else:
        n = max((int(m.get("n_rows") or 0) for m in metas), default=0)
    return (tot / n) if n > 0 else None


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def merge_target(mount: str, phase: str, run_id: str, tid: str) -> dict:
    """Write one target's results folder from its worker folders
    (workers/<phase>/<run_id>/<tid>-w<k>/) and return a receipt.

    Each record's `backbone_cif` is the path of its best-critic structure, relative to the volume."""
    out = Path(mount) / "results" / phase / run_id / tid
    out.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc).isoformat()
    recs, kept, worker_seconds = [], 0, {}
    for wd in sorted(d for d in (Path(mount) / "workers" / phase / run_id).glob(f"{tid}-w*") if d.is_dir()):
        gps = worker_gpu_seconds_per_seq(sorted(wd.glob("run_meta_*.json")))
        sdir = wd / "structures"
        rows = read_rows(wd)
        # a worker's time used: the sum of its saved designs' trajectory_s; an untimed design raises
        worker_seconds[wd.name] = round(sum(float(row["trajectory_s"]) for row in rows), 3)
        for order, row in enumerate(rows):
            rec = to_contract(row, tool_version=TOOL_VERSION, target_id=tid, now=now,
                                gpu_seconds_per_seq=gps, worker=wd.name, order=order)
            best = best_critic(row.get("iptm"))
            src = sdir / cif_name(row["design_idx"], row["row"], best) if best else None
            if src is not None and src.exists():
                rec["backbone_cif"] = str(src.relative_to(mount))
                kept += 1
            recs.append(rec)
    (out / "designs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    gpu_hours = round(sum(worker_seconds.values()) / 3600, 3)
    (out / "run_manifest.json").write_text(json.dumps({
        "method": METHOD, "phase": phase, "run_id": run_id, "target_id": tid,
        "designs": len(recs), "workers": len(worker_seconds),
        "gpu_hours": gpu_hours, "worker_gpu_seconds": worker_seconds}, indent=2))
    manifest = {name: _sha256(out / name) for name in ("designs.jsonl", "run_manifest.json")}
    (out / "MANIFEST.sha256").write_text(json.dumps(manifest, indent=2, sort_keys=True))
    return {"designs": len(recs), "kept_cifs": kept, "folder": str(out.relative_to(mount)),
            "workers": len(worker_seconds), "gpu_hours": gpu_hours, "verified": True}


def upload_target(mount: str, phase: str, run_id: str, tid: str) -> dict:
    """Upload one target's results folder to S3, then check every file is listed and that a sample
    downloads back with the manifest's sha256."""
    import boto3
    s3 = boto3.client("s3")
    out = Path(mount) / "results" / phase / run_id / tid
    prefix = f"{settings.S3_PREFIX}/{METHOD}/{phase}/{run_id}/{tid}/"
    manifest = json.loads((out / "MANIFEST.sha256").read_text())
    for rel in [*manifest, "MANIFEST.sha256"]:
        s3.upload_file(str(out / rel), settings.S3_BUCKET, prefix + rel)
    listed = {o["Key"] for page in s3.get_paginator("list_objects_v2").paginate(Bucket=settings.S3_BUCKET, Prefix=prefix)
              for o in page.get("Contents", [])}
    count_ok = all(prefix + rel in listed for rel in manifest)
    restore_ok = True
    tmp = Path("/tmp/esmfold2-restore-check")
    for rel in list(manifest)[:: max(1, len(manifest) // 5)]:
        s3.download_file(settings.S3_BUCKET, prefix + rel, str(tmp))
        restore_ok = restore_ok and _sha256(tmp) == manifest[rel]
    return {"s3_prefix": f"s3://{settings.S3_BUCKET}/{prefix}", "count_ok": count_ok,
            "restore_ok": restore_ok, "verified": count_ok and restore_ok}


def merge_targets(mount: str, phase: str, run_id: str, targets: list[str]) -> dict:
    """Merge (and, with a bucket configured, upload) every target. Returns
    {verified, per_target: {tid: {designs, kept_cifs, gpu_seconds, folder, verified, ...}}}."""
    per_target = {}
    for tid in targets:
        receipt = merge_target(mount, phase, run_id, tid)
        if settings.S3_BUCKET:
            receipt.update(upload_target(mount, phase, run_id, tid))
        per_target[tid] = receipt
    return {"phase": phase, "run_id": run_id, "per_target": per_target,
            "verified": all(r["verified"] for r in per_target.values())}


# ---------- Modal app ----------

app = modal.App("esmfold2-collect-results", tags=settings.run_tags(METHOD))
runs_vol = modal.Volume.from_name(settings.runs_volume(METHOD), version=2, create_if_missing=True)
image = modal.Image.debian_slim(python_version="3.12").pip_install("boto3").add_local_python_source("settings")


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
