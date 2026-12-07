"""Collect rfd4 results: merge each target's worker files into one results folder.

Runs in a Modal CPU container against the runs volume, after the workers finish:
  modal run scripts/03_collect_results.py::collect --run-id <id> --targets PDL1,IL6,...

Per target it writes, on the runs volume:
  results/<phase>/<run_id>/<target>/designs.jsonl     one record per design
  results/<phase>/<run_id>/<target>/run_manifest.json counts and GPU time used, per worker and in total
  results/<phase>/<run_id>/<target>/MANIFEST.sha256   sha256 of designs.jsonl
Fetch them with `modal volume get <runs volume> results/<phase>/<run_id> .`

Each record carries the design's OpenFold3 cofold scores. Its `backbone_cif` is the path of the RFD4
design structure on the runs volume; structures are not copied. Choosing a panel is 04_build_panel.py's
job.

When config.yaml sets s3.bucket, the folder is also uploaded to
s3://<bucket>/<prefix>/rfd4/<phase>/<run_id>/<target>/ and checked. Nothing is deleted.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent.parent / "common")]

import modal  # noqa: E402

import settings  # noqa: E402

METHOD = "rfd4"
MOUNT_RUNS = "/vol/runs"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def merge_target(mount: str, phase: str, run_id: str, tid: str) -> dict:
    """Write one target's designs.jsonl from its worker shards
    (workers/<phase>/<run_id>/<tid>/outputs/shards/<tid>-w<k>.jsonl, read in worker order; a design_id
    seen twice is kept once) and return a receipt."""
    out = Path(mount) / "results" / phase / run_id / tid
    out.mkdir(parents=True, exist_ok=True)
    shard_dir = Path(mount) / "workers" / phase / run_id / tid / "outputs" / "shards"
    shards = sorted(shard_dir.glob(f"{tid}-w*.jsonl"), key=lambda p: int(p.stem.rsplit("-w", 1)[1]))
    seen, lines, worker_seconds, workers, failed_cofold_s = set(), [], {}, 0, 0.0
    for shard in shards:
        n, gpu_s = 0, 0.0
        for line in shard.read_text().splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:     # a partial line from a write that was cut short
                print(f"WARNING: skipped an undecodable line in {shard}", flush=True)
                continue
            if rec["design_id"] in seen:
                continue
            seen.add(rec["design_id"])
            lines.append(line)
            gpu_s += float(rec.get("gpu_seconds") or 0.0)
            n += 1
        workers += n > 0
        # the worker's saved time used, which includes rounds that wrote no design; a shard from
        # before that file existed gets the sum of its designs' gpu_seconds
        time_file = shard.with_suffix(".time_used.json")
        saved = json.loads(time_file.read_text()) if time_file.exists() else {}
        worker_seconds[shard.stem.rsplit("-", 1)[1]] = float(saved.get("gpu_seconds", round(gpu_s, 2)))
        failed_cofold_s += float(saved.get("failed_cofold_seconds", 0.0))
    (out / "designs.jsonl").write_text("".join(l + "\n" for l in lines))
    gpu_hours = round(sum(worker_seconds.values()) / 3600, 3)
    (out / "run_manifest.json").write_text(json.dumps({
        "method": METHOD, "phase": phase, "run_id": run_id, "target_id": tid,
        "designs": len(lines), "workers": len(worker_seconds),
        "gpu_hours": gpu_hours, "worker_gpu_seconds": worker_seconds,
        # waited on cofold calls that failed; not part of gpu_hours
        "failed_cofold_hours": round(failed_cofold_s / 3600, 3)}, indent=2))
    (out / "MANIFEST.sha256").write_text(json.dumps({"designs.jsonl": _sha256(out / "designs.jsonl")}, indent=2))
    return {"designs": len(lines), "workers": len(shards), "workers_with_output": workers,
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
    tmp = Path("/tmp/rfd4-restore-check")
    s3.download_file(settings.S3_BUCKET, prefix + "designs.jsonl", str(tmp))
    ok = _sha256(tmp) == json.loads((out / "MANIFEST.sha256").read_text())["designs.jsonl"]
    return {"s3_prefix": f"s3://{settings.S3_BUCKET}/{prefix}", "verified": ok}


def merge_targets(mount: str, phase: str, run_id: str, targets: list[str]) -> dict:
    """Merge (and, with a bucket configured, upload) every target. Returns
    {verified, per_target: {tid: {designs, workers, gpu_hours, folder, verified, ...}}}."""
    per_target = {}
    for tid in targets:
        receipt = merge_target(mount, phase, run_id, tid)
        if settings.S3_BUCKET:
            receipt.update(upload_target(mount, phase, run_id, tid))
        per_target[tid] = receipt
    return {"phase": phase, "run_id": run_id, "per_target": per_target,
            "verified": all(r["verified"] for r in per_target.values())}


app = modal.App("rfd4-collect-results", tags=settings.run_tags(METHOD))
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
