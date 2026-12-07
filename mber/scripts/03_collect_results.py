"""Collect mber results: one record per design from every worker of a target.

Runs in a Modal CPU container against the runs volume, after the workers finish:
  modal run scripts/03_collect_results.py::collect --run-id <id> --targets PDL1,IL6,...

Per target it writes, on the runs volume:
  results/<phase>/<run_id>/<target>/designs.jsonl     one record per design
  results/<phase>/<run_id>/<target>/run_manifest.json counts and GPU time used, per worker and in total
  results/<phase>/<run_id>/<target>/MANIFEST.sha256   sha256 of designs.jsonl
Fetch them with `modal volume get <runs volume> results/<phase>/<run_id> .`

The records are the lines of each worker's designs.jsonl, in worker order: every design mBER scored,
whether or not it passed mBER's accept gate (`passed_gate`). `backbone_cif` is rewritten as the path
of the design's structure on the runs volume (a PDB file; structures are not copied), and
`cumulative_gpu_seconds` is added. Choosing a panel is 04_build_panel.py's job.

When config.yaml sets s3.bucket, the folder is also uploaded to
s3://<bucket>/<prefix>/mber/<phase>/<run_id>/<target>/ and checked. Nothing is deleted.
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
import worker  # noqa: E402

METHOD = "mber"
MOUNT_RUNS = "/vol/runs"
DESIGN_MOUNT = "/results"        # where 02_design.py mounts the runs volume; structure paths start with it


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def worker_records(worker_dir: Path) -> list[dict]:
    """The records of one worker folder w<k>, in the order they were written. cumulative_gpu_seconds
    is the sum of gpu_seconds over the worker's records up to and including this one."""
    path = worker_dir / "designs.jsonl"
    if not path.exists():
        return []
    records, total = [], 0.0
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:         # a partial line from a write that was cut short
            print(f"WARNING: skipped an undecodable line in {path}", flush=True)
            continue
        struct = rec.get("backbone_cif")
        if struct:
            rec["backbone_cif"] = struct.removeprefix(DESIGN_MOUNT + "/")
        total += float(rec.get("gpu_seconds") or 0.0)
        rec["cumulative_gpu_seconds"] = round(total, 2)
        records.append(rec)
    return records


def worker_seconds_used(worker_dir: Path, records: list[dict]) -> float:
    """Design + evaluation seconds a worker used: `harvested_seconds` in its clock, which counts
    every finished trajectory, including one that produced no scored design. A worker folder with no
    readable clock gets the sum of its records' gpu_seconds."""
    clock = worker._read_clock(str(worker_dir))
    if clock:
        return clock["harvested_seconds"]
    return sum(float(r.get("gpu_seconds") or 0.0) for r in records)


def merge_target(mount: str, phase: str, run_id: str, tid: str) -> dict:
    """Write one target's designs.jsonl from its worker folders
    (workers/<phase>/<run_id>/<tid>/w<k>/, in worker order) and return a receipt."""
    target_dir = Path(mount) / "workers" / phase / run_id / tid
    out = Path(mount) / "results" / phase / run_id / tid
    out.mkdir(parents=True, exist_ok=True)
    workers = sorted((p for p in target_dir.glob("w*") if p.name[1:].isdigit()), key=lambda p: int(p.name[1:]))
    records, worker_seconds, with_output = [], {}, 0
    for worker_dir in workers:
        recs = worker_records(worker_dir)
        records += recs
        worker_seconds[worker_dir.name] = worker_seconds_used(worker_dir, recs)
        with_output += bool(recs)
    (out / "designs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    gpu_hours = round(sum(worker_seconds.values()) / 3600, 3)
    (out / "run_manifest.json").write_text(json.dumps({
        "method": METHOD, "phase": phase, "run_id": run_id, "target_id": tid,
        "designs": len(records), "workers": len(worker_seconds),
        "gpu_hours": gpu_hours, "worker_gpu_seconds": worker_seconds}, indent=2))
    (out / "MANIFEST.sha256").write_text(json.dumps({"designs.jsonl": _sha256(out / "designs.jsonl")}, indent=2))
    return {"designs": len(records), "passed_gate": sum(bool(r.get("passed_gate")) for r in records),
            "workers": len(workers), "workers_with_output": with_output,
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
    tmp = Path("/tmp/mber-restore-check")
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


app = modal.App("mber-collect-results", tags=settings.run_tags(METHOD))
runs_vol = modal.Volume.from_name(settings.runs_volume(METHOD), version=2, create_if_missing=True)
image = modal.Image.debian_slim(python_version="3.12").pip_install("boto3").add_local_python_source("settings", "worker")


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
