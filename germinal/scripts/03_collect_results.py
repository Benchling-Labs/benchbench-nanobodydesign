"""Collect germinal results: one record per design from every worker of a target.

Runs in a Modal CPU container against the runs volume, after the workers finish:
  modal run scripts/03_collect_results.py::collect --run-id <id> --targets PDL1,IL6,...

Per target it writes, on the runs volume:
  results/<phase>/<run_id>/<target>/designs.jsonl     one record per design
  results/<phase>/<run_id>/<target>/run_manifest.json counts and GPU time used, per worker and in total
  results/<phase>/<run_id>/<target>/MANIFEST.sha256   sha256 of designs.jsonl
Fetch them with `modal volume get <runs volume> results/<phase>/<run_id> .`

A record is written for every row of the three designs.csv tables Germinal keeps in each worker's
folder, and `germinal_table` names the table a record came from:
  redesign_candidates  an AbMPNN-redesigned sequence that failed Germinal's final filters
  accepted             an AbMPNN-redesigned sequence that passed them
  trajectories         a hallucinated sequence that failed the first cofold filter (not redesigned)
`backbone_cif` is the path of the design's structure on the runs volume (a PDB file); structures are
not copied. Choosing a panel is 04_build_panel.py's job.

When config.yaml sets s3.bucket, the folder is also uploaded to
s3://<bucket>/<prefix>/germinal/<phase>/<run_id>/<target>/ and checked. Nothing is deleted.
"""
from __future__ import annotations

import csv
import datetime
import hashlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent.parent / "common")]

import modal  # noqa: E402

import budget_clock  # noqa: E402
import settings  # noqa: E402

METHOD = "germinal"
TOOL_VERSION = "germinal@1e1c1a5"
MOUNT_RUNS = "/vol/runs"
# columns of designs.csv copied into each record's method_confidence, as numbers
CONF_COLS = ["external_iptm", "external_ptm", "external_plddt", "external_pae",
             "external_i_pae", "external_i_plddt", "pdockq2", "ipsae", "abmpnn_score"]
SEED_RE = re.compile(r"_s(\d+)")     # design names are <target>_nb_s<seed>[_abmpnn_<j>]
# Germinal's tables, and the letter each puts before a design's number in its design_id
TABLES = {"redesign_candidates": "r", "accepted": "a", "trajectories": "t"}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _float(v) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def worker_records(worker_dir: Path, mount: Path, tid: str, now: str) -> tuple[list[dict], float]:
    """(records, seconds used) for one worker folder w<k>: every row of its three tables. A design's
    number is its row number within its table, so it stays the same when rows are added later. The design's structure is the first that exists of <name>_relaxed.pdb,
    <name>_protenix.pdb and <name>.pdb. gpu_seconds is the worker's time used divided evenly over its
    designs."""
    k = int(worker_dir.name[1:])
    out = worker_dir / tid
    used = max(budget_clock.saved_seconds(str(out)), default=0.0)
    rows = []
    for table in TABLES:
        csv_path = out / table / "designs.csv"
        if csv_path.exists():
            with open(csv_path, newline="") as fh:
                rows += [(table, n, r) for n, r in enumerate(csv.DictReader(fh)) if r.get("trajectory_sequence")]
    records = []
    for table, n, row in rows:
        name = row.get("design_name") or ""
        seed = SEED_RE.search(name)
        struct_dir = out / table / "structures"
        struct = next((struct_dir / f"{name}{sfx}.pdb" for sfx in ("_relaxed", "_protenix", "")
                       if (struct_dir / f"{name}{sfx}.pdb").exists()), None)
        conf = {c: _float(row.get(c)) for c in CONF_COLS if _float(row.get(c)) is not None}
        records.append({
            "method": METHOD, "target_id": tid, "design_id": f"{tid}-{METHOD}-w{k}-{TABLES[table]}{n:06d}",
            "vhh_sequence": row["trajectory_sequence"], "binder_chain": "B",
            "framework": row.get("framework") or None,
            "seed": int(seed.group(1)) if seed else None,
            "germinal_table": table,
            "method_confidence": conf or None,
            "backbone_cif": str(struct.relative_to(mount)) if struct else None,
            "gpu_seconds": round(used / len(rows), 2),
            "cumulative_gpu_seconds": _float(row.get("cumulative_gpu_seconds")),
            "tool_version": TOOL_VERSION, "created_utc": now,
        })
    return records, used


def merge_target(mount: str, phase: str, run_id: str, tid: str) -> dict:
    """Write one target's designs.jsonl from its worker folders
    (workers/<phase>/<run_id>/<tid>/w<k>/, in worker order) and return a receipt."""
    target_dir = Path(mount) / "workers" / phase / run_id / tid
    out = Path(mount) / "results" / phase / run_id / tid
    out.mkdir(parents=True, exist_ok=True)
    now = datetime.datetime.now(datetime.timezone.utc).isoformat()
    workers = sorted((p for p in target_dir.glob("w*") if p.name[1:].isdigit()), key=lambda p: int(p.name[1:]))
    records, worker_seconds, with_output = [], {}, 0
    for worker_dir in workers:
        recs, used = worker_records(worker_dir, Path(mount), tid, now)
        records += recs
        worker_seconds[worker_dir.name] = round(used, 1)  # the worker's clock, with or without designs
        with_output += bool(recs)
    (out / "designs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    gpu_hours = round(sum(worker_seconds.values()) / 3600, 3)
    (out / "run_manifest.json").write_text(json.dumps({
        "method": METHOD, "phase": phase, "run_id": run_id, "target_id": tid,
        "designs": len(records), "workers": len(worker_seconds),
        "gpu_hours": gpu_hours, "worker_gpu_seconds": worker_seconds}, indent=2))
    (out / "MANIFEST.sha256").write_text(json.dumps({"designs.jsonl": _sha256(out / "designs.jsonl")}, indent=2))
    return {"designs": len(records), "workers": len(workers), "workers_with_output": with_output,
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
    tmp = Path("/tmp/germinal-restore-check")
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


app = modal.App("germinal-collect-results", tags=settings.run_tags(METHOD))
runs_vol = modal.Volume.from_name(settings.runs_volume(METHOD), version=2, create_if_missing=True)
image = modal.Image.debian_slim(python_version="3.12").pip_install("boto3").add_local_python_source("settings", "budget_clock")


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
