"""Collect bindcraft2 results: merge each target's worker output into one results folder.

Runs in a Modal CPU container against the runs volume, after the GPU workers finish:
  modal run scripts/03_collect_results.py::collect --run-id <id> --targets PDL1,IL6,... [--frameworks-csv PATH]

Per target it writes, on the runs volume:
  results/<phase>/<run_id>/<target>/designs.jsonl       one record per design
  results/<phase>/<run_id>/<target>/run_manifest.json   counts, GPU time used per worker and in total, and how
                                                        many of BindCraft2's design processes crashed
  results/<phase>/<run_id>/<target>/MANIFEST.sha256     sha256 of the two files above
Fetch them with `modal volume get <runs volume> results/<phase>/<run_id> .`

designs.jsonl holds every refolded candidate, one record per row of each worker's 2_Refolded table.
BindCraft2 refolds several sequences per backbone and copies the best one that passes its filters to
3_Ranked; that design is written once, from its 3_Ranked row, with `natively_accepted` true and
`backbone_cif`, the path of its structure on the runs volume (structures are not copied). Every other candidate has `natively_accepted` false, and `passed_filters` says whether it
passed BindCraft2's filters. Choosing a panel from these is 04_build_panel.py's job.

When config.yaml sets s3.bucket, the same folder is uploaded to
s3://<bucket>/<prefix>/bindcraft2/<phase>/<run_id>/<target>/ and checked. Nothing is deleted.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
COMMON = HERE.parent.parent / "common"
sys.path[:0] = [str(HERE), str(COMMON)]

import modal  # noqa: E402

import frameworks as FW  # noqa: E402
import settings  # noqa: E402

# BindCraft2's tables can hold a field larger than Python's default 128 KB csv limit
csv.field_size_limit(min(sys.maxsize, 2**31 - 1))

METHOD = "bindcraft2"
TOOL_VERSION = "bindcraft2==v1.0.4@d502f19"
MOUNT_RUNS = "/vol/runs"
RANKED_CSV = "3_Ranked/!_Ranked.csv"        # the best passing candidate of each backbone
REFOLD_CSV = "2_Refolded/!_Refolded.csv"    # every refolded candidate
# BindCraft2 confidence columns -> method_confidence keys
CONF_COLS = {"i_pTM": "iptm", "pLDDT": "plddt", "pTM": "ptm", "i_pAE": "ipae", "i_pDAE": "ipdae",
             "Unbound_Binder_pLDDT": "unbound_binder_plddt", "Target_pLDDT": "target_plddt"}


# ---------- BindCraft2 tables -> designs.jsonl records ----------

def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def structure_for(table_dir: Path, design: str) -> Path | None:
    """The design's structure file in table_dir, if any: <design>.cif or .pdb, else a file whose name
    contains the design id not followed by a digit (so seq1 does not match seq12)."""
    for ext in (".cif", ".pdb"):
        if design and (table_dir / f"{design}{ext}").exists():
            return table_dir / f"{design}{ext}"
        hits = sorted(table_dir.glob(f"*{design}*{ext}")) if design else []
        hits = [h for h in hits if not h.name.split(design, 1)[1][:1].isdigit()]
        if hits:
            return hits[0]
    return None


def framework_retained(design_seq: str, fw) -> float | None:
    """Fraction of framework (non-CDR) positions where the design kept the framework's residue. CDR
    lengths are native, so design and framework align position by position; expected 1.0."""
    if len(design_seq) != len(fw.vhh_seq):
        return None
    cdr = {i for start, length in fw.cdr_ranges for i in range(start, start + length)}     # 1-indexed
    positions = [i for i in range(1, len(fw.vhh_seq) + 1) if i not in cdr]
    if not positions:
        return None
    return round(sum(design_seq[i - 1] == fw.vhh_seq[i - 1] for i in positions) / len(positions), 4)


def worker_rows(worker_dir: Path, target: str, table: str, frameworks_by_name: dict, now: str) -> list[dict]:
    """Records for one worker from one of its tables (RANKED_CSV or REFOLD_CSV). `_structure` is the
    record's structure file on the volume, or None."""
    csv_path = worker_dir / table
    if not csv_path.exists():
        return []
    ranked = table == RANKED_CSV
    shard = f"shard{int(worker_dir.name.rsplit('-w', 1)[1]):02d}"
    # each design's framework is recorded on its trajectory row; join on the shared `hash`
    traj_csv = worker_dir / "1_Trajectories" / "!_Trajectories.csv"
    traj_framework = {}
    if traj_csv.exists():
        with open(traj_csv, newline="") as fh:
            traj_framework = {r["hash"]: r["framework"] for r in csv.DictReader(fh)
                              if r.get("hash") and r.get("framework")}
    rows = []
    with open(csv_path, newline="") as fh:
        for r in csv.DictReader(fh):
            seq = (r.get("Binder_Sequence") or "").strip()
            if not seq:
                continue
            design = (r.get("design") or r.get("hash") or "").strip()
            backbone = (r.get("trajectory") or "").strip() or design.split("_candidate")[0]
            conf = {k2: num(r.get(k1)) for k1, k2 in CONF_COLS.items() if r.get(k1) not in (None, "")}
            conf["outcome"] = r.get("outcome")
            fw_name = traj_framework.get((r.get("hash") or "").strip())
            fw = frameworks_by_name.get(fw_name)
            rows.append({
                "method": METHOD,
                "target_id": target,
                "design_id": f"{target}-{shard}-{design}-{METHOD}",
                "vhh_sequence": seq,
                "binder_chain": "B",
                "framework": fw_name,
                "scaffold_sequence_retained": framework_retained(seq, fw) if fw else None,
                "backbone_id": f"{shard}/{backbone}" if backbone else None,   # one hallucinated backbone yields several sequences
                "seed": None,                                                # set by merge_target
                "method_confidence": conf,
                "backbone_cif": None,                                        # set by merge_target
                "natively_accepted": ranked,                                 # in BindCraft2's 3_Ranked table
                "passed_filters": ranked or not (r.get("failed_filters") or "").strip(),
                "gpu_seconds": None,                                         # set by merge_target
                "tool_version": TOOL_VERSION,
                "worker": worker_dir.name,
                "created_utc": now,
                "_structure": structure_for(csv_path.parent, design) if ranked else None,
                "_key": ((r.get("hash") or "").strip(), seq),                # same for a ranked design and its candidate row
            })
    return rows


def _read_json(path: Path) -> dict:
    """The JSON object in a file; {} if the file is absent or cannot be read."""
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def worker_design_seconds(worker_dir: Path) -> float | None:
    """Design seconds a worker used: the larger of .worker_meta.json's design_wall_s (written when an
    attempt ends) and the two clock files' accumulated_productive_s (written while it runs). None when
    no file has a value."""
    seconds = [_read_json(worker_dir / name).get(key)
               for name, key in ((".worker_meta.json", "design_wall_s"),
                                 (".timebox_clock.json", "accumulated_productive_s"),
                                 (".timebox_clock.1.json", "accumulated_productive_s"))]
    seconds = [float(s) for s in seconds if isinstance(s, (int, float))]
    return max(seconds) if seconds else None


# ---------- merge and upload ----------

def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def merge_target(mount: str, phase: str, run_id: str, tid: str, frameworks_by_name: dict) -> dict:
    """Write one target's results folder from its worker folders
    (workers/<phase>/<run_id>/<tid>-w<k>/) and return a receipt.

    The 3_Ranked designs come first, then the other refolded candidates. Each ranked record's
    `backbone_cif` is the path of its structure, relative to the volume."""
    out = Path(mount) / "results" / phase / run_id / tid
    out.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc).isoformat()
    accepted, rejected, n_refolded, worker_seconds, no_output = [], [], 0, {}, []
    processes = {"design_processes": 0, "design_processes_crashed": 0, "design_processes_oom": 0}
    worker_dirs = [d for d in (Path(mount) / "workers" / phase / run_id).glob(f"{tid}-w*") if d.is_dir()]
    for wd in sorted(worker_dirs, key=lambda d: int(d.name.rsplit("-w", 1)[1])):      # numeric worker order
        ranked = worker_rows(wd, tid, RANKED_CSV, frameworks_by_name, now)
        refolded = worker_rows(wd, tid, REFOLD_CSV, frameworks_by_name, now)
        n_refolded += len(refolded)
        accepted += ranked
        ranked_keys = {r["_key"] for r in ranked}
        rejected += [r for r in refolded if r["_key"] not in ranked_keys]   # a ranked design's own row is not repeated
        if not any((wd / t).exists() for t in (RANKED_CSV, REFOLD_CSV, "1_Trajectories/!_Trajectories.csv")):
            no_output.append(wd.name)                                       # a worker folder with no output
        # the worker's design time, split evenly over its refolded candidates. BindCraft2 runs several
        # design processes on the one GPU, so its own per-process timings do not add up to GPU time.
        worker_s = worker_design_seconds(wd)
        worker_seconds[wd.name] = worker_s or 0.0
        meta = _read_json(wd / ".worker_meta.json")
        seed = meta.get("seed")                                                 # the worker's campaign seed
        # BindCraft2's own design processes in this worker's last attempt, and how many of them died
        for key in processes:
            processes[key] += int(meta.get(key.replace("design_", "bc2_")) or 0)
        for rec in accepted + rejected:
            if rec["worker"] == wd.name:
                rec["seed"] = seed
                if worker_s and refolded:
                    rec["gpu_seconds"] = round(worker_s / len(refolded), 3)
    kept = 0
    for rec in accepted + rejected:
        src = rec.pop("_structure")
        del rec["_key"]
        if src is not None:
            rec["backbone_cif"] = str(src.relative_to(mount))
            kept += 1
    (out / "designs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in accepted + rejected))
    gpu_hours = round(sum(worker_seconds.values()) / 3600, 3)
    (out / "run_manifest.json").write_text(json.dumps({
        "method": METHOD, "phase": phase, "run_id": run_id, "target_id": tid,
        "designs": len(accepted) + len(rejected), "workers": len(worker_seconds),
        "gpu_hours": gpu_hours, "worker_gpu_seconds": worker_seconds, **processes}, indent=2))
    manifest = {name: _sha256(out / name) for name in ("designs.jsonl", "run_manifest.json")}
    (out / "MANIFEST.sha256").write_text(json.dumps(manifest, indent=2, sort_keys=True))
    return {"designs": len(accepted) + len(rejected), "natively_accepted": len(accepted),
            "refolded_candidates": n_refolded, "kept_cifs": kept, "workers": len(worker_seconds),
            "workers_without_output": no_output, **processes,
            "gpu_hours": gpu_hours,
            "folder": str(out.relative_to(mount)), "verified": True}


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
    tmp = Path("/tmp/bindcraft2-restore-check")
    for rel in list(manifest)[:: max(1, len(manifest) // 5)]:
        s3.download_file(settings.S3_BUCKET, prefix + rel, str(tmp))
        restore_ok = restore_ok and _sha256(tmp) == manifest[rel]
    return {"s3_prefix": f"s3://{settings.S3_BUCKET}/{prefix}", "count_ok": count_ok,
            "restore_ok": restore_ok, "verified": count_ok and restore_ok}


def merge_targets(mount: str, phase: str, run_id: str, targets: list[str], frameworks_csv: bytes) -> dict:
    """Merge (and, with a bucket configured, upload) every target. Returns
    {verified, per_target: {tid: {designs, natively_accepted, gpu_hours, folder, verified, ...}}}."""
    csv_path = Path("/tmp/vhh_frameworks.csv")
    csv_path.write_bytes(frameworks_csv)
    frameworks_by_name = {fw.name: fw for fw in FW.load_framework_pool(str(csv_path))}
    per_target = {}
    for tid in targets:
        receipt = merge_target(mount, phase, run_id, tid, frameworks_by_name)
        if settings.S3_BUCKET:
            receipt.update(upload_target(mount, phase, run_id, tid))
        per_target[tid] = receipt
    return {"phase": phase, "run_id": run_id, "per_target": per_target,
            "verified": all(r["verified"] for r in per_target.values())}


# ---------- Modal app ----------

app = modal.App("bindcraft2-collect-results", tags=settings.run_tags(METHOD))
runs_vol = modal.Volume.from_name(settings.runs_volume(METHOD), version=2, create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.12").pip_install("boto3")
         .add_local_python_source("frameworks", "settings"))


@app.function(image=image, timeout=2 * 60 * 60, cpu=4.0, memory=16384, volumes={MOUNT_RUNS: runs_vol},
              secrets=settings.aws_secrets(), env=settings.container_env())
def collect_fn(phase: str, run_id: str, targets: list[str], frameworks_csv: bytes) -> dict:
    receipt = merge_targets(MOUNT_RUNS, phase, run_id, targets, frameworks_csv)
    runs_vol.commit()
    return receipt


@app.local_entrypoint()
def collect(phase: str = "benchmark", run_id: str = "", targets: str = "", frameworks_csv: str = ""):
    """frameworks_csv defaults to the shared pool in common/frameworks; pass the one the run used."""
    tids = [t.strip() for t in targets.split(",") if t.strip()]
    if not run_id or not tids:
        raise SystemExit("usage: --run-id <id> --targets T1,T2,... [--phase benchmark] [--frameworks-csv PATH]")
    csv_path = Path(frameworks_csv) if frameworks_csv else COMMON / "frameworks" / "vhh_frameworks.csv"
    receipt = collect_fn.remote(phase, run_id, tids, csv_path.read_bytes())
    print(json.dumps(receipt, indent=2))
    print("RECEIPT " + json.dumps(receipt))                        # one-line sentinel the launcher parses
