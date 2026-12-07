"""Modal app for boltzgen design: weights download, input preparation and the design worker.

Runs BoltzGen 0.3.2 with its `nanobody-anything` protocol as shipped (design, inverse folding,
Boltz-2 refolding, analysis, filtering), with no binding site given. A worker runs `boltzgen run`
for 64 designs at a time (a task) until its GPU-time budget is spent.

Everything for one target lives under workers/<phase>/<run_id>/<target>/ on the runs volume:
inputs/ and one folder per task at w<kkk>/task-<iii>/.

  modal run scripts/02_design.py::setup_weights
  modal run scripts/02_design.py::prepare --run-id my-run --target ../common/targets/IL20.json
  modal run scripts/02_design.py::main --run-id my-run --target-id IL20 --worker-index 0 --budget-s 43200
"""
from __future__ import annotations

import json
import os
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
COMMON = HERE.parent.parent / "common"
sys.path[:0] = [str(HERE), str(COMMON)]

import modal  # noqa: E402

import inputs  # noqa: E402
import settings  # noqa: E402
import tasks  # noqa: E402

METHOD = "boltzgen"
BOLTZGEN_VERSION = "0.3.2"
BOLTZGEN_COMMIT = "31d9d9b9c72245b4ed6fe8742d6fbf4e1a3552a0"
MODEL_REV = "c1be29e1f82ffcc72264f64b993c43fb4e0d17f0"      # Hugging Face boltzgen/boltzgen-1
INFDATA_REV = "c3d36fd276e9caf098c75d4113c6d5eb320b1a4c"    # Hugging Face boltzgen/inference-data
TOOL_VERSION = f"boltzgen=={BOLTZGEN_VERSION}@{BOLTZGEN_COMMIT[:7]}"
# nvidia/cuda:12.8.0-devel-ubuntu24.04
BASE_IMAGE = "nvidia/cuda@sha256:9a8fffc32a955361aa66d754e7a0cda2513052eaf5aaf8f3ba69b80578d1c6a9"
WEIGHTS_DIR = "/models"
RUNS_DIR = "/runs"
TASK_DESIGNS = 64                             # designs per `boltzgen run`
OOM_MARKERS = ("out of memory", "cuda out of memory", "cublas_status_alloc_failed",
               "cudnn_status_alloc_failed", "cuda error: out of memory")

app = modal.App("boltzgen", tags=settings.run_tags(METHOD))

weights_vol = modal.Volume.from_name(settings.weights_volume(METHOD), create_if_missing=True, version=2)
runs_vol = modal.Volume.from_name(settings.runs_volume(METHOD), create_if_missing=True, version=2)

image = (
    modal.Image.from_registry(BASE_IMAGE, add_python="3.12")
    .apt_install("git", "build-essential")
    .run_commands("pip install --no-cache-dir uv")
    .run_commands(f"uv pip install --system boltzgen=={BOLTZGEN_VERSION} huggingface_hub gemmi")
    .env({"HF_HOME": WEIGHTS_DIR, "HF_HUB_OFFLINE": "0", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_python_source("inputs", "settings", "tasks")
)


@app.function(image=image, cpu=4, memory=16 * 1024, timeout=3 * 3600, volumes={WEIGHTS_DIR: weights_vol},
              env=settings.container_env())
def stage_weights() -> dict:
    """Download the model and inference data (no GPU) into the weights volume. BoltzGen's CLI asks
    Hugging Face for revision `main`, so `main` is what the volume's cache has to hold. A repo whose
    cached `main` is already the pinned commit is completed from that commit. Otherwise `main` is
    downloaded, and this raises if `main` is no longer the pinned commit."""
    from huggingface_hub import HfApi, snapshot_download
    from huggingface_hub.constants import HF_HUB_CACHE
    from huggingface_hub.file_download import repo_folder_name
    api = HfApi()
    out = {}
    for repo, kind, pin in (("boltzgen/boltzgen-1", "model", MODEL_REV),
                            ("boltzgen/inference-data", "dataset", INFDATA_REV)):
        ref = pathlib.Path(HF_HUB_CACHE) / repo_folder_name(repo_id=repo, repo_type=kind) / "refs" / "main"
        staged = ref.is_file() and ref.read_text().strip() == pin
        if not staged:
            main_sha = api.repo_info(repo_id=repo, repo_type=kind, revision="main").sha
            if main_sha != pin:
                raise RuntimeError(f"{repo}: Hugging Face `main` is now {main_sha}, not the pinned commit "
                                   f"{pin} the benchmark used; see the README's Setup section")
        p = snapshot_download(repo, repo_type=kind, revision=pin if staged else "main")
        n = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(p) for f in fs)
        out[repo] = {"path": p, "rev": pin, "gb": round(n / 1e9, 2)}
    weights_vol.commit()
    return out


@app.function(image=image, cpu=2, memory=4 * 1024, timeout=1800, volumes={RUNS_DIR: runs_vol},
              env=settings.container_env())
def prepare_inputs(run_root: str, target_id: str, target_structure: bytes, target_chains: list,
                   frameworks_csv: bytes, framework_structures: dict) -> dict:
    """No-GPU: write the target's BoltzGen inputs to <run_root>/inputs/ on the runs volume:
    targets/<target>.cif, scaffolds/<framework>.{yaml,cif}, scaffolds/_framework_pool.json (the pool's
    names and sequence patterns) and specs/<target>.yaml. target_structure is the target's mmCIF bytes;
    frameworks_csv is
    the pool CSV's bytes and framework_structures maps <name>.cif to its bytes. Raises if a framework
    has no structure, or if the target structure lacks `_entity_poly_seq` or a chain with label id A
    (BoltzGen matches the target chain by label id)."""
    import gemmi

    src = pathlib.Path("/tmp/frameworks")
    (src / "structures").mkdir(parents=True, exist_ok=True)
    csv_path = src / "vhh_frameworks.csv"
    csv_path.write_bytes(frameworks_csv)
    for name, data in framework_structures.items():
        (src / "structures" / name).write_bytes(data)

    runs_vol.reload()
    root = pathlib.Path(RUNS_DIR) / run_root / "inputs"
    fws = inputs.load_frameworks(csv_path)
    names = [fw["name"] for fw in fws]
    scaf_dir = root / "scaffolds"
    for fw in fws:
        inputs.write_framework_scaffold(fw, f"{scaf_dir}/{fw['name']}.cif", scaf_dir)
    staged = inputs.stage_framework_cifs(fws, src / "structures", scaf_dir)
    if staged != len(fws):
        raise RuntimeError(f"framework structures: {staged} of {len(fws)} found")

    crop = root / "targets" / f"{target_id}.cif"
    crop.parent.mkdir(parents=True, exist_ok=True)
    crop.write_bytes(target_structure)
    if "_entity_poly_seq.entity_id" not in crop.read_text(errors="ignore"):
        raise RuntimeError(f"{target_id}.cif has no _entity_poly_seq")
    labels = set(gemmi.cif.read(str(crop)).sole_block().find_loop("_atom_site.label_asym_id"))
    if "A" not in labels:
        raise RuntimeError(f"{target_id}.cif has no chain with label_asym_id 'A' (found {sorted(labels)})")

    spec = inputs.write_spec(target_id, target_chains, str(crop), str(scaf_dir), names, root / "specs")
    pool = {"framework_pool_sha256": inputs.sha256(csv_path), "frameworks": names,
            "patterns": {fw["name"]: inputs.framework_pattern(fw) for fw in fws}}
    (scaf_dir / "_framework_pool.json").write_text(json.dumps(pool, indent=1))
    runs_vol.commit()
    return {"spec": str(spec), **pool}


def _gpu_name() -> str:
    """The GPU in this container as nvidia-smi names it, or "unknown"."""
    import subprocess
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=30)
        out = (r.stdout or "").strip().splitlines()
        return out[0].strip() if r.returncode == 0 and out else "unknown"
    except Exception:
        return "unknown"


def _run_task(run_root: str, target: str, num_designs: int, worker: int, task_idx: int) -> dict:
    """One `boltzgen run` of num_designs into <run_root>/w<worker>/task-<task_idx>/ and return its
    record.
      - The folder already holds _shard_meta.json: the task is finished; return that record with
        skipped=True and run nothing.
      - The folder exists without it (a task cut short): the folder is removed and the task run again.
      - Exit code 0: write _shard_meta.json and commit the volume.
      - GPU out of memory: write _task_oom.json, commit and return the record with oom=True.
      - Any other failure: write _task_failed.json, commit and raise.
    gpu_seconds is the wall time of the whole call; model_load_seconds is the time from its start to
    the first design step (None if that step was never reached)."""
    import datetime
    import glob
    import resource
    import shutil
    import subprocess
    import threading
    import time

    spec = f"{RUNS_DIR}/{run_root}/inputs/specs/{target}.yaml"
    out = f"{RUNS_DIR}/{run_root}/w{worker:03d}/task-{task_idx:03d}"
    meta_path = f"{out}/{tasks.DONE}"
    if os.path.exists(meta_path):
        return {**json.load(open(meta_path)), "skipped": True}
    if os.path.isdir(out):
        shutil.rmtree(out)
    os.makedirs(out, exist_ok=True)
    env = dict(os.environ, HF_HUB_OFFLINE="1")
    # --diffusion_batch_size is left at BoltzGen's default, which is 1 below 100 designs
    argv = ["boltzgen", "run", spec, "--output", out, "--protocol", "nanobody-anything",
            "--num_designs", str(num_designs), "--devices", "1"]
    started = datetime.datetime.now(datetime.timezone.utc).isoformat()
    t0 = time.time()
    # stdout and stderr are merged and read on a thread; the first line holding DESIGN_MARK is the
    # first design step, which marks the end of the model load
    DESIGN_MARK = "Predicting DataLoader 0"
    out_lines, loaded = [], {"t": None}

    def _drain(pipe):
        for ln in pipe:
            out_lines.append(ln)
            if loaded["t"] is None and DESIGN_MARK in ln:
                loaded["t"] = time.time()

    proc = subprocess.Popen(argv, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    drain = threading.Thread(target=_drain, args=(proc.stdout,), daemon=True)
    drain.start()
    rc = proc.wait()
    drain.join(timeout=5)
    dt = round(time.time() - t0, 1)
    combined = "".join(out_lines)
    if combined:
        print(combined[-4000:], flush=True)
    model_load_seconds = round(loaded["t"] - t0, 1) if loaded["t"] else None
    design_start_utc = (datetime.datetime.fromtimestamp(loaded["t"], datetime.timezone.utc).isoformat()
                        if loaded["t"] else None)
    oom = rc != 0 and any(s in combined.lower() for s in OOM_MARKERS)
    peak_host_rss_gib = round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / (1024 ** 2), 2)
    # designs made = inverse-folded structures: <target>_<i>.cif, or <target>.cif for a single design
    n = (len(glob.glob(f"{out}/{tasks.IFOLD_DIR}/{target}_*.cif"))
         + len(glob.glob(f"{out}/{tasks.IFOLD_DIR}/{target}.cif")))
    meta = {"target": target, "worker": worker, "task_idx": task_idx, "run_root": run_root,
            "rc": rc, "oom": oom, "gpu_type": _gpu_name(), "gpu_requested": "H100!",
            "gpu_seconds": dt, "model_load_seconds": model_load_seconds, "design_start_utc": design_start_utc,
            "designs": n, "peak_host_rss_gib": peak_host_rss_gib,
            "num_designs_requested": num_designs,
            "started_utc": started, "ended_utc": datetime.datetime.now(datetime.timezone.utc).isoformat()}
    if rc == 0:
        with open(meta_path, "w") as fh:
            json.dump(meta, fh, indent=1)
        runs_vol.commit()
        return {**meta, "out": out, "skipped": False}
    if oom:
        meta["stderr_tail"] = combined[-2000:]
        with open(f"{out}/_task_oom.json", "w") as fh:
            json.dump(meta, fh, indent=1)
        runs_vol.commit()
        return {**meta, "out": out, "skipped": False}
    with open(f"{out}/_task_failed.json", "w") as fh:
        json.dump(meta, fh, indent=1)
    runs_vol.commit()
    raise RuntimeError(f"boltzgen task failed rc={rc} target={target} w{worker} task-{task_idx}")


@app.function(image=image, gpu="H100!", cpu=2, memory=16 * 1024, timeout=24 * 60 * 60,
              volumes={WEIGHTS_DIR: weights_vol, RUNS_DIR: runs_vol},
              retries=modal.Retries(max_retries=3, initial_delay=30.0), env=settings.container_env())
def worker(run_root: str, target: str, worker_index: int, budget_seconds: float,
           k: int = TASK_DESIGNS) -> dict:
    """Run tasks of k designs until this worker has used budget_seconds, then stop.

    Time used is read from the finished tasks on the volume: the sum of their gpu_seconds minus task
    0's model load. A task is started while time used is below the budget, so the last task runs past
    it by up to its own length. A restarted worker continues from the same count and skips finished
    tasks. A task that runs out of GPU memory ends the worker."""
    import glob

    runs_vol.reload()
    wdir = f"{RUNS_DIR}/{run_root}/w{worker_index:03d}"

    def _committed():
        """(seconds used, next task index) from this worker's finished tasks."""
        spent, init_load, maxidx = 0.0, 0.0, -1
        for mp in glob.glob(f"{wdir}/task-*/{tasks.DONE}"):
            try:
                m = json.load(open(mp)); spent += float(m.get("gpu_seconds") or 0.0)
                ti = int(m.get("task_idx", -1)); maxidx = max(maxidx, ti)
                if ti == 0 and m.get("model_load_seconds"):
                    init_load = float(m["model_load_seconds"])
            except Exception:
                pass
        return max(spent - init_load, 0.0), maxidx + 1

    produced, ran, oomed = 0, 0, False
    spent, task_idx = _committed()
    while spent < budget_seconds:
        meta = _run_task(run_root, target, k, worker_index, task_idx)
        task_idx += 1
        spent, _ = _committed()
        if meta.get("oom"):
            oomed = True
            break
        produced += int(meta.get("designs", 0))
        if not meta.get("skipped"):
            ran += 1
    return {"target": target, "worker": worker_index, "tasks_total": task_idx, "tasks_ran_this_call": ran,
            "designs": produced, "oomed": oomed,
            "spent_seconds": round(spent, 1), "budget_seconds": round(budget_seconds, 1), "k": k}


def _frameworks(frameworks_csv: str, structures_dir: str):
    """(pool CSV bytes, {<name>.cif: bytes}) for the given paths, defaulting to common/frameworks."""
    csv_path = pathlib.Path(frameworks_csv) if frameworks_csv else COMMON / "frameworks" / "vhh_frameworks.csv"
    cif_dir = pathlib.Path(structures_dir) if structures_dir else COMMON / "frameworks" / "structures"
    return csv_path.read_bytes(), {f"{fw['name']}.cif": (cif_dir / f"{fw['name']}.cif").read_bytes()
                                   for fw in inputs.load_frameworks(csv_path)}


@app.local_entrypoint()
def setup_weights():
    """Fill the weights volume. Run once before the first launch; 01_launch.py also calls it per target."""
    print(json.dumps(stage_weights.remote(), indent=1))


@app.local_entrypoint()
def prepare(run_id: str, target: str, phase: str = "benchmark", frameworks_csv: str = "",
            structures_dir: str = ""):
    """Per-target step before any worker starts: write the BoltzGen inputs of one target (the path of
    its record) to the runs volume. frameworks_csv and structures_dir default to common/frameworks."""
    record = settings.load_target(target)
    target_id, chains = record["target_id"], list(record["target_chains"])
    csv_bytes, structures = _frameworks(frameworks_csv, structures_dir)
    made = prepare_inputs.remote(f"workers/{phase}/{run_id}/{target_id}", target_id,
                                 record["files"]["structure"].read_bytes(), chains, csv_bytes, structures)
    print(f"{target_id}: spec {made['spec']} with {len(made['frameworks'])} frameworks")


@app.local_entrypoint()
def main(run_id: str, target_id: str, worker_index: int = 0, budget_s: float = 43200.0,
         phase: str = "benchmark"):
    """Run worker number worker_index for one target id after `prepare`. The
    worker's finished tasks count against budget_s, so a relaunched worker runs only what is left."""
    stats = worker.remote(f"workers/{phase}/{run_id}/{target_id}", target_id, worker_index, budget_s)
    print(json.dumps(stats, indent=2))
    if stats["oomed"]:
        raise SystemExit(f"worker {target_id}-w{worker_index} stopped: GPU out of memory")
