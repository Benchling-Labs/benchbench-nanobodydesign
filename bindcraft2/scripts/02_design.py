"""Modal app for bindcraft2 design: weights download and the GPU worker.

Runs BindCraft2 v1.0.4 (the patched checkout in ../BindCraft2, see ../README.md) in VHH mode with no
hotspots. Each trajectory draws one framework uniformly from the shared pool, with native CDR lengths.
A worker runs `bindcraft design` on one target until its budget of design time is spent, writing
BindCraft2's own output tree to its folder on the runs volume:
workers/<phase>/<run_id>/<target>-w<k>/.

  modal run scripts/02_design.py::setup_weights
  modal run scripts/02_design.py::main --run-id my-run --target ../common/targets/IL20.json --worker-index 0 --budget-s 43200

The BindCraft2 commit is pinned in ../setup.sh.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
COMMON = HERE.parent.parent / "common"
sys.path[:0] = [str(HERE), str(COMMON)]

import modal  # noqa: E402

import settings  # noqa: E402

METHOD = "bindcraft2"
BC2_SRC = "/opt/bindcraft-src"
# nvidia/cuda:12.8.0-devel-ubuntu24.04, pinned by digest
BASE_IMAGE = "nvidia/cuda@sha256:9a8fffc32a955361aa66d754e7a0cda2513052eaf5aaf8f3ba69b80578d1c6a9"
SEED = 20261102             # campaign seed of worker 0; worker k uses SEED + k
N_FINAL = 100000            # number_of_final_designs, set high so the time budget is what stops a worker

image = (
    modal.Image.from_registry(BASE_IMAGE, add_python="3.12")
    .apt_install("git", "wget", "curl", "build-essential")
    # editable install, so bindcraft finds settings/ and scaffolds/ next to its package
    .add_local_dir(str(HERE.parent / "BindCraft2"), BC2_SRC, copy=True)
    .run_commands(
        "python -m pip install --upgrade pip",
        f"pip install -e '{BC2_SRC}[cuda13]'",
        "bindcraft --help > /dev/null && echo bindcraft-cli-ok",
    )
    # JAX_COMPILATION_CACHE_DIR is unset: BindCraft2 keeps its compile cache in the worker's own folder
    # (compile_cache/), and the patch gives each of its design processes a separate sub-folder.
    .env({"BINDCRAFT_WEIGHTS": "/weights", "XLA_FLAGS": "--xla_gpu_enable_command_buffer="})
    .add_local_python_source("frameworks", "settings")
)

app = modal.App("bindcraft2", image=image, tags=settings.run_tags(METHOD))

weights_vol = modal.Volume.from_name(settings.weights_volume(METHOD), create_if_missing=True, version=2)
runs_vol = modal.Volume.from_name(settings.runs_volume(METHOD), create_if_missing=True, version=2)


def framework_pool_records(csv_path: str, structures_dir: str) -> list:
    """The shared framework pool as BindCraft2 campaign records: for each framework its folded structure,
    the native-length CDR design mask on that structure's chain, and its length. The patched BindCraft2
    draws one record uniformly per trajectory."""
    import frameworks as FW
    from bindcraft.protein import structure_chain_names
    records = []
    for fw in FW.load_framework_pool(csv_path, structures_dir):
        if not os.path.exists(fw.cif_path):
            raise FileNotFoundError(f"framework structure missing: {fw.cif_path}")
        chains = structure_chain_names(fw.cif_path)
        if len(chains) != 1:
            raise ValueError(f"{fw.name}: folded framework must be single-chain, got {chains}")
        records.append({"name": fw.name, "scaffold": fw.cif_path,
                        "edits": FW.mutate_positions(fw, chains[0]), "binder_length": len(fw.vhh_seq)})
    return records


def target_structure_path(target_id: str) -> str:
    """Where a worker writes the target's structure in its container."""
    return f"/inputs/targets/structures/{target_id}.cif"


def build_campaign(target_id: str, project_folder: str, seed: int, frameworks_dir: str) -> dict:
    """The BindCraft2 campaign (its run config) for one worker on one target: VHH modality, no hotspots,
    BindCraft2's own acceptance filters unchanged, framework drawn per trajectory from the pool in
    frameworks_dir (vhh_frameworks.csv and structures/<name>.cif)."""
    return {
        "modality": "VHH",
        "campaign_name": target_id,
        # binder_scaffold and mutate_positions are required fields but are overridden per trajectory by
        # framework_pool. binder_chain is left unset: BindCraft2 names the binder chain itself.
        "binder_scaffold": f"{BC2_SRC}/scaffolds/VHH.cif",
        "mutate_positions": ("B26!,B27-33,B34!,B35*,B37*,B45*,B47*,B50*,B51!,B52-57(5-7),"
                             "B58!,B59,B95-96!,B97-99*,B100-114(3-25),B115,B116"),
        "framework_pool": framework_pool_records(f"{frameworks_dir}/vhh_frameworks.csv",
                                                 f"{frameworks_dir}/structures"),
        "targets": [{"name": target_id, "target_path": target_structure_path(target_id),
                     "chains": "A"}],
        "number_of_final_designs": N_FINAL,
        "campaign_seed": seed,
        "project_folder": project_folder,
        # BindCraft2's lean-output mode: no failed refolds, trajectory structures, animations or plots.
        # It keeps the accepted structures (3_Ranked) and every score table.
        "sparse_output": True,
    }


@app.function(cpu=4, memory=16 * 1024, timeout=3 * 3600, volumes={"/weights": weights_vol},
              env=settings.container_env())
def stage_weights() -> str:
    """Download the AlphaFold2 parameters into the weights volume with `bindcraft fetch-weights`
    (about 5.3 GB). Skipped when an earlier call finished."""
    import subprocess
    marker = "/weights/.fetch_complete"
    if os.path.exists(marker):
        return "weights already present"
    r = subprocess.run(["bindcraft", "fetch-weights"], capture_output=True, text=True, cwd=BC2_SRC)
    if r.returncode != 0:
        raise RuntimeError(f"bindcraft fetch-weights failed:\n{(r.stdout + r.stderr)[-3000:]}")
    open(marker, "w").write("ok\n")
    weights_vol.commit()
    return (r.stdout + "\n" + r.stderr)[-3000:]


CLOCK_NAMES = (".timebox_clock.json", ".timebox_clock.1.json")
CLOCK_WRITE_SECONDS = 60      # how often a running worker saves its design time


def _clock_values(run_folder: str) -> list:
    """Design seconds in each clock file, in CLOCK_NAMES order; None for a file that is absent or
    cannot be read."""
    values = []
    for name in CLOCK_NAMES:
        try:
            values.append(float(json.load(open(f"{run_folder}/{name}"))["accumulated_productive_s"]))
        except (OSError, ValueError, KeyError, TypeError):
            values.append(None)
    return values


def clock_exists(run_folder: str) -> bool:
    """True if either clock file is in run_folder."""
    return any(os.path.exists(f"{run_folder}/{name}") for name in CLOCK_NAMES)


def read_clock(run_folder: str) -> float | None:
    """Design seconds used so far: the larger of the clock files that can be read; None if there is
    none."""
    values = [v for v in _clock_values(run_folder) if v is not None]
    return max(values) if values else None


def write_clock(run_folder: str, seconds: float, budget_seconds: float) -> None:
    """Write the design seconds to the clock file with the lower value (an absent or unreadable file
    counts as lowest), under a temporary name that is then renamed."""
    first, second = [-1.0 if v is None else v for v in _clock_values(run_folder)]
    dst = f"{run_folder}/{CLOCK_NAMES[0] if first <= second else CLOCK_NAMES[1]}"
    with open(dst + ".tmp", "w") as fh:
        json.dump({"accumulated_productive_s": round(seconds, 1), "budget_seconds": budget_seconds}, fh)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(dst + ".tmp", dst)


@app.function(gpu="H100!", cpu=4, memory=32 * 1024, timeout=int(23.5 * 3600),
              volumes={"/weights": weights_vol.with_mount_options(read_only=True), "/runs": runs_vol},
              retries=modal.Retries(max_retries=3, initial_delay=30.0), env=settings.container_env())
def worker(target_id: str, target_structure: bytes, run_dir: str, seed: int, budget_seconds: float,
           frameworks_csv: bytes, framework_structures: dict[str, bytes],
           grace_s: float = 180.0, poll_s: float = 10.0) -> dict:
    """One GPU worker: run `bindcraft design` in run_dir (relative to the runs volume) until
    budget_seconds of design time are spent, then SIGTERM it, wait grace_s, and SIGKILL if needed.
    target_structure is the target's mmCIF bytes; frameworks_csv is the pool CSV's bytes and
    framework_structures maps <name>.cif to its bytes.

    Design time is counted from the first new trajectory row, so model load and compilation are not
    charged, and it is kept in the clock files in <run_dir> so a restarted worker resumes on what is
    left. Writes <run_dir>/.worker_meta.json when it finishes."""
    import glob, signal, subprocess, time
    runs_vol.reload()                     # a retried container may hold a stale view of the volume
    pf = f"/runs/{run_dir}"
    os.makedirs(pf, exist_ok=True)
    summary = f"{pf}/summary.csv"
    if os.path.exists(summary):           # BindCraft2 already closed this campaign
        return {"target_id": target_id, "run_dir": run_dir, "skipped_complete": True}

    traj_csv = f"{pf}/1_Trajectories/!_Trajectories.csv"

    def traj_rows() -> int:
        try:
            return max(0, sum(1 for _ in open(traj_csv)) - 1) if os.path.exists(traj_csv) else 0
        except Exception:
            return 0

    banked_rows = traj_rows()
    # design seconds from earlier containers of this worker; a clock that cannot be read raises
    banked_s = read_clock(pf)
    if banked_s is None:
        if clock_exists(pf) or banked_rows:
            raise RuntimeError(f"{pf} has trajectories or clock files but no clock that can be read; "
                               "not restarting its budget from zero")
        banked_s = 0.0
        write_clock(pf, 0.0, budget_seconds)

    frameworks_dir = "/tmp/frameworks"
    os.makedirs(f"{frameworks_dir}/structures", exist_ok=True)
    open(f"{frameworks_dir}/vhh_frameworks.csv", "wb").write(frameworks_csv)
    for name, data in framework_structures.items():
        open(f"{frameworks_dir}/structures/{name}", "wb").write(data)
    os.makedirs(os.path.dirname(target_structure_path(target_id)), exist_ok=True)
    open(target_structure_path(target_id), "wb").write(target_structure)
    campaign_json = f"/tmp/{target_id}.json"
    json.dump(build_campaign(target_id, pf, seed, frameworks_dir), open(campaign_json, "w"))
    t0 = time.time()
    # own session, so SIGTERM reaches BindCraft2's whole process group
    proc = subprocess.Popen(["bindcraft", "design", campaign_json], cwd=BC2_SRC, start_new_session=True)
    timed_out, rc, segment_start, clock_written = False, None, None, 0.0
    while True:
        rc = proc.poll()
        if rc is not None:
            break
        now = time.time()
        if segment_start is None and traj_rows() > banked_rows:
            segment_start = now           # this container's first trajectory: design has started
        spent_s = banked_s + ((now - segment_start) if segment_start is not None else 0.0)
        if segment_start is not None and now - clock_written >= CLOCK_WRITE_SECONDS:
            write_clock(pf, spent_s, budget_seconds)
            clock_written = now
        if spent_s >= budget_seconds:
            timed_out = True
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                try:
                    proc.wait(timeout=grace_s)
                except subprocess.TimeoutExpired:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                    proc.wait()
            except ProcessLookupError:    # BindCraft2 exited between poll() and the signal
                proc.wait()
            rc = proc.returncode
            break
        time.sleep(poll_s)
    container_wall_s = round(time.time() - t0, 1)
    design_wall_s = round(banked_s + ((time.time() - segment_start) if segment_start is not None else 0.0), 1)
    write_clock(pf, design_wall_s, budget_seconds)

    # BindCraft2 runs several internal design processes on the one GPU; count the ones that died
    logs = [open(f, errors="ignore").read() for f in glob.glob(f"{pf}/workers/*_worker_*_gpu_*.log")]
    gpu_actual = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                                capture_output=True, text=True).stdout.strip() or "unknown"
    # A non-zero exit code is recorded, not raised on. A run that ended before the budget was used
    # raises below.
    meta = {"target_id": target_id, "run_dir": run_dir, "seed": seed, "rc": rc, "timed_out": timed_out,
            "budget_seconds": budget_seconds, "design_wall_s": design_wall_s, "container_wall_s": container_wall_s,
            "bc2_processes": len(logs),
            "bc2_processes_crashed": sum(1 for t in logs if "cuda_graph_end_capture" in t),
            "bc2_processes_oom": sum(1 for t in logs if "RESOURCE_EXHAUSTED" in t or "Out of memory" in t),
            "gpu": gpu_actual,
            "produced": any(os.path.exists(f"{pf}/{p}") for p in
                            ("summary.csv", "3_Ranked/!_Ranked.csv", "1_Trajectories/!_Trajectories.csv"))}
    json.dump(meta, open(f"{pf}/.worker_meta.json", "w"))
    runs_vol.commit()
    if not timed_out:
        raise RuntimeError(f"bindcraft design exited (rc={rc}) after {design_wall_s:.0f} s of a "
                           f"{budget_seconds:.0f} s budget; a retry resumes on what is left")
    return meta


@app.local_entrypoint()
def setup_weights():
    """Fill the weights volume. Run once before the first launch; 01_launch.py also calls it per target."""
    print(stage_weights.remote())


@app.local_entrypoint()
def main(run_id: str, target: str, worker_index: int = 0, budget_s: float = 43200.0,
         phase: str = "benchmark", frameworks_csv: str = "", structures_dir: str = ""):
    """Run worker number worker_index for one target (the path of its record); its folder is
    workers/<phase>/<run_id>/<target>-w<worker_index>. frameworks_csv and structures_dir default to
    the shared pool in common/frameworks."""
    import json
    import frameworks as FW
    csv_path = Path(frameworks_csv) if frameworks_csv else COMMON / "frameworks" / "vhh_frameworks.csv"
    cif_dir = Path(structures_dir) if structures_dir else COMMON / "frameworks" / "structures"
    structures = {f"{fw.name}.cif": (cif_dir / f"{fw.name}.cif").read_bytes()
                  for fw in FW.load_framework_pool(str(csv_path))}
    record = settings.load_target(target)
    target_id = record["target_id"]
    assert "".join(sorted(record["target_chains"])) == "A", f"{target_id}: target chain not A"
    run_dir = f"workers/{phase}/{run_id}/{target_id}-w{worker_index}"
    print(json.dumps(worker.remote(target_id, record["files"]["structure"].read_bytes(), run_dir,
                                   SEED + worker_index, budget_s,
                                   csv_path.read_bytes(), structures), indent=2))
