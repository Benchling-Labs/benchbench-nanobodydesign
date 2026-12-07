"""Modal app for mber design: weights staging, input preparation and the design worker.

Runs mBER (manifoldbio/mber-open at commit 5cc8e05) through worker.py: mBER's Template,
Trajectory and Evaluation modules with their default configs, one trajectory per process, with a
framework drawn per trajectory from the shared pool and a time budget in place of mBER's
accepted-design count. No hotspots are given.

Everything for one target lives under workers/<phase>/<run_id>/<target>/ on the runs volume:
inputs/ and each worker's output at w<k>/.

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

import settings  # noqa: E402

METHOD = "mber"
REPO_URL = "https://github.com/manifoldbio/mber-open.git"
REPO_COMMIT = "5cc8e0534158647e9706b2655630f4449686c600"
TOOL_VERSION = f"mber-open@{REPO_COMMIT[:7]}"

# stereo_chemical_props.txt, which mBER's AMBER relax needs and its repository does not include
SCP_URL = ("https://raw.githubusercontent.com/sokrypton/ColabFold/"
           "136bec6375b8f2e13ceaeec76d3320a1590cabc1/colabfold/openstructure/stereo_chemical_props.txt")
SCP_FALLBACK = ("https://git.scicore.unibas.ch/schwede/openstructure/-/raw/"
                "7102c63615b64735c4941278d92b554ec94415f8/modules/mol/alg/src/stereo_chemical_props.txt")
SCP_SHA256 = "24510899eeb49167cffedec8fa45363a4d08279c0c637a403b452f7d0ac09451"
ESM2_REV = "08e4846e537177426273712802403f7ba8261b6c"      # facebook/esm2_t33_650M_UR50D commit

APP_DIR = "/app"                # the mber-open checkout
WEIGHTS_DIR = "/weights"
RESULTS_DIR = "/results"
CACHE_DIR = "/cache"

MAX_CONTAINERS = 64
RUN_MAX_RETRIES = 3
RUN_TIMEOUT = 23 * 60 * 60      # per attempt; Modal's limit is 24 h
SEED_BASE = 1000                # worker k runs with seed SEED_BASE + k

# mBER's own accept gate. Every scored design is recorded; these set its passed_gate flag.
MIN_IPTM = 0.75
MIN_PLDDT = 0.70

app = modal.App(name=METHOD, tags=settings.run_tags(METHOD))
results_vol = modal.Volume.from_name(settings.runs_volume(METHOD), create_if_missing=True, version=2)
weights_vol = modal.Volume.from_name(settings.weights_volume(METHOD), create_if_missing=True, version=2)
# JAX's compiled AF2-Multimer functions, one per framework length, shared by all workers
cache_vol = modal.Volume.from_name(settings.volume("mber_jax_cache"),
                                   create_if_missing=True, version=2)

# mBER's own Dockerfile recipe on micromamba: its conda dependencies, mber-open at the pinned commit,
# torch from the cu128 index, then mber and its protocols as editable installs.
image = (
    modal.Image.micromamba(python_version="3.11")
    .apt_install("git", "wget", "build-essential", "ca-certificates", "libffi-dev", "libssl-dev")
    .micromamba_install(
        "openmm>=8.4.0", "pdbfixer>=1.12", "anarci", "ffmpeg",
        channels=["conda-forge", "bioconda"],
    )
    .run_commands(
        f"git clone {REPO_URL} {APP_DIR} && cd {APP_DIR} && git checkout {REPO_COMMIT} "
        f"&& git rev-parse HEAD > /IMAGE_MBER_COMMIT && cat /IMAGE_MBER_COMMIT",
        f"cd {APP_DIR}/src/mber/models/alphafold/common/ "
        f"&& (wget -q -T 30 -t 2 -O stereo_chemical_props.txt '{SCP_URL}' "
        f"   || wget -q -T 30 -t 2 -O stereo_chemical_props.txt '{SCP_FALLBACK}') "
        f"&& echo '{SCP_SHA256}  {APP_DIR}/src/mber/models/alphafold/common/stereo_chemical_props.txt' | sha256sum -c -",
    )
    .uv_pip_install("torch>=2.7.1", "torchvision", "torchaudio",
                    index_url="https://download.pytorch.org/whl/cu128")
    # Both editable installs in one command, with the uv binary Modal puts at /.uv/uv. mber must be a
    # direct requirement for its ColabDesign git dependency.
    .run_commands(
        f"/.uv/uv pip install --python $(command -v python) "
        f"--extra-index-url https://download.pytorch.org/whl/cu128 -e {APP_DIR} -e {APP_DIR}/protocols",
    )
    .env({
        "MBER_WEIGHTS_DIR": WEIGHTS_DIR,
        "HF_HOME": f"{WEIGHTS_DIR}/huggingface",
        "HF_HUB_OFFLINE": "1",
        # JAX allocates GPU memory as needed, so that JAX and torch can share the card
        "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
        "XLA_PYTHON_CLIENT_ALLOCATOR": "platform",
        # compiled functions are cached on cache_vol and reused across processes
        "JAX_COMPILATION_CACHE_DIR": f"{CACHE_DIR}/jax",
        "JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES": "-1",
        "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS": "0",
        "JAX_REMOVE_CUSTOM_PARTITIONING_PTR_FROM_CACHE_KEY": "true",
    })
    .add_local_file(str(HERE / "worker.py"), f"{APP_DIR}/worker.py", copy=True)
    .add_local_python_source("settings")
)


@app.function(image=image, volumes={WEIGHTS_DIR: weights_vol}, timeout=2 * 60 * 60, env=settings.container_env())
def stage_weights() -> dict:
    """Download the weights to the weights volume, skipping what is already there: the AF2
    2022-12-06 parameters and the four NanoBodyBuilder2 models with mBER's download_weights.sh, and
    ESM2 650M from Hugging Face (a first download raises if its `main` is not the pinned commit ESM2_REV). Raises if any of the three is missing afterwards."""
    import subprocess
    hub = f"{WEIGHTS_DIR}/huggingface/hub"
    # the image sets HF_HUB_OFFLINE=1; it has to be 0 before huggingface_hub is imported
    os.environ["HF_HUB_OFFLINE"] = "0"
    os.environ["HF_HOME"] = f"{WEIGHTS_DIR}/huggingface"
    os.environ["HF_HUB_CACHE"] = hub
    af = f"{WEIGHTS_DIR}/af_params/params_model_5_ptm.npz"
    nbb = f"{WEIGHTS_DIR}/nbb2_weights/nanobody_model_1"
    esm = f"{hub}/models--facebook--esm2_t33_650M_UR50D"
    env = dict(os.environ)
    if not (os.path.exists(af) and os.path.exists(nbb)):
        subprocess.run(["bash", f"{APP_DIR}/download_weights.sh", WEIGHTS_DIR, "--skip-esm"],
                       check=True, env=env)
    if not os.path.isdir(esm):
        # mBER loads ESM2 by repo name, which resolves to `main`
        from huggingface_hub import HfApi, snapshot_download
        main_sha = HfApi().repo_info(repo_id="facebook/esm2_t33_650M_UR50D", revision="main").sha
        if main_sha != ESM2_REV:
            raise RuntimeError(f"facebook/esm2_t33_650M_UR50D: Hugging Face `main` is now {main_sha}, not "
                               f"the pinned commit {ESM2_REV} the benchmark used")
        snapshot_download(repo_id="facebook/esm2_t33_650M_UR50D", cache_dir=hub)
    weights_vol.commit()
    present = {"af_params": os.path.exists(af), "nbb2": os.path.exists(nbb), "esm2": os.path.isdir(esm)}
    if not all(present.values()):
        raise RuntimeError(f"weights staging incomplete: {present}")
    return present


@app.function(image=image, timeout=20 * 60, cpu=2, memory=8 * 1024,
              volumes={RESULTS_DIR: results_vol}, env=settings.container_env())
def prepare_inputs(run_root: str, target_id: str, target_structure: bytes, frameworks_csv_text: str) -> dict:
    """No-GPU: write the target's inputs to <run_root>/inputs/ on the runs volume: <target>.pdb (the
    protein atoms of the largest chain of target_structure, the target's mmCIF bytes, as chain A) and
    frameworks.csv."""
    import io
    import biotite.structure as struc
    from biotite.structure.io.pdb import PDBFile
    from biotite.structure.io.pdbx import CIFFile, get_structure

    results_vol.reload()
    root = pathlib.Path(RESULTS_DIR) / run_root / "inputs"
    root.mkdir(parents=True, exist_ok=True)
    arr = get_structure(CIFFile.read(io.StringIO(target_structure.decode())), model=1)
    arr = arr[struc.filter_amino_acids(arr)]
    chains = sorted(set(arr.chain_id))
    if len(chains) != 1:
        counts = {c: int((arr.chain_id == c).sum()) for c in chains}
        arr = arr[arr.chain_id == max(counts, key=counts.get)]
    arr.chain_id[:] = "A"
    buf = io.StringIO(); pf = PDBFile(); pf.set_structure(arr); pf.write(buf)
    (root / f"{target_id}.pdb").write_text(buf.getvalue())
    (root / "frameworks.csv").write_text(frameworks_csv_text)
    results_vol.commit()
    return {"residues": int(struc.get_residue_count(arr)),
            "frameworks": len(frameworks_csv_text.strip().splitlines()) - 1}


@app.function(image=image, gpu="H100!", timeout=RUN_TIMEOUT, cpu=4, memory=32 * 1024,
              retries=RUN_MAX_RETRIES, max_containers=MAX_CONTAINERS,
              volumes={WEIGHTS_DIR: weights_vol, RESULTS_DIR: results_vol, CACHE_DIR: cache_vol},
              env=settings.container_env())
def run_design(run_root: str, target_id: str, budget_seconds: float, worker: int = 0) -> dict:
    """One worker for one target. Starts one child process per trajectory (worker.py) until the
    worker's design + evaluation time reaches budget_seconds. Each child draws a framework, runs one
    mBER trajectory and appends its designs to <run_root>/w<worker>/designs.jsonl on the runs volume.
    A retried or relaunched worker continues from the time and trajectory count saved in its clock."""
    sys.path.insert(0, APP_DIR)
    from worker import run_timeboxed_worker

    results_vol.reload()
    inputs = pathlib.Path(RESULTS_DIR) / run_root / "inputs"

    # mBER's folding models read ~/.mber/{nbb2_weights,af_params,huggingface}; point them at the
    # weights volume. The AF2 parameter folder is also passed as an absolute path below.
    mber_home = os.path.expanduser("~/.mber")
    os.makedirs(mber_home, exist_ok=True)
    for sub in ("nbb2_weights", "af_params", "huggingface"):
        link = os.path.join(mber_home, sub)
        if not os.path.lexists(link):
            os.symlink(f"{WEIGHTS_DIR}/{sub}", link)

    # load what other workers have already compiled into the shared JAX cache
    os.makedirs(f"{CACHE_DIR}/jax", exist_ok=True)
    try:
        cache_vol.reload()
    except Exception:
        pass

    result = run_timeboxed_worker(
        target_id=target_id, pdb_text=(inputs / f"{target_id}.pdb").read_text(),
        frameworks_csv_text=(inputs / "frameworks.csv").read_text(),
        out_prefix=f"{RESULTS_DIR}/{run_root}/w{worker}", budget_seconds=budget_seconds,
        min_iptm=MIN_IPTM, min_plddt=MIN_PLDDT, worker=worker, seed=SEED_BASE + worker,
        tool_version=TOOL_VERSION, af_params_dir=f"{WEIGHTS_DIR}/af_params",
        commit_cb=results_vol.commit, cache_commit_cb=cache_vol.commit,
    )
    results_vol.commit()
    return result


@app.local_entrypoint()
def setup_weights():
    """Fill the weights volume. Run once before the first launch; 01_launch.py also calls it per target."""
    print(json.dumps(stage_weights.remote(), indent=1))


@app.local_entrypoint()
def prepare(run_id: str, target: str, phase: str = "benchmark", frameworks_csv: str = ""):
    """Per-target step before any worker starts: write the inputs of one target (the path of its
    record) to the runs volume. frameworks_csv defaults to common/frameworks/vhh_frameworks.csv."""
    record = settings.load_target(target)
    target_id = record["target_id"]
    csv_path = pathlib.Path(frameworks_csv) if frameworks_csv else COMMON / "frameworks" / "vhh_frameworks.csv"
    made = prepare_inputs.remote(f"workers/{phase}/{run_id}/{target_id}", target_id,
                                 record["files"]["structure"].read_bytes(), csv_path.read_text())
    print(f"{target_id}: {made['residues']} residues, {made['frameworks']} frameworks")


@app.local_entrypoint()
def main(run_id: str, target_id: str, worker_index: int = 0, budget_s: float = 43200.0,
         phase: str = "benchmark"):
    """Run worker number worker_index for one target id after `prepare`. The
    worker's time used is kept on the volume, so a relaunched worker runs only what is left."""
    print(json.dumps(run_design.remote(f"workers/{phase}/{run_id}/{target_id}", target_id, budget_s,
                                       worker_index), indent=2))
