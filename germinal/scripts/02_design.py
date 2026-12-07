"""Modal app for germinal design: weights staging, input preparation and the design worker.

Runs Germinal at commit 1e1c1a5 (the checkout in ../germinal-upstream, see ../README.md) with Protenix
1.0.0 as its structure predictor, through worker.py: Germinal's run_germinal.py plus
a time budget and a framework drawn per trajectory from the shared pool. No hotspots are given, so the
hotspot-dependent filters are removed from Germinal's VHH filter sets. The target's MSA for Protenix
is the one its record names; the binder is single-sequence.

Everything for one target lives under workers/<phase>/<run_id>/<target>/ on the runs volume:
inputs/ and Germinal's output per worker at w<k>/.

  modal run scripts/02_design.py::setup_weights
  modal run scripts/02_design.py::prepare --run-id my-run --target ../common/targets/IL20.json
  modal run scripts/02_design.py::main --run-id my-run --target-id IL20 --worker-index 0 --budget-s 43200
"""
from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
COMMON = HERE.parent.parent / "common"
UPSTREAM = HERE.parent / "germinal-upstream"       # cloned by ../setup.sh
sys.path[:0] = [str(HERE), str(COMMON)]

import modal  # noqa: E402

import settings  # noqa: E402

METHOD = "germinal"
REPO_URL = "https://github.com/SantiagoMille/germinal.git"
REPO_COMMIT = "1e1c1a5b79884ae45abae030c9df90d9423a990a"
TOOL_VERSION = f"germinal@{REPO_COMMIT[:7]}"

GERMINAL_ROOT = "/workspace"   # where the authors' image keeps Germinal
WEIGHTS_DIR = "/weights"
RESULTS_DIR = "/results"
TARGETS_DIR_IMAGE = "/inputs/targets"         # where prepare_inputs writes the target structure it is given
RUNNER = "worker.py"
MAX_TRAJECTORIES = 100000      # more than a worker can run; the time budget ends the run

# The authors' Docker image (jwang003/germinal:latest as of 2026-11-03), which holds Germinal at
# commit 88d7f85 and its dependencies, including the AF2-Multimer parameters at /workspace/params.
AUTHORS_IMAGE = "jwang003/germinal@sha256:2dcd42d0f707950052be27666944fe432742a35f37e76e16d81a406be95d70ae"

app = modal.App(name=METHOD, tags=settings.run_tags(METHOD))
results_vol = modal.Volume.from_name(settings.runs_volume(METHOD), create_if_missing=True, version=2)
weights_vol = modal.Volume.from_name(settings.weights_volume(METHOD), create_if_missing=True, version=2)

# The authors' image with Germinal's source replaced by the 1e1c1a5 checkout in germinal-upstream/
# (that commit adds Protenix support), plus a conda environment holding Protenix 1.0.0.
image = (
    modal.Image.from_registry(AUTHORS_IMAGE)
    .run_commands(
        # libgfortran5 is needed by the bundled params/DAlphaBall.gcc
        "apt-get update && apt-get install -y libgfortran5 && rm -rf /var/lib/apt/lists/*",
        "cd /workspace && (git rev-parse HEAD > /IMAGE_BASE_COMMIT 2>/dev/null "
        "|| echo UNKNOWN > /IMAGE_BASE_COMMIT); cat /IMAGE_BASE_COMMIT",
    )
    # the three Python dependencies 1e1c1a5 adds over 88d7f85
    .run_commands(
        "pip install ipsae==1.0.1",
        "pip install --no-deps ablang2==0.2.1 rotary_embedding_torch==0.8.9",
    )
    .add_local_dir(str(UPSTREAM / "germinal"), f"{GERMINAL_ROOT}/germinal", copy=True)
    .add_local_dir(str(UPSTREAM / "colabdesign"), f"{GERMINAL_ROOT}/colabdesign", copy=True)
    .add_local_dir(str(UPSTREAM / "configs"), f"{GERMINAL_ROOT}/configs", copy=True)
    .add_local_file(str(UPSTREAM / "pdbs" / "nb.pdb"), f"{GERMINAL_ROOT}/pdbs/nb.pdb", copy=True)
    .add_local_file(str(UPSTREAM / "run_germinal.py"), f"{GERMINAL_ROOT}/run_germinal.py", copy=True)
    .run_commands(
        "pip install --no-deps -e /workspace/colabdesign",
        "echo 1e1c1a5b79884ae45abae030c9df90d9423a990a > /IMAGE_GERMINAL_COMMIT; cat /IMAGE_GERMINAL_COMMIT",
    )
    .run_commands(
        # Germinal calls `conda run -n protenix protenix pred ...`; the authors' image has no conda
        # binary and no protenix environment. Miniforge goes to its own prefix, /opt/mf.
        "curl -fsSL -o /tmp/mf.sh "
        "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh "
        "&& bash /tmp/mf.sh -b -p /opt/mf && rm /tmp/mf.sh "
        "&& ln -sf /opt/mf/bin/conda /usr/local/bin/conda",
        # Protenix 1.0.0 needs Python 3.11
        "conda create -y -n protenix python=3.11",
        "conda run -n protenix pip install protenix==1.0.0 --index-url https://pypi.org/simple",
        # Protenix 1.0.0 needs a compiled CUDA layer-norm kernel; build it here so workers only import it
        "apt-get update && apt-get install -y g++ ninja-build && rm -rf /var/lib/apt/lists/*",
        # CUDA 12.6, the version of Protenix's torch build; nvcc must be the same version
        "conda install -y -n protenix -c nvidia cuda-toolkit=12.6.*",
        "conda run -n protenix nvcc --version | grep -q 'release 12.6' "
        "|| (echo 'ERROR: nvcc is not CUDA 12.6' && conda run -n protenix nvcc --version && exit 1)",
        "export CUDA_HOME=/opt/mf/envs/protenix; "
        "export CPATH=/opt/mf/envs/protenix/targets/x86_64-linux/include; "
        "export LIBRARY_PATH=/opt/mf/envs/protenix/targets/x86_64-linux/lib; "
        "export TORCH_CUDA_ARCH_LIST=9.0; "
        "conda run -n protenix python -c 'import protenix.model.layer_norm; print(\"LAYERNORM_COMPILED_OK\")'",
    )
    # Germinal reads Protenix's PAE matrix from full_data_sample_*.json, which `protenix pred` writes
    # only when its config has need_atom_confidence=True. The default is False and there is no
    # command-line flag, so the default is changed in the installed config. The prediction is unchanged.
    .run_commands(
        "CFG=$(conda run -n protenix python -c 'import runner,os;"
        "print(os.path.join(os.path.dirname(os.path.dirname(runner.__file__)),\"configs\",\"configs_inference.py\"))'); "
        "echo \"patching $CFG\"; "
        "sed -i 's/\"need_atom_confidence\": False/\"need_atom_confidence\": True/' \"$CFG\"; "
        "grep -q '\"need_atom_confidence\": True' \"$CFG\" "
        "|| (echo 'ERROR: need_atom_confidence default not flipped to True' && exit 1); "
        "echo PROTENIX_NEED_ATOM_CONFIDENCE_ENABLED",
    )
    .env({"HF_HOME": f"{WEIGHTS_DIR}/hf",
          # Protenix looks for its checkpoint and CCD files under PROTENIX_ROOT_DIR
          "PROTENIX_ROOT_DIR": f"{WEIGHTS_DIR}/protenix",
          "XLA_PYTHON_CLIENT_PREALLOCATE": "false"})
    # worker.py and its budget clock, next to run_germinal.py so Hydra finds configs/
    .add_local_file(str(HERE / "worker.py"),
                    f"{GERMINAL_ROOT}/worker.py", copy=True)
    .add_local_file(str(HERE / "budget_clock.py"),
                    f"{GERMINAL_ROOT}/budget_clock.py", copy=True)
    .add_local_python_source("settings")
)
# for prepare_inputs: biotite and the target structures
inputs_image = (
    modal.Image.debian_slim(python_version="3.12").pip_install("biotite==1.6.0")
    .add_local_python_source("settings")
)

COMMIT_INTERVAL_SECONDS = 120      # how often a running worker commits the runs volume
RUN_MAX_RETRIES = 3
RUN_TIMEOUT = 23 * 60 * 60         # per attempt; Modal's limit is 24 h


# Protenix 1.0.0 checkpoint and CCD files (Apache-2.0), at the paths Protenix resolves from
# PROTENIX_ROOT_DIR: path -> (URL, size in bytes)
PROTENIX_ROOT = f"{WEIGHTS_DIR}/protenix"
PROTENIX_FILES = {
    f"{PROTENIX_ROOT}/checkpoint/protenix_base_default_v1.0.0.pt":
        ("https://protenix.tos-cn-beijing.volces.com/checkpoint/protenix_base_default_v1.0.0.pt", 1475950125),
    f"{PROTENIX_ROOT}/common/components.cif":
        ("https://protenix.tos-cn-beijing.volces.com/common/components.cif", 490777362),
    f"{PROTENIX_ROOT}/common/components.cif.rdkit_mol.pkl":
        ("https://protenix.tos-cn-beijing.volces.com/common/components.cif.rdkit_mol.pkl", 142498117),
}


@app.function(image=image, timeout=2 * 60 * 60, volumes={WEIGHTS_DIR: weights_vol}, env=settings.container_env())
def stage_protenix() -> dict:
    """CPU: download the Protenix checkpoint and CCD files to the weights volume. Files already
    present are skipped. Raises if a file does not have its pinned size."""
    import urllib.request
    out = {}
    for dst, (url, size) in PROTENIX_FILES.items():
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        downloaded = not (os.path.exists(dst) and os.path.getsize(dst) > 0)
        if downloaded:
            tmp = dst + ".part"
            urllib.request.urlretrieve(url, tmp)
            os.replace(tmp, dst)
        if os.path.getsize(dst) != size:
            raise RuntimeError(f"{dst} is {os.path.getsize(dst)} bytes, expected {size}")
        out[dst] = {"downloaded": downloaded, "size": size}
    weights_vol.commit()
    print("STAGE_PROTENIX:", json.dumps(out))
    return out


@app.function(image=inputs_image, cpu=2, memory=4 * 1024, timeout=1800, volumes={RESULTS_DIR: results_vol},
              env=settings.container_env())
def prepare_inputs(run_root: str, target_id: str, target_structure: bytes, target_msa: bytes,
                   frameworks_bundle: str) -> dict:
    """No-GPU: write the target's inputs to <run_root>/inputs/ on the runs volume: <target>.pdb (the
    protein atoms of the largest chain of target_structure, the target's mmCIF bytes, as chain A),
    <target>.a3m (target_msa), <target>.yaml (Germinal's target config, with no hotspots) and
    frameworks_bundle.json."""
    import biotite.structure as struc
    from biotite.structure.io.pdb import PDBFile
    from biotite.structure.io.pdbx import CIFFile, get_structure

    results_vol.reload()
    root = pathlib.Path(RESULTS_DIR) / run_root / "inputs"
    root.mkdir(parents=True, exist_ok=True)
    cif = pathlib.Path(TARGETS_DIR_IMAGE) / f"{target_id}.cif"
    cif.parent.mkdir(parents=True, exist_ok=True)
    cif.write_bytes(target_structure)
    (root / f"{target_id}.a3m").write_bytes(target_msa)
    arr = get_structure(CIFFile.read(str(cif)), model=1)
    arr = arr[struc.filter_amino_acids(arr)]
    chains = sorted(set(arr.chain_id))
    if len(chains) != 1:
        counts = {c: int((arr.chain_id == c).sum()) for c in chains}
        keep = max(counts, key=counts.get)
        arr = arr[arr.chain_id == keep]
    arr.chain_id[:] = "A"
    f = PDBFile()
    f.set_structure(arr)
    f.write(str(root / f"{target_id}.pdb"))
    (root / f"{target_id}.yaml").write_text(
        "# @package target\n"
        f'target_name: "{target_id}"\n'
        f'target_pdb_path: "pdbs/{target_id}.pdb"\n'
        'target_chain: "A"\n'
        'binder_chain: "B"\n'
        'target_hotspots: ""\n')
    (root / "frameworks_bundle.json").write_text(frameworks_bundle)
    results_vol.commit()
    return {"residues": int(struc.get_residue_count(arr)), "frameworks": len(json.loads(frameworks_bundle))}


def _place_a3m_trimmed_to_target(src_a3m: str, target_seq: str, dst: str) -> None:
    """Copy an a3m to dst with its columns trimmed so that the query equals target_seq.

    Protenix requires the a3m query to have the length of the input chain. The a3m is copied as it is
    when its query equals target_seq, trimmed when target_seq is a prefix of the query, and rejected
    with RuntimeError otherwise."""
    import shutil
    with open(src_a3m) as fh:
        recs, order = {}, []
        cur = None
        for ln in fh.read().splitlines():
            if ln.startswith(">"):
                cur = ln
                recs[cur] = ""
                order.append(cur)
            elif cur is not None:
                recs[cur] += ln
    if not order:
        raise RuntimeError(f"empty a3m {src_a3m}")
    query = recs[order[0]]
    L = len(target_seq)
    if query == target_seq:
        shutil.copyfile(src_a3m, dst)
        return
    if len(query) < L or query[:L] != target_seq:
        raise RuntimeError(
            f"a3m query (len {len(query)}) is not a prefix of target_seq (len {L}); refusing to feed a "
            f"mismatched MSA to Protenix. query[:24]={query[:24]!r} target[:24]={target_seq[:24]!r}")
    out = []
    for h in order:
        kept, matched = [], 0
        for ch in recs[h]:
            if matched >= L:
                break  # drop the match columns past L and any insertions after them
            kept.append(ch)
            if ch.isupper() or ch == "-":
                matched += 1
        out.append(h)
        out.append("".join(kept))
    with open(dst, "w") as fh:
        fh.write("\n".join(out) + "\n")


@app.function(image=image, gpu="H100!", timeout=RUN_TIMEOUT, cpu=2, memory=16 * 1024,
              volumes={WEIGHTS_DIR: weights_vol, RESULTS_DIR: results_vol},
              retries=modal.Retries(max_retries=RUN_MAX_RETRIES, initial_delay=30.0),
              env=settings.container_env())
def run_design(run_root: str, target_id: str, budget_seconds: int = 0, worker_id: int = 0,
               lowered_gate: bool = False, max_trajectories: int = MAX_TRAJECTORIES) -> dict:
    """Run Germinal for one (target, worker), writing its output to <run_root>/w<worker>/ on the runs
    volume, and return the worker's record (also saved there as worker_meta.json).

    The target's structure, Germinal target config and the framework bundle are read from
    <run_root>/inputs/ (written by prepare_inputs). worker.py stops between trajectories once
    budget_seconds of design time is used (0: stop after max_trajectories instead). Time used is kept
    in a file on the volume, so a retried worker continues with what is left. The volume is committed
    every COMMIT_INTERVAL_SECONDS.

    lowered_gate=False runs Germinal's VHH thresholds and filters, less the hotspot-dependent filters.
    lowered_gate=True also sets the per-trajectory thresholds to plddt 0, i_ptm 0 and i_pae 10, and
    removes clashes, percent_interface_cdr and interface_shape_comp from the initial filter set, so
    that every trajectory that completes goes on to AbMPNN and the Protenix cofold.

    A worker that runs out of GPU memory writes status oom_aborted and returns. Any other failure
    before the budget is used raises, and Modal retries the worker.
    """
    from budget_clock import read_consumed, write_consumed, budget_exhausted
    results_vol.reload()
    inputs_dir = f"{RESULTS_DIR}/{run_root}/inputs"
    pdb_text = open(f"{inputs_dir}/{target_id}.pdb").read()
    target_yaml = open(f"{inputs_dir}/{target_id}.yaml").read()
    frameworks_bundle = open(f"{inputs_dir}/frameworks_bundle.json").read()
    with open(f"{GERMINAL_ROOT}/pdbs/{target_id}.pdb", "w") as fh:
        fh.write(pdb_text)
    with open(f"{GERMINAL_ROOT}/configs/target/{target_id}.yaml", "w") as fh:
        fh.write(target_yaml)

    # Filter sets without the terms that need a hotspot. With no hotspot, cdr3_hotspot_contacts is 0
    # and its filter rejects every design; sc_rmsd compares the AF2 and cofold poses, which assumes a
    # fixed binding site. Written as vhh_no_hotspot.yaml next to Germinal's vhh.yaml.
    import yaml as _yaml
    for grp in ("initial", "final"):
        src = f"{GERMINAL_ROOT}/configs/filter/{grp}/vhh.yaml"
        spec = _yaml.safe_load(open(src))
        drop = ["binder_near_hotspot", "cdr3_hotspot_contacts"]
        if grp == "final":
            drop.append("sc_rmsd")
        if grp == "initial" and lowered_gate:
            drop += ["clashes", "percent_interface_cdr", "interface_shape_comp"]
        for k in drop:
            spec.pop(k, None)
        dst = f"{GERMINAL_ROOT}/configs/filter/{grp}/vhh_no_hotspot.yaml"
        with open(dst, "w") as fh:
            fh.write(f"# @package filter.{grp}\n")  # Hydra's package directive
            _yaml.safe_dump(spec, fh, default_flow_style=False, sort_keys=False)

    out_root = f"{RESULTS_DIR}/{run_root}/w{worker_id}"
    os.makedirs(out_root, exist_ok=True)
    clock_dir = f"{out_root}/{target_id}"  # Germinal's results_dir/experiment_name
    overrides = [
        "run=vhh", f"target={target_id}", f"experiment_name={target_id}",
        f"max_trajectories={max_trajectories}",
        "max_hallucinated_trajectories=100000", "max_passing_designs=100000",
        f"results_dir={out_root}", f"af_params_dir={GERMINAL_ROOT}",  # the image's AF2 parameters
        "structure_model=protenix",
        "filter/initial=vhh_no_hotspot", "filter/final=vhh_no_hotspot",
    ]
    env = dict(os.environ)
    env["GERMINAL_MAX_RUNTIME_SECONDS"] = str(budget_seconds)
    if lowered_gate:
        # Germinal skips a trajectory when plddt or i_ptm is below its threshold or i_pae is at or
        # above its threshold; i_pae is at most about 1, so 10 never applies
        overrides += ["plddt_threshold=0.0", "i_ptm_threshold=0.0", "i_pae_threshold=10.0"]

    # worker.py draws one framework per trajectory from this bundle
    bundle_path = f"{GERMINAL_ROOT}/frameworks_bundle.json"
    with open(bundle_path, "w") as fh:
        fh.write(frameworks_bundle)
    env["GERMINAL_FRAMEWORKS_BUNDLE"] = bundle_path

    # Target MSA for Protenix: the staged a3m, trimmed to the target chain's sequence and placed where
    # Germinal looks for an existing MSA before running a search.
    tgt = _yaml.safe_load(target_yaml) or {}
    target_chains = [c.strip() for c in str(tgt.get("target_chain", "A")).split(",") if c.strip()]
    if len(target_chains) != 1:
        raise RuntimeError(
            f"{target_id}: one target MSA is staged, but target_chain={tgt.get('target_chain')!r} "
            f"names more than one chain")
    src_a3m = f"{inputs_dir}/{target_id}.a3m"
    msa_dst_dir = f"{clock_dir}/trajectories/structures/protenix_inputs/msas"
    os.makedirs(msa_dst_dir, exist_ok=True)
    import tempfile as _tf
    if GERMINAL_ROOT not in sys.path:
        sys.path.insert(0, GERMINAL_ROOT)
    from germinal.utils import utils as _gu
    with _tf.NamedTemporaryFile("w", suffix=".pdb", delete=False) as _pf:
        _pf.write(pdb_text)
        _tgt_pdb = _pf.name
    _tgt_seq = _gu.get_sequence_from_pdb(_tgt_pdb)[target_chains[0]]
    _place_a3m_trimmed_to_target(src_a3m, _tgt_seq, f"{msa_dst_dir}/target_{target_chains[0]}.a3m")
    # protenix_use_msa is not declared in Germinal's Hydra config, so it is added with '+'. With it
    # False, Protenix 1.0.0 ignores the provided MSA files as well.
    overrides += ["msa_mode=target", "+protenix_use_msa=True"]

    try:
        gpu_name = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                                  capture_output=True, text=True, timeout=30).stdout.strip().splitlines()[0]
    except Exception:
        gpu_name = "unknown"

    # the clock file exists before Germinal writes anything
    write_consumed(clock_dir, read_consumed(clock_dir))
    results_vol.commit()

    cmd = ["python", "-u", RUNNER, *overrides]
    t0 = time.time()

    # stderr goes to a file so that an out-of-memory failure can be recognised afterwards
    errlog = f"/tmp/germinal_{target_id}_w{worker_id}.err"
    with open(errlog, "w") as _errf:
        proc = subprocess.Popen(cmd, cwd=GERMINAL_ROOT, env=env, stderr=_errf)
        while proc.poll() is None:
            try:
                proc.wait(timeout=COMMIT_INTERVAL_SECONDS)
            except subprocess.TimeoutExpired:
                results_vol.commit()
    returncode = proc.returncode
    gpu_seconds = time.time() - t0

    oom = False
    if returncode != 0:
        try:
            tail = open(errlog, errors="replace").read()[-40000:]
            oom = any(s in tail for s in (
                "RESOURCE_EXHAUSTED", "Out of memory", "out of memory", "OutOfMemory",
                "CUDA error: out of memory", "cudaErrorMemoryAllocation", "CUDA_ERROR_OUT_OF_MEMORY"))
        except OSError:
            pass

    consumed = read_consumed(clock_dir)  # design seconds used across all attempts
    exhausted = budget_exhausted(consumed, 0.0, float(budget_seconds))
    status = ("oom_aborted" if oom else "ok" if (returncode == 0 or exhausted) else "crashed")
    meta = {"run_root": run_root, "target_id": target_id, "worker_id": worker_id,
            "status": status,
            "returncode": returncode,
            "gpu_seconds": round(gpu_seconds, 1),           # wall seconds of this attempt
            "consumed_seconds": round(consumed, 1),
            "budget_seconds": budget_seconds,
            "budget_exhausted": bool(exhausted),
            "gpu_name": gpu_name,
            "lowered_gate": lowered_gate,
            "predictor": "protenix", "tool_version": TOOL_VERSION,
            "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    try:
        with open(f"{out_root}/worker_meta.json", "w") as fh:
            json.dump(meta, fh)
    except OSError:
        pass
    results_vol.commit()

    if oom:
        print(f"OOM_ABORT: {target_id} w{worker_id} out-of-memory ({run_root}); aborting without retry "
              f"(status=oom_aborted). See {errlog} tail in logs.")
        return meta
    if returncode != 0 and not exhausted:
        try:
            print(f"GERMINAL_STDERR_TAIL ({errlog}):\n" + open(errlog, errors="replace").read()[-6000:], flush=True)
        except OSError:
            pass
        raise RuntimeError(
            f"germinal exited {returncode} for {target_id} w{worker_id} ({run_root}); consumed "
            f"{consumed:.0f}s/{budget_seconds}s — retry will resume against remaining budget.")

    return meta


def _load_frameworks(csv_path: str = "", structures_dir: str = ""):
    """The shared framework pool as loaded by scripts/frameworks.py."""
    import frameworks as gf
    return gf.load_frameworks(csv_path or COMMON / "frameworks" / "vhh_frameworks.csv",
                              structures_dir or COMMON / "frameworks" / "structures")


def _framework_bundle(csv_path: str = "", structures_dir: str = "") -> str:
    """The framework pool as one JSON string for run_design: per framework its name, CDR lengths,
    framework lengths, CDR positions and structure text."""
    import json as _json
    fws = _load_frameworks(csv_path, structures_dir)
    bundle = [{"name": f["name"], "cdr_lengths": f["cdr_lengths"], "fw_lengths": f["fw_lengths"],
               "cdr_positions": f["cdr_positions"], "cif": open(f["cif"]).read()} for f in fws]
    return _json.dumps(bundle)


@app.local_entrypoint()
def setup_weights():
    """Fill the weights volume. Run once before the first launch; 01_launch.py also calls it per target."""
    print(json.dumps(stage_protenix.remote(), indent=1))


@app.local_entrypoint()
def prepare(run_id: str, target: str, phase: str = "benchmark", frameworks_csv: str = "",
            structures_dir: str = ""):
    """Per-target step before any worker starts: write the inputs of one target (the path of its
    record) to the runs volume. frameworks_csv and structures_dir default to common/frameworks."""
    record = settings.load_target(target)
    target_id, files = record["target_id"], record["files"]
    made = prepare_inputs.remote(f"workers/{phase}/{run_id}/{target_id}", target_id,
                                 files["structure"].read_bytes(), files["msa"].read_bytes(),
                                 _framework_bundle(frameworks_csv, structures_dir))
    print(f"{target_id}: {made['residues']} residues, {made['frameworks']} frameworks")


@app.local_entrypoint()
def main(run_id: str, target_id: str, worker_index: int = 0, budget_s: float = 43200.0,
         phase: str = "benchmark", lowered_gate: bool = False):
    """Run worker number worker_index for one target id after `prepare`. The
    worker's time used is kept on the volume, so a relaunched worker runs only what is left."""
    meta = run_design.remote(f"workers/{phase}/{run_id}/{target_id}", target_id, int(budget_s), worker_index,
                             lowered_gate)
    print(json.dumps(meta, indent=2))
    if meta["status"] == "oom_aborted":
        raise SystemExit(f"worker {target_id}-w{worker_index} stopped: GPU out of memory")
