"""Modal app for esmfold2 design: weights download and the GPU worker.

The worker loads the public models once (vendor/esm_cookbook ESMFold2Design.load), then loops
ESMFold2Design.design() with a framework drawn uniformly from the shared pool (native CDR lengths)
until its budget is spent. Per design it writes one row to rows.jsonl and the four Hero
critic CIFs to structures/, in its own folder on the runs volume:
workers/<phase>/<run_id>/<target>-w<k>/.

esm's optional fused kernels (flash-attn / transformer-engine / xformers) are not installed; ESMFold2
uses its pure-PyTorch + torch SDPA fallback, with torch's cuDNN SDPA backend off.

  modal run scripts/02_design.py::setup_weights
  modal run scripts/02_design.py::main --run-id my-run --target ../common/targets/IL20.json --worker-index 0 --budget-s 43200
"""
from __future__ import annotations

import hashlib
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent.parent / "common")]

import modal  # noqa: E402

import settings  # noqa: E402
from frameworks import build_masked_prompt, load_frameworks_from_text, load_pool  # noqa: E402

METHOD = "esmfold2"
OUT_MOUNT = "/out"
MODELS_MOUNT = "/models"                                # HF_HOME: Hugging Face cache of the public weights
# the public Hugging Face repos the cookbook loads: 2 design models + 4 critics (overlapping) + the ESMC trunk
# Hugging Face repo -> pinned commit. The models are loaded by repo name, which resolves to `main`.
WEIGHT_REPOS = {
    "biohub/ESMFold2-Experimental-Fast": "ef1fbacdd089429397f09a2b7d9799197bc901f8",
    "biohub/ESMFold2-Experimental-Fast-Cutoff2025": "13f892d3bc9de27aa475e8a12ec76dba4054f4a2",
    "biohub/ESMFold2-Experimental": "61717221f7546753c1fdd5366ae507fe3a40d10f",
    "biohub/ESMFold2-Experimental-Cutoff2025": "9a7c65fc1fae998c39f448f9b4fd4c0e00b2325f",
    "biohub/ESMC-6B": "94605596759c3216963f6b7e5ff7adc1994c95f0",
}
VENDORED = HERE.parent / "vendor" / "esm_cookbook" / "binder_design.py"


# ---------- per-design framework and seed ----------


def _seed(base_seed: int, design_idx: int, salt: str) -> int:
    """A reproducible seed in [1, 2**31) from (base_seed, design_idx, salt), independent of rank/world."""
    h = hashlib.blake2b(f"{int(base_seed)}|{int(design_idx)}|{salt}".encode(), digest_size=8).digest()
    return 1 + int.from_bytes(h, "big") % (2**31 - 1)


def uniform_framework_index(base_seed: int, design_idx: int, n_frameworks: int) -> int:
    """The framework index for a design, drawn uniformly with a seed from (base_seed, design_idx)."""
    return random.Random(_seed(base_seed, design_idx, "framework")).randrange(int(n_frameworks))


def design_seed(base_seed: int, design_idx: int) -> int:
    """The seed handed to the cookbook's design_binder for a design -- distinct salt from the framework
    draw, so framework selection and the optimization trajectory are independent."""
    return _seed(base_seed, design_idx, "design")


def plan_design(frameworks: list[dict], base_seed: int, design_idx: int) -> dict:
    """Fully resolve one design (a pure function of the index): which framework, its "#"-masked prompt,
    and the design seed. The GPU loop calls this per index, then hands prompt+seed to design_binder."""
    fw = frameworks[uniform_framework_index(base_seed, design_idx, len(frameworks))]
    return {"framework": fw["name"], "binder_sequence": build_masked_prompt(fw),
            "seed": design_seed(base_seed, design_idx), "design_idx": int(design_idx)}


# ---------- Modal app ----------

app = modal.App("esmfold2", tags=settings.run_tags(METHOD))

out_vol = modal.Volume.from_name(settings.runs_volume(METHOD), version=2, create_if_missing=True)
models_vol = modal.Volume.from_name(settings.weights_volume(METHOD), create_if_missing=True, version=2)

# torch and triton are pinned to the CUDA 12.8 build
image = (modal.Image.micromamba(python_version="3.12")
         .run_commands("apt update && apt install -y git build-essential")
         .micromamba_install("anarci=2024.05.21-0", channels=["conda-forge", "bioconda"])
         .uv_pip_install("torch==2.11.0", "triton==3.6.0",
                         index_url="https://download.pytorch.org/whl/cu128")
         .uv_pip_install("esm==3.4.1.post1", "abnumber==0.4.4", "pyarrow==18.1.0")
         .env({"HF_HOME": MODELS_MOUNT, "HF_XET_HIGH_PERFORMANCE": "1",
               "XFORMERS_IGNORE_FLASH_VERSION_CHECK": "1", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"})
         .add_local_file(str(VENDORED), "/root/binder_design.py", copy=True)
         .add_local_python_source("frameworks", "settings"))

weights_image = (modal.Image.debian_slim(python_version="3.12")
                 .pip_install("huggingface_hub[hf_xet]")
                 .env({"HF_HOME": MODELS_MOUNT, "HF_XET_HIGH_PERFORMANCE": "1"})
                 .add_local_python_source("frameworks", "settings"))


@app.function(image=weights_image, timeout=4 * 60 * 60, cpu=4, memory=8 * 1024,
              volumes={MODELS_MOUNT: models_vol}, env=settings.container_env())
def stage_weights() -> list[str]:
    """Download every repo in WEIGHT_REPOS into the weights volume's Hugging Face cache. Files already
    present are skipped, so this is cheap to call before every launch. Raises if a repo's `main` is
    not its pinned commit."""
    from huggingface_hub import HfApi, snapshot_download
    paths = []
    for repo, pin in WEIGHT_REPOS.items():
        main_sha = HfApi().repo_info(repo_id=repo, revision="main").sha
        if main_sha != pin:
            raise RuntimeError(f"{repo}: Hugging Face `main` is now {main_sha}, not the pinned commit "
                               f"{pin} the benchmark used; the workers load `main`")
        paths.append(snapshot_download(repo_id=repo))
    models_vol.commit()
    return paths


def _load_cookbook():
    """Import the vendored public cookbook with torch.compile off and the optional fused kernels forced
    off (they are not in this image), so it uses esm's pure-PyTorch + SDPA fallback."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("binder_design", "/root/binder_design.py")
    bd = importlib.util.module_from_spec(spec)
    sys.modules["binder_design"] = bd
    spec.loader.exec_module(bd)
    bd.COMPILE = False                      # no torch.compile
    bd.TRITON_KERNELS_AVAILABLE = False     # unfused: use pure-PyTorch kernels + torch SDPA
    bd.CUE_AVAILABLE = False
    return bd


@app.function(image=image, gpu="H100!", timeout=24 * 60 * 60, cpu=8, memory=32 * 1024,
              volumes={OUT_MOUNT: out_vol, MODELS_MOUNT: models_vol},
              retries=modal.Retries(max_retries=3, initial_delay=30.0), env=settings.container_env())
def worker(target_id: str, target_seq: str, base_seed: int, budget_s: float, run_dir: str,
           csv_text: str, csv_sha: str, num_designs_ceiling: int = 100000) -> dict:
    """One GPU worker: generate designs until budget_s seconds of design time are spent, counting the
    designs already saved in run_dir (this worker's folder, relative to the runs volume). Returns a
    small receipt; rows and CIFs land on the volume."""
    import json, time, os
    import torch

    # cuDNN SDPA backend off; the flash / mem-efficient / math SDPA backends are used
    torch.backends.cuda.enable_cudnn_sdp(False)

    out_vol.reload()                      # a retried container may hold a stale view of the volume
    bd = _load_cookbook()
    wdir = Path(OUT_MOUNT) / run_dir
    sdir = wdir / "structures"
    sdir.mkdir(parents=True, exist_ok=True)
    rows_path = wdir / "rows.jsonl"

    frameworks = load_frameworks_from_text(csv_text)

    # designs already on the volume (from an earlier container of this worker): skip them, and count
    # their time against the budget so a restarted worker only runs what is left
    done, spent = set(), 0.0
    if rows_path.exists():
        for line in rows_path.read_text().splitlines():
            try:
                row = json.loads(line)
                done.add(int(row["design_idx"]))
                spent += float(row["trajectory_s"])
            except Exception:
                pass

    torch.manual_seed(0)
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass
    t_load0 = time.time()
    designer = bd.ESMFold2Design()
    designer.load(use_scaling_critics=False)           # 2 design models + 4 Hero critics + ESMC
    model_load_s = time.time() - t_load0

    loop0 = time.time()
    n_emitted = 0
    i = 0
    with open(rows_path, "a") as fh:
        # a container killed mid-write leaves a partial last line; end it so the next row is its own line
        if rows_path.stat().st_size and not rows_path.read_bytes().endswith(b"\n"):
            fh.write("\n")
        while i < int(num_designs_ceiling) and spent + (time.time() - loop0) < float(budget_s):
            if i in done:
                i += 1
                continue
            plan = plan_design(frameworks, base_seed, i)
            # the designed positions are this prompt's "#" positions; supplying them directly means the
            # cookbook's _cdr_indices does not need to run antibody numbering
            _mask = plan["binder_sequence"]
            bd._cdr_indices = lambda _seq, _m=_mask: [j for j, c in enumerate(_m) if c == bd.MUTABLE_TOKEN]
            d0 = time.time()
            best, _traj, critics = designer.design(
                target_name=target_id, binder_name="binder", target_sequence=target_seq,
                binder_sequence=plan["binder_sequence"], is_antibody=True, seed=plan["seed"])
            dt = time.time() - d0
            hero = [c for c in critics if not c.get("is_scaling_critic")]
            iptm = {c["critic_name"]: c.get("iptm") for c in hero}
            vhh = (best[0] if best else hero[0]["designed_sequence"]).split("|")[-1]
            # write the 4 Hero critic CIFs (03_collect_results.py records the path of the best-ipTM one)
            for c in hero:
                pc = c.get("complex")
                if pc is not None:
                    (sdir / f"design{i:07d}_r0_{c['critic_name']}.cif").write_text(pc.to_mmcif_string())
            row = {"target": target_id, "design_idx": i, "seed": plan["seed"], "row": 0,
                   "framework": plan["framework"], "binder": vhh, "iptm": iptm,
                   "trajectory_s": round(dt, 3)}
            fh.write(json.dumps(row) + "\n"); fh.flush(); os.fsync(fh.fileno())
            n_emitted += 1
            i += 1
            out_vol.commit()

    # one run_meta file per container; n_emitted counts this container's designs, n_rows this
    # worker's rows across all of them
    total_rows = sum(1 for _ in open(rows_path)) if rows_path.exists() else n_emitted
    (wdir / f"run_meta_{int(loop0)}.json").write_text(json.dumps(
        {"predict_start_epoch": loop0, "predict_end_epoch": time.time(),
         "model_load_s": round(model_load_s, 3), "n_emitted": n_emitted, "n_rows": total_rows,
         "framework_pool_sha256": csv_sha, "framework_sampling": "uniform",
         "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
         "kernel_backend": "fused" if getattr(bd, "TRITON_KERNELS_AVAILABLE", False) else "unfused",
         "compile": bool(getattr(bd, "COMPILE", False))}))
    out_vol.commit()
    return {"run_dir": run_dir, "emitted_this_attempt": n_emitted, "total_rows": total_rows,
            "model_load_s": round(model_load_s, 3)}


@app.local_entrypoint()
def setup_weights():
    """Fill the weights volume. Run once before the first launch; 01_launch.py also calls it per target."""
    for path in stage_weights.remote():
        print(path)


@app.local_entrypoint()
def main(run_id: str, target: str, worker_index: int = 0, budget_s: float = 43200.0,
         phase: str = "benchmark", frameworks_csv: str = ""):
    """Run worker number worker_index for one target (the path of its record); its folder is
    workers/<phase>/<run_id>/<target>-w<worker_index>. The worker index is also the worker's base seed.
    frameworks_csv defaults to the shared pool in common/frameworks."""
    import json
    pool = Path(frameworks_csv) if frameworks_csv else HERE.parent.parent / "common" / "frameworks" / "vhh_frameworks.csv"
    _fws, csv_sha = load_pool(pool)
    record = settings.load_target(target)
    target_id, target_seq = record["target_id"], record["sequence"]
    run_dir = f"workers/{phase}/{run_id}/{target_id}-w{worker_index}"
    print(json.dumps(worker.remote(target_id, target_seq, worker_index, budget_s, run_dir,
                                   Path(pool).read_text(), csv_sha), indent=2))
