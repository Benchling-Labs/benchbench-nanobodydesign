"""OpenFold3 cofold of a designed VHH with its target (Modal).

Folds [target chain A + VHH chain B] with OpenFold3 0.5.0 and the OpenBind-0 checkpoint. The target
chain gets its MSA and a template structure; the VHH is single-sequence. Each fold draws 5 diffusion
samples from 1 model seed, and the scores reported are those of the sample with the highest
target-VHH interface ipTM.

This module provides the image, the volumes, the one-time setup and `cofold_batch_impl`; 02_design.py
wraps `cofold_batch_impl` in a GPU function.

  modal run scripts/of3_cofold.py::setup        download the checkpoint

Volumes:
  weights  the checkpoint
  inputs   <target>/{main_msa_colabfold.a3m, main_msa.npz, template.cif}
  work     <work_root>/<design_id>/of3/{scores.json, best sample's model CIF and aggregated scores}
           <work_root>/batches/<batch_id>/   OpenFold3's full output for each run_openfold call
Nothing on the work volume is deleted; OpenFold3's full output is about 18 MB per design.
"""
import hashlib
import json
import os
import pathlib
import sys

import modal

# common/, for settings, when this file is run by itself (setup). Must also evaluate in a Modal
# container, where this file sits directly under /root and settings is shipped beside it.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent.parent / "common"))
import settings  # noqa: E402

OPENFOLD3_VERSION = "0.5.0"
# OpenBind-0. Passed to run_openfold explicitly; it is not OpenFold3's default checkpoint.
OF3_CHECKPOINT = "of3-ob-2025-06-30-174k.pt"
OF3_WEIGHTS_URL = "https://openfold3-data.s3.amazonaws.com/openfold3-parameters/of3-ob-2025-06-30-174k.pt"
OF3_WEIGHTS_SHA256 = "bd43301c011d5f87580d3e8b548658869433e4488399feb03035ba248f8e29e4"
OF3_WEIGHTS_SIZE = 2_287_872_989     # bytes
OF3_WEIGHTS_LICENSE_URL = "https://openfold3-data.s3.amazonaws.com/LICENSE"

WEIGHTS_DIR = "/of3-weights"
MSA_DIR = "/of3-msa"
WORK_DIR = "/of3-work"

app = modal.App("of3-cofold", tags=settings.run_tags("of3"))

weights_vol = modal.Volume.from_name(settings.volume("of3_weights"),
                                     create_if_missing=True, version=2)
msa_vol = modal.Volume.from_name(settings.volume("of3_inputs"),
                                 create_if_missing=True, version=2)
work_vol = modal.Volume.from_name(settings.volume("of3_work"),
                                  create_if_missing=True, version=2)

# NVIDIA PyTorch 25.11 base with openfold3 and pinned biotite and pytorch-lightning. The X11 libraries
# are needed by rdkit. ipsae and pandas are not imported by this module. The second command downloads
# the chemical component dictionary into the image, so no run downloads it.
image = (
    modal.Image.from_registry("nvcr.io/nvidia/pytorch:25.11-py3")
    .apt_install("libx11-6", "libxext6", "libxrender1")
    .run_commands(
        f"pip install --no-cache-dir openfold3=={OPENFOLD3_VERSION} pynvml "
        "biotite==1.7.1 pytorch-lightning==2.6.1 "
        "ipsae==1.0.1 pandas"
    )
    .run_commands(
        "python -c \"import biotite.setup_ccd as sc; "
        "from openfold3.setup_openfold import setup_biotite_ccd; "
        "setup_biotite_ccd(ccd_path=sc.OUTPUT_CCD, force_download=True); "
        "print('CCD baked at', sc.OUTPUT_CCD)\""
    )
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
    .add_local_python_source("settings")
)


@app.function(image=image, volumes={WEIGHTS_DIR: weights_vol}, timeout=60 * 60 * 2, env=settings.container_env())
def download_of3_weights() -> dict:
    """Download the OpenBind-0 checkpoint (public, no account needed) and its licence text into the
    weights volume, checking the checkpoint's size and sha256. A checkpoint already present and
    matching is not downloaded again."""
    import hashlib
    import urllib.request

    def _sha(p):
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for b in iter(lambda: f.read(1 << 20), b""):
                h.update(b)
        return h.hexdigest()

    weights_vol.reload()
    dest = pathlib.Path(f"{WEIGHTS_DIR}/{OF3_CHECKPOINT}")
    if dest.exists() and dest.stat().st_size == OF3_WEIGHTS_SIZE and _sha(dest) == OF3_WEIGHTS_SHA256:
        print(f"EXISTS {OF3_CHECKPOINT} (verified)")
        return {"checkpoint": OF3_CHECKPOINT, "cached": True}
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"DOWNLOAD {OF3_WEIGHTS_URL}")
    urllib.request.urlretrieve(OF3_WEIGHTS_URL, dest)
    sz = dest.stat().st_size
    if sz != OF3_WEIGHTS_SIZE:
        raise RuntimeError(f"size {sz} != expected {OF3_WEIGHTS_SIZE}")
    sha = _sha(dest)
    if sha != OF3_WEIGHTS_SHA256:
        raise RuntimeError(f"sha256 {sha} != expected {OF3_WEIGHTS_SHA256}")
    lic = pathlib.Path(f"{WEIGHTS_DIR}/of3_weights_LICENSE")
    urllib.request.urlretrieve(OF3_WEIGHTS_LICENSE_URL, lic)
    lic_sha = _sha(lic)
    weights_vol.commit()
    print(f"DOWNLOADED {OF3_CHECKPOINT} ({sz} bytes, sha verified); license sha={lic_sha[:12]}")
    return {"checkpoint": OF3_CHECKPOINT, "cached": False, "sha256": sha, "license_sha256": lic_sha}


def _a3m_to_npz(a3m_path: str, npz_path: str) -> dict:
    """Pack an a3m alignment into the .npz that `run_openfold predict` reads as a chain's main MSA
    (it does not read a raw a3m there). The file is np.savez(colabfold_main=<dict>) with
    {msa: (N, L) '<U1', deletion_matrix: (N, L) int64, metadata: (N,) headers}, L = query length.
    Uppercase letters and '-' are alignment columns; lowercase letters are insertions, counted into
    deletion_matrix at the next column. Row 0 is the query."""
    import numpy as np

    headers, seqs = [], []
    with open(a3m_path) as fh:
        for line in fh:
            line = line.rstrip("\n")
            if not line:
                continue
            if line[0] == ">":
                headers.append(line[1:]); seqs.append([])
            else:
                seqs[-1].append(line)
    seqs = ["".join(s) for s in seqs]
    if not seqs:
        raise RuntimeError(f"empty a3m: {a3m_path}")
    msa, dmat = [], []
    for s in seqs:
        aligned, dele, count = [], [], 0
        for ch in s:
            if ch.islower():
                count += 1
            else:  # uppercase match or '-' gap
                aligned.append(ch); dele.append(count); count = 0
        msa.append(aligned); dmat.append(dele)
    L = len(msa[0])
    bad = [i for i, r in enumerate(msa) if len(r) != L]
    if bad:
        raise RuntimeError(f"{a3m_path}: {len(bad)} rows != query length {L} (e.g. {bad[:5]})")
    obj = {"msa": np.array(msa, dtype="<U1"),
           "deletion_matrix": np.array(dmat, dtype=np.int64),
           "metadata": np.array(headers)}
    pathlib.Path(npz_path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(npz_path, colabfold_main=np.array(obj, dtype=object))
    return {"n_seq": len(msa), "n_cols": L, "npz": npz_path}


def stage_target_inputs_impl(target_id: str, a3m: bytes, template_cif: bytes) -> dict:
    """Write one target's MSA and template structure to the inputs volume, and pack the MSA into the
    npz that OpenFold3 reads. Call from a Modal function that mounts msa_vol at MSA_DIR."""
    d = pathlib.Path(f"{MSA_DIR}/{target_id}")
    d.mkdir(parents=True, exist_ok=True)
    (d / "main_msa_colabfold.a3m").write_bytes(a3m)
    (d / "template.cif").write_bytes(template_cif)
    info = _a3m_to_npz(str(d / "main_msa_colabfold.a3m"), str(d / "main_msa.npz"))
    msa_vol.commit()
    return {"target_id": target_id, "n_seq": info["n_seq"], "n_cols": info["n_cols"]}


@app.local_entrypoint()
def setup():
    """One-time setup: download the OpenFold3 weights."""
    print(json.dumps(download_of3_weights.remote()))


def _build_query_json(design_id, target_seq, target_template_cif, binder_seq,
                      target_msa=None, template_chain="A") -> dict:
    """One OpenFold3 query: target chain A with a template structure (and its MSA npz, if given), VHH
    chain B with no MSA path, which OpenFold3 treats as single-sequence."""
    chainA = {"molecule_type": "protein", "chain_ids": "A", "sequence": target_seq,
              "template_cif_paths": [target_template_cif], "template_cif_chain_ids": [template_chain]}
    if target_msa:
        chainA["main_msa_file_paths"] = [target_msa]
    return {
        "queries": {
            design_id: {
                "use_msas": True,
                "chains": [
                    chainA,
                    {"molecule_type": "protein", "chain_ids": "B", "sequence": binder_seq},
                ],
            }
        }
    }


def _chain_pair_value(cpi, c1: str = "A", c2: str = "B"):
    """The value for chain pair (c1, c2) from an OpenFold3 chain-pair field. OpenFold3 0.5.0 writes a
    dict keyed by the string "(A, B)"; a nested dict or a matrix is also accepted."""
    if cpi is None:
        return None
    if isinstance(cpi, dict):
        want = {c1, c2}
        for k, v in cpi.items():
            toks = {t.strip().strip("'\"") for t in str(k).strip("()[]{}").split(",") if t.strip()}
            if toks == want:
                return v
        row = cpi.get(c1)
        return row.get(c2) if isinstance(row, dict) else None
    try:
        return cpi[0][1]
    except Exception:  # noqa: BLE001
        return None


def _pae_metrics(conf_json_path: str, n_target: int, n_binder: int):
    """(interface_min_pae, complex_mean_pae) in Å from a sample's per-token L x L PAE matrix, where the
    target is tokens [0:n_target] and the VHH the rest. interface_min_pae is the smallest PAE between
    any target token and any VHH token, in either direction; complex_mean_pae is the mean of the whole
    matrix. (None, None) if the matrix is missing or not L x L."""
    import numpy as np
    try:
        pae = np.asarray(json.loads(pathlib.Path(conf_json_path).read_text()).get("pae"), dtype=float)
    except Exception as e:  # noqa: BLE001
        print(f"WARN pae read failed {conf_json_path}: {e}"); return None, None
    L = n_target + n_binder
    if pae.ndim != 2 or pae.shape[0] != pae.shape[1] or pae.shape[0] != L:
        print(f"WARN pae shape {getattr(pae, 'shape', None)} != ({L},{L}); skipping"); return None, None
    interface_min = float(min(pae[:n_target, n_target:].min(), pae[n_target:, :n_target].min()))
    complex_mean = float(pae.mean())
    return interface_min, complex_mean


def _parse_confidences(out_dir: str, n_target: int = None, n_binder: int = None):
    """(scores, aggregated-json path) of the best sample under out_dir: the one with the highest
    target-VHH interface ipTM (its ranking score if that is missing). With n_target and n_binder, the
    scores include the interface and whole-complex PAE from that sample's PAE matrix.

    OpenFold3 0.5.0 writes, per sample k of seed N, under <out>/<query>/seed_<N>/:
      <query>_seed_<N>_sample_<k>_confidences_aggregated.json   iptm, ptm, avg_plddt, chain_pair_iptm,
                                                                bespoke_iptm, sample_ranking_score, ...
      <query>_seed_<N>_sample_<k>_confidences.json              plddt, pde, pae (L x L)
      <query>_seed_<N>_sample_<k>_model.cif"""
    import glob

    best = None
    for agg in glob.glob(f"{out_dir}/**/*_confidences_aggregated.json", recursive=True):
        d = json.loads(pathlib.Path(agg).read_text())
        cpi = _chain_pair_value(d.get("chain_pair_iptm"), "A", "B")
        rec = {
            "of3_iptm": d.get("iptm"),
            "of3_chain_pair_iptm": cpi,
            "of3_bespoke_iptm": _chain_pair_value(d.get("bespoke_iptm"), "A", "B"),
            "of3_ptm": d.get("ptm"),
            "of3_ranking_score": d.get("sample_ranking_score"),
            "of3_plddt": d.get("avg_plddt"),
            "of3_interface_pae": None,
            "of3_complex_pae": None,
        }
        key = cpi if cpi is not None else (rec["of3_ranking_score"] if rec["of3_ranking_score"] is not None else -1e9)
        if best is None or key > best[0]:
            best = (key, rec, agg)
    if best is None:
        raise RuntimeError(f"no OF3 confidence files under {out_dir}")
    if n_target and n_binder:
        conf_json = best[2].replace("_confidences_aggregated.json", "_confidences.json")
        imin, cmean = _pae_metrics(conf_json, n_target, n_binder)
        best[1]["of3_interface_pae"] = imin
        best[1]["of3_complex_pae"] = cmean
    return best[1], best[2]


def cofold_batch_impl(items: list) -> list:
    """Cofold a batch of designs in one run_openfold call (one query per design), so the checkpoint
    loads once per batch. Call it from a GPU function that mounts the three volumes at WEIGHTS_DIR,
    MSA_DIR and WORK_DIR.

    Each item is {design_id, target_id, target_seq, binder_seq, work_root (optional)}. work_root is a
    sub-folder of the work volume that keeps runs apart; all items of one call must share it. A design
    that already has a scores.json is not folded again. Returns one record per item: the of3_* scores,
    of3_failed (with of3_error and null scores if its output could not be read) and gpu_seconds, the
    call's wall time divided by the number of designs folded."""
    import shutil
    import subprocess
    import time
    t0 = time.time()
    weights_vol.reload(); msa_vol.reload(); work_vol.reload()

    work = f"{WORK_DIR}/{items[0].get('work_root', '')}".rstrip("/") if items else WORK_DIR
    recs, todo = [], []
    for it in items:
        done = pathlib.Path(f"{work}/{it['design_id']}/of3/scores.json")
        if done.exists():
            try:
                recs.append(json.loads(done.read_text())); continue
            except Exception:  # noqa: BLE001
                pass
        todo.append(it)
    if not todo:
        return recs

    batch_id = hashlib.sha1("".join(sorted(i["design_id"] for i in todo)).encode()).hexdigest()[:12]
    batch_out = f"{work}/batches/{batch_id}"
    os.makedirs(batch_out, exist_ok=True)
    queries = {}
    _npz_cache = {}   # target_id -> its MSA npz
    for it in todo:
        tid = it["target_id"]
        target_template = f"{MSA_DIR}/{tid}/template.cif"
        assert pathlib.Path(target_template).exists(), f"missing target template cif: {target_template}"
        if tid not in _npz_cache:
            target_npz = f"{MSA_DIR}/{tid}/main_msa.npz"
            if not pathlib.Path(target_npz).exists():
                a3m = f"{MSA_DIR}/{tid}/main_msa_colabfold.a3m"
                assert pathlib.Path(a3m).exists(), f"missing target MSA a3m: {a3m}"
                _a3m_to_npz(a3m, target_npz)
            _npz_cache[tid] = target_npz
        q = _build_query_json(it["design_id"], it["target_seq"], target_template, it["binder_seq"],
                              target_msa=_npz_cache[tid])
        queries.update(q["queries"])
    query_json = f"{batch_out}/queries.json"
    pathlib.Path(query_json).write_text(json.dumps({"queries": queries}))

    cmd = [
        "run_openfold", "predict",
        "--query-json", query_json,
        "--use-msa-server=False",
        "--use-templates", "True",
        "--output-dir", batch_out,
        "--inference-ckpt-path", f"{WEIGHTS_DIR}/{OF3_CHECKPOINT}",
        "--num-diffusion-samples", "5",
        "--num-model-seeds", "1",
    ]
    r = subprocess.run(cmd)
    if r.returncode != 0:
        raise RuntimeError(f"run_openfold (batch {batch_id}, n={len(todo)}) exited {r.returncode}")

    batch_wall = time.time() - t0
    per = round(batch_wall / max(len(todo), 1), 1)
    n_fail = 0
    for it in todo:
        did = it["design_id"]
        src = f"{batch_out}/{did}"                      # run_openfold writes <out>/<query_name>/...
        dest = pathlib.Path(f"{work}/{did}/of3"); dest.mkdir(parents=True, exist_ok=True)
        try:
            scores, best_agg = _parse_confidences(src, len(it["target_seq"]), len(it["binder_seq"]))
            best_cif = best_agg.replace("_confidences_aggregated.json", "_model.cif")
            if os.path.exists(best_cif):
                shutil.copy(best_cif, dest / pathlib.Path(best_cif).name)
            shutil.copy(best_agg, dest / pathlib.Path(best_agg).name)
            rec = {"design_id": did, "target_id": it["target_id"], "gpu_seconds": per,
                   "batch_id": batch_id, "batch_n": len(todo), "of3_failed": False, **scores}
        except Exception as e:  # noqa: BLE001  -- this design's output could not be read: flag it
            n_fail += 1
            rec = {"design_id": did, "target_id": it["target_id"], "gpu_seconds": per,
                   "batch_id": batch_id, "batch_n": len(todo), "of3_failed": True,
                   "of3_error": str(e)[:200], "of3_iptm": None, "of3_chain_pair_iptm": None,
                   "of3_ptm": None, "of3_ranking_score": None, "of3_plddt": None, "of3_interface_pae": None,
                   "of3_complex_pae": None, "of3_bespoke_iptm": None}
            print(f"COFOLD_BATCH_FAIL {did}: {str(e)[:160]}")
        (dest / "scores.json").write_text(json.dumps(rec))
        recs.append(rec)
    work_vol.commit()
    print(f"COFOLD_BATCH {batch_id} n={len(todo)} failed={n_fail} wall={batch_wall:.1f}s per_fold={per}s")
    return recs
