"""Modal app for rfd4 design: weights download, input preparation and the design worker.

Runs RFD4-Proteina v0.0.3 (the checkout in ../RFD4-Proteina, see ../README.md) with its VHH recipe
and no hotspots, then refolds every design with its target using OpenFold3
(of3_cofold.py). A worker is a loop that runs on the local machine:
  generate a round of designs on one GPU (one framework per round, drawn uniformly from the pool)
  -> cofold that round on a second GPU -> append the scored designs to the worker's file
until its budget is spent. Generation and cofolding both count against the budget.

Everything for one target lives under workers/<phase>/<run_id>/<target>/ on the runs volume:
inputs/, backbones/ and outputs/shards/<target>-w<k>.jsonl (one file per worker).

  modal run scripts/02_design.py::setup_weights
  modal run scripts/02_design.py::prepare --run-id my-run --target ../common/targets/IL20.json
  modal run scripts/02_design.py::main --run-id my-run --target ../common/targets/IL20.json --worker-index 0 --budget-s 43200
"""
from __future__ import annotations

import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
COMMON = HERE.parent.parent / "common"
sys.path[:0] = [str(HERE), str(COMMON)]

import modal  # noqa: E402

import of3_cofold as of3  # noqa: E402
import settings  # noqa: E402

METHOD = "rfd4"
TOOL = "rfd4-proteina==0.0.3@bc004fe61811"
# The revision pinned by v0.0.3's configs/inference.yaml (hf_ckpt_revision), not the Hugging Face
# repo's latest. Only the model checkpoints are fetched, not container runtimes or refolding envs.
WEIGHTS_REPO = "nvidia/RFD4-Proteina"
WEIGHTS_REVISION = "a06e2509c7033b010fc43614e9fd840303588502"
WEIGHTS_IGNORE = ["runtime/*", "alphafold2/*", "openfold3/*"]
REPO = HERE.parent / "RFD4-Proteina"          # cloned by ../setup.sh; the Docker build context
WEIGHTS_DIR = "/weights"
RESULTS_DIR = "/results"
TARGETS_DIR_IMAGE = "/inputs/targets"         # where prepare_inputs writes the target structure it is given
CHUNK = 128                 # designs per generate round
BATCH_SIZE = 8              # the VHH recipe's default (examples/antibody_design/common.yaml)
BASE_SEED = 42
# OpenFold3 fields copied from the cofold result into each design record
OF3_FIELDS = ("of3_interface_pae", "of3_chain_pair_iptm", "of3_bespoke_iptm", "of3_ptm",
              "of3_complex_pae", "of3_plddt", "of3_ranking_score",
              "of3_failed", "of3_error")

app = modal.App("rfd4", tags=settings.run_tags(METHOD))

weights_vol = modal.Volume.from_name(settings.weights_volume(METHOD), create_if_missing=True, version=2)
results_vol = modal.Volume.from_name(settings.runs_volume(METHOD), create_if_missing=True, version=2)

# The published build: the repo's own Dockerfile (default accelerator cu13), installing from public
# PyPI and the public PyTorch index.
core_image = (
    modal.Image.from_dockerfile(str(REPO / "Dockerfile"), context_dir=str(REPO))
    .env({"PROJECT_ROOT": "/opt/rfd4", "DATA_PATH": WEIGHTS_DIR, "HF_HOME": f"{WEIGHTS_DIR}/hf",
          "HF_HUB_ENABLE_HF_TRANSFER": "1"})
    .pip_install("hf_transfer", "zstandard")
)
# + the VHH recipe (examples/ is excluded from the Docker context) and the target structures
image = (
    core_image
    .add_local_dir(str(REPO / "examples" / "antibody_design"), "/opt/rfd4/examples/antibody_design")
    .add_local_python_source("frameworks", "of3_cofold", "settings")
)
cofold_image = of3.image.add_local_python_source("of3_cofold")


@app.function(image=image, volumes={WEIGHTS_DIR: weights_vol}, timeout=60 * 120, env=settings.container_env())
def stage_weights() -> int:
    """Download the pinned RFD4-Proteina checkpoints (about 11.5 GB) into the weights volume's
    Hugging Face cache, where rfd4-generate looks for them. Files already present are skipped."""
    from huggingface_hub import snapshot_download

    local = snapshot_download(repo_id=WEIGHTS_REPO, revision=WEIGHTS_REVISION, ignore_patterns=WEIGHTS_IGNORE)
    weights_vol.commit()
    return sum(1 for p in pathlib.Path(local).rglob("*") if p.is_file())


@app.function(
    image=cofold_image, gpu="H100!",
    volumes={of3.WEIGHTS_DIR: of3.weights_vol, of3.MSA_DIR: of3.msa_vol, of3.WORK_DIR: of3.work_vol},
    cpu=4, memory=32768, timeout=60 * 60 * 6,
    retries=modal.Retries(max_retries=3, initial_delay=30.0), env=settings.container_env(),
)
def cofold(items: list) -> list:
    """OpenFold3 cofold of a batch of designs with their target (of3_cofold.cofold_batch_impl): the
    target uses its MSA and template structure, the binder is single-sequence."""
    import of3_cofold
    return of3_cofold.cofold_batch_impl(items)


@app.function(image=cofold_image, volumes={of3.MSA_DIR: of3.msa_vol}, cpu=2, memory=8192, timeout=60 * 30,
              env=settings.container_env())
def stage_cofold_inputs(target_id: str, a3m: bytes, template_cif: bytes) -> dict:
    """Write the target's MSA and template structure to the OpenFold3 inputs volume
    (of3_cofold.stage_target_inputs_impl)."""
    import of3_cofold
    return of3_cofold.stage_target_inputs_impl(target_id, a3m, template_cif)


@app.function(image=image, volumes={RESULTS_DIR: results_vol}, timeout=60 * 10, env=settings.container_env())
def read_shard(run_id: str, shard: str) -> dict:
    """What a worker has already saved:
      next_index  number for its next design id; ids given to a round that wrote no design are not reused
      spent_s     GPU seconds it has used, including rounds that wrote no design
      recorded_s  sum of its saved designs' gpu_seconds
      failed_cofold_s  seconds it has waited on cofold calls that failed; not part of spent_s
      seeds       seeds of the rounds that produced designs
    next_index, spent_s and failed_cofold_s come from <shard>.time_used.json. A shard without that
    file gets the number after its highest design id, the sum of its designs' gpu_seconds and 0."""
    results_vol.reload()
    f = pathlib.Path(RESULTS_DIR) / run_id / "outputs" / "shards" / f"{shard}.jsonl"
    recs = []
    for line in f.read_text().splitlines() if f.exists() else []:
        try:
            recs.append(json.loads(line))
        except json.JSONDecodeError:     # blank, or a partial line from a write that was cut short
            if line.strip():
                print(f"WARNING: skipped an undecodable line in {f}", flush=True)
    time_file = f.with_suffix(".time_used.json")
    saved = json.loads(time_file.read_text()) if time_file.exists() else {}
    recorded_s = sum(float(r.get("gpu_seconds", 0) or 0) for r in recs)
    after_highest = max((int(r["design_id"].rsplit("-", 1)[1]) + 1 for r in recs), default=0)
    return {"next_index": int(saved.get("next_index", after_highest)),
            "spent_s": float(saved.get("gpu_seconds", recorded_s)), "recorded_s": recorded_s,
            "failed_cofold_s": float(saved.get("failed_cofold_seconds", 0.0)),
            "seeds": sorted({int(r.get("seed", -1)) for r in recs})}


@app.function(image=image, volumes={RESULTS_DIR: results_vol}, timeout=60 * 10, env=settings.container_env())
def list_inputs(run_id: str, target_id: str) -> list:
    """Stems of the inputs prepare_inputs built for this target (<target>__<framework>)."""
    results_vol.reload()
    return sorted(p.stem for p in (pathlib.Path(RESULTS_DIR) / run_id / "inputs").glob(f"{target_id}__*.cif"))


def _is_enospc(exc) -> bool:
    """True if an exception (or a remote call's error text) reports a full disk or a volume out of
    file slots."""
    s = f"{exc}".lower()
    return ("no space left" in s) or ("errno 28" in s) or ("enospc" in s)


def _drive_worker(run_id, target_id, worker_id, worker_budget_h, examples, chunk, batch_size, base_seed,
                  target_seq, cofold_fn):
    """One worker for one target: a loop of generate rounds, each followed by an OpenFold3 cofold of
    that round, until worker_budget_h hours of GPU time are spent; it stops by itself and does not
    rely on the Modal timeout. Each round draws one framework uniformly at random from `examples`
    (the <target>__<framework> input stems). Seeds and design_ids include worker_id, so workers of
    one target never produce the same seed or id. Returns the worker's stats."""
    import datetime
    import random
    import time

    if not examples:  # no inputs were built for this target
        print(f"WORKER_NOINPUT t={target_id} w={worker_id}: no examples")
        return {"n": 0, "gen_gpu": 0.0, "rounds_attempted": 0, "rounds_failed": 0,
                "n_dropped": 0, "status": "transform_failed"}
    budget_s = worker_budget_h * 3600.0
    spent_s, idx, rnd = 0.0, 0, 0
    # Each design costs its share of the round's generation time (model load included) plus its
    # OpenFold3 cofold; both count against the budget. The wait on a cofold call that failed is
    # kept apart in failed_cofold_s and does not count. est_per_design sizes the next round: 50 s
    # before the first round, then the highest per-design cost of any round so far.
    est_per_design = 50.0
    max_per_design = 0.0
    gen_gpu_total, cofold_gpu_total, n_designs = 0.0, 0.0, 0
    rounds_attempted, rounds_failed, consec_fail, aborted, oom = 0, 0, 0, False, False
    storage_abort = False  # set when a call reports a full disk or volume; the worker stops at once
    dropped = []  # inputs whose generate call failed in a way a retry cannot fix; not drawn again
    now = datetime.datetime.now(datetime.timezone.utc).isoformat()
    MAX_CONSEC_FAIL = 3  # consecutive crashed rounds before the worker stops

    # Resume: the time this worker has already used counts against the budget, design ids continue
    # from the saved number and saved rounds (by seed) are skipped. An empty or absent shard means a
    # fresh start. recorded_s is the part of spent_s already written to designs' gpu_seconds.
    shard = f"{target_id}-w{worker_id}"
    prior = read_shard.remote(run_id, shard)
    spent_s, idx, done_seeds = prior["spent_s"], prior["next_index"], set(prior["seeds"])
    recorded_s, failed_cofold_s = prior["recorded_s"], prior["failed_cofold_s"]
    if idx:
        print(f"RESUME {target_id}-w{worker_id}: prior idx={idx} spent={spent_s:.0f}/{budget_s:.0f}s done_seeds={len(done_seeds)}")

    while True:
        remaining = budget_s - spent_s
        if remaining <= est_per_design:
            break
        if len(dropped) >= len(examples):  # every input has been dropped
            print(f"WORKER_EXHAUSTED t={target_id} w={worker_id}: all {len(examples)} frameworks dropped")
            break
        # Round size: as many designs as the remaining budget covers at est_per_design (rounded
        # down, at least 1), at most `chunk`.
        n_rep = min(chunk, max(1, int(remaining / est_per_design)))
        # One framework per round, drawn uniformly from the whole pool. The draw depends only on
        # base_seed, worker_id and the round number, so a resumed worker repeats the same sequence.
        pick = random.Random(base_seed + worker_id * 100000 + rnd).randrange(len(examples))
        ex = examples[pick]
        fw = ex.split("__", 1)[1]  # stem = <target>__<framework>; target_id has no "__"
        seed = base_seed + worker_id * 100000 + rnd  # each worker has its own seed range
        if ex in dropped:  # this input was dropped earlier; skip the round
            rnd += 1
            continue
        if seed in done_seeds:  # this round's designs are already saved; skip it
            rnd += 1
            continue
        rounds_attempted += 1
        try:
            gen = generate.remote(run_id, target_id, fw, n_rep, min(batch_size, n_rep), seed, example_override=ex)
        except Exception as e:  # noqa: BLE001  -- the generate call crashed after Modal's retries
            if _is_enospc(e):  # full disk or volume: stop now
                aborted = True; storage_abort = True
                print(f"WORKER_STORAGE_ABORT t={target_id} w={worker_id} r={rnd}: ENOSPC on generate — {str(e)[:160]}")
                break
            rounds_failed += 1
            consec_fail += 1
            if "oom" in str(e).lower() or "out of memory" in str(e).lower():
                oom = True
            print(f"ROUND_CRASHED t={target_id} w={worker_id} r={rnd} fw={fw}: {type(e).__name__}: {str(e)[:160]}")
            rnd += 1
            if consec_fail >= MAX_CONSEC_FAIL:
                aborted = True
                print(f"WORKER_ABORT t={target_id} w={worker_id}: {consec_fail} consecutive crashes (oom={oom})")
                break
            continue
        # The generate call's time counts against the budget once it returns, whether or not the
        # round goes on to write designs. It is saved here with the round's first design number, so
        # a worker stopped during the cofold repeats the round with the same design ids.
        gen_gpu_total += gen["gpu_seconds"]
        spent_s += gen["gpu_seconds"]
        append_designs.remote(run_id, [], shard, spent_s, idx, failed_cofold_s)
        # generate reported a failure that would repeat on retry (bad input, transform or validation
        # error): drop this input and carry on with the rest. It does not count as a crash.
        if gen.get("failed") and gen.get("deterministic"):
            if ex not in dropped:
                dropped.append(ex)
            print(f"EXAMPLE_DROPPED t={target_id} w={worker_id} ex={ex} rc={gen.get('returncode')}: "
                  f"{str(gen.get('error'))[:160]}")
            rnd += 1
            continue
        consec_fail = 0
        batch_items = []
        for s in gen["samples"]:
            rel = s.split(f"/{run_id}/", 1)[1]
            did = f"{target_id}-rfd4-w{worker_id}-{idx:06d}"
            # the designed VHH sequence (chain H) comes back with each sample
            batch_items.append({"backbone_cif_rel": rel, "design_id": did, "framework": fw,
                                "seed": seed, "vhh_sequence": gen.get("sequences", {}).get(s)})
            idx += 1
        # Cofold this round's designs with OpenFold3. Its GPU time counts against the budget, and a
        # design is written to the shard only once it has a cofold result.
        cofold_items = [{"design_id": it["design_id"], "target_id": target_id,
                         "target_seq": target_seq, "binder_seq": it["vhh_sequence"], "work_root": run_id}
                        for it in batch_items]
        cofold_start = time.time()
        try:
            cofold_recs = cofold_fn.remote(cofold_items)
        except Exception as e:  # noqa: BLE001  -- the cofold call crashed after Modal's retries
            # The round's designs have no cofold and are not written. The wait on the failed call
            # (retries and container starts included) is saved apart from the time used, with the
            # next design number.
            failed_cofold_s += time.time() - cofold_start
            append_designs.remote(run_id, [], shard, spent_s, idx, failed_cofold_s)
            if _is_enospc(e):  # full disk or volume: stop now
                aborted = True; storage_abort = True
                print(f"WORKER_STORAGE_ABORT t={target_id} w={worker_id} r={rnd}: ENOSPC on cofold — {str(e)[:160]}")
                break
            rounds_failed += 1
            consec_fail += 1
            if "oom" in str(e).lower() or "out of memory" in str(e).lower():
                oom = True
            print(f"COFOLD_ROUND_CRASHED t={target_id} w={worker_id} r={rnd} fw={fw}: {type(e).__name__}: {str(e)[:160]}")
            rnd += 1
            if consec_fail >= MAX_CONSEC_FAIL:
                aborted = True
                print(f"WORKER_ABORT t={target_id} w={worker_id}: {consec_fail} consecutive crashes (oom={oom})")
                break
            continue
        cof_by_id = {r.get("design_id"): r for r in cofold_recs}
        cofold_gpu = float(sum((r.get("gpu_seconds") or 0.0) for r in cofold_recs))
        cofold_gpu_total += cofold_gpu
        round_cost = gen["gpu_seconds"] + cofold_gpu
        spent_s += cofold_gpu
        # time used since the last saved design: this round plus any round before it that wrote none
        per_des_round = (spent_s - recorded_s) / max(len(batch_items), 1)
        if batch_items:
            recorded_s = spent_s
        batch_records = []
        for it in batch_items:
            c = cof_by_id.get(it["design_id"]) or {}
            rec = {
                "method": "rfd4", "target_id": target_id, "design_id": it["design_id"],
                "vhh_sequence": it["vhh_sequence"], "binder_chain": "B",
                "framework": fw, "seed": seed,
                "backbone_cif": f"{run_id}/{it['backbone_cif_rel']}",  # generated complex, a path on the runs volume
                "gpu_seconds": round(per_des_round, 2), "tool_version": TOOL, "created_utc": now,
            }
            for k in OF3_FIELDS:
                rec[k] = c.get(k)
            if not c:                        # no cofold result came back for this design: flag it
                rec["of3_failed"] = True
                rec["of3_error"] = "no cofold rec returned"
            batch_records.append(rec)
        n_designs += len(batch_records)
        # One shard per worker. The worker's total time so far and its next design number are saved
        # with the shard.
        try:
            append_designs.remote(run_id, batch_records, shard, spent_s, idx, failed_cofold_s)
        except Exception as e:  # noqa: BLE001
            if _is_enospc(e):  # full disk or volume: stop now
                aborted = True; storage_abort = True
                print(f"WORKER_STORAGE_ABORT t={target_id} w={worker_id} r={rnd}: ENOSPC on shard write — {str(e)[:160]}")
                break
            raise
        # the next round is sized on the highest per-design cost seen so far
        max_per_design = max(max_per_design, round_cost / max(len(batch_items), 1))
        est_per_design = max_per_design
        rnd += 1
    if storage_abort:
        wstatus = "storage_aborted" if n_designs == 0 else "partial"
    elif n_designs > 0:
        wstatus = "partial" if (rounds_failed > 0 or aborted or dropped) else "ok"
    elif aborted:
        wstatus = "oom_aborted" if oom else "crashed"
    elif dropped:
        wstatus = "transform_failed"  # every input was dropped
    elif rounds_attempted == 0:
        wstatus = "ok"  # the budget was already spent when this call started
    else:
        wstatus = "failed"
    print(f"WORKER_DONE t={target_id} w={worker_id} n={n_designs} status={wstatus} "
          f"dropped={len(dropped)} crashes={rounds_failed} "
          f"spent={spent_s:.0f}/{budget_s:.0f}s (gen={gen_gpu_total:.0f}s cofold={cofold_gpu_total:.0f}s) "
          f"failed_cofold={failed_cofold_s:.0f}s")
    return {"n": n_designs, "gen_gpu": gen_gpu_total, "cofold_gpu": cofold_gpu_total,
            "rounds_attempted": rounds_attempted, "rounds_failed": rounds_failed,
            "n_dropped": len(dropped), "status": wstatus, "gave_up": aborted}


@app.function(image=image, volumes={RESULTS_DIR: results_vol}, timeout=60 * 30, env=settings.container_env())
def prepare_inputs(run_id: str, target_id: str, target_structure: bytes, frameworks_csv: bytes,
                   framework_structures: dict) -> list:
    """No-GPU: build one hotspot-free RFD4 input per framework for `target_id`, at
    /results/<run_id>/inputs/<target>__<framework>.cif. target_structure is the target's mmCIF bytes;
    frameworks_csv is the pool CSV's bytes and
    framework_structures maps <name>.cif to its bytes. Returns the produced stems."""
    import pathlib

    csv_path, structures_dir = "/tmp/frameworks/vhh_frameworks.csv", "/tmp/frameworks/structures"
    pathlib.Path(structures_dir).mkdir(parents=True, exist_ok=True)
    pathlib.Path(csv_path).write_bytes(frameworks_csv)
    for _name, _data in framework_structures.items():
        (pathlib.Path(structures_dir) / _name).write_bytes(_data)

    import numpy as np
    import rfproteina.conditions  # noqa: F401  -- register condition columns before parse
    import frameworks as fwmod
    from atomworks.io import parse
    from atomworks.io.utils.annotator import ensure_annotations
    from atomworks.io.utils.atom_array_plus import (
        as_atom_array_plus,
        concatenate_atom_array_plus,
    )
    from atomworks.io.transforms.atom_array import (
        add_id_and_entity_annotations,
        add_iid_annotations,
    )
    from atomworks.io.utils.io_utils import to_cif_file
    from atomworks.ml.conditions import C_CRD, C_IDX, C_SEQ
    from rfproteina.conditions import C_HOT, C_CRDGRP
    from rfproteina.conditions_reporting import (
        check_index_group_molecule_consistency,
        check_index_group_res_id_gaps,
        run_pipeline_validation,
        sync_index_groups,
    )
    from rfproteina.inference_utils.contig_spec import (
        EXPANDABLE_SEGMENT_RES_ID_SENTINEL,
        apply_contig,
    )
    from rfproteina.utils.parse_presets import ANNOTATED_CIF, DISTILLATION

    results_vol.reload()
    checks = (
        run_pipeline_validation,
        check_index_group_res_id_gaps,
        check_index_group_molecule_consistency,
    )
    out_dir = pathlib.Path(RESULTS_DIR) / run_id / "inputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_target = pathlib.Path(TARGETS_DIR_IMAGE) / f"{target_id}.cif"
    raw_target.parent.mkdir(parents=True, exist_ok=True)
    raw_target.write_bytes(target_structure)

    def _load_target():
        # target chain A: absolute backbone (C_CRD → coord group 0), full sequence, all indexed.
        t = as_atom_array_plus(parse(str(raw_target), config=DISTILLATION)["assemblies"]["1"][0])
        t.chain_id[:] = "A"
        ensure_annotations(t, "is_protein", "is_ligand")
        bb = (
            (t.chain_id == "A") & t.is_protein
            & np.isin(t.atom_name, ["N", "CA", "C", "O"])
            & np.isfinite(t.coord).all(axis=1)
        )
        assert bb.any(), "target has no finite protein backbone"
        C_CRD.set_annotation_from_ground_truth(t, bb)
        C_SEQ.set_annotation_from_ground_truth(t, (t.chain_id == "A"))
        C_IDX.set_annotation(t, np.ones(t.array_length(), dtype=bool))
        return t

    def _framework_chainH(fw):
        # canonical scaffold -> chain-H problem: preserve FR (real), insert fixed native-length
        # expandable segments for the 3 CDRs via the authors' contig machinery, reveal FR sequence.
        scaffold = pathlib.Path(structures_dir) / f"{fw.name}.cif"
        assert scaffold.exists(), f"missing scaffold: {scaffold}"
        arr = as_atom_array_plus(parse(str(scaffold), config=DISTILLATION)["assemblies"]["1"][0])
        chs = list(map(str, np.unique(arr.chain_id)))
        assert len(chs) == 1, f"{fw.name}: scaffold has chains {chs}, expected 1"
        arr.chain_id[:] = "A"
        n_res = fw.n_res
        (c1s, c1e), (c2s, c2e), (c3s, c3e) = fw.cdr_spans
        n1, n2, n3 = fw.cdr_lens
        # Unnamed expandable tokens -> res_name "{n}-{n}" (matches the shipped template schema);
        # seg_min==seg_max==native len pins a FIXED-length CDR (no length sampling).
        toks = [f"A1-{c1s - 1}", f"{n1}", f"A{c1e + 1}-{c2s - 1}", f"{n2}",
                f"A{c2e + 1}-{c3s - 1}", f"{n3}", f"A{c3e + 1}-{n_res}"]
        contig = ", ".join(toks)
        assembled, original_res_id = apply_contig(arr, contig)
        assembled.chain_id[:] = "H"
        if "chain_iid" in assembled.get_annotation_categories():
            assembled.chain_iid[:] = "H"
        sentinel = np.asarray(original_res_id) == EXPANDABLE_SEGMENT_RES_ID_SENTINEL
        # reveal FR real-residue sequence; CDR sentinels stay MASKED (designed)
        C_SEQ.set_annotation_from_ground_truth(assembled, ~sentinel)
        return assembled, contig

    pool = fwmod.load_frameworks(csv_path)

    made, failed = [], []
    for fw in pool:
        stem = f"{target_id}__{fw.name}"
        try:
            tgt = _load_target()
            fwH, contig = _framework_chainH(fw)
            arrays = [tgt, fwH]
            for a in arrays:
                ensure_annotations(a, "is_protein", "is_ligand")
            cond_cols = {
                c for a in arrays for c in a.get_annotation_categories()
                if c.startswith(("mask_", "condition_"))
            }
            for a in arrays:
                ensure_annotations(a, *cond_cols)
            # harmonize expandable-segment columns the other array lacks: fill with the OTHER's
            # modal (non-segment) sentinel — NEVER 0 (a length-0 segment deletes the chain on realize).
            for a, other in [(tgt, fwH), (fwH, tgt)]:
                for cat in set(other.get_annotation_categories()) - set(a.get_annotation_categories()):
                    if "expseg" not in cat.lower():
                        raise ValueError(f"unexpected non-expseg column to harmonize: {cat}")
                    ref = np.asarray(other.get_annotation(cat))
                    vals, counts = np.unique(ref, return_counts=True)
                    sentinel = vals[int(np.argmax(counts))]
                    a.set_annotation(cat, np.full(a.array_length(), sentinel, dtype=ref.dtype))
            combined = concatenate_atom_array_plus(arrays)
            combined = add_id_and_entity_annotations(combined, overwrite=True)
            combined = add_iid_annotations(combined, overwrite=True)
            C_IDX.set_annotation(combined, np.ones(combined.array_length(), dtype=bool))
            # coordinate groups: target backbone = group 0 (absolute, inferred from C_CRD);
            # framework FR real backbone = group 1 (internal, free dock); everything else = -1.
            groups = np.asarray(C_CRDGRP.default_annotation(combined)).astype(int).copy()
            expcols = [c for c in combined.get_annotation_categories() if "expsegmin" in c.lower()]
            expmin = (np.asarray(combined.get_annotation(expcols[0])) if expcols
                      else np.full(combined.array_length(), -1))
            fw_fr_bb = (
                (combined.chain_id == "H")
                & np.isin(combined.atom_name, ["N", "CA", "C", "O"])
                & (expmin == -1)
            )
            groups[fw_fr_bb] = 1
            C_CRDGRP.set_annotation(combined, groups)
            sync_index_groups(combined, preserve_manual_edits=False)

            violations = [m for check in checks for m in check(combined)]
            if violations:
                raise ValueError("validation failed: " + "; ".join(violations))
            if int(C_HOT.mask(combined, default="generate").sum()) != 0:
                raise ValueError("C_HOT is non-empty (expected hotspot-free)")

            out_path = out_dir / f"{stem}.cif"
            to_cif_file(combined, str(out_path), save_standard_annotations=True, chain_disambiguation="chain_iid")
            reloaded = as_atom_array_plus(parse(str(out_path), config=ANNOTATED_CIF)["assemblies"]["1"][0])
            rt = [m for check in checks for m in check(reloaded)]
            if rt:
                raise ValueError("round-trip validation failed: " + "; ".join(rt))
            made.append(stem)
        except Exception as e:  # noqa: BLE001  -- surface per-framework failures, never drop silently
            failed.append({"stem": stem, "err": f"{type(e).__name__}: {str(e)[:240]}"})
            print(f"PREP_HF_FAILED {stem}: {type(e).__name__}: {str(e)[:240]}")

    results_vol.commit()
    print("PREPARED_HF " + json.dumps({"target": target_id, "made": len(made),
                                       "failed": len(failed), "fail_detail": failed[:8]}))
    return made


def _chainH_sequences(cif_paths: list) -> dict:
    """Read the designed VHH sequence (chain H, one-letter) from each generated complex CIF.
    RFD4-Proteina is all-atom and designs the CDR sequence itself, so no inverse folding is run.
    Returns {cif_path: sequence}. Runs inside the `generate` container."""
    import numpy as np
    import rfproteina.conditions  # noqa: F401  -- register condition classes before parse
    import biotite.structure as struc
    from atomworks.io import parse
    from atomworks.io.utils.atom_array_plus import as_atom_array_plus
    from biotite.sequence import ProteinSequence
    from rfproteina.utils.parse_presets import ANNOTATED_CIF

    out = {}
    for cif in cif_paths:
        aa = as_atom_array_plus(parse(cif, config=ANNOTATED_CIF)["assemblies"]["1"][0])
        ca = aa[(aa.chain_id == "H") & (aa.atom_name == "CA") & struc.filter_amino_acids(aa)]
        order = np.argsort(ca.res_id, kind="stable")  # N->C by residue number
        letters, n_unknown = [], 0
        for r in ca.res_name[order]:
            try:
                letters.append(ProteinSequence.convert_letter_3to1(str(r)))
            except Exception:  # noqa: BLE001  -- non-standard residue
                letters.append("X"); n_unknown += 1
        seq = "".join(letters)
        if not seq:
            raise RuntimeError(f"empty chain-H sequence from {cif}")
        if n_unknown:
            print(f"WARN {n_unknown} non-standard chain-H residues in {cif}")
        out[cif] = seq
        print(f"SEQ native chain-H len={len(seq)} from {pathlib.Path(cif).name}")
    return out


@app.function(image=image, volumes={RESULTS_DIR: results_vol}, timeout=60 * 10, env=settings.container_env())
def append_designs(run_id: str, records: list, shard: str, spent_s: float, next_index: int,
                   failed_cofold_s: float) -> int:
    """Append records to one worker's shard file (outputs/shards/<shard>.jsonl) and save the GPU
    seconds the worker has used so far, the number for its next design id and the seconds it has
    waited on failed cofold calls in <shard>.time_used.json. Each worker has its own shard, so
    no two workers write the same file. Records whose design_id is already in the shard are skipped,
    so a repeated call adds nothing. 03_collect_results.py merges the shards."""
    results_vol.reload()
    out = pathlib.Path(RESULTS_DIR) / run_id / "outputs" / "shards"
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"{shard}.jsonl"
    seen = set()
    if f.exists():
        for line in f.read_text().splitlines():
            try:
                seen.add(json.loads(line)["design_id"])
            except Exception:  # noqa: BLE001
                pass
    new = [r for r in records if r.get("design_id") not in seen]
    with open(f, "a") as fh:
        if f.stat().st_size and not f.read_bytes().endswith(b"\n"):
            fh.write("\n")              # end a partial last line, so the next record is its own line
        for r in new:
            fh.write(json.dumps(r) + "\n")
    time_file = f.with_suffix(".time_used.json")
    time_file.with_suffix(".tmp").write_text(json.dumps({
        "gpu_seconds": round(spent_s, 2), "next_index": next_index,
        "failed_cofold_seconds": round(failed_cofold_s, 2)}))
    time_file.with_suffix(".tmp").replace(time_file)
    results_vol.commit()
    print(f"APPENDED {len(new)} to shard {shard} ({len(records) - len(new)} already present)")
    return len(new)


@app.function(
    image=image,
    gpu="H100!",  # "!" means exactly an H100, never a substituted larger GPU
    volumes={WEIGHTS_DIR: weights_vol, RESULTS_DIR: results_vol},
    cpu=2, memory=16384,
    timeout=60 * 60 * 4,  # per attempt
    retries=modal.Retries(max_retries=3, initial_delay=30.0),
    env=settings.container_env(),
)
def generate(
    run_id: str,
    target_id: str,
    framework: str,
    num_replicates: int = 1,
    batch_size: int = 1,
    seed: int = 42,
    example_override: str = "",
) -> dict:
    """Generate VHH designs on one H100: run rfd4-generate with the vhh recipe on one input
    (<target_id>__<framework>), without hotspots and without RFD4's own refolding and metrics. The
    designed complexes land in /results/<run_id>/backbones/<framework>_seed<seed>/inference_samples/.
    Returns the container's wall-clock seconds, the output paths and each design's VHH sequence.
    """
    import os
    import subprocess
    import time

    # The clock starts at function entry, so gpu_seconds covers volume reload, model load and
    # inference.
    t0 = time.time()
    # a warm container keeps its first volume snapshot; reload to see newly built inputs
    results_vol.reload()
    weights_vol.reload()
    inputs_dir = f"{RESULTS_DIR}/{run_id}/inputs"
    out_dir = f"{RESULTS_DIR}/{run_id}/backbones/{framework}_seed{seed}"
    example_id = example_override or f"{target_id}__{framework}"  # annotated CIF stem

    # If this (framework, seed) round's designs are already on the volume from an earlier attempt,
    # return them instead of generating again. unreturned_file holds the seconds of an attempt that
    # generated them but ended before it returned; they are added here, once.
    unreturned_file = pathlib.Path(out_dir) / "unreturned_seconds.json"
    _sr = pathlib.Path(f"{out_dir}/inference_samples")
    _existing = sorted(str(p) for p in _sr.rglob("*_generated.cif")) if _sr.exists() else []
    if len(_existing) >= num_replicates:
        print(f"RESUME generate: {len(_existing)} existing backbones for {example_id} seed{seed}; skipping")
        _samples = _existing[:num_replicates]
        _seqs = _chainH_sequences(_samples)
        _earlier = json.loads(unreturned_file.read_text())["gpu_seconds"] if unreturned_file.exists() else 0.0
        unreturned_file.unlink(missing_ok=True)
        results_vol.commit()
        return {"returncode": 0, "gpu_seconds": round(_earlier + time.time() - t0, 1), "n_samples": len(_samples),
                "out_dir": out_dir, "samples": _samples, "sequences": _seqs}

    env = dict(os.environ, PROJECT_ROOT="/opt/rfd4")
    cmd = [
        "rfd4-generate",
        "--config-path", "/opt/rfd4/examples/antibody_design",
        "--config-name", "vhh",
        f"inputs={inputs_dir}",
        f"subset_to_examples={example_id}",
        f"num_replicates={num_replicates}",
        f"batch_size={batch_size}",
        f"seed={seed}",
        f"out_dir={out_dir}",
        "~metrics",  # skip RFD4's own refolding and metrics
        # No hotspots: turn off SampleNearbyHotspots, which needs a hotspot annotation the inputs do
        # not have. The model places the VHH on the target itself.
        "generation.dataset.sampling_transforms=null",
    ]
    print("RUN " + " ".join(cmd))
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if r.returncode == 0:
        unreturned_file.write_text(json.dumps({"gpu_seconds": round(time.time() - t0, 1)}))
    results_vol.commit()
    if r.returncode != 0:
        # A CUDA or out-of-memory failure raises, so Modal retries the call. Any other non-zero exit
        # (bad input, transform, config or validation error) would repeat on retry, so it is returned
        # as a failure record and the worker drops this input.
        combined = ((r.stdout or "") + "\n" + (r.stderr or "")).lower()
        tail = ((r.stdout or "")[-1500:] + "\n--STDERR--\n" + (r.stderr or "")[-3000:])
        oom_markers = ("out of memory", "outofmemoryerror", "cuda error", "cuda out of memory",
                       "cublas", "cudnn", "device-side assert", "nccl")
        is_oom = any(m in combined for m in oom_markers)
        print(f"GENERATE_FAIL rc={r.returncode} oom={is_oom} example={example_id} seed={seed}\n{tail}")
        if is_oom:
            raise RuntimeError(f"rfd4-generate OOM/crash (rc={r.returncode}): {combined[-200:]}")
        return {
            "failed": True, "deterministic": True, "returncode": r.returncode,
            "error": tail[-800:], "gpu_seconds": round(time.time() - t0, 1),
            "n_samples": 0, "out_dir": out_dir, "samples": [], "sequences": {},
        }
    _samp_root = pathlib.Path(f"{out_dir}/inference_samples")
    samples = sorted(
        str(p) for p in _samp_root.rglob("*_generated.cif")
    ) if _samp_root.exists() else []
    # read each design's VHH sequence (chain H) from the generated complex
    sequences = _chainH_sequences(samples)
    unreturned_file.unlink(missing_ok=True)     # this attempt returns its own seconds below
    results_vol.commit()
    out = {
        "returncode": r.returncode,
        "gpu_seconds": round(time.time() - t0, 1),
        "n_samples": len(samples),
        "out_dir": out_dir,
        "samples": samples,
        "sequences": sequences,
    }
    print("GENERATE " + json.dumps({k: v for k, v in out.items() if k != "sequences"}))
    return out


def _frameworks(frameworks_csv: str, structures_dir: str):
    """(pool CSV bytes, {<name>.cif: bytes}) for the given paths, defaulting to common/frameworks."""
    import frameworks as fwmod
    csv_path = pathlib.Path(frameworks_csv) if frameworks_csv else COMMON / "frameworks" / "vhh_frameworks.csv"
    cif_dir = pathlib.Path(structures_dir) if structures_dir else COMMON / "frameworks" / "structures"
    return csv_path.read_bytes(), {f"{fw.name}.cif": (cif_dir / f"{fw.name}.cif").read_bytes()
                                   for fw in fwmod.load_frameworks(str(csv_path))}


@app.local_entrypoint()
def setup_weights():
    """Fill the weights volume. Run once before the first launch; 01_launch.py also calls it per target."""
    print(f"{stage_weights.remote()} checkpoint files in the weights volume")


@app.local_entrypoint()
def prepare(run_id: str, target: str, phase: str = "benchmark", frameworks_csv: str = "",
            structures_dir: str = ""):
    """Per-target step before any worker starts, for one target (the path of its record): write its
    MSA and template to the OpenFold3 inputs volume, then build the RFD4 inputs (one per framework).
    frameworks_csv and structures_dir default to common/frameworks."""
    record = settings.load_target(target)
    target_id, files = record["target_id"], record["files"]
    print(json.dumps(stage_cofold_inputs.remote(target_id, files["msa"].read_bytes(),
                                                files["template"].read_bytes())))
    csv_bytes, structures = _frameworks(frameworks_csv, structures_dir)
    made = prepare_inputs.remote(f"workers/{phase}/{run_id}/{target_id}", target_id,
                                 files["structure"].read_bytes(), csv_bytes, structures)
    print(f"{target_id}: {len(made)} inputs built")
    if len(made) != len(structures):
        raise SystemExit(f"{target_id}: inputs built for {len(made)} of {len(structures)} frameworks")


@app.local_entrypoint()
def main(run_id: str, target: str, worker_index: int = 0, budget_s: float = 43200.0,
         phase: str = "benchmark"):
    """Run worker number worker_index for one target (the path of its record) after `prepare`. The
    worker's saved designs count against budget_s, so a relaunched worker runs only what is left."""
    record = settings.load_target(target)
    target_id, target_seq = record["target_id"], record["target_chains"]["A"]["sequence"]
    run_root = f"workers/{phase}/{run_id}/{target_id}"
    stats = _drive_worker(run_root, target_id, worker_index, budget_s / 3600.0, list_inputs.remote(run_root, target_id),
                          CHUNK, BATCH_SIZE, BASE_SEED, target_seq, cofold)
    print(json.dumps(stats, indent=2))
    # gave_up: the worker stopped before its budget (crashed rounds in a row, or a full disk)
    if stats["status"] not in ("ok", "partial") or stats["gave_up"]:
        raise SystemExit(f"worker {target_id}-w{worker_index} ended with status {stats['status']}"
                         + (" before its budget was used" if stats["gave_up"] else ""))
