"""mBER VHH-design worker: one process per trajectory, under a time budget.

  - run_timeboxed_worker   : starts one child process per trajectory until the worker's design +
                             evaluation time reaches its budget; keeps the clock files.
  - _run_single_trajectory : the child. Draws a framework, runs mBER's Template, Trajectory and
                             Evaluation modules once with their default configs, and appends every
                             scored design to designs.jsonl with a passed_gate flag.

A trajectory's design and evaluation models do not fit on one 80 GiB GPU together, so the child
deletes the design model's JAX arrays before building the evaluation model, and exits when the
trajectory is done, which frees the GPU for the next one.
"""
from __future__ import annotations

import csv
import io
import json
import os
import random
import subprocess
import sys
import time
from datetime import datetime, timezone


CDR_MARKERS = ("<cdrh1>", "<cdrh2>", "<cdrh3>")


def _f(x):
    return float(x) if x is not None else None


def _gpu_mem_used_gb():
    """GPU memory in use in GiB, from nvidia-smi (JAX and torch together); -1.0 if it cannot be read."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout.strip().splitlines()[0]
        return round(float(out) / 1024.0, 2)
    except Exception:
        return -1.0


def build_masked(row: dict) -> str:
    """mBER's masked binder sequence for one framework row: the row's `sequence` with each <cdrhN>
    marker replaced by cdrhN_len '*' (designed) positions."""
    s = row["sequence"]
    for n in (1, 2, 3):
        n_pos = int(row[f"cdrh{n}_len"])
        s = s.replace(f"<cdrh{n}>", "*" * n_pos)
    if any(m in s for m in CDR_MARKERS) or "<" in s:
        raise ValueError(f"unresolved CDR marker in framework {row.get('name')}: {s}")
    return s


def load_frameworks(csv_text: str) -> list[dict]:
    """The framework pool CSV text as [{name, masked, row}, ...]."""
    rows = list(csv.DictReader(io.StringIO(csv_text)))
    if not rows:
        raise ValueError("empty frameworks CSV")
    fws = []
    for r in rows:
        fws.append({"name": r["name"], "masked": build_masked(r), "row": r})
    return fws


def _count_existing(jsonl_path: str) -> int:
    if not os.path.exists(jsonl_path):
        return 0
    with open(jsonl_path) as f:
        return sum(1 for _ in f)


# ---------------------------------------------------------------------------
# CHILD: one trajectory in its own process.
# ---------------------------------------------------------------------------
def _run_single_trajectory(*, target_id: str, pdb_path: str, frameworks_csv_text: str, worker: int, seed: int,
                           out_prefix: str, min_iptm: float, min_plddt: float, tool_version: str,
                           af_params_dir: str) -> dict:
    """Run one mBER trajectory and append every scored design to <out_prefix>/designs.jsonl, with its
    structure in <out_prefix>/structures/. Returns a summary; productive_s is the time spent inside
    TrajectoryModule.run and EvaluationModule.run."""
    import numpy as np
    # ColabDesign's trajectory animation calls matplotlib.cm.get_cmap, which matplotlib 3.9 removed.
    import matplotlib.cm
    import matplotlib.pyplot as _plt
    if not hasattr(matplotlib.cm, "get_cmap"):
        matplotlib.cm.get_cmap = _plt.get_cmap
    from mber_protocols.stable.VHH_binder_design.config import (
        TemplateConfig, ModelConfig, LossConfig, TrajectoryConfig,
        EnvironmentConfig, EvaluationConfig,
    )
    from mber_protocols.stable.VHH_binder_design.template import TemplateModule
    from mber_protocols.stable.VHH_binder_design.trajectory import TrajectoryModule
    from mber_protocols.stable.VHH_binder_design.evaluation import EvaluationModule
    from mber_protocols.stable.VHH_binder_design.state import DesignState, TemplateData

    os.makedirs(out_prefix, exist_ok=True)
    struct_dir = os.path.join(out_prefix, "structures")
    os.makedirs(struct_dir, exist_ok=True)
    jsonl_path = os.path.join(out_prefix, "designs.jsonl")

    frameworks = load_frameworks(frameworks_csv_text)
    # mBER draws its own trajectory seed from numpy's global generator. The framework is drawn
    # uniformly from the pool, seeded by target and trajectory seed.
    np.random.seed(seed)
    fw = random.Random(f"{target_id}:{seed}").choice(frameworks)

    # mBER's default VHH configs. af_params_dir must be absolute: ColabDesign does not expand "~".
    tmpl_cfg, model_cfg, loss_cfg = TemplateConfig(), ModelConfig(), LossConfig()
    traj_cfg, eval_cfg = TrajectoryConfig(), EvaluationConfig()
    env_cfg = EnvironmentConfig(af_params_dir=af_params_dir)

    tm = TemplateModule(tmpl_cfg, env_cfg)
    tr = TrajectoryModule(model_cfg, loss_cfg, traj_cfg, env_cfg)
    ev = EvaluationModule(model_cfg, loss_cfg, eval_cfg, env_cfg)

    # A new DesignState per trajectory: target chain A, the drawn framework as the masked binder,
    # no hotspot, and no seed (mBER draws it).
    state = DesignState(template_data=TemplateData(
        target_id=pdb_path,
        target_name=target_id,
        masked_binder_seq=fw["masked"],
        region="A",
        target_hotspot_residues=None,
    ))

    # dt, the time counted against the budget, covers TrajectoryModule.run and EvaluationModule.run
    # only; module setup (weight load, compile), template preparation and teardown are not counted.
    tm.setup(state); state = tm.run(state); tm.teardown(state)
    tr.setup(state)
    _t = time.time(); state = tr.run(state); dt = time.time() - _t; tr.teardown(state)

    # Free the GPU before the evaluation model is built: the design and evaluation AF2-Multimer
    # models do not fit on one 80 GiB card together. The live JAX arrays are deleted directly.
    import gc
    import jax
    import torch
    _m_before = _gpu_mem_used_gb()
    del tm, tr
    _freed = 0
    try:
        for _a in jax.live_arrays():
            try:
                _a.delete(); _freed += 1
            except Exception:
                pass
    except AttributeError:
        pass
    gc.collect(); torch.cuda.empty_cache()
    print(f"[worker] freed GPU before eval: {_m_before} -> {_gpu_mem_used_gb()} GiB "
          f"(deleted {_freed} jax arrays)", flush=True)

    ev.setup(state)
    _t = time.time(); state = ev.run(state); dt += time.time() - _t; ev.teardown(state)

    used_seed = getattr(state.trajectory_data, "seed", None)
    traj_name = getattr(state.trajectory_data, "trajectory_name", None) or f"{target_id}_{seed:05d}"

    binders = getattr(state.evaluation_data, "binders", None) or []
    # Every binder with an iPTM and a pLDDT is recorded; passed_gate says whether it clears mBER's
    # accept gate.
    recorded = []
    n_passed_gate = 0
    for idx, b in enumerate(binders):
        iptm, plddt = getattr(b, "i_ptm", None), getattr(b, "plddt", None)
        if iptm is None or plddt is None:
            continue
        passed = bool(float(iptm) >= min_iptm and float(plddt) >= min_plddt)
        n_passed_gate += int(passed)
        recorded.append((idx, b, passed))

    # Count this trajectory's time and number in the clock before any of its designs is written, so
    # a worker restarted from here on neither repeats the trajectory nor leaves its time out.
    _ck = _read_clock(out_prefix)
    if _ck:
        _write_clock(out_prefix, _ck["consumed_seconds"], _ck["harvested_seconds"] + dt,
                     _ck["trajectories_attempted"] + 1)

    # A design's number is its row in the worker's designs.jsonl, so ids and structure files are
    # never reused.
    if os.path.exists(jsonl_path) and os.path.getsize(jsonl_path):
        with open(jsonl_path, "rb+") as f:      # end a partial last line, so the next record is its own line
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b"\n":
                f.write(b"\n")
    n_before = _count_existing(jsonl_path)
    n_written = 0
    last_rec_utc = None
    iptm_scores = []
    for idx, b, passed in recorded:
        design_id = f"{target_id}-mber-w{worker}-{n_before + n_written:06d}"
        pdbtxt = getattr(b, "relaxed_pdb", None) or getattr(b, "complex_pdb", None)
        struct_path = None
        if pdbtxt:
            struct_path = os.path.join(struct_dir, f"{design_id}.pdb")
            with open(struct_path, "w") as f:
                f.write(pdbtxt)
        rec = {
            "method": "mber",
            "target_id": target_id,
            "design_id": design_id,
            "vhh_sequence": getattr(b, "binder_seq", None),
            "binder_chain": "B",
            "framework": fw["name"],
            "seed": used_seed,
            "trajectory": traj_name,
            "trajectory_seed": seed,
            "binder_index": idx,
            # mBER's scores from its evaluation refold; pae and i_pae are scalars
            "method_confidence": {
                "iptm": _f(getattr(b, "i_ptm", None)), "plddt": _f(getattr(b, "plddt", None)),
                "ptm": _f(getattr(b, "ptm", None)),
                "pae": _f(getattr(b, "pae", None)), "i_pae": _f(getattr(b, "i_pae", None)),
                "seq_ent": _f(getattr(b, "seq_ent", None)),
                "unrelaxed_energy": _f(getattr(b, "unrelaxed_energy", None)),
                "relaxed_energy": _f(getattr(b, "relaxed_energy", None)),
                "relax_rmsd": _f(getattr(b, "relax_rmsd", None)),
            },
            "passed_gate": passed,
            # the complex as a PDB file (relaxed if mBER relaxed it): target chain A, binder chain B
            "backbone_cif": struct_path,
            "gpu_seconds": dt / max(1, len(recorded)),
            "tool_version": tool_version,
            "created_utc": datetime.now(timezone.utc).isoformat(),
        }
        with open(jsonl_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        n_written += 1
        last_rec_utc = rec["created_utc"]
        iptm_scores.append(_f(getattr(b, "i_ptm", None)))

    return {
        "framework": fw["name"],
        "seed": seed,
        "used_seed": used_seed,
        "productive_s": round(dt, 2),
        "n_recorded": n_written,
        "n_passed_gate": n_passed_gate,
        "n_binders": len(binders),
        "last_accept_utc": last_rec_utc,
        "gpu_mem_used_gb": _gpu_mem_used_gb(),
        "iptm_scores": iptm_scores,
    }


CLOCK_NAMES = ("clock.json", "clock.1.json")


def _clock_records(out_prefix: str) -> list:
    """The record in each clock file, in CLOCK_NAMES order; None for a file that is absent or cannot
    be read."""
    records = []
    for name in CLOCK_NAMES:
        try:
            ck = json.load(open(os.path.join(out_prefix, name)))
            records.append({"consumed_seconds": float(ck["consumed_seconds"]),
                            "harvested_seconds": float(ck["harvested_seconds"]),
                            "trajectories_attempted": int(ck["trajectories_attempted"])})
        except (OSError, ValueError, KeyError, TypeError):
            records.append(None)
    return records


def _clock_order(ck) -> tuple:
    """Sort key of a clock record: later records sort higher, an unreadable one lowest."""
    if ck is None:
        return (-1, -1.0, -1.0)
    return (ck["trajectories_attempted"], ck["harvested_seconds"], ck["consumed_seconds"])


def _clock_exists(out_prefix: str) -> bool:
    """True if either clock file is in out_prefix."""
    return any(os.path.exists(os.path.join(out_prefix, name)) for name in CLOCK_NAMES)


def _read_clock(out_prefix: str):
    """The latest clock record that can be read; None if there is none."""
    return max(_clock_records(out_prefix), key=_clock_order)


def _write_clock(out_prefix: str, wall_s: float, used_s: float, n_traj: int) -> None:
    """Write a clock record to the clock file that does not hold the latest one, under a temporary
    name that is then renamed."""
    records = _clock_records(out_prefix)
    name = CLOCK_NAMES[0] if _clock_order(records[0]) <= _clock_order(records[1]) else CLOCK_NAMES[1]
    dst = os.path.join(out_prefix, name)
    with open(dst + ".tmp", "w") as f:
        json.dump({"consumed_seconds": round(wall_s, 1), "harvested_seconds": round(used_s, 1),
                   "trajectories_attempted": n_traj}, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(dst + ".tmp", dst)


# ---------------------------------------------------------------------------
# WORKER: one child process per trajectory, until the worker's design + evaluation time reaches
# its budget.
# ---------------------------------------------------------------------------
def run_timeboxed_worker(
    *,
    target_id: str,
    pdb_text: str,
    frameworks_csv_text: str,
    out_prefix: str,
    budget_seconds: float,
    min_iptm: float,
    min_plddt: float,
    worker: int,
    seed: int,
    tool_version: str,
    af_params_dir: str,
    commit_cb=None,
    cache_commit_cb=None,
) -> dict:
    """Start one child process per trajectory while the design + evaluation time used is below
    budget_seconds; the trajectory that crosses the budget finishes. Each child adds its time and
    its trajectory to the clock before it writes its designs, and a retried worker continues from
    there."""
    os.makedirs(out_prefix, exist_ok=True)
    pdb_path = os.path.join(out_prefix, f"{target_id}.pdb")
    with open(pdb_path, "w") as f:
        f.write(pdb_text)
    fw_path = os.path.join(out_prefix, "frameworks.csv")
    with open(fw_path, "w") as f:
        f.write(frameworks_csv_text)
    jsonl_path = os.path.join(out_prefix, "designs.jsonl")
    result_path = os.path.join(out_prefix, "child_result.json")

    # The clock: design + evaluation seconds, wall-clock seconds and trajectories from earlier
    # attempts. It is written when the worker first starts, so a folder with designs always has one;
    # a clock that cannot be read raises.
    used, wall_before, n_traj = 0.0, 0.0, 0
    _ck = _read_clock(out_prefix)
    if _ck:
        used, wall_before, n_traj = _ck["harvested_seconds"], _ck["consumed_seconds"], _ck["trajectories_attempted"]
    elif _clock_exists(out_prefix) or _count_existing(jsonl_path):
        raise RuntimeError(f"{out_prefix} has designs or clock files but no clock that can be read; "
                           "not restarting its budget from zero")
    else:
        _write_clock(out_prefix, wall_before, used, n_traj)

    worker_start = time.time()
    n_accept = _count_existing(jsonl_path)
    consec_fail = 0
    n_fail = 0
    n_passed_total = 0

    while used < budget_seconds:
        # The trajectory seed never repeats within a worker: n_traj counts failed trajectories too and
        # continues across attempts.
        traj_seed = seed * 100000 + n_traj
        if os.path.exists(result_path):
            os.remove(result_path)

        cmd = [
            sys.executable, os.path.abspath(__file__), "--child",
            "--target-id", target_id,
            "--pdb-path", pdb_path,
            "--frameworks-csv", fw_path,
            "--worker", str(worker),
            "--seed", str(traj_seed),
            "--out-prefix", out_prefix,
            "--min-iptm", str(min_iptm),
            "--min-plddt", str(min_plddt),
            "--tool-version", tool_version,
            "--af-params-dir", af_params_dir,
            "--result-path", result_path,
        ]
        t0 = time.time()
        proc = subprocess.run(cmd)
        wall = time.time() - t0
        _ck = _read_clock(out_prefix)
        if _ck["trajectories_attempted"] > n_traj:     # the child counted itself
            used, n_traj = _ck["harvested_seconds"], _ck["trajectories_attempted"]
        else:   # it stopped before that: its number is used up, so the next one has a new seed
            n_traj += 1

        if proc.returncode != 0 or not os.path.exists(result_path):
            consec_fail += 1
            n_fail += 1
            _write_clock(out_prefix, wall_before + (time.time() - worker_start), used, n_traj)
            print(f"[worker] child trajectory FAILED rc={proc.returncode} seed={traj_seed} "
                  f"wall={wall:.0f}s consec_fail={consec_fail}", flush=True)
            # Three failures in a row stop the worker attempt.
            if consec_fail >= 3:
                raise RuntimeError(f"{consec_fail} consecutive child-trajectory failures (last rc="
                                   f"{proc.returncode}) — aborting worker {seed}")
            continue
        consec_fail = 0

        try:
            res = json.load(open(result_path))
        except Exception as e:
            consec_fail += 1
            n_fail += 1
            _write_clock(out_prefix, wall_before + (time.time() - worker_start), used, n_traj)
            print(f"[worker] unreadable child result seed={traj_seed}: {e}", flush=True)
            if consec_fail >= 3:
                raise
            continue

        n_accept = _count_existing(jsonl_path)
        prod = float(res.get("productive_s") or 0.0)
        n_passed_total += int(res.get("n_passed_gate") or 0)
        wall_total = wall_before + (time.time() - worker_start)
        print(f"[worker] traj={n_traj} fw={res.get('framework')} recorded_this={res.get('n_recorded')} "
              f"passed_gate_this={res.get('n_passed_gate')} designs_total={n_accept} "
              f"gate_passed_total={n_passed_total} productive_s={round(prod,0)} wall_s={round(wall,0)} "
              f"gpu_mem_used_gb={res.get('gpu_mem_used_gb', -1.0)} "
              f"used_s={round(used,0)}/{round(budget_seconds,0)} (wall={round(wall_total,0)})",
              flush=True)

        _write_clock(out_prefix, wall_total, used, n_traj)
        if commit_cb:
            commit_cb()
        if cache_commit_cb:
            try:
                cache_commit_cb()
            except Exception:
                pass

    return {
        "target_id": target_id,
        "worker_seed": seed,
        "n_trajectories": n_traj,
        "n_trajectories_failed": n_fail,
        "n_accepted_total": n_accept,
        "used_s": round(used, 1),
        "elapsed_s": round(wall_before + (time.time() - worker_start), 1),
        "budget_s": budget_seconds,
        "jsonl": jsonl_path,
    }


def _child_main(argv) -> int:
    """Run one trajectory and write its summary to --result-path. Started by run_timeboxed_worker as
    `python worker.py --child ...`."""
    import argparse
    ap = argparse.ArgumentParser("mber-trajectory-child")
    ap.add_argument("--child", action="store_true")
    ap.add_argument("--target-id", required=True)
    ap.add_argument("--pdb-path", required=True)
    ap.add_argument("--frameworks-csv", required=True)
    ap.add_argument("--worker", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out-prefix", required=True)
    ap.add_argument("--min-iptm", type=float, required=True)
    ap.add_argument("--min-plddt", type=float, required=True)
    ap.add_argument("--tool-version", required=True)
    ap.add_argument("--af-params-dir", required=True)
    ap.add_argument("--result-path", required=True)
    a = ap.parse_args(argv)

    with open(a.frameworks_csv) as f:
        frameworks_csv_text = f.read()
    result = _run_single_trajectory(
        target_id=a.target_id, pdb_path=a.pdb_path, frameworks_csv_text=frameworks_csv_text,
        worker=a.worker, seed=a.seed, out_prefix=a.out_prefix, min_iptm=a.min_iptm, min_plddt=a.min_plddt,
        tool_version=a.tool_version, af_params_dir=a.af_params_dir,
    )
    with open(a.result_path, "w") as f:
        json.dump(result, f)
    return 0


if __name__ == "__main__":
    if "--child" in sys.argv[1:]:
        sys.exit(_child_main(sys.argv[1:]))
    sys.exit("worker.py is started by scripts/02_design.py, or with --child for one trajectory.")
