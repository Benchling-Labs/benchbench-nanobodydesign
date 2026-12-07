"""Names of a BoltzGen task's files on the runs volume, and the GPU-hour count over a target's tasks.

A task is one `boltzgen run` of 64 designs, in workers/<phase>/<run_id>/<target>/w<kkk>/task-<iii>/.
"""
import glob
import json
import os

DONE = "_shard_meta.json"                                   # written when a task finishes; holds its timings
IFOLD_DIR = "intermediate_designs_inverse_folded"
ALL_CSV = "final_ranked_designs/all_designs_metrics.csv"    # one row per design of the task
AGG_CSV = "aggregate_metrics_analyze.csv"                   # in IFOLD_DIR: per-design metrics, the filter's input
SEQ_PKL = "ca_coords_sequences.pkl.gz"                      # in IFOLD_DIR: id -> designed sequence, the filter's input


def design_id(task_rel: str, boltzgen_id: str) -> str:
    """The design id for BoltzGen's `boltzgen_id` in task `<target>/w<kkk>/task-<iii>`:
    <target>-boltzgen-w<kkk>-t<iii>-<boltzgen_id>."""
    target, worker, task = task_rel.split("/")
    return f"{target}-boltzgen-{worker}-{task.replace('task-', 't')}-{boltzgen_id}"


def cum_hours_by_task(tdir: str) -> dict:
    """{task dir: cumulative GPU-hours} for one target's finished tasks. Tasks are taken in the order
    they ended (ties by path) and their gpu_seconds summed; each worker's first-task model load
    (task 0's model_load_seconds) is subtracted once that task is counted. This is the quantity the
    per-target budget is spent in. Rounded to 4 decimals."""
    metas = []   # (task_dir, ended_utc, gpu_seconds, worker_dir, task_idx, model_load_seconds)
    for mp in glob.glob(f"{tdir}/w*/task-*/{DONE}"):
        try:
            m = json.load(open(mp))
            metas.append((os.path.normpath(os.path.dirname(mp)), m.get("ended_utc") or "",
                          round(float(m.get("gpu_seconds") or 0.0), 1),
                          os.path.normpath(os.path.dirname(os.path.dirname(mp))),
                          int(m.get("task_idx", -1)), float(m.get("model_load_seconds") or 0.0)))
        except Exception:
            pass
    metas.sort(key=lambda x: (x[1], x[0]))
    ml = {w: mls for (_td, _e, _gs, w, ti, mls) in metas if ti == 0}
    raw, ml_avail, out, loaded = 0.0, 0.0, {}, set()
    for td, _end, gs, w, ti, _mls in metas:
        raw += gs
        if ti == 0 and w not in loaded:
            ml_avail += ml.get(w, 0.0); loaded.add(w)
        out[td] = round(round(max(raw - ml_avail, 0.0), 1) / 3600, 4)
    return out


def kept_tasks(tdir: str, max_gpu_hours: float):
    """The task dirs whose cumulative GPU-hours are at most max_gpu_hours, or None (every task) when
    max_gpu_hours is 0 or less."""
    if max_gpu_hours and max_gpu_hours > 0:
        return {td for td, h in cum_hours_by_task(tdir).items() if h <= max_gpu_hours}
    return None
