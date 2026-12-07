"""Launch the germinal design run for one target.

    python scripts/01_launch.py --target ../common/targets/PDL1.json --run-id <id> \\
      [--gpu-hours-per-target 192] [--n-workers 16] [--lowered-gate] [--phase benchmark] [--dry-run]

Stages the Protenix weights, writes the target's inputs, runs --n-workers GPU workers side by side
(scripts/02_design.py, each with a budget of gpu-hours-per-target / n-workers), relaunches a worker that
crashes, collects the results (scripts/03_collect_results.py) and writes a run manifest. --lowered-gate
is described in 02_design.py::run_design. One target per call; ../launch_all.sh runs every target. Names and paths come from common/config.yaml
(read by common/settings.py).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

METHOD_DIR = Path(__file__).resolve().parents[1]
COMMON = METHOD_DIR.parent / "common"
sys.path[:0] = [str(METHOD_DIR / "scripts"), str(COMMON)]
import frameworks  # noqa: E402
import settings  # noqa: E402
import workers  # noqa: E402

METHOD = "germinal"
TOOL_VERSION = "germinal@1e1c1a5"
OOM_TEXT = "GPU out of memory"     # printed by 02_design.py::main when a worker stops on it


def preflight(target: dict, frameworks_csv: Path, structures_dir: Path) -> dict:
    """Check the Germinal checkout, the framework pool and the target's inputs. Exits with a message
    on a problem; returns facts for the run manifest."""
    if not (METHOD_DIR / "germinal-upstream" / "run_germinal.py").is_file():
        sys.exit(f"no Germinal checkout at {METHOD_DIR / 'germinal-upstream'}; run ./setup.sh")
    pool = frameworks.load_frameworks(frameworks_csv, structures_dir)
    missing = [fw["name"] for fw in pool if not Path(fw["cif"]).exists()]
    if missing:
        sys.exit(f"no structure in {structures_dir} for frameworks: {missing}")
    if not (target["files"]["msa"] and target["files"]["msa"].is_file()):
        sys.exit(f"{target['target_id']}: the record names no MSA file, or the file is missing")
    return {"frameworks_csv": str(frameworks_csv), "n_frameworks": len(pool)}


def plan_after_attempt(rc: int, attempt: int, max_attempts: int, oom: bool) -> tuple[str, str]:
    """What to do after a worker attempt → (action, status); action is done, relaunch or abort.
    rc==0 means the worker stopped cleanly at its budget. A crash relaunches unless the worker ran
    out of GPU memory or has reached max_attempts; then it aborts. A relaunched worker with no budget
    left stops by itself."""
    if rc == 0:
        return "done", "ok"
    if oom or attempt >= max_attempts:
        return "abort", "failed"
    return "relaunch", "crashed"


def run_worker(run_id: str, phase: str, target: str, k: int, budget_s: float,
               workdir: Path, max_attempts: int, lowered_gate: bool) -> dict:
    """Run worker k as a blocking `modal run scripts/02_design.py::main`, logging to
    <workdir>/<target>-w<k>.log. A crashed worker is relaunched with the same budget (the worker counts
    time used against it), for at most max_attempts attempts."""
    name = f"{target}-w{k}"
    log = workdir / f"{name}.log"
    cmd = ["modal", "run", "scripts/02_design.py::main", "--run-id", run_id, "--phase", phase,
           "--target-id", target, "--worker-index", str(k), "--budget-s", f"{budget_s:.1f}"]
    if lowered_gate:
        cmd.append("--lowered-gate")
    rc, attempt, oom = -1, 0, False
    for attempt in range(1, max_attempts + 1):
        start = log.stat().st_size if log.exists() else 0      # the log is kept across attempts
        with open(log, "a") as fh:
            rc = workers.run(cmd, METHOD_DIR, fh)
        oom = rc != 0 and OOM_TEXT.encode() in log.read_bytes()[start:]
        action, status = plan_after_attempt(rc, attempt, max_attempts, oom)
        print(f"[{name}] attempt {attempt}: rc={rc} -> {action} ({status})", flush=True)
        if action != "relaunch" or workers.stopping.is_set():
            break
    return {"worker": name, "survived": rc == 0, "attempts": attempt, "oom": oom}


def collect_results(run_id: str, phase: str, target: str) -> dict:
    """Run scripts/03_collect_results.py::collect on Modal and return its receipt
    {verified, per_target: {target: {designs, ...}}}."""
    cmd = ["modal", "run", "scripts/03_collect_results.py::collect", "--phase", phase, "--run-id", run_id,
           "--targets", target]
    r = subprocess.run(cmd, cwd=METHOD_DIR, capture_output=True, text=True)
    line = next((l for l in r.stdout.splitlines() if l.startswith("RECEIPT ")), None)
    if not line:
        sys.exit(f"collect_results failed (exit {r.returncode}); output tail:\n{(r.stdout + r.stderr)[-3000:]}")
    return json.loads(line[len("RECEIPT "):])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", required=True, type=Path,
                    help="path to a target record, e.g. ../common/targets/PDL1.json")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--gpu-hours-per-target", type=float, default=192.0)
    ap.add_argument("--n-workers", type=int, default=16,
                    help="parallel workers; budget/worker must stay under Modal's 24 h limit")
    ap.add_argument("--lowered-gate", action="store_true",
                    help="zero the per-trajectory thresholds and drop three initial filters")
    ap.add_argument("--phase", default="benchmark", help="results sub-folder and Modal tag")
    ap.add_argument("--frameworks-csv", type=Path, default=COMMON / "frameworks" / "vhh_frameworks.csv",
                    help="framework pool CSV; default is common/frameworks/vhh_frameworks.csv")
    ap.add_argument("--structures-dir", type=Path, default=COMMON / "frameworks" / "structures",
                    help="folder of <framework name>.cif structures for the pool")
    ap.add_argument("--dry-run", action="store_true", help="check inputs and print the plan; start nothing")
    ap.add_argument("--workdir", default=settings.WORKDIR, help="local worker logs")
    ap.add_argument("--out-dir", default=settings.OUTDIR, help="local run manifests")
    ap.add_argument("--max-attempts", type=int, default=3, help="attempts per worker before it is abandoned")
    a = ap.parse_args()
    record = settings.load_target(a.target)     # exits if the record or its structure is not usable
    target, record_path = record["target_id"], str(a.target.resolve())

    budget_s = a.gpu_hours_per_target * 3600.0 / a.n_workers
    if budget_s > 23.5 * 3600:
        sys.exit(f"per-worker budget {budget_s / 3600:.1f} h exceeds Modal's 24 h limit; raise --n-workers")
    # read by 02_design.py / 03_collect_results.py at import to tag their Modal apps
    os.environ[settings.PREFIX + "PHASE"] = a.phase
    os.environ[settings.PREFIX + "TARGET"] = target
    os.environ[settings.PREFIX + "RUN_ID"] = a.run_id

    plan = {"method": METHOD, "target": target, "run_id": a.run_id, "phase": a.phase,
            "tool_version": TOOL_VERSION, "gpu_hours_per_target": a.gpu_hours_per_target,
            "n_workers": a.n_workers, "budget_hours_per_worker": round(budget_s / 3600, 2),
            "lowered_gate": a.lowered_gate,
            **preflight(record, a.frameworks_csv, a.structures_dir)}
    print(json.dumps(plan, indent=2), flush=True)
    if a.dry_run:
        print("DRY-RUN: inputs OK; nothing started.", flush=True)
        return

    workdir = (METHOD_DIR / a.workdir).resolve() / a.run_id
    out_dir = (METHOD_DIR / a.out_dir).resolve() / a.run_id
    workdir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    subprocess.run(["modal", "run", "scripts/02_design.py::setup_weights"], cwd=METHOD_DIR, check=True)
    subprocess.run(["modal", "run", "scripts/02_design.py::prepare", "--run-id", a.run_id, "--phase", a.phase,
                    "--target", record_path, "--frameworks-csv", str(a.frameworks_csv.resolve()),
                    "--structures-dir", str(a.structures_dir.resolve())], cwd=METHOD_DIR, check=True)
    workers.stop_on_signal()
    with ThreadPoolExecutor(max_workers=a.n_workers) as ex:
        futs = [ex.submit(run_worker, a.run_id, a.phase, target, k, budget_s, workdir, a.max_attempts,
                          a.lowered_gate)
                for k in range(a.n_workers)]
        worker_results = sorted((f.result() for f in as_completed(futs)), key=lambda w: w["worker"])
    if workers.stopping.is_set():
        print("stopped: the workers were interrupted and nothing was collected; "
              "launch again with the same --run-id to continue", file=sys.stderr)
        sys.exit(130)       # ../launch_all.sh ends on this exit code

    survived = sum(w["survived"] for w in worker_results)
    manifest = {**plan, "workers_survived": survived, "workers": worker_results, "results": {}}
    manifest_path = out_dir / f"run_manifest_{target}.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))        # written before collecting, updated after
    receipt = collect_results(a.run_id, a.phase, target)
    manifest["results"] = receipt.get("per_target", {}).get(target, {})
    manifest_path.write_text(json.dumps(manifest, indent=2))
    if not receipt.get("verified"):
        print("WARNING: results upload did not verify; see the manifest", flush=True)
    print(f"\n=== {target}: designs={manifest['results'].get('designs', 0)} "
          f"workers survived={survived}/{a.n_workers} ===", flush=True)
    sys.exit(0 if survived == a.n_workers and receipt.get("verified") else 1)


if __name__ == "__main__":
    main()
