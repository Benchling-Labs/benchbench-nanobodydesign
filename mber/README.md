# mber

VHH design with [mBER](https://github.com/manifoldbio/mber-open) at commit `5cc8e05`, run on Modal
H100 GPUs with no hotspots. Each trajectory draws one framework from the shared pool
(`common/frameworks/`), keeping its native CDR lengths, and is designed by mBER's own VHH protocol
with its default settings: an ESM2-guided AF2-Multimer hallucination of the CDRs, then mBER's
evaluation of each resulting sequence (an AF2-Multimer refold with the target, a NanoBodyBuilder2
fold, and AMBER relaxation). No MSA is used.

## What differs from mBER as published

- **Driver.** `scripts/worker.py` calls mBER's `TemplateModule`, `TrajectoryModule` and
  `EvaluationModule` in the order mBER's `mber-vhh` command does, with mBER's default configs. mBER's
  own code is used unmodified.
- **Framework.** One framework is drawn per trajectory from the shared pool, in place of the single
  built-in VHH of `mber-vhh`.
- **One process per trajectory.** Each trajectory runs in its own process and starts from a new
  design state, so mBER picks a new random surface residue as hotspot, and with it a new truncation
  of the target, for every trajectory.
- **Stopping.** A time budget, in place of mBER's count of accepted designs.
- **Recording.** Every scored design is recorded with a `passed_gate` flag; `mber-vhh` saves only
  the designs that pass its gate (iPTM at least 0.75 and pLDDT at least 0.70).

## Setup

- Python 3.12 with the `modal` package, authenticated (`modal token new`).
- Run every command from this directory (`mber/`).

```bash
./setup.sh
```

Settings come from `common/config.yaml`.

| Key | Default | Purpose |
|---|---|---|
| `volumes.mber_runs` | `benchbench-vhh-mber-runs` | Modal volume for worker output and results |
| `volumes.mber_weights` | `benchbench-vhh-mber-weights` | Modal volume for the AF2, NanoBodyBuilder2 and ESM2 weights |
| `volumes.mber_jax_cache` | `benchbench-vhh-mber-jax-cache` | Modal volume for JAX's compiled functions, shared by all workers |
| `s3.bucket` | none | also upload results to this bucket |
| `s3.aws_secret` | none | Modal secret with AWS credentials; required with the bucket |
| `s3.aws_secret_environment` | none | Modal environment the secret is in, when it is not the one the apps run in |

## Run one target

```bash
python scripts/01_launch.py --target ../common/targets/IL6.json --run-id my-run --gpu-hours-per-target 192 --n-workers 16
```

`--target` is the path of a target record in `common/targets/`.
Add `--dry-run` to check the inputs without starting anything. `--frameworks-csv` selects a different
framework pool (a CSV in the format of `common/frameworks/vhh_frameworks.csv`); the default is the
pool in `common/frameworks/`. The launcher:

1. checks the weights volume and downloads anything missing;
2. runs `02_design.py::prepare`, which writes the target's inputs to the runs volume: the target structure
   as a PDB file and the framework pool;
3. starts `--n-workers` GPU workers, each with a budget of `gpu-hours-per-target / n-workers` (must
   stay under Modal's 24 h limit);
4. runs `03_collect_results.py`, which writes one record per design.

The launcher has to stay running for the length of the run. Start it under `tmux` or `nohup` so that it
outlives the terminal.

To run every benchmark target, one after another, with 192 GPU-hours and 16 workers each:

```bash
./launch_all.sh my-run
```

## Results

`03_collect_results.py` writes one folder per target on the runs volume:

```
results/benchmark/<run-id>/<target>/designs.jsonl     one record per design
results/benchmark/<run-id>/<target>/run_manifest.json  counts and GPU time used, per worker and in total
results/benchmark/<run-id>/<target>/MANIFEST.sha256     JSON map of file name to sha256
```

```bash
mkdir -p results
modal volume get benchbench-vhh-mber-runs results/benchmark/my-run results
```

An illustrative record:

```json
{
  "method": "mber",
  "target_id": "IL6",
  "design_id": "IL6-mber-w3-000041",
  "vhh_sequence": "EVQLVESGGGVVQPGGSLRLSCAAS...WGQGTLVTVSS",
  "binder_chain": "B",
  "framework": "Lunsekimig3",
  "seed": 4510159,
  "trajectory": "IL6_4510159",
  "trajectory_seed": 100300004,
  "binder_index": 1,
  "method_confidence": {
    "iptm": 0.81,
    "plddt": 0.86,
    "ptm": 0.79,
    "pae": 0.21,
    "i_pae": 0.19,
    "seq_ent": 0.32,
    "unrelaxed_energy": -1210.4,
    "relaxed_energy": -1498.7,
    "relax_rmsd": 0.42
  },
  "passed_gate": true,
  "backbone_cif": "workers/benchmark/my-run/IL6/w3/structures/IL6-mber-w3-000041.pdb",
  "gpu_seconds": 38.5,
  "cumulative_gpu_seconds": 1612.3,
  "tool_version": "mber-open@5cc8e05",
  "created_utc": "2026-01-01T00:00:00+00:00"
}
```

| Field | Meaning |
|---|---|
| `design_id` | target, method, worker and the design's number within that worker |
| `framework` | the pool framework this design's trajectory drew |
| `seed` | the seed mBER drew for the trajectory |
| `trajectory` | mBER's name for the trajectory; a trajectory yields up to 10 designs, which share it |
| `trajectory_seed` | worker seed × 100000 + the trajectory's number within the worker; the worker seed is 1000 + the worker number |
| `binder_index` | the design's position among its trajectory's sequences |
| `method_confidence` | mBER's scores from its evaluation of the design |
| `passed_gate` | iPTM at least 0.75 and pLDDT at least 0.70 |
| `backbone_cif` | the design's complex with the part of the target mBER kept, a PDB file on the runs volume (target chain A, binder chain B): the relaxed complex if there is one, otherwise the unrelaxed one (structures are not copied into the results folder) |
| `gpu_seconds` | the trajectory's design + evaluation time divided evenly over its designs |
| `cumulative_gpu_seconds` | the sum of `gpu_seconds` over the worker's designs up to this one |

Build the top-N panel CSVs from the downloaded results:

```bash
python scripts/04_build_panel.py --designs-dir results/my-run --out-dir panels
```

Per target the panel takes the designs with `passed_gate`, orders them by `iptm`,
keeps one design per distinct sequence, and takes the first 24 (`--top-n`).
