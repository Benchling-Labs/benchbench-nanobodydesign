# esmfold2

VHH design with the public ESMFold2 binder-design cookbook (`vendor/esm_cookbook/binder_design.py`, from
[evolutionaryscale/esm](https://github.com/evolutionaryscale/esm) v3.4.1.post1), run on Modal H100 GPUs. Each design draws one framework uniformly from the shared
pool (`common/frameworks/vhh_frameworks.csv`), keeps its native CDR lengths, and is scored by the
cookbook's four Hero critics.

## Setup

- Python 3.12 with the `modal` package, authenticated (`modal token new`).
- Run every command from this directory (`esmfold2/`).

Settings come from `common/config.yaml`.

| Key | Default | Purpose |
|---|---|---|
| `volumes.esmfold2_runs` | `benchbench-vhh-esmfold2-runs` | Modal volume for worker output and results |
| `volumes.esmfold2_weights` | `benchbench-vhh-esmfold2-weights` | Modal volume for model weights |
| `s3.bucket` | none | also upload results to this bucket |
| `s3.aws_secret` | none | Modal secret with AWS credentials; required with the bucket |
| `s3.aws_secret_environment` | none | Modal environment the secret is in, when it is not the one the apps run in |

Build the Modal images and download the model weights into the weights volume once:

```bash
./setup.sh
```

## Run one target

```bash
python scripts/01_launch.py --target ../common/targets/PDL1.json --run-id my-run --gpu-hours-per-target 192 --n-workers 16
```

`--target` is the path of a target record in `common/targets/`; esmfold2 uses its sequence only. Add `--dry-run` to check the inputs without starting
anything. `--frameworks-csv` selects a different framework pool (a CSV in the format of
`common/frameworks/vhh_frameworks.csv`), which is also the default. The launcher:

1. checks the weights volume and downloads anything missing;
2. starts `--n-workers` GPU workers, each with a budget of `gpu-hours-per-target / n-workers`
   (must stay under Modal's 24 h limit);
3. runs `03_collect_results.py`, which merges the workers' output.

The launcher has to stay running for the length of the run. Start it under `tmux` or `nohup` so that it
outlives the terminal.

To run every benchmark target, one after another, with 192 GPU-hours and 16 workers each:

```bash
./launch_all.sh my-run
```

## Results

`03_collect_results.py` writes one folder per target on the runs volume:

```
results/benchmark/<run-id>/<target>/designs.jsonl      one record per design
results/benchmark/<run-id>/<target>/run_manifest.json  counts and GPU time used, per worker and in total
results/benchmark/<run-id>/<target>/MANIFEST.sha256     JSON map of file name to sha256
```

```bash
mkdir -p results
modal volume get benchbench-vhh-esmfold2-runs results/benchmark/my-run results
```

An illustrative record:

```json
{
  "method": "esmfold2",
  "target_id": "IL20",
  "design_id": "IL20-esmfold2-s1483920517-r0",
  "vhh_sequence": "EVQLVESGGGVVQPGGSLRLSCAAS...WGQGTLVTVSS",
  "binder_chain": "B",
  "framework": "Lunsekimig3",
  "seed": 1483920517,
  "method_confidence": {
    "hero_iptm": {
      "ESMFold2-Experimental-Fast": 0.71,
      "ESMFold2-Experimental-Fast-Cutoff2025": 0.68,
      "ESMFold2-Experimental": 0.74,
      "ESMFold2-Experimental-Cutoff2025": 0.66
    },
    "hero_iptm_mean": 0.6975
  },
  "backbone_cif": "workers/benchmark/my-run/IL20-w3/structures/design0000012_r0_ESMFold2-Experimental.cif",
  "gpu_seconds": 431.2,
  "trajectory_s": 412.337,
  "tool_version": "esm-cookbook@v3.4.1.post1+public-direct",
  "worker": "IL20-w3",
  "order": 12,
  "created_utc": "2026-01-01T00:00:00+00:00"
}
```

| Field | Meaning |
|---|---|
| `vhh_sequence` | the full designed VHH: framework plus designed CDRs |
| `framework` | the pool framework this design drew |
| `method_confidence.hero_iptm` | ipTM from each of the four Hero critics; `hero_iptm_mean` is their mean and ranks the panel |
| `backbone_cif` | path on the runs volume of the structure from the highest-ipTM critic (structures are not copied into the results folder) |
| `trajectory_s` | seconds this design took (design loop plus the four critic folds) |
| `gpu_seconds` | the worker's total GPU time divided evenly over its designs, model load included |
| `worker`, `order` | which worker made the design, and its position in that worker's output |

Build the top-N panel CSVs from the downloaded results:

```bash
python scripts/04_build_panel.py --designs-dir results/my-run --out-dir panels
```

Per target it drops each worker's last design (the one that finished past its budget), ranks the rest
by the mean ipTM of the four Hero critics, keeps one design per distinct sequence, and takes the top N.
