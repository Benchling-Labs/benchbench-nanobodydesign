# bindcraft2

VHH design with [BindCraft2](https://github.com/PacesaLab/BindCraft2) v1.0.4 (AlphaFold2 hallucination,
ProteinMPNN sequence design, AlphaFold2 refold and filtering), run on Modal H100 GPUs in VHH mode with
no hotspots. Each trajectory draws one framework uniformly from the shared pool
(`common/frameworks/`), keeping its native CDR lengths. BindCraft2's own acceptance filters apply,
apart from the scaffold check described below.

## What differs from BindCraft2 as published

`setup.sh` clones BindCraft2 at commit `d502f19` (tag v1.0.4) and applies `patch/BindCraft2.patch`, which:

- adds per-trajectory sampling from a framework pool and records each design's framework;
- applies an upstream fix to the scaffold check. With a pool, `Scaffold_Sequence_Retained_Fraction` is
  always 1.0, so that filter always passes; `03_collect_results.py` recomputes retention per design as
  `scaffold_sequence_retained`;
- raises Python's CSV field limit for large score tables;
- gives each BindCraft2 design process its own compile-cache folder.

## Setup

- Python 3.12 with the `modal` package, authenticated (`modal token new`), and `git`.
- Run every command from this directory (`bindcraft2/`).

```bash
./setup.sh
```

This clones and patches BindCraft2 into `BindCraft2/`, builds the Modal image, and downloads the
AlphaFold2 weights (about 5.3 GB) into the weights volume.

Settings come from `common/config.yaml`.

| Key | Default | Purpose |
|---|---|---|
| `volumes.bindcraft2_runs` | `benchbench-vhh-bindcraft2-runs` | Modal volume for worker output and results |
| `volumes.bindcraft2_weights` | `benchbench-vhh-bindcraft2-weights` | Modal volume for model weights |
| `s3.bucket` | none | also upload results to this bucket |
| `s3.aws_secret` | none | Modal secret with AWS credentials; required with the bucket |
| `s3.aws_secret_environment` | none | Modal environment the secret is in, when it is not the one the apps run in |

## Run one target

```bash
python scripts/01_launch.py --target ../common/targets/PDL1.json --run-id my-run --gpu-hours-per-target 192 --n-workers 16
```

`--target` is the path of a target record in `common/targets/`. Add
`--dry-run` to check the inputs without starting anything. `--frameworks-csv` and `--structures-dir`
select a different framework pool (a CSV in the format of `common/frameworks/vhh_frameworks.csv` and a
folder with one `<name>.cif` per framework); the default is the pool in `common/frameworks/`. The
launcher:

1. checks the weights volume;
2. starts `--n-workers` GPU workers, each with a budget of `gpu-hours-per-target / n-workers` (must
   stay under Modal's 24 h limit);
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
results/benchmark/<run-id>/<target>/designs.jsonl      one record per refolded candidate
results/benchmark/<run-id>/<target>/run_manifest.json  counts and GPU time used, per worker and in total
results/benchmark/<run-id>/<target>/MANIFEST.sha256     JSON map of file name to sha256
```

```bash
mkdir -p results
modal volume get benchbench-vhh-bindcraft2-runs results/benchmark/my-run results
```

`designs.jsonl` holds every candidate BindCraft2 refolded, accepted ones first. An illustrative record:

```json
{
  "method": "bindcraft2",
  "target_id": "IL20",
  "design_id": "IL20-shard03-IL20_l122_s417_candidate2-bindcraft2",
  "vhh_sequence": "EVQLVESGGGVVQPGGSLRLSCAAS...WGQGTLVTVSS",
  "binder_chain": "B",
  "framework": "Lunsekimig3",
  "scaffold_sequence_retained": 1.0,
  "backbone_id": "shard03/IL20_l122_s417",
  "seed": 20261105,
  "method_confidence": {
    "iptm": 0.78, "plddt": 0.87, "ptm": 0.81, "ipae": 0.21, "ipdae": 0.08,
    "unbound_binder_plddt": 0.9, "target_plddt": 0.88, "outcome": null
  },
  "backbone_cif": "workers/benchmark/my-run/IL20-w3/IL20_vhh/3_Ranked/IL20_l122_s417_candidate2.cif",
  "natively_accepted": true,
  "passed_filters": true,
  "gpu_seconds": 61.4,
  "tool_version": "bindcraft2==v1.0.4@d502f19",
  "worker": "IL20-w3",
  "created_utc": "2026-01-01T00:00:00+00:00"
}
```

| Field | Meaning |
|---|---|
| `design_id` | target, worker (as `shardNN`), BindCraft2's design name, method |
| `vhh_sequence` | the full designed VHH: framework plus designed CDRs |
| `framework` | the pool framework this design's trajectory drew |
| `scaffold_sequence_retained` | fraction of framework (non-CDR) positions that kept the framework's residue; expected 1.0 |
| `backbone_id` | the hallucinated backbone this sequence was designed on; one backbone yields several sequences |
| `seed` | the worker's BindCraft2 campaign seed |
| `method_confidence` | BindCraft2's refold scores (ipTM, pLDDT, pTM, interface pAE, interface pDAE, ...) and its filter `outcome` (`passed` or `rejected`; null for an accepted design) |
| `natively_accepted` | whether BindCraft2 accepted the design: it refolds several sequences per backbone and accepts the best one that passes its filters |
| `passed_filters` | whether the candidate passed BindCraft2's filters; true for an accepted design and for its backbone's other passing sequences |
| `backbone_cif` | path on the runs volume of an accepted design's structure (structures are not copied into the results folder); null for the other candidates |
| `gpu_seconds` | the worker's design time divided evenly over the candidates it refolded |
| `worker` | which worker made the design |

Build the top-N panel CSVs from the downloaded results:

```bash
python scripts/04_build_panel.py --designs-dir results/my-run --out-dir panels
```

Per target the panel takes the accepted designs ordered by i_pDAE, highest first (ties by higher
i_pTM, then lower i_pAE), and fills to N from the candidates that failed a filter, ordered by i_pTM. It
keeps one design per distinct sequence.
