# boltzgen

VHH design with [BoltzGen](https://github.com/HannesStark/boltzgen) 0.3.2 (`pip install boltzgen==0.3.2`,
commit `31d9d9b`) and its `nanobody-anything` protocol, run on Modal H100 GPUs with no binding site
given. The protocol is run as shipped through the `boltzgen run` command: design, inverse folding,
Boltz-2 refolding of the design with its target, analysis and filtering. BoltzGen draws one framework
per design from the shared pool (`common/frameworks/`); the framework structure is fixed and the three
CDRs are designed at their native lengths.

## Setup

- Python 3.12 with the `modal` package, authenticated (`modal token new`).
- Run every command from this directory (`boltzgen/`).

```bash
./setup.sh
```

This builds the Modal image and downloads the BoltzGen model (`boltzgen/boltzgen-1` at `c1be29e`) and
inference data (`boltzgen/inference-data` at `c3d36fd`) from Hugging Face into the weights volume.

Settings come from `common/config.yaml`.

| Key | Default | Purpose |
|---|---|---|
| `volumes.boltzgen_runs` | `benchbench-vhh-boltzgen-runs` | Modal volume for worker output and results |
| `volumes.boltzgen_weights` | `benchbench-vhh-boltzgen-weights` | Modal volume for model weights |
| `s3.bucket` | none | also upload results to this bucket |
| `s3.aws_secret` | none | Modal secret with AWS credentials; required with the bucket |
| `s3.aws_secret_environment` | none | Modal environment the secret is in, when it is not the one the apps run in |

## Run one target

```bash
python scripts/01_launch.py --target ../common/targets/IL20.json --run-id my-run --gpu-hours-per-target 192 --n-workers 16
```

`--target` is the path of a target record in `common/targets/`. Add
`--dry-run` to check the inputs without starting anything. `--frameworks-csv` and `--structures-dir`
select a different framework pool (a CSV in the format of `common/frameworks/vhh_frameworks.csv` and a
folder with one `<name>.cif` per framework); the default is the pool in `common/frameworks/`. The
launcher:

1. checks the weights volume and downloads anything missing;
2. runs `02_design.py::prepare`, which writes the target's BoltzGen inputs to the runs volume: the target
   structure, one scaffold per framework, and the design spec listing them;
3. starts `--n-workers` GPU workers, each with a budget of `gpu-hours-per-target / n-workers` (must
   stay under Modal's 24 h limit);
4. runs `03_collect_results.py`, which writes one record per design.

A worker runs `boltzgen run` for 64 designs at a time (a task) until its budget is spent. The launcher
has to stay running for the length of the run. Start it under `tmux` or `nohup` so that it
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
modal volume get benchbench-vhh-boltzgen-runs results/benchmark/my-run results
```

An illustrative record:

```json
{
  "method": "boltzgen",
  "target_id": "IL20",
  "design_id": "IL20-boltzgen-w003-t012-IL20_17",
  "vhh_sequence": "EVQLVESGGGVVQPGGSLRLSCAAS...WGQGTLVTVSS",
  "binder_chain": "B",
  "framework": "Lunsekimig2",
  "method_confidence": {
    "design_to_target_iptm": 0.71,
    "min_design_to_target_pae": 3.4,
    "design_ptm": 0.83,
    "iptm": 0.70,
    "ptm": 0.81,
    "pass_filters": true,
    "quality_score": 0.62,
    "final_rank": 5.0
  },
  "backbone_cif": "workers/benchmark/my-run/IL20/w003/task-012/intermediate_designs_inverse_folded/refold_cif/IL20_17.cif",
  "gpu_seconds": 95.3,
  "cumulative_gpu_hours": 41.2077,
  "tool_version": "boltzgen==0.3.2@31d9d9b",
  "created_utc": "2026-01-01T00:00:00+00:00"
}
```

| Field | Meaning |
|---|---|
| `design_id` | target, method, worker, task and BoltzGen's id for the design within that task |
| `vhh_sequence` | the full designed VHH (`designed_chain_sequence` in BoltzGen's metrics): framework plus designed CDRs |
| `framework` | the pool framework whose framework residues and CDR lengths the sequence matches; BoltzGen does not record which scaffold it drew, so this is read from the sequence |
| `method_confidence` | columns of BoltzGen's `all_designs_metrics.csv` for the design. `design_to_target_iptm` is the Boltz-2 interface ipTM between the design and the target, from the refolding step; `pass_filters`, `quality_score` and `final_rank` are from the filtering step of the design's own task of 64 |
| `backbone_cif` | the Boltz-2 refolded complex, a path on the runs volume (structures are not copied into the results folder) |
| `gpu_seconds` | the task's whole time (model load included) divided evenly over its designs, so the values sum to the GPU time of the target's finished tasks |
| `cumulative_gpu_hours` | GPU-hours the target had used when this design's task ended |

## Panel

```bash
modal run scripts/04_build_panel.py --run-id my-run --out-dir panels
```

writes `boltzgen_<T>_top24.csv` per target and `boltzgen_selected_top24.csv` into `panels/`. It runs
on Modal because the selection is BoltzGen's own `Filter` class, which reads the per-task metric files
on the runs volume. Per target:

1. Take the finished tasks whose `cumulative_gpu_hours` is at most `--max-gpu-hours` (default 192;
   0 takes every task).
2. Pool those tasks' metrics, as BoltzGen's README describes for runs made in parallel.
3. Run the `Filter` once over the pool with the `nanobody-anything` settings (`filter_cysteine=True`,
   `from_inverse_folded=True`, `use_affinity=False`, `modality="peptide"`, `alpha=0.001`,
   `random_state=0`) and `budget` = `--top-n` (default 24). The Filter keeps one design per distinct
   designed sequence, ranks designs by its composite of `design_to_target_iptm`, `design_ptm`,
   minimum design-to-target PAE, hydrogen bonds, salt bridges and buried surface area, and picks the
   panel with its sequence-diversity step.
4. Order the panel by the Filter's `quality_score` (`native_composite_score` and `rank` in the CSV).

`--targets PDL1,IL6` limits the targets; the default is every target in `common/targets/`.
