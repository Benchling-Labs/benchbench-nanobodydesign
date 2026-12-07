# germinal

VHH design with [Germinal](https://github.com/SantiagoMille/germinal) at commit `1e1c1a5`, run on Modal
H100 GPUs with no hotspots, using Protenix 1.0.0 as Germinal's structure predictor. Each trajectory
draws one framework from the shared pool (`common/frameworks/`), keeping its native CDR lengths, and is
designed by Germinal's own loop: AF2-Multimer and IgLM hallucination, AbMPNN redesign, then a Protenix
cofold of each redesigned sequence with its target. For the cofold the target uses its MSA from
its record; the VHH is single-sequence.

## What differs from Germinal as published

- **Runner.** `scripts/worker.py` is Germinal's `run_germinal.py` with a time budget,
  a framework drawn per trajectory, and two fixes for Protenix 1.0.0's two-character chain ids. Its
  docstring lists them. Germinal's own code is used unmodified.
- **Filters.** `binder_near_hotspot` and `cdr3_hotspot_contacts` are removed from Germinal's initial and
  final VHH filter sets, and `sc_rmsd` from the final set, because they need a hotspot.
- **Image.** The authors' Docker image (Germinal at `88d7f85`) with the `1e1c1a5` source put in its
  place, and a conda environment holding Protenix 1.0.0. We've changed the config so that it writes the
  PAE matrix Germinal reads.

### The lowered gate

By default Germinal's VHH thresholds apply: a trajectory goes on to redesign and cofolding only if its
AF2 pLDDT is above 0.82, its ipTM above 0.68 and its iPAE below 0.27. `--lowered-gate` sets those to
0, 0 and 10, and also removes `clashes`, `percent_interface_cdr` and `interface_shape_comp` from the
initial filter set, so that every trajectory that completes is redesigned and cofolded.

In the benchmark, eleven targets were run with the lowered gate and nine without (see `launch_all.sh`). We applied the lower gate for the eleven targets because no designs were being accepted at the more stringent threshold.

## Setup

- Python 3.12 with the `modal` package, authenticated (`modal token new`), and `git`.
- Run every command from this directory (`germinal/`).

```bash
./setup.sh
```

This clones Germinal into `germinal-upstream/`, builds the Modal image and downloads the Protenix
checkpoint into the weights volume.

Settings come from `common/config.yaml`.

| Key | Default | Purpose |
|---|---|---|
| `volumes.germinal_runs` | `benchbench-vhh-germinal-runs` | Modal volume for worker output and results |
| `volumes.germinal_weights` | `benchbench-vhh-germinal-weights` | Modal volume for the Protenix, IgLM and AbLang weights |
| `s3.bucket` | none | also upload results to this bucket |
| `s3.aws_secret` | none | Modal secret with AWS credentials; required with the bucket |
| `s3.aws_secret_environment` | none | Modal environment the secret is in, when it is not the one the apps run in |

## Run one target

```bash
python scripts/01_launch.py --target ../common/targets/IL6.json --run-id my-run --gpu-hours-per-target 192 --n-workers 16
```

`--target` is the path of a target record in `common/targets/`. Add
`--lowered-gate` for the lowered gate, and `--dry-run` to check the inputs without starting anything.
`--frameworks-csv` and `--structures-dir` select a different framework pool (a CSV in the format of
`common/frameworks/vhh_frameworks.csv` and a folder with one `<name>.cif` per framework); the default
is the pool in `common/frameworks/`. The launcher:

1. checks the weights volume and downloads anything missing;
2. runs `02_design.py::prepare`, which writes the target's inputs to the runs volume: the target structure
   as a PDB file, Germinal's target config, and the framework pool;
3. starts `--n-workers` GPU workers, each with a budget of `gpu-hours-per-target / n-workers` (must
   stay under Modal's 24 h limit)
4. runs `03_collect_results.py` which writes one record per design.

The launcher has to stay running for the length of the run. Start it under `tmux` or `nohup` so that it
outlives the terminal. To run every benchmark target, one after another, with 192 GPU-hours and 16 workers each, and the gate
setting each target was run with:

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
modal volume get benchbench-vhh-germinal-runs results/benchmark/my-run results
```

An illustrative record:

```json
{
  "method": "germinal",
  "target_id": "IL6",
  "design_id": "IL6-germinal-w3-r000041",
  "vhh_sequence": "QVQLVESGGGLVQPGGSLRLSCAAS...WGQGTLVTVSS",
  "binder_chain": "B",
  "framework": "Lunsekimig2",
  "seed": 998060,
  "germinal_table": "redesign_candidates",
  "method_confidence": {
    "external_iptm": 0.71,
    "external_ptm": 0.78,
    "external_plddt": 0.84,
    "external_pae": 6.2,
    "external_i_pae": 0.21,
    "external_i_plddt": 0.80,
    "pdockq2": 0.31,
    "ipsae": 0.44,
    "abmpnn_score": 0.65
  },
  "backbone_cif": "workers/benchmark/my-run/IL6/w3/IL6/redesign_candidates/structures/IL6_nb_s998060_abmpnn_1.pdb",
  "gpu_seconds": 172.8,
  "cumulative_gpu_seconds": 9282.0,
  "tool_version": "germinal@1e1c1a5",
  "created_utc": "2026-01-01T00:00:00+00:00"
}
```

| Field | Meaning |
|---|---|
| `design_id` | target, method, worker, a letter for the design's table (`r` redesign_candidates, `a` accepted, `t` trajectories) and its row number within that table |
| `vhh_sequence` | the design's VHH (`trajectory_sequence` in Germinal's table): AbMPNN-redesigned, or the hallucinated sequence for a `trajectories` record |
| `framework` | the pool framework this design's trajectory drew |
| `seed` | the trajectory's seed; the redesigned sequences of one trajectory share it |
| `germinal_table` | the Germinal table the design was written to: `redesign_candidates`, `accepted` or `trajectories` (see below) |
| `method_confidence` | Germinal's scores for the design: the `external_*` values, `pdockq2` and `ipsae` come from the Protenix cofold with the target, `abmpnn_score` from AbMPNN |
| `backbone_cif` | the design's structure, a PDB file on the runs volume: the first that exists of `<name>_relaxed.pdb`, `<name>_protenix.pdb` and `<name>.pdb` in its table's `structures/` folder (structures are not copied into the results folder) |
| `gpu_seconds` | the worker's time used divided evenly over its designs |
| `cumulative_gpu_seconds` | the worker's time used when the design was written |

A record is written for every design Germinal writes, from the three tables it keeps per worker:

| `germinal_table` | Design |
|---|---|
| `redesign_candidates` | an AbMPNN-redesigned sequence that failed Germinal's final filters |
| `accepted` | an AbMPNN-redesigned sequence that passed them |
| `trajectories` | a hallucinated sequence that failed the first cofold filter and was not redesigned; `framework` and `cumulative_gpu_seconds` are empty |

Build the top-N panel CSVs from the downloaded results:

```bash
python scripts/04_build_panel.py --designs-dir results/my-run --out-dir panels
```

Per target the panel orders the designs by `external_iptm`, keeps one design per
distinct sequence, and takes the first 24 (`--top-n`).