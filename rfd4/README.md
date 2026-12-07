# rfd4

VHH design with [RFD4-Proteina](https://github.com/RosettaCommons/RFD4-Proteina) v0.0.3 and its VHH
recipe (`examples/antibody_design/vhh.yaml`), run on Modal H100 GPUs with no hotspots. Each generate
round draws one framework uniformly from the shared pool (`common/frameworks/`), keeping its native CDR
lengths; RFD4-Proteina designs the CDR sequences itself. Every design is then cofolded with its target
by [OpenFold3](https://github.com/aqlaboratory/openfold-3) 0.5.0 with the OpenBind-0 checkpoint
(`scripts/of3_cofold.py`): the target uses its MSA and a template structure from `common/targets/`, the
VHH is single-sequence. The template is the structure the designs were made against, except for MSLN,
whose cofolds used the AlphaFold DB crop (`structures/MSLN_cofold_template.cif`). Each cofold draws 5
diffusion samples from 1 model seed and keeps the scores of the sample with the highest target-VHH
interface ipTM.

`setup.sh` clones RFD4-Proteina at commit `bc004fe` (tag v0.0.3) and uses it unmodified.

## Setup

- Python 3.12 with the `modal` package, authenticated (`modal token new`), and `git`.
- Run every command from this directory (`rfd4/`).

```bash
./setup.sh
```

This clones RFD4-Proteina into `RFD4-Proteina/`, builds the Modal image from its Dockerfile, downloads
the RFD4-Proteina checkpoints (about 11.5 GB) into the weights volume, builds the OpenFold3 image
(`pip install openfold3==0.5.0`) and downloads its checkpoint (about 2.3 GB).

Settings come from `common/config.yaml`.

| Key | Default | Purpose |
|---|---|---|
| `volumes.rfd4_runs` | `benchbench-vhh-rfd4-runs` | Modal volume for worker output and results |
| `volumes.rfd4_weights` | `benchbench-vhh-rfd4-weights` | Modal volume for the RFD4-Proteina checkpoints |
| `volumes.of3_weights` | `benchbench-vhh-of3-weights` | Modal volume for the OpenFold3 checkpoint |
| `volumes.of3_inputs` | `benchbench-vhh-of3-inputs` | Modal volume for the per-target MSAs and templates |
| `volumes.of3_work` | `benchbench-vhh-of3-work` | Modal volume for OpenFold3 working files, one folder per run |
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

1. checks the weights volume;
2. runs `02_design.py::prepare`, which checks the target's OpenFold3 inputs are on the volume and builds
   one RFD4 input per framework (target plus framework, CDRs left to design);
3. starts `--n-workers` workers, each with a budget of `gpu-hours-per-target / n-workers`;
4. runs `03_collect_results.py`, which merges the workers' output.

The launcher has to stay running for the length of the run. Start it under `tmux` or `nohup` so that it
outlives the terminal.

A worker is a loop on the local machine that calls Modal: generate a round of up to 128 designs on one
GPU, cofold that round on a second GPU, save the scored designs, repeat.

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
modal volume get benchbench-vhh-rfd4-runs results/benchmark/my-run results
```

An illustrative record:

```json
{
  "method": "rfd4",
  "target_id": "IL20",
  "design_id": "IL20-rfd4-w3-000127",
  "vhh_sequence": "EVQLVESGGGVVQPGGSLRLSCAAS...WGQGTLVTVSS",
  "binder_chain": "B",
  "framework": "Lunsekimig2",
  "seed": 300042,
  "backbone_cif": "workers/benchmark/my-run/IL20/backbones/Lunsekimig2_seed300042/inference_samples/IL20__Lunsekimig2_rep7/IL20__Lunsekimig2_rep7_generated.cif",
  "gpu_seconds": 24.1,
  "tool_version": "rfd4-proteina==0.0.3@bc004fe61811",
  "created_utc": "2026-01-01T00:00:00+00:00",
  "of3_interface_pae": 3.4,
  "of3_chain_pair_iptm": 0.71,
  "of3_bespoke_iptm": 0.71,
  "of3_ptm": 0.83,
  "of3_complex_pae": 5.2,
  "of3_plddt": 88.0,
  "of3_ranking_score": 0.74
}
```

| Field | Meaning |
|---|---|
| `design_id` | target, method, worker and the design's number within that worker. |
| `vhh_sequence` | the full designed VHH (chain H of the generated complex): framework plus designed CDRs |
| `framework` | the pool framework this design's round drew |
| `seed` | the round's seed: `42 + worker * 100000 + round`; all designs of a round share it |
| `backbone_cif` | the generated complex, a path on the runs volume (structures are not copied into the results folder) |
| `gpu_seconds` | the worker's time used since its previous saved design, divided evenly over the round's designs: the round's generation time (model load included) plus its cofold time, plus the time of any round before it that wrote no design |
| `of3_chain_pair_iptm` | interface ipTM between target and VHH |
| `of3_ptm`, `of3_plddt`, `of3_ranking_score` | OpenFold3's pTM, mean pLDDT (0-100) and sample ranking score |
| `of3_bespoke_iptm` | OpenFold3's `bespoke_iptm` for the target-VHH pair |
| `of3_interface_pae` | smallest PAE (Å) between any target residue and any VHH residue, in either direction |
| `of3_complex_pae` | mean PAE (Å) over the whole complex |

Build the top-N panel CSVs from the downloaded results:

```bash
python scripts/04_build_panel.py --designs-dir results/my-run --out-dir panels
```

Per target the panel orders the designs by ascending `of3_interface_pae` and keeps one design per distinct sequence. `beyond_ipae2_gate` in the CSV is true
for a row whose interface PAE is above 2.0.
