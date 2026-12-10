<div align="center">

# BenchBench-VHH
[![Dataset on HF](https://huggingface.co/datasets/huggingface/badges/resolve/main/dataset-on-hf-sm-dark.svg)](https://huggingface.co/datasets/benchling/benchbench-nanobodydesign)

BenchBench-VHH evaluates seven nanobody design methods for their performance on 20
human protein targets. Every method designs against the same target records, draws from the same pool
of 15 VHH frameworks, is given no epitope, and gets the same GPU budget per target. Each method then
picks its own panel of 24 designs per target with its own scores. This repository contains pool generation and selection code. For full details and results, see our [🔗 preprint](http://divergencelabs.com/publications/vhh-benchmark.pdf). All sequences and sensorgrams can be downloaded from [HuggingFace](https://huggingface.co/datasets/benchling/benchbench-nanobodydesign) and explored on the [BenchBench leaderboard](https://www.benchling.com/benchbench/nanobodydesign) or the [sensorgram viewer on HuggingFace](https://huggingface.co/spaces/benchling/benchbench-nanobodydesign-viewer).

</div>

## Setup

```bash
pip install -r requirements.txt
modal setup
```

Shared settings are in `common/config.yaml`, including Modal volume names and an optional S3 bucket for collected results. To set up each individual method, run

```bash
cd <method directory>
./setup.sh
```

| Method | Folder | Upstream |
|---|---|---|
| BindCraft2 | `bindcraft2/` | [PacesaLab/BindCraft2](https://github.com/PacesaLab/BindCraft2) v1.0.4 |
| BoltzGen | `boltzgen/` | [HannesStark/boltzgen](https://github.com/HannesStark/boltzgen) 0.3.2 |
| ESMFold2 | `esmfold2/` | [evolutionaryscale/esm](https://github.com/evolutionaryscale/esm) v3.4.1.post1 |
| Germinal | `germinal/` | [SantiagoMille/germinal](https://github.com/SantiagoMille/germinal) at `1e1c1a5` |
| mBER | `mber/` | [manifoldbio/mber-open](https://github.com/manifoldbio/mber-open) at `5cc8e05` |
| Promera 2 | `promera2/` | [DivergenceLabs/promera2](https://github.com/DivergenceLabs/promera2) | (coming soon)
| RFD4-Proteina | `rfd4/` | [RosettaCommons/RFD4-Proteina](https://github.com/RosettaCommons/RFD4-Proteina) v0.0.3, `openfold3` 0.5.0 |

## Run

Each method directory contains a launch script for an individual target alongside a `launch_all.sh` script.

```bash
python scripts/01_launch.py --target ../common/targets/IL6.json --run-id my-run --gpu-hours-per-target 192 --n-workers 16
./launch_all.sh my-run          # or to launch all targets
```

| Flag | Meaning |
|---|---|
| `--target` | path of a target record; the record names its structure and MSA files |
| `--run-id` | name of the run; relaunching with the same name resumes it |
| `--gpu-hours-per-target` | budget for the target, split evenly over the workers (benchmark: 192) |
| `--n-workers` | number of workers, one GPU each (benchmark: 16) |
| `--phase` | folder and Modal tag for the run, e.g. `smoke` or `benchmark` (default `benchmark`) |
| `--dry-run` | check the inputs and start nothing |

Modal apps are tagged with `method`, `phase` (from `--phase`), `target` (the record's `target_id`) and `run_id` (from `--run-id`).

## Panels

`scripts/04_build_panel.py` in each method folder picks the top N (24 by default) designs per target from the
collected results, one design per distinct sequence:

| Method | Order |
|---|---|
| bindcraft2 | BindCraft2's accepted designs by i_pDAE, highest first; filled from candidates that failed its filters by i_pTM |
| boltzgen | BoltzGen's `Filter` over the pooled designs |
| esmfold2 | mean ipTM of the four Hero critics |
| germinal | ipTM of Germinal's Protenix cofold, over every collected design |
| mber | designs that pass mBER's gate (ipTM ≥ 0.75, pLDDT ≥ 0.70) by ipTM |
| promera2 | mean CDR ipTM over scoring models |
| rfd4 | OpenFold3 interface PAE |

## Results

Collection writes one folder per target on the method's `runs` volume:

```
results/<phase>/<run-id>/<target>/designs.jsonl     one record per design
results/<phase>/<run-id>/<target>/run_manifest.json counts and GPU time used, per worker and in total
results/<phase>/<run-id>/<target>/MANIFEST.sha256   JSON map of file name to sha256
```

| Field | Meaning |
|---|---|
| `method` | design method used |
| `target_id` | e.g. `PDL1` |
| `design_id` | unique within the run |
| `vhh_sequence` | the full VHH sequence, framework and CDRs |
| `binder_chain` | `B` |
| `framework` | name of the framework the design was built on |
| `backbone_cif` | path of the design's structure on the runs volume |
| `gpu_seconds` | GPU time attributed to this design |
| `tool_version` | the upstream tool and version |
| `created_utc` | ISO-8601 time |

Each method adds its own scores and bookkeeping fields, listed in its README. Scores come from different structure predictors and are not comparable between methods.

## Budget and Accounting

Each collection writes the time used, per worker and in total, to `run_manifest.json` beside
`designs.jsonl`, and each method's `scripts/05_gpu_accounting.py` prints it in GPU-hours:

```bash
mkdir -p results
modal volume get benchbench-vhh-mber-runs results/benchmark/my-run results   # in mber/; each method has its own runs volume
python scripts/05_gpu_accounting.py --designs-dir results/my-run
```

`common/modal_billing.py --run-id my-run --start <date>` prints what Modal billed for the run's apps,
in dollars per method and target. Modal's billing report also
covers model loading, input preparation and collection.

## Targets

`common/targets/` has one record per target (`<TARGET>.json`). A record contains paths to its structure and MSA relative to itself (`structures/<TARGET>.cif`, `msas/<TARGET>.a3m`). Each target is the construct of a purchasable antigen as a single chain `A`. Structures are AlphaFold DB models cropped to the construct, except MSLN, which is an AlphaFold2 fold of the construct due to the low pLDDT of the AlphaFold DB structure.

| Target | UniProt | Residues | Length | Vendor |
|---|---|---|---|---|
| CD33 | [P20138](https://www.uniprot.org/uniprotkb/P20138/entry) | 18–259 | 242 | [Sino Biological 12238-HCCH](https://www.sinobiological.com/recombinant-proteins/human-cd33-siglec-3-12238-hcch) |
| CSF1R | [P07333](https://www.uniprot.org/uniprotkb/P07333/entry) | 20–512 | 493 | [Sino Biological 10161-HNAH](https://www.sinobiological.com/recombinant-proteins/human-mcsf-r-csf1r-10161-hnah) |
| CSF2 | [P04141](https://www.uniprot.org/uniprotkb/P04141/entry) | 18–144 | 127 | [Sino Biological 10015-HNAH](https://www.sinobiological.com/recombinant-proteins/human-gm-csf-csf2-10015-hnah) |
| DLL4 | [Q9NR61](https://www.uniprot.org/uniprotkb/Q9NR61/entry) | 27–524 | 498 | [Sino Biological 10171-HCCH](https://www.sinobiological.com/recombinant-proteins/human-dll4-10171-hcch) |
| FGF1 | [P05230](https://www.uniprot.org/uniprotkb/P05230/entry) | 16–155 | 140 | [Sino Biological 10013-HNAE](https://www.sinobiological.com/recombinant-proteins/human-afgf-fgf1-10013-hnae) |
| ICAM1 | [P05362](https://www.uniprot.org/uniprotkb/P05362/entry) | 28–480 | 453 | [Sino Biological 10346-HCCH](https://www.sinobiological.com/recombinant-proteins/human-icam-1-cd54-10346-hcch) |
| IFNA2 | [P01563](https://www.uniprot.org/uniprotkb/P01563/entry) | 24–188 | 165 | [Sino Biological 13833-HNAY](https://www.sinobiological.com/recombinant-proteins/human-ifn-alpha-2-ifna2-13833-hnay) |
| IGF1 | [P05019](https://www.uniprot.org/uniprotkb/P05019/entry) | 49–118 | 70 | [Sino Biological 10598-HNAE](https://www.sinobiological.com/recombinant-proteins/human-igf-1-10598-hnae) |
| IL13 | [P35225](https://www.uniprot.org/uniprotkb/P35225/entry) | 21–132 | 112 | [Sino Biological 10369-HNAC](https://www.sinobiological.com/recombinant-proteins/human-il-13-10369-hnac) |
| IL18 | [Q14116](https://www.uniprot.org/uniprotkb/Q14116/entry) | 37–193 | 157 | [Sino Biological 10119-HNCE](https://www.sinobiological.com/recombinant-proteins/human-il18-il-18-10119-hnce) |
| IL1B | [P01584](https://www.uniprot.org/uniprotkb/P01584/entry) | 117–269 | 153 | [Sino Biological 10139-HNAE](https://www.sinobiological.com/recombinant-proteins/human-il-1-beta-il1b-10139-hnae) |
| IL1RL1 | [Q01638](https://www.uniprot.org/uniprotkb/Q01638/entry) | 19–328 | 310 | [Sino Biological 10105-HCCH](https://www.sinobiological.com/recombinant-proteins/human-il1rl1-der4-10105-hcch) |
| IL20 | [Q9NYY1](https://www.uniprot.org/uniprotkb/Q9NYY1/entry) | 25–176 | 152 | [Sino Biological 13060-HNAE](https://www.sinobiological.com/recombinant-proteins/human-il-20-13060-hnae) |
| IL6 | [P05231](https://www.uniprot.org/uniprotkb/P05231/entry) | 30–212 | 183 | [Sino Biological 10395-HNAE](https://www.sinobiological.com/recombinant-proteins/human-il-6-10395-hnae) |
| IL7R | [P16871](https://www.uniprot.org/uniprotkb/P16871/entry) | 21–239 | 219 | [Abcam ab287915](https://www.abcam.com/en-us/products/proteins-peptides/recombinant-human-il7ra-protein-ab287915) |
| LAG3 | [P18627](https://www.uniprot.org/uniprotkb/P18627/entry) | 23–440 | 418 | [Sino Biological 16498-HNAH](https://www.sinobiological.com/recombinant-proteins/human-lag3-cd223-16498-hnah) |
| MSLN | [Q13421](https://www.uniprot.org/uniprotkb/Q13421/entry) | 296–580 | 285 | [Sino Biological 13128-HNCH](https://www.sinobiological.com/recombinant-proteins/human-msln-mesothelin-13128-hnch) |
| NTRK1 | [P04629](https://www.uniprot.org/uniprotkb/P04629/entry) | 34–407 | 374 | [MedChemExpress HY-P7308](https://www.medchemexpress.com/recombinant-proteins/trka-protein-human-hek293.html) |
| PDL1 | [Q9NZQ7](https://www.uniprot.org/uniprotkb/Q9NZQ7/entry) | 19–238 | 220 | [Sino Biological 10084-HNAH](https://www.sinobiological.com/recombinant-proteins/human-pd-l1-b7-h1-10084-hnah) |
| TGFA | [P01135](https://www.uniprot.org/uniprotkb/P01135/entry) | 40–89 | 50 | [Sino Biological 11252-HNAE](https://www.sinobiological.com/recombinant-proteins/human-tgfa-tgf-alpha-11252-hnae) |

## Frameworks

`common/frameworks/vhh_frameworks.csv` is the pool of 15 VHH frameworks, and
`common/frameworks/structures/` has one structure per framework, numbered 1..N along `vhh_seq`.
Each is a VHH domain of a clinical or development-stage nanobody therapeutic in Thera-SAbDab, with its three
CDRs removed. Length is that of the native VHH.

| Framework | Parent therapeutic (code) | Domain | Length | Target | Status |
|---|---|---|---|---|---|
| Caplacizumab | Caplacizumab (ALX-0081) | VHH | 128 | vWF A1 domain | Approved |
| Sonelokimab1 | Sonelokimab (M1095) | VHH1 | 123 | IL-17A/F | Phase 3 |
| Vobarilizumab | Vobarilizumab (ALX-0061) | VHH1 | 121 | IL-6R | Phase 2 |
| Lunsekimig2 | Lunsekimig (SAR443765) | VHH1 | 117 | TSLP | Phase 2 |
| Lunsekimig3 | Lunsekimig (SAR443765) | VHH1 | 127 | TSLP | Phase 2 |
| Erfonrilimab | Erfonrilimab (KN046) | VHH1 | 128 | PD-L1 | Phase 3 |
| Erfonrilimab-VHH2 | Erfonrilimab (KN046) | VHH2 | 128 | CTLA-4 | Phase 3 |
| Isecarosmab | Isecarosmab (M6495) | VHH1 | 124 | ADAMTS-5 | Phase 1/2 |
| Gontivimab | Gontivimab (ALX-0171) | VHH1 | 126 | RSV F glycoprotein | Discontinued |
| Lofacimig | Lofacimig (KN060) | VHH1 | 130 | Factor XI | Phase 2/3 |
| Lofacimig-VHH2 | Lofacimig (KN060) | VHH2 | 125 | Factor XI | Phase 2/3 |
| Podentamig1 | Podentamig (HPN217) | VHH1 | 119 | BCMA | Phase 1/2 |
| Podentamig1-VHH2 | Podentamig (HPN217) | VHH2 | 115 | CD3 / albumin arm | Phase 1/2 |
| Gocatamig2 | Gocatamig (HPN328) | VHH1 | 117 | DLL3 | Phase 1/2 |
| Brivekimig1 | Brivekimig (SAR442970) | VHH1 | 124 | OX40L | Phase 2 |

- A framework is drawn uniformly at random per design or trajectory.
- The framework residues are fixed; the three CDRs are designed at the framework's native lengths
  (`cdrh1_len`, `cdrh2_len`, `cdrh3_len`).
- The `sequence` column is the framework with `<cdrh1>`, `<cdrh2>` and `<cdrh3>` markers where the
  CDRs go; `vhh_seq` is the native VHH.
