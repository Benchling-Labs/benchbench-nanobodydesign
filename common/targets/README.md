# Targets

One record per target, in one schema that every design method reads. Each method turns a record into
its own tool's input.

## Files
- `<TARGET>.json` — one record per target. Paths inside a record are relative to the record's folder.
- `structures/<TARGET>.cif` — the target structure each record's `structure.local_path` points to
  (sha256 in `structure.crop_sha256`).
- `msas/<TARGET>.a3m` — the target's multiple sequence alignment (ColabFold search), named by the
  record's `msa` and used by the OpenFold3 cofold step (rfd4) and Germinal's Protenix cofold.
- `structures/MSLN_cofold_template.cif` — the structure the OpenFold3 cofold step (rfd4) used as MSLN's
  template: the AlphaFold DB crop, where the designs were made against `structures/MSLN.cif`. For
  every other target the template is `structures/<TARGET>.cif`; a record names a different one in
  `structure.cofold_template`.

The records were built from each vendor's datasheet (the expressed construct and its residue range)
plus NCBI, UniProt and AlphaFoldDB; each record names its sources in `antigen`, `reagent` and
`provenance`.

## Record schema (v1.0)
| Field | Meaning |
|---|---|
| `schema_version` | `"1.0"` |
| `target_id` | short key, e.g. `PDL1` (filename stem) |
| `binder_type` | `"VHH"` — this is a VHH-only benchmark |
| `binder_chain` | `"B"` — reserved id for the designed binder; no target chain uses `B` |
| `target_chains` | ready-to-use map `{"A": {"type":"protein","sequence": ...}}` |
| `sequence` | convenience copy of the single target-chain sequence (biological construct; tags/scars/glycans excluded) |
| `length_aa`, `sequence_sha256` | length and integrity hash of `sequence` |
| `antigen` | `uniprot`, `reference_accession`, `afdb_model`, `source_range` (the construct's residue range, in the numbering `author_numbering` names), `author_numbering`, `species`, `expression_host`, `tag`, `protein_construction`, `molecule_mass` |
| `structure` | AlphaFoldDB crop: `format`, `local_path`, `crop_sha256`, `afdb_entry`, `afdb_version`, `afdb_residue_span`, `residues_modelled`, `sequence_identity_to_crop`, `coverage_of_crop`, `mean_plddt`, `fraction_plddt_below70`, `notes`. Single chain `A`. MSLN's structure is an AlphaFold2 re-fold instead of an AlphaFoldDB crop, so it has `source`, `method`, `residue_numbering`, `sequence_identity`, `replaces` and `built_utc` in place of the `afdb_*`, `sequence_identity_to_crop`, `coverage_of_crop` and `notes` fields, and `cofold_template` (see Files). |
| `msa` | path of the target's MSA (a3m), relative to the record; rfd4 and germinal need it |
| `epitope` | `null` by design: no hotspots are baked in. |
| `reagent` | `vendor`, `catalog`, `url` of the purchased antigen |
| `provenance` | `source` (which vendor datasheet the construct was taken from), `built_utc` |

`structure.residues_modelled` can be shorter than `length_aa` (e.g. IL1RL1: 305 of 310).
A consumer that folds the crop must size its inputs to `residues_modelled`.

## Loading a target
```python
import json, pathlib
TARGETS = pathlib.Path("common/targets")

def load(target_id):
    return json.loads((TARGETS / f"{target_id}.json").read_text())

t = load("PDL1")
seq        = t["sequence"]                 # target antigen sequence (design against this)
chains     = t["target_chains"]            # {"A": {"type":"protein","sequence":...}}
struct     = TARGETS / t["structure"]["local_path"]   # structure crop, common/targets/structures/<KEY>.cif
binder_ch  = t["binder_chain"]             # "B" — emit the VHH on this chain
```

## How the methods use a target
- Designs are made against `target_chains` as given: the single-chain crop, not re-cropped or
  renumbered. mBER is the exception; it crops the chain around a random surface residue for each
  trajectory.
- The target is chain `A` and the designed VHH is chain `B`.
- Every method writes full VHH sequences. A method that generates backbones adds its own
  sequence-design step.
- No hotspots are given, and no method filters on an epitope.
