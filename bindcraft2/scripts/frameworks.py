#!/usr/bin/env python3
"""The shared VHH framework pool as BindCraft2 needs it: a folded structure plus a CDR design mask.

Each row of vhh_frameworks.csv has a `sequence` template with <cdrh1/2/3> markers. Expanding the markers
with the row's cdrh{N}_seq reconstructs vhh_seq, and the marker offsets give each CDR's (start, length)
in 1-indexed vhh_seq coordinates. The folded structures are numbered 1..len(vhh_seq), so those
coordinates apply to them directly. CDR lengths are the native ones, used exactly.
"""
import csv
import os
import re
from dataclasses import dataclass

MARKER_RE = re.compile(r"<(cdrh[123])>")


@dataclass(frozen=True)
class Framework:
    name: str
    vhh_seq: str
    cdr_ranges: tuple          # ((start,len),(start,len),(start,len)) 1-indexed in vhh_seq for CDR1,2,3
    cif_path: str | None       # AF2-folded structure, or None when no structures dir was given


def cdr_ranges_from_template(template: str, cdr_seqs: list, cdr_lens: list) -> tuple:
    """Expand <cdrhN> markers to reconstruct vhh_seq and return each CDR's (start,len), 1-indexed in vhh_seq.
    Raises on a wrong marker set or order, or a CDR whose length is not the native one."""
    parts = MARKER_RE.split(template)              # [fr0, 'cdrh1', fr1, 'cdrh2', fr2, 'cdrh3', fr3]
    markers = [p for p in parts if p.startswith("cdrh")]
    segs = [p for p in parts if not p.startswith("cdrh")]
    if markers != ["cdrh1", "cdrh2", "cdrh3"]:
        raise ValueError(f"expected markers <cdrh1><cdrh2><cdrh3> in order, got {markers}")
    if len(segs) != 4:
        raise ValueError(f"expected 4 framework segments around 3 CDRs, got {len(segs)}")
    seq_parts, ranges, pos = [], [], 0             # pos = 0-indexed running length
    for i in range(3):
        seq_parts.append(segs[i]); pos += len(segs[i])
        if len(cdr_seqs[i]) != cdr_lens[i]:
            raise ValueError(f"cdrh{i+1}: cdr_seq len {len(cdr_seqs[i])} != cdrh{i+1}_len {cdr_lens[i]}")
        ranges.append((pos + 1, cdr_lens[i]))      # 1-indexed start
        seq_parts.append(cdr_seqs[i]); pos += cdr_lens[i]
    seq_parts.append(segs[3])
    return "".join(seq_parts), tuple(ranges)


def load_framework_pool(csv_path: str, structures_dir: str | None = None) -> list:
    """Load and validate every framework. structures_dir holds the folded <name>.cif files."""
    pool = []
    with open(csv_path, newline="") as fh:
        for r in csv.DictReader(fh):
            lens = [int(r[f"cdrh{i}_len"]) for i in (1, 2, 3)]
            seqs = [r[f"cdrh{i}_seq"] for i in (1, 2, 3)]
            vhh, ranges = cdr_ranges_from_template(r["sequence"], seqs, lens)
            if vhh != r["vhh_seq"]:
                raise ValueError(f"{r['name']}: reconstructed VHH != vhh_seq column")
            cif = os.path.join(structures_dir, f"{r['name']}.cif") if structures_dir else None
            pool.append(Framework(r["name"], vhh, ranges, cif))
    if not pool:
        raise ValueError(f"no frameworks in {csv_path}")
    return pool


def mutate_positions(fw: Framework, chain: str) -> str:
    """BC2 scaffold-edit string: the 3 CDRs as DESIGN(+CONTACT) spans at native fixed length (no `!`, no resize).
    Everything NOT listed is held framework (template-retained). `chain` is the folded structure's binder chain."""
    return ",".join(f"{chain}{start}-{start + length - 1}" for start, length in fw.cdr_ranges)
