"""Loader for the VHH framework pool.

Reads the pool CSV (common/frameworks/vhh_frameworks.csv) by its columns and derives, for each
framework, the three CDR residue spans in 1..N numbering, where N is the length of vhh_seq and
position i is residue i of the framework's structure at <structures_dir>/<name>.cif. CDR lengths
are the framework's own cdrh{i}_len.

Standard library only, so it imports both locally and inside the Modal image.
"""
from __future__ import annotations

import csv
import re
from dataclasses import dataclass

_MARKER_RE = re.compile(r"<cdrh[123]>")
_REQUIRED_COLS = (
    "name", "sequence", "vhh_seq",
    "cdrh1_seq", "cdrh2_seq", "cdrh3_seq",
    "cdrh1_len", "cdrh2_len", "cdrh3_len",
)


@dataclass(frozen=True)
class Framework:
    """One VHH framework.

    cdr_spans are (start, end) 1-based INCLUSIVE residue positions into vhh_seq, which equal
    the residue numbering (label_seq_id == auth_seq_id == position in vhh_seq) of the
    structure at <structures_dir>/<name>.cif.
    """

    name: str
    fr_template: str              # the `sequence` column, with <cdrh1/2/3> markers
    vhh_seq: str                  # full native VHH sequence (1..N == structure numbering)
    cdr_seqs: tuple[str, str, str]
    cdr_lens: tuple[int, int, int]
    cdr_spans: tuple[tuple[int, int], tuple[int, int], tuple[int, int]]

    @property
    def n_res(self) -> int:
        return len(self.vhh_seq)


def _spans(name: str, fr_template: str, vhh_seq: str,
           cdr_seqs: tuple[str, str, str], cdr_lens: tuple[int, int, int]):
    """The three CDR spans: the row's cdrh{i}_seq are substituted into the template's markers,
    and the result must equal vhh_seq exactly."""
    parts = _MARKER_RE.split(fr_template)
    if len(parts) != 4:
        raise ValueError(f"{name}: `sequence` has {len(parts) - 1} CDR markers, expected 3")
    for i, (seq, ln) in enumerate(zip(cdr_seqs, cdr_lens), 1):
        if len(seq) != ln:
            raise ValueError(f"{name}: cdrh{i}_len={ln} != len(cdrh{i}_seq)={len(seq)} ({seq!r})")
    recon = (parts[0] + cdr_seqs[0] + parts[1] + cdr_seqs[1]
             + parts[2] + cdr_seqs[2] + parts[3])
    if recon != vhh_seq:
        raise ValueError(f"{name}: marker-substituted template != vhh_seq\n  got {recon}\n  exp {vhh_seq}")
    spans = []
    cur = len(parts[0])                 # residues before CDR1 (0-based count of FR0)
    for i in range(3):
        start = cur + 1                 # 1-based inclusive
        end = cur + cdr_lens[i]
        spans.append((start, end))
        cur = end + len(parts[i + 1])   # advance past this CDR and the following FR segment
    return tuple(spans)


def load_frameworks(csv_path: str) -> list[Framework]:
    """Load every framework from the pool CSV. Checks the required columns and, per row, that the
    template with its native CDR sequences reconstructs vhh_seq."""
    out: list[Framework] = []
    with open(csv_path, newline="") as fh:
        reader = csv.DictReader(fh)
        missing = [c for c in _REQUIRED_COLS if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{csv_path}: missing columns {missing}")
        for row in reader:
            name = row["name"].strip()
            fr_template = row["sequence"].strip()
            vhh_seq = row["vhh_seq"].strip()
            cdr_seqs = (row["cdrh1_seq"].strip(), row["cdrh2_seq"].strip(), row["cdrh3_seq"].strip())
            cdr_lens = (int(row["cdrh1_len"]), int(row["cdrh2_len"]), int(row["cdrh3_len"]))
            spans = _spans(name, fr_template, vhh_seq, cdr_seqs, cdr_lens)
            out.append(Framework(name, fr_template, vhh_seq, cdr_seqs, cdr_lens, spans))
    if not out:
        raise ValueError(f"{csv_path}: no framework rows")
    names = [f.name for f in out]
    if len(set(names)) != len(names):
        raise ValueError(f"{csv_path}: duplicate framework names")
    return out

