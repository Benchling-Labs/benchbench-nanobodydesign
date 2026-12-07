"""The shared framework pool for esmfold2: pool rows and the masked binder prompt of a framework."""
from __future__ import annotations

import csv as _csv
import hashlib
import re
from pathlib import Path


MUTABLE_TOKEN = "#"                      # the public cookbook's mask token
_MARKER = re.compile(r"<(cdrh[123])>")   # the canonical framework template markers


def load_frameworks_from_text(csv_text: str) -> list[dict]:
    """The text of a framework pool CSV as [{name, sequence, lengths}]. Each row's `sequence` is the
    framework template with <cdrh1/2/3> markers; lengths are [n, n] per CDR from the cdrh*_len columns,
    the native length used exactly."""
    fws = []
    for r in _csv.DictReader(csv_text.splitlines()):
        seq = r["sequence"]
        for mk in ("<cdrh1>", "<cdrh2>", "<cdrh3>"):
            assert mk in seq, f"{r['name']}: missing {mk}"
        n1, n2, n3 = int(r["cdrh1_len"]), int(r["cdrh2_len"]), int(r["cdrh3_len"])
        fws.append({"name": r["name"], "sequence": seq,
                    "lengths": {"cdrh1": [n1, n1], "cdrh2": [n2, n2], "cdrh3": [n3, n3]}})
    return fws


def build_masked_prompt(framework: dict) -> str:
    """The binder prompt for a framework: its literal scaffold with each `<cdrhN>` region replaced by
    MUTABLE_TOKEN * (native CDR length). This is the cookbook's `binder_sequence`."""
    seq = framework["sequence"]
    lengths = framework["lengths"]
    out = _MARKER.sub(lambda m: MUTABLE_TOKEN * int(lengths[m.group(1)][0]), seq)
    assert "<" not in out and ">" not in out, f"{framework['name']}: unresolved marker in {out!r}"
    return out


def load_pool(csv_path: str | Path):
    """(frameworks, sha256 of the file's bytes) from a framework pool CSV."""
    p = Path(csv_path)
    return load_frameworks_from_text(p.read_text()), hashlib.sha256(p.read_bytes()).hexdigest()
