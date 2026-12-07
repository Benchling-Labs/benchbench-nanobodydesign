"""The shared VHH framework pool in the form Germinal's VHH run settings use.

Reads a CSV in the format of common/frameworks/vhh_frameworks.csv. For each framework it locates the
three CDR sequences in `vhh_seq` and returns the 0-based CDR positions, the CDR lengths and the four
framework lengths (before CDR1, between the CDRs, after CDR3), with the path of the framework's
structure, <structures_dir>/<name>.cif.
"""
import csv
import pathlib


def _cdr_positions(vhh_seq, cdr_seqs, cdr_lens):
    """The 0-based positions of the three CDRs in vhh_seq, as one sorted list. Raises if a CDR sequence
    does not have its stated length or does not occur exactly once."""
    positions = []
    for i, (seq, ln) in enumerate(zip(cdr_seqs, cdr_lens), start=1):
        if len(seq) != ln:
            raise ValueError(f"cdrh{i} seq len {len(seq)} != declared cdrh{i}_len {ln}")
        p = vhh_seq.find(seq)
        if p < 0:
            raise ValueError(f"cdrh{i} seq {seq!r} not found in vhh_seq")
        if vhh_seq.find(seq, p + 1) != -1:
            raise ValueError(f"cdrh{i} seq {seq!r} occurs more than once in vhh_seq (ambiguous mask)")
        positions.extend(range(p, p + ln))
    return sorted(positions)


def _fw_lengths(cdr_positions, cdr_lens, seq_len):
    """[FW1, FW2, FW3, FW4]: the framework residues before CDR1, between CDR1 and CDR2, between CDR2 and
    CDR3, and after CDR3. Germinal computes the CDR positions from the first three and the binder length
    from all four."""
    s1 = cdr_positions[0]
    s2 = cdr_positions[cdr_lens[0]]
    s3 = cdr_positions[cdr_lens[0] + cdr_lens[1]]
    fw4 = seq_len - (s3 + cdr_lens[2])
    return [s1, s2 - s1 - cdr_lens[0], s3 - s2 - cdr_lens[1], fw4]


def _reconstruct_positions(cdr_lens, fw_lens):
    """The CDR positions Germinal derives from (cdr_lengths, fw_lengths), as
    germinal.utils.compute_cdr_positions does."""
    cumulative, positions = 0, []
    for i, cl in enumerate(cdr_lens):
        fw = fw_lens[i] + cumulative
        positions.extend(range(fw, fw + cl))
        cumulative = fw + cl
    return positions


def load_frameworks(csv_path, structures_dir):
    """The pool as a list of {name, vhh_seq, cdr_positions, cdr_lengths, fw_lengths, framework_positions,
    cif}. Raises if a framework's lengths do not reproduce its CDR positions or do not add up to the
    length of vhh_seq."""
    csv_path, structures_dir = pathlib.Path(csv_path), pathlib.Path(structures_dir)
    out = []
    for r in csv.DictReader(open(csv_path)):
        vhh = r["vhh_seq"]
        cdr_seqs = [r[f"cdrh{i}_seq"] for i in (1, 2, 3)]
        cdr_lens = [int(r[f"cdrh{i}_len"]) for i in (1, 2, 3)]
        cdr_pos = _cdr_positions(vhh, cdr_seqs, cdr_lens)
        fw_pos = [i for i in range(len(vhh)) if i not in set(cdr_pos)]
        fw_lens = _fw_lengths(cdr_pos, cdr_lens, len(vhh))
        # Germinal recomputes the CDR positions from the lengths; they have to match
        if _reconstruct_positions(cdr_lens, fw_lens) != cdr_pos:
            raise ValueError(f"{r['name']}: fw_lengths {fw_lens} do not regenerate cdr_positions "
                             f"(non-contiguous CDR layout?) — refusing an inconsistent framework mask")
        # Germinal takes the binder length as sum(fw_lengths) + sum(cdr_lengths)
        if sum(fw_lens) + sum(cdr_lens) != len(vhh):
            raise ValueError(f"{r['name']}: sum(fw_lengths)+sum(cdr_lengths)={sum(fw_lens)+sum(cdr_lens)} "
                             f"!= len(vhh_seq)={len(vhh)} — framework length inconsistent")
        out.append({
            "name": r["name"],
            "vhh_seq": vhh,
            "cdr_positions": cdr_pos,
            "cdr_lengths": cdr_lens,
            "fw_lengths": fw_lens,
            "framework_positions": fw_pos,         # every position that is not in a CDR
            "cif": str(structures_dir / f"{r['name']}.cif"),
        })
    if not out:
        raise ValueError(f"no frameworks parsed from {csv_path}")
    return out
