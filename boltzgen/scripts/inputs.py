"""BoltzGen inputs for one target: a scaffold YAML and structure per framework, and the design spec.

The framework pool is a CSV in the format of common/frameworks/vhh_frameworks.csv plus one
<name>.cif per framework, numbered 1..N in the order of `vhh_seq`. Each scaffold keeps the framework
structure fixed and marks the three CDRs for design at their native lengths. The spec lists every
scaffold; BoltzGen draws one per design.
"""
import csv
import hashlib
import pathlib
import re

BINDER_CHAIN = "B"            # the VHH chain in the designed complex; the target is chain A
MARKER_RE = re.compile(r"<cdrh([123])>")


def sha256(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def cdr_spans(template: str, lens: tuple[int, int, int]) -> tuple[list[tuple[int, int]], int]:
    """The 1-indexed (start, end) residue span of each CDR in a framework's `sequence` template
    (letters with <cdrhN> markers) when marker N is expanded to lens[N-1] residues, and the total
    VHH length."""
    pos, spans = 0, []
    for part in re.split(r"(<cdrh[123]>)", template):
        m = MARKER_RE.fullmatch(part)
        if m:
            n = lens[int(m.group(1)) - 1]
            spans.append((pos + 1, pos + n))
            pos += n
        else:
            pos += len(part)
    return spans, pos


def load_frameworks(csv_path: pathlib.Path) -> list[dict]:
    """The pool as [{name, spans, lens, vhh_seq, base_therapeutic, target}]. Exits with a message if a
    row's markers, CDR lengths, CDR sequences and vhh_seq do not agree."""
    rows = list(csv.DictReader(open(csv_path, newline="")))
    fws = []
    for r in rows:
        name = r["name"]
        lens = (int(r["cdrh1_len"]), int(r["cdrh2_len"]), int(r["cdrh3_len"]))
        if len(MARKER_RE.findall(r["sequence"])) != 3:
            raise SystemExit(f"{name}: sequence template must have exactly 3 <cdrhN> markers")
        spans, total = cdr_spans(r["sequence"], lens)
        vhh = r["vhh_seq"].strip().upper()
        if total != len(vhh):
            raise SystemExit(f"{name}: expanded template len {total} != vhh_seq len {len(vhh)}")
        for i, (s, e) in enumerate(spans, start=1):
            want = r[f"cdrh{i}_seq"].strip().upper()
            got = vhh[s - 1:e]
            if got != want:
                raise SystemExit(f"{name}: CDR{i} span {s}..{e} = '{got}' != cdrh{i}_seq '{want}'")
        fws.append({"name": name, "spans": spans, "lens": lens, "vhh_seq": vhh,
                    "base_therapeutic": r.get("base_therapeutic", ""), "target": r.get("target", "")})
    return fws


def framework_pattern(fw: dict) -> str:
    """A regular expression matching any VHH built on this framework: its framework residues as
    they are, and any residues at each CDR's native length."""
    seq, parts, pos = fw["vhh_seq"], [], 0
    for start, end in fw["spans"]:
        parts += [re.escape(seq[pos:start - 1]), ".{%d}" % (end - start + 1)]
        pos = end
    return "".join(parts) + re.escape(seq[pos:])


def _span_str(spans: list[tuple[int, int]]) -> str:
    return ",".join(f"{s}..{e}" for s, e in spans)


def write_framework_scaffold(fw: dict, cif_ref: str, dest_dir: pathlib.Path) -> pathlib.Path:
    """Write <dest_dir>/<name>.yaml: the framework structure at cif_ref is fixed, and the three CDR
    spans are designed (structure hidden, sequence designed) with no insertions."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    out = dest_dir / f"{fw['name']}.yaml"
    sp = _span_str(fw["spans"])
    c = BINDER_CHAIN
    out.write_text(
        f"# {fw['name']} ({fw['base_therapeutic']}, native target {fw['target']}).\n"
        f"# Framework fixed; CDR1/2/3 designed at lengths {fw['lens']}.\n"
        f"path: {cif_ref}\n"
        f"include:\n  - chain:\n      id: {c}\n"
        f"design:\n  - chain:\n      id: {c}\n      res_index: {sp}\n"
        f"structure_groups:\n"
        f"  - group:\n      id: {c}\n      visibility: 2\n"
        f"  - group:\n      id: {c}\n      visibility: 0\n      res_index: {sp}\n"
        f"reset_res_index:\n  - chain:\n      id: {c}\n"
    )
    return out


def stage_framework_cifs(fws: list[dict], struct_dir: pathlib.Path, dest: pathlib.Path) -> int:
    """Copy each framework's <name>.cif from struct_dir to dest with its single chain renamed to
    BINDER_CHAIN, in both the auth and label chain ids (BoltzGen matches chains by label id).
    Coordinates, sequence and residue numbering are unchanged. Returns how many were written; a
    framework with no structure in struct_dir is skipped."""
    dest.mkdir(parents=True, exist_ok=True)
    import gemmi
    n = 0
    for fw in fws:
        src = struct_dir / f"{fw['name']}.cif"
        if not src.exists():
            continue
        doc = gemmi.cif.read(str(src))
        blk = doc.sole_block()
        for tag in ("_atom_site.auth_asym_id", "_atom_site.label_asym_id",
                    "_struct_asym.id", "_entity_poly.pdbx_strand_id", "_struct_ref_seq.pdbx_strand_id"):
            col = blk.find_loop(tag)
            if col:
                for i in range(len(col)):
                    col[i] = BINDER_CHAIN
            elif blk.find_value(tag) is not None:
                blk.set_pair(tag, BINDER_CHAIN)
        doc.write_file(str(dest / f"{fw['name']}.cif"))
        n += 1
    return n


def write_spec(target_id: str, chains: list[str], cif_ref: str, scaffold_ref_dir: str,
               framework_names: list[str], spec_dir: pathlib.Path) -> pathlib.Path:
    """Write <spec_dir>/<target_id>.yaml: the target chains of the structure at cif_ref, and the list
    of scaffold YAMLs. No binding site is given."""
    spec_dir.mkdir(parents=True, exist_ok=True)
    out = spec_dir / f"{target_id}.yaml"
    inc = "\n".join(f"        - chain:\n            id: {ch}" for ch in chains)
    scaf = "\n".join(f"        - {scaffold_ref_dir}/{n}.yaml" for n in framework_names)
    out.write_text(
        f"# BoltzGen VHH design against {target_id}, no binding site given.\n"
        f"# Target chain(s) {chains}; binder on chain {BINDER_CHAIN}.\n"
        f"# {len(framework_names)} frameworks, one drawn per design, native CDR lengths.\n"
        f"entities:\n"
        f"  - file:\n"
        f"      path: {cif_ref}\n"
        f"      include:\n{inc}\n"
        f"  - file:\n"
        f"      path:\n{scaf}\n"
    )
    return out
