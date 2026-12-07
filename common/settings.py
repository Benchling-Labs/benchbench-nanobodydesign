"""Settings for the BenchBench-VHH scripts.

Shared settings (S3, Modal volume names, local folders) are read from config.yaml next to this file.
Per-run tags are environment variables that each launcher sets for the workers it starts:
BENCHBENCH_VHH_PHASE, BENCHBENCH_VHH_TARGET and BENCHBENCH_VHH_RUN_ID.

config.yaml is not copied into the Modal images. Modal functions must be declared with
env=container_env(), which passes the settings and tags to the container as BENCHBENCH_VHH_*
variables; inside a container this module reads them from there.

The Modal environment is not set here: Modal's own MODAL_ENVIRONMENT or the active profile decides.
"""
import os
from pathlib import Path

PREFIX = "BENCHBENCH_VHH_"
TAGS = ("PHASE", "TARGET", "RUN_ID")
CONFIG_PATH = Path(__file__).resolve().parent / "config.yaml"
TARGETS_DIR = Path(__file__).resolve().parent / "targets"      # <KEY>.json records and structures/<KEY>.cif


def _load() -> dict:
    """Settings as a flat dict: S3_BUCKET, S3_PREFIX, AWS_SECRET, AWS_SECRET_ENVIRONMENT, WORKDIR, OUTDIR
    and VOLUME_<NAME>.
    Read from config.yaml when it is present, else from the BENCHBENCH_VHH_* variables of a container.
    """
    if not CONFIG_PATH.exists():
        return {k[len(PREFIX):]: v for k, v in os.environ.items()
                if k.startswith(PREFIX) and k[len(PREFIX):] not in TAGS}
    import yaml
    cfg = yaml.safe_load(CONFIG_PATH.read_text())
    flat = {"S3_BUCKET": cfg["s3"]["bucket"], "S3_PREFIX": cfg["s3"]["prefix"],
            "AWS_SECRET": cfg["s3"]["aws_secret"],
            "AWS_SECRET_ENVIRONMENT": cfg["s3"].get("aws_secret_environment"),
            "WORKDIR": cfg["local"]["workdir"], "OUTDIR": cfg["local"]["outdir"]}
    flat.update({f"VOLUME_{name.upper()}": value for name, value in cfg["volumes"].items()})
    return {k: str(v) for k, v in flat.items() if v}


_SETTINGS = _load()
S3_BUCKET = _SETTINGS.get("S3_BUCKET")
S3_PREFIX = _SETTINGS.get("S3_PREFIX")
AWS_SECRET = _SETTINGS.get("AWS_SECRET")
AWS_SECRET_ENVIRONMENT = _SETTINGS.get("AWS_SECRET_ENVIRONMENT")
WORKDIR = _SETTINGS.get("WORKDIR")
OUTDIR = _SETTINGS.get("OUTDIR")


def load_target(record_path) -> dict:
    """The target record at record_path, with the files it names under "files". Paths in a record are
    relative to the record's folder: structure (structure.local_path), template
    (structure.cofold_template, else the structure) and msa (the record's msa; None when it has none).
    Exits when the record or its structure is missing, or the structure does not match
    structure.crop_sha256.
    """
    import hashlib
    import json
    path = Path(record_path).resolve()
    if not path.is_file():
        raise SystemExit(f"no target record at {path}")
    record = json.loads(path.read_text())
    structure = record["structure"]
    cif = path.parent / structure["local_path"]
    if not cif.is_file() or hashlib.sha256(cif.read_bytes()).hexdigest() != structure["crop_sha256"]:
        raise SystemExit(f"{record['target_id']}: structure file {cif} is missing or does not match crop_sha256")
    record["files"] = {"structure": cif,
                       "template": path.parent / structure.get("cofold_template", structure["local_path"]),
                       "msa": path.parent / record["msa"] if record.get("msa") else None}
    return record


def targets_in(designs_dir) -> list[str]:
    """Target ids with results in designs_dir (<T>/designs.jsonl or <T>.jsonl), in alphabetical order."""
    d = Path(designs_dir)
    return sorted({p.parent.name for p in d.glob("*/designs.jsonl")} | {p.stem for p in d.glob("*.jsonl")})


def panel_targets() -> list[str]:
    """Target ids of the benchmark panel: every <KEY>.json in common/targets, in alphabetical order."""
    return sorted(p.stem for p in TARGETS_DIR.glob("*.json"))


def volume(name: str) -> str:
    """The Modal volume name config.yaml gives under volumes.<name>."""
    return _SETTINGS[f"VOLUME_{name.upper()}"]


def runs_volume(method: str) -> str:
    return volume(f"{method}_runs")


def weights_volume(method: str) -> str:
    return volume(f"{method}_weights")


def aws_secrets() -> list:
    """The Modal secrets a function needs to reach S3: empty when no bucket is configured."""
    if not S3_BUCKET:
        return []
    if not AWS_SECRET:
        raise SystemExit("config.yaml sets s3.bucket, so s3.aws_secret must name a Modal secret "
                         "holding AWS credentials")
    import modal
    return [modal.Secret.from_name(AWS_SECRET, environment_name=AWS_SECRET_ENVIRONMENT)]


def run_tags(method: str) -> dict:
    """Modal app tags: method, plus phase / target / run_id when the launcher has set them."""
    tags = {"method": method, **{t.lower(): os.environ.get(PREFIX + t) for t in TAGS}}
    return {k: v for k, v in tags.items() if v}


def container_env() -> dict:
    """The settings and the per-run tags, as BENCHBENCH_VHH_* variables to pass to a Modal function
    as env=."""
    env = {PREFIX + k: v for k, v in _SETTINGS.items()}
    env.update({PREFIX + t: os.environ[PREFIX + t] for t in TAGS if os.environ.get(PREFIX + t)})
    return env
