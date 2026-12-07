"""The time a Germinal run has used, kept in two small JSON files in the run's output folder.

worker.py adds to it after every trajectory, so a run that is restarted continues with what is left
of its budget. Each write goes to the file holding the lower value, and the time used is the larger
of the two. Standard library only.
"""
from __future__ import annotations

import json
import os

CLOCK_BASENAMES = (".budget_clock.json", ".budget_clock.1.json")


def _read(path: str) -> float | None:
    """Seconds in one clock file; None if the file is absent or cannot be read."""
    try:
        with open(path) as fh:
            return max(0.0, float(json.load(fh)["consumed_seconds"]))
    except (OSError, ValueError, KeyError, TypeError):
        return None


def saved_seconds(results_dir: str) -> list[float]:
    """The value of each clock file in results_dir that can be read."""
    values = [_read(os.path.join(results_dir, name)) for name in CLOCK_BASENAMES]
    return [v for v in values if v is not None]


def read_consumed(results_dir: str) -> float:
    """Seconds used so far, over all attempts: the larger of the two clock files. 0.0 for a folder
    with no clock and no designs. The worker writes the clock before Germinal starts, so a folder
    that has designs but no clock raises, as does a folder whose clock files exist and cannot be
    read. Germinal creates its designs tables empty at start-up; an empty table is not counted as
    designs.
    """
    values = saved_seconds(results_dir)
    if values:
        return max(values)
    if any(os.path.exists(os.path.join(results_dir, name)) for name in CLOCK_BASENAMES):
        raise RuntimeError(f"no clock file in {results_dir} can be read; "
                           "not restarting its budget from zero")
    for sub in ("redesign_candidates", "accepted"):
        table = os.path.join(results_dir, sub, "designs.csv")
        if os.path.exists(table) and os.path.getsize(table) > 0:
            raise RuntimeError(f"{results_dir} has designs but no clock file; "
                               "not restarting its budget from zero")
    return 0.0


def write_consumed(results_dir: str, consumed_seconds: float) -> None:
    """Write the seconds used to the clock file with the lower value (an absent or unreadable file
    counts as lowest), under a temporary name that is then renamed."""
    os.makedirs(results_dir, exist_ok=True)
    paths = [os.path.join(results_dir, name) for name in CLOCK_BASENAMES]
    values = [_read(p) for p in paths]
    dst = min(zip(paths, values), key=lambda pv: -1.0 if pv[1] is None else pv[1])[0]
    tmp = dst + ".tmp"
    with open(tmp, "w") as fh:
        json.dump({"consumed_seconds": float(consumed_seconds)}, fh)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, dst)


def budget_exhausted(consumed_prior: float, elapsed_this_attempt: float,
                     budget_seconds: float) -> bool:
    """True when consumed_prior + elapsed_this_attempt has reached budget_seconds. A budget of 0 or less
    means no budget, and returns False.
    """
    if not budget_seconds or budget_seconds <= 0:
        return False
    return (consumed_prior + max(0.0, elapsed_this_attempt)) >= budget_seconds
