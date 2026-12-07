"""Worker processes of a launcher, and stopping them when the launcher is stopped.

A launcher starts each worker as a `modal run` process with run(). After stop_on_signal(), a Ctrl-C or
`kill` of the launcher interrupts every running worker process, which makes Modal stop that worker's
app, and sets `stopping` so the launcher starts no more. Workers run in their own session, so a Ctrl-C
in the terminal reaches them only through the launcher.
"""
from __future__ import annotations

import signal
import subprocess
import threading

stopping = threading.Event()     # set once the launcher has been told to stop
_running: set = set()
_lock = threading.Lock()


def run(cmd: list[str], cwd, log) -> int:
    """Run cmd to its end with output written to the open file `log`; returns its exit code."""
    proc = subprocess.Popen(cmd, cwd=cwd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    with _lock:
        _running.add(proc)
    if stopping.is_set():        # the stop arrived while this process was starting
        proc.send_signal(signal.SIGINT)
    try:
        return proc.wait()
    finally:
        with _lock:
            _running.discard(proc)


def _stop(signum, frame) -> None:
    stopping.set()
    print("stopping: interrupting the running workers", flush=True)
    with _lock:
        for proc in _running:
            proc.send_signal(signal.SIGINT)


def stop_on_signal() -> None:
    """From now on SIGINT and SIGTERM stop the running workers instead of killing the launcher."""
    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)
