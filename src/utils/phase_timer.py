"""Record how long each phase of a run takes, as one CSV row per phase.

A design run's wall time is more than the sum of its trajectory times: process
start, AlphaFold2 parameter loading, PyRosetta relaxation and the per-design
model builds all sit outside the "Trajectory took" figure, and an A/B on run
totals cannot say which of them moved. This writes each of those spans out
individually so the difference between two runs can be attributed rather than
left as a residual.

Off unless ``BINDCRAFT_PHASE_CSV`` names a file, in which case every span is
appended there. Rows carry a run id (``BINDCRAFT_RUN_ID``, else the pid), so a
shared file can hold several workers. Each row is written with a single
``write`` call under an advisory lock, because a batch of workers may share one
file.
"""

import csv
import fcntl
import io
import os
import socket
import time
from contextlib import contextmanager

FIELDS = [
    "utc",
    "run_id",
    "pid",
    "host",
    "trajectory_n",
    "design_name",
    "phase",
    "seconds",
    "detail",
]


_configured_path = ""


def configure(path) -> None:
    """Set the output file from settings.

    The environment does not reliably reach the engine: a batch of pipeline runs
    launches the container through SLURM and Nextflow, and an exported variable
    can be dropped on the way. The advanced-settings JSON always arrives, so that
    is the path that is honoured first.
    """
    global _configured_path
    _configured_path = path or ""


def _path():
    return _configured_path or os.environ.get("BINDCRAFT_PHASE_CSV", "")


def _run_id():
    return os.environ.get("BINDCRAFT_RUN_ID") or f"pid{os.getpid()}"


def enabled() -> bool:
    return bool(_path())


def record(phase, seconds, trajectory_n=None, design_name=None, detail="") -> None:
    """Append one completed span. Never raises into the caller."""
    path = _path()
    if not path:
        return
    row = {
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "run_id": _run_id(),
        "pid": os.getpid(),
        "host": socket.gethostname(),
        "trajectory_n": "" if trajectory_n is None else trajectory_n,
        "design_name": design_name or "",
        "phase": phase,
        "seconds": f"{seconds:.3f}",
        "detail": detail,
    }
    buf = io.StringIO()
    csv.DictWriter(buf, fieldnames=FIELDS).writerow(row)
    line = buf.getvalue()
    try:
        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        with open(path, "a") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            try:
                # Ask the inode how big it is, and only once the lock is held.
                # The emptiness test used to run before the open, so the lock did
                # not protect the header decision, and `fh.tell()` could not
                # rescue it: in append mode that is the offset from open time and
                # does not move when another process writes. Every worker that
                # opened while the file was still empty therefore wrote its own
                # header, interleaved mid-file, and a reader then parsed a row
                # whose "seconds" column is the string "seconds".
                if os.fstat(fh.fileno()).st_size == 0:
                    fh.write(",".join(FIELDS) + "\n")
                fh.write(line)
                # Flush INSIDE the lock. A row is ~150 bytes, far below the 8 KiB buffer,
                # so without this nothing reaches the inode until close() -- after the
                # unlock -- and the next worker's st_size check still sees 0 and writes a
                # second header. On NFS the two unlocked flushes can also collide.
                fh.flush()
            finally:
                fcntl.flock(fh, fcntl.LOCK_UN)
    except OSError:
        pass


@contextmanager
def phase(name, trajectory_n=None, design_name=None, detail=""):
    """Time the enclosed block and append it. Records a failed block too."""
    start = time.time()
    try:
        yield
    finally:
        record(name, time.time() - start, trajectory_n, design_name, detail)
