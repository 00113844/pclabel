"""Pre-labels: a plug-in model guesses the class of every point before a person checks it.

A pre-label plug-in is a factory ``factory(model)`` returning a callable ``(scan) -> int8 labels``
(one class code per point, codes of :data:`pclabel.label_io.SEMANTIC`). It runs in a separate
process, so the model never loads into the window's process, and its output is cached next to the
labels as ``<scan>.prelabel.npy``. A small ``<scan>.prelabel.json`` records which plug-in and model
made the cache, and the label log records it again when a pot is first opened.

Run by the window as ``python -m pclabel.prelabel --plugin mod:factory --model M --item JSON --out F``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from pclabel.readers import Item

UNKNOWN = 3            # SEMANTIC["unknown"]: the pre-label when no plug-in is set


def file_sha1(path: str | Path, chunk: int = 1 << 20) -> str | None:
    p = Path(path)
    if not p.is_file():
        return None
    h = hashlib.sha1()
    with open(p, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


@dataclass
class Prelabeler:
    """Which pre-label plug-in to run, with which model file.

    ``legacy_ok``: accept a cache that has no ``.prelabel.json`` (made by an older tool). Set it only
    when the model is the one that older tool used, so a new model never reuses old caches.
    """
    plugin: str                       # "package.module:factory" or an installed plug-in name
    model: str | None = None          # model file handed to the factory
    legacy_ok: bool = False
    _sha1: str | None = field(default=None, repr=False)

    def model_sha1(self) -> str | None:
        if self._sha1 is None and self.model:
            self._sha1 = file_sha1(self.model)
        return self._sha1

    def provenance(self) -> dict:
        """What made the pre-labels: written to the cache's json and to the label log."""
        return dict(plugin=self.plugin, model=str(self.model) if self.model else None,
                    model_sha1=self.model_sha1())

    def cache_state(self, npy: Path, n_points: int) -> tuple[bool, dict]:
        """(usable, provenance) of a cached pre-label file for a scan of ``n_points`` points."""
        npy = Path(npy)
        meta_path = npy.with_suffix(".json")
        if not npy.exists():
            return False, {}
        try:
            shape = np.load(npy, mmap_mode="r").shape
        except (OSError, ValueError):
            return False, {}
        if shape != (n_points,):
            return False, {}
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return False, {}
            mine = self.provenance()
            same = meta.get("plugin") == mine["plugin"] and (
                meta.get("model_sha1") == mine["model_sha1"] if mine["model_sha1"] and meta.get("model_sha1")
                else meta.get("model") == mine["model"])
            return same, meta
        if self.legacy_ok:
            return True, dict(self.provenance(), cache="legacy (made before pclabel; model assumed)")
        return False, {}

    def command(self, item: Item, out: Path) -> list[str]:
        cmd = [sys.executable, "-m", "pclabel.prelabel", "--plugin", self.plugin, "--item",
               json.dumps(item.to_dict()), "--out", str(out)]
        if self.model:
            cmd += ["--model", str(self.model)]
        return cmd


def child_env() -> dict:
    """Environment for the worker: the parent's import path, so plug-ins found here are found there."""
    env = dict(os.environ)
    base = {Path(sys.prefix).resolve(), Path(sys.base_prefix).resolve()}
    extra = [p for p in sys.path if p and os.path.isdir(p)
             and not any(Path(p).resolve().is_relative_to(b) for b in base)]
    if env.get("PYTHONPATH"):
        extra.append(env["PYTHONPATH"])
    if extra:
        env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(extra))
    return env


def compute(prelabeler: Prelabeler, scan) -> np.ndarray:
    """Run the plug-in in this process (the worker, and tests)."""
    from pclabel.plugins import load_object
    fn = load_object(prelabeler.plugin)(prelabeler.model)
    labels = np.asarray(fn(scan))
    if labels.shape != (scan.n,):
        raise ValueError(f"pre-label plug-in returned shape {labels.shape}, expected ({scan.n},)")
    return labels.astype(np.int8)


def write_cache(out: Path, labels: np.ndarray, provenance: dict) -> None:
    """Write the cache atomically: a half-written file must never look like a finished one."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".part.npy")
    np.save(tmp, np.asarray(labels, np.int8))
    meta = dict(provenance, created=time.strftime("%Y-%m-%dT%H:%M:%S"), n_points=int(len(labels)))
    out.with_suffix(".json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    os.replace(tmp, out)


# ---------------------------------------------------------------------------------------------
class Jobs:
    """Pre-label worker processes, one at a time (the window polls it from a timer).

    ``submit(item, out, on_done)`` queues a job; ``poll()`` starts the next job and reports the
    finished one through ``on_done(ok, message)``.
    """

    def __init__(self, prelabeler: Prelabeler | None):
        self.prelabeler = prelabeler
        self.pending: list[tuple[Item, Path, list]] = []
        self.running: tuple[Item, Path, list, subprocess.Popen] | None = None

    def busy_with(self, out: Path) -> bool:
        out = Path(out)
        return (self.running is not None and self.running[1] == out) or any(o == out for _, o, _ in self.pending)

    def submit(self, item: Item, out: Path, on_done=None, urgent: bool = False) -> None:
        out = Path(out)
        for job in ([self.running[:3]] if self.running else []) + self.pending:
            if job[1] == out:                  # already queued or running: add the callback
                if on_done:
                    job[2].append(on_done)
                if urgent and job in self.pending:
                    self.pending.remove(job)
                    self.pending.insert(0, job)
                return
        job = (item, out, [on_done] if on_done else [])
        self.pending.insert(0, job) if urgent else self.pending.append(job)
        self.poll()

    def poll(self) -> None:
        if self.running is not None:
            item, out, callbacks, proc = self.running
            if proc.poll() is None:
                return
            self.running = None
            errf = self._errf
            errf.seek(0)
            err = errf.read().decode("utf-8", "replace").strip()
            errf.close()
            ok = proc.returncode == 0 and out.exists()
            msg = "" if ok else (err.splitlines()[-1] if err else f"worker exit code {proc.returncode}")
            for cb in callbacks:
                cb(ok, msg)
        if self.running is None and self.pending and self.prelabeler is not None:
            item, out, callbacks = self.pending.pop(0)
            self._errf = tempfile.TemporaryFile()      # not a pipe: a chatty model must not block on it
            proc = subprocess.Popen(self.prelabeler.command(item, out), env=child_env(),
                                    stdout=subprocess.DEVNULL, stderr=self._errf)
            self.running = (item, out, callbacks, proc)

    def wait(self, timeout: float = 600.0) -> None:
        """Block until every job is done (tests and the command line)."""
        t0 = time.time()
        while (self.running or self.pending) and time.time() - t0 < timeout:
            self.poll()
            time.sleep(0.05)

    def stop(self) -> None:
        self.pending.clear()
        if self.running is not None:
            self.running[3].kill()
            self.running = None


def main(argv: list[str] | None = None) -> None:
    from pclabel import readers
    ap = argparse.ArgumentParser(description="pclabel pre-label worker (run by the window)")
    ap.add_argument("--plugin", required=True)
    ap.add_argument("--model")
    ap.add_argument("--item", required=True, help="the scan, as the json of a pclabel Item")
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    pre = Prelabeler(a.plugin, a.model)
    scan = readers.load(json.loads(a.item))
    write_cache(a.out, compute(pre, scan), pre.provenance())


if __name__ == "__main__":
    main()
