"""Pre-label plug-ins: cache provenance, legacy caches, and the worker process."""
import json

import numpy as np

from pclabel import readers
from pclabel.prelabel import Jobs, Prelabeler, compute, write_cache


def test_cache_provenance_and_model_switch(tmp_path):
    model_a, model_b = tmp_path / "a.joblib", tmp_path / "b.joblib"
    model_a.write_bytes(b"model a")
    model_b.write_bytes(b"model b")
    npy = tmp_path / "scan.prelabel.npy"
    a = Prelabeler("pkg:factory", str(model_a))
    write_cache(npy, np.zeros(5, np.int8), a.provenance())
    meta = json.loads(npy.with_suffix(".json").read_text())
    assert meta["model"] == str(model_a) and meta["model_sha1"] == a.model_sha1() and meta["n_points"] == 5
    assert a.cache_state(npy, 5)[0]
    assert not a.cache_state(npy, 6)[0]                                 # another scan
    assert not Prelabeler("pkg:factory", str(model_b)).cache_state(npy, 5)[0]   # new model: recompute
    assert not Prelabeler("other:factory", str(model_a)).cache_state(npy, 5)[0]


def test_legacy_cache_only_with_its_model(tmp_path):
    npy = tmp_path / "old.prelabel.npy"
    np.save(npy, np.zeros(4, np.int8))                                  # made by the first tool: no json
    assert not Prelabeler("pkg:f", "new.joblib").cache_state(npy, 4)[0]
    ok, prov = Prelabeler("pkg:f", "geometry.joblib", legacy_ok=True).cache_state(npy, 4)
    assert ok and prov["model"] == "geometry.joblib" and "legacy" in prov["cache"]


def test_worker_process_writes_cache(demo):
    item = readers.index(demo / "scans")[0]
    out = demo / "labels" / f"{item.scan_id}.prelabel.npy"
    pre = Prelabeler("pclabel.demo:rule_prelabeler")
    done = []
    jobs = Jobs(pre)
    jobs.submit(item, out, on_done=lambda ok, msg: done.append((ok, msg)))
    jobs.wait(timeout=180)
    assert done == [(True, "")]
    labels = np.load(out)
    scan = readers.load(item)
    assert labels.shape == (scan.n,) and labels.dtype == np.int8
    np.testing.assert_array_equal(labels, compute(pre, scan))
    assert pre.cache_state(out, scan.n)[0]


def test_worker_failure_is_reported(demo):
    item = readers.index(demo / "scans")[0]
    done = []
    jobs = Jobs(Prelabeler("pclabel.no_such_module:f"))
    jobs.submit(item, demo / "x.prelabel.npy", on_done=lambda ok, msg: done.append((ok, msg)))
    jobs.wait(timeout=120)
    assert done and done[0][0] is False and "no_such_module" in done[0][1]
