"""Time the magic wand (and the polygon test) on a real scan, without a window.

    python tools/bench_wand.py DATA_FOLDER SCAN_ID [--labels-dir LABELS] [--voxel-mm 3] [--clicks 30]

The label file, if any, is copied to a temporary folder first: nothing is written next to the data
or to the label folder. Prints the one-off costs (neighbour graph, shape features, colours) and the
time per wand click in each mode (median and maximum over random seeds and tolerances).
"""
from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np


class FlatView:
    """A camera looking down z over the scan's bounding box (for the polygon timing)."""

    def __init__(self, xyz):
        lo, hi = xyz.min(axis=0), xyz.max(axis=0)
        self.m = np.eye(4)
        self.m[0, 0], self.m[1, 1] = 2 / max(hi[0] - lo[0], 1e-6), 2 / max(hi[1] - lo[1], 1e-6)
        self.m[0, 3], self.m[1, 3] = -1 - lo[0] * self.m[0, 0], -1 - lo[1] * self.m[1, 1]
        self.m[2, 2], self.m[2, 3] = 1 / max(hi[2] - lo[2], 1e-6), -lo[2] / max(hi[2] - lo[2], 1e-6)

    def size(self):
        return 1000, 800

    def camera_matrix(self):
        return self.m

    def zbuffer(self, w, h):
        return np.ones((h, w))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("path", type=Path)
    ap.add_argument("scan_id")
    ap.add_argument("--labels-dir", type=Path)
    ap.add_argument("--voxel-mm", type=float, default=3.0)
    ap.add_argument("--clicks", type=int, default=30)
    ap.add_argument("--json", type=Path, help="also write the numbers here")
    a = ap.parse_args()

    import scipy.spatial  # noqa: F401  (import time is not graph time)
    from pclabel import readers
    from pclabel.app import LabelApp, open_session
    from pclabel.project import Project
    project, _ = Project.for_path(a.path, a.labels_dir)
    item = next(it for it in project.items if it.scan_id == a.scan_id)
    scan = readers.load(item)
    tmp = Path(tempfile.mkdtemp(prefix="pclabel_bench_"))
    try:
        src = (a.labels_dir or project.labels_dir) / f"{a.scan_id}.npz"
        dst = tmp / f"{a.scan_id}.npz"
        if src.exists():
            shutil.copy2(src, dst)
        session = open_session(scan.xyz, dst, scan.scan_id, lambda: np.zeros(scan.n, np.int8))
        app = LabelApp(scan.xyz, session, dst, a.voxel_mm, view=FlatView(scan.xyz), rgb=scan.rgb, ndvi=scan.ndvi)
        out = dict(scan=a.scan_id, points=int(scan.n), voxels=int(app.vox.n), voxel_mm=a.voxel_mm)
        t0 = time.perf_counter()
        g = app.graph()
        out["graph_s"] = time.perf_counter() - t0
        out["graph_edges"] = int(len(g.indices) // 2)
        t0 = time.perf_counter()
        app.features()
        out["features_s"] = time.perf_counter() - t0
        rng = np.random.default_rng(0)
        modes = ["label", "shape"] + (["colour"] if app._wand_colours() is not None else [])
        app.wand = True
        for mode in modes:
            app.wand_mode = mode
            ms, sizes = [], []
            for k, seed in enumerate(rng.choice(app.vox.n, a.clicks, replace=False)):
                if mode != "label":
                    app.wand_tol[mode] = float(np.geomspace(0.05, 0.6, a.clicks)[k])
                app.selected[:] = False
                t0 = time.perf_counter()
                n = app.wand_select(int(seed))
                ms.append(1000 * (time.perf_counter() - t0))
                sizes.append(n)
            out[f"wand_{mode}_ms_median"] = float(np.median(ms))
            out[f"wand_{mode}_ms_max"] = float(np.max(ms))
            out[f"wand_{mode}_voxels_median"] = float(np.median(sizes))
        ang = np.linspace(0, 2 * np.pi, 40, endpoint=False)
        poly = np.column_stack([500 + 300 * np.cos(ang) * (1 + 0.3 * np.sin(5 * ang)),
                                400 + 250 * np.sin(ang) * (1 + 0.3 * np.sin(5 * ang))])
        t0 = time.perf_counter()
        out["polygon_voxels"] = app.select_polygon(poly)
        out["polygon_ms"] = 1000 * (time.perf_counter() - t0)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(json.dumps(out, indent=1))
    if a.json:
        a.json.write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
