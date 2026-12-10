"""Display-independent logic of the labelling tool (``pclabel.gui``).

Labels are kept per point, in the scan's original order (see ``pclabel.label_io``). For speed the
tool shows and selects *voxels*: every edit to a voxel applies to all points inside it, and a voxel
is drawn with the majority label of its points. With ``voxel_mm <= 0`` each point is its own voxel.

Everything here is plain numpy so it can be unit-tested without a window.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from pclabel.label_io import SEMANTIC

N_CLASSES = len(SEMANTIC)           # leaf, stem, ear, unknown, soil
MAX_UNDO = 50
IDLE_CAP_S = 60.0                   # gaps longer than this do not count as labelling time


# ---------------------------------------------------------------------------------------------
# voxels
@dataclass
class Voxels:
    """Point -> voxel map. ``members[starts[v]:starts[v+1]]`` are the point indices of voxel v."""
    centres: np.ndarray             # (V, 3) mean xyz of the member points
    point_voxel: np.ndarray         # (N,) voxel index of each point
    members: np.ndarray             # (N,) point indices sorted by voxel
    starts: np.ndarray              # (V + 1,)

    @property
    def n(self) -> int:
        return len(self.centres)

    def points_of(self, voxel_ids: np.ndarray) -> np.ndarray:
        """All point indices inside the given voxels."""
        voxel_ids = np.unique(np.asarray(voxel_ids, dtype=np.int64))
        if not len(voxel_ids):
            return np.empty(0, dtype=np.int64)
        return np.concatenate([self.members[self.starts[v]:self.starts[v + 1]] for v in voxel_ids])


def voxelize(xyz: np.ndarray, voxel_mm: float) -> Voxels:
    """Group points into cubic voxels of side ``voxel_mm`` (<= 0: one voxel per point)."""
    xyz = np.asarray(xyz, dtype=np.float64)
    n = len(xyz)
    if voxel_mm <= 0:
        idx = np.arange(n, dtype=np.int64)
        return Voxels(xyz.copy(), idx, idx.copy(), np.arange(n + 1, dtype=np.int64))
    keys = np.floor((xyz - xyz.min(axis=0)) / voxel_mm).astype(np.int64)
    _, point_voxel = np.unique(keys, axis=0, return_inverse=True)
    point_voxel = point_voxel.ravel().astype(np.int64)
    n_vox = int(point_voxel.max()) + 1 if n else 0
    members = np.argsort(point_voxel, kind="stable").astype(np.int64)
    counts = np.bincount(point_voxel, minlength=n_vox)
    starts = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    centres = np.column_stack([np.bincount(point_voxel, xyz[:, k], n_vox) for k in range(3)]) / counts[:, None]
    return Voxels(centres, point_voxel, members, starts)


def majority(values: np.ndarray, point_voxel: np.ndarray, n_vox: int, n_values: int,
             missing: int = -1) -> np.ndarray:
    """Most common value per voxel among ``0..n_values-1``; ties -> lowest; voxels without any -> missing.

    Values outside ``0..n_values-1`` (e.g. -1 = unassigned instance) are ignored unless a voxel has
    nothing else, in which case it gets ``missing``.
    """
    values = np.asarray(values)
    ok = (values >= 0) & (values < n_values)
    counts = np.zeros((n_vox, n_values), dtype=np.int64)
    np.add.at(counts, (point_voxel[ok], values[ok].astype(np.int64)), 1)
    out = counts.argmax(axis=1).astype(np.int64)
    out[counts.sum(axis=1) == 0] = missing
    return out


# ---------------------------------------------------------------------------------------------
# projection and rectangle selection
def project(points: np.ndarray, matrix: np.ndarray, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    """World points -> (display xy in pixels, depth in [0, 1]) with a 4x4 composite projection matrix.

    ``matrix`` is VTK's ``camera.GetCompositeProjectionTransformMatrix(aspect, -1, 1)``: it maps world
    coordinates to normalised device coordinates. Display y grows upwards (VTK convention).
    """
    p = np.c_[np.asarray(points, dtype=np.float64), np.ones(len(points))] @ np.asarray(matrix, float).T
    w = p[:, 3:4]
    w[np.abs(w) < 1e-12] = 1e-12
    ndc = p[:, :3] / w
    xy = np.column_stack([(ndc[:, 0] + 1.0) * 0.5 * width, (ndc[:, 1] + 1.0) * 0.5 * height])
    depth = (ndc[:, 2] + 1.0) * 0.5
    return xy, depth


def rect_select(xy: np.ndarray, depth: np.ndarray, rect: tuple[float, float, float, float],
                zbuffer: np.ndarray | None = None, tol: float = 2e-3,
                candidates: np.ndarray | None = None) -> np.ndarray:
    """Indices whose projection falls inside ``rect = (x0, y0, x1, y1)`` (any corner order).

    With a ``zbuffer`` (height x width, values in [0, 1], row 0 = bottom as VTK returns it) only
    points not hidden behind a nearer surface are kept: ``depth <= zbuffer[y, x] + tol``.
    ``candidates`` restricts the search (e.g. to currently shown voxels).
    """
    x0, x1 = sorted((rect[0], rect[2]))
    y0, y1 = sorted((rect[1], rect[3]))
    idx = np.arange(len(xy)) if candidates is None else np.asarray(candidates, dtype=np.int64)
    sx, sy = xy[idx, 0], xy[idx, 1]
    inside = (sx >= x0) & (sx <= x1) & (sy >= y0) & (sy <= y1) & (depth[idx] >= 0) & (depth[idx] <= 1)
    return _not_hidden(idx[inside], xy, depth, zbuffer, tol)


def _not_hidden(idx: np.ndarray, xy: np.ndarray, depth: np.ndarray, zbuffer: np.ndarray | None,
                tol: float) -> np.ndarray:
    """Keep the indices not hidden behind a nearer surface of the depth buffer (if one is given)."""
    if zbuffer is not None and len(idx):
        h, w = zbuffer.shape
        px = np.clip(np.floor(xy[idx, 0]).astype(int), 0, w - 1)
        py = np.clip(np.floor(xy[idx, 1]).astype(int), 0, h - 1)
        idx = idx[depth[idx] <= zbuffer[py, px] + tol]
    return idx


def points_in_polygon(pts: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Boolean mask of the 2D points inside a polygon (even-odd rule; the polygon closes itself).

    Vectorised over the points, one pass per edge. Points exactly on an edge may fall either way.
    """
    pts = np.asarray(pts, float).reshape(-1, 2)
    poly = np.asarray(poly, float).reshape(-1, 2)
    inside = np.zeros(len(pts), bool)
    if len(poly) < 3 or not len(pts):
        return inside
    x, y = pts[:, 0], pts[:, 1]
    for (x1, y1), (x2, y2) in zip(poly, np.roll(poly, -1, axis=0)):
        crosses = (y1 > y) != (y2 > y)               # the edge spans the point's height
        if not crosses.any():
            continue
        with np.errstate(divide="ignore", invalid="ignore"):
            x_at = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
        inside ^= crosses & (x < x_at)
    return inside


def polygon_select(xy: np.ndarray, depth: np.ndarray, poly: np.ndarray, zbuffer: np.ndarray | None = None,
                   tol: float = 2e-3, candidates: np.ndarray | None = None) -> np.ndarray:
    """Indices whose projection falls inside the polygon ``poly`` ((K, 2) display pixels, K >= 3).

    Same conventions as :func:`rect_select`: with a ``zbuffer`` only points not hidden behind a
    nearer surface are kept; ``candidates`` restricts the search.
    """
    poly = np.asarray(poly, float).reshape(-1, 2)
    idx = np.arange(len(xy)) if candidates is None else np.asarray(candidates, dtype=np.int64)
    if len(poly) < 3 or not len(idx):
        return np.empty(0, dtype=np.int64)
    (x0, y0), (x1, y1) = poly.min(axis=0), poly.max(axis=0)
    sx, sy = xy[idx, 0], xy[idx, 1]
    box = (sx >= x0) & (sx <= x1) & (sy >= y0) & (sy <= y1) & (depth[idx] >= 0) & (depth[idx] <= 1)
    idx = idx[box]                                    # cheap bounding-box test first
    idx = idx[points_in_polygon(xy[idx], poly)]
    return _not_hidden(idx, xy, depth, zbuffer, tol)


# ---------------------------------------------------------------------------------------------
# magic wand: the connected region of similar voxels around a clicked one
class NeighbourGraph:
    """Voxels within ``hop`` of each other (a KD-tree query, built once per scan), as CSR arrays."""

    def __init__(self, centres: np.ndarray, hop: float):
        from scipy.spatial import cKDTree
        c = np.asarray(centres, float)
        self.n = len(c)
        self.hop = float(hop)
        pairs = cKDTree(c).query_pairs(self.hop, output_type="ndarray") if self.n > 1 \
            else np.empty((0, 2), np.int64)
        src = np.concatenate([pairs[:, 0], pairs[:, 1]]).astype(np.int64)
        dst = np.concatenate([pairs[:, 1], pairs[:, 0]]).astype(np.int64)
        order = np.argsort(src, kind="stable")
        self.indices = dst[order]
        self.indptr = np.concatenate([[0], np.cumsum(np.bincount(src, minlength=self.n))]).astype(np.int64)

    def neighbours(self, ids: np.ndarray) -> np.ndarray:
        """Neighbours of the given voxels (with repeats)."""
        ids = np.asarray(ids, dtype=np.int64)
        starts, ends = self.indptr[ids], self.indptr[ids + 1]
        lens = ends - starts
        if not lens.sum():
            return np.empty(0, dtype=np.int64)
        # positions starts[k] .. ends[k]-1 for every k, without a Python loop
        offsets = np.repeat(starts - np.concatenate([[0], np.cumsum(lens)[:-1]]), lens)
        return self.indices[np.arange(lens.sum()) + offsets]

    def grow(self, seed: int, allowed: np.ndarray) -> np.ndarray:
        """Voxels connected to ``seed`` through ``allowed`` voxels (breadth first; seed included)."""
        allowed = np.asarray(allowed, bool)
        reached = np.zeros(self.n, bool)
        reached[seed] = True
        frontier = np.array([seed], dtype=np.int64)
        while len(frontier):
            nb = self.neighbours(frontier)
            nb = np.unique(nb[allowed[nb] & ~reached[nb]])
            reached[nb] = True
            frontier = nb
        return np.flatnonzero(reached)


def similar_to(values: np.ndarray, ref: np.ndarray, tol: float, metric: str = "max") -> np.ndarray:
    """Rows of ``values`` within ``tol`` of ``ref``: largest absolute difference (``max``) or root
    mean square difference (``rms``). A bigger ``tol`` never keeps fewer rows."""
    d = np.abs(np.asarray(values, float) - np.asarray(ref, float))
    d = d.max(axis=1) if metric == "max" else np.sqrt((d ** 2).mean(axis=1))
    return d <= tol


# ---------------------------------------------------------------------------------------------
# editing session with undo and a time log
@dataclass
class EditSession:
    """Per-point label arrays plus undo history and an append-only JSONL time log."""
    semantic: np.ndarray
    plant_id: np.ndarray
    culm_id: np.ndarray
    confidence: np.ndarray
    instance_checked: np.ndarray | None = None      # 1 = plant/culm numbers reviewed by a person
    log_path: Path | None = None
    scan_id: str = ""
    clock: callable = time.time
    _undo: list = field(default_factory=list)
    _events: list = field(default_factory=list)

    def __post_init__(self) -> None:
        self.semantic = np.asarray(self.semantic, dtype=np.int8).copy()
        self.plant_id = np.asarray(self.plant_id, dtype=np.int16).copy()
        self.culm_id = np.asarray(self.culm_id, dtype=np.int16).copy()
        self.confidence = np.asarray(self.confidence, dtype=np.uint8).copy()
        self.instance_checked = (self.plant_id > 0).astype(np.uint8) if self.instance_checked is None             else np.asarray(self.instance_checked, dtype=np.uint8).copy()
        self.log("open", n_points=int(len(self.semantic)))

    # -- logging --------------------------------------------------------------------------
    def log(self, event: str, **info) -> None:
        rec = dict(t=round(float(self.clock()), 3), event=event, scan=self.scan_id, **info)
        self._events.append(rec)
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.log_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")

    def active_seconds(self) -> float:
        """Labelling time this session: sum of gaps between events, each capped at IDLE_CAP_S."""
        t = np.array([e["t"] for e in self._events], dtype=float)
        return float(np.minimum(np.diff(t), IDLE_CAP_S).sum()) if len(t) > 1 else 0.0

    # -- edits ----------------------------------------------------------------------------
    def _remember(self, ids: np.ndarray) -> None:
        self._undo.append((ids, self.semantic[ids].copy(), self.plant_id[ids].copy(),
                           self.culm_id[ids].copy(), self.confidence[ids].copy(),
                           self.instance_checked[ids].copy()))
        if len(self._undo) > MAX_UNDO:
            self._undo.pop(0)

    def _apply(self, ids: np.ndarray, event: str, **changes) -> int:
        ids = np.unique(np.asarray(ids, dtype=np.int64))
        if not len(ids):
            return 0
        self._remember(ids)
        for name, value in changes.items():
            getattr(self, name)[ids] = value
        self.confidence[ids] = 1            # every edited or confirmed point counts as reviewed
        if event in ("plant", "culm", "confirm_numbers"):
            self.instance_checked[ids] = 1  # typed or confirmed numbers are reviewed numbers
        self.log(event, n=int(len(ids)), **{k: int(v) for k, v in changes.items()})
        return int(len(ids))

    def set_class(self, ids: np.ndarray, code: int) -> int:
        if not 0 <= code < N_CLASSES:
            raise ValueError(f"class code must be 0..{N_CLASSES - 1}")
        return self._apply(ids, "class", semantic=code)

    def set_plant(self, ids: np.ndarray, plant: int) -> int:
        return self._apply(ids, "plant", plant_id=plant)

    def set_culm(self, ids: np.ndarray, culm: int) -> int:
        return self._apply(ids, "culm", culm_id=culm)

    def confirm(self, ids: np.ndarray) -> int:
        """Mark points as reviewed without changing their labels (pre-label was right)."""
        return self._apply(ids, "confirm")

    def confirm_numbers(self, ids: np.ndarray) -> int:
        """Mark the plant and culm numbers of points as reviewed (proposals that were right)."""
        return self._apply(ids, "confirm_numbers")

    def propose_numbers(self, ids: np.ndarray, plant: np.ndarray, culm: np.ndarray) -> int:
        """Write proposed plant/culm numbers (undoable) without marking anything as reviewed."""
        ids = np.asarray(ids, dtype=np.int64)
        if not len(ids):
            return 0
        self._remember(ids)
        self.plant_id[ids], self.culm_id[ids] = plant, culm
        self.instance_checked[ids] = 0
        self.log("propose_numbers", n=int(len(ids)))
        return int(len(ids))

    def propose_class(self, ids: np.ndarray, codes: np.ndarray, event: str = "propose_class") -> int:
        """Change the class of points that nobody has checked yet (undoable; they stay unchecked)."""
        ids = np.asarray(ids, dtype=np.int64)
        if not len(ids):
            return 0
        self._remember(ids)
        self.semantic[ids] = codes
        self.log(event, n=int(len(ids)))
        return int(len(ids))

    def undo(self) -> int:
        if not self._undo:
            return 0
        ids, sem, plant, culm, conf, inst = self._undo.pop()
        self.semantic[ids], self.plant_id[ids], self.culm_id[ids], self.confidence[ids] = sem, plant, culm, conf
        self.instance_checked[ids] = inst
        self.log("undo", n=int(len(ids)))
        return int(len(ids))

    @property
    def can_undo(self) -> bool:
        return bool(self._undo)

    def reviewed_fraction(self) -> float:
        return float(np.mean(self.confidence == 1)) if len(self.confidence) else 0.0


def summarise_log(path: str | Path) -> dict:
    """Total labelling time and edit counts from a tool log (all sessions)."""
    events = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    total, sessions, last = 0.0, 0, None
    for e in events:
        if e["event"] == "open":
            sessions += 1
            last = e["t"]
            continue
        if last is not None:
            total += min(e["t"] - last, IDLE_CAP_S)
        last = e["t"]
    edits = [e for e in events if e["event"] in ("class", "plant", "culm", "confirm")]
    return dict(sessions=sessions, active_s=round(total, 1), edits=len(edits),
                points_edited=int(sum(e.get("n", 0) for e in edits)))


# ---------------------------------------------------------------------------------------------
# counts: one marker per ear, culm or plant base, clicked by a person
COUNT_KINDS = ("ear", "culm", "plant")
MARKER_REMOVE_MM = 15.0             # a click this close to an existing marker of the kind removes it


@dataclass
class Counts:
    """Hand counts for one scan, as 3D markers (mm, scan frame), saved to labels/<scan>.counts.json.

    ``done[kind]`` records that the person finished counting that kind on this scan, so an
    unfinished count is never mistaken for a low one.
    """
    scan_id: str = ""
    markers: dict = field(default_factory=lambda: {k: [] for k in COUNT_KINDS})
    done: dict = field(default_factory=lambda: {k: False for k in COUNT_KINDS})

    def click(self, kind: str, xyz) -> str:
        """Add a marker at xyz, or remove the nearest one of this kind within MARKER_REMOVE_MM."""
        if kind not in COUNT_KINDS:
            raise ValueError(f"kind must be one of {COUNT_KINDS}")
        xyz = [float(v) for v in xyz]
        pts = np.asarray(self.markers[kind], float).reshape(-1, 3)
        if len(pts):
            d = np.linalg.norm(pts - xyz, axis=1)
            if d.min() <= MARKER_REMOVE_MM:
                self.markers[kind].pop(int(d.argmin()))
                return "removed"
        self.markers[kind].append(xyz)
        return "added"

    def n(self, kind: str) -> int:
        return len(self.markers[kind])

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = dict(scan=self.scan_id, counts={k: self.n(k) for k in COUNT_KINDS}, done=self.done,
                    markers=self.markers)
        path.write_text(json.dumps(data, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path, scan_id: str = "") -> "Counts":
        path = Path(path)
        if not path.exists():
            return cls(scan_id=scan_id)
        data = json.loads(path.read_text(encoding="utf-8"))
        c = cls(scan_id=data.get("scan", scan_id))
        for k in COUNT_KINDS:
            c.markers[k] = [list(map(float, p)) for p in data.get("markers", {}).get(k, [])]
            c.done[k] = bool(data.get("done", {}).get(k, False))
        return c


# ---------------------------------------------------------------------------------------------
# human in the loop: spread corrections to the voxels they obviously belong with
def voxel_features(centres: np.ndarray, voxel_mm: float, rgb: np.ndarray | None = None,
                   ndvi: np.ndarray | None = None, k: int = 16) -> np.ndarray:
    """Per-voxel features for re-learning: local shape (PCA of the ``k`` nearest voxels), height and
    colour if available.

    Shape: linearity, planarity, scattering, verticality of the main axis and of the normal, and
    the neighbourhood size (distance to the k-th neighbour, in voxels). Colours: scanner RGB (0-1), NDVI.
    """
    from scipy.spatial import cKDTree
    c = np.asarray(centres, float)
    kk = int(min(k, len(c)))
    d, nn = cKDTree(c).query(c, k=kk)
    nn = nn.reshape(len(c), kk)
    p = c[nn] - c[nn].mean(axis=1, keepdims=True)
    cov = np.einsum("nki,nkj->nij", p, p) / kk
    w, v = np.linalg.eigh(cov)                                   # ascending eigenvalues
    l3, l2, l1 = [np.maximum(w[:, q], 1e-12) for q in range(3)]
    feats = np.column_stack([(l1 - l2) / l1, (l2 - l3) / l1, l3 / l1, np.abs(v[:, 2, 2]), np.abs(v[:, 2, 0]),
                             np.asarray(d).reshape(len(c), kk)[:, -1] / max(voxel_mm, 1e-6),
                             (c[:, 2] - c[:, 2].min()) / max(np.ptp(c[:, 2]), 1e-6)])
    cols = [feats]
    if rgb is not None:
        cols.append(np.asarray(rgb, float).reshape(len(c), -1))
    if ndvi is not None:
        cols.append(np.asarray(ndvi, float).reshape(len(c), -1))
    return np.nan_to_num(np.column_stack(cols))


def grow_correction(centres: np.ndarray, seeds: np.ndarray, candidates: np.ndarray, voxel_mm: float,
                    max_mm: float = 80.0, feats: np.ndarray | None = None, max_shape_diff: float = 0.35,
                    hop_vox: float = 1.8) -> np.ndarray:
    """Voxels that obviously belong with a correction: flood from the corrected voxels ``seeds``
    through neighbouring ``candidates`` (unchecked voxels that carried the same wrong label), at most
    ``max_mm`` from the nearest seed, and only into voxels whose local shape (first five features)
    is close to the seeds' mean shape. Returns voxel indices (seeds excluded)."""
    from collections import deque
    from scipy.spatial import cKDTree
    c = np.asarray(centres, float)
    seeds = np.unique(np.asarray(seeds, dtype=np.int64))
    cand = np.asarray(candidates, bool).copy()
    cand[seeds] = False
    if not len(seeds) or not cand.any():
        return np.empty(0, dtype=np.int64)
    ok = cand.copy()
    if feats is not None:
        ref = np.median(feats[seeds, :5], axis=0)
        ok &= np.abs(feats[:, :5] - ref).max(axis=1) <= max_shape_diff
    tree = cKDTree(c)
    hop = hop_vox * max(voxel_mm, 1e-6)
    seen = np.zeros(len(c), bool)
    seen[seeds] = True
    dist = np.full(len(c), np.inf)
    dist[seeds] = 0.0
    q = deque(seeds.tolist())
    out = []
    while q:
        i = q.popleft()
        for j in tree.query_ball_point(c[i], hop):
            if seen[j] or not ok[j]:
                continue
            d = dist[i] + float(np.linalg.norm(c[j] - c[i]))
            if d > max_mm:
                continue
            seen[j] = True
            dist[j] = d
            out.append(j)
            q.append(j)
    return np.asarray(sorted(out), dtype=np.int64)


def relearn(feats: np.ndarray, labels: np.ndarray, checked: np.ndarray, centres: np.ndarray,
            classes=(0, 1, 2), min_prob: float = 0.6, smooth_k: int = 8, seed: int = 0):
    """Re-predict the unchecked voxels from the voxels a person has checked in this scan.

    A small random forest is trained on the checked voxels of ``classes`` (features from
    ``voxel_features``), its probabilities are averaged over each voxel's ``smooth_k`` nearest
    neighbours, and an unchecked voxel gets the predicted class when its probability is at least
    ``min_prob``. Returns (new labels, changed voxel mask). Checked voxels never change.
    """
    from scipy.spatial import cKDTree
    from sklearn.ensemble import RandomForestClassifier
    labels = np.asarray(labels).copy()
    checked = np.asarray(checked, bool)
    train = checked & np.isin(labels, classes)
    if train.sum() < 20 or len(np.unique(labels[train])) < 2:
        return labels, np.zeros(len(labels), bool)
    rf = RandomForestClassifier(n_estimators=120, min_samples_leaf=2, class_weight="balanced",
                                n_jobs=-1, random_state=seed)
    rf.fit(feats[train], labels[train])
    todo = ~checked & np.isin(labels, classes)
    if not todo.any():
        return labels, np.zeros(len(labels), bool)
    prob = np.zeros((len(labels), len(rf.classes_)))
    prob[todo] = rf.predict_proba(feats[todo])
    if smooth_k > 1:
        tree = cKDTree(np.asarray(centres)[todo])
        _, nn = tree.query(np.asarray(centres)[todo], k=min(smooth_k, int(todo.sum())))
        prob[todo] = prob[todo][nn.reshape(int(todo.sum()), -1)].mean(axis=1)
    best = rf.classes_[prob.argmax(axis=1)]
    sure = prob.max(axis=1) >= min_prob
    changed = todo & sure & (best != labels)
    labels[changed] = best[changed]
    return labels, changed
