"""A small synthetic project (cereal-like plants as PLY files) and example plug-ins.

``make_demo_project(folder)`` writes a few pots to try the tool without real data:

    pclabel --demo demo_project        # writes the files and opens them

``rule_prelabeler`` and ``propose_by_position`` are deliberately simple examples of a pre-label
plug-in and a number proposer; the docs walk through them.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from pclabel.label_io import SEMANTIC
from pclabel.readers.ply import write_ply


def synthetic_pot(seed: int = 0, n_plants: int = 3, culms: int = 2, density: float = 1.0):
    """(xyz mm, rgb 0-255, true class) of a pot with ``n_plants`` plants of ``culms`` culms each."""
    rng = np.random.default_rng(seed)
    pts, cols, cls = [], [], []

    def add(xyz, rgb, c):
        pts.append(xyz)
        cols.append(np.clip(rgb + rng.normal(0, 12, (len(xyz), 3)), 0, 255))
        cls.append(np.full(len(xyz), c))

    n = lambda k: max(int(k * density), 10)                                    # noqa: E731
    # soil: a disc at z = 0
    r, a = 150 * np.sqrt(rng.random(n(5000))), rng.uniform(0, 2 * np.pi, n(5000))
    add(np.column_stack([r * np.cos(a), r * np.sin(a), rng.normal(0, 1.5, len(r))]), np.array([95, 70, 45]),
        SEMANTIC["soil"])
    for p in range(n_plants):
        centre = np.array([(p - (n_plants - 1) / 2) * 90.0, rng.normal(0, 15), 0.0])
        for k in range(culms):
            lean = rng.normal(0, 0.12, 2)
            height = rng.uniform(300, 420)
            t = rng.uniform(0, 1, n(1500))
            base = centre + np.r_[rng.normal(0, 8, 2), 0]
            axis = lambda s: base + np.column_stack([lean[0] * s * height, lean[1] * s * height, s * height])  # noqa: E731
            stem = axis(t) + rng.normal(0, 1.5, (len(t), 3))
            add(stem, np.array([120, 150, 70]), SEMANTIC["stem"])
            # ear: a thicker cylinder above the stem top
            te = rng.uniform(0, 1, n(900))
            top = axis(np.ones(1))[0]
            ang = rng.uniform(0, 2 * np.pi, len(te))
            ear = top + np.column_stack([4.5 * np.cos(ang), 4.5 * np.sin(ang), te * 70])
            add(ear + rng.normal(0, 1.0, ear.shape), np.array([200, 180, 90]), SEMANTIC["ear"])
            # leaves: arching ribbons from the stem
            for h in rng.uniform(0.25, 0.75, 3):
                start = axis(np.array([h]))[0]
                d = rng.uniform(0, 2 * np.pi)
                u = rng.uniform(0, 1, n(1400))
                w = rng.uniform(-6, 6, len(u))
                length = rng.uniform(140, 220)
                x = u * length
                z = 60 * np.sin(np.pi * u * 0.8) - 40 * u ** 2
                leaf = start + np.column_stack([x * np.cos(d) - w * np.sin(d), x * np.sin(d) + w * np.cos(d), z])
                add(leaf + rng.normal(0, 0.8, leaf.shape), np.array([60, 140, 50]), SEMANTIC["leaf"])
    xyz = np.vstack(pts)
    rgb = np.vstack(cols).astype(np.uint8)
    truth = np.concatenate(cls).astype(np.int8)
    order = rng.permutation(len(xyz))
    return xyz[order], rgb[order], truth[order]


def make_demo_project(folder: str | Path, n_pots: int = 3, density: float = 1.0) -> list[Path]:
    """Write ``n_pots`` synthetic pots as PLY files (with RGB and an NDVI-like field)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for k in range(n_pots):
        xyz, rgb, truth = synthetic_pot(seed=k, n_plants=2 + k % 2, density=density)
        green = rgb[:, 1].astype(float)
        ndvi = (green - rgb[:, 0]) / np.maximum(green + rgb[:, 0], 1)
        path = folder / f"pot{k + 1:02d}.ply"
        write_ply(path, xyz, rgb, extra={"ndvi": ndvi}, comments=("synthetic pot made by pclabel.demo",))
        paths.append(path)
    return paths


# ---------------------------------------------------------------------------------------------
# example plug-ins
def rule_prelabeler(model: str | None = None):
    """Example pre-label plug-in: soil near the lowest points, ear at the very top, stem where the
    local shape is a vertical line, leaf elsewhere. ``model`` is ignored."""
    def predict(scan) -> np.ndarray:
        from pclabel.core import voxel_features, voxelize
        vox = voxelize(scan.xyz, 3.0)
        f = voxel_features(vox.centres, 3.0)
        linear, vertical = f[:, 0], f[:, 3]
        z = vox.centres[:, 2]
        cls = np.full(vox.n, SEMANTIC["leaf"], np.int8)
        cls[(linear > 0.75) & (vertical > 0.85)] = SEMANTIC["stem"]
        cls[z > np.percentile(z, 97)] = SEMANTIC["ear"]
        cls[z < z.min() + 6] = SEMANTIC["soil"]
        return cls[vox.point_voxel]
    return predict


def propose_by_position(scan, semantic, n_plants=None):
    """Example number proposer: stems that stand close together (in x-y) form one plant; every
    connected stem is one culm; leaves and ears take the culm of the nearest stem point."""
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    from pclabel.numbering import Proposal
    xyz = np.asarray(scan.xyz, float)
    stem = np.flatnonzero(semantic == SEMANTIC["stem"])
    plant = np.full(len(xyz), -1, np.int16)
    culm = np.full(len(xyz), -1, np.int16)
    if len(stem) < 10:
        return Proposal(plant, culm, 0, 0)
    tree = cKDTree(xyz[stem])
    _, comp = connected_components(tree.sparse_distance_matrix(tree, 6.0), directed=False)
    sizes = np.bincount(comp)
    keep = np.flatnonzero(sizes >= 30)
    bases = np.array([xyz[stem][comp == c][:, :2].mean(axis=0) for c in keep])
    ptree = cKDTree(bases)
    _, pcomp = connected_components(ptree.sparse_distance_matrix(ptree, 40.0), directed=False)
    order = np.argsort([bases[pcomp == p][:, 0].mean() for p in range(pcomp.max() + 1)])
    plant_of = {int(c): int(np.flatnonzero(order == pcomp[k])[0]) + 1 for k, c in enumerate(keep)}
    culm_of, seen = {}, {}
    for c in keep:
        p = plant_of[int(c)]
        seen[p] = seen.get(p, 0) + 1
        culm_of[int(c)] = seen[p]
    organ = np.flatnonzero(np.isin(semantic, [SEMANTIC["leaf"], SEMANTIC["stem"], SEMANTIC["ear"]]))
    _, nn = tree.query(xyz[organ])
    owner = comp[nn]
    ok = np.isin(owner, keep)
    plant[organ[ok]] = [min(plant_of[int(c)], 9) for c in owner[ok]]
    culm[organ[ok]] = [min(culm_of[int(c)], 9) for c in owner[ok]]
    return Proposal(plant, culm, int(pcomp.max() + 1), len(keep))
