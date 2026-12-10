"""Readers for single point-cloud files: PLY, LAS/LAZ (needs ``laspy``), NPZ and XYZ text."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from pclabel.readers import Item, Reader
from pclabel.readers.ply import parse_ply
from pclabel.scan import Scan


def _unit_colour(rgb: np.ndarray) -> np.ndarray:
    """Colours to [0, 1] whatever their storage range (0-1, 0-255 or 0-65535)."""
    rgb = np.asarray(rgb, dtype=np.float64)
    top = float(np.nanmax(rgb)) if rgb.size else 1.0
    scale = 1.0 if top <= 1.0 else 255.0 if top <= 255.0 else 65535.0
    return rgb / scale


def _scan(item: Item, xyz, rgb=None, ndvi=None, meta=None) -> Scan:
    return Scan(xyz=xyz, scan_id=item.scan_id, rgb=None if rgb is None else _unit_colour(rgb),
                ndvi=ndvi, meta=meta or {})


class PlyReader(Reader):
    """PLY point clouds (ascii or binary). Uses ``red/green/blue`` and ``ndvi`` vertex fields if present;
    faces are ignored."""
    name = "ply"
    suffixes = (".ply",)
    description = "PLY point cloud"

    def load(self, item: Item) -> Scan:
        verts, _, _ = parse_ply(Path(item.path).read_bytes(), faces=False)
        names = verts.dtype.names or ()
        xyz = np.column_stack([verts["x"], verts["y"], verts["z"]]).astype(np.float64)
        rgb = np.column_stack([verts[c] for c in ("red", "green", "blue")]) \
            if {"red", "green", "blue"} <= set(names) else None
        ndvi = verts["ndvi"] if "ndvi" in names else None
        return _scan(item, xyz, rgb, ndvi)


class LasReader(Reader):
    """LAS and LAZ files through the optional ``laspy`` package (``pip install pclabel[las]``; LAZ also
    needs ``lazrs``). Uses the RGB channels when the point format has them."""
    name = "las"
    suffixes = (".las", ".laz")
    description = "LAS / LAZ point cloud (laspy)"

    def load(self, item: Item) -> Scan:
        try:
            import laspy
        except ImportError as exc:                  # pragma: no cover - depends on the install
            raise ImportError("reading LAS/LAZ files needs laspy: pip install laspy (and lazrs for LAZ)") from exc
        las = laspy.read(item.path)
        xyz = np.column_stack([np.asarray(las.x), np.asarray(las.y), np.asarray(las.z)]).astype(np.float64)
        dims = set(las.point_format.dimension_names)
        rgb = np.column_stack([np.asarray(las[c]) for c in ("red", "green", "blue")]) \
            if {"red", "green", "blue"} <= dims else None
        return _scan(item, xyz, rgb, meta={"las_version": str(las.header.version)})


class NpzReader(Reader):
    """NumPy ``.npz`` with an ``xyz`` (or ``points``) array of shape (n, 3), and optional ``rgb`` and
    ``ndvi``. Label files (they hold ``semantic`` but no coordinates) are skipped."""
    name = "npz"
    suffixes = (".npz",)
    description = "NumPy npz (xyz, optional rgb and ndvi)"

    def item_for_file(self, path: Path) -> Item | None:
        it = super().item_for_file(path)
        if it is None:
            return None
        try:
            with np.load(path, allow_pickle=False) as d:
                if not ({"xyz", "points"} & set(d.files)):
                    return None
        except (OSError, ValueError):
            return None
        return it

    def load(self, item: Item) -> Scan:
        with np.load(item.path, allow_pickle=False) as d:
            xyz = d["xyz"] if "xyz" in d.files else d["points"][:, :3]
            rgb = d["rgb"] if "rgb" in d.files else None
            ndvi = d["ndvi"] if "ndvi" in d.files else None
            return _scan(item, np.asarray(xyz), rgb, ndvi)


class XyzReader(Reader):
    """Text files with one point per line: ``x y z`` or ``x y z r g b`` (space, comma or tab
    separated; lines starting with # or a header line are skipped)."""
    name = "xyz"
    suffixes = (".xyz", ".txt", ".csv", ".pts")
    description = "XYZ text (x y z [r g b])"

    def load(self, item: Item) -> Scan:
        text = Path(item.path).read_text(encoding="utf-8", errors="replace").splitlines()
        rows = []
        for line in text:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.replace(",", " ").replace(";", " ").split()
            try:
                rows.append([float(v) for v in parts])
            except ValueError:
                continue                               # a header line
        if not rows:
            raise ValueError(f"no points in {item.path}")
        width = min(len(r) for r in rows)
        if width < 3:
            raise ValueError(f"{item.path}: need at least x y z per line")
        arr = np.array([r[:width] for r in rows], dtype=np.float64)
        rgb = arr[:, 3:6] if width >= 6 else None
        return _scan(item, arr[:, :3], rgb)
