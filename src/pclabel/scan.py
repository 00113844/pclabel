"""The point cloud handed from a reader to the labelling tool."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Scan:
    """One point cloud to label.

    ``xyz`` keeps the file's own point order: label files are indexed by it and carry a SHA-1 of
    these float64 coordinates, so a reader must always return the same values in the same order.
    """
    xyz: np.ndarray                      # (n, 3) float64
    scan_id: str                         # file stem of the label files: labels/<scan_id>.npz
    rgb: np.ndarray | None = None        # (n, 3) colours in [0, 1], if the file has them
    ndvi: np.ndarray | None = None       # (n,) NDVI, if the file has it
    meta: dict = field(default_factory=dict)       # e.g. species, genotype (shown in the window)
    source: dict = field(default_factory=dict)     # how to read it again (an Item as a dict)
    native: object = None                # reader-specific extras (e.g. PlantEye structured points)

    def __post_init__(self) -> None:
        self.xyz = np.ascontiguousarray(np.asarray(self.xyz, dtype=np.float64))
        if self.xyz.ndim != 2 or self.xyz.shape[1] != 3:
            raise ValueError("xyz must have shape (n, 3)")
        n = len(self.xyz)
        if self.rgb is not None:
            self.rgb = np.asarray(self.rgb, dtype=np.float64).reshape(n, 3)
        if self.ndvi is not None:
            self.ndvi = np.asarray(self.ndvi, dtype=np.float64).reshape(n)

    @property
    def n(self) -> int:
        return len(self.xyz)
