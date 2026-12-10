"""Point-indexed real-scan label files with source-cloud integrity checks."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

SEMANTIC = {"leaf": 0, "stem": 1, "ear": 2, "unknown": 3, "soil": 4, "neighbour": 5}
# neighbour = plant material leaning in from an adjacent pot. Codes >= 3 are never organ ground truth.
MAX_CODE = max(SEMANTIC.values())


def xyz_sha1(xyz: np.ndarray) -> str:
    """SHA-1 of contiguous float64 XYZ values in the scan's original point order."""
    arr = np.ascontiguousarray(np.asarray(xyz, dtype=np.float64))
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError("xyz must have shape (n, 3)")
    return hashlib.sha1(arr.tobytes(order="C")).hexdigest()


def save_labels(path: str | Path, xyz: np.ndarray, semantic: np.ndarray,
                plant_id: np.ndarray, culm_id: np.ndarray, confidence: np.ndarray,
                instance_checked: np.ndarray | None = None) -> None:
    """Save labels without changing the source point cloud.

    confidence: 1 = class reviewed by a person. instance_checked: 1 = plant and culm numbers
    reviewed by a person (proposed numbers stay 0 until confirmed). Defaults to plant_id > 0.
    """
    n = len(xyz)
    if instance_checked is None:
        instance_checked = np.asarray(plant_id) > 0
    arrays = dict(semantic=np.asarray(semantic, dtype=np.int8),
                  plant_id=np.asarray(plant_id, dtype=np.int16),
                  culm_id=np.asarray(culm_id, dtype=np.int16),
                  confidence=np.asarray(confidence, dtype=np.uint8),
                  instance_checked=np.asarray(instance_checked, dtype=np.uint8))
    if any(a.shape != (n,) for a in arrays.values()):
        raise ValueError("each label array must have one value per point")
    if np.any((arrays["semantic"] < 0) | (arrays["semantic"] > MAX_CODE)):
        raise ValueError(f"semantic codes must be 0..{MAX_CODE}")
    for name in ("confidence", "instance_checked"):
        if np.any((arrays[name] != 0) & (arrays[name] != 1)):
            raise ValueError(f"{name} values must be 0 or 1")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, point_index=np.arange(n, dtype=np.int64), **arrays,
                        n_points=np.int64(n), xyz_sha1=np.asarray(xyz_sha1(xyz)))


def load_labels(path: str | Path, xyz: np.ndarray) -> dict:
    """Load labels and reject a point count/order/coordinate mismatch."""
    with np.load(path, allow_pickle=False) as data:
        result = {key: data[key].copy() for key in data.files}
    n = len(xyz)
    if int(result["n_points"]) != n or len(result["point_index"]) != n:
        raise ValueError(f"label point count {int(result['n_points'])} != scan count {n}")
    if not np.array_equal(result["point_index"], np.arange(n, dtype=np.int64)):
        raise ValueError("label point_index is not the original sequential point order")
    expected = xyz_sha1(xyz)
    found = str(result["xyz_sha1"].item())
    if found != expected:
        raise ValueError("label XYZ SHA-1 does not match this scan")
    if "instance_checked" not in result:          # files saved before proposals existed: numbers were typed
        result["instance_checked"] = (result["plant_id"] > 0).astype(np.uint8)
    for name in ("semantic", "plant_id", "culm_id", "confidence", "instance_checked"):
        if result[name].shape != (n,):
            raise ValueError(f"invalid {name} label shape")
    return result

