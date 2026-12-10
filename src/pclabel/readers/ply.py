"""A small PLY parser (ascii, binary little and big endian) without extra dependencies."""
from __future__ import annotations

import json

import numpy as np

_TYPES = {"char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1", "short": "i2", "int16": "i2",
          "ushort": "u2", "uint16": "u2", "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4",
          "float": "f4", "float32": "f4", "double": "f8", "float64": "f8"}


def parse_ply(raw: bytes, faces: bool = True) -> tuple[np.ndarray, np.ndarray, dict]:
    """Parse a PLY file held in memory.

    Returns (vertex structured array, faces (n, 3) int32 or empty, header info). ``info`` holds the
    comments and any ``obj_info name{json}`` blocks (PlantEye writes scanner settings there).
    """
    end = raw.index(b"end_header") + len(b"end_header")
    end = raw.index(b"\n", end) + 1
    header = raw[:end].decode("latin1").splitlines()
    if not header or header[0].strip() != "ply":
        raise ValueError("not a PLY file")
    fmt = header[1].split()[1]
    if fmt not in ("ascii", "binary_little_endian", "binary_big_endian"):
        raise ValueError(f"unsupported PLY format: {fmt}")
    order = "<" if fmt == "binary_little_endian" else ">"

    elements: list[list] = []          # [name, count, props]
    info: dict = {"comments": [], "obj_info": {}, "format": fmt}
    for line in header[2:]:
        tok = line.split()
        if not tok:
            continue
        if tok[0] == "element":
            elements.append([tok[1], int(tok[2]), []])
        elif tok[0] == "property":
            elements[-1][2].append(tok[1:])
        elif tok[0] == "comment":
            info["comments"].append(line[len("comment "):])
        elif tok[0] == "obj_info":
            body = line[len("obj_info "):]
            brace = body.find("{")
            if brace > 0:
                try:
                    info["obj_info"][body[:brace]] = json.loads(body[brace:])
                except ValueError:
                    pass
    if fmt == "ascii":
        return _parse_ascii(raw[end:], elements, info, faces)

    offset = end
    verts = None
    tri = np.empty((0, 3), np.int32)
    for name, count, props in elements:
        if any(p[0] == "list" for p in props):
            if name != "face":
                raise ValueError(f"unsupported list element: {name}")
            (kind, cnt_t, idx_t, _), = props
            dt = np.dtype([("n", order + _TYPES[cnt_t]), ("v", order + _TYPES[idx_t], 3)])
            if faces:
                f = np.frombuffer(raw, dt, count, offset)
                if count and not (f["n"] == 3).all():
                    raise ValueError("non-triangular faces are not supported")
                tri = f["v"].astype(np.int32)
            offset += count * dt.itemsize
            continue
        dt = np.dtype([(p[1], order + _TYPES[p[0]]) for p in props])
        if name == "vertex":
            verts = np.frombuffer(raw, dt, count, offset).copy()
        offset += count * dt.itemsize
    if verts is None:
        raise ValueError("PLY file has no vertex element")
    return verts, tri, info


def _parse_ascii(body: bytes, elements: list, info: dict, faces: bool):
    lines = body.decode("latin1").splitlines()
    pos = 0
    verts = None
    tri = np.empty((0, 3), np.int32)
    for name, count, props in elements:
        rows = lines[pos:pos + count]
        pos += count
        if name == "vertex":
            dt = np.dtype([(p[1], _TYPES[p[0]]) for p in props])
            table = np.array([r.split()[:len(props)] for r in rows], dtype=np.float64).reshape(count, len(props))
            verts = np.empty(count, dt)
            for k, p in enumerate(props):
                verts[p[1]] = table[:, k]
        elif name == "face" and faces:
            idx = [list(map(int, r.split()))[1:4] for r in rows if r.split()[:1] == ["3"]]
            tri = np.asarray(idx, np.int32).reshape(-1, 3)
    if verts is None:
        raise ValueError("PLY file has no vertex element")
    return verts, tri, info


def write_ply(path, xyz: np.ndarray, rgb: np.ndarray | None = None, extra: dict | None = None,
              binary: bool = True, comments: tuple[str, ...] = ()) -> None:
    """Write points (and optional 0-255 colours / extra float fields) as a PLY file."""
    xyz = np.asarray(xyz, np.float32)
    fields = [("x", "f4"), ("y", "f4"), ("z", "f4")]
    if rgb is not None:
        fields += [("red", "u1"), ("green", "u1"), ("blue", "u1")]
    for k in (extra or {}):
        fields.append((k, "f4"))
    arr = np.empty(len(xyz), np.dtype([(n, "<" + t) for n, t in fields]))
    arr["x"], arr["y"], arr["z"] = xyz.T
    if rgb is not None:
        rgb = np.asarray(rgb)
        for k, c in enumerate(("red", "green", "blue")):
            arr[c] = rgb[:, k]
    for k, v in (extra or {}).items():
        arr[k] = v
    names = {"f4": "float", "u1": "uchar"}
    head = ["ply", f"format {'binary_little_endian' if binary else 'ascii'} 1.0"]
    head += [f"comment {c}" for c in comments]
    head += [f"element vertex {len(xyz)}"] + [f"property {names[t]} {n}" for n, t in fields] + ["end_header"]
    with open(path, "wb") as fh:
        fh.write(("\n".join(head) + "\n").encode("latin1"))
        if binary:
            fh.write(arr.tobytes())
        else:
            for row in arr:
                fh.write((" ".join(str(v) for v in row.tolist()) + "\n").encode("latin1"))
