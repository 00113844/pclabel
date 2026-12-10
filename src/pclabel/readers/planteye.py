"""PlantEye F600 group folders: one zip per scan date, one binary PLY per pot, and a ``pots.csv``.

Layout (as exported for the Cereal Derby experiment)::

    data/Group01_block1360/Group01_2026-09-15.zip
        Group01_2026-09-15/1360_20260915T012356_pot57.ply
        Group01_2026-09-15/pots.csv          (pot, species, genotype, substrate, ...)

Scans are read in memory from the zip; nothing is extracted. The scan id is
``block<block>_pot<pot>_<scan date>`` (the label file names used since the first labelled pots).
"""
from __future__ import annotations

import csv
import io
import re
import zipfile
from pathlib import Path

import numpy as np

from pclabel.readers import Item, Reader
from pclabel.readers.ply import parse_ply
from pclabel.scan import Scan

FNAME_RE = re.compile(r"(?P<block>\d+)_(?P<ts>\d{8}T\d{6})_pot(?P<pot>\d+)\.ply$")
ZIP_DATE_RE = re.compile(r"_(\d{4}-\d{2}-\d{2})\.zip$")


def ts_date(ts: str) -> str:
    return f"{ts[0:4]}-{ts[4:6]}-{ts[6:8]}"


def dated_zips(folder: Path) -> dict[str, Path]:
    """Scan date -> zip for a group folder."""
    out = {}
    for p in sorted(Path(folder).glob("*.zip")):
        m = ZIP_DATE_RE.search(p.name)
        if m:
            out[m.group(1)] = p
    return out


def is_group_folder(folder: Path) -> bool:
    return Path(folder).is_dir() and bool(dated_zips(folder))


def group_folders(root: Path) -> list[Path]:
    """The root itself if it is a group folder, otherwise its group sub-folders."""
    root = Path(root)
    if is_group_folder(root):
        return [root]
    if not root.is_dir():
        return []
    return [p for p in sorted(root.iterdir()) if p.is_dir() and not p.name.startswith(".") and is_group_folder(p)]


def read_pots_csv(z: zipfile.ZipFile) -> dict[str, dict]:
    """pots.csv rows keyed by PLY file name ({} when the zip has no pots.csv)."""
    name = next((n for n in z.namelist() if n.endswith("pots.csv")), None)
    if name is None:
        return {}
    rows = csv.DictReader(io.StringIO(z.read(name).decode("utf-8-sig")))
    return {r.get("filename", ""): r for r in rows}


def zip_items(group: Path, date: str, zpath: Path) -> list[Item]:
    with zipfile.ZipFile(zpath) as z:
        meta = read_pots_csv(z)
        items = []
        for name in sorted(z.namelist()):
            m = FNAME_RE.search(name)
            if m is None:
                continue
            row = meta.get(name.rsplit("/", 1)[-1], {})
            items.append(Item("planteye", str(zpath), group=group.name, date=date, pot=str(int(m["pot"])),
                              species=row.get("species", ""),
                              scan_id=f"block{int(m['block'])}_pot{int(m['pot'])}_{ts_date(m['ts'])}"))
    return items


class PlantEyeReader(Reader):
    """PlantEye F600 group folders and their dated zips (species from ``pots.csv``)."""
    name = "planteye"
    suffixes = (".zip",)
    description = "PlantEye F600 group folder (one zip per date)"
    claims_folders = True

    def index(self, root: Path) -> list[Item]:
        items = []
        for g in group_folders(root):
            for date, zpath in dated_zips(g).items():
                try:
                    items += zip_items(g, date, zpath)
                except (zipfile.BadZipFile, OSError):
                    continue
        return items

    def item_for_file(self, path: Path) -> Item | None:
        """A dated zip opens on its first pot."""
        path = Path(path)
        m = ZIP_DATE_RE.search(path.name)
        if path.suffix.lower() != ".zip" or m is None:
            return None
        try:
            items = zip_items(path.parent, m.group(1), path)
        except (zipfile.BadZipFile, OSError):
            return None
        return items[0] if items else None

    def load(self, item: Item) -> Scan:
        with zipfile.ZipFile(item.path) as z:
            name = next((n for n in sorted(z.namelist())
                         if (m := FNAME_RE.search(n)) and int(m["pot"]) == int(item.pot)), None)
            if name is None:
                raise FileNotFoundError(f"pot {item.pot} is not in {item.path}")
            verts, _, info = parse_ply(z.read(name), faces=False)
            row = read_pots_csv(z).get(name.rsplit("/", 1)[-1], {})
        m = FNAME_RE.search(name)
        names = verts.dtype.names or ()
        # float64 of the float32 file values, in file order: the label files' SHA-1 depends on it
        xyz = np.column_stack([verts["x"], verts["y"], verts["z"]]).astype(np.float64)
        rgb = (np.column_stack([verts["red"], verts["green"], verts["blue"]]) / 255.0
               if {"red", "green", "blue"} <= set(names) else None)
        ndvi = verts["ndvi"].astype(np.float64) if "ndvi" in names else None
        meta = dict(row)
        meta.setdefault("species", item.species)
        native = dict(points=verts, block=int(m["block"]), pot=int(m["pot"]), timestamp=m["ts"],
                      scanner=info["obj_info"], group_dir=str(Path(item.path).parent), date=item.date)
        return Scan(xyz=xyz, scan_id=item.scan_id, rgb=rgb, ndvi=ndvi, meta=meta, native=native)
