"""A project: a root folder of scans, indexed as group -> date -> pot, and its label folder."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from pclabel import readers
from pclabel.core import COUNT_KINDS
from pclabel.readers import Item

NEW, IN_PROGRESS, DONE = "not started", "in progress", "done"
DONE_CHECKED = 0.99            # a pot is done when this share of points is checked and all counts are done


def label_files(labels_dir: Path, scan_id: str) -> dict[str, Path]:
    """The files the tool writes for one scan (all next to each other in the label folder)."""
    base = Path(labels_dir) / f"{scan_id}.npz"
    return dict(labels=base, log=base.with_suffix(".log.jsonl"),
                counts=base.with_name(f"{scan_id}.counts.json"),
                prelabel=base.with_suffix(".prelabel.npy"), prelabel_meta=base.with_suffix(".prelabel.json"))


def pot_status(labels_dir: Path, scan_id: str) -> tuple[str, dict]:
    """(status, details) of a scan from its label file (checked share) and counts file (done flags)."""
    f = label_files(labels_dir, scan_id)
    info: dict = {"checked": None, "counts_done": {k: False for k in COUNT_KINDS}, "counts": {}}
    if f["counts"].exists():
        try:
            data = json.loads(f["counts"].read_text(encoding="utf-8"))
            info["counts_done"] = {k: bool(data.get("done", {}).get(k, False)) for k in COUNT_KINDS}
            info["counts"] = {k: int(data.get("counts", {}).get(k, 0)) for k in COUNT_KINDS}
        except (OSError, ValueError):
            pass
    if f["labels"].exists():
        try:
            with np.load(f["labels"], allow_pickle=False) as d:
                conf = d["confidence"]
                info["checked"] = float(np.mean(conf == 1)) if len(conf) else 0.0
        except (OSError, ValueError, KeyError):
            info["checked"] = 0.0
    if info["checked"] is not None and info["checked"] >= DONE_CHECKED and all(info["counts_done"].values()):
        return DONE, info
    if info["checked"] is not None or f["log"].exists() or f["counts"].exists():
        return IN_PROGRESS, info
    return NEW, info


class Project:
    """Scans under ``root`` (any registered reader) and the label folder they are saved to."""

    def __init__(self, root: str | Path, labels_dir: str | Path | None = None, items: list[Item] | None = None):
        self.root = Path(root).resolve()
        self.labels_dir = Path(labels_dir) if labels_dir else self.root / "labels"
        self._items = sorted(items, key=Item.sort_key) if items is not None else None

    @classmethod
    def for_path(cls, path: str | Path, labels_dir: str | Path | None = None) -> tuple["Project", Item | None]:
        """Project for a folder or a single file; returns (project, item to open first or None).

        A PlantEye group folder opens the folder above it, so the browser shows every group.
        """
        from pclabel.readers.planteye import is_group_folder
        path = Path(path).resolve()
        if path.is_dir():
            root = path.parent if is_group_folder(path) else path
            return cls(root, labels_dir), None
        item = readers.item_for_file(path)
        if item.reader == "planteye":
            return cls(path.parent.parent, labels_dir), item
        return cls(path.parent, labels_dir or path.parent / "labels"), item

    # -- index ------------------------------------------------------------------------------
    @property
    def items(self) -> list[Item]:
        if self._items is None:
            self._items = readers.index(self.root)
        return self._items

    def refresh(self) -> None:
        self._items = None

    def groups(self) -> list[str]:
        return sorted({it.group for it in self.items})

    def dates(self, group: str | None = None) -> list[str]:
        return sorted({it.date for it in self.items if group is None or it.group == group})

    def species(self) -> list[str]:
        return sorted({it.species for it in self.items if it.species})

    def pots(self, group: str, date: str) -> list[Item]:
        return [it for it in self.items if it.group == group and it.date == date]

    def find(self, group: str | None = None, date: str | None = None, pot: str | int | None = None,
             scan_id: str | None = None, path: str | None = None) -> Item | None:
        for it in self.items:
            if scan_id is not None and it.scan_id != scan_id:
                continue
            if path is not None and Path(it.path).resolve() != Path(path).resolve():
                continue
            if group is not None and Path(group).name != it.group:
                continue
            if date is not None and it.date != date:
                continue
            if pot is not None and str(pot) != it.pot:
                continue
            return it
        return None

    def queue(self, date: str, species: str | None = None, group: str | None = None) -> list[Item]:
        """The pots that Next / Previous pot walks through on a date: the group's pots, or with a
        species, the pots of that species in every group (group by group)."""
        if species:
            return [it for it in self.items if it.date == date and it.species.lower() == species.lower()]
        return [it for it in self.items if it.date == date and (group is None or it.group == group)]

    def neighbour(self, item: Item, step: int = 1, species: str | None = None) -> Item | None:
        """The next (step=+1) or previous (step=-1) pot after ``item`` in its queue, or None."""
        queue = self.queue(item.date, species, item.group)
        keys = [it.sort_key() for it in queue]
        here = item.sort_key()
        if here in keys:
            k = keys.index(here) + step
            return queue[k] if 0 <= k < len(queue) else None
        if step > 0:                                   # the current pot is not in the queue
            later = [it for it in queue if it.sort_key() > here]
            return later[0] if later else None
        earlier = [it for it in queue if it.sort_key() < here]
        return earlier[-1] if earlier else None

    # -- labels -----------------------------------------------------------------------------
    def files(self, item: Item) -> dict[str, Path]:
        return label_files(self.labels_dir, item.scan_id)

    def label_path(self, item: Item) -> Path:
        return self.files(item)["labels"]

    def status(self, item: Item) -> tuple[str, dict]:
        return pot_status(self.labels_dir, item.scan_id)
