"""Reader plug-ins: turn files on disk into :class:`~pclabel.scan.Scan` objects.

A reader does three things:

* ``index(root)`` lists the scans it can see under a project folder, as :class:`Item` records;
* ``item_for_file(path)`` returns the item for one file (or ``None`` if it cannot read it);
* ``load(item)`` reads the scan.

Readers are registered with :func:`register_reader`, or by other packages through the
``pclabel.readers`` entry point group (the entry point names a reader class or instance).
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path

from pclabel.scan import Scan


@dataclass(frozen=True)
class Item:
    """One scan in a project: group -> date -> pot (generic files: folder -> '' -> file name)."""
    reader: str                  # name of the reader that loads it
    path: str                    # file (or zip) holding the scan
    group: str = ""
    date: str = ""
    pot: str = ""
    species: str = ""
    scan_id: str = ""            # labels/<scan_id>.npz

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Item":
        return cls(**{k: d.get(k, "") for k in cls.__dataclass_fields__})

    @property
    def title(self) -> str:
        if self.date:
            sp = f" {self.species}" if self.species else ""
            return f"{self.group} pot {self.pot}{sp} {self.date}"
        return Path(self.path).name

    def sort_key(self) -> tuple:
        pot = int(self.pot) if str(self.pot).isdigit() else 0
        return (self.group, self.date, pot, str(self.pot))


class Reader:
    """Base class. Subclasses set ``name`` and ``suffixes`` and implement ``load``."""
    name = ""
    suffixes: tuple[str, ...] = ()           # file suffixes handled, lower case, e.g. (".ply",)
    description = ""

    def item_for_file(self, path: Path) -> Item | None:
        path = Path(path)
        if path.suffix.lower() not in self.suffixes:
            return None
        return Item(self.name, str(path), group=".", pot=path.name, scan_id=safe_id(path.stem))

    def index(self, root: Path) -> list[Item]:
        """Items for every readable file under ``root`` (generic readers: see :func:`walk_files`)."""
        return [it for p in walk_files(root, self.suffixes)
                if (it := self.item_for_file(p)) is not None]

    def load(self, item: Item) -> Scan:          # pragma: no cover - abstract
        raise NotImplementedError


_REGISTRY: dict[str, Reader] = {}
_ENTRY_POINTS_LOADED = False
SKIP_DIRS = {"labels", ".git", ".venv", "venv", "__pycache__", "node_modules", "site", ".pytest_cache"}
MAX_DEPTH = 3


def safe_id(text: str) -> str:
    """File-name-safe scan id."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("_") or "scan"


def walk_files(root: Path, suffixes: tuple[str, ...], depth: int = MAX_DEPTH) -> list[Path]:
    """Files with one of ``suffixes`` under ``root`` (at most ``depth`` folders deep, skipping
    label folders, virtual environments and hidden folders)."""
    root = Path(root)
    out: list[Path] = []
    if not root.is_dir() or depth < 0:
        return out
    for p in sorted(root.iterdir()):
        if p.is_dir():
            if p.name in SKIP_DIRS or p.name.startswith("."):
                continue
            out += walk_files(p, suffixes, depth - 1)
        elif p.suffix.lower() in suffixes and not p.name.endswith(".prelabel.npy"):
            out.append(p)
    return out


def register_reader(reader: Reader | type, *, replace: bool = True) -> Reader:
    """Add a reader (an instance or a class) to the registry and return the instance."""
    inst = reader() if isinstance(reader, type) else reader
    if not inst.name:
        raise ValueError("a reader needs a name")
    if replace or inst.name not in _REGISTRY:
        _REGISTRY[inst.name] = inst
    return _REGISTRY[inst.name]


def _load_entry_points() -> None:
    global _ENTRY_POINTS_LOADED
    if _ENTRY_POINTS_LOADED:
        return
    _ENTRY_POINTS_LOADED = True
    from importlib.metadata import entry_points
    for ep in entry_points(group="pclabel.readers"):
        try:
            register_reader(ep.load(), replace=False)
        except Exception as exc:                       # a broken plug-in must not stop the tool
            print(f"pclabel: reader plug-in {ep.name} failed to load: {exc}")


def readers() -> list[Reader]:
    """All registered readers; the PlantEye reader first (it claims whole folders)."""
    _load_entry_points()
    return list(_REGISTRY.values())


def get_reader(name: str) -> Reader:
    _load_entry_points()
    try:
        return _REGISTRY[name]
    except KeyError:
        raise KeyError(f"no reader called {name!r}; known: {sorted(_REGISTRY)}") from None


def supported_suffixes() -> list[str]:
    return sorted({s for r in readers() for s in r.suffixes})


def item_for_file(path: str | Path) -> Item:
    """The item for one file, from the first reader that accepts it."""
    path = Path(path)
    for r in readers():
        it = r.item_for_file(path)
        if it is not None:
            return it
    raise ValueError(f"no reader for {path.name} (supported: {', '.join(supported_suffixes())})")


def index(root: str | Path) -> list[Item]:
    """Every scan under a project folder. Folders claimed by a dataset reader (e.g. PlantEye group
    folders) are not searched again by the generic file readers."""
    root = Path(root)
    items: list[Item] = []
    claimed: set[Path] = set()
    for r in readers():
        found = r.index(root)
        found = [it for it in found if not any(Path(it.path).resolve().is_relative_to(c) for c in claimed)]
        items += found
        if getattr(r, "claims_folders", False):
            claimed |= {Path(it.path).resolve().parent for it in found}
    return sorted(items, key=Item.sort_key)


def load(item: Item | dict) -> Scan:
    """Read the scan of an item (or of an item written as a dict, e.g. in a subprocess)."""
    if isinstance(item, dict):
        item = Item.from_dict(item)
    scan = get_reader(item.reader).load(item)
    scan.source = item.to_dict()
    return scan


# built-in readers (PlantEye first: it claims its group folders)
from pclabel.readers.planteye import PlantEyeReader  # noqa: E402
from pclabel.readers.generic import LasReader, NpzReader, PlyReader, XyzReader  # noqa: E402

for _r in (PlantEyeReader, PlyReader, LasReader, NpzReader, XyzReader):
    register_reader(_r)

__all__ = ["Item", "Reader", "register_reader", "readers", "get_reader", "item_for_file", "index", "load",
           "supported_suffixes", "safe_id", "walk_files"]
