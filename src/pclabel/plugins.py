"""Finding plug-ins: ``module:attribute`` strings or names registered as entry points.

Entry point groups:

* ``pclabel.readers``     a :class:`pclabel.readers.Reader` class or instance;
* ``pclabel.prelabelers`` a factory ``factory(model: str | None) -> callable(scan) -> int8 labels``;
* ``pclabel.proposers``   a callable ``(scan, semantic, n_plants) -> proposal`` with ``plant_id``,
  ``culm_id``, ``n_plants`` and ``n_culms`` (see :mod:`pclabel.numbering`).
"""
from __future__ import annotations

import importlib
from importlib.metadata import entry_points


def load_object(spec: str):
    """Import ``package.module:attribute`` (or an entry point name in the prelabeler/proposer groups)."""
    if ":" not in spec:
        for group in ("pclabel.prelabelers", "pclabel.proposers"):
            for ep in entry_points(group=group):
                if ep.name == spec:
                    return ep.load()
        raise ValueError(f"plug-in {spec!r}: give module:attribute or the name of an installed plug-in")
    module, attr = spec.split(":", 1)
    obj = importlib.import_module(module)
    for part in attr.split("."):
        obj = getattr(obj, part)
    return obj


def available(group: str) -> list[str]:
    """Names of the installed plug-ins of an entry point group."""
    return sorted(ep.name for ep in entry_points(group=group))
