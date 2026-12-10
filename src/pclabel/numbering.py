"""Optional plant and culm number proposals (the ``u`` key).

A proposer is a callable ``(scan, semantic, n_plants) -> proposal`` where ``proposal`` has
per-point ``plant_id`` and ``culm_id`` arrays (-1 = no proposal) and the counts ``n_plants`` and
``n_culms``. The window turns the proposal into faded, unconfirmed numbers; numbers a person typed
or confirmed are never overwritten.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Proposal:
    plant_id: np.ndarray
    culm_id: np.ndarray
    n_plants: int
    n_culms: int


def load_proposer(spec: str | None):
    if not spec:
        return None
    from pclabel.plugins import load_object
    return load_object(spec)
