"""Labelling progress from the label folder: pots done, minutes, edits and counts per group and date."""
from __future__ import annotations

import json
from collections import defaultdict

from pclabel.core import summarise_log
from pclabel.project import DONE, NEW, Project


def pot_rows(project: Project, items=None) -> list[dict]:
    """One row per pot: status, checked share, active minutes, edits and counts."""
    rows = []
    for it in (project.items if items is None else items):
        status, info = project.status(it)
        f = project.files(it)
        log = summarise_log(f["log"]) if f["log"].exists() else dict(sessions=0, active_s=0.0, edits=0,
                                                                        points_edited=0)
        rows.append(dict(group=it.group, date=it.date, pot=it.pot, species=it.species, scan_id=it.scan_id,
                         status=status, checked=info["checked"], minutes=round(log["active_s"] / 60, 1),
                         sessions=log["sessions"], edits=log["edits"], counts=info["counts"],
                         counts_done=info["counts_done"], prelabel_model=prelabel_model(f["log"])))
    return rows


def prelabel_model(log_path) -> str | None:
    """The model recorded for a pot's pre-labels (the first ``prelabel`` event in its log)."""
    try:
        with open(log_path, encoding="utf-8") as fh:
            for line in fh:
                if '"prelabel"' in line:
                    e = json.loads(line)
                    if e.get("event") == "prelabel":
                        return e.get("model")
    except OSError:
        pass
    return None


def summary(project: Project, species: str | None = None) -> list[dict]:
    """One row per group and date: pots, started, done, minutes, edits, ears / culms / plants counted."""
    items = [it for it in project.items if not species or it.species.lower() == species.lower()]
    acc: dict = defaultdict(lambda: dict(pots=0, started=0, done=0, minutes=0.0, edits=0, ears=0, culms=0,
                                         plants=0))
    for r in pot_rows(project, items):
        a = acc[(r["group"], r["date"])]
        a["pots"] += 1
        a["started"] += r["status"] != NEW
        a["done"] += r["status"] == DONE
        a["minutes"] += r["minutes"]
        a["edits"] += r["edits"]
        a["ears"] += r["counts"].get("ear", 0)
        a["culms"] += r["counts"].get("culm", 0)
        a["plants"] += r["counts"].get("plant", 0)
    return [dict(group=g, date=d, **{k: (round(v, 1) if k == "minutes" else v) for k, v in a.items()})
            for (g, d), a in sorted(acc.items())]
