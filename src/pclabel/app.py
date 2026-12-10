"""State and actions of the labelling tool, without a window.

:class:`LabelApp` holds one scan's labels and everything the keys do to them. It draws nothing: it
asks a *view* (see :class:`View`) for the camera and the depth buffer when it selects, and the
window asks it for colours and status. With ``view=None`` every action that needs no camera
works, which is how the tests drive it.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Protocol

import numpy as np

from pclabel.core import (COUNT_KINDS, Counts, EditSession, NeighbourGraph, grow_correction, majority,
                          polygon_select, project, rect_select, relearn, similar_to, voxel_features, voxelize)
from pclabel.label_io import SEMANTIC, load_labels, save_labels

#                     leaf           stem            ear             unknown          soil          neighbour
CLASS_RGB = np.array([[60, 160, 70], [40, 110, 200], [235, 140, 30], [150, 150, 150], [90, 60, 40], [0, 170, 170]],
                     np.uint8)
INSTANCE_RGB = np.array([[150, 150, 150],                                   # unassigned
                         [230, 25, 75], [60, 180, 75], [0, 130, 200], [245, 130, 48], [145, 30, 180],
                         [70, 240, 240], [240, 50, 230], [210, 245, 60], [128, 128, 0]], np.uint8)
SELECTED_RGB = np.array([255, 0, 255], np.uint8)
CHECKED_RGB = np.array([40, 170, 90], np.uint8)
UNCHECKED_RGB = np.array([200, 60, 60], np.uint8)
MARKER_RGB = {"ear": "red", "culm": "black", "plant": "darkviolet"}     # count markers: unlike any class colour
MARKER_MM = 7.0                                # radius of a count marker
PICK_PX = 6                                    # a click picks the nearest visible voxel within this
COLOUR_MODES = ("class", "plant", "culm", "checked", "rgb", "ndvi")
LABEL_MODES = ("class", "plant", "culm", "checked")
NDVI_STOPS = np.array([[120, 80, 40], [230, 200, 60], [30, 140, 40]], float)   # low -> mid -> high NDVI
AUTOSAVE_EVERY = 25
CLIP_STEP_MM = 20.0
CLASS_KEYS = {1: "leaf", 2: "stem", 3: "ear", 0: "unknown", 9: "soil", 8: "neighbour"}
WAND_MODES = ("label", "shape", "colour")      # what the magic wand compares with the clicked voxel
WAND_TOL = {"shape": 0.3, "colour": 0.1}       # default tolerances (features and colours are 0-1)
WAND_TOL_RANGE = (0.005, 2.0)
WAND_STEP = 1.25                               # - and = divide / multiply the tolerance by this
WAND_HOP_VOX = 1.8                             # voxels this close (in voxel sizes) are neighbours


class View(Protocol):
    """What the logic needs from a 3D view (the window's VTK view implements it)."""

    def size(self) -> tuple[int, int]: ...                       # render window size in pixels

    def camera_matrix(self) -> np.ndarray: ...                   # 4x4 world -> normalised device coords

    def zbuffer(self, w: int, h: int) -> np.ndarray: ...         # depth in [0, 1], row 0 = bottom


def open_session(xyz: np.ndarray, label_path: Path, sid: str, prelabel, provenance: dict | None = None
                 ) -> EditSession:
    """Resume saved labels, or start from model pre-labels (unchecked).

    ``prelabel`` is called only for a new scan. ``provenance`` (which plug-in and model made the
    pre-labels) is then written to the time log as a ``prelabel`` event right after ``open``.
    """
    log = label_path.with_suffix(".log.jsonl")
    if label_path.exists():
        lab = load_labels(label_path, xyz)
        return EditSession(lab["semantic"], lab["plant_id"], lab["culm_id"], lab["confidence"],
                           instance_checked=lab["instance_checked"],
                           log_path=log, scan_id=sid)
    n = len(xyz)
    labels = prelabel()
    session = EditSession(labels, np.full(n, -1), np.full(n, -1), np.zeros(n), log_path=log, scan_id=sid)
    session.log("prelabel", **(provenance or {"plugin": None}))
    return session


class LabelApp:
    """One scan's labelling state and actions (no window; see :mod:`pclabel.gui` for the window)."""

    def __init__(self, xyz: np.ndarray, session: EditSession, label_path: Path, voxel_mm: float,
                 view: View | None = None, point_size: float = 4.0, rgb: np.ndarray | None = None,
                 ndvi: np.ndarray | None = None, scan=None, n_plants: int | None = None, proposer=None):
        self.scan = scan                  # the Scan (handed to the number proposer)
        self.n_plants = n_plants          # plants in the pot, if known (for proposals)
        self.proposer = proposer          # (scan, semantic, n_plants) -> proposal, or None
        self.xyz = np.asarray(xyz, dtype=np.float64)
        self.s = session
        self.label_path = Path(label_path)
        self.vox = voxelize(self.xyz, voxel_mm)
        self.voxel_mm = voxel_mm
        self.view = view
        self.point_size = point_size
        self.selected = np.zeros(self.vox.n, dtype=bool)
        self.mode = "class"               # or "plant" / "culm": waiting for a digit
        self.colour_mode = "class"
        self.visible_only = True
        self.hide_leaves = False
        self.hide_done = False
        self.hide_neighbour = False
        self.z = self.vox.centres[:, 2]
        self.z_cut = float(self.z.max()) if self.vox.n else 0.0
        self.voxel_rgb = self._voxel_mean(rgb, 3)            # scanner colour per voxel, 0-1
        self.voxel_ndvi = self._voxel_mean(ndvi, 1)
        self.last_label_mode = "class"
        self.edits_since_save = 0
        self.message = "press F1 for help"
        self.count_path = self.label_path.with_name(self.label_path.stem + ".counts.json")
        self.counts = Counts.load(self.count_path, self.label_path.stem)
        self.marking = None              # 'ear' / 'culm' / 'plant' while counting
        self._feats = None               # voxel features for f / i (computed on first use)
        self._last_fix = None            # (voxel ids, their class before, new class) of the last class edit
        self.wand = False                # magic wand armed: a click grows a region
        self.wand_mode = "label"
        self.wand_tol = dict(WAND_TOL)
        self.wand_ms = None              # time of the last region growth (ms)
        self._graph = None               # voxel neighbour graph for the wand (built on first use)
        self._wand_colour = {}           # normalised colour features per kind ('rgb' / 'ndvi')
        self._last_wand = None           # (seed, remove, selection before, selection after)

    def _voxel_mean(self, values, dims: int):
        if values is None:
            return None
        v = np.asarray(values, dtype=np.float64).reshape(len(self.xyz), dims)
        counts = np.bincount(self.vox.point_voxel, minlength=self.vox.n)[:, None]
        sums = np.column_stack([np.bincount(self.vox.point_voxel, v[:, k], self.vox.n) for k in range(dims)])
        return sums / np.maximum(counts, 1)

    def _ndvi_rgb(self) -> np.ndarray:
        v = self.voxel_ndvi[:, 0]
        lo, hi = np.nanpercentile(v, [2, 98])
        t = np.clip((v - lo) / max(hi - lo, 1e-9), 0, 1) * 2           # 0..2 across the three stops
        i = np.minimum(t.astype(int), 1)
        f = (t - i)[:, None]
        return (NDVI_STOPS[i] * (1 - f) + NDVI_STOPS[i + 1] * f).astype(np.uint8)

    # -- what is shown ----------------------------------------------------------------------
    def voxel_values(self, which: str) -> np.ndarray:
        if which == "class":
            return majority(self.s.semantic, self.vox.point_voxel, self.vox.n, len(SEMANTIC), missing=3)
        if which == "plant":
            return majority(self.s.plant_id, self.vox.point_voxel, self.vox.n, 10)
        if which == "culm":
            key = np.where((self.s.plant_id > 0) & (self.s.culm_id > 0), self.s.culm_id, -1)
            return majority(key, self.vox.point_voxel, self.vox.n, 10)
        if which == "numbers_checked":
            return majority(self.s.instance_checked.astype(np.int64), self.vox.point_voxel, self.vox.n, 2, missing=0)
        return majority(self.s.confidence.astype(np.int64), self.vox.point_voxel, self.vox.n, 2, missing=0)

    def done(self) -> np.ndarray:
        """Voxels finished for the current view: checked (class views), numbered (plant/culm views).

        In the plant and culm views, soil, neighbour and unknown voxels never get a number, so they
        count as done there too.
        """
        if self.colour_mode in ("plant", "culm"):
            organ = np.isin(self.voxel_values("class"), [SEMANTIC["leaf"], SEMANTIC["stem"], SEMANTIC["ear"]])
            return (self.voxel_values("numbers_checked") == 1) | ~organ
        return self.voxel_values("checked") == 1

    def shown(self) -> np.ndarray:
        mask = self.z <= self.z_cut + 1e-9
        if self.hide_leaves:
            mask &= self.voxel_values("class") != SEMANTIC["leaf"]
        if self.hide_done:
            mask &= ~self.done()
        if self.hide_neighbour:
            mask &= self.voxel_values("class") != SEMANTIC["neighbour"]
        return mask

    def colours(self) -> np.ndarray:
        if self.colour_mode == "class":
            rgb = CLASS_RGB[self.voxel_values("class")]
        elif self.colour_mode in ("plant", "culm"):
            v = self.voxel_values(self.colour_mode)
            rgb = INSTANCE_RGB[np.clip(v, 0, 9) * (v > 0)].astype(np.float64)
            proposed = (v > 0) & (self.voxel_values("numbers_checked") == 0)
            rgb[proposed] = 0.45 * rgb[proposed] + 0.55 * 255          # faded = proposed, not yet confirmed
            rgb = rgb.astype(np.uint8)
        elif self.colour_mode == "rgb" and self.voxel_rgb is not None:
            # display-only brightness stretch: PlantEye colours are dark (its own flash lighting)
            scale = np.nanpercentile(self.voxel_rgb.max(axis=1), 98)
            rgb = (np.clip(self.voxel_rgb / max(scale, 1e-6), 0, 1) ** 0.8 * 255).astype(np.uint8)
        elif self.colour_mode == "ndvi" and self.voxel_ndvi is not None:
            rgb = self._ndvi_rgb()
        else:
            rgb = np.where(self.voxel_values("checked")[:, None] == 1, CHECKED_RGB, UNCHECKED_RGB).astype(np.uint8)
        rgb = rgb.copy()
        rgb[self.selected] = SELECTED_RGB
        return rgb

    def checked_numbers_share(self) -> float | None:
        organ = self.s.semantic <= SEMANTIC["ear"]
        return float(self.s.instance_checked[organ].mean()) if organ.any() else None

    def mode_text(self) -> str:
        """What the tool is waiting for, in a few words (the window's mode indicator)."""
        if self.mode == "plant":
            return "waiting for plant number: 1-9 (0 clears)"
        if self.mode == "culm":
            return "waiting for culm number: 1-9 (0 clears)"
        if self.marking:
            return f"counting {self.marking}s: click each one, Esc stops"
        if self.wand:
            return (f"magic wand ({self.wand_text()}): click a voxel, shift-click removes; "
                    f"W: similar by, - / =: tolerance; w or Esc stops")
        return ""

    def wand_text(self) -> str:
        """The wand's similarity mode and tolerance, e.g. 'shape, tolerance 0.2'."""
        if self.wand_mode == "label":
            return "same " + {"plant": "plant number", "culm": "culm number"}.get(self.colour_mode, "class")
        return f"{self.wand_mode}, tolerance {self.wand_tol[self.wand_mode]:.3g}"

    def status(self) -> str:
        mode = {"class": "", "plant": "  >> type plant number 1-9 (0 clears)",
                "culm": "  >> type culm number 1-9 (0 clears)"}[self.mode]
        share = self.checked_numbers_share()
        nums = (f"numbers checked {100 * share:.0f}% | "
                if self.colour_mode in ("plant", "culm") and share is not None else "")
        return (f"selected {int(self.selected.sum())} voxels | {nums}checked {100 * self.s.reviewed_fraction():.0f}% "
                f"| colour: {self.colour_mode} | visible-only: {'on' if self.visible_only else 'off'} "
                f"| leaves {'hidden' if self.hide_leaves else 'shown'} "
                f"| done {'hidden' if self.hide_done else 'shown'} "
                f"| neighbour {'hidden' if self.hide_neighbour else 'shown'} | height cut {self.z_cut:.0f} mm "
                f"| wand: {self.wand_text()} "
                f"| {self.s.active_seconds() / 60:.1f} min{mode}\n{self.count_status()}\n{self.message}")

    def count_status(self) -> str:
        parts = [f"{k}s {self.counts.n(k)}{' (done)' if self.counts.done[k] else ''}" for k in COUNT_KINDS]
        line = "counts: " + "   ".join(parts)
        if self.marking:
            line += (f"   >> COUNTING {self.marking.upper()}S: click each one (click a marker to remove it); "
                     f"Esc stops")
        return line

    # -- selection ----------------------------------------------------------------------------
    def _projection(self):
        w, h = self.view.size()
        return project(self.vox.centres, self.view.camera_matrix(), w, h), w, h

    def select_rect(self, x0: float, y0: float, x1: float, y1: float, remove: bool = False) -> int:
        """Add voxels inside a display rectangle (pixels, origin bottom-left) to the selection."""
        candidates = np.flatnonzero(self.shown())
        if self.view is None or not len(candidates):
            return 0
        (xy, depth), w, h = self._projection()
        zbuf = self.view.zbuffer(w, h) if self.visible_only else None
        ids = rect_select(xy, depth, (x0, y0, x1, y1), zbuffer=zbuf, candidates=candidates)
        return self._apply_selection(ids, remove, "rect")

    def select_polygon(self, poly, remove: bool = False) -> int:
        """Add (or remove) the voxels whose projected centre lies inside a display polygon.

        ``poly`` is a (K, 2) array of display pixels (origin bottom-left), K >= 3. With visible-only
        on, voxels hidden behind a nearer surface are left out, as for the rectangle.
        """
        poly = np.asarray(poly, float).reshape(-1, 2)
        if len(poly) < 3:
            self.message = "a polygon needs at least 3 corners"
            return 0
        candidates = np.flatnonzero(self.shown())
        if self.view is None or not len(candidates):
            return 0
        (xy, depth), w, h = self._projection()
        zbuf = self.view.zbuffer(w, h) if self.visible_only else None
        ids = polygon_select(xy, depth, poly, zbuffer=zbuf, candidates=candidates)
        return self._apply_selection(ids, remove, "polygon", corners=int(len(poly)))

    def _apply_selection(self, ids: np.ndarray, remove: bool, tool: str, **info) -> int:
        self.selected[ids] = not remove
        self.message = (f"removed {len(ids)} voxels from the selection" if remove
                        else f"added {len(ids)} voxels to the selection")
        self._log_select(tool, remove, len(ids), **info)
        return len(ids)

    def _log_select(self, tool: str, remove: bool, n_voxels: int, **info) -> None:
        """A ``select`` event in the time log: tool, add or remove, and how many voxels it took."""
        self.s.log("select", tool=tool, mode="remove" if remove else "add", n_voxels=int(n_voxels), **info)

    def select_all_shown(self) -> None:
        shown = self.shown()
        self.selected |= shown
        self.message = "selected everything shown"
        self._log_select("all", False, int(shown.sum()))

    def clear(self) -> None:
        self.selected[:] = False
        self.mode = "class"
        self._last_wand = None
        if self.wand:
            self.wand = False
            self.message = "magic wand off, selection cleared"
            return
        if self.marking:
            self.message = f"stopped counting {self.marking}s"
            self.marking = None
            return
        self.message = "selection cleared"

    def _points(self) -> np.ndarray:
        return self.vox.points_of(np.flatnonzero(self.selected))

    # -- edits --------------------------------------------------------------------------------
    def _after_edit(self, n: int, what: str) -> None:
        self.message = f"{what}: {n} points" if n else "nothing selected (press r and drag a rectangle)"
        if n:
            self.selected[:] = False
            self.edits_since_save += 1
            if self.edits_since_save >= AUTOSAVE_EVERY:
                self.save()

    def digit(self, d: int) -> None:
        pts = self._points()
        if self.mode == "plant":
            self._after_edit(self.s.set_plant(pts, d if d > 0 else -1), f"plant {d or 'cleared'}")
        elif self.mode == "culm":
            self._after_edit(self.s.set_culm(pts, d if d > 0 else -1), f"culm {d or 'cleared'}")
        else:
            code = SEMANTIC.get(CLASS_KEYS.get(d, ""))
            if code is None:
                self.message = "class keys: 1 leaf, 2 stem, 3 ear, 0 unknown, 9 soil/pot, 8 neighbour pot"
                return
            name = {v: k for k, v in SEMANTIC.items()}[code]
            sel = np.flatnonzero(self.selected)
            before = self.voxel_values("class")[sel]
            n = self.s.set_class(pts, code)
            if n:
                self._last_fix = (sel, before, code)
            self._after_edit(n, name)
        self.mode = "class"

    def confirm(self) -> None:
        if self.colour_mode in ("plant", "culm"):
            self._after_edit(self.s.confirm_numbers(self._points()), "numbers confirmed")
        else:
            self._after_edit(self.s.confirm(self._points()), "checked")

    # -- human in the loop ------------------------------------------------------------------
    def features(self) -> np.ndarray:
        if self._feats is None:
            self._feats = voxel_features(self.vox.centres, self.voxel_mm, self.voxel_rgb, self.voxel_ndvi)
        return self._feats

    def accept_remaining(self) -> None:
        """Mark every shown, still unchecked voxel as checked with its current label (class view)."""
        if self.colour_mode in ("plant", "culm"):
            self.message = "M works in the class view (press c): numbers are confirmed with m"
            return
        todo = self.shown() & (self.voxel_values("checked") == 0)
        pts = self.vox.points_of(np.flatnonzero(todo))
        pts = pts[self.s.confidence[pts] == 0]
        n = self.s.confirm(pts)
        self._after_edit(n, f"accepted the remaining {int(todo.sum())} voxels as labelled")

    def follow_fix(self) -> None:
        """Select the voxels that obviously belong with the last class correction."""
        if self._last_fix is None:
            self.message = "f follows a class correction: select voxels and press 1/2/3 first"
            return
        seeds, before, code = self._last_fix
        wrong = np.bincount(before[before != code], minlength=8).argmax() if (before != code).any() else None
        if wrong is None:
            self.message = "the last correction did not change any class; nothing to follow"
            return
        cls = self.voxel_values("class")
        cand = self.shown() & (cls == wrong) & (self.voxel_values("checked") == 0)
        grown = grow_correction(self.vox.centres, seeds, cand, self.voxel_mm, feats=self.features())
        self.selected[:] = False
        self.selected[grown] = True
        self.s.log("follow", n_voxels=int(len(grown)))
        name = {v: k for k, v in SEMANTIC.items()}
        key = {SEMANTIC["leaf"]: 1, SEMANTIC["stem"]: 2, SEMANTIC["ear"]: 3}.get(code, "")
        self.message = (f"{len(grown)} more {name[wrong]} voxels look like your correction: press {key} "
                        f"({name[code]}) to apply, d to trim, Esc to cancel") if len(grown) else \
            "nothing obviously belongs with the last correction"

    def learn(self) -> None:
        """Re-predict the unchecked voxels from what has been checked in this pot."""
        cls = self.voxel_values("class")
        checked = self.voxel_values("checked") == 1
        new, changed = relearn(self.features(), cls, checked, self.vox.centres)
        if not changed.any():
            self.message = ("learn: nothing to change (check at least ~20 voxels of two classes first)"
                            if checked.sum() < 20 else "learn: the model agrees with the remaining labels")
            return
        ids, codes = [], []
        for v in np.flatnonzero(changed):
            pts = self.vox.points_of([v])
            pts = pts[self.s.confidence[pts] == 0]
            ids.append(pts)
            codes.append(np.full(len(pts), new[v]))
        n = self.s.propose_class(np.concatenate(ids), np.concatenate(codes).astype(np.int8), event="learn")
        self.selected[:] = False
        self.selected[changed] = True
        name = {v: k for k, v in SEMANTIC.items()}
        moved = ", ".join(f"{int((changed & (new == c)).sum())} to {name[c]}" for c in np.unique(new[changed]))
        self.message = (f"learnt from {int(checked.sum())} checked voxels: changed {int(changed.sum())} voxels "
                        f"({moved}; {n} points), shown selected. m accepts, z undoes, Esc keeps them unchecked")

    def propose_numbers(self) -> None:
        """Proposed plant/culm numbers for organ points whose numbers nobody has reviewed yet."""
        if self.scan is None:
            self.message = "no scan loaded"
            return
        if self.proposer is None:
            self.message = "no number proposer plug-in is set (see the docs: pre-label and proposer plug-ins)"
            return
        pr = self.proposer(self.scan, self.s.semantic, self.n_plants)
        organ = np.isin(self.s.semantic, [SEMANTIC["leaf"], SEMANTIC["stem"], SEMANTIC["ear"]])
        free = organ & (self.s.instance_checked == 0)
        reviewed = organ & (self.s.instance_checked == 1) & (self.s.plant_id > 0)
        plant = np.full(len(self.xyz), -1, np.int16)
        culm = np.full(len(self.xyz), -1, np.int16)
        used = set(np.unique(self.s.plant_id[reviewed]).tolist())
        # a plant the user already numbered keeps its number: it goes to the one proposed plant that
        # holds at least half of its points (one to one); every other proposed plant gets a free number
        keep = {}
        for u in sorted(used):
            got = pr.plant_id[reviewed & (self.s.plant_id == u)]
            got = got[got > 0]
            if len(got):
                best = int(np.bincount(got).argmax())
                if np.mean(got == best) >= 0.5 and best not in keep:
                    keep[best] = u
        for p in np.unique(pr.plant_id[pr.plant_id > 0]):
            mine = pr.plant_id == p
            if int(p) in keep:
                target = keep[int(p)]
                offset = int(self.s.culm_id[reviewed & (self.s.plant_id == target)].max(initial=0))
            else:
                target = next((k for k in range(1, 10) if k not in used), -1)
                offset = 0
                used.add(target)
            if target < 1:
                continue
            plant[mine] = target
            culm[mine] = np.where(pr.culm_id[mine] + offset <= 9, pr.culm_id[mine] + offset, -1)
        ids = np.flatnonzero(free & (plant > 0))
        clear = np.flatnonzero(free & (plant <= 0) & (self.s.plant_id > 0))   # stale earlier proposals
        ids = np.concatenate([ids, clear])
        n = self.s.propose_numbers(ids, plant[ids], np.where(plant[ids] > 0, culm[ids], -1))
        self.colour_mode = self.last_label_mode = "plant"
        self.message = (f"proposed {pr.n_plants} plants, {pr.n_culms} culms for {n} points (faded). "
                        f"Check them: select the right ones and press m; fix the rest with p/k/n")

    def undo(self) -> None:
        n = self.s.undo()
        self.message = f"undone ({n} points)" if n else "nothing to undo"

    def save(self) -> None:
        save_labels(self.label_path, self.xyz, self.s.semantic, self.s.plant_id, self.s.culm_id,
                    self.s.confidence, self.s.instance_checked)
        self.counts.save(self.count_path)
        self.s.log("save", reviewed=round(self.s.reviewed_fraction(), 4),
                   counts={k: self.counts.n(k) for k in COUNT_KINDS})
        self.edits_since_save = 0
        self.message = f"saved {self.label_path}"

    # -- counting ------------------------------------------------------------------------------
    def start_counting(self, kind: str) -> None:
        self.marking = None if self.marking == kind else kind
        self.wand = False
        self.message = (f"counting {kind}s: click each one" if self.marking else f"stopped counting {kind}s")

    def counts_done(self) -> None:
        """Mark counts as finished: the kind being counted, or (not counting) every kind on this pot.

        Never un-marks: clicking twice must not undo it. Adding or removing a marker later is fine.
        """
        kinds = [self.marking] if self.marking else list(COUNT_KINDS)
        for k in kinds:
            self.counts.done[k] = True
            self.s.log("counts_done", kind=k, n=self.counts.n(k), done=True)
        self.counts.save(self.count_path)
        self.message = "counted and saved: " + ", ".join(f"{self.counts.n(k)} {k}s" for k in kinds)
        self.marking = None

    def pick_voxel(self, x: float, y: float) -> int | None:
        """Visible voxel nearest the display point (x, y) within PICK_PX pixels, or None."""
        candidates = np.flatnonzero(self.shown())
        if self.view is None or not len(candidates):
            return None
        (xy, depth), w, h = self._projection()
        ids = rect_select(xy, depth, (x - PICK_PX, y - PICK_PX, x + PICK_PX, y + PICK_PX),
                          zbuffer=self.view.zbuffer(w, h), candidates=candidates)
        if not len(ids):
            return None
        return int(ids[np.argmin(np.hypot(xy[ids, 0] - x, xy[ids, 1] - y))])

    def count_click(self, x: float, y: float) -> None:
        v = self.pick_voxel(x, y)
        if v is None:
            self.message = "no plant under the click: click on a visible point"
            return
        kind = self.marking
        what = self.counts.click(kind, self.vox.centres[v])
        self.s.log("count", kind=kind, action=what, n=self.counts.n(kind))
        self.message = f"{kind} {what}: {self.counts.n(kind)} {kind}s"

    # -- magic wand ------------------------------------------------------------------------------
    def start_wand(self) -> None:
        """Arm (or disarm) the magic wand; stops counting. Builds the neighbour graph once per scan."""
        self.wand = not self.wand
        self._last_wand = None
        if not self.wand:
            self.message = "magic wand off"
            return
        self.marking = None
        if self.wand_mode == "colour" and self._wand_colours() is None:
            self.wand_mode = "label"
        self._warm_wand()
        self.message = f"magic wand ({self.wand_text()}): click a voxel"

    def _warm_wand(self) -> None:
        """Compute what the current wand mode needs (cached per scan), so a click is quick."""
        self.graph()
        if self.wand_mode == "shape":
            self.features()
        elif self.wand_mode == "colour":
            self._wand_colours()

    def graph(self) -> NeighbourGraph:
        if self._graph is None:
            if self.voxel_mm > 0:
                spacing = self.voxel_mm
            else:                                        # single points: their typical spacing
                from scipy.spatial import cKDTree
                d, _ = cKDTree(self.vox.centres).query(self.vox.centres, k=min(2, self.vox.n))
                spacing = float(np.median(np.asarray(d).reshape(self.vox.n, -1)[:, -1])) or 1.0
            self._graph = NeighbourGraph(self.vox.centres, WAND_HOP_VOX * spacing)
        return self._graph

    def _wand_colours(self) -> np.ndarray | None:
        """Scanner colour per voxel scaled to 0-1: NDVI in the NDVI view (or without RGB), else RGB."""
        kind = "ndvi" if (self.colour_mode == "ndvi" or self.voxel_rgb is None) else "rgb"
        if kind == "ndvi" and self.voxel_ndvi is None:
            return None
        if kind not in self._wand_colour:
            if kind == "rgb":            # the same brightness stretch as the RGB view
                scale = np.nanpercentile(self.voxel_rgb.max(axis=1), 98)
                c = np.clip(self.voxel_rgb / max(scale, 1e-6), 0, 1)
            else:
                lo, hi = np.nanpercentile(self.voxel_ndvi[:, 0], [2, 98])
                c = np.clip((self.voxel_ndvi - lo) / max(hi - lo, 1e-9), 0, 1)
            self._wand_colour[kind] = np.nan_to_num(c)
        return self._wand_colour[kind]

    def _label_key(self) -> np.ndarray:
        """Per voxel, the label the 'label' wand compares: class, or the plant / culm number in those views."""
        if self.colour_mode == "plant":
            return self.voxel_values("plant")
        if self.colour_mode == "culm":                    # culm numbers restart in every plant
            numbered = (self.s.plant_id > 0) & (self.s.culm_id > 0)
            key = np.where(numbered, self.s.plant_id.astype(np.int64) * 100 + self.s.culm_id, -1)
            uniq, code = np.unique(key, return_inverse=True)          # compact codes for majority()
            code = np.where(key >= 0, code.reshape(-1) - int(uniq[0] < 0), -1)
            return majority(code, self.vox.point_voxel, self.vox.n, max(len(uniq), 1))
        return self.voxel_values("class")

    def wand_region(self, seed: int) -> np.ndarray:
        """Voxel ids of the region the wand grows from ``seed``: shown voxels similar to the seed (in
        the current wand mode), connected to it through neighbours within WAND_HOP_VOX voxel sizes."""
        t0 = time.perf_counter()
        ok = self.shown()
        mode = self.wand_mode
        if mode == "label":
            key = self._label_key()
            ok &= key == key[seed]
        else:
            vals = self.features()[:, :5] if mode == "shape" else self._wand_colours()
            if vals is None:
                vals = self.features()[:, :5]
                mode = "shape"
            # reference: the seed and its direct neighbours (one noisy voxel does not decide)
            near = np.concatenate([[seed], self.graph().neighbours([seed])])
            ref = np.median(vals[near], axis=0)
            ok &= similar_to(vals, ref, self.wand_tol[mode], metric="max" if mode == "shape" else "rms")
        ok[seed] = True
        ids = self.graph().grow(seed, ok)
        self.wand_ms = 1000 * (time.perf_counter() - t0)
        return ids

    def wand_click(self, x: float, y: float, remove: bool = False) -> int:
        """Click with the wand at display (x, y): add (or remove) the region grown from that voxel."""
        seed = self.pick_voxel(x, y)
        if seed is None:
            self.message = "no plant under the click: click on a visible point"
            return 0
        return self.wand_select(seed, remove)

    def wand_select(self, seed: int, remove: bool = False) -> int:
        before = self.selected.copy()
        ids = self.wand_region(seed)
        self.selected[ids] = not remove
        self._last_wand = (seed, remove, before, self.selected.copy())
        verb = "removed" if remove else "added"
        self.message = (f"wand ({self.wand_text()}) {verb} {len(ids)} voxels in {self.wand_ms:.0f} ms; "
                        f"- / = change the tolerance, W what is compared")
        self._log_select("wand", remove, len(ids), similar=self.wand_mode,
                         tol=None if self.wand_mode == "label" else round(self.wand_tol[self.wand_mode], 4),
                         ms=round(self.wand_ms, 1))
        return len(ids)

    def _regrow(self) -> None:
        """Redo the last wand click with the new mode or tolerance, if the selection is still its result."""
        last = self._last_wand
        if not self.wand or last is None or not np.array_equal(self.selected, last[3]):
            self._last_wand = None
            self.message = f"magic wand: {self.wand_text()}"
            return
        seed, remove, before, _ = last
        self.selected[:] = before
        self.wand_select(seed, remove)

    def wand_tolerance(self, factor: float) -> None:
        """Multiply the tolerance of the current wand mode (the label mode has none)."""
        if self.wand_mode == "label":
            self.message = "the label wand has no tolerance: press W for shape or colour"
            return
        lo, hi = WAND_TOL_RANGE
        self.wand_tol[self.wand_mode] = float(np.clip(self.wand_tol[self.wand_mode] * factor, lo, hi))
        self._regrow()

    def cycle_wand_mode(self) -> None:
        modes = [m for m in WAND_MODES if m != "colour" or self._wand_colours() is not None]
        self.wand_mode = modes[(modes.index(self.wand_mode) + 1) % len(modes)] if self.wand_mode in modes \
            else modes[0]
        if self.wand:
            self._warm_wand()
        self._regrow()

    def toggle_visible_only(self) -> None:
        self.visible_only = not self.visible_only
        self.message = f"visible only {'on' if self.visible_only else 'off'}"

    def toggle_leaves(self) -> None:
        self.hide_leaves = not self.hide_leaves
        self.message = "leaves hidden" if self.hide_leaves else "leaves shown"

    def toggle_neighbour(self) -> None:
        self.hide_neighbour = not self.hide_neighbour
        self.message = "neighbour-pot voxels hidden" if self.hide_neighbour else "neighbour-pot voxels shown"

    def toggle_done(self) -> None:
        self.hide_done = not self.hide_done
        what = {"plant": "voxels with a plant number", "culm": "voxels with a culm number"}.get(
            self.colour_mode, "checked voxels")
        self.message = f"{what} hidden" if self.hide_done else "everything shown"

    def next_number(self) -> None:
        """Give the selection the next unused plant number, or (culm view) the next culm of its plant."""
        pts = self._points()
        if not len(pts):
            self.message = "nothing selected (press r and drag a rectangle)"
            return
        if self.colour_mode == "culm":
            plants = self.s.plant_id[pts]
            plants = plants[plants > 0]
            if not len(plants):
                self.message = "give the selection a plant number first (p + digit, or n in plant view)"
                return
            plant = int(np.bincount(plants).argmax())
            culm = int(self.s.culm_id[self.s.plant_id == plant].max(initial=0)) + 1
            if culm > 9:
                self.message = f"plant {plant} already has 9 culms"
                return
            self._after_edit(self.s.set_culm(pts, culm), f"plant {plant}, culm {culm}")
            return
        plant = int(self.s.plant_id.max(initial=0)) + 1
        if plant > 9:
            self.message = "already 9 plants numbered"
            return
        self._after_edit(self.s.set_plant(pts, plant), f"plant {plant}")

    def colour_modes(self) -> list[str]:
        return [m for m in COLOUR_MODES if not (m == "rgb" and self.voxel_rgb is None)
                and not (m == "ndvi" and self.voxel_ndvi is None)]

    def cycle_colour(self) -> None:
        modes = self.colour_modes()
        self.colour_mode = modes[(modes.index(self.colour_mode) + 1) % len(modes)]
        if self.colour_mode in LABEL_MODES:
            self.last_label_mode = self.colour_mode

    def set_colour(self, mode: str) -> None:
        if mode in self.colour_modes():
            self.colour_mode = mode
            if mode in LABEL_MODES:
                self.last_label_mode = mode

    def toggle_rgb(self) -> None:
        """Flip between the scanner's own colours and the last label colouring."""
        if self.voxel_rgb is None:
            self.message = "this scan has no colour"
            return
        if self.colour_mode == "rgb":
            self.colour_mode = self.last_label_mode
        else:
            if self.colour_mode in LABEL_MODES:
                self.last_label_mode = self.colour_mode
            self.colour_mode = "rgb"

    def move_cut(self, step: float) -> None:
        self.z_cut = float(np.clip(self.z_cut + step, self.z.min(), self.z.max()))

    def reset_cut(self) -> None:
        self.z_cut = float(self.z.max())
