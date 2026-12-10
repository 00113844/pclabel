"""Take the documentation screenshots in a hidden window (never shown on screen).

    python tools/screenshots.py DATA_FOLDER DATE POT --labels-dir COPY_OF_LABELS --species Wheat \
        --out docs/img [--prelabel module:factory --model FILE --proposer module:callable] \
        [--only polygon,wand]

Work on a copy of the label folder: the window saves when it moves between pots.
"""
from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("path", type=Path)
    ap.add_argument("date")
    ap.add_argument("pot")
    ap.add_argument("--labels-dir", type=Path, required=True)
    ap.add_argument("--species")
    ap.add_argument("--prelabel")
    ap.add_argument("--model")
    ap.add_argument("--proposer")
    ap.add_argument("--out", type=Path, default=Path("docs/img"))
    ap.add_argument("--only", help="comma-separated shots to take (default: all)")
    a = ap.parse_args()

    from pclabel.gui import qt_app
    qapp = qt_app()
    from qtpy.QtCore import Qt
    from pclabel.gui.window import Config, MainWindow
    from pclabel.prelabel import Prelabeler
    pre = Prelabeler(a.prelabel, a.model) if a.prelabel else None
    win = MainWindow(Config(labels_dir=a.labels_dir, species=a.species, prelabeler=pre, proposer=a.proposer,
                            background_prelabel=False, window_size=(1440, 900)))
    win.setAttribute(Qt.WA_DontShowOnScreen, True)
    win.show()
    qapp.processEvents()
    win.open_path(a.path, a.date, a.pot)
    win.wait_ready()
    a.out.mkdir(parents=True, exist_ok=True)
    app, view = win.app, win.view

    only = set(a.only.split(",")) if a.only else None

    def shot(name):
        if only is not None and name not in only:
            return
        win.refresh()
        qapp.processEvents()
        win.grab_window(a.out / f"{name}.png")
        print("wrote", a.out / f"{name}.png")

    import numpy as np
    w, h = view.size()
    iren = view.iren

    def tap(px, py, shift=0):
        iren.SetEventInformation(int(px), int(py), 0, shift)
        iren.InvokeEvent("LeftButtonPressEvent")
        iren.InvokeEvent("LeftButtonReleaseEvent")

    def stem_spot():
        """A visible stem voxel whose label-wand region is large (a whole stem), in display pixels."""
        from pclabel.label_io import SEMANTIC
        cls = app.voxel_values("class")
        best = None
        for fy in np.linspace(0.25, 0.75, 13):
            for fx in np.linspace(0.3, 0.7, 13):
                v = app.pick_voxel(fx * w, fy * h)
                if v is not None and cls[v] == SEMANTIC["stem"]:
                    n = len(app.wand_region(v))
                    if best is None or n > best[0]:
                        best = (n, fx * w, fy * h)
        return best

    shot("window")
    if only is None or "polygon" in only:
        win.refresh()
        win.trigger("polygon")                 # a polygon being drawn, its last edge following the mouse
        for fx, fy in ((0.42, 0.40), (0.56, 0.38), (0.62, 0.55), (0.52, 0.68), (0.40, 0.60)):
            tap(fx * w, fy * h)
        iren.SetEventInformation(int(0.43 * w), int(0.50 * h))
        iren.InvokeEvent("MouseMoveEvent")
        shot("polygon")
        win.trigger("clear")
    if only is None or "wand" in only:
        win.refresh()
        win.trigger("wand")                    # label mode: one click takes a connected stem
        spot = stem_spot()
        if spot is not None:
            tap(spot[1], spot[2])
        shot("wand")
        win.trigger("clear")
    if only is not None and only <= {"window", "polygon", "wand"}:
        win.close()
        return
    app.select_rect(w * 0.42, h * 0.45, w * 0.58, h * 0.62)
    win.trigger("select")
    shot("selection")
    win.trigger("clear")
    view.disarm()
    win.trigger("plant_mode")
    shot("plant_number_mode")
    win.trigger("clear")
    if app.proposer is not None and not (app.s.plant_id > 0).any():
        win.trigger("propose")       # proposed numbers (faded) on a copy of the labels
    app.set_colour("plant")
    shot("plant")
    app.set_colour("rgb")
    shot("rgb")
    app.set_colour("checked")
    shot("checked")
    app.set_colour("class")
    win.trigger("count_ear")
    shot("counting")
    win.trigger("clear")
    win.progress_dock.raise_()
    win.refresh_progress()
    for _ in range(5):
        qapp.processEvents()
    shot("progress")
    win.keys_dock.raise_()
    app.s.undo()                     # nothing was edited; keep the copy as it was
    win.close()


if __name__ == "__main__":
    main()
