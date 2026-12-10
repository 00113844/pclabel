"""Exercise the real window path without a person: rectangles and polygons through VTK's event path
(with and without occlusion), magic-wand clicks, edits, toolbar actions, colour views, number proposals, follow / learn / accept,
counting clicks, save and next pot.

Ported from the self-test of the first (PyVista-only) version of the tool; the assertions are the
same, the buttons are now toolbar actions.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from pclabel.app import CLIP_STEP_MM
from pclabel.label_io import SEMANTIC, load_labels


def run_selftest(win, shots: str | Path | None = None, next_pot: bool = True) -> dict:
    """Run on a window with a pot open. Returns numbers for the report; raises AssertionError."""
    from qtpy.QtWidgets import QApplication
    qapp = QApplication.instance()
    app, view = win.app, win.view
    assert app is not None, "no pot open"
    shots = Path(shots) if shots else None
    if shots:
        shots.mkdir(parents=True, exist_ok=True)

    def shot(name: str) -> None:
        if shots:
            win.refresh()
            qapp.processEvents()
            win.grab_window(shots / f"{name}.png")

    win.refresh()
    qapp.processEvents()
    w, h = view.size()
    iren = view.iren
    # A real mouse drag through VTK's event path (this is what crashed before): r, press, move,
    # release, then a click that switches back to rotating. Repeated to catch use-after-free.
    for _ in range(3):
        win.trigger("select")
        assert iren.GetInteractorStyle() is view.rubber_style
        iren.SetEventInformation(int(w * 0.4), int(h * 0.4))
        iren.InvokeEvent("LeftButtonPressEvent")
        iren.SetEventInformation(int(w * 0.6), int(h * 0.6))
        iren.InvokeEvent("MouseMoveEvent")
        iren.InvokeEvent("LeftButtonReleaseEvent")
        n_drag = int(app.selected.sum())
        assert n_drag > 0, "mouse drag selected nothing"
        iren.SetEventInformation(int(w * 0.5), int(h * 0.5))
        iren.InvokeEvent("LeftButtonPressEvent")
        iren.InvokeEvent("LeftButtonReleaseEvent")
        assert iren.GetInteractorStyle() is view.rotate_style
        app.clear()

    def drag(fx0, fy0, fx1, fy1):
        iren.SetEventInformation(int(w * fx0), int(h * fy0))
        iren.InvokeEvent("LeftButtonPressEvent")
        iren.SetEventInformation(int(w * fx1), int(h * fy1))
        iren.InvokeEvent("MouseMoveEvent")
        iren.InvokeEvent("LeftButtonReleaseEvent")

    # polygon (lasso): corners by clicks, a drag that must not rotate, Backspace, Enter; then a
    # double-click closes a remove polygon and the next click goes back to rotating
    def tap(fx, fy, repeat=0, shift=0):
        iren.SetEventInformation(int(w * fx), int(h * fy), 0, shift, "\0", repeat)
        iren.InvokeEvent("LeftButtonPressEvent")
        iren.InvokeEvent("LeftButtonReleaseEvent")

    for _ in range(2):
        win.trigger("polygon")
        assert iren.GetInteractorStyle() is view.lasso_style
        cam = np.array(view.plotter.camera.position)
        drag(0.35, 0.35, 0.5, 0.25)
        assert np.allclose(cam, view.plotter.camera.position), "a drag rotated the view while drawing a polygon"
        for fx, fy in ((0.65, 0.35), (0.65, 0.65), (0.5, 0.5), (0.35, 0.65)):
            tap(fx, fy)
        win.trigger("polygon_undo")
        assert len(view.poly) == 4, view.poly
        win.trigger("polygon_close")
        assert iren.GetInteractorStyle() is view.rotate_style
    n_poly = int(app.selected.sum())
    assert n_poly > 0, "polygon selected nothing"
    win.trigger("polygon_remove")
    for fx, fy in ((0.3, 0.3), (0.7, 0.3), (0.7, 0.7), (0.3, 0.7)):
        tap(fx, fy)
    tap(0.3, 0.7, repeat=1)
    assert int(app.selected.sum()) < n_poly, "double-click did not close the remove polygon"
    tap(0.5, 0.5)
    assert iren.GetInteractorStyle() is view.rotate_style
    app.clear()
    # magic wand: a click grows a region, a shift-click removes it
    win.trigger("wand")
    spot = next(((fx, fy) for fy in np.linspace(0.3, 0.7, 9) for fx in np.linspace(0.3, 0.7, 9)
                 if app.pick_voxel(fx * w, fy * h) is not None), None)
    assert spot is not None, "no plant found to click on"
    n_wand = {}
    for mode in ("label", "shape"):
        app.wand_mode = mode
        tap(*spot)
        n_wand[mode] = int(app.selected.sum())
        assert n_wand[mode] > 0, f"wand ({mode}) selected nothing"
        tap(*spot, shift=1)
        assert int(app.selected.sum()) == 0, "shift-click did not remove the wand region"
    wand_ms = round(app.wand_ms, 1)
    win.trigger("wand")
    app.wand_mode = "label"

    win.trigger("select")
    drag(0.3, 0.3, 0.7, 0.7)
    n_big = int(app.selected.sum())
    win.trigger("deselect")                          # 'd' / Deselect area
    drag(0.45, 0.45, 0.55, 0.55)
    n_after = int(app.selected.sum())
    assert 0 < n_after < n_big, (n_after, n_big)
    shot("selection")
    win.trigger("clear")                             # the toolbar's Clear and Deselect actions
    win.trigger("deselect")
    assert int(app.selected.sum()) == 0, "Clear selection did not clear"
    assert view.rect_remove                          # Deselect armed a deselect rectangle
    iren.SetEventInformation(int(w * 0.5), int(h * 0.5))
    iren.InvokeEvent("LeftButtonPressEvent")         # a click on the cloud: rectangle mode stays armed
    iren.InvokeEvent("LeftButtonReleaseEvent")
    assert iren.GetInteractorStyle() is view.rubber_style
    view._restore_pending = True
    view.restore_rotate()
    win.refresh()
    n_deselect = n_big - n_after
    app.visible_only = False
    n_through = app.select_rect(w * 0.4, h * 0.4, w * 0.6, h * 0.6)
    app.clear()
    app.visible_only = True
    n_visible = app.select_rect(w * 0.4, h * 0.4, w * 0.6, h * 0.6)
    assert 0 < n_visible <= n_through, (n_visible, n_through)
    win.trigger("digit_2")                           # -> stem, through the key's action
    app.select_rect(w * 0.4, h * 0.4, w * 0.6, h * 0.6)
    win.trigger("plant_mode")
    assert "plant number" in win.keys_panel.mode.text(), win.keys_panel.mode.text()
    win.trigger("digit_3")                           # -> plant 3
    win.trigger("undo")
    app.select_rect(w * 0.45, h * 0.45, w * 0.55, h * 0.55)
    app.digit(8)                                     # -> neighbour pot
    n_neighbour = int(np.sum(app.s.semantic == SEMANTIC["neighbour"]))
    assert n_neighbour > 0
    if app.voxel_rgb is not None:
        win.trigger("rgb")
        assert app.colour_mode == "rgb" and app.colours().shape == (app.vox.n, 3)
        shot("rgb")
        win.trigger("rgb")
        assert app.colour_mode == "class"
    modes = app.colour_modes()
    for _ in range(len(modes) - 1):                  # class -> plant -> culm -> checked -> rgb -> ndvi
        win.trigger("colour")
    assert app.colour_mode == modes[-1], app.colour_mode
    shot(app.colour_mode)
    win.trigger("colour")                            # back to class view
    assert app.colour_mode == "class"
    n_shown = int(app.shown().sum())
    win.trigger("hide_done")
    assert int(app.shown().sum()) < n_shown, "hide done hid nothing"
    assert not (app.shown() & (app.voxel_values("checked") == 1)).any()
    win.trigger("hide_done")
    app.select_rect(w * 0.3, h * 0.3, w * 0.7, h * 0.7)
    win.trigger("next_number")                       # -> plant (max + 1)
    first_plant = int(app.s.plant_id.max())
    app.colour_mode = "plant"
    app.toggle_done()
    assert not (app.shown() & (app.voxel_values("plant") > 0)).any()
    app.toggle_done()
    app.colour_mode = "culm"
    app.select_rect(w * 0.3, h * 0.3, w * 0.7, h * 0.7)
    app.next_number()                                # -> culm 1 of that plant
    assert app.s.culm_id[app.s.plant_id == first_plant].max() == 1, "next culm number failed"
    app.colour_mode = "class"
    n_shown = int(app.shown().sum())
    win.trigger("hide_neighbour")
    assert not (app.shown() & (app.voxel_values("class") == SEMANTIC["neighbour"])).any()
    assert int(app.shown().sum()) < n_shown, "hide neighbour hid nothing"
    win.trigger("hide_neighbour")
    n_prop = n_plants_prop = 0
    if app.proposer is not None:
        typed = app.s.plant_id.copy()
        win.trigger("propose")
        assert app.colour_mode == "plant"
        assert np.array_equal(app.s.plant_id[app.s.instance_checked == 1], typed[app.s.instance_checked == 1]), \
            "proposal overwrote typed numbers"
        n_prop = int(((app.s.plant_id > 0) & (app.s.instance_checked == 0)).sum())
        assert n_prop > 0, "no numbers proposed"
        n_plants_prop = len(np.unique(app.s.plant_id[app.s.plant_id > 0]))
        assert n_plants_prop > 1, "all proposals merged into one plant"
        shot("plant")
        app.select_all_shown()
        app.confirm()                                # in plant view: confirms numbers
        assert int(((app.s.plant_id > 0) & (app.s.instance_checked == 0)).sum()) == 0
        app.undo()
        app.colour_mode = "class"
    # human in the loop: correct a few voxels, follow the correction, learn, accept the rest
    app.selected[:] = False
    app.selected[np.flatnonzero(app.voxel_values("class") == SEMANTIC["leaf"])[:30]] = True
    app.digit(2)
    win.trigger("follow")
    n_follow = int(app.selected.sum())
    app.clear()
    win.trigger("learn")
    n_learn = int(app.selected.sum())
    app.clear()
    win.trigger("accept_remaining")
    assert app.s.reviewed_fraction() > 0.99, "M left shown voxels unchecked"
    for _ in range(3):
        app.undo()
    # counting: real clicks through VTK; a drag must not count; a second click removes the marker
    win.refresh()
    spot = next(((fx * w, fy * h) for fy in np.linspace(0.3, 0.7, 9) for fx in np.linspace(0.3, 0.7, 9)
                 if app.pick_voxel(fx * w, fy * h) is not None), None)
    assert spot is not None, "no plant found to click on"

    def click(px, py, to=None):
        iren.SetEventInformation(int(px), int(py))
        iren.InvokeEvent("LeftButtonPressEvent")
        if to is not None:
            iren.SetEventInformation(int(to[0]), int(to[1]))
            iren.InvokeEvent("MouseMoveEvent")
        iren.InvokeEvent("LeftButtonReleaseEvent")

    win.trigger("count_ear")
    assert "counting ears" in win.keys_panel.mode.text()
    click(*spot)
    assert app.counts.n("ear") == 1, ("click did not place an ear marker", app.message)
    cam_before = np.array(view.plotter.camera.position)
    click(*spot, to=(spot[0] + 60, spot[1]))         # a drag rotates, it does not count
    assert app.counts.n("ear") == 1
    assert not np.allclose(cam_before, view.plotter.camera.position), "dragging no longer rotates the view"
    view.plotter.view_xz()
    win.refresh()
    click(*spot)
    assert app.counts.n("ear") == 0, ("second click did not remove the marker", app.message, app.counts.markers, view.size(), (w, h), spot, view.plotter.camera_position)
    click(*spot)
    win.trigger("counts_done")
    assert app.counts.done["ear"] and app.count_path.exists()
    shot("counts")
    win.trigger("count_culm")
    assert app.marking == "culm"
    win.trigger("clear")                             # Esc stops counting
    assert app.marking is None
    win.trigger("hide_leaves")
    win.trigger("cut_down")
    assert app.z_cut < app.z.max() - CLIP_STEP_MM / 2
    win.trigger("hide_leaves")
    win.trigger("cut_reset")
    win.trigger("save")
    lab = load_labels(app.label_path, app.xyz)
    stem_pts = int(np.sum(lab["semantic"] == SEMANTIC["stem"]))
    shot("window")
    result = dict(n_drag=n_drag, n_through=n_through, n_visible=n_visible, n_deselect=n_deselect,
                  stem_points=stem_pts, plant_ids=np.unique(lab["plant_id"]).tolist(),
                  checked=round(100 * app.s.reviewed_fraction(), 1), voxels=app.vox.n, n_neighbour=n_neighbour,
                  n_prop=n_prop, n_plants_prop=n_plants_prop, n_follow=n_follow, n_learn=n_learn,
                  n_poly=n_poly, n_wand=n_wand, wand_ms=wand_ms)
    if next_pot:
        first = win.item
        nxt = win.project.neighbour(first, 1, win.browser.species_filter())
        if nxt is not None:
            win.trigger("next_pot")
            win.wait_ready()
            assert win.item is not None and win.item.scan_id == nxt.scan_id, "next pot did not open"
            assert win.app is not app
            win.trigger("prev_pot")
            win.wait_ready()
            assert win.item.scan_id == first.scan_id, "previous pot did not reopen the first pot"
            assert int(np.sum(win.app.s.semantic == SEMANTIC["stem"])) == stem_pts, "labels not kept"
            result["next_pot"] = nxt.scan_id
    return result


def report(r: dict) -> str:
    return (f"selftest ok: rectangle selected {r['n_through']} voxels through the cloud, {r['n_visible']} visible "
            f"only; {r['stem_points']} stem points after edit; plant ids {r['plant_ids']}; checked {r['checked']}%; "
            f"{r['voxels']} voxels; neighbour points {r['n_neighbour']}; proposed numbers for {r['n_prop']} points "
            f"in {r['n_plants_prop']} plants; follow selected {r['n_follow']}; learn changed {r['n_learn']}; "
            f"mouse drag selected {r['n_drag']} voxels (3 drags); deselect removed {r['n_deselect']}; "
            f"polygon selected {r['n_poly']}; wand selected {r['n_wand']} (last in {r['wand_ms']} ms)"
            + (f"; next pot {r['next_pot']} opened and back" if r.get("next_pot") else ""))
