"""Window smoke tests. The first runs with QT_QPA_PLATFORM=offscreen (set in conftest): open, select a
rectangle through VTK's event path, set a class with its key action, save, next pot. The second runs
the full self-test in a separate process with the platform's real Qt OpenGL view, never shown."""
import json
import os
import subprocess
import sys

import numpy as np
import pytest

pytest.importorskip("pyvistaqt")


@pytest.fixture
def window(demo):
    from pclabel.gui import qt_app
    from pclabel.gui.window import Config, MainWindow
    from pclabel.prelabel import Prelabeler
    qt_app()
    win = MainWindow(Config(labels_dir=demo / "labels", prelabeler=Prelabeler("pclabel.demo:rule_prelabeler"),
                            proposer="pclabel.demo:propose_by_position", window_size=(1200, 800)))
    win.show()
    yield win
    win.close()


def test_open_select_class_save_next(window, demo):
    from pclabel.label_io import SEMANTIC, load_labels
    win = window
    assert win.offscreen                                           # no OpenGL in Qt here: image viewer
    win.open_path(demo / "scans")
    win.wait_ready(timeout=180)
    first = win.item
    assert first is not None and first.pot == "pot01.ply"
    app, view = win.app, win.view
    w, h = view.size()
    win.trigger("select")                                          # r
    assert view.iren.GetInteractorStyle() is view.rubber_style
    assert "drag a rectangle" in win.keys_panel.mode.text()
    iren = view.iren
    iren.SetEventInformation(int(w * 0.35), int(h * 0.35))
    iren.InvokeEvent("LeftButtonPressEvent")
    iren.SetEventInformation(int(w * 0.65), int(h * 0.65))
    iren.InvokeEvent("MouseMoveEvent")
    iren.InvokeEvent("LeftButtonReleaseEvent")
    n_sel = int(app.selected.sum())
    assert n_sel > 0
    chosen = app.vox.points_of(np.flatnonzero(app.selected))
    win.trigger("digit_3")                                         # 3 = ear
    assert (app.s.semantic[chosen] == SEMANTIC["ear"]).all() and app.selected.sum() == 0
    assert win.st_selected.text() == "selected 0" and "checked" in win.st_checked.text()
    iren.SetEventInformation(int(w * 0.5), int(h * 0.5))           # a click goes back to rotating
    iren.InvokeEvent("LeftButtonPressEvent")
    iren.InvokeEvent("LeftButtonReleaseEvent")
    assert iren.GetInteractorStyle() is view.rotate_style
    win.trigger("save")                                            # s
    lab = load_labels(app.label_path, app.xyz)
    assert (lab["semantic"][chosen] == SEMANTIC["ear"]).all()
    log = [json.loads(x) for x in app.s.log_path.read_text().splitlines()]
    assert log[1]["event"] == "prelabel" and log[1]["plugin"] == "pclabel.demo:rule_prelabeler"
    win.trigger("next_pot")                                        # PgDn: save, open the next pot here
    win.wait_ready(timeout=180)
    assert win.item.pot == "pot02.ply" and win.app is not app
    assert (demo / "labels" / "pot02.npz").exists() is False      # opened, not saved yet
    win.trigger("next_pot")                                        # the last pot: stays, says so
    assert win.item.pot == "pot02.ply" and "last pot" in win.app.message
    rows = {r["date"]: r for r in __import__("pclabel.progress", fromlist=["summary"]).summary(win.project)}
    assert rows[""]["pots"] == 2 and rows[""]["started"] == 2 and rows[""]["edits"] >= 1
    win.refresh_progress()
    assert win.progress.table.rowCount() == 1


def test_polygon_and_wand_through_vtk_events(window, demo):
    """q, clicks, a drag (must not rotate), Backspace, Enter; a double-click; w, a click, a shift-click."""
    from pclabel.core import project
    win = window
    win.open_path(demo / "scans")
    win.wait_ready(timeout=180)
    app, view = win.app, win.view
    iren = view.iren
    w, h = view.size()

    def click(fx, fy, shift=0, repeat=0, to=None):
        iren.SetEventInformation(int(w * fx), int(h * fy), 0, shift, "\0", repeat)
        iren.InvokeEvent("LeftButtonPressEvent")
        if to is not None:
            iren.SetEventInformation(int(w * to[0]), int(h * to[1]), 0, shift)
            iren.InvokeEvent("MouseMoveEvent")
        iren.InvokeEvent("LeftButtonReleaseEvent")

    assert not win.actions["polygon_close"].isEnabled()           # Enter is free when not drawing
    win.trigger("polygon")                                         # q
    assert iren.GetInteractorStyle() is view.lasso_style and view.poly_drawing
    assert win.actions["polygon_close"].isEnabled() and "polygon" in win.keys_panel.mode.text()
    cam = np.array(view.plotter.camera.position)
    click(0.3, 0.3, to=(0.5, 0.2))                                 # a drag adds a corner, never rotates
    assert np.allclose(cam, view.plotter.camera.position)
    for fx, fy in ((0.7, 0.3), (0.7, 0.7), (0.5, 0.9), (0.3, 0.7)):
        click(fx, fy)
    assert len(view.poly) == 5 and "5 so far" in win.keys_panel.mode.text()
    assert view._poly_actor is not None and view._poly_actor.GetVisibility()
    win.trigger("polygon_undo")                                    # Backspace
    assert len(view.poly) == 4
    win.trigger("polygon_close")                                   # Enter
    n_poly = int(app.selected.sum())
    assert n_poly > 0 and iren.GetInteractorStyle() is view.rotate_style
    assert not view._poly_actor.GetVisibility() and not win.actions["polygon_close"].isEnabled()
    xy, _ = project(app.vox.centres, view.camera_matrix(), w, h)
    sel = np.flatnonzero(app.selected)
    assert (xy[sel, 0] >= 0.3 * w - 1).all() and (xy[sel, 0] <= 0.7 * w + 1).all()
    # Q: a remove polygon closed by a double-click, then the next click goes back to rotating
    win.trigger("polygon_remove")
    for fx, fy in ((0.25, 0.25), (0.75, 0.25), (0.75, 0.75)):
        click(fx, fy)
    click(0.25, 0.75)
    click(0.25, 0.75, repeat=1)                                    # the double-click's second press
    assert int(app.selected.sum()) < n_poly
    click(0.5, 0.5)
    assert iren.GetInteractorStyle() is view.rotate_style
    win.trigger("polygon")                                         # Esc cancels, keeps the selection
    click(0.2, 0.2)
    kept = int(app.selected.sum())
    win.trigger("clear")
    assert not view.poly_drawing and int(app.selected.sum()) == kept
    assert iren.GetInteractorStyle() is view.rotate_style
    win.trigger("clear")
    # magic wand: a click grows a region, a shift-click removes it, - / = re-grow it
    win.trigger("wand")                                            # w
    assert app.wand and "magic wand" in win.keys_panel.mode.text()
    spot = next(((fx, fy) for fy in np.linspace(0.3, 0.7, 9) for fx in np.linspace(0.3, 0.7, 9)
                 if app.pick_voxel(fx * w, fy * h) is not None), None)
    assert spot is not None
    click(*spot)
    n_wand = int(app.selected.sum())
    assert n_wand > 0 and app.wand_ms is not None
    win.trigger("wand_mode")                                       # W: label -> shape
    assert app.wand_mode == "shape" and "shape" in win.st_message.text()
    win.trigger("wand_more")                                       # =
    assert app.wand_tol["shape"] > 0.3 and int(app.selected.sum()) > 0
    click(*spot, shift=1)                                          # shift-click removes
    assert int(app.selected.sum()) == 0
    win.trigger("wand")                                            # w again: off
    assert not app.wand
    events = [json.loads(x) for x in app.s.log_path.read_text().splitlines()]
    tools = [(e["tool"], e["mode"]) for e in events if e["event"] == "select"]
    assert ("polygon", "add") in tools and ("polygon", "remove") in tools
    assert ("wand", "add") in tools and ("wand", "remove") in tools


def test_browser_status_and_drop_target(window, demo):
    from pclabel.project import IN_PROGRESS, NEW
    win = window
    win.open_path(demo / "scans" / "pot02.ply")                    # a single file: its folder is the project
    win.wait_ready(timeout=180)
    assert win.item.pot == "pot02.ply"
    win.app.save()
    win.browser.refresh_status()
    statuses = {win.browser.list.item(k).text().split()[0]: win.project.status(win.browser.list.item(k).data(256))[0]
                for k in range(win.browser.list.count())}
    assert statuses == {"pot01.ply": NEW, "pot02.ply": IN_PROGRESS}
    assert win.acceptDrops() and not win.viewer.acceptDrops()


def test_keys_have_unique_shortcuts():
    from pclabel.gui.keys import KEYS
    seen = {}
    for k in KEYS:
        for s in k.shortcuts:
            assert s not in seen, (s, k.action, seen.get(s))
            seen[s] = k.action


@pytest.mark.skipif(sys.platform != "win32" and not os.environ.get("DISPLAY"), reason="needs a display")
def test_native_window_selftest(tmp_path):
    """The ported self-test against the real Qt OpenGL view, in a hidden window."""
    env = {k: v for k, v in os.environ.items() if k != "QT_QPA_PLATFORM"}
    r = subprocess.run([sys.executable, "-m", "pclabel", "--selftest", "--labels-dir", str(tmp_path / "labels")],
                       env=env, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    assert "selftest ok" in r.stdout and "next pot" in r.stdout
