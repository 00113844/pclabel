"""The main window: 3D view in the middle, scan browser left, keys and progress right."""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from qtpy.QtCore import QSize, Qt, QTimer
from qtpy.QtGui import QAction, QColor, QIcon, QImage, QKeySequence, QPixmap
from qtpy.QtWidgets import (QApplication, QDockWidget, QFileDialog, QLabel, QMainWindow, QMessageBox,
                            QSizePolicy, QToolBar, QWidget)

from pclabel import __version__, readers
from pclabel.app import CLIP_STEP_MM, COLOUR_MODES, WAND_STEP, LabelApp, open_session
from pclabel.core import COUNT_KINDS, summarise_log
from pclabel.gui.keys import KEYS, by_action
from pclabel.gui.panels import KeysPanel, ProgressPanel, ScanBrowser
from pclabel.gui.view import VtkView
from pclabel.numbering import load_proposer
from pclabel.prelabel import UNKNOWN, Jobs, Prelabeler
from pclabel.progress import summary
from pclabel.project import Project


@dataclass
class Config:
    labels_dir: Path | None = None          # default: <project>/labels
    voxel_mm: float = 3.0                   # 0 = label single points
    point_size: float = 4.0
    n_plants: int | None = None             # plants per pot, if known (number proposals)
    species: str | None = None              # initial species filter of the browser
    prelabeler: Prelabeler | None = None    # None: new scans start as "unknown"
    proposer: str | None = None             # "module:callable" for the u key, or None
    offscreen: bool | None = None           # None: off-screen viewer only where Qt has no OpenGL
    window_size: tuple[int, int] = (1500, 950)
    background_prelabel: bool = True        # pre-label the next pot while you work


TOOLBAR = ("select", "deselect", "polygon", "wand", "clear", None, "accept_remaining", "learn", "follow", None, "propose",
           "next_number", None, "hide_done", "hide_neighbour", None, "counts_done", "save", None,
           "prev_pot", "next_pot")
TOOL_TEXT = {"select": "Select", "deselect": "Deselect", "polygon": "Polygon", "wand": "Wand", "clear": "Clear", "accept_remaining": "Accept rest",
             "learn": "Learn", "follow": "Follow", "propose": "Propose numbers", "next_number": "Next number",
             "hide_done": "Hide done", "hide_neighbour": "Hide neighbour", "counts_done": "Counts done",
             "save": "Save", "prev_pot": "\u25c0 Pot", "next_pot": "Pot \u25b6"}
TOOL_COLOUR = {"accept_remaining": "darkgreen", "learn": "darkorange", "counts_done": "black",
               "hide_neighbour": "darkcyan", "propose": "hotpink", "next_pot": "royalblue", "prev_pot": "royalblue",
               "next_number": "mediumpurple", "hide_done": "seagreen", "save": "gold", "clear": "tomato",
               "deselect": "orange", "select": "magenta", "follow": "sienna", "polygon": "orchid",
               "wand": "slateblue"}


def colour_icon(colour: str, size: int = 12) -> QIcon:
    pix = QPixmap(size, size)
    pix.fill(QColor(colour))
    return QIcon(pix)


class OffscreenViewer(QLabel):
    """Shows an off-screen VTK render as an image; mouse input goes to the VTK interactor.

    Used where Qt has no OpenGL (``QT_QPA_PLATFORM=offscreen``: tests, screenshots, some remote
    sessions). Interaction is the same VTK code path as the embedded view.
    """

    def __init__(self, parent=None, size=(1000, 800)):
        super().__init__(parent)
        import pyvista as pv
        self.plotter = pv.Plotter(off_screen=True, window_size=list(size))
        self.plotter.show(auto_close=False, interactive=False)
        self.setMinimumSize(200, 200)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        self._render = self.plotter.render
        self.plotter.render = self.render_image          # every render also updates the image

    def render_image(self) -> None:
        self._render()
        img = np.ascontiguousarray(self.plotter.screenshot(None, return_img=True))
        h, w, _ = img.shape
        self.setPixmap(QPixmap.fromImage(QImage(img.data, w, h, 3 * w, QImage.Format_RGB888).copy()))

    def resizeEvent(self, ev):                          # noqa: N802 (Qt name)
        super().resizeEvent(ev)
        w, h = max(ev.size().width(), 50), max(ev.size().height(), 50)
        self.plotter.window_size = [w, h]
        self.render_image()

    def _forward(self, ev, event: str, repeat: int = 0) -> None:
        iren = self.plotter.iren.interactor
        h = self.plotter.render_window.GetSize()[1]
        pos = ev.position() if hasattr(ev, "position") else ev.pos()
        mods = ev.modifiers()
        iren.SetEventInformation(int(pos.x()), int(h - 1 - pos.y()), int(bool(mods & Qt.ControlModifier)),
                                 int(bool(mods & Qt.ShiftModifier)), "\0", repeat)
        iren.InvokeEvent(event)
        self.render_image()

    def mousePressEvent(self, ev):                      # noqa: N802
        name = {Qt.LeftButton: "LeftButtonPressEvent", Qt.RightButton: "RightButtonPressEvent",
                Qt.MiddleButton: "MiddleButtonPressEvent"}.get(ev.button())
        if name:
            self._forward(ev, name)

    def mouseReleaseEvent(self, ev):                    # noqa: N802
        name = {Qt.LeftButton: "LeftButtonReleaseEvent", Qt.RightButton: "RightButtonReleaseEvent",
                Qt.MiddleButton: "MiddleButtonReleaseEvent"}.get(ev.button())
        if name:
            self._forward(ev, name)

    def mouseDoubleClickEvent(self, ev):                # noqa: N802
        """A double-click is a press with repeat count 1, as pyvistaqt's QtInteractor sends it."""
        if ev.button() == Qt.LeftButton:
            self._forward(ev, "LeftButtonPressEvent", repeat=1)

    def mouseMoveEvent(self, ev):                       # noqa: N802
        self._forward(ev, "MouseMoveEvent")

    def wheelEvent(self, ev):                           # noqa: N802
        up = ev.angleDelta().y() > 0
        self._forward(ev, "MouseWheelForwardEvent" if up else "MouseWheelBackwardEvent")


def qt_has_opengl() -> bool:
    app = QApplication.instance()
    return app is not None and app.platformName() not in ("offscreen", "minimal")


class MainWindow(QMainWindow):
    def __init__(self, config: Config | None = None):
        super().__init__()
        self.config = config or Config()
        self.project: Project | None = None
        self.item = None
        self.app: LabelApp | None = None
        self.loading = None                  # item being opened (waiting for pre-labels)
        self.jobs = Jobs(self.config.prelabeler)
        self.proposer = load_proposer(self.config.proposer)
        self.setWindowTitle(f"pclabel {__version__}")
        self.resize(*self.config.window_size)
        self.setAcceptDrops(True)
        offscreen = self.config.offscreen if self.config.offscreen is not None else not qt_has_opengl()
        if offscreen:
            self.viewer = OffscreenViewer(self, size=(self.config.window_size[0] - 560,
                                                      self.config.window_size[1] - 120))
            plotter = self.viewer.plotter
        else:
            from pyvistaqt import QtInteractor
            self.viewer = plotter = QtInteractor(self, auto_update=False)
        self.viewer.setAcceptDrops(False)                # drops go to the window, not to PyVista
        self.offscreen = offscreen
        plotter.set_background("white")
        self.view = VtkView(plotter, on_rectangle=self._on_rectangle, on_click=self._on_click,
                            on_polygon=self._on_polygon)
        self.view.counting = lambda: bool(self.app and (self.app.marking or self.app.wand))
        self.view.on_poly_change = lambda: self.refresh(draw=False)
        self.view.bind()
        self.setCentralWidget(self.viewer)
        self._build_actions()
        self._build_docks()
        self._build_toolbar_menus()
        self._build_status()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._poll)
        self.timer.start(200)
        self.refresh()

    # -- construction ---------------------------------------------------------------------------
    def _build_actions(self) -> None:
        handlers = self.action_handlers()
        self.actions: dict[str, QAction] = {}
        for k in KEYS:
            text = k.text or k.action
            act = QAction(text, self)
            if k.shortcuts:
                seqs = list(k.shortcuts)
                if k.action.startswith("digit_"):        # keypad digits too
                    seqs.append(f"Num+{k.action[-1]}")
                act.setShortcuts([QKeySequence(q) for q in seqs])
            act.setShortcutContext(Qt.WindowShortcut)
            tip = f"{k.help}" + (f"  ({k.key})" if k.key else "")
            act.setToolTip(tip)
            act.setStatusTip(tip)
            if k.action in TOOL_COLOUR:
                act.setIcon(colour_icon(TOOL_COLOUR[k.action]))
            if k.action in TOOL_TEXT:
                act.setIconText(TOOL_TEXT[k.action])       # the toolbar's shorter name
            act.triggered.connect(handlers[k.action])
            self.addAction(act)
            self.actions[k.action] = act
        for name in ("polygon_close", "polygon_undo"):          # Enter and Backspace: only while drawing
            self.actions[name].setEnabled(False)
        for mode in COLOUR_MODES:
            act = QAction(f"Colour by {mode}", self)
            act.triggered.connect(lambda _=False, m=mode: self._act(lambda: self.app.set_colour(m)))
            self.actions[f"colour_{mode}"] = act

    def action_handlers(self) -> dict:
        a = lambda fn: (lambda *_: self._act(fn))                       # noqa: E731
        h = {
            "select": lambda *_: self.start_rectangle(False),
            "deselect": lambda *_: self.start_rectangle(True),
            "polygon": lambda *_: self.start_polygon(False),
            "polygon_remove": lambda *_: self.start_polygon(True),
            "polygon_close": lambda *_: self.close_polygon(),
            "polygon_undo": lambda *_: (self.view.undo_corner(), self.refresh(draw=False)),
            "wand": a(lambda: (self.view.cancel_polygon(), self.app.start_wand())),
            "wand_mode": a(lambda: self.app.cycle_wand_mode()),
            "wand_less": a(lambda: self.app.wand_tolerance(1 / WAND_STEP)),
            "wand_more": a(lambda: self.app.wand_tolerance(WAND_STEP)),
            "select_all": a(lambda: self.app.select_all_shown()),
            "clear": a(self._clear),
            "visible_only": a(lambda: self.app.toggle_visible_only()),
            "follow": a(lambda: self.app.follow_fix()),
            "confirm": a(lambda: self.app.confirm()),
            "accept_remaining": a(lambda: self.app.accept_remaining()),
            "learn": a(lambda: self.app.learn()),
            "undo": a(lambda: self.app.undo()),
            "plant_mode": a(lambda: setattr(self.app, "mode", "plant")),
            "culm_mode": a(lambda: setattr(self.app, "mode", "culm")),
            "next_number": a(lambda: self.app.next_number()),
            "propose": a(lambda: self.app.propose_numbers()),
            "count_ear": a(lambda: self.app.start_counting("ear")),
            "count_culm": a(lambda: self.app.start_counting("culm")),
            "count_plant": a(lambda: self.app.start_counting("plant")),
            "counts_done": a(lambda: self.app.counts_done()),
            "colour": a(lambda: self.app.cycle_colour()),
            "rgb": a(lambda: self.app.toggle_rgb()),
            "hide_leaves": a(lambda: self.app.toggle_leaves()),
            "hide_done": a(lambda: self.app.toggle_done()),
            "hide_neighbour": a(lambda: self.app.toggle_neighbour()),
            "cut_down": a(lambda: self.app.move_cut(-CLIP_STEP_MM)),
            "cut_up": a(lambda: self.app.move_cut(CLIP_STEP_MM)),
            "cut_reset": a(lambda: self.app.reset_cut()),
            "reset_view": lambda *_: (self.view.reset_camera(), self.view.render()),
            "save": a(self._save),
            "prev_pot": lambda *_: self.step_pot(-1),
            "next_pot": lambda *_: self.step_pot(1),
            "open_file": lambda *_: self.choose_file(),
            "open_folder": lambda *_: self.choose_folder(),
            "help": lambda *_: self.keys_dock.setVisible(not self.keys_dock.isVisible()),
        }
        for d in range(10):
            h[f"digit_{d}"] = a(lambda d=d: self.app.digit(d))
        return h

    def _build_docks(self) -> None:
        self.browser = ScanBrowser()
        self.browser.open_requested.connect(self.load_item)
        self.browser.step_requested.connect(self.step_pot)
        self.browser.species.currentIndexChanged.connect(self._species_changed)
        self.browser_dock = self._dock("Scans", self.browser, Qt.LeftDockWidgetArea)
        self.keys_panel = KeysPanel()
        self.keys_dock = self._dock("Keys and colours", self.keys_panel, Qt.RightDockWidgetArea)
        self.progress = ProgressPanel()
        self.progress.refresh_button.clicked.connect(self.refresh_progress)
        self.progress_dock = self._dock("Progress", self.progress, Qt.RightDockWidgetArea)
        self.tabifyDockWidget(self.keys_dock, self.progress_dock)
        self.keys_dock.raise_()
        self.resizeDocks([self.browser_dock, self.keys_dock], [300, 330], Qt.Horizontal)
        self.progress_dock.visibilityChanged.connect(lambda vis: vis and self.refresh_progress())

    def _dock(self, title: str, widget: QWidget, area) -> QDockWidget:
        dock = QDockWidget(title, self)
        dock.setObjectName(title)
        dock.setWidget(widget)
        dock.setFeatures(QDockWidget.DockWidgetMovable | QDockWidget.DockWidgetFloatable |
                         QDockWidget.DockWidgetClosable)
        dock.setMinimumWidth(260)
        self.addDockWidget(area, dock)
        return dock

    def _build_toolbar_menus(self) -> None:
        tb = QToolBar("Tools", self)
        tb.setObjectName("Tools")
        tb.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        tb.setIconSize(QSize(12, 12))
        for name in TOOLBAR:
            if name is None:
                tb.addSeparator()
            else:
                tb.addAction(self.actions[name])
        self.addToolBar(Qt.TopToolBarArea, tb)
        self.toolbar = tb
        bar = self.menuBar()
        groups = {}
        for k in KEYS:
            if not k.text:
                continue
            menu_name = {"File": "&File", "View": "&View"}.get(k.group, "&Edit")
            menu = groups.get(menu_name) or bar.addMenu(menu_name)
            groups[menu_name] = menu
            menu.addAction(self.actions[k.action])
        view = groups["&View"]
        view.addSeparator()
        for mode in COLOUR_MODES:
            view.addAction(self.actions[f"colour_{mode}"])
        view.addSeparator()
        for dock in (self.browser_dock, self.keys_dock, self.progress_dock):
            view.addAction(dock.toggleViewAction())
        groups["&File"].addSeparator()
        model = QAction("Pre-label model...", self)
        model.triggered.connect(self.choose_model)
        groups["&File"].addAction(model)
        quit_ = QAction("Quit", self)
        quit_.setShortcut(QKeySequence("Ctrl+Q"))
        quit_.triggered.connect(self.close)
        groups["&File"].addAction(quit_)

    def _build_status(self) -> None:
        sb = self.statusBar()
        self.st_message = QLabel()
        self.st_selected = QLabel()
        self.st_checked = QLabel()
        self.st_minutes = QLabel()
        self.st_counts = QLabel()
        # long messages must never resize the window or the 3D view (a click's pixel would move)
        self.st_message.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        sb.addWidget(self.st_message, 1)
        for w in (self.st_selected, self.st_checked, self.st_minutes, self.st_counts):
            w.setStyleSheet("padding: 0 8px")
            sb.addPermanentWidget(w)

    # -- opening ----------------------------------------------------------------------------------
    def open_path(self, path: str | Path, date: str | None = None, pot: str | int | None = None) -> None:
        """Open a project folder (optionally at a date and pot) or a single file."""
        path = Path(path)
        project, item = Project.for_path(path, self.config.labels_dir)
        self.set_project(project)
        if item is None and date is not None and pot is not None:
            item = project.find(group=path.name if path.is_dir() and path.resolve() != project.root else None,
                                date=date, pot=pot)
            if item is None:
                raise SystemExit(f"no pot {pot} on {date} in {path}")
        if item is None and project.items:
            item = project.items[0] if date is None else next(
                (it for it in project.items if it.date == date), project.items[0])
        if item is not None:
            item = project.find(scan_id=item.scan_id, path=item.path) or item
            self.load_item(item)

    def set_project(self, project: Project) -> None:
        self.project = project
        self.browser.set_project(project, self.config.species)
        self.refresh_progress()

    def choose_file(self) -> None:
        suffixes = " ".join(f"*{s}" for s in readers.supported_suffixes())
        path, _ = QFileDialog.getOpenFileName(self, "Open point cloud", str(self._start_dir()),
                                              f"Point clouds ({suffixes});;All files (*)")
        if path:
            self.open_path(path)

    def choose_folder(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Open project folder", str(self._start_dir()))
        if path:
            self.open_path(path)

    def choose_model(self) -> None:
        pre = self.config.prelabeler
        if pre is None:
            QMessageBox.information(self, "Pre-label model", "No pre-label plug-in is set. Start pclabel with "
                                    "--prelabel module:factory (see the docs).")
            return
        path, _ = QFileDialog.getOpenFileName(self, "Pre-label model", str(Path(pre.model or ".").parent),
                                              "Models (*.joblib *.pkl *.pt *.onnx);;All files (*)")
        if path:
            self.config.prelabeler = self.jobs.prelabeler = Prelabeler(pre.plugin, path)
            self.app and setattr(self.app, "message", f"new scans are pre-labelled with {Path(path).name}")
            self.refresh()

    def _start_dir(self) -> Path:
        return self.project.root if self.project else Path.cwd()

    def dragEnterEvent(self, ev):                       # noqa: N802
        if ev.mimeData().hasUrls():
            ev.acceptProposedAction()

    def dropEvent(self, ev):                            # noqa: N802
        urls = ev.mimeData().urls()
        if urls:
            self.open_path(urls[0].toLocalFile())

    def load_item(self, item) -> None:
        """Save the open pot, then open ``item`` in this window (pre-labelling it first if needed)."""
        if item is None or self.loading is not None:
            return
        if self.app is not None and self.item is not None and item.scan_id == self.item.scan_id \
                and item.path == self.item.path:
            return
        self.leave_pot()
        self.loading = item
        files = self.project.files(item)
        try:
            scan = readers.load(item)
        except Exception as exc:                         # unreadable file: say so, keep the window
            self.loading = None
            self.notify(f"could not read {item.title}: {exc}")
            return
        pre = self.config.prelabeler
        if files["labels"].exists() or pre is None or pre.cache_state(files["prelabel"], scan.n)[0]:
            self._finish_load(item, scan)
            return
        self.keys_panel.set_mode(f"pre-labelling {item.title} ...", alert=True)
        self.st_message.setText("pre-labelling with the model in a separate process (about 10 s) ...")
        self.jobs.submit(item, files["prelabel"],
                         on_done=lambda ok, msg: self._prelabel_done(item, scan, ok, msg), urgent=True)

    def _prelabel_done(self, item, scan, ok: bool, msg: str) -> None:
        if not ok:
            self.loading = None
            self.notify(f"pre-labelling {item.title} failed: {msg}")
            return
        self._finish_load(item, scan)

    def _finish_load(self, item, scan) -> None:
        files = self.project.files(item)
        pre = self.config.prelabeler
        provenance = {"plugin": None, "model": None}
        labels = None
        if not files["labels"].exists():
            if pre is None:
                labels = np.full(scan.n, UNKNOWN, np.int8)
            else:
                ok, provenance = pre.cache_state(files["prelabel"], scan.n)
                if not ok:
                    self.loading = None
                    self.notify(f"pre-labels of {item.title} are missing or do not match the scan")
                    return
                labels = np.load(files["prelabel"])
                provenance = {k: provenance.get(k) for k in ("plugin", "model", "model_sha1", "cache", "created")
                              if provenance.get(k) is not None}
        try:
            session = open_session(scan.xyz, files["labels"], scan.scan_id, lambda: labels, provenance)
        except ValueError as exc:                         # labels of another scan (SHA-1 mismatch)
            self.loading = None
            self.notify(f"cannot open the labels of {item.title}: {exc}")
            return
        self.app = LabelApp(scan.xyz, session, files["labels"], self.config.voxel_mm, self.view,
                            self.config.point_size, rgb=scan.rgb, ndvi=scan.ndvi, scan=scan,
                            n_plants=self.config.n_plants, proposer=self.proposer)
        self.item = item
        self.loading = None
        self.view.disarm()
        self.view.draw(self.app, reset_camera=True)
        self.setWindowTitle(f"pclabel {__version__} - {item.title} ({scan.scan_id})")
        self.browser.show_current(item)
        self.app.message = (f"{scan.scan_id}: {scan.n} points in {self.app.vox.n} voxels of "
                            f"{self.config.voxel_mm:g} mm")
        print(self.app.message, flush=True)
        self.refresh(draw=False)
        if self.progress_dock.isVisible():
            self.refresh_progress()
        self._prepare_next()

    def _prepare_next(self) -> None:
        """Pre-label the next pot in the background, so Next pot opens it at once."""
        pre = self.config.prelabeler
        if pre is None or not self.config.background_prelabel or self.item is None:
            return
        nxt = self.project.neighbour(self.item, 1, self.browser.species_filter())
        if nxt is None:
            return
        f = self.project.files(nxt)
        if f["labels"].exists() or f["prelabel"].exists():
            return                       # labelled, or cached (the cache is checked when the pot opens)
        self.jobs.submit(nxt, f["prelabel"])

    def leave_pot(self) -> None:
        """Save the open pot and print its time log (as the window did on close before)."""
        if self.app is None:
            return
        self.app.save()
        try:
            print(f"Saved {self.app.label_path}. Time log: {summarise_log(self.app.s.log_path)}", flush=True)
        except OSError:
            pass

    def step_pot(self, step: int) -> None:
        if self.item is None or self.project is None:
            return
        nxt = self.project.neighbour(self.item, step, self.browser.species_filter())
        if nxt is None:
            self._save()
            self.app.message = (f"saved. This was the {'last' if step > 0 else 'first'} pot on this date "
                                f"(for the species chosen).")
            self.refresh(draw=False)
            return
        self.load_item(nxt)

    def wait_ready(self, timeout: float = 300.0) -> None:
        """Process events until the pot being opened is open (tests and scripts)."""
        t0 = time.time()
        app = QApplication.instance()
        while self.loading is not None and time.time() - t0 < timeout:
            self._poll()
            app.processEvents()
            time.sleep(0.05)

    def _poll(self) -> None:
        self.jobs.poll()

    def notify(self, text: str) -> None:
        print(f"pclabel: {text}", flush=True)
        self.st_message.setText(text)
        self.keys_panel.set_mode(text, alert=True)
        if not self.offscreen and self.isVisible():
            QMessageBox.warning(self, "pclabel", text)

    # -- actions ---------------------------------------------------------------------------------
    def _act(self, fn) -> None:
        """Run an action on the open pot, then redraw (as every key did in the first version)."""
        if self.app is None:
            return
        self.view.restore_rotate()
        fn()
        self.refresh()

    def _clear(self) -> None:
        if self.view.poly_drawing:                  # Esc while drawing a polygon: cancel it only
            self.view.cancel_polygon()
            self.app.message = "polygon cancelled (the selection is kept)"
            return
        self.view.disarm()
        self.app.clear()

    def _save(self) -> None:
        self.app.save()
        self.browser.refresh_status()

    def start_rectangle(self, remove: bool = False) -> None:
        if self.app is None:
            return
        self.view.start_rectangle(remove)
        self.app.message = ("drag a rectangle over voxels to REMOVE from the selection" if remove
                            else "drag a rectangle with the left mouse button")
        self.refresh()

    def start_polygon(self, remove: bool = False) -> None:
        """q / Q: draw a polygon (q again cancels it)."""
        if self.app is None:
            return
        if self.view.poly_drawing and self.view.poly_remove == remove:
            self.view.cancel_polygon()
            self.app.message = "polygon cancelled"
        else:
            self.view.start_polygon(remove)
            self.app.message = ("click the corners of a polygon to REMOVE from the selection" if remove
                                else "click the corners of a polygon; Enter or a double-click closes it")
        self.refresh()

    def close_polygon(self) -> None:
        """Enter: close the polygon being drawn and select (outside VTK's handlers: back to rotating now)."""
        if self.app is None or not self.view.poly_drawing:
            return
        if not self.view.close_polygon():
            self.app.message = "a polygon needs at least 3 corners"
        self.view.restore_rotate()
        self.refresh()

    def _on_polygon(self, corners, remove) -> None:
        if self.app is not None:
            self.app.select_polygon(corners, remove=remove)
            self.refresh()

    def _on_rectangle(self, x0, y0, x1, y1, remove) -> None:
        if self.app is not None:
            self.app.select_rect(x0, y0, x1, y1, remove=remove)
            self.refresh()

    def _on_click(self, x, y, shift=False) -> None:
        if self.app is None:
            return
        if self.app.marking:
            self.app.count_click(x, y)
        elif self.app.wand:
            self.app.wand_click(x, y, remove=shift)
        self.refresh()

    def _species_changed(self, *_):
        if self.progress_dock.isVisible():
            self.refresh_progress()

    def trigger(self, action: str) -> None:
        """Run an action by id, as its key or button would (tests)."""
        self.actions[action].trigger()

    # -- display ----------------------------------------------------------------------------------
    def refresh(self, draw: bool = True) -> None:
        app = self.app
        if app is not None and draw:
            self.view.draw(app)
        if app is None:
            self.keys_panel.set_mode("open a scan: File > Open, or drop a file here" if self.loading is None
                                     else self.keys_panel.mode.text(), alert=self.loading is not None)
            for w in (self.st_selected, self.st_checked, self.st_minutes, self.st_counts):
                w.setText("")
            return
        drawing = self.view.poly_drawing
        for name in ("polygon_close", "polygon_undo"):      # Enter and Backspace only while drawing
            self.actions[name].setEnabled(drawing)
        if self.view.rect_armed and not self.view._restore_pending:
            mode = ("drag a rectangle to REMOVE voxels from the selection" if self.view.rect_remove
                    else "drag a rectangle to select")
        elif drawing:
            n = len(self.view.poly)
            mode = (f"polygon{' to REMOVE' if self.view.poly_remove else ''}: click the corners ({n} so far); "
                    f"Enter or double-click closes, Backspace removes the last, Esc cancels")
        else:
            mode = app.mode_text()
        self.keys_panel.set_mode(mode or f"ready - colour: {app.colour_mode}", alert=bool(mode))
        self.keys_panel.set_legend(app.colour_mode)
        self.st_message.setText(app.message)
        self.st_selected.setText(f"selected {int(app.selected.sum())}")
        share = app.checked_numbers_share()
        nums = (f" | numbers {100 * share:.0f}%" if app.colour_mode in ("plant", "culm") and share is not None
                else "")
        self.st_checked.setText(f"checked {100 * app.s.reviewed_fraction():.0f}%{nums}")
        self.st_minutes.setText(f"{app.s.active_seconds() / 60:.1f} min")
        self.st_counts.setText("  ".join(f"{k}s {app.counts.n(k)}{'*' if app.counts.done[k] else ''}"
                                         for k in COUNT_KINDS))
        self.st_counts.setToolTip("* = counted completely (Counts done)")
        hidden = [n for n, on in (("leaves", app.hide_leaves), ("done", app.hide_done),
                                  ("neighbour", app.hide_neighbour)) if on]
        cut = app.z_cut < float(app.z.max()) - 1e-9
        extra = (f" | hidden: {', '.join(hidden)}" if hidden else "") + (f" | cut {app.z_cut:.0f} mm" if cut else "") \
            + ("" if app.visible_only else " | visible-only OFF") + (f" | wand: {app.wand_text()}" if app.wand else "")
        self.st_selected.setToolTip(app.status())
        if extra:
            self.st_message.setText(f"{app.message}{extra}")

    def refresh_progress(self) -> None:
        if self.project is None:
            return
        sp = self.browser.species_filter()
        self.progress.show_rows(summary(self.project, sp), sp)

    def closeEvent(self, ev):                           # noqa: N802
        self.leave_pot()
        self.jobs.stop()
        self.timer.stop()
        try:
            self.view.plotter.close()
        except Exception:
            pass
        super().closeEvent(ev)

    def grab_window(self, path: str | Path) -> None:
        """Save a picture of the whole window (docs screenshots)."""
        QApplication.instance().processEvents()
        if self.offscreen:
            self.viewer.render_image()
        self.grab().save(str(path))


__all__ = ["MainWindow", "Config", "OffscreenViewer", "by_action"]
