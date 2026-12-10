"""Dock panels: scan browser (left), keys and legend (right), progress (tab next to the keys)."""
from __future__ import annotations

from qtpy.QtCore import Qt, QTimer, Signal
from qtpy.QtGui import QColor, QIcon, QPainter, QPixmap
from qtpy.QtWidgets import (QComboBox, QFormLayout, QGridLayout, QHBoxLayout, QHeaderView, QLabel, QListWidget,
                            QListWidgetItem, QPushButton, QScrollArea, QSizePolicy, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from pclabel.app import CHECKED_RGB, CLASS_RGB, INSTANCE_RGB, MARKER_RGB, NDVI_STOPS, UNCHECKED_RGB
from pclabel.gui.keys import GROUPS, table
from pclabel.label_io import SEMANTIC
from pclabel.project import DONE, IN_PROGRESS, NEW

ALL_SPECIES = "All species"
STATUS_COLOUR = {DONE: "#2e9d4e", IN_PROGRESS: "#e8a317", NEW: "#c8c8c8"}


def dot_icon(colour: str, size: int = 14, ring: bool = False) -> QIcon:
    pix = QPixmap(size, size)
    pix.fill(Qt.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.Antialiasing)
    p.setPen(QColor("#555555") if ring else Qt.NoPen)
    p.setBrush(QColor(colour))
    p.drawEllipse(1, 1, size - 2, size - 2)
    p.end()
    return QIcon(pix)


def swatch(colour, size: int = 14) -> QLabel:
    lab = QLabel()
    pix = QPixmap(size, size)
    pix.fill(QColor(colour) if isinstance(colour, str) else QColor(*[int(c) for c in colour]))
    lab.setPixmap(pix)
    return lab


def _no_focus(*widgets) -> None:
    for w in widgets:
        w.setFocusPolicy(Qt.ClickFocus)


# ---------------------------------------------------------------------------------------------
class ScanBrowser(QWidget):
    """Group / date / pot choosers, a species filter, and the list of pots with their status."""
    open_requested = Signal(object)          # Item
    step_requested = Signal(int)             # -1 previous, +1 next

    def __init__(self, parent=None):
        super().__init__(parent)
        self.project = None
        self.current = None
        self._busy = False
        self.group = QComboBox()
        self.date = QComboBox()
        self.pot = QComboBox()
        self.species = QComboBox()
        self.list = QListWidget()
        self.prev = QPushButton("◀ Previous")
        self.next = QPushButton("Next ▶")
        self.prev.setToolTip("save, then open the previous pot (PgUp)")
        self.next.setToolTip("save, then open the next pot (PgDn)")
        _no_focus(self.group, self.date, self.pot, self.species, self.list, self.prev, self.next)
        form = QFormLayout()
        form.addRow("Group", self.group)
        form.addRow("Date", self.date)
        form.addRow("Pot", self.pot)
        form.addRow("Species", self.species)
        nav = QHBoxLayout()
        nav.addWidget(self.prev)
        nav.addWidget(self.next)
        legend = QHBoxLayout()
        for status in (DONE, IN_PROGRESS, NEW):
            icon = QLabel()
            icon.setPixmap(dot_icon(STATUS_COLOUR[status], ring=status == NEW).pixmap(12, 12))
            legend.addWidget(icon)
            legend.addWidget(QLabel(status))
        legend.addStretch(1)
        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addLayout(nav)
        self.list_title = QLabel("Pots")
        lay.addWidget(self.list_title)
        lay.addWidget(self.list, 1)
        lay.addLayout(legend)
        self.group.currentIndexChanged.connect(self._group_changed)
        self.date.currentIndexChanged.connect(self._date_changed)
        self.species.currentIndexChanged.connect(self._fill_list)
        self.pot.activated.connect(self._pot_chosen)
        self.list.itemActivated.connect(self._list_chosen)
        self.list.itemDoubleClicked.connect(self._list_chosen)
        self.prev.clicked.connect(lambda: self.step_requested.emit(-1))
        self.next.clicked.connect(lambda: self.step_requested.emit(1))

    # -- filling ------------------------------------------------------------------------------
    def set_project(self, project, species: str | None = None) -> None:
        self.project = project
        self._busy = True
        self.group.clear()
        for g in project.groups():
            self.group.addItem(project.root.name if g == "." else g, g)
        self.species.clear()
        self.species.addItem(ALL_SPECIES)
        self.species.addItems(project.species())
        if species:
            k = self.species.findText(species, Qt.MatchFixedString)
            if k >= 0:
                self.species.setCurrentIndex(k)
        self._busy = False
        self._group_changed()

    def species_filter(self) -> str | None:
        s = self.species.currentText()
        return None if not s or s == ALL_SPECIES else s

    def _group_changed(self, *_):
        if self._busy or self.project is None:
            return
        self._busy = True
        keep = self.date.currentText()
        self.date.clear()
        dates = self.project.dates(self._group())
        self.date.addItems([d or "-" for d in dates])
        if keep in dates:
            self.date.setCurrentIndex(dates.index(keep))
        self._busy = False
        self._date_changed()

    def _date(self) -> str:
        d = self.date.currentText()
        return "" if d == "-" else d

    def _date_changed(self, *_):
        if self._busy or self.project is None:
            return
        self._busy = True
        self.pot.clear()
        for it in self.project.pots(self._group(), self._date()):
            self.pot.addItem(f"{it.pot}  {it.species}".strip(), it)
        self._busy = False
        self._fill_list()

    def queue(self):
        if self.project is None:
            return []
        return self.project.queue(self._date(), self.species_filter(), self._group())

    def _group(self) -> str:
        g = self.group.currentData()
        return g if g is not None else self.group.currentText()

    def _fill_list(self, *_):
        if self._busy or self.project is None:
            return
        self.list.clear()
        sp = self.species_filter()
        if not self._date():
            title = f"Files in {self.group.currentText()}"
        else:
            title = (f"{sp} pots on {self._date()}, all groups" if sp else
                     f"Pots of {self.group.currentText()} on {self._date()}")
        self.list_title.setText(title)
        for it in self.queue():
            status, info = self.project.status(it)
            checked = "" if info["checked"] is None else f"  {100 * info['checked']:.0f}%"
            text = (f"{it.group}  pot {it.pot}  {it.species}{checked}" if it.date else f"{it.pot}{checked}")
            row = QListWidgetItem(dot_icon(STATUS_COLOUR[status], ring=status == NEW), text)
            done = ", ".join(k for k, v in info["counts_done"].items() if v) or "none"
            row.setToolTip(f"{it.scan_id}\nstatus: {status}\nchecked: {checked.strip() or '-'}\n"
                           f"counts done: {done}")
            row.setData(Qt.UserRole, it)
            self.list.addItem(row)
            if self.current is not None and it.scan_id == self.current.scan_id:
                row.setSelected(True)
                self.list.setCurrentItem(row)

    def show_current(self, item) -> None:
        """Point the choosers at the open pot (without opening anything)."""
        self.current = item
        if self.project is None or item is None:
            return
        self._busy = True
        self.group.setCurrentIndex(max(self.group.findData(item.group), 0))
        self._busy = False
        self._group_changed()
        self._busy = True
        k = self.date.findText(item.date or "-")
        if k >= 0:
            self.date.setCurrentIndex(k)
        self._busy = False
        self._date_changed()
        for k in range(self.pot.count()):
            if self.pot.itemData(k).scan_id == item.scan_id:
                self._busy = True
                self.pot.setCurrentIndex(k)
                self._busy = False

    def refresh_status(self) -> None:
        self._fill_list()

    def _pot_chosen(self, index: int):
        if not self._busy and index >= 0:
            self.open_requested.emit(self.pot.itemData(index))

    def _list_chosen(self, row):
        self.open_requested.emit(row.data(Qt.UserRole))


# ---------------------------------------------------------------------------------------------
class KeysPanel(QWidget):
    """Current mode, colour legend and the keys grouped by task."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.mode = QLabel("no scan open")
        self.mode.setWordWrap(True)
        self.mode.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.mode.setMinimumHeight(48)
        self.mode.setStyleSheet("QLabel{font-size:15px;font-weight:bold;padding:6px;border-radius:4px;"
                                "background:#eef2f7;}")
        self.legend_title = QLabel()
        self.legend_title.setStyleSheet("font-weight:bold")
        self.legend = QWidget()
        self.legend_grid = QGridLayout(self.legend)
        self.legend_grid.setContentsMargins(0, 0, 0, 0)
        self.legend_grid.setColumnStretch(1, 1)
        self.legend_grid.setColumnStretch(3, 1)
        self.keys = QLabel(self._keys_html())
        self.keys.setTextFormat(Qt.RichText)
        self.keys.setWordWrap(True)
        self.keys.setAlignment(Qt.AlignTop)
        lay = QVBoxLayout(self)
        lay.addWidget(self.mode)
        lay.addWidget(self.legend_title)
        lay.addWidget(self.legend)
        scroll = QScrollArea()
        scroll.setWidget(self.keys)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.NoFrame)
        scroll.setFocusPolicy(Qt.NoFocus)
        lay.addWidget(scroll, 1)
        self.set_legend("class")

    @staticmethod
    def _keys_html() -> str:
        rows = []
        for g in GROUPS:
            rows.append(f"<tr><td colspan=2 style='padding-top:6px'><b>{g}</b></td></tr>")
            for k in table(g):
                key = k.key or "button"
                rows.append(f"<tr><td width='28%'><b><code>{key}</code></b></td><td>{k.text}</td></tr>")
        return "<table width='100%' cellspacing=0 cellpadding=1>" + "".join(rows) + "</table>"

    def set_mode(self, text: str, alert: bool = False) -> None:
        self.mode.setText(text)
        bg = "#ffe08a" if alert else "#eef2f7"
        self.mode.setStyleSheet("QLabel{font-size:15px;font-weight:bold;padding:6px;border-radius:4px;"
                                f"background:{bg};}}")

    def set_legend(self, mode: str) -> None:
        while self.legend_grid.count():
            w = self.legend_grid.takeAt(0).widget()
            if w is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()
        rows = legend_rows(mode)
        self.legend_title.setText(f"Colours: {mode}")
        for r, (colour, text) in enumerate(rows):
            self.legend_grid.addWidget(swatch(colour), r // 2, 2 * (r % 2))
            lab = QLabel(text)
            lab.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)   # never widens the dock
            self.legend_grid.addWidget(lab, r // 2, 2 * (r % 2) + 1)


def legend_rows(mode: str) -> list[tuple]:
    """(colour, text) pairs for the colour legend of a view, followed by the count markers."""
    names = {v: k for k, v in SEMANTIC.items()}
    keys = {0: "1", 1: "2", 2: "3", 3: "0", 4: "9", 5: "8"}
    if mode == "class":
        rows = [(CLASS_RGB[c], f"{keys[c]}  {names[c]}") for c in range(len(CLASS_RGB))]
    elif mode in ("plant", "culm"):
        rows = [(INSTANCE_RGB[k], f"{mode} {k}") for k in range(1, 10)]
        rows += [(INSTANCE_RGB[0], "no number"), ((235, 235, 235), "faded = proposed")]
    elif mode == "checked":
        rows = [(CHECKED_RGB, "checked"), (UNCHECKED_RGB, "not checked")]
    elif mode == "ndvi":
        rows = [(NDVI_STOPS[0], "low NDVI"), (NDVI_STOPS[1], "middle"), (NDVI_STOPS[2], "high NDVI")]
    else:
        rows = [((128, 128, 128), "scanner colours (brightened)")]
    rows += [((255, 0, 255), "selected")]
    rows += [(MARKER_RGB[k], f"{k} marker") for k in ("ear", "culm", "plant")]
    return rows


# ---------------------------------------------------------------------------------------------
class ProgressPanel(QWidget):
    """Per group and date: pots, started, done, minutes, edits and counts (from the label folder)."""
    COLUMNS = ("group", "date", "pots", "started", "done", "minutes", "edits", "ears", "culms", "plants")

    def __init__(self, parent=None):
        super().__init__(parent)
        self.table = QTableWidget(0, len(self.COLUMNS))
        self.table.setHorizontalHeaderLabels(["Group", "Date", "Pots", "Started", "Done", "Min", "Edits", "Ears",
                                              "Culms", "Plants"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        self.table.verticalHeader().setVisible(False)
        self.table.setAlternatingRowColors(True)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setMinimumWidth(120)
        self.table.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Expanding)
        self.total = QLabel()
        self.total.setWordWrap(True)
        self.refresh_button = QPushButton("Refresh")
        _no_focus(self.table, self.refresh_button)
        lay = QVBoxLayout(self)
        lay.addWidget(self.total)
        lay.addWidget(self.table, 1)
        lay.addWidget(self.refresh_button)

    def showEvent(self, ev):                             # noqa: N802 (Qt name)
        super().showEvent(ev)
        QTimer.singleShot(0, self._fit)

    def _fit(self) -> None:
        """Columns wide enough for their text, with a margin (contents are measured before high-DPI
        scaling on some screens, which elided the text)."""
        self.table.resizeColumnsToContents()
        for c in range(self.table.columnCount()):
            self.table.setColumnWidth(c, int(self.table.columnWidth(c) * 1.3) + 6)

    def show_rows(self, rows: list[dict], species: str | None) -> None:
        self.table.setRowCount(len(rows))
        for r, row in enumerate(rows):
            for c, col in enumerate(self.COLUMNS):
                text = str(row[col])
                if col == "group":
                    text = text.split("_block")[0] if "_block" in text else text   # Group01_block1360 -> Group01
                    text = text if text != "." else "(files)"
                item = QTableWidgetItem(text)
                item.setToolTip(str(row[col]))
                if col not in ("group", "date"):
                    item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                self.table.setItem(r, c, item)
        QTimer.singleShot(0, self._fit)                    # after Qt has laid the table out
        tot = {k: sum(row[k] for row in rows) for k in ("pots", "started", "done", "minutes", "edits", "ears")}
        self.total.setText(f"{species or 'All species'}: {tot['done']} of {tot['pots']} pots done, "
                           f"{tot['started']} started, {tot['minutes']:.0f} min, {tot['edits']} edits, "
                           f"{tot['ears']} ears counted")
