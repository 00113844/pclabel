"""The Qt window (PySide6 + pyvistaqt). Import :func:`pclabel.gui.window.MainWindow` to embed it."""
from __future__ import annotations

import os
import sys


def qt_app(argv=None):
    """The QApplication (created once). Sets the OpenGL format VTK needs before any window exists."""
    os.environ.setdefault("QT_API", "pyside6")
    from qtpy.QtWidgets import QApplication
    app = QApplication.instance()
    if app is None:
        app = QApplication(list(argv or sys.argv[:1]))
        app.setApplicationName("pclabel")
        app.setOrganizationName("pclabel")
    return app
