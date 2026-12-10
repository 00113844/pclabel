"""Command line: ``pclabel PATH [DATE POT] [options]``.

PATH is a point-cloud file, a folder of files, or a PlantEye group folder (then give DATE and POT,
or the first pot opens). Examples::

    pclabel scans/plant01.ply
    pclabel data/Group01_block1360 2026-09-29 35 --species Wheat --labels-dir labels \\
        --prelabel mypackage.plugins:my_model --model models/my_model.joblib
    pclabel --demo demo_project             # make a small synthetic project and open it
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

from pclabel import __version__


def build_parser(prog: str = "pclabel") -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog=prog, description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", nargs="?", type=Path, help="file, folder of files, or PlantEye group folder")
    ap.add_argument("date", nargs="?", help="scan date (PlantEye folders)")
    ap.add_argument("pot", nargs="?", help="pot number (PlantEye folders)")
    ap.add_argument("--labels-dir", type=Path, help="where label files go (default: <project>/labels)")
    ap.add_argument("--species", help="Next pot visits only this species (e.g. Wheat), across all groups")
    ap.add_argument("--voxel-mm", type=float, default=3.0, help="voxel size; 0 = label single points")
    ap.add_argument("--point-size", type=float, default=4.0)
    ap.add_argument("--plants", type=int, help="number of plants per pot, if known (for proposed numbers)")
    ap.add_argument("--prelabel", metavar="PLUGIN", help="pre-label plug-in: module:factory or installed name")
    ap.add_argument("--model", type=Path, help="model file handed to the pre-label plug-in")
    ap.add_argument("--legacy-cache", action="store_true",
                    help="accept pre-label caches made before pclabel (only if they came from this model)")
    ap.add_argument("--proposer", metavar="PLUGIN", help="number proposer plug-in for the u key: module:callable")
    ap.add_argument("--no-background", action="store_true", help="do not pre-label the next pot in the background")
    ap.add_argument("--list", action="store_true", help="list the groups, dates and pots under PATH and exit")
    ap.add_argument("--demo", type=Path, metavar="FOLDER", help="write a synthetic demo project here and open it")
    ap.add_argument("--selftest", action="store_true", help="run the window self-test (no window shown)")
    ap.add_argument("--shots", type=Path, help="selftest: save window pictures to this folder")
    ap.add_argument("--version", action="version", version=f"pclabel {__version__}")
    return ap


def config_from_args(a):
    from pclabel.gui.window import Config
    from pclabel.prelabel import Prelabeler
    pre = Prelabeler(a.prelabel, str(a.model) if a.model else None, legacy_ok=a.legacy_cache) if a.prelabel else None
    return Config(labels_dir=a.labels_dir, voxel_mm=a.voxel_mm, point_size=a.point_size, n_plants=a.plants,
                  species=a.species, prelabeler=pre, proposer=a.proposer, background_prelabel=not a.no_background)


def list_project(path: Path) -> None:
    from pclabel.project import Project
    project, _ = Project.for_path(path)
    for g in project.groups():
        for d in project.dates(g):
            pots = project.pots(g, d)
            print(f"{g} {d or ''}: " + ", ".join(f"{it.pot}{' ' + it.species if it.species else ''}" for it in pots))


def run(config, path=None, date=None, pot=None, selftest: bool = False, shots=None) -> int:
    """Open the window (or run the self-test in a hidden window) and return an exit code."""
    from pclabel.gui import qt_app
    qapp = qt_app()
    from qtpy.QtCore import Qt
    from pclabel.gui.window import MainWindow
    win = MainWindow(config)
    if selftest:
        win.setAttribute(Qt.WA_DontShowOnScreen, True)      # rendered, never on screen
    win.show()
    qapp.processEvents()
    if path is not None:
        win.open_path(path, date, pot)
        win.wait_ready()
    if selftest:
        from pclabel.gui.selftest import report, run_selftest
        try:
            print(report(run_selftest(win, shots=shots)))
        finally:
            win.close()
        return 0
    return qapp.exec()


def main(argv: list[str] | None = None, prog: str = "pclabel", configure=None) -> int:
    """Entry point. ``configure(config, args)`` lets a wrapper add its plug-ins before the window opens."""
    a = build_parser(prog).parse_args(argv)
    if a.demo:
        from pclabel.demo import make_demo_project
        make_demo_project(a.demo)
        a.path = a.path or a.demo
        a.prelabel = a.prelabel or "pclabel.demo:rule_prelabeler"
        a.proposer = a.proposer or "pclabel.demo:propose_by_position"
    if a.list:
        if a.path is None:
            raise SystemExit("--list needs a PATH")
        list_project(a.path)
        return 0
    if a.selftest and a.path is None:            # self-test on a fresh synthetic project
        tmp = Path(tempfile.mkdtemp(prefix="pclabel_selftest_"))
        from pclabel.demo import make_demo_project
        make_demo_project(tmp / "scans", n_pots=2, density=0.5)
        a.path = tmp / "scans"
        a.labels_dir = a.labels_dir or tmp / "labels"
        a.prelabel = a.prelabel or "pclabel.demo:rule_prelabeler"
        a.proposer = a.proposer or "pclabel.demo:propose_by_position"
    config = config_from_args(a)
    if configure is not None:
        configure(config, a)
    code = run(config, a.path, a.date, a.pot, selftest=a.selftest, shots=a.shots)
    return code


if __name__ == "__main__":
    sys.exit(main())
