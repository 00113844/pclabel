# Changelog

## 0.2.0 (2026-12-15)

### Added

- Polygon (lasso) selection: `q` (toolbar **Polygon**), then click the corners; `Enter` or a
  double-click closes the polygon and adds the voxels whose projected centre lies inside it.
  `Backspace` removes the last corner, `Esc` cancels it and keeps the selection, `Q` draws a polygon
  that removes from the selection. The polygon is drawn as an overlay while it is built, left drags
  never rotate the view meanwhile, and with visible-only on it uses the same depth-buffer test as
  the rectangle. A third interactor style (the lasso) lives for the whole session like the other
  two; a double-click close goes back to rotating on the next click or key.
- Magic wand: `w` (toolbar **Wand**), then click a visible voxel. It selects the 3D-connected
  region of shown voxels (neighbours within 1.8 voxel sizes, from a KD-tree neighbour graph built
  once per scan) that are like the clicked one. `W` cycles what is compared: **label** (same
  class; same plant or culm number in those views), **shape** (the local-shape features of
  `voxel_features`, largest difference, default tolerance 0.3) or **colour** (scanner RGB, or NDVI
  in the NDVI view, root mean square difference, default 0.1). `-` and `=` divide or multiply the
  tolerance by 1.25 and redo the last click. Shift + click removes the region. A larger tolerance
  never selects fewer voxels. A click takes a few milliseconds once the graph and features are
  cached (`tools/bench_wand.py`).
- Time log: a `select` event for every selection (`tool`: `rect`, `polygon`, `wand` or `all`;
  `mode`: `add` or `remove`; `n_voxels`; `corners` for a polygon; `similar`, `tol` and `ms` for the
  wand), and a `follow` event (`n_voxels`) for `f`.
- `pclabel.core`: `points_in_polygon`, `polygon_select`, `NeighbourGraph`, `similar_to`.
- `tools/screenshots.py --only`, and the `polygon` and `wand` screenshots; `tools/bench_wand.py`.

### Changed

- `Esc` while a polygon is drawn cancels the polygon only; otherwise it also puts the wand away.
- Counting and the wand exclude each other: starting one stops the other.
- The self-test also draws polygons and uses the wand through VTK's event path.

### Unchanged

- Every existing key, and every existing event and field of the time log. Logs written by 0.2.0
  have more events (`select`, `follow`); active time is still the sum of the gaps between events,
  each capped at 60 s.
- File formats of `<scan>.npz`, `<scan>.counts.json` and `<scan>.prelabel.npy`.

## 0.1.0 (2026-12-11)

First release as a standalone package. The labelling tool was part of the cerealpc project
(`scripts/label_tool.py`, `cerealpc.labeltool`, `cerealpc.label_io`).

### Added

- Qt window (PySide6 + pyvistaqt) replacing the PyVista-only window:
  - scan browser with group, date, pot and species choosers, pot status dots (done, in
    progress, not started), and previous / next pot without restarting;
  - keys and colours panel with the current mode ("waiting for plant number", ...) and a legend
    for each colour view;
  - progress tab per group and date (pots, done, minutes, edits, counts);
  - toolbar instead of the VTK buttons; status bar with selection, checked share, minutes and
    counts;
  - File > Open file / Open project folder, and drag and drop.
- Off-screen viewer for Qt platforms without OpenGL (`QT_QPA_PLATFORM=offscreen`).
- Reader plug-ins: PLY, LAS/LAZ (laspy), NPZ, XYZ text, PlantEye group folders; registry and
  `pclabel.readers` entry points.
- Pre-label plug-ins (`pclabel.prelabelers`): factory `(model) -> (scan) -> int8 labels`, run in
  a worker process; the next pot is pre-labelled in the background; caches carry a
  `.prelabel.json` with plug-in, model and model SHA-1.
- `prelabel` event in the time log, right after `open`, for every pot started from pre-labels.
- Optional number proposer plug-ins (`pclabel.proposers`).
- `pclabel` command, `--demo` synthetic project, `--selftest`.
- MkDocs documentation.

### Unchanged

- Labelling logic (`pclabel.core`, was `cerealpc.labeltool`) and every key.
- File formats: `<scan>.npz`, `<scan>.log.jsonl` (existing events and fields), `<scan>.counts.json`
  and `<scan>.prelabel.npy`. Existing label files open as before.
