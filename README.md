# pclabel

Label plant point clouds voxel by voxel, starting from a model's guesses.

pclabel opens a point cloud that a model has already labelled (leaf, stem, ear, ...). You select
the voxels it got wrong with a rectangle and press a key. Every point you edit or confirm is
marked as checked, and every action goes to a time log. You can also number plants and culms,
and count ears, culms and plant bases with a click.

![The pclabel window](docs/img/window.png)

## Features

- Qt window (PySide6 + pyvistaqt) with a scan browser, a keys and colour legend panel, a progress
  tab and a toolbar. Every action has a single-key shortcut.
- Rectangle and polygon (lasso) selection that take only the visible voxels (depth-buffer test).
- Magic wand: one click selects the connected region of voxels with the same label, a similar
  local shape or a similar scanner colour; the tolerance changes with `-` / `=`.
- Human-in-the-loop helpers: follow the last correction (`f`), re-learn from your corrections
  (`i`), accept the rest (`M`).
- Pre-labels from any model, as a plug-in run in a separate process; the model of each pot is
  recorded. The next pot is pre-labelled in the background.
- Readers for PLY, LAS/LAZ, NPZ, XYZ text and PlantEye F600 group folders; more as plug-ins.
- Label files that keep the source point order and check it with a SHA-1.

## Install

```bash
pip install -e ".[gui,las]"
pclabel --selftest            # drives the window without showing it; ends with "selftest ok"
```

## Use

```bash
pclabel --demo demo_project                       # synthetic pots and example plug-ins
pclabel scans/plant01.ply                         # one file
pclabel scans/ --prelabel mypkg.models:factory --model models/v2.joblib
pclabel data/Group01_block1360 2026-09-29 35 --species Wheat --labels-dir labels
```

See the documentation (`mkdocs serve`, or `docs/`): install, quick start, interface tour, keyboard
reference, label file formats, and how to write reader and pre-label plug-ins.

## Repository layout

```text
src/pclabel/
  core.py         voxels, rectangle / polygon selection, wand region growing, edit session with undo and
                  time log, counts, re-learning
  label_io.py     label files (.npz) with point-order and SHA-1 checks
  app.py          the tool's state and actions, without a window
  project.py      a folder of scans indexed as group -> date -> pot, and pot status
  prelabel.py     pre-label plug-ins, cache with provenance, worker process
  numbering.py    optional plant / culm number proposer plug-in
  progress.py     progress per group and date from the label folder
  readers/        PLY, LAS/LAZ, NPZ, XYZ, PlantEye readers and the reader registry
  gui/            Qt window, 3D view, panels, key table, self-test
  demo.py         synthetic pots and example plug-ins
tests/            unit tests, reader tests, window smoke tests
docs/             MkDocs site
tools/            screenshot and keyboard-card generators
```

## Tests

```bash
pytest
```

The window tests run with `QT_QPA_PLATFORM=offscreen` (set in `tests/conftest.py`). One test also
runs the full self-test against the platform's OpenGL view, in a window that is never shown.

## Used by

[cerealpc](https://github.com/00113844/cerealpc) starts pclabel with its own pre-label and numbering
plug-ins (see `docs/cerealpc.md`). An example dataset with real PlantEye scans and their pclabel label
files is archived on Zenodo (DOI: TODO-DOI-DATASET).

## Citation

Please cite the Zenodo archive of the version you used (see `CITATION.cff`; DOI: TODO-DOI-PCLABEL) and,
once available, the accompanying paper (Togeiro de Alckmin G., in preparation).

## Author

G. Togeiro de Alckmin, The University of Western Australia.

## Acknowledgements

Plants were grown and phenotyped in the University of Western Australia Node of the Australian Plant Phenomics Network (APPN), using its PlantEye F600 (Phenospex) scanning platform. The APPN is a National Collaborative Research Infrastructure Strategy (NCRIS) initiative funded by the Commonwealth Government, the Western Australian Government and UWA. We thank InterGrain for providing the seed of wheat cv. Kestrel in kind.

This research did not receive any specific grant from funding agencies in the public, commercial, or not-for-profit sectors.

## Licence

BSD 3-Clause; see `LICENSE`.
