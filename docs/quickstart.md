# Quick start

## Try the demo

```bash
pclabel --demo demo_project
```

This writes three synthetic pots as PLY files to `demo_project/` and opens the first one. The
demo uses two example plug-ins: a rule-based pre-labeller and a simple number proposer.

## Label a scan

1. Look at the colours. Green is leaf, blue is stem, orange is ear.
2. Press `r` and drag a rectangle over voxels with a wrong class. They turn magenta. For an odd
   shape press `q` and click its corners (`Enter` closes it); to take a whole leaf or stem press
   `w` and click it.
3. Press the right class key: `1` leaf, `2` stem, `3` ear. The voxels are now checked.
4. Press `M` to accept everything else that is shown as it is.
5. Press `s` to save. The tool also saves every 25 edits, before it opens another pot and when
   you close the window.
6. Press `PgDn` (or **Pot ▶**) to save and open the next pot.

The [keyboard reference](keys.md) lists every key.

## Open your own files

```bash
pclabel scans/plant01.ply           # one file; its folder becomes the project
pclabel scans/                      # a folder of files
```

You can also use **File > Open file** or **File > Open project folder**, or drop a file on the
window. Labels go to a `labels/` folder next to the scans. Use `--labels-dir` to choose another
folder.

## Use a model for the pre-labels

```bash
pclabel scans/ --prelabel mypackage.plugins:my_model --model models/my_model.joblib
```

Without `--prelabel`, new scans start as "unknown" (grey). See
[writing a pre-label plug-in](plugins/prelabel.md).

## PlantEye folders

A PlantEye group folder holds one zip per scan date. Give the date and the pot:

```bash
pclabel data/Group01_block1360 2026-09-29 35 --species Wheat --labels-dir labels
```

`--species Wheat` makes Next and Previous pot walk through the wheat pots of every group on that
date. See [PlantEye and cerealpc](cerealpc.md).
