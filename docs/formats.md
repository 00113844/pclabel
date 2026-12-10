# Label file formats

For a scan with id `<scan>`, the tool writes these files to the label folder. The source scan is
never changed.

| File | Content |
|---|---|
| `<scan>.npz` | labels, one value per point |
| `<scan>.log.jsonl` | time log, one event per line |
| `<scan>.counts.json` | hand counts as 3D markers |
| `<scan>.prelabel.npy` | cached model pre-labels |
| `<scan>.prelabel.json` | which plug-in and model made the cache |

## Labels: `<scan>.npz`

A compressed NumPy archive. Points are in the order of the source file.

| Array | Type | Meaning |
|---|---|---|
| `point_index` | int64 (n) | 0, 1, ..., n-1 |
| `semantic` | int8 (n) | class code (table below) |
| `plant_id` | int16 (n) | plant number 1-9; -1 = none |
| `culm_id` | int16 (n) | culm number within its plant 1-9; -1 = none |
| `confidence` | uint8 (n) | 1 = class checked by a person |
| `instance_checked` | uint8 (n) | 1 = plant and culm numbers checked by a person |
| `n_points` | int64 | n |
| `xyz_sha1` | string | SHA-1 of the float64 x, y, z values in file order |

Class codes:

| Code | Class | Key |
|---|---|---|
| 0 | leaf | `1` |
| 1 | stem | `2` |
| 2 | ear | `3` |
| 3 | unknown | `0` |
| 4 | soil or pot | `9` |
| 5 | neighbour (plant material from an adjacent pot) | `8` |

Codes 3 and above are never organ ground truth.

`pclabel.label_io.load_labels(path, xyz)` refuses a file whose point count, order or SHA-1 does
not match the scan. Files saved before `instance_checked` existed load with
`instance_checked = plant_id > 0`.

```python
from pclabel.label_io import load_labels
lab = load_labels("labels/block1360_pot35_2026-09-29.npz", scan.xyz)
checked = lab["confidence"] == 1
```

## Time log: `<scan>.log.jsonl`

One JSON object per line. Every object has `t` (Unix time, seconds), `event` and `scan`.

| Event | When | Extra fields |
|---|---|---|
| `open` | the scan is opened | `n_points` |
| `prelabel` | right after `open`, for a scan without labels | `plugin`, `model`, `model_sha1`; `cache` for old caches |
| `class` | class key | `n`, `semantic` |
| `plant`, `culm` | number keys | `n`, `plant_id` or `culm_id` |
| `confirm` | `m`, `M` | `n` |
| `confirm_numbers` | `m` in the plant or culm view | `n` |
| `propose_numbers` | `u` | `n` |
| `learn` | `i`, when it changes labels | `n` |
| `select` | a selection (new in 0.2) | `tool` (`rect`, `polygon`, `wand`, `all`), `mode` (`add` / `remove`), `n_voxels`; `corners` for a polygon; `similar` (`label` / `shape` / `colour`), `tol` and `ms` (growth time) for the wand |
| `follow` | `f` (new in 0.2) | `n_voxels` |
| `undo` | `z` | `n` |
| `count` | a click while counting | `kind`, `action` (added / removed), `n` |
| `counts_done` | Counts done | `kind`, `n`, `done` |
| `save` | every save | `reviewed`, `counts` |

**Active time.** `pclabel.core.summarise_log` adds the gaps between events. A gap longer than
60 s counts as 60 s, so a coffee break does not count as labelling. `open` starts a new session.
Edits are the `class`, `plant`, `culm` and `confirm` events. The `select` and `follow` events
(from 0.2) are not edits, but they do close gaps: a log written since 0.2 has more events, so a long
pause between a selection and its class key is capped differently than in an older log.

## Counts: `<scan>.counts.json`

```json
{
 "scan": "block1360_pot35_2026-09-29",
 "counts": {"ear": 11, "culm": 0, "plant": 0},
 "done": {"ear": true, "culm": true, "plant": true},
 "markers": {"ear": [[x, y, z], ...], "culm": [], "plant": []}
}
```

Markers are in the coordinates of the scan (mm for PlantEye). `done` records that the person
finished counting that kind.

## Pre-labels: `<scan>.prelabel.npy` and `.prelabel.json`

The `.npy` file holds one int8 class code per point. The `.json` file records `plugin`, `model`,
`model_sha1`, `created` and `n_points`. A cache is reused only when its plug-in and model match
the current ones, so a new model never reuses old guesses. Caches made before pclabel 0.1 have no
`.json`; they are reused only with `--legacy-cache` (see [the pre-label page](plugins/prelabel.md)).
