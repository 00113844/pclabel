# Writing a reader plug-in

A reader turns files into `Scan` objects. pclabel ships readers for PLY, LAS/LAZ, NPZ, XYZ text
and PlantEye group folders. Write your own for any other format.

## The pieces

```python
from pclabel.readers import Item, Reader, register_reader
from pclabel.scan import Scan
```

- **`Scan`** holds `xyz` (n x 3, float64), `scan_id` (the stem of the label files), and optional
  `rgb` (n x 3 in 0-1), `ndvi` (n), `meta` (a dict, e.g. species) and `native` (anything your
  plug-ins need later).
- **`Item`** names one scan in a project: `reader`, `path`, `group`, `date`, `pot`, `species` and
  `scan_id`. It must be enough to read the scan again, because the pre-label worker gets the item
  as JSON in another process.
- **`Reader`** has a `name`, the `suffixes` it handles, and three methods:

| Method | Default | Purpose |
|---|---|---|
| `item_for_file(path)` | one item per file with a known suffix | open a single file |
| `index(root)` | every matching file under `root`, 3 folders deep | fill the scan browser |
| `load(item)` | none: you write it | read the scan |

!!! warning "Keep the point order"
    Label files are indexed by point order and carry a SHA-1 of the coordinates. `load` must
    return the same points, in the same order, as float64, every time.

## Example: a simple binary format

```python
import numpy as np
from pclabel.readers import Item, Reader, register_reader
from pclabel.scan import Scan


class BinReader(Reader):
    """Raw float32 x y z triplets, as written by some scanners."""
    name = "bin"
    suffixes = (".bin",)
    description = "raw float32 xyz"

    def load(self, item: Item) -> Scan:
        xyz = np.fromfile(item.path, dtype="<f4").reshape(-1, 3).astype(np.float64)
        return Scan(xyz=xyz, scan_id=item.scan_id)


register_reader(BinReader)
```

The default `item_for_file` gives each file the scan id of its file name, the group `.` and no
date. Override `index` and `item_for_file` for datasets with groups and dates. The PlantEye
reader (`pclabel/readers/planteye.py`) is a full example: it reads the dates from the zip names,
the pots from the PLY names, and the species from `pots.csv`. It sets `claims_folders = True`,
so the generic readers do not list the same files again.

## Registering the reader

**In your own launcher**, call `register_reader(BinReader)` before you start the window:

```python
from pclabel.cli import main
from pclabel.readers import register_reader
from mypackage.readers import BinReader

register_reader(BinReader)
main()
```

**As an installed plug-in**, add an entry point to your package's `pyproject.toml`. pclabel loads
it at start-up:

```toml
[project.entry-points."pclabel.readers"]
bin = "mypackage.readers:BinReader"
```

Check that it works:

```bash
pclabel --list my_scans/
```
