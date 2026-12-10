# Writing a pre-label plug-in

A pre-label plug-in is the model that guesses a class for every point of a new scan. You then
only correct its mistakes.

## The interface

A plug-in is a **factory**. It takes the model path (or `None`) and returns a function from a
`Scan` to one class code per point:

```python
def factory(model: str | None):
    clf = load_my_model(model)            # runs once per worker process

    def predict(scan) -> "np.ndarray":    # int8, shape (scan.n,)
        return clf.predict(features(scan.xyz)).astype("int8")
    return predict
```

Class codes are those of [the label files](../formats.md): 0 leaf, 1 stem, 2 ear, 3 unknown,
4 soil, 5 neighbour.

## How it runs

- The window never loads the model. It starts `python -m pclabel.prelabel` in a separate process,
  which reads the scan, runs the plug-in and writes `<scan>.prelabel.npy`.
- One worker runs at a time. While you label a pot, the worker pre-labels the next one.
- The worker writes `<scan>.prelabel.json` with the plug-in name, the model path and the model's
  SHA-1. A cache is reused only if these match the current settings.
- When a pot is opened for the first time, the log gets a `prelabel` event with the same fields.
  You can always tell which model made the starting labels of each pot.
- The worker gets the same import path as the window, so a plug-in that the window can import,
  the worker can import too.

## Choosing the plug-in and the model

On the command line:

```bash
pclabel scans/ --prelabel mypackage.prelabel:factory --model models/v2.joblib
```

In the window: **File > Pre-label model...** changes the model for pots that have no labels and
no matching cache yet. Pots you have started keep their labels.

To switch to a new model, give the new `--model`. Existing caches made by the old model no longer
match and are recomputed when needed. Labels you saved are never touched.

!!! note "Caches from before pclabel"
    Caches written by older tools have no `.prelabel.json`. Start with `--legacy-cache` to reuse
    them, but only if they were made with the model you give. Otherwise they are recomputed.

## Installed plug-ins

Register the factory as an entry point and use its name instead of `module:function`:

```toml
[project.entry-points."pclabel.prelabelers"]
my-model = "mypackage.prelabel:factory"
```

```bash
pclabel scans/ --prelabel my-model --model models/v2.joblib
```

## Example

`pclabel.demo:rule_prelabeler` is a working example. It labels soil near the lowest points, ear
at the very top, stem where the local shape is a vertical line, and leaf elsewhere.

## Number proposer

The `u` key proposes plant and culm numbers. This is a second, optional plug-in: a callable
`(scan, semantic, n_plants)` that returns an object with per-point `plant_id` and `culm_id`
(-1 = none) and the counts `n_plants` and `n_culms`. It runs inside the window, on demand.

```bash
pclabel scans/ --proposer mypackage.numbers:propose
```

Proposed numbers look faded until a person confirms them with `m`. Numbers that a person typed or
confirmed are never overwritten. `pclabel.demo:propose_by_position` is a small example; entry
point group `pclabel.proposers`.
