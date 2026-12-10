# Install

pclabel needs Python 3.10 or newer.

## With pip

From the repository folder:

```bash
pip install -e ".[gui,las]"
```

The extras are:

| Extra | Adds | Needed for |
|---|---|---|
| `gui` | PySide6, pyvista, pyvistaqt | the window |
| `las` | laspy | LAS and LAZ files (LAZ also needs `lazrs`) |
| `docs` | mkdocs-material | building this site |
| `test` | pytest | the tests |

Without extras you get only the labelling core and the file formats. Other packages can use them
to read label files.

## With uv

```bash
uv pip install -e ".[gui,las]"
```

## Check the install

```bash
pclabel --selftest
```

This writes a small synthetic project to a temporary folder. It then drives the window without
showing it: rectangles, edits, counting clicks, save and next pot. It ends with `selftest ok`.

## Build the docs

```bash
pip install -e ".[docs]"
mkdocs build --strict
```

The site is written to `site/`.
