# Keyboard reference

Every key works anywhere in the window. The keys panel on the right shows the same list.
Buttons in the toolbar run the same actions.

!!! tip "Two-key numbers"
    `p` then a digit sets a plant number. `k` then a digit sets a culm number. The mode panel shows
    "waiting for plant number" until you type the digit. `0` clears the number.

!!! tip "Polygon and magic wand"
    `q` draws a polygon: click its corners, then `Enter` or a double-click selects what is inside.
    `Backspace` removes the last corner, `Esc` cancels (the selection is kept). `Q` draws a polygon
    that removes from the selection. `Enter` and `Backspace` only act while a polygon is drawn.

    `w` arms the magic wand: a click selects the connected region of shown voxels like the clicked
    one, and a shift-click removes it. `W` changes what is compared (label, shape, colour). `-`
    and `=` change the tolerance by a factor of 1.25 and redo the last click.

## Select

| Key | Action | What it does |
|---|---|---|
| `r` | Select (rectangle) | draw one rectangle: adds the voxels in it to the selection |
| `d` | Deselect area | draw a rectangle: removes voxels from the selection |
| `q` | Select (polygon) | click the corners of a polygon; Enter or a double-click closes it and adds the voxels in it |
| `Q` | Deselect polygon | draw a polygon: removes the voxels in it from the selection |
| `Enter` | Close polygon | close the polygon being drawn and select (a double-click does the same) |
| `Backspace` | Remove last corner | remove the last corner of the polygon being drawn |
| `w` | Magic wand | click a voxel: selects the connected region like it; shift-click removes; w again stops |
| `W` | Wand: similar by | what the wand compares: label (class, or plant / culm number), shape, colour |
| `-` | Wand tolerance down | divide the wand tolerance by 1.25 |
| `=` | Wand tolerance up | multiply the wand tolerance by 1.25 |
| `a` | Select all shown | select every voxel currently shown |
| `Esc` | Clear selection | clear the selection; stop counting or the wand; cancel a polygon |
| `t` | Visible only | a rectangle or polygon takes only the voxels you can see (default on) |
| `f` | Follow correction | select unchecked voxels that look like the last class correction |

## Label

| Key | Action | What it does |
|---|---|---|
| `1` | Leaf | set the selection to leaf (or plant/culm 1 after p/k) |
| `2` | Stem | set the selection to stem |
| `3` | Ear | set the selection to ear |
| `0` | Unknown | set the selection to unknown (after p/k: clear the number) |
| `9` | Soil or pot | set the selection to soil or pot |
| `8` | Neighbour pot | set the selection to neighbour-pot plant |
| `m` | Mark checked | mark the selection as checked (plant/culm view: confirm numbers) |
| `M` | Accept all remaining | mark every shown, unchecked voxel as checked with its current label |
| `i` | Learn from my corrections | re-predict unchecked voxels from what you checked; changes are selected |
| `z` | Undo | undo the last change (up to 50) |

## Numbers

| Key | Action | What it does |
|---|---|---|
| `p, 1-9` | Plant number | then a digit: plant number of the selection (0 clears) |
| `k, 1-9` | Culm number | then a digit: culm number within its plant (0 clears) |
| `n` | Next number | next free plant number (culm view: next culm of its plant) |
| `4-7` | Numbers 4-7 | plant or culm numbers 4 to 7 after p or k |
| `u` | Propose numbers | propose plant and culm numbers (faded until confirmed with m) |

## Count

| Key | Action | What it does |
|---|---|---|
| `e` | Count ears | click each ear to place a marker; click a marker to remove it |
| `l` | Count culms | click each culm |
| `b` | Count plant bases | click each plant base |
| toolbar | Counts done | record that this kind (or every kind) is fully counted |

## View

| Key | Action | What it does |
|---|---|---|
| `c` | Colour view | colour by class, plant, culm, checked, RGB, NDVI |
| `g` | Scanner colours | switch between scanner colours and label colours |
| `h` | Hide leaves | hide or show leaves |
| `v` | Hide done | hide what is done in this view (checked / numbered) |
| `o` | Hide neighbour pot | hide or show neighbour-pot voxels |
| `[` | Lower height cut | lower the height cut by 20 mm |
| `]` | Raise height cut | raise the height cut by 20 mm |
| `x` | Reset height cut | remove the height cut |
| `Home` | Reset camera | side view of the whole scan |

## File

| Key | Action | What it does |
|---|---|---|
| `s` | Save | save labels and counts (also every 25 edits and on close) |
| `PgUp` | Previous pot | save, then open the previous pot |
| `PgDn` | Next pot | save, then open the next pot |
| `Ctrl+O` | Open file... | open one point-cloud file |
| `Ctrl+Shift+O` | Open project folder... | open a folder of scans |
| `F1` | Keys | show or hide the keys panel |


## Mouse

| Mouse | Action |
|---|---|
| left drag | rotate (or draw the rectangle after `r` / `d`; never rotates while a polygon is drawn) |
| left click after `q` / `Q` | add a polygon corner; double-click closes the polygon |
| left click with the wand (`w`) | select the region like the clicked voxel; Shift + click removes it |
| right drag or wheel | zoom |
| middle drag, or Shift + left drag | pan |
| left click while counting | place a marker; click a marker to remove it |

*This page is generated by `tools/gen_keys_doc.py` from `pclabel/gui/keys.py`.*
