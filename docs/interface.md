# Interface tour

![The window](img/window.png)

The window has five parts:

1. the **3D view** in the middle;
2. the **scan browser** on the left;
3. the **keys and colours** panel on the right, with the **progress** tab behind it;
4. the **toolbar** at the top;
5. the **status bar** at the bottom.

## 3D view

The scan is drawn as voxels. Left drag rotates, right drag or the wheel zooms, middle drag (or
Shift + left drag) pans. `Home` resets the camera to a side view.

Press `r` and drag to add voxels to the selection. Press `d` and drag to remove voxels from it.
By default a rectangle takes only the voxels you can see, not those hidden behind leaves. `t`
turns this off. Selected voxels are magenta.

![A selection, with the mode panel waiting for a rectangle](img/selection.png)

### Polygon

Press `q` and click the corners of a polygon around the voxels you want. A thin magenta line shows
the polygon while you draw it, with an edge that follows the mouse. `Enter` or a double-click
closes it and adds the voxels inside to the selection. `Backspace` removes the last corner, and
`Esc` cancels the polygon but keeps the selection. `Q` draws a polygon that removes voxels from the
selection. While a polygon is drawn, left drags do not rotate the view; the right button and the
wheel still zoom. Like the rectangle, the polygon takes only the voxels you can see unless `t`
is off.

![Drawing a polygon](img/polygon.png)

### Magic wand

Press `w` and click a voxel. The wand selects the voxels that are like it and connected to it:
it grows from the clicked voxel to neighbours less than 1.8 voxel sizes away, and only through
shown voxels (it respects the height cut and the hide keys). Shift + click removes the region from
the selection. `W` chooses what "like it" means:

| Mode | Grows into voxels with | Tolerance |
|---|---|---|
| label (default) | the same class; in the plant or culm view, the same plant or culm number | none |
| shape | a local shape (linearity, planarity, scattering, verticality) within the tolerance of the clicked voxel's neighbourhood; largest difference over the five values | 0.3 |
| colour | a scanner colour (RGB, or NDVI in the NDVI view) within the tolerance; root mean square difference of the 0-1 colours | 0.1 |

`-` and `=` divide or multiply the tolerance by 1.25 and redo the last click, so you can grow or
shrink a region step by step. A larger tolerance never selects fewer voxels. The mode panel and
the status bar show the mode and the tolerance. `w` again puts the wand away and keeps the
selection; `Esc` puts it away and clears the selection.

The first press of `w` on a pot builds a neighbour graph of the voxels (and, for the shape mode,
the shape features); after that a click takes a few milliseconds.

![The magic wand in label mode: one click took the upper part of a stem (magenta)](img/wand.png)

## Scan browser

The browser has four choosers: **Group**, **Date**, **Pot** and **Species**.

- Choosing a pot opens it. The open pot is saved first.
- The list shows the pots that **Previous** and **Next** walk through. Without a species filter
  these are the pots of the group on that date. With a species, they are the pots of that species
  in every group on that date.
- The dot before each pot shows its status:

| Dot | Status | Rule |
|---|---|---|
| green | done | at least 99 % of points checked, and all three counts marked done |
| orange | in progress | a label file, log or counts file exists |
| grey | not started | nothing saved yet |

The number after the pot is the share of checked points. Hover over a pot to see which counts
are done.

`PgUp` and `PgDn` work like the **Previous** and **Next** buttons. They save, then load the other pot
in the same window.

While you label one pot, the tool pre-labels the next one in the background. The next pot then
opens at once.

## Keys and colours

The top of the panel shows the **mode**. It turns yellow when the tool waits for something:

- "drag a rectangle to select" after `r`;
- "polygon: click the corners" after `q`;
- "magic wand (same class): click a voxel" after `w`;
- "waiting for plant number" after `p`;
- "counting ears: click each one" after `e`.

![Waiting for a plant number](img/plant_number_mode.png)

Below the mode is the **colour legend** of the current view. `c` cycles through the views:
class, plant, culm, checked, RGB and NDVI. `g` switches between the scanner colours and the
label colours.

| Plant numbers | Checked | Scanner colours |
|---|---|---|
| ![plant view](img/plant.png) | ![checked view](img/checked.png) | ![RGB view](img/rgb.png) |

In the plant and culm views, faded colours are proposed numbers that nobody has confirmed yet.

The rest of the panel lists every key, grouped by task. `F1` hides or shows the panel.

## Counting

`e`, `l` and `b` count ears, culms and plant bases. While counting, a click on the plant places
a marker and a click on a marker removes it. Dragging still rotates. `Esc` stops.
**Counts done** records that the count is complete, so a pot with few ears is not mistaken for an
unfinished one.

![Counting ears](img/counting.png)

## Progress

The **Progress** tab sums up the label folder per group and date: pots, pots started, pots done,
minutes of active labelling, edits, and ears, culms and plant bases counted. It follows the
species filter of the browser.

![Progress tab](img/progress.png)

## Toolbar and menus

The toolbar holds the actions you use most: select, deselect, polygon, wand, clear, accept the rest, learn,
follow, propose numbers, next number, hide done, hide neighbour, counts done, save, and previous
and next pot. Hover over a button to see its key.

The **File** menu opens files and folders, and sets the pre-label model. The **Edit** menu
holds the labelling actions. The **View** menu holds the colour views and the panels.

## Status bar

From left to right: the last message, the number of selected voxels, the share of checked points,
the active minutes in this session, and the counts (a `*` marks a count that is done).
