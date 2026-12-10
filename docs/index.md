# pclabel

pclabel is a tool to label plant point clouds. A model guesses the class of every point first.
You correct the guesses and mark what you have checked. You can also number plants and culms,
and count ears, culms and plant bases with a click.

![The pclabel window](img/window.png)

## Main ideas

- **Voxels.** The cloud is shown as small cubes (3 mm by default). A key press changes every point
  inside the selected cubes. Labels are still saved per point.
- **Selection tools.** A rectangle, a polygon (lasso) and a magic wand that grows the connected
  region of voxels like the clicked one (same label, shape or colour). The rectangle and the
  polygon take only the voxels you can see.
- **Pre-labels.** A plug-in model labels a new scan before you open it. It runs in a separate
  process, so the window stays light.
- **Checked flag.** Every point you edit or confirm is marked as checked. Unchecked points are
  the model's guesses. Training code can use only the checked points.
- **Time log.** Every action is written to a log with a time stamp. The log gives the labelling
  time per scan, for reports and papers.
- **Plug-ins.** Readers for file formats, the pre-label model and the number proposer are
  plug-ins. PLY, LAS/LAZ, NPZ, XYZ text and PlantEye folders work out of the box.

## Where to start

- [Install](install.md) the package.
- Try the [quick start](quickstart.md) with the synthetic demo.
- Read the [interface tour](interface.md) and keep the [keyboard reference](keys.md) at hand.
- The [label file formats](formats.md) page describes what is saved.

Author: G. Togeiro de Alckmin.
