---
title: 'pclabel: an open-source tool for labelling plant point clouds, including PlantEye F600 scans'
tags:
  - Python
  - point cloud
  - annotation
  - plant phenotyping
  - PlantEye
  - human-in-the-loop
authors:
  - given-names: G.
    surname: Togeiro de Alckmin
    orcid: 0000-0002-0665-9426
    affiliation: 1
    corresponding: true
affiliations:
  - name: The University of Western Australia, Australia
    index: 1
date: 11 December 2026
bibliography: paper.bib
---

<!-- Repository: https://github.com/00113844/pclabel (not yet public as of 11 December 2026).
     JOSS requires more than six months of public development history before submission. -->

# Summary

Three-dimensional scanners measure plants as clouds of points. To teach a computer to find the leaves,
stems and ears in such a cloud, people must first label many points by hand, and in dense pots of cereals
this is slow: organs hide behind each other and plants from neighbouring pots lean in. `pclabel` is a
desktop application for this job. It opens a point cloud, shows it as small cubes (voxels) coloured by
class, and lets a person correct the classes with a rectangle, a polygon or a magic wand and a key press. It can start from the guesses
of any model the user supplies, number plants and culms (tillers), count ears with a click, and it records
how long the work took. It reads the scans of the PlantEye F600 (Phenospex) [@planteye], a laser
scanner used in plant-phenotyping platforms, as well as common point-cloud formats (PLY, LAS/LAZ, NPZ and
XYZ text).

# Statement of need

Organ segmentation of plant point clouds is learned from labelled scans
[@song2025review; @paulus2019measuring], and labelled scans remain scarce: public sets cover mostly single
plants [@schunck2021pheno4d; @dutagaci2020rosex; @zhu2024crops3d; @vanmarrewijk2025tomatowur], and few report
how long their labels took. The PlantEye F600 scans whole trays of pots in high-throughput platforms
[@kjaer2015laser; @galba2025legumes]. Its exports, PLY files with colour and NDVI per point, open in general
viewers, but we know of no open-source tool for labelling them. Researchers who want organ labels from these
scans must label in tools that know nothing about plants.

`pclabel` is for plant-phenotyping researchers who build training and reference data for organ
segmentation. It labels each point with an organ class (leaf, stem, ear, soil or pot, neighbour-pot
material, unknown), a plant number and a culm number within the plant, and stores hand counts of ears,
culms and plant bases as 3D markers. Every point a person edits or confirms is flagged as checked, so
unchecked model guesses are never mistaken for ground truth.

# State of the field

General editors such as CloudCompare [@cloudcompare] cut a cloud into parts with a polygon; they have no
organ classes, no plant or culm instances and no way to start from a model's labels. Editors from autonomous
driving label points by class over large outdoor scenes [@behley2019semantickitti; @sse] or draw boxes
[@sager2022labelcloud; @zimmer2019bat]; some add one-click proposals or interactive segmentation
[@arief2020sane; @kontogianni2023interactive; @ibrahim2021annotation]. Plant-specific tools exist for single
shoots: Label3DMaize segments one maize shoot from the stem out [@miao2021label3dmaize], and Eff-3DPSeg pairs
an annotator with a network that needs few labels [@luo2023eff3dpseg].

We built a new tool rather than extend one of these because four needs cut across their designs: labels
stored per point in the order of the source file, so they can be joined back to the scan; start labels from
a user's own Python model; selection that does not reach through the front leaves of a dense canopy; and
plant and culm instances and counts in the same window. A CloudCompare plug-in would be C++ and would split
clouds rather than keep a label array; the driving tools target LiDAR sequences and boxes. `pclabel` instead
builds on existing Python libraries: NumPy, SciPy and scikit-learn for the core
[@harris2020numpy; @virtanen2020scipy; @pedregosa2011sklearn], and PyVista and VTK in a Qt (PySide6) window
for display [@sullivan2019pyvista; @schroeder2006vtk; @pyside6; @pyvistaqt].

# Software design

**Core and window are separate.** Voxels, selection, edits with undo, the time log, counts and the two
correction helpers are plain NumPy code that runs without a window; the Qt window only draws and forwards
input. This made the labelling logic testable and kept it unchanged when the window was rewritten.

**Voxels for speed, points for storage.** Each scan is grouped into cubic voxels (3 mm by default). A
selection and a redraw handle voxels; an edit applies to every point inside them; each voxel is drawn with
the majority class of its points. Labels are saved per point in a compressed NumPy file together with the
point count and a SHA-1 hash of the coordinates in file order, and the loader refuses a file that does not
match its scan. The voxel size can therefore change between sessions, and new fields were added without
breaking older label files.

**Selecting what is visible.** A rectangle selects the voxels whose centres project inside it. With the
visible-only option the tool reads the depth buffer of the rendered view and keeps a voxel only if its
projected depth is not behind the nearest surface at its pixel. A rectangle drawn over a leaf selects the
leaf, not the stems behind it (\autoref{fig:window}). A polygon (lasso) uses the same test.

**A responsive window.** On a real PlantEye scan of 95 694 points (15 334 voxels), a visible-only
selection (depth-buffer read, projection and test) took about 10 ms on a laptop, and a redraw of the voxels
about 4 ms. Start labels are computed in a worker process, so a slow model never freezes the window; the
next pot is labelled in the background while the person works.

**VTK interactor styles.** Rotating the view and drawing a rectangle use two VTK interactor styles. Switching
back to rotation inside the rectangle style's own event handler freed that style while VTK was still running
it, which crashed the window on Windows. Both styles now live for the whole session and the switch happens on
the next click or key. VTK's one-letter shortcuts are muted by a no-op observer on each style rather than by
removing interactor observers, which caused intermittent start-up crashes.

**Polygon and magic wand.** The polygon uses a third interactor style whose left button is taken over by
observers, so placing corners never rotates the view; VTK does not pass a double-click to a style's press
observer, so the closing double-click is caught on the interactor. The magic wand grows, from a clicked voxel,
the connected region of shown voxels with the same label, or with a shape or colour within a tolerance of the
clicked voxel's neighbourhood; this fixed reference makes regions grow monotonically with the tolerance. A
neighbour graph built once per scan (26 ms) and a vectorised breadth-first search keep a click at 3--6 ms on
the scan of \autoref{fig:window}, and under 0.2 s for a region spanning a cloud of 300 000 points.

**Plug-ins with provenance.** Readers, start-label models and plant/culm number proposers are plug-ins
(entry points or `module:function` strings). A start-label plug-in is a factory that takes a model path and
returns a function from a scan to one class code per point. The cache of its output records the plug-in, the
model path and the model file's SHA-1; a cache is reused only if these match, and the same fields are written
to the pot's time log. No trained model ships with `pclabel`: users plug in their own, and a rule-based
example is included.

**Human-in-the-loop helpers.** *Follow correction* grows a class correction through neighbouring voxels that
carry the same wrong label and have a similar local shape. *Learn* trains a small random forest
[@breiman2001rf] on the checked voxels of the open scan and proposes new classes for unchecked voxels. Both
only select or propose; the person confirms or undoes.

**Instances and counts.** Plant and culm numbers can be typed or proposed by a plug-in; proposals stay faded
and unreviewed until confirmed, and reviewed numbers are never overwritten. A click while counting places a
marker on the visible surface; a count kind can be marked complete, so a pot with few ears is not mistaken
for an unfinished one.

**Time log.** Every action is appended to a JSON-lines log. Active time is the sum of gaps between logged
actions, each capped at 60 s. Rotations are not logged (selections are, from version 0.2), so the measure is a
convention and a lower bound on the time spent looking at a scan.

**Testing without a display.** The window runs on Qt's off-screen platform with an off-screen VTK render
window, so the tests drive real mouse drags through VTK's event path on machines without a display. A
built-in self-test (`pclabel --selftest`) and a synthetic demo project (`pclabel --demo`) let a new user
check an installation without scanner data.

![The `pclabel` window on a PlantEye F600 scan of a wheat pot (95 694 points in 15 334 voxels of 3 mm):
scan browser (left), keys and colour legend (right); voxels coloured by class (green leaf, blue stem, orange
ear); red spheres are ear markers.\label{fig:window}](window.png)

A typical session:

```bash
pip install -e ".[gui,las]"
pclabel --selftest
pclabel scans/ --prelabel mypkg.models:factory --model models/v2.joblib
```

# Research impact statement

`pclabel` was used to label 42 PlantEye F600 scans of 22 multi-plant wheat pots in a glasshouse experiment.
A fully checked scan of about 100 000 points took a median of 7 min of active time, and 96.7 % of the final
leaf, stem and ear points in those scans kept their start label, so most of the work was spent on the few
regions the model got wrong. These labels are the training and reference data of companion work in
preparation on organ classification and ear counting in multi-plant pots. Labelling of a further 20 pots is
under way, in which start labels from two models are assigned at random to measure the time saved by better
start labels and their influence on the final labels; the time log and model provenance were designed for
this. The scan-level logs, the label format and the plug-in interfaces are documented, so other groups with
PlantEye or other scanners can produce comparable labels and timing records.

# AI usage disclosure

<!-- TODO (author): confirm the tools, model versions and scope, and the review statement below. -->
Generative AI was used in the development of `pclabel` and in this paper. Claude Code (Anthropic; model
Claude Opus 5.5) was used for code generation, refactoring, writing tests and documentation, and for drafting
and copy-editing the paper text. The author framed the problem, made the design decisions (voxel labelling,
visible-only selection, plug-in and provenance design, time-log rules), used the tool on real scans, and
reviewed, edited and validated all AI-assisted code and text; the test suite and the built-in self-test were
run on every change.

# Acknowledgements

Plants were grown and phenotyped in the University of Western Australia Node of the Australian Plant Phenomics Network (APPN), using its PlantEye F600 (Phenospex) scanning platform. The APPN is a National Collaborative Research Infrastructure Strategy (NCRIS) initiative funded by the Commonwealth Government, the Western Australian Government and UWA. We thank InterGrain for providing the seed of wheat cv. Kestrel in kind.
This research did not receive any specific grant from funding agencies in the public, commercial, or not-for-profit sectors.

# References
