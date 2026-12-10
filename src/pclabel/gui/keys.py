"""Every key of the tool in one table: the window's actions, the keys panel and the docs use it."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Key:
    group: str              # Select / Label / Numbers / Count / View / File
    action: str             # action id (see MainWindow.action_handlers)
    shortcuts: tuple        # Qt key sequences
    key: str                # how the key is written in the panel and the docs
    text: str               # short name (menu, toolbar)
    help: str               # one line


GROUPS = ("Select", "Label", "Numbers", "Count", "View", "File")

KEYS: tuple[Key, ...] = (
    Key("Select", "select", ("R",), "r", "Select (rectangle)", "draw one rectangle: adds the voxels in it to the selection"),
    Key("Select", "deselect", ("D",), "d", "Deselect area", "draw a rectangle: removes voxels from the selection"),
    Key("Select", "polygon", ("Q",), "q", "Select (polygon)",
        "click the corners of a polygon; Enter or a double-click closes it and adds the voxels in it"),
    Key("Select", "polygon_remove", ("Shift+Q",), "Q", "Deselect polygon",
        "draw a polygon: removes the voxels in it from the selection"),
    Key("Select", "polygon_close", ("Return", "Enter"), "Enter", "Close polygon",
        "close the polygon being drawn and select (a double-click does the same)"),
    Key("Select", "polygon_undo", ("Backspace",), "Backspace", "Remove last corner",
        "remove the last corner of the polygon being drawn"),
    Key("Select", "wand", ("W",), "w", "Magic wand",
        "click a voxel: selects the connected region like it; shift-click removes; w again stops"),
    Key("Select", "wand_mode", ("Shift+W",), "W", "Wand: similar by",
        "what the wand compares: label (class, or plant / culm number), shape, colour"),
    Key("Select", "wand_less", ("-",), "-", "Wand tolerance down", "divide the wand tolerance by 1.25"),
    Key("Select", "wand_more", ("=", "+"), "=", "Wand tolerance up", "multiply the wand tolerance by 1.25"),
    Key("Select", "select_all", ("A",), "a", "Select all shown", "select every voxel currently shown"),
    Key("Select", "clear", ("Esc",), "Esc", "Clear selection",
        "clear the selection; stop counting or the wand; cancel a polygon"),
    Key("Select", "visible_only", ("T",), "t", "Visible only", "a rectangle or polygon takes only the voxels you can see (default on)"),
    Key("Select", "follow", ("F",), "f", "Follow correction",
        "select unchecked voxels that look like the last class correction"),
    Key("Label", "digit_1", ("1",), "1", "Leaf", "set the selection to leaf (or plant/culm 1 after p/k)"),
    Key("Label", "digit_2", ("2",), "2", "Stem", "set the selection to stem"),
    Key("Label", "digit_3", ("3",), "3", "Ear", "set the selection to ear"),
    Key("Label", "digit_0", ("0",), "0", "Unknown", "set the selection to unknown (after p/k: clear the number)"),
    Key("Label", "digit_9", ("9",), "9", "Soil or pot", "set the selection to soil or pot"),
    Key("Label", "digit_8", ("8",), "8", "Neighbour pot", "set the selection to neighbour-pot plant"),
    Key("Label", "confirm", ("M",), "m", "Mark checked", "mark the selection as checked (plant/culm view: confirm numbers)"),
    Key("Label", "accept_remaining", ("Shift+M",), "M", "Accept all remaining",
        "mark every shown, unchecked voxel as checked with its current label"),
    Key("Label", "learn", ("I",), "i", "Learn from my corrections",
        "re-predict unchecked voxels from what you checked; changes are selected"),
    Key("Label", "undo", ("Z", "Ctrl+Z"), "z", "Undo", "undo the last change (up to 50)"),
    Key("Numbers", "plant_mode", ("P",), "p, 1-9", "Plant number", "then a digit: plant number of the selection (0 clears)"),
    Key("Numbers", "culm_mode", ("K",), "k, 1-9", "Culm number", "then a digit: culm number within its plant (0 clears)"),
    Key("Numbers", "next_number", ("N",), "n", "Next number", "next free plant number (culm view: next culm of its plant)"),
    Key("Numbers", "digit_4", ("4",), "4-7", "Numbers 4-7", "plant or culm numbers 4 to 7 after p or k"),
    Key("Numbers", "digit_5", ("5",), "", "", ""),
    Key("Numbers", "digit_6", ("6",), "", "", ""),
    Key("Numbers", "digit_7", ("7",), "", "", ""),
    Key("Numbers", "propose", ("U",), "u", "Propose numbers", "propose plant and culm numbers (faded until confirmed with m)"),
    Key("Count", "count_ear", ("E",), "e", "Count ears", "click each ear to place a marker; click a marker to remove it"),
    Key("Count", "count_culm", ("L",), "l", "Count culms", "click each culm"),
    Key("Count", "count_plant", ("B",), "b", "Count plant bases", "click each plant base"),
    Key("Count", "counts_done", (), "", "Counts done", "record that this kind (or every kind) is fully counted"),
    Key("View", "colour", ("C",), "c", "Colour view", "colour by class, plant, culm, checked, RGB, NDVI"),
    Key("View", "rgb", ("G",), "g", "Scanner colours", "switch between scanner colours and label colours"),
    Key("View", "hide_leaves", ("H",), "h", "Hide leaves", "hide or show leaves"),
    Key("View", "hide_done", ("V",), "v", "Hide done", "hide what is done in this view (checked / numbered)"),
    Key("View", "hide_neighbour", ("O",), "o", "Hide neighbour pot", "hide or show neighbour-pot voxels"),
    Key("View", "cut_down", ("[",), "[", "Lower height cut", "lower the height cut by 20 mm"),
    Key("View", "cut_up", ("]",), "]", "Raise height cut", "raise the height cut by 20 mm"),
    Key("View", "cut_reset", ("X",), "x", "Reset height cut", "remove the height cut"),
    Key("View", "reset_view", ("Home",), "Home", "Reset camera", "side view of the whole scan"),
    Key("File", "save", ("S", "Ctrl+S"), "s", "Save", "save labels and counts (also every 25 edits and on close)"),
    Key("File", "prev_pot", ("PgUp",), "PgUp", "Previous pot", "save, then open the previous pot"),
    Key("File", "next_pot", ("PgDown",), "PgDn", "Next pot", "save, then open the next pot"),
    Key("File", "open_file", ("Ctrl+O",), "Ctrl+O", "Open file...", "open one point-cloud file"),
    Key("File", "open_folder", ("Ctrl+Shift+O",), "Ctrl+Shift+O", "Open project folder...", "open a folder of scans"),
    Key("File", "help", ("F1",), "F1", "Keys", "show or hide the keys panel"),
)


def by_action() -> dict[str, Key]:
    return {k.action: k for k in KEYS}


def table(group: str) -> list[Key]:
    """Keys of a group as shown in the panel (rows without a key label are folded into others)."""
    return [k for k in KEYS if k.group == group and k.text]
