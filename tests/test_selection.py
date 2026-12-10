"""Polygon (lasso) selection and the magic wand, without a window."""
import json
import time

import numpy as np
import pytest

from pclabel.app import LabelApp, open_session
from pclabel.core import NeighbourGraph, points_in_polygon, polygon_select, similar_to
from pclabel.label_io import SEMANTIC

from test_app import FlatView, make_app


# -- point in polygon ------------------------------------------------------------------------
def test_points_in_polygon_square_triangle_and_concave():
    pts = np.array([[5, 5], [15, 5], [5, 15], [-1, 5], [2, 8]], float)
    square = [(0, 0), (10, 0), (10, 10), (0, 10)]
    assert points_in_polygon(pts, square).tolist() == [True, False, False, False, True]
    tri = [(0, 0), (10, 0), (0, 10)]
    assert points_in_polygon(np.array([[2, 2], [8, 8]]), tri).tolist() == [True, False]
    ell = [(0, 0), (10, 0), (10, 4), (4, 4), (4, 10), (0, 10)]          # an L: the notch is outside
    assert points_in_polygon(np.array([[2, 8], [8, 2], [8, 8]]), ell).tolist() == [True, True, False]
    assert not points_in_polygon(pts, square[:2]).any()                  # < 3 corners: nothing


def test_points_in_polygon_matches_matplotlib():
    path = pytest.importorskip("matplotlib.path")
    rng = np.random.default_rng(3)
    ang = np.sort(rng.uniform(0, 2 * np.pi, 12))
    rad = rng.uniform(20, 50, 12)
    poly = np.column_stack([50 + rad * np.cos(ang), 50 + rad * np.sin(ang)])   # star-shaped, concave
    pts = rng.uniform(0, 100, (5000, 2))
    ours = points_in_polygon(pts, poly)
    ref = path.Path(poly).contains_points(pts)
    assert (ours != ref).sum() <= 2                     # only points on an edge may differ


def test_polygon_select_with_occlusion_and_candidates():
    xy = np.array([[10.0, 10.0], [10.2, 10.1], [50.0, 50.0], [30.0, 5.0]])
    depth = np.array([0.30, 0.60, 0.30, 0.2])
    tri = [(0, 0), (40, 0), (0, 40)]
    assert polygon_select(xy, depth, tri).tolist() == [0, 1, 3]
    zbuf = np.ones((64, 64))
    zbuf[10, 10] = 0.30                                 # a nearer surface at that pixel hides point 1
    assert polygon_select(xy, depth, tri, zbuffer=zbuf).tolist() == [0, 3]
    assert polygon_select(xy, depth, tri, candidates=np.array([1, 2])).tolist() == [1]
    assert polygon_select(xy, depth, tri[:2]).tolist() == []


def test_app_polygon_adds_removes_respects_visible_only_and_logs(tmp_path):
    app = make_app(tmp_path)
    left = app.xyz[:, 0] < 0
    n = app.select_polygon([(0, 0), (50, 0), (50, 100), (0, 100)])
    assert n == left.sum() and np.array_equal(app.selected, left)
    lower_left = left & (app.xyz[:, 1] < 0)
    app.select_polygon([(0, 0), (50, 0), (50, 50), (0, 50)], remove=True)
    assert np.array_equal(app.selected, left & ~lower_left)
    assert app.select_polygon([(0, 0), (50, 0)]) == 0 and "3 corners" in app.message

    class Occluded(FlatView):
        def zbuffer(self, w, h):
            return np.zeros((h, w))

    occ = make_app(tmp_path / "occ", view=Occluded())
    box = [(0, 0), (100, 0), (100, 100), (0, 100)]
    assert occ.select_polygon(box) == 0
    occ.toggle_visible_only()
    assert occ.select_polygon(box) == occ.vox.n
    events = [json.loads(x) for x in app.s.log_path.read_text().splitlines()]
    sel = [e for e in events if e["event"] == "select"]
    assert [(e["tool"], e["mode"], e["n_voxels"]) for e in sel] == [
        ("polygon", "add", int(left.sum())), ("polygon", "remove", int(lower_left.sum()))]
    assert sel[0]["corners"] == 4


# -- magic wand ------------------------------------------------------------------------------------
def scene(tmp_path, rgb=True):
    """A soil plate (3 mm grid) with a vertical stem rising from its middle, and a separate leaf.

    Classes: plate = soil, stem = stem, leaf = leaf. Colours: left half of the plate red, right
    half green, stem blue, leaf green.
    """
    g = np.arange(0, 93, 3.0)
    px, py = np.meshgrid(g, g)
    plate = np.column_stack([px.ravel(), py.ravel(), np.zeros(px.size)])
    stem = np.column_stack([np.full(50, 45.0), np.full(50, 45.0), np.arange(1, 51) * 3.0])
    lx, lz = np.meshgrid(np.arange(0, 30, 3.0), np.arange(60, 90, 3.0))
    leaf = np.column_stack([300 + lx.ravel(), np.full(lx.size, 30.0), lz.ravel()])
    xyz = np.vstack([plate, stem, leaf]) + 0.5            # away from voxel borders
    labels = np.concatenate([np.full(len(plate), SEMANTIC["soil"]), np.full(len(stem), SEMANTIC["stem"]),
                             np.full(len(leaf), SEMANTIC["leaf"])]).astype(np.int8)
    col = np.concatenate([np.where(plate[:, :1] < 45, [[200, 0, 0]], [[0, 200, 0]]),
                          np.tile([0, 0, 200], (len(stem), 1)), np.tile([0, 200, 0], (len(leaf), 1))])
    path = tmp_path / "labels" / "wand.npz"
    s = open_session(xyz, path, "wand", lambda: labels)
    app = LabelApp(xyz, s, path, voxel_mm=3.0, view=FlatView(), rgb=col if rgb else None)
    parts = dict(plate=np.arange(len(plate)), stem=len(plate) + np.arange(len(stem)),
                 leaf=len(plate) + len(stem) + np.arange(len(leaf)))
    vox = {k: np.unique(app.vox.point_voxel[v]) for k, v in parts.items()}
    return app, vox


def test_neighbour_graph_grow_stays_connected():
    c = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [10, 0, 0], [11, 0, 0]], float)
    g = NeighbourGraph(c, 1.5)
    assert g.grow(0, np.ones(5, bool)).tolist() == [0, 1, 2]
    assert g.grow(0, np.array([1, 0, 1, 1, 1], bool)).tolist() == [0]     # the gap breaks the chain
    assert g.grow(4, np.ones(5, bool)).tolist() == [3, 4]
    assert sorted(g.neighbours([1]).tolist()) == [0, 2]


def test_similar_to_metrics():
    v = np.array([[0.0, 0.0], [0.1, 0.0], [0.1, 0.3]])
    assert similar_to(v, [0, 0], 0.1).tolist() == [True, True, False]
    assert similar_to(v, [0, 0], 0.08, metric="rms").tolist() == [True, True, False]


def test_wand_label_mode_grows_same_class_connected_only(tmp_path):
    app, vox = scene(tmp_path)
    app.start_wand()
    assert app.wand and app.wand_mode == "label" and "magic wand" in app.mode_text()
    n = app.wand_select(int(vox["plate"][0]))
    assert n == len(vox["plate"]) and np.array_equal(np.flatnonzero(app.selected), np.sort(vox["plate"]))
    app.clear()
    app.wand = True
    app.wand_select(int(vox["stem"][-1]))
    assert np.array_equal(np.flatnonzero(app.selected), np.sort(vox["stem"]))   # stops at the soil
    app.selected[:] = False
    app.wand_select(int(vox["leaf"][0]))                   # same class elsewhere is not connected
    assert np.array_equal(np.flatnonzero(app.selected), np.sort(vox["leaf"]))


def test_wand_label_mode_uses_plant_numbers_in_plant_view(tmp_path):
    app, vox = scene(tmp_path)
    pts = app.vox.points_of(vox["stem"][:25])
    app.s.set_plant(pts, 1)
    app.s.set_plant(app.vox.points_of(vox["stem"][25:]), 2)
    app.set_colour("plant")
    app.wand = True
    app.wand_select(int(vox["stem"][0]))
    assert np.array_equal(np.flatnonzero(app.selected), np.sort(vox["stem"][:25]))
    assert app.wand_text() == "same plant number"
    app.set_colour("class")
    app.selected[:] = False
    app.wand_select(int(vox["stem"][0]))
    assert app.selected.sum() == len(vox["stem"])


def test_wand_shape_mode_separates_plate_from_stem(tmp_path):
    app, vox = scene(tmp_path)
    app.wand = True
    app.wand_mode = "shape"
    pl, c = vox["plate"], app.vox.centres
    inner = int(pl[np.argmin(np.hypot(c[pl, 0] - 20, c[pl, 1] - 20))])   # plate edges have other shapes
    app.wand_select(inner)
    sel = app.selected
    top_of_stem = vox["stem"][15:]
    assert sel[pl].mean() > 0.7 and not sel[top_of_stem].any()
    app.selected[:] = False
    app.wand_select(int(vox["stem"][-5]))
    assert app.selected[top_of_stem].mean() > 0.8 and app.selected[vox["plate"]].mean() < 0.1


def test_wand_colour_mode(tmp_path):
    app, vox = scene(tmp_path)
    app.wand = True
    app.wand_mode = "colour"
    red = vox["plate"][app.vox.centres[vox["plate"], 0] < 45]
    app.wand_select(int(red[0]))
    assert np.array_equal(np.flatnonzero(app.selected), np.sort(red))
    app.wand_tol["colour"] = 1.0                              # everything connected
    app.selected[:] = False
    app.wand_select(int(red[0]))
    assert app.selected.sum() == len(vox["plate"]) + len(vox["stem"])
    plain, _ = scene(tmp_path / "plain", rgb=False)            # no colour: the mode is skipped
    plain.wand_mode = "shape"
    plain.cycle_wand_mode()
    assert plain.wand_mode == "label"


@pytest.mark.parametrize("mode", ["shape", "colour"])
def test_wand_bigger_tolerance_never_selects_fewer(tmp_path, mode):
    app, vox = scene(tmp_path)
    app.wand = True
    app.wand_mode = mode
    rng = np.random.default_rng(0)
    for seed in rng.choice(app.vox.n, 6, replace=False):
        prev = set()
        for tol in np.geomspace(0.005, 2.0, 25):
            app.wand_tol[mode] = tol
            region = set(app.wand_region(int(seed)).tolist())
            assert prev <= region, (mode, seed, tol)
            assert int(seed) in region
            prev = region


def test_wand_remove_hidden_voxels_regrow_and_log(tmp_path):
    app, vox = scene(tmp_path)
    app.wand = True
    app.select_all_shown()
    app.wand_select(int(vox["stem"][0]), remove=True)        # shift-click: removes the region
    assert not app.selected[vox["stem"]].any() and app.selected[vox["plate"]].all()
    app.selected[:] = False
    app.z_cut = 60.0                                         # the height cut hides the top of the stem
    app.wand_select(int(vox["stem"][0]))
    assert np.array_equal(np.flatnonzero(app.selected), np.sort(vox["stem"][app.z[vox["stem"]] <= 60]))
    app.reset_cut()
    app.hide_leaves = True                                   # hidden classes are never grown into
    app.selected[:] = False
    app.wand_mode = "colour"
    app.wand_tol["colour"] = 1.0
    app.wand_select(int(vox["plate"][0]))
    assert not app.selected[vox["leaf"]].any()
    app.hide_leaves = False
    # a tolerance key re-grows the last click (the selection is still its result)
    app.wand_tol["colour"] = 0.1
    app.selected[:] = False
    app.wand_select(int(vox["plate"][0]))
    small = int(app.selected.sum())
    app.wand_tolerance(1.25 ** 12)
    assert app.wand_tol["colour"] == pytest.approx(0.1 * 1.25 ** 12)
    assert int(app.selected.sum()) > small
    app.wand_tolerance(1 / 1.25 ** 12)
    assert int(app.selected.sum()) == small                   # back: the earlier result, not a union
    app.digit(1)                                             # an edit: the next tolerance key re-grows nothing
    app.wand_tolerance(1.25)
    assert app.selected.sum() == 0
    events = [json.loads(x) for x in app.s.log_path.read_text().splitlines()]
    sel = [e for e in events if e["event"] == "select"]
    assert sel[0]["tool"] == "all" and sel[1]["tool"] == "wand" and sel[1]["mode"] == "remove"
    assert sel[1]["similar"] == "label" and sel[1]["tol"] is None and sel[1]["ms"] >= 0
    colour = [e for e in sel if e["tool"] == "wand" and e["similar"] == "colour"]
    assert colour and all(e["tol"] > 0 for e in colour)


def test_wand_and_counting_exclude_each_other_and_esc_stops(tmp_path):
    app, vox = scene(tmp_path)
    app.start_wand()
    app.start_counting("ear")
    assert not app.wand and app.marking == "ear"
    app.start_wand()
    assert app.wand and app.marking is None
    app.clear()
    assert not app.wand
    app.wand_mode = "label"
    app.wand_tolerance(2.0)
    assert "no tolerance" in app.message


def test_follow_is_logged(tmp_path):
    app, vox = scene(tmp_path)
    app.selected[vox["stem"][:3]] = True
    app.digit(1)                                             # stem -> leaf: something to follow
    app.follow_fix()
    events = [json.loads(x) for x in app.s.log_path.read_text().splitlines()]
    follow = [e for e in events if e["event"] == "follow"]
    assert len(follow) == 1 and follow[0]["n_voxels"] == int(app.selected.sum())


def test_wand_is_fast_on_a_large_scan(tmp_path):
    """About 50k voxels: once the graph and features are cached, a click grows in well under 0.5 s."""
    rng = np.random.default_rng(0)
    n = 300_000
    t = rng.uniform(0, 1, n)                                 # a hundred thin leaf-like ribbons
    k = rng.integers(0, 100, n)
    ang = k * 2.4
    xyz = np.column_stack([150 * np.cos(ang) * t + rng.normal(0, 3, n) * np.sin(ang),
                           150 * np.sin(ang) * t + rng.normal(0, 3, n) * np.cos(ang),
                           600 * t + 40 * np.sin(k) + rng.normal(0, 0.5, n)])
    path = tmp_path / "big.npz"
    s = open_session(xyz, path, "big", lambda: np.zeros(n, np.int8))
    app = LabelApp(xyz, s, path, voxel_mm=3.0, view=FlatView())
    assert 20_000 < app.vox.n < 120_000
    app.wand_mode = "shape"
    app.start_wand()                                         # builds the graph and the features
    times = []
    for seed in rng.choice(app.vox.n, 5, replace=False):
        t0 = time.perf_counter()
        app.selected[:] = False
        app.wand_select(int(seed))
        times.append(time.perf_counter() - t0)
    assert np.median(times) < 0.5, times
