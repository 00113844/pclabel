"""Ported from cerealpc tests/test_labeltool.py: the labelling core is unchanged."""
import json

import numpy as np

from pclabel.core import (EditSession, IDLE_CAP_S, majority, project, rect_select, summarise_log,
                          voxelize)


def test_voxelize_groups_points_and_maps_back():
    xyz = np.array([[0.1, 0.1, 0.1], [0.9, 0.2, 0.3], [5.0, 5.0, 5.0], [4.6, 4.8, 4.7]])
    vox = voxelize(xyz, 1.0)
    assert vox.n == 2
    assert vox.point_voxel[0] == vox.point_voxel[1] != vox.point_voxel[2] == vox.point_voxel[3]
    assert sorted(vox.points_of([vox.point_voxel[2]]).tolist()) == [2, 3]
    np.testing.assert_allclose(vox.centres[vox.point_voxel[0]], xyz[:2].mean(axis=0))


def test_voxelize_zero_size_is_identity():
    xyz = np.random.default_rng(0).normal(size=(7, 3))
    vox = voxelize(xyz, 0)
    assert vox.n == 7
    assert vox.points_of([3]).tolist() == [3]


def test_majority_ignores_unassigned_and_breaks_ties_low():
    values = np.array([1, 1, 0, -1, -1, 2, 0])
    point_voxel = np.array([0, 0, 0, 1, 1, 2, 2])
    out = majority(values, point_voxel, 3, n_values=3)
    assert out.tolist() == [1, -1, 0]


def test_project_identity_matrix_maps_ndc_to_pixels():
    pts = np.array([[-1.0, -1.0, -1.0], [1.0, 1.0, 1.0], [0.0, 0.0, 0.0]])
    xy, depth = project(pts, np.eye(4), 200, 100)
    np.testing.assert_allclose(xy, [[0, 0], [200, 100], [100, 50]])
    np.testing.assert_allclose(depth, [0, 1, 0.5])


def test_rect_select_and_occlusion():
    xy = np.array([[10.0, 10.0], [10.2, 10.1], [50.0, 50.0]])
    depth = np.array([0.30, 0.60, 0.30])
    assert rect_select(xy, depth, (20, 20, 0, 0)).tolist() == [0, 1]     # corner order irrelevant
    zbuf = np.ones((64, 64))
    zbuf[10, 10] = 0.30                                                  # nearer surface at that pixel
    assert rect_select(xy, depth, (0, 0, 20, 20), zbuffer=zbuf).tolist() == [0]
    assert rect_select(xy, depth, (0, 0, 60, 60), candidates=np.array([2])).tolist() == [2]


def test_session_edit_undo_and_log(tmp_path):
    t = iter(np.arange(0.0, 1000.0, 10.0))
    log = tmp_path / "scan.log.jsonl"
    s = EditSession(np.zeros(5), np.full(5, -1), np.full(5, -1), np.zeros(5), log_path=log,
                    scan_id="x", clock=lambda: next(t))
    assert s.set_class(np.array([1, 2, 2]), 1) == 2
    assert s.semantic.tolist() == [0, 1, 1, 0, 0] and s.confidence.tolist() == [0, 1, 1, 0, 0]
    s.set_plant(np.array([1]), 3)
    s.confirm(np.array([4]))
    assert s.reviewed_fraction() == 0.6
    s.undo()
    assert s.confidence[4] == 0 and s.plant_id[1] == 3
    s.undo()
    assert s.plant_id[1] == -1
    lines = [json.loads(x) for x in log.read_text().splitlines()]
    assert [x["event"] for x in lines] == ["open", "class", "plant", "confirm", "undo", "undo"]
    summary = summarise_log(log)
    assert summary["sessions"] == 1 and summary["edits"] == 3 and summary["active_s"] == 50.0


def test_active_time_caps_idle_gaps():
    times = iter([0.0, 5.0, 5.0 + 10 * IDLE_CAP_S])
    s = EditSession(np.zeros(2), np.full(2, -1), np.full(2, -1), np.zeros(2), clock=lambda: next(times))
    s.set_class(np.array([0]), 2)
    s.set_class(np.array([1]), 2)
    assert s.active_seconds() == 5.0 + IDLE_CAP_S


def test_proposed_numbers_are_unreviewed_until_confirmed_and_undoable():
    s = EditSession(np.zeros(4), np.full(4, -1), np.full(4, -1), np.zeros(4))
    s.set_plant(np.array([0]), 1)                                # typed: reviewed
    assert s.instance_checked.tolist() == [1, 0, 0, 0]
    s.propose_numbers(np.array([1, 2, 3]), np.array([2, 2, 3]), np.array([1, 2, 1]))
    assert s.plant_id.tolist() == [1, 2, 2, 3] and s.instance_checked.tolist() == [1, 0, 0, 0]
    assert s.confidence[1:].tolist() == [0, 0, 0]               # proposing reviews nothing
    s.confirm_numbers(np.array([1, 2]))
    assert s.instance_checked.tolist() == [1, 1, 1, 0]
    s.undo()
    s.undo()
    assert s.plant_id.tolist() == [1, -1, -1, -1] and s.instance_checked.tolist() == [1, 0, 0, 0]


def test_counts_click_add_remove_and_round_trip(tmp_path):
    from pclabel.core import Counts
    c = Counts(scan_id="s")
    assert c.click("ear", [0, 0, 100]) == "added"
    assert c.click("ear", [100, 0, 100]) == "added"
    assert c.click("culm", [0, 0, 100]) == "added"          # kinds are independent
    assert c.click("ear", [5, 5, 100]) == "removed"         # near the first ear: removes it
    assert c.n("ear") == 1 and c.n("culm") == 1
    c.done["ear"] = True
    c.save(tmp_path / "s.counts.json")
    d = Counts.load(tmp_path / "s.counts.json")
    assert d.n("ear") == 1 and d.done == {"ear": True, "culm": False, "plant": False}
    assert Counts.load(tmp_path / "missing.json", "x").n("plant") == 0


def _stem_and_leaf(seed=0):
    """A vertical stem (class 1) and a flat leaf (class 0), 2 mm voxels."""
    rng = np.random.default_rng(seed)
    z = rng.uniform(0, 200, 4000)
    stem = np.column_stack([rng.normal(0, 1.5, 4000), rng.normal(0, 1.5, 4000), z])
    leaf = np.column_stack([rng.uniform(10, 150, 6000), rng.uniform(-8, 8, 6000), 120 + rng.normal(0, 0.5, 6000)])
    return np.vstack([stem, leaf]), np.r_[np.full(4000, 1), np.full(6000, 0)]


def test_grow_correction_follows_the_stem_not_the_leaf():
    from pclabel.core import grow_correction, voxel_features, voxelize
    xyz, truth = _stem_and_leaf()
    vox = voxelize(xyz, 2.0)
    c = vox.centres
    feats = voxel_features(c, 2.0)
    is_stem = np.abs(c[:, 0]) < 6
    wrong = np.where(is_stem, 0, 0)                          # whole stem pre-labelled leaf
    seeds = np.flatnonzero(is_stem & (c[:, 2] > 20) & (c[:, 2] < 40))
    grown = grow_correction(c, seeds, wrong == 0, 2.0, max_mm=80, feats=feats)
    assert len(grown) > 50
    assert is_stem[grown].mean() > 0.9                       # stays on the stem
    assert c[grown, 2].max() < 40 + 85 and c[grown, 2].min() > 20 - 85


def test_relearn_fixes_unchecked_voxels_from_a_few_checked_ones():
    from pclabel.core import relearn, voxel_features, voxelize
    xyz, _ = _stem_and_leaf(1)
    vox = voxelize(xyz, 2.0)
    c = vox.centres
    truth = np.where(np.abs(c[:, 0]) < 6, 1, 0)
    labels = truth.copy()
    rng = np.random.default_rng(2)
    flip = rng.random(len(c)) < 0.3
    labels[flip] = 1 - labels[flip]                          # 30 % wrong pre-labels
    checked = rng.random(len(c)) < 0.1
    labels[checked] = truth[checked]                         # what the person checked is right
    new, changed = relearn(voxel_features(c, 2.0), labels, checked, c)
    assert not changed[checked].any()
    assert (new == truth).mean() > 0.9 > (labels == truth).mean()


def test_propose_class_keeps_points_unchecked_and_undoes():
    s = EditSession(np.zeros(5), np.full(5, -1), np.full(5, -1), np.zeros(5))
    s.propose_class(np.array([1, 2]), np.array([2, 2]))
    assert s.semantic.tolist() == [0, 2, 2, 0, 0] and s.confidence.sum() == 0
    s.undo()
    assert s.semantic.tolist() == [0] * 5
