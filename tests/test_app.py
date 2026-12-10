"""The window logic without a window (a fake view), and the file formats it writes."""
import json

import numpy as np

from pclabel.app import LabelApp, open_session
from pclabel.label_io import SEMANTIC, load_labels


class FlatView:
    """Camera looking down z: world x, y in [-1, 1] map to the whole 100 x 100 window."""

    def size(self):
        return 100, 100

    def camera_matrix(self):
        m = np.eye(4)
        m[2, 2] = 0.001                      # depth in range for every point
        return m

    def zbuffer(self, w, h):
        return np.ones((h, w))


def make_app(tmp_path, n=400, view=None, provenance=None):
    rng = np.random.default_rng(1)
    xyz = np.column_stack([rng.uniform(-0.9, 0.9, n), rng.uniform(-0.9, 0.9, n), rng.uniform(0, 100, n)])
    path = tmp_path / "labels" / "scan.npz"
    s = open_session(xyz, path, "scan", lambda: np.zeros(n, np.int8), provenance)
    return LabelApp(xyz, s, path, voxel_mm=0, view=view or FlatView())


def test_rectangle_digit_plant_and_save_round_trip(tmp_path):
    app = make_app(tmp_path, provenance={"plugin": "p:f", "model": "m.joblib", "model_sha1": "abc"})
    left = app.xyz[:, 0] < 0
    assert app.select_rect(0, 0, 50, 100) == left.sum()
    app.digit(2)                                                     # -> stem
    assert (app.s.semantic[left] == SEMANTIC["stem"]).all() and (app.s.semantic[~left] == 0).all()
    app.select_rect(50, 0, 100, 100)
    app.mode = "plant"
    app.digit(4)
    assert (app.s.plant_id[~left] == 4).all() and app.mode == "class"
    app.start_counting("ear")
    app.counts.click("ear", [0, 0, 50])
    app.counts_done()
    app.save()
    lab = load_labels(app.label_path, app.xyz)
    assert (lab["semantic"][left] == SEMANTIC["stem"]).all()
    events = [json.loads(x) for x in app.s.log_path.read_text().splitlines()]
    assert [e["event"] for e in events] == ["open", "prelabel", "select", "class", "select", "plant",
                                            "counts_done", "save"]
    sel = [e for e in events if e["event"] == "select"]          # new in 0.2: selections are logged too
    assert sel[0] == dict(t=sel[0]["t"], event="select", scan="scan", tool="rect", mode="add",
                          n_voxels=int(left.sum()))
    assert events[1]["model"] == "m.joblib" and events[1]["model_sha1"] == "abc"
    assert events[-1]["counts"] == {"ear": 1, "culm": 0, "plant": 0}
    counts = json.loads(app.count_path.read_text())
    assert counts["done"]["ear"] and counts["counts"]["ear"] == 1


def test_file_format_is_the_one_existing_labels_use(tmp_path):
    """Keys and dtypes of labels/<scan>.npz written since the first version of the tool."""
    app = make_app(tmp_path)
    app.save()
    with np.load(app.label_path) as d:
        assert sorted(d.files) == sorted(["point_index", "semantic", "plant_id", "culm_id", "confidence",
                                          "instance_checked", "n_points", "xyz_sha1"])
        assert d["semantic"].dtype == np.int8 and d["plant_id"].dtype == np.int16
        assert d["culm_id"].dtype == np.int16 and d["confidence"].dtype == np.uint8
        assert d["instance_checked"].dtype == np.uint8 and d["point_index"].dtype == np.int64
    counts = json.loads(app.count_path.read_text())
    assert set(counts) == {"scan", "counts", "done", "markers"}


def test_resume_keeps_labels_and_skips_prelabels(tmp_path):
    app = make_app(tmp_path)
    app.select_all_shown()
    app.digit(3)
    app.save()
    called = []
    s = open_session(app.xyz, app.label_path, "scan", lambda: called.append(1))
    assert not called and (s.semantic == SEMANTIC["ear"]).all() and s.reviewed_fraction() == 1.0


def test_visible_only_uses_the_depth_buffer(tmp_path):
    class Occluded(FlatView):
        def zbuffer(self, w, h):
            return np.zeros((h, w))          # a surface in front of everything

    app = make_app(tmp_path, view=Occluded())
    assert app.select_rect(0, 0, 100, 100) == 0
    app.toggle_visible_only()
    assert app.select_rect(0, 0, 100, 100) == app.vox.n


def test_mode_text_and_colour_views(tmp_path):
    app = make_app(tmp_path)
    assert app.mode_text() == ""
    app.mode = "culm"
    assert "culm number" in app.mode_text()
    app.mode = "class"
    app.start_counting("plant")
    assert "counting plants" in app.mode_text()
    assert app.colour_modes() == ["class", "plant", "culm", "checked"]       # no rgb / ndvi in this scan
    for mode in app.colour_modes():
        app.set_colour(mode)
        assert app.colours().shape == (app.vox.n, 3)


def test_propose_without_plugin_says_so(tmp_path):
    app = make_app(tmp_path)
    app.scan = object()
    app.propose_numbers()
    assert "proposer" in app.message
