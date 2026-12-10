"""Ported from cerealpc tests/test_labels.py: the label file format is unchanged."""
import numpy as np
import pytest

from pclabel.label_io import load_labels, save_labels, xyz_sha1


def test_label_file_round_trip_and_hash_validation(tmp_path):
    xyz = np.array([[1, 2, 3], [4, 5, 6]], dtype=float)
    path = tmp_path / "labels.npz"
    save_labels(path, xyz, np.array([0, 2]), np.array([1, -1]),
                np.array([4, -1]), np.array([1, 0]))
    loaded = load_labels(path, xyz)
    np.testing.assert_array_equal(loaded["point_index"], [0, 1])
    np.testing.assert_array_equal(loaded["semantic"], [0, 2])
    assert loaded["xyz_sha1"].item() == xyz_sha1(xyz)
    with pytest.raises(ValueError, match="SHA-1"):
        load_labels(path, xyz + 1)


def test_label_file_rejects_wrong_point_count(tmp_path):
    xyz = np.zeros((2, 3))
    path = tmp_path / "labels.npz"
    save_labels(path, xyz, np.array([0, 0]), np.array([-1, -1]),
                np.array([-1, -1]), np.array([0, 0]))
    with pytest.raises(ValueError, match="point count"):
        load_labels(path, xyz[:1])


def test_neighbour_class_is_valid_and_not_organ_truth(tmp_path):
    import numpy as np
    from pclabel.label_io import SEMANTIC, load_labels, save_labels
    xyz = np.arange(12, dtype=float).reshape(4, 3)
    sem = np.array([0, 1, SEMANTIC["neighbour"], 2])
    save_labels(tmp_path / "n.npz", xyz, sem, np.full(4, -1), np.full(4, -1), np.ones(4))
    lab = load_labels(tmp_path / "n.npz", xyz)
    assert lab["semantic"].tolist() == sem.tolist()
    assert SEMANTIC["neighbour"] >= 3          # codes >= 3 are excluded from organ scoring


def test_instance_checked_round_trip_and_old_files(tmp_path):
    import numpy as np
    from pclabel.label_io import load_labels, save_labels
    xyz = np.array([[0.0, 0, 0], [1, 1, 1], [2, 2, 2]])
    save_labels(tmp_path / "a.npz", xyz, np.zeros(3), np.array([1, 2, -1]), np.full(3, -1), np.ones(3),
                instance_checked=np.array([1, 0, 0]))
    assert load_labels(tmp_path / "a.npz", xyz)["instance_checked"].tolist() == [1, 0, 0]
    # a file saved before the flag existed: typed plant numbers count as reviewed
    data = dict(np.load(tmp_path / "a.npz"))
    del data["instance_checked"]
    np.savez(tmp_path / "old.npz", **data)
    assert load_labels(tmp_path / "old.npz", xyz)["instance_checked"].tolist() == [1, 1, 0]
