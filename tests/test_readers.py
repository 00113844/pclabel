"""Readers on small synthetic clouds: PLY (binary and ascii), XYZ text, NPZ, LAS, PlantEye zips."""
import io
import zipfile

import numpy as np
import pytest

from pclabel import readers
from pclabel.readers import Item, Reader, register_reader
from pclabel.readers.ply import parse_ply, write_ply
from pclabel.scan import Scan


@pytest.mark.parametrize("binary", [True, False])
def test_ply_round_trip(tmp_path, cloud, binary):
    xyz, rgb = cloud
    path = tmp_path / "plant.ply"
    write_ply(path, xyz, rgb, extra={"ndvi": np.linspace(-1, 1, len(xyz))}, binary=binary)
    item = readers.item_for_file(path)
    assert item.reader == "ply" and item.scan_id == "plant"
    scan = readers.load(item)
    np.testing.assert_allclose(scan.xyz, xyz.astype(np.float32), rtol=1e-6)
    np.testing.assert_allclose(scan.rgb, rgb / 255.0)
    np.testing.assert_allclose(scan.ndvi, np.linspace(-1, 1, len(xyz)), atol=1e-6)
    assert scan.source["path"] == str(path)


def test_ply_big_endian_and_faces_skipped():
    head = b"ply\nformat binary_big_endian 1.0\nelement vertex 2\nproperty float x\nproperty float y\n" \
           b"property float z\nelement face 1\nproperty list uchar int vertex_indices\nend_header\n"
    body = np.array([[1, 2, 3], [4, 5, 6]], ">f4").tobytes() + b"\x03" + np.array([0, 1, 1], ">i4").tobytes()
    verts, faces, info = parse_ply(head + body)
    assert verts["z"].tolist() == [3.0, 6.0] and faces.tolist() == [[0, 1, 1]]
    assert info["format"] == "binary_big_endian"


def test_xyz_text_with_header_and_colour(tmp_path):
    path = tmp_path / "pts.txt"
    path.write_text("x,y,z,r,g,b\n# a comment\n0,0,0,255,0,0\n1,2,3,0,255,0\n")
    scan = readers.load(readers.item_for_file(path))
    assert scan.xyz.tolist() == [[0, 0, 0], [1, 2, 3]]
    assert scan.rgb.tolist() == [[1, 0, 0], [0, 1, 0]]


def test_npz_reader_and_label_files_are_not_scans(tmp_path, cloud):
    from pclabel.label_io import save_labels
    xyz, _ = cloud
    np.savez(tmp_path / "cloud.npz", xyz=xyz)
    save_labels(tmp_path / "labels" / "cloud.npz", xyz, np.zeros(len(xyz)), np.full(len(xyz), -1),
                np.full(len(xyz), -1), np.zeros(len(xyz)))
    np.savez(tmp_path / "other_labels.npz", semantic=np.zeros(3))          # no coordinates: not a scan
    items = readers.index(tmp_path)
    assert [it.pot for it in items] == ["cloud.npz"]
    np.testing.assert_array_equal(readers.load(items[0]).xyz, xyz)


def test_las_round_trip(tmp_path, cloud):
    laspy = pytest.importorskip("laspy")
    xyz, rgb = cloud
    las = laspy.create(point_format=2, file_version="1.2")
    las.header.scales = [0.001, 0.001, 0.001]
    las.x, las.y, las.z = xyz.T
    las.red, las.green, las.blue = (rgb.astype(np.uint16) * 257).T
    las.write(tmp_path / "plot.las")
    scan = readers.load(readers.item_for_file(tmp_path / "plot.las"))
    np.testing.assert_allclose(scan.xyz, xyz, atol=1e-3)
    np.testing.assert_allclose(scan.rgb, rgb / 255.0, atol=1e-3)


def planteye_zip(folder, group="Group01", block=1360, date="2026-09-15", pots=((57, "Wheat"), (88, "Barley"))):
    """A PlantEye-style zip: one binary PLY per pot and a pots.csv."""
    folder.mkdir(parents=True, exist_ok=True)
    ts = date.replace("-", "") + "T012356"
    rows = ["group,block,pot,species,genotype,substrate,filename"]
    with zipfile.ZipFile(folder / f"{group}_{date}.zip", "w") as z:
        for k, (pot, species) in enumerate(pots):
            name = f"{block}_{ts}_pot{pot}.ply"
            buf = io.BytesIO()
            dt = [("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1"),
                  ("ndvi", "<f4")]
            v = np.zeros(50 + k, dt)
            v["x"] = np.arange(len(v)) + pot
            v["z"] = 200 + np.arange(len(v))
            v["green"] = 200
            head = ("ply\nformat binary_little_endian 1.0\ncomment PlantEye\n"
                    f"element vertex {len(v)}\n" + "".join(f"property {t} {n}\n" for n, t in
                    [("x", "float"), ("y", "float"), ("z", "float"), ("red", "uchar"), ("green", "uchar"),
                     ("blue", "uchar"), ("ndvi", "float")]) + "element face 0\n"
                    "property list uchar int vertex_index\nend_header\n")
            buf.write(head.encode() + v.tobytes())
            z.writestr(f"{group}_{date}/{name}", buf.getvalue())
            rows.append(f"1,{block},{pot},{species},X,Sand,{name}")
        z.writestr(f"{group}_{date}/pots.csv", "\n".join(rows) + "\n")


def test_planteye_folder_index_species_and_scan_ids(tmp_path):
    from pclabel.project import Project
    planteye_zip(tmp_path / "data" / "Group01_block1360")
    planteye_zip(tmp_path / "data" / "Group01_block1360", date="2026-09-29")
    planteye_zip(tmp_path / "data" / "Group02_block1361", group="Group02", block=1361, pots=((46, "Wheat"),))
    project, item = Project.for_path(tmp_path / "data" / "Group01_block1360")
    assert item is None and project.root == (tmp_path / "data").resolve()      # the folder above the group
    assert project.groups() == ["Group01_block1360", "Group02_block1361"]
    assert project.dates("Group01_block1360") == ["2026-09-15", "2026-09-29"]
    it = project.find(group="Group01_block1360", date="2026-09-15", pot=57)
    assert it.species == "Wheat" and it.scan_id == "block1360_pot57_2026-09-15"
    scan = readers.load(it)
    assert scan.n == 50 and scan.meta["species"] == "Wheat" and scan.native["block"] == 1360
    assert scan.xyz.dtype == np.float64 and scan.xyz[0, 0] == 57.0
    # Next pot: the group's pots, or with a species, that species in every group
    assert [i.pot for i in project.queue("2026-09-15", group="Group01_block1360")] == ["57", "88"]
    wheat = project.queue("2026-09-15", "wheat")
    assert [(i.group, i.pot) for i in wheat] == [("Group01_block1360", "57"), ("Group02_block1361", "46")]
    assert project.neighbour(it, 1, "Wheat").scan_id == "block1361_pot46_2026-09-15"
    assert project.neighbour(it, -1, "Wheat") is None
    barley = project.find(pot=88, date="2026-09-15")
    assert project.neighbour(barley, 1, "Wheat").pot == "46"                # not in the queue: next one after it
    zip_item = readers.item_for_file(tmp_path / "data" / "Group01_block1360" / "Group01_2026-09-29.zip")
    assert zip_item.date == "2026-09-29" and zip_item.pot == "57"


def test_custom_reader_plugin(tmp_path):
    class Dots(Reader):
        name = "dots-test"
        suffixes = (".dots",)

        def load(self, item):
            n = int(open(item.path).read())
            return Scan(np.zeros((n, 3)), item.scan_id)

    register_reader(Dots)
    try:
        (tmp_path / "a.dots").write_text("7")
        assert readers.load(readers.item_for_file(tmp_path / "a.dots")).n == 7
        assert ".dots" in readers.supported_suffixes()
    finally:
        readers._REGISTRY.pop("dots-test")


def test_unknown_suffix_is_refused(tmp_path):
    (tmp_path / "a.foo").write_text("x")
    with pytest.raises(ValueError, match="no reader"):
        readers.item_for_file(tmp_path / "a.foo")


def test_item_round_trips_as_dict():
    it = Item("planteye", "x.zip", "G", "2026-01-01", "5", "Wheat", "block1_pot5_2026-01-01")
    assert Item.from_dict(it.to_dict()) == it
