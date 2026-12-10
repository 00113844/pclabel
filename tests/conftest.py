import os

# Qt without a display: set before anything imports Qt (the window then uses its off-screen viewer)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_API", "pyside6")

import numpy as np  # noqa: E402
import pytest  # noqa: E402


@pytest.fixture
def cloud():
    rng = np.random.default_rng(0)
    xyz = rng.uniform(-50, 50, (500, 3))
    rgb = rng.integers(0, 256, (500, 3)).astype(np.uint8)
    return xyz, rgb


@pytest.fixture
def demo(tmp_path):
    from pclabel.demo import make_demo_project
    make_demo_project(tmp_path / "scans", n_pots=2, density=0.3)
    return tmp_path
