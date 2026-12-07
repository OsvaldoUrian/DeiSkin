import os

from PIL import Image, JpegImagePlugin

from conftest import random_image
from skincv.data import scan_dataset
from skincv.harmonize import harmonize_dataset


def _all_files(root):
    for dp, _, fs in os.walk(root):
        for f in fs:
            yield os.path.join(dp, f)


def test_sizes_and_quality(synth_root, tmp_path):
    dst = str(tmp_path / "harm")
    n = harmonize_dataset(synth_root, dst)
    files = list(_all_files(dst))
    assert n == len(files) == 100
    for p in files:
        with Image.open(p) as im:
            assert im.format == "JPEG"
            assert im.size == (150, 150)
            assert im.quantization[0][0] == 8  # quality 75 luma DC
            assert JpegImagePlugin.get_sampling(im) == 2  # 4:2:0


def test_same_relpaths(synth_root, tmp_path):
    dst = str(tmp_path / "harm")
    harmonize_dataset(synth_root, dst)
    assert list(scan_dataset(dst).relpath) == list(scan_dataset(synth_root).relpath)


def test_rgba_input_ok(tmp_path):
    src = tmp_path / "src" / "train" / "Dry"
    src.mkdir(parents=True)
    random_image(5, size=300, mode="RGBA").save(src / "x.jpg", format="PNG")  # PNG bytes, .jpg name
    dst = str(tmp_path / "harm")
    assert harmonize_dataset(str(tmp_path / "src"), dst) == 1
    with Image.open(os.path.join(dst, "train", "Dry", "x.jpg")) as im:
        assert im.mode == "RGB" and im.format == "JPEG"


def test_skip_when_done(synth_root, tmp_path):
    dst = str(tmp_path / "harm")
    harmonize_dataset(synth_root, dst)
    p = next(_all_files(dst))
    mtime = os.path.getmtime(p)
    harmonize_dataset(synth_root, dst)
    assert os.path.getmtime(p) == mtime
