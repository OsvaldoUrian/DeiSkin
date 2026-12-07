from PIL import ImageOps

from conftest import random_image
from skincv.grouping import find_groups


def _save(img, path):
    img.save(path, quality=90)
    return str(path)


def test_mirror_pair_grouped(tmp_path):
    a = random_image(1)
    pa = _save(a, tmp_path / "a.jpg")
    pb = _save(ImageOps.mirror(a), tmp_path / "b.jpg")
    g = find_groups([pa, pb])
    assert g[0] == g[1]


def test_distinct_images_separate(tmp_path):
    pa = _save(random_image(1), tmp_path / "a.jpg")
    pb = _save(random_image(2), tmp_path / "b.jpg")
    g = find_groups([pa, pb])
    assert g[0] != g[1]


def test_three_member_group_and_ids(tmp_path):
    a = random_image(3)
    pa = _save(a, tmp_path / "a.jpg")
    pb = _save(ImageOps.mirror(a), tmp_path / "b.jpg")
    pc = _save(a, tmp_path / "c.jpg")  # identical to a, mirror of b
    pd = _save(random_image(4), tmp_path / "d.jpg")
    g = find_groups([pa, pb, pc, pd])
    assert g[0] == g[1] == g[2]
    assert g[3] != g[0]
    assert g[0] == 0  # id = index of first member
