import numpy as np
from PIL import Image

from skincv import CLASS_NAMES
from skincv.regions import REGIONS, center_square, conclude, crop_regions


def _p(label, conf=0.8):
    p = np.full(5, (1 - conf) / 4)
    p[CLASS_NAMES.index(label)] = conf
    return p


def test_regions_are_forehead_and_cheeks():
    assert [r[0] for r in REGIONS] == ["Dahi", "Pipi kiri", "Pipi kanan"]


def test_conclude_combination_rule():
    label, reason = conclude(["Dahi", "Pipi kiri", "Pipi kanan"], [_p("Oily"), _p("Normal"), _p("Dry")])
    assert label == "Combination" and "dahi" in reason


def test_conclude_majority():
    label, _ = conclude(["Dahi", "Pipi kiri", "Pipi kanan"], [_p("Normal"), _p("Oily"), _p("Oily")])
    assert label == "Oily"


def test_conclude_tie_uses_mean_probability():
    probs = [_p("Dry", 0.4), _p("Normal", 0.9), _p("Oily", 0.5)]
    label, reason = conclude(["Dahi", "Pipi kiri", "Pipi kanan"], probs)
    assert label == "Normal" and "rata-rata" in reason


def test_center_square():
    sq = center_square(Image.new("RGB", (300, 200)))
    assert sq.size == (200, 200)


def test_crop_regions_within_bounds():
    img = Image.new("RGB", (400, 400))
    crops = crop_regions(img, (100, 100, 200, 200))
    assert [n for n, _ in crops] == ["Dahi", "Pipi kiri", "Pipi kanan"]
    for _, c in crops:
        assert c.size[0] > 0 and c.size[1] > 0
