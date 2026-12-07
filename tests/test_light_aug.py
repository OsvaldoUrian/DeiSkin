import random

import numpy as np
import torch
from PIL import Image

from skincv.data import RandomGamma, get_transforms


def _img(value=128):
    return Image.fromarray(np.full((240, 240, 3), value, dtype=np.uint8))


def test_light_transform_shape():
    torch.manual_seed(0)
    random.seed(0)
    x = get_transforms(True, light=True)(_img())
    assert x.shape == (3, 224, 224)


def test_light_off_by_default_matches_old_pipeline_length():
    assert len(get_transforms(True).transforms) + 2 == len(get_transforms(True, light=True).transforms)


def test_random_gamma_changes_pixels_and_respects_p():
    random.seed(1)
    img = _img(100)
    out = RandomGamma((0.5, 0.5), p=1.0)(img)
    assert np.asarray(out).mean() > np.asarray(img).mean()  # gamma < 1 -> lebih terang
    assert RandomGamma(p=0.0)(img) is img
