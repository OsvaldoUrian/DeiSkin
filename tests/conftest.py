import os
import sys

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

CLASSES = ["Combination", "Dry", "Normal", "Oily", "Sensitive"]


def random_image(seed: int, size: int = 224, mode: str = "RGB") -> Image.Image:
    rng = np.random.default_rng(seed)
    # Gradient + noise so dHash is stable but images differ per seed
    base = rng.integers(0, 256, size=(8, 8, 3), dtype=np.uint8)
    img = Image.fromarray(base).resize((size, size), Image.BICUBIC)
    return img.convert(mode)


def make_dataset(root, per_class: int = 20, n_mirror_pairs: int = 3, splits=("train", "valid", "test")):
    """Synthetic dataset laid out as <root>/<split>/<Class>/<Class>_NNNN.jpg.

    The first `n_mirror_pairs*2` images of each class are mirror pairs.
    Images are distributed round-robin over `splits`; mirror pairs stay in one split.
    """
    from PIL import ImageOps

    seed = 0
    for ci, cls in enumerate(CLASSES):
        for i in range(per_class):
            split = splits[(i // 2) % len(splits)]
            d = os.path.join(root, split, cls)
            os.makedirs(d, exist_ok=True)
            if i < n_mirror_pairs * 2 and i % 2 == 1:
                img = ImageOps.mirror(prev)
            else:
                seed += 1
                img = random_image(1000 * ci + seed)
            prev = img
            img.save(os.path.join(d, f"{cls}_{i:04d}.jpg"), quality=90)
    return root


@pytest.fixture
def synth_root(tmp_path):
    return make_dataset(str(tmp_path / "ds"))
