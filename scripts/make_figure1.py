"""Figure 1: one example image per class from the curated dataset.

python scripts/make_figure1.py  ->  paper/figures/Figure 1.png

Images were picked by eye from the curated archive: close-up skin patches without a library watermark
and without identifiable faces.
"""
import io
import os
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
ZIP = os.path.join(ROOT, "data", "dataset_kulit_superclean.zip")
OUT = os.path.join(ROOT, "paper", "figures", "Figure 1.png")

PICKS = {  # class -> file name inside the curated archive
    "Combination": "test/Combination/Combination_0012.jpg",
    "Dry": "train/Dry/Dry_0264.jpg",
    "Normal": "train/Normal/Normal_0442.jpg",
    "Oily": "train/Oily/Oily_0629.jpg",
    "Sensitive": "train/Sensitive/Sensitive_0925.jpg",
}


def main(picks):
    z = zipfile.ZipFile(ZIP)
    fig, axes = plt.subplots(1, 5, figsize=(12, 3.0))
    for ax, (letter, (cls, name)) in zip(axes, zip("ABCDE", picks.items())):
        im = Image.open(io.BytesIO(z.read(name))).convert("RGB")
        w, h = im.size
        ax.imshow(im.resize((448, 448), Image.LANCZOS))
        ax.set_title(f"({letter}) {cls}", fontsize=12)
        ax.set_xlabel(f"{w} × {h} px", fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(OUT, dpi=300)
    print("wrote", OUT)


if __name__ == "__main__":
    main(PICKS)
