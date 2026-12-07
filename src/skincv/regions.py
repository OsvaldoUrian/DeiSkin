"""Analisis per area wajah: deteksi wajah, potong dahi & kedua pipi, ensemble DeiSkin, aturan kesimpulan."""
from __future__ import annotations

import os
from typing import Callable

import numpy as np
from PIL import Image

from . import CLASS_NAMES

# (nama, cx, cy, ukuran) relatif terhadap kotak wajah (x, y, w, h); ukuran = sisi persegi / lebar wajah
REGIONS = [
    ("Dahi", 0.50, 0.21, 0.24),
    ("Pipi kiri", 0.26, 0.62, 0.24),
    ("Pipi kanan", 0.74, 0.62, 0.24),
]
T_ZONE = {"Dahi"}
INPUT_SIZE = 224


def detect_face(img_rgb: np.ndarray):
    """Kotak wajah terbesar (x, y, w, h) dengan Haar cascade OpenCV, atau None."""
    import cv2

    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    cascade = cv2.CascadeClassifier(os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml"))
    min_side = max(60, int(min(gray.shape) * 0.15))
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=6, minSize=(min_side, min_side))
    if len(faces) == 0:
        return None
    return tuple(int(v) for v in max(faces, key=lambda f: f[2] * f[3]))


def crop_regions(img: Image.Image, face) -> list[tuple[str, Image.Image]]:
    x, y, w, h = face
    out = []
    for name, cx, cy, size in REGIONS:
        s = max(int(size * w), 8)
        left, top = int(x + cx * w - s / 2), int(y + cy * h - s / 2)
        box = (max(left, 0), max(top, 0), min(left + s, img.width), min(top + s, img.height))
        out.append((name, img.crop(box)))
    return out


def region_boxes(img: Image.Image, face) -> list[tuple[str, tuple[int, int, int, int]]]:
    x, y, w, h = face
    boxes = []
    for name, cx, cy, size in REGIONS:
        s = max(int(size * w), 8)
        left, top = int(x + cx * w - s / 2), int(y + cy * h - s / 2)
        boxes.append((name, (max(left, 0), max(top, 0), min(left + s, img.width), min(top + s, img.height))))
    return boxes


def center_square(img: Image.Image) -> Image.Image:
    s = min(img.size)
    left, top = (img.width - s) // 2, (img.height - s) // 2
    return img.crop((left, top, left + s, top + s))


def conclude(names, probs) -> tuple[str, str]:
    """Combination bila dahi Oily dan kedua pipi Normal/Dry; selain itu voting mayoritas;
    jika tidak ada mayoritas, kelas dengan rata-rata probabilitas tertinggi."""
    probs = np.asarray(probs)
    labels = [CLASS_NAMES[int(p.argmax())] for p in probs]
    tz = [l for n, l in zip(names, labels) if n in T_ZONE]
    cheeks = [l for n, l in zip(names, labels) if n not in T_ZONE]
    if tz and all(t == "Oily" for t in tz) and cheeks and all(c in ("Normal", "Dry") for c in cheeks):
        return "Combination", "dahi berminyak, pipi normal/kering"
    vals, counts = np.unique(labels, return_counts=True)
    if counts.max() > 1:
        return str(vals[counts.argmax()]), f"voting mayoritas ({counts.max()}/{len(labels)} area)"
    return CLASS_NAMES[int(probs.mean(0).argmax())], "tidak ada mayoritas; rata-rata probabilitas tertinggi"


def load_ensemble(run_dir: str) -> Callable[[list[Image.Image]], np.ndarray]:
    """Prediktor ensemble 5 model fold DeiSkin: list citra PIL → probabilitas (n, 5)."""
    import torch

    from .data import get_transforms
    from .models import build_model

    models = []
    for k in range(5):
        m = build_model("deit_linear", pretrained=False)
        m.load_state_dict(torch.load(os.path.join(run_dir, "runs", "deit_linear", f"fold{k}", "best.pth"),
                                     map_location="cpu", weights_only=True))
        models.append(m.eval())
    tf = get_transforms(False)

    @torch.no_grad()
    def predict(images):
        x = torch.stack([tf(im.convert("RGB").resize((INPUT_SIZE, INPUT_SIZE), Image.BICUBIC)) for im in images])
        return np.mean([torch.softmax(m(x), 1).numpy() for m in models], axis=0)

    return predict
