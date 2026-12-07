"""Demo per-area: deteksi wajah → potong 3 area kulit (dahi, pipi kiri, pipi kanan) → DeiSkin (ensemble 5 fold).

python scripts/region_demo.py --image <foto.jpg> [--out hasil/region_demo]
python scripts/region_demo.py --pick <folder foto> ...   (ambil foto pertama yang wajahnya terdeteksi)
Versi cepat: deteksi wajah Haar cascade (OpenCV) + area proporsional terhadap kotak wajah.
"""
import argparse
import glob
import os
import sys

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from skincv import CLASS_NAMES  # noqa: E402
from skincv.data import get_transforms  # noqa: E402
from skincv.models import build_model  # noqa: E402

# (nama, cx, cy, ukuran) relatif terhadap kotak wajah (x, y, w, h); ukuran = sisi persegi / lebar wajah
REGIONS = [  # 3 area: dahi, pipi kiri, pipi kanan
    ("Dahi", 0.50, 0.21, 0.24),
    ("Pipi kiri", 0.26, 0.62, 0.24),
    ("Pipi kanan", 0.74, 0.62, 0.24),
]
T_ZONE = {"Dahi"}  # satu-satunya area T-zone yang dipotong
COLORS = {"Combination": "#E67E22", "Dry": "#C0392B", "Normal": "#27AE60", "Oily": "#2980B9",
          "Sensitive": "#8E44AD"}


def detect_face(img_rgb):
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    cascade = cv2.CascadeClassifier(os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml"))
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=6, minSize=(120, 120))
    if len(faces) == 0:
        return None
    return max(faces, key=lambda f: f[2] * f[3])


def load_models():
    models = []
    for k in range(5):
        m = build_model("deit_linear", pretrained=False)
        m.load_state_dict(torch.load(os.path.join(ROOT, "hasil", "kaggle_run1", "runs", "deit_linear", f"fold{k}",
                                                  "best.pth"), map_location="cpu", weights_only=True))
        models.append(m.eval())
    return models


@torch.no_grad()
def classify(models, crops):
    x = torch.stack([get_transforms(False)(c) for c in crops])
    return np.mean([torch.softmax(m(x), 1).numpy() for m in models], axis=0)


def conclude(labels, probs):
    """Combination bila dahi Oily dan kedua pipi Normal/Dry; selain itu voting mayoritas.
    Jika semua area berbeda (tidak ada mayoritas), pakai kelas dengan rata-rata probabilitas tertinggi."""
    tz = [l for n, l in labels if n in T_ZONE]
    cheeks = [l for n, l in labels if n not in T_ZONE]
    if tz and all(t == "Oily" for t in tz) and all(c in ("Normal", "Dry") for c in cheeks):
        return "Combination", "dahi berminyak, pipi normal/kering"
    vals, counts = np.unique([l for _, l in labels], return_counts=True)
    if counts.max() > 1:
        return vals[counts.argmax()], f"voting mayoritas ({counts.max()}/{len(labels)} area)"
    mean = np.asarray(probs).mean(0)
    return CLASS_NAMES[int(mean.argmax())], "tidak ada mayoritas; rata-rata probabilitas tertinggi"


def run(path, models, out_dir):
    img = Image.open(path).convert("RGB")
    face = detect_face(np.asarray(img))
    if face is None:
        return None
    x, y, w, h = map(int, face)
    crops, boxes = [], []
    for name, cx, cy, size in REGIONS:
        s = int(size * w)
        left, top = int(x + cx * w - s / 2), int(y + cy * h - s / 2)
        box = (max(left, 0), max(top, 0), min(left + s, img.width), min(top + s, img.height))
        crops.append(img.crop(box))
        boxes.append((name, box))
    probs = classify(models, crops)
    labels = [(n, CLASS_NAMES[int(p.argmax())]) for (n, _), p in zip(boxes, probs)]
    verdict, reason = conclude(labels, probs)

    ann = img.copy()
    d = ImageDraw.Draw(ann)
    try:
        font = ImageFont.truetype("arialbd.ttf", max(12, w // 22))
        big = ImageFont.truetype("arialbd.ttf", max(13, img.width // 34))
    except OSError:
        font = big = ImageFont.load_default()
    d.rectangle((x, y, x + w, y + h), outline="white", width=2)
    lines = []
    for (name, box), p in zip(boxes, probs):
        lab = CLASS_NAMES[int(p.argmax())]
        col = COLORS[lab]
        d.rectangle(box, outline=col, width=3)
        txt = f"{name}: {lab} {p.max() * 100:.0f}%"
        tw = d.textlength(txt, font=font)
        below = name.startswith("Pipi")  # label pipi di bawah kotak agar tidak bertumpuk dengan hidung
        ty = box[3] if below else box[1] - font.size - 6
        d.rectangle((box[0], ty, box[0] + tw + 8, ty + font.size + 6), fill=col)
        d.text((box[0] + 4, ty + 2), txt, fill="white", font=font)
        lines.append(f"  {name:<10} → {lab:<11} {p.max() * 100:5.1f}%   "
                     + "  ".join(f"{c[:4]} {v * 100:4.1f}" for c, v in zip(CLASS_NAMES, p)))
    banner = f"Kesimpulan: {verdict.upper()}  ({reason})"
    d.rectangle((0, img.height - big.size - 16, img.width, img.height), fill=(0, 0, 0))
    d.text((10, img.height - big.size - 10), banner, fill="white", font=big)

    os.makedirs(out_dir, exist_ok=True)
    name = os.path.splitext(os.path.basename(path))[0][:40]
    side = Image.new("RGB", (img.width * 2, img.height), "white")
    side.paste(img, (0, 0))
    side.paste(ann, (img.width, 0))
    out = os.path.join(out_dir, f"{name}_annotated.png")
    side.save(out)
    crop_strip = Image.new("RGB", (len(crops) * 224, 224 + 30), "white")
    ds = ImageDraw.Draw(crop_strip)
    for i, (c, (n, lab)) in enumerate(zip(crops, labels)):
        crop_strip.paste(c.resize((224, 224)), (i * 224, 30))
        ds.text((i * 224 + 6, 6), f"{n}: {lab}", fill="black", font=font)
    crop_strip.save(os.path.join(out_dir, f"{name}_crops.png"))
    return out, lines, verdict, reason


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image")
    ap.add_argument("--pick")
    ap.add_argument("--out", default=os.path.join(ROOT, "hasil", "region_demo"))
    a = ap.parse_args()
    models = load_models()
    paths = [a.image] if a.image else sorted(glob.glob(os.path.join(a.pick, "*.jpg")))
    for p in paths:
        r = run(p, models, a.out)
        if r is None:
            continue
        out, lines, verdict, reason = r
        print("Foto      :", os.path.relpath(p, a.pick) if a.pick else p)
        print("Label asli:", os.path.basename(os.path.dirname(p)))
        print("\n".join(lines))
        print(f"Kesimpulan: {verdict} ({reason})")
        print("Gambar    :", out)
        break
    else:
        print("Tidak ada wajah terdeteksi.")


if __name__ == "__main__":
    main()
