"""Uji eksternal berbasis area wajah: foto penuh vs 3 area vs 5 area (DeiSkin, ensemble 5 fold).

python scripts/run_region_external.py --ext <root roboflow>   ->  hasil/region_external/
Wajah dideteksi dengan Haar cascade (OpenCV); area proporsional terhadap kotak wajah (sama dengan region_demo).
Foto tanpa wajah terdeteksi: dilaporkan terpisah, dan pada skema per-area memakai prediksi foto penuh (fallback).
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from region_demo import classify, detect_face, load_models  # noqa: E402
from run_external import scan_external  # noqa: E402
from skincv import CLASS_NAMES  # noqa: E402
from skincv.metrics import compute_metrics  # noqa: E402

REGIONS5 = [("Dahi", 0.50, 0.21, 0.24), ("Pipi kiri", 0.26, 0.62, 0.24), ("Pipi kanan", 0.74, 0.62, 0.24),
            ("Hidung", 0.50, 0.55, 0.16), ("Dagu", 0.50, 0.97, 0.15)]
SCHEMES = {"3_area": (REGIONS5[:3], {"Dahi"}), "5_area": (REGIONS5, {"Dahi", "Hidung", "Dagu"})}


def conclude(names, probs, tzone):
    labels = [CLASS_NAMES[int(p.argmax())] for p in probs]
    tz = [l for n, l in zip(names, labels) if n in tzone]
    cheeks = [l for n, l in zip(names, labels) if n not in tzone]
    oily_tz = sum(t == "Oily" for t in tz) > len(tz) / 2  # mayoritas area T-zone berminyak
    if tz and oily_tz and all(c in ("Normal", "Dry") for c in cheeks):
        return "Combination"
    vals, counts = np.unique(labels, return_counts=True)
    if counts.max() > 1:
        return str(vals[counts.argmax()])
    return CLASS_NAMES[int(np.asarray(probs).mean(0).argmax())]


def metrics(y, pred):
    m = compute_metrics(y, pred, CLASS_NAMES)
    return dict(accuracy=round(m["accuracy"], 4), macro_f1=round(m["macro_f1"], 4),
                pred_sensitive=round(float(np.mean(np.asarray(pred) == 4)), 4),
                recall={c: round(m["per_class"][c]["recall"], 3) for c in CLASS_NAMES[:4]},
                confusion=[r for r in m["confusion"][:4]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ext", required=True)
    ap.add_argument("--out", default=os.path.join(ROOT, "hasil", "region_external"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ext = scan_external(a.ext)
    models = load_models()
    rows = []
    for i, r in ext.iterrows():
        img = Image.open(r.path).convert("RGB")
        full = classify(models, [img])[0]
        face = detect_face(np.asarray(img))
        row = dict(path=os.path.relpath(r.path, a.ext), label=int(r.label), face=face is not None,
                   pred_full=int(full.argmax()))
        if face is not None:
            x, y, w, h = map(int, face)
            crops = []
            for name, cx, cy, size in REGIONS5:
                s = int(size * w)
                left, top = int(x + cx * w - s / 2), int(y + cy * h - s / 2)
                crops.append(img.crop((max(left, 0), max(top, 0), min(left + s, img.width), min(top + s, img.height))))
            probs = classify(models, crops)
            for (name, *_), p in zip(REGIONS5, probs):
                row[f"pred_{name}"] = int(p.argmax())
            for scheme, (regs, tzone) in SCHEMES.items():
                k = len(regs)
                row[f"pred_{scheme}"] = CLASS_NAMES.index(conclude([n for n, *_ in regs], probs[:k], tzone))
        else:
            for scheme in SCHEMES:
                row[f"pred_{scheme}"] = int(full.argmax())  # fallback
        rows.append(row)
        if (i + 1) % 50 == 0:
            print(f"{i + 1}/{len(ext)} foto", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, "region_external_per_image.csv"), index=False)
    det = df[df.face]
    summary = dict(n=len(df), faces_detected=int(df.face.sum()),
                   all_images={k: metrics(df.label, df[f"pred_{k}"]) for k in ["full", "3_area", "5_area"]},
                   detected_only={k: metrics(det.label, det[f"pred_{k}"]) for k in ["full", "3_area", "5_area"]},
                   per_region_accuracy_detected={n: round(float((det[f"pred_{n}"] == det.label).mean()), 4)
                                                 for n, *_ in REGIONS5})
    json.dump(summary, open(os.path.join(a.out, "region_external_summary.json"), "w"), indent=2)
    for part in ["all_images", "detected_only"]:
        print(f"\n== {part} ==")
        for k, v in summary[part].items():
            print(f"  {k:7s} acc {v['accuracy']:.4f}  macroF1 {v['macro_f1']:.4f}  predSens {v['pred_sensitive']:.3f}"
                  f"  recall {v['recall']}")
    print("\nwajah terdeteksi:", summary["faces_detected"], "/", summary["n"])
    print("akurasi per area (wajah terdeteksi):", summary["per_region_accuracy_detected"])


if __name__ == "__main__":
    main()
