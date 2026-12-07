"""Uji bias cahaya pada potongan area wajah (dahi, pipi kiri, pipi kanan) — input yang dipakai aplikasi DeiSkin.

python scripts/run_light_bias_regions.py --ext <root Roboflow>  ->  hasil/light_bias/regions_sweep.csv
Memakai foto valid+test Roboflow yang wajahnya terdeteksi (hasil/region_external/...per_image.csv).
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageEnhance

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from finetune_regions import region_crops  # noqa: E402
from run_light_bias import load_model  # noqa: E402
from skincv import CLASS_NAMES  # noqa: E402
from skincv.data import get_transforms  # noqa: E402

FACTORS = [0.7, 1.0, 1.3, 1.6]
OILY = CLASS_NAMES.index("Oily")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ext", required=True)
    ap.add_argument("--run", default=os.path.join(ROOT, "hasil", "kaggle_run1"))
    a = ap.parse_args()
    per = pd.read_csv(os.path.join(ROOT, "hasil", "region_external", "region_external_per_image.csv"))
    per = per[per.face.astype(bool)].reset_index(drop=True)
    crops, labels, regions = [], [], []
    for r in per.itertuples():
        img = Image.open(os.path.join(a.ext, r.path.replace("\\", os.sep))).convert("RGB")
        out = region_crops(img)
        if out is None:
            continue
        for name, c in out:
            crops.append(c.resize((224, 224), Image.BILINEAR))
            labels.append(int(r.label))
            regions.append(name)
    print("potongan:", len(crops), flush=True)
    models = [load_model(a.run, k) for k in range(5)]
    tf = get_transforms(False)
    rows = []
    for f in FACTORS:
        probs = 0
        with torch.no_grad():
            for m in models:
                out = []
                for s in range(0, len(crops), 32):
                    x = torch.stack([tf(ImageEnhance.Brightness(c).enhance(f)) for c in crops[s:s + 32]])
                    out.append(torch.softmax(m(x), 1).numpy())
                probs = probs + np.concatenate(out) / 5
        pred = probs.argmax(1)
        for i in range(len(crops)):
            rows.append(dict(factor=f, true_class=CLASS_NAMES[labels[i]], region=regions[i], pred=CLASS_NAMES[pred[i]]))
        print(f"faktor {f}: Oily {np.mean(pred == OILY):.3f}", flush=True)
    df = pd.DataFrame(rows)
    out = os.path.join(ROOT, "hasil", "light_bias")
    df.to_csv(os.path.join(out, "regions_sweep_raw.csv"), index=False)
    tab = df.groupby("factor").pred.value_counts(normalize=True).unstack(fill_value=0).round(4)
    tab.to_csv(os.path.join(out, "regions_sweep.csv"))
    print(tab)


if __name__ == "__main__":
    main()
