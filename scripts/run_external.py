"""Uji eksternal deit_linear (5 model fold + ensemble) pada dataset Roboflow 'Skin types2' (CC BY 4.0).

python scripts/run_external.py --ext <root roboflow (berisi train/valid/test)> --data <root dataset asli>
Hanya split valid + test yang dipakai (split train Roboflow berisi augmentasi). Kelas eksternal: combination,
dry, normal, oily (tanpa sensitive); prediksi 'Sensitive' dihitung salah.
Keluaran (hasil/external/): external_per_fold.csv, external_summary.json, overlap_check.json, Figure 7.png
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from skincv import CLASS_NAMES  # noqa: E402
from skincv.data import get_transforms, scan_dataset  # noqa: E402
from skincv.grouping import find_groups  # noqa: E402
from skincv.metrics import compute_metrics  # noqa: E402
from skincv.models import build_model  # noqa: E402

EXT_MAP = {"combination": 0, "dry": 1, "normal": 2, "oily": 3}
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def scan_external(root):
    rows = []
    for split in ("valid", "test"):
        sdir = os.path.join(root, split)
        if not os.path.isdir(sdir):
            continue
        for cls in sorted(os.listdir(sdir)):
            key = cls.strip().lower()
            if key not in EXT_MAP or not os.path.isdir(os.path.join(sdir, cls)):
                continue
            for f in sorted(os.listdir(os.path.join(sdir, cls))):
                if os.path.splitext(f)[1].lower() in IMG_EXT:
                    rows.append(dict(path=os.path.join(sdir, cls, f), split=split, label=EXT_MAP[key],
                                     class_name=CLASS_NAMES[EXT_MAP[key]]))
    return pd.DataFrame(rows)


def center_crop(img, frac=0.5):
    w, h = img.size
    cw, ch = int(w * frac), int(h * frac)
    left, top = (w - cw) // 2, (h - ch) // 2
    return img.crop((left, top, left + cw, top + ch))


@torch.no_grad()
def predict_probs(model, paths, crop, batch=32):
    tf = get_transforms(False)
    out = []
    for s in range(0, len(paths), batch):
        imgs = [Image.open(p).convert("RGB") for p in paths[s:s + batch]]
        if crop:
            imgs = [center_crop(i) for i in imgs]
        x = torch.stack([tf(i) for i in imgs])
        out.append(torch.softmax(model(x), 1).numpy())
    return np.concatenate(out)


def four_class_metrics(y, pred):
    m = compute_metrics(y, pred, CLASS_NAMES)
    return dict(accuracy=m["accuracy"], macro_f1=m["macro_f1"], macro_recall=m["macro_recall"],
                pred_sensitive=float(np.mean(pred == CLASS_NAMES.index("Sensitive"))), confusion=m["confusion"],
                per_class_recall={c: m["per_class"][c]["recall"] for c in CLASS_NAMES if c != "Sensitive"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ext", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--run", default=os.path.join(ROOT, "hasil", "kaggle_run1"))
    ap.add_argument("--out", default=os.path.join(ROOT, "hasil", "external"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ext = scan_external(a.ext)
    print("external images:", len(ext), ext.groupby(["split", "class_name"]).size().to_dict())

    # 1) Cek tumpang tindih dengan dataset internal (dHash ≤ 10, termasuk mirror)
    own = scan_dataset(a.data)
    own_paths = [os.path.join(a.data, p) for p in own.relpath]
    groups = find_groups(own_paths + list(ext.path))
    g_own, g_ext = set(groups[:len(own_paths)]), groups[len(own_paths):]
    overlap = [p for p, g in zip(ext.path, g_ext) if g in g_own]
    ext_dup_groups = pd.Series(g_ext).value_counts()
    overlap_info = dict(n_external=len(ext), overlapping_with_internal=len(overlap),
                        external_duplicate_groups=int((ext_dup_groups > 1).sum()),
                        examples=[os.path.relpath(p, a.ext) for p in overlap[:10]])
    json.dump(overlap_info, open(os.path.join(a.out, "overlap_check.json"), "w"), indent=2)
    print("overlap:", overlap_info)
    keep = ~ext.path.isin(overlap)
    ext = ext[keep].reset_index(drop=True)

    # 2) Prediksi 5 model fold (gambar penuh dan crop tengah 50%)
    y = ext.label.to_numpy()
    rows, ens = [], {False: 0, True: 0}
    for k in range(5):
        model = build_model("deit_linear", pretrained=False)
        model.load_state_dict(torch.load(os.path.join(a.run, "runs", "deit_linear", f"fold{k}", "best.pth"),
                                         map_location="cpu", weights_only=True))
        model.eval()
        for crop in (False, True):
            p = predict_probs(model, list(ext.path), crop)
            ens[crop] = ens[crop] + p / 5
            m = four_class_metrics(y, p.argmax(1))
            rows.append(dict(fold=k, input="center_crop_50" if crop else "full_image",
                             **{kk: v for kk, v in m.items() if kk not in ("confusion", "per_class_recall")}))
            print(rows[-1], flush=True)
    per_fold = pd.DataFrame(rows)
    per_fold.to_csv(os.path.join(a.out, "external_per_fold.csv"), index=False)
    summary = dict(n_images=int(len(ext)), class_counts=ext.class_name.value_counts().to_dict(), overlap=overlap_info)
    for crop in (False, True):
        name = "center_crop_50" if crop else "full_image"
        sub = per_fold[per_fold.input == name]
        ens_m = four_class_metrics(y, ens[crop].argmax(1))
        summary[name] = dict(accuracy_mean=sub.accuracy.mean(), accuracy_std=sub.accuracy.std(ddof=1),
                             macro_f1_mean=sub.macro_f1.mean(), macro_f1_std=sub.macro_f1.std(ddof=1),
                             pred_sensitive_mean=sub.pred_sensitive.mean(), ensemble=ens_m)
    json.dump(summary, open(os.path.join(a.out, "external_summary.json"), "w"), indent=2, default=float)
    print(json.dumps({k: v for k, v in summary.items() if k != "overlap"}, indent=2, default=float))

    from skincv import plots
    cm = np.array(summary["full_image"]["ensemble"]["confusion"])[:4, :]
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, xticklabels=CLASS_NAMES,
                yticklabels=CLASS_NAMES[:4], ax=ax)
    ax.set_xlabel("Predicted label"); ax.set_ylabel("True label (external)")
    ax.set_title("External test (Roboflow Skin types2), 5-fold ensemble, full image")
    fig.tight_layout(); fig.savefig(os.path.join(ROOT, "paper", "figures", "Figure 7.png"), dpi=300); plt.close(fig)
    print("figure saved")


if __name__ == "__main__":
    main()
