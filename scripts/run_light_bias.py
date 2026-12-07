"""Uji bias cahaya DeiSkin: apakah citra yang lebih terang cenderung diprediksi Oily?

python scripts/run_light_bias.py --data <root dataset Figshare> [--ext <root Roboflow>]  ->  hasil/light_bias/

1) Kecerahan rata-rata (luminans Y, 0-255) per kelas pada dataset Figshare (bias di data).
2) Brightness sweep: tiap model fold k dievaluasi pada fold uji k-nya sendiri (folds.csv), dengan faktor
   kecerahan PIL 0,5-1,8. Dicatat akurasi dan proporsi prediksi Oily per kelas asli.
3) (opsional) Hal yang sama pada 422 foto Roboflow (valid+test) dengan ensemble 5 model.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageEnhance

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from skincv import CLASS_NAMES  # noqa: E402
from skincv.data import get_transforms  # noqa: E402
from skincv.models import build_model  # noqa: E402

FACTORS = [0.5, 0.7, 0.85, 1.0, 1.15, 1.3, 1.5, 1.8]
OILY = CLASS_NAMES.index("Oily")


def luminance(img):
    return float(np.asarray(img.convert("L"), dtype=np.float32).mean())


def load_model(run, k):
    m = build_model("deit_linear", pretrained=False)
    m.load_state_dict(torch.load(os.path.join(run, "runs", "deit_linear", f"fold{k}", "best.pth"),
                                 map_location="cpu", weights_only=True))
    return m.eval()


def _open(p):
    """Buka dari disk dan langsung resize ke 224 (sama dengan resize evaluasi) agar hemat RAM."""
    with Image.open(p) as im:
        img = im.convert("RGB")
    return img if img.size == (224, 224) else img.resize((224, 224), Image.BILINEAR)


@torch.no_grad()
def probs_at(model, paths, factor, batch=16):
    """Gambar dibaca per batch dari disk (tidak disimpan semua di memori)."""
    tf = get_transforms(False)
    out = []
    for s in range(0, len(paths), batch):
        x = torch.stack([tf(ImageEnhance.Brightness(_open(p)).enhance(factor)) for p in paths[s:s + batch]])
        out.append(torch.softmax(model(x), 1).numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--ext", default=None)
    ap.add_argument("--run", default=os.path.join(ROOT, "hasil", "kaggle_run1"))
    ap.add_argument("--out", default=os.path.join(ROOT, "hasil", "light_bias"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    folds = pd.read_csv(os.path.join(a.run, "folds.csv"))

    # 1) luminans per kelas
    test_rows = folds[folds.role == "test"].sort_values("relpath").reset_index(drop=True)
    full = {p: os.path.join(a.data, p) for p in test_rows.relpath}
    lum = pd.DataFrame(dict(class_name=[CLASS_NAMES[v] for v in test_rows.label],
                            luminance=[luminance(_open(full[p])) for p in test_rows.relpath]))
    lum_stats = lum.groupby("class_name").luminance.agg(["mean", "std", "median", "count"]).round(2)
    lum_stats.to_csv(os.path.join(a.out, "luminance_per_class.csv"))
    print(lum_stats, flush=True)

    # 2) sweep per fold
    rows = []
    for k in range(5):
        model = load_model(a.run, k)
        sub = folds[(folds.fold == k) & (folds.role == "test")]
        im = [full[p] for p in sub.relpath]
        y = sub.label.to_numpy()
        for f in FACTORS:
            pred = probs_at(model, im, f).argmax(1)
            for c, name in enumerate(CLASS_NAMES):
                mask = y == c
                rows.append(dict(source="figshare", fold=k, factor=f, true_class=name, n=int(mask.sum()),
                                 correct=int((pred[mask] == c).sum()), pred_oily=int((pred[mask] == OILY).sum())))
        print(f"fold {k} selesai", flush=True)
    df = pd.DataFrame(rows)

    # 3) Roboflow (opsional)
    if a.ext:
        from run_external import scan_external
        ext = scan_external(a.ext)
        eim = list(ext.path)
        y = ext.label.to_numpy()
        models = [load_model(a.run, k) for k in range(5)]
        for f in FACTORS:
            pred = sum(probs_at(m, eim, f) for m in models).argmax(1)
            for c, name in enumerate(CLASS_NAMES[:4]):
                mask = y == c
                rows.append(dict(source="roboflow", fold=-1, factor=f, true_class=name, n=int(mask.sum()),
                                 correct=int((pred[mask] == c).sum()), pred_oily=int((pred[mask] == OILY).sum())))
            print(f"roboflow faktor {f} selesai", flush=True)
        df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, "brightness_sweep_raw.csv"), index=False)

    agg = df.groupby(["source", "factor", "true_class"])[["n", "correct", "pred_oily"]].sum().reset_index()
    agg["recall"] = agg.correct / agg.n
    agg["oily_rate"] = agg.pred_oily / agg.n
    agg.to_csv(os.path.join(a.out, "brightness_sweep.csv"), index=False)
    overall = df.groupby(["source", "factor"])[["n", "correct", "pred_oily"]].sum()
    overall["accuracy"] = overall.correct / overall.n
    overall["oily_rate"] = overall.pred_oily / overall.n
    overall.round(4).to_csv(os.path.join(a.out, "brightness_overall.csv"))
    print(overall.round(4), flush=True)
    json.dump(dict(factors=FACTORS, luminance=lum_stats.to_dict()), open(os.path.join(a.out, "summary.json"), "w"),
              indent=2)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    fs = agg[agg.source == "figshare"]
    for name in CLASS_NAMES:
        s = fs[fs.true_class == name]
        axes[0].plot(s.factor, s.oily_rate * 100, marker="o", label=name)
    axes[0].set(xlabel="Brightness factor (1.0 = original)", ylabel="Predicted as Oily (%)",
                title="Internal test folds (Figshare)")
    axes[0].axvline(1.0, color="grey", lw=0.8, ls="--")
    axes[0].legend(title="True class", fontsize=8)
    for src, lab in (("figshare", "Internal (Figshare)"), ("roboflow", "External (Roboflow)")):
        if src in overall.index.get_level_values(0):
            s = overall.loc[src]
            axes[1].plot(s.index, s.accuracy * 100, marker="o", label=f"{lab} accuracy")
            axes[1].plot(s.index, s.oily_rate * 100, marker="s", ls="--", label=f"{lab} Oily rate")
    axes[1].set(xlabel="Brightness factor (1.0 = original)", ylabel="%", title="Accuracy and Oily rate")
    axes[1].axvline(1.0, color="grey", lw=0.8, ls="--")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "brightness_sweep.png"), dpi=300)
    print("selesai")


if __name__ == "__main__":
    main()
