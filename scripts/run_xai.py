"""XAI untuk deit_linear: Attention Rollout + Grad-CAM pada setiap citra uji (model fold yang mengujinya).

python scripts/run_xai.py --data <root dataset asli> --run hasil/kaggle_run1 --out hasil/xai
Keluaran: xai_per_image.csv, xai_summary.json, deletion_test.csv, dan paper/figures/Figure 6.png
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
from skincv.data import get_transforms  # noqa: E402
from skincv.models import build_model  # noqa: E402
from skincv.xai import GRID, attention_rollout, border_share, gradcam_vit  # noqa: E402

FRACS = (0.2, 0.5)  # proporsi patch yang ditutup pada uji penghapusan


def load_fold_model(run_dir, k):
    m = build_model("deit_linear", pretrained=False)
    sd = torch.load(os.path.join(run_dir, "runs", "deit_linear", f"fold{k}", "best.pth"), map_location="cpu",
                    weights_only=True)
    m.load_state_dict(sd)
    return m.eval()


def occlude(x, idx):
    """Isi patch terpilih dengan 0 (= rata-rata ImageNet setelah normalisasi)."""
    x = x.clone()
    for b in range(x.shape[0]):
        for p in idx[b]:
            r, c = divmod(int(p), GRID)
            x[b, :, r * 16:(r + 1) * 16, c * 16:(c + 1) * 16] = 0
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--run", default=os.path.join(ROOT, "hasil", "kaggle_run1"))
    ap.add_argument("--out", default=os.path.join(ROOT, "hasil", "xai"))
    ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    folds = pd.read_csv(os.path.join(a.run, "folds.csv"))
    tf = get_transforms(False)
    rows, maps_store = [], {}
    for k in sorted(folds.fold.unique()):
        model = load_fold_model(a.run, k)
        test = folds[(folds.fold == k) & (folds.role == "test")].reset_index(drop=True)
        for s in range(0, len(test), a.batch):
            chunk = test.iloc[s:s + a.batch]
            x = torch.stack([tf(Image.open(os.path.join(a.data, p)).convert("RGB")) for p in chunk.relpath])
            roll = attention_rollout(model, x)
            cam, pred = gradcam_vit(model, x)
            occl = {}
            for frac in FRACS:
                kk = int(round(frac * GRID * GRID))
                orders = {"rollout": np.argsort(-roll.reshape(len(x), -1), axis=1)[:, :kk],
                          "gradcam": np.argsort(-cam.reshape(len(x), -1), axis=1)[:, :kk],
                          "random": np.stack([rng.choice(GRID * GRID, kk, replace=False) for _ in range(len(x))])}
                with torch.no_grad():
                    for name, idx in orders.items():
                        occl[f"pred_occl_{name}_{int(frac * 100)}"] = model(occlude(x, idx)).argmax(1).numpy()
            for i, (rel, lab) in enumerate(zip(chunk.relpath, chunk.label)):
                rows.append(dict(relpath=rel, fold=k, label=int(lab), class_name=CLASS_NAMES[int(lab)],
                                 pred=int(pred[i]), correct=int(pred[i] == lab),
                                 rollout_border=border_share(roll[i]), gradcam_border=border_share(cam[i]),
                                 **{key: int(v[i]) for key, v in occl.items()}))
                maps_store[rel] = (roll[i], cam[i])
        print(f"fold {k}: {len(test)} citra selesai", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, "xai_per_image.csv"), index=False)
    uniform = 96 / 196
    per_class = df.groupby("class_name")[["rollout_border", "gradcam_border"]].mean().round(4)
    acc = df.correct.mean()
    summary = dict(n=len(df), uniform_border_share=round(uniform, 4),
                   rollout_border_mean=round(df.rollout_border.mean(), 4),
                   gradcam_border_mean=round(df.gradcam_border.mean(), 4),
                   per_class=per_class.to_dict(orient="index"),
                   deletion=dict(accuracy_original=round(acc, 4),
                                 **{c[len("pred_occl_"):]: round(float((df[c] == df.label).mean()), 4)
                                    for c in df.columns if c.startswith("pred_occl_")}))
    json.dump(summary, open(os.path.join(a.out, "xai_summary.json"), "w"), indent=2)
    print(json.dumps(summary, indent=2))
    make_figure(df, maps_store, a.data, os.path.join(ROOT, "paper", "figures", "Figure 6.png"))


def make_figure(df, maps_store, data_root, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    picks = []
    for c in range(len(CLASS_NAMES)):
        ok = df[(df.label == c) & (df.correct == 1)]
        picks.append((ok.sort_values("relpath").iloc[len(ok) // 2], "correct"))
    err = df[(df.correct == 0) & (df.class_name.isin(["Sensitive", "Combination"]))]
    if len(err):
        picks.append((err.iloc[0], "error"))
    fig, axes = plt.subplots(3, len(picks), figsize=(2.6 * len(picks), 8))
    for j, (r, kind) in enumerate(picks):
        img = Image.open(os.path.join(data_root, r.relpath)).convert("RGB").resize((224, 224))
        roll, cam = maps_store[r.relpath]
        for i, (title, m) in enumerate([("Image", None), ("Attention rollout", roll), ("Grad-CAM", cam)]):
            ax = axes[i, j]
            ax.imshow(img)
            if m is not None:
                up = np.kron(m / m.max() if m.max() > 0 else m, np.ones((16, 16)))
                ax.imshow(up, cmap="jet", alpha=0.45)
            ax.set_xticks([]); ax.set_yticks([])
            if j == 0:
                ax.set_ylabel(title, fontsize=10)
        lab = f"{r.class_name}\npred: {CLASS_NAMES[r.pred]}" + (" (error)" if kind == "error" else "")
        axes[0, j].set_title(lab, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print("figure:", path)


if __name__ == "__main__":
    main()
