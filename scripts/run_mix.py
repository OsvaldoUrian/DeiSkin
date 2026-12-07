"""Eksperimen campuran dataset internal (Figshare) + eksternal (Roboflow Skin types2), saran dosen 2026-12-02.

python scripts/run_mix.py --fig <root Figshare> --ext <root Roboflow> --work <folder cache> [--configs ...]
  ->  hasil/mix/  (pool.csv, folds_mix.csv, runs/<config>/fold<k>/..., summary_*.csv, light_sweep.csv)

Desain
- 4 kelas bersama: Combination, Dry, Normal, Oily (Roboflow tidak punya Sensitive; bila Sensitive tetap ada,
  kelas itu identik dengan "gambar Figshare" sehingga menciptakan shortcut sumber baru).
- Roboflow: split train berisi 3 augmentasi per foto -> diambil 1 file per foto sumber (prefiks sebelum '.rf.').
- Grup duplikat: dHash 256-bit + mirror (Hamming <= 10) pada gabungan kedua sumber.
- 5-fold StratifiedGroupKFold dengan strata = sumber x kelas; validasi dalam = split pertama dari 10 fold grup.
- Konfigurasi (komposisi data LATIH & VALIDASI; data uji selalu semua citra fold uji dari kedua sumber):
    fig_only        100% Figshare
    rf_only         100% Roboflow
    mix_20_80       Figshare : Roboflow = 20 : 80 (Figshare disampel stratified per kelas)
    mix_20_80_light 20 : 80 + augmentasi cahaya (ColorJitter + gamma)
- Setiap model diuji juga dengan faktor kecerahan 0,7 / 1,0 / 1,3 / 1,6 (proporsi prediksi Oily).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageEnhance
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from skincv.data import get_transforms  # noqa: E402
from skincv.grouping import find_groups  # noqa: E402
from skincv.metrics import compute_metrics  # noqa: E402
from skincv.models import build_model  # noqa: E402
from skincv.train import TrainConfig, predict, seed_everything, train_two_stage  # noqa: E402

CLASSES = ["Combination", "Dry", "Normal", "Oily"]
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CACHE = 256
SEED = 42
FIG_SHARE = 0.20
LIGHT_FACTORS = [0.7, 1.0, 1.3, 1.6]
CONFIGS = {
    "fig_only": dict(fig=True, rf=False, light=False),
    "rf_only": dict(fig=False, rf=True, light=False),
    "mix_20_80": dict(fig=True, rf=True, light=False),
    "mix_20_80_light": dict(fig=True, rf=True, light=True),
}


def scan(fig_root, rf_root):
    rows = []
    for split in ("train", "valid", "test"):
        for cls in CLASSES:
            d = os.path.join(fig_root, split, cls)
            for f in sorted(os.listdir(d)):
                if os.path.splitext(f)[1].lower() in IMG_EXT:
                    rows.append(dict(src_path=os.path.join(d, f), source="figshare", label=CLASSES.index(cls),
                                     photo_id=f"fig/{split}/{cls}/{f}"))
    seen = set()
    for split in ("train", "valid", "test"):
        for cls in sorted(os.listdir(os.path.join(rf_root, split))):
            name = cls.strip().capitalize()
            if name not in CLASSES:
                continue
            d = os.path.join(rf_root, split, cls)
            for f in sorted(os.listdir(d)):
                if os.path.splitext(f)[1].lower() not in IMG_EXT:
                    continue
                pid = f.split(".rf.")[0]
                if (name, pid) in seen:  # augmentasi Roboflow dari foto yang sama
                    continue
                seen.add((name, pid))
                rows.append(dict(src_path=os.path.join(d, f), source="roboflow", label=CLASSES.index(name),
                                 photo_id=f"rf/{split}/{pid}"))
    return pd.DataFrame(rows)


def build_pool(fig_root, rf_root, work, out):
    csv = os.path.join(out, "pool.csv")
    if os.path.exists(csv):
        return pd.read_csv(csv)
    df = scan(fig_root, rf_root)
    os.makedirs(os.path.join(work, "cache"), exist_ok=True)
    paths = []
    for i, p in enumerate(df.src_path):
        dst = os.path.join(work, "cache", f"{i:05d}.png")
        if not os.path.exists(dst):
            Image.open(p).convert("RGB").resize((CACHE, CACHE), Image.BICUBIC).save(dst)
        paths.append(dst)
    df["path"] = paths
    t = time.time()
    df["group"] = find_groups(list(df.src_path), max_hamming=10)
    print(f"grouping {len(df)} citra: {df.group.nunique()} grup [{time.time() - t:.0f}s]", flush=True)
    mixed = df.groupby("group").source.nunique()
    print("grup lintas sumber:", int((mixed > 1).sum()), flush=True)
    df.to_csv(csv, index=False)
    return df


def make_folds(df, out):
    csv = os.path.join(out, "folds_mix.csv")
    if os.path.exists(csv):
        return pd.read_csv(csv)
    strata = (df.source + "_" + df.label.astype(str)).to_numpy()
    groups = df.group.to_numpy()
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    parts = []
    for k, (tr, te) in enumerate(outer.split(np.zeros(len(df)), strata, groups)):
        inner = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=SEED)
        fit, val = next(inner.split(np.zeros(len(tr)), strata[tr], groups[tr]))
        role = np.empty(len(df), dtype=object)
        role[te], role[tr[fit]], role[tr[val]] = "test", "train", "val"
        parts.append(pd.DataFrame(dict(idx=np.arange(len(df)), fold=k, role=role)))
    folds = pd.concat(parts, ignore_index=True)
    folds.to_csv(csv, index=False)
    return folds


def subsample_fig(fig, n_target, seed):
    """Ambil n_target citra Figshare, proporsional per kelas (stratified)."""
    if n_target >= len(fig):
        return fig
    frac = n_target / len(fig)
    take = [g.sample(n=max(1, int(round(len(g) * frac))), random_state=seed) for _, g in fig.groupby("label")]
    return pd.concat(take)


def compose(part, cfg, seed):
    fig, rf = part[part.source == "figshare"], part[part.source == "roboflow"]
    if cfg["fig"] and cfg["rf"]:
        n_fig = int(round(len(rf) * FIG_SHARE / (1 - FIG_SHARE)))
        return pd.concat([subsample_fig(fig, n_fig, seed), rf]).reset_index(drop=True)
    return (fig if cfg["fig"] else rf).reset_index(drop=True)


class DS(Dataset):
    def __init__(self, df, tf, factor=1.0):
        self.paths, self.labels, self.tf, self.factor = list(df.path), [int(v) for v in df.label], tf, factor

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            img = im.convert("RGB")
        if self.factor != 1.0:
            img = ImageEnhance.Brightness(img).enhance(self.factor)
        return self.tf(img), self.labels[i]


def metrics_by_source(test, y_pred):
    out = {}
    for src in ("figshare", "roboflow", "all"):
        m = np.ones(len(test), bool) if src == "all" else (test.source == src).to_numpy()
        if m.sum() == 0:
            continue
        r = compute_metrics(test.label.to_numpy()[m], y_pred[m], CLASSES)
        out[src] = dict(n=int(m.sum()), accuracy=r["accuracy"], macro_f1=r["macro_f1"],
                        recall={c: r["per_class"][c]["recall"] for c in CLASSES}, confusion=r["confusion"])
    return out


def run_one(name, cfg, df, folds, k, out, tcfg, device):
    d = os.path.join(out, "runs", name, f"fold{k}")
    mpath = os.path.join(d, "metrics.json")
    if os.path.exists(mpath):
        return json.load(open(mpath))
    os.makedirs(d, exist_ok=True)
    seed_everything(SEED)
    f = folds[folds.fold == k]
    part = {r: df.loc[f[f.role == r].idx].reset_index(drop=True) for r in ("train", "val", "test")}
    train, val, test = compose(part["train"], cfg, SEED + k), compose(part["val"], cfg, SEED + k), part["test"]
    kw = dict(batch_size=tcfg.batch_size, num_workers=tcfg.num_workers)
    g = torch.Generator().manual_seed(SEED)
    tl = DataLoader(DS(train, get_transforms(True, light=cfg["light"])), shuffle=True, generator=g, **kw)
    vl = DataLoader(DS(val, get_transforms(False)), shuffle=False, **kw)
    model = build_model("deit_linear", num_classes=len(CLASSES), pretrained=True)
    res = train_two_stage(model, tl, vl, tcfg, device)
    res.history.to_csv(os.path.join(d, "history.csv"), index=False)
    torch.save(res.best_state, os.path.join(d, "best.pth"))

    sweep, preds = [], None
    for fac in LIGHT_FACTORS:
        y, p, prob = predict(model, DataLoader(DS(test, get_transforms(False), fac), shuffle=False, **kw), device)
        if fac == 1.0:
            preds = p
            pd.DataFrame(dict(photo_id=test.photo_id, source=test.source, y_true=y, y_pred=p,
                              **{f"p_{c}": prob[:, i] for i, c in enumerate(CLASSES)})).to_csv(
                os.path.join(d, "predictions.csv"), index=False)
        for src in ("figshare", "roboflow"):
            m = (test.source == src).to_numpy()
            sweep.append(dict(factor=fac, source=src, accuracy=float((p[m] == y[m]).mean()),
                              oily_rate=float((p[m] == CLASSES.index("Oily")).mean())))
    result = dict(config=name, fold=k, n_train=len(train), n_train_fig=int((train.source == "figshare").sum()),
                  n_train_rf=int((train.source == "roboflow").sum()), n_val=len(val), n_test=len(test),
                  best_epoch=res.best_epoch, train_minutes=round(res.seconds / 60, 1),
                  test=metrics_by_source(test, preds), light_sweep=sweep)
    json.dump(result, open(mpath + ".tmp", "w"), indent=2, default=float)
    os.replace(mpath + ".tmp", mpath)
    return result


def summarize(results, out):
    rows, sweep = [], []
    for r in results:
        for src, m in r["test"].items():
            rows.append(dict(config=r["config"], fold=r["fold"], source=src, accuracy=m["accuracy"],
                             macro_f1=m["macro_f1"], n_train=r["n_train"], n_train_fig=r["n_train_fig"],
                             n_train_rf=r["n_train_rf"], best_epoch=r["best_epoch"]))
        for s in r["light_sweep"]:
            sweep.append(dict(config=r["config"], fold=r["fold"], **s))
    per_fold = pd.DataFrame(rows)
    per_fold.to_csv(os.path.join(out, "summary_per_fold.csv"), index=False)
    agg = per_fold.groupby(["config", "source"])[["accuracy", "macro_f1"]].agg(["mean", "std"]).round(4)
    agg.to_csv(os.path.join(out, "summary_mean_std.csv"))
    sw = pd.DataFrame(sweep).groupby(["config", "source", "factor"])[["accuracy", "oily_rate"]].mean().round(4)
    sw.to_csv(os.path.join(out, "light_sweep.csv"))
    print(agg, "\n", sw, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fig", required=True)
    ap.add_argument("--ext", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", default=os.path.join(ROOT, "hasil", "mix"))
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS))
    ap.add_argument("--folds", nargs="+", type=int, default=list(range(5)))
    ap.add_argument("--max-epochs", type=int, default=35)
    ap.add_argument("--workers", type=int, default=0)  # 0 untuk laptop RAM kecil; 2 di Kaggle
    ap.add_argument("--smoke", action="store_true", help="uji cepat: 12 citra per sumber×kelas, 1+1 epoch")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.set_num_threads(max(1, (os.cpu_count() or 4) - 2))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device, flush=True)
    df = build_pool(a.fig, a.ext, a.work, a.out)
    if a.smoke:
        df = df.groupby(["source", "label"]).sample(n=12, random_state=SEED).reset_index(drop=True)
        df["group"] = np.arange(len(df))
    print(df.groupby(["source", "label"]).size().unstack(), flush=True)
    folds = make_folds(df, a.out)
    tcfg = TrainConfig(stage2_epochs=a.max_epochs, num_workers=a.workers)
    if a.smoke:
        tcfg = TrainConfig(stage1_epochs=1, stage2_epochs=1, num_workers=0)
    results = []
    for k in a.folds:
        for name in a.configs:
            t = time.time()
            r = run_one(name, CONFIGS[name], df, folds, k, a.out, tcfg, device)
            results.append(r)
            short = {s: round(m["accuracy"], 3) for s, m in r["test"].items()}
            print(f"[{name} fold{k}] train={r['n_train']} (fig {r['n_train_fig']}, rf {r['n_train_rf']}) "
                  f"best_epoch={r['best_epoch']} acc={short} [{(time.time() - t) / 60:.1f} min]", flush=True)
            summarize(results, a.out)


if __name__ == "__main__":
    main()
