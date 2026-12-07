"""Menjalankan satu (config, fold) end-to-end dengan resume, plus pengumpulan hasil dan info lingkungan."""
from __future__ import annotations

import glob
import json
import os
import platform
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from . import CLASS_NAMES
from .data import ImageDataset, get_transforms, original_split_table, scan_dataset
from .metrics import MACRO_KEYS, compute_metrics
from .models import build_model, count_params
from .train import TrainConfig, predict, seed_everything, train_two_stage

SEED = 42


def _write_json_atomic(path: str, obj: dict) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=2)
    os.replace(tmp, path)


def _loaders(train_df, val_df, test_df, root, cfg: TrainConfig, device):
    pin = device.type == "cuda"
    g = torch.Generator().manual_seed(SEED)
    kw = dict(batch_size=cfg.batch_size, num_workers=cfg.num_workers, pin_memory=pin)
    train = DataLoader(ImageDataset(train_df, root, get_transforms(True)), shuffle=True, generator=g, **kw)
    val = DataLoader(ImageDataset(val_df, root, get_transforms(False)), shuffle=False, **kw)
    test = DataLoader(ImageDataset(test_df, root, get_transforms(False)), shuffle=False, **kw)
    return train, val, test


@torch.no_grad()
def _infer_ms_per_image(model, dataset, device, warmup: int = 10, n: int = 50) -> float:
    model.eval()
    n = min(n, len(dataset))
    xs = [dataset[i % len(dataset)][0].unsqueeze(0).to(device) for i in range(max(n, 1))]
    for i in range(warmup):
        model(xs[i % len(xs)])
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for x in xs:
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000 / len(xs)


def _run(config, table, run_name, n_folds, data_root, out_dir, cfg, device, save_ckpt, pretrained) -> dict:
    d = os.path.join(out_dir, "runs", config, run_name)
    mpath = os.path.join(d, "metrics.json")
    if os.path.exists(mpath):
        with open(mpath) as fh:
            return json.load(fh)
    os.makedirs(d, exist_ok=True)
    seed_everything(SEED)

    parts = {r: table[table.role == r].reset_index(drop=True) for r in ("train", "val", "test")}
    tr, va, te = _loaders(parts["train"], parts["val"], parts["test"], data_root, cfg, device)
    model = build_model(config, num_classes=len(CLASS_NAMES), pretrained=pretrained)
    res = train_two_stage(model, tr, va, cfg, device)
    res.history.to_csv(os.path.join(d, "history.csv"), index=False)

    y_true, y_pred, probs = predict(model, te, device)
    pred = pd.DataFrame(dict(relpath=parts["test"].relpath, y_true=y_true, y_pred=y_pred))
    for i in range(probs.shape[1]):
        pred[f"p_{i}"] = probs[:, i]
    pred.to_csv(os.path.join(d, "predictions.csv"), index=False)

    m = compute_metrics(y_true, y_pred, CLASS_NAMES)
    m.update(config=config, run=run_name, n_folds=int(n_folds), n_params=count_params(model),
             best_epoch=int(res.best_epoch), best_val_loss=float(res.best_val_loss),
             epochs_run=int(len(res.history)), train_seconds=float(res.seconds),
             n_train=len(parts["train"]), n_val=len(parts["val"]), n_test=len(parts["test"]),
             infer_ms_per_image=_infer_ms_per_image(model, te.dataset, device))
    if save_ckpt:
        ck = os.path.join(d, "best.pth")
        torch.save(model.state_dict(), ck)
        m["checkpoint_mb"] = os.path.getsize(ck) / 2**20
    _write_json_atomic(mpath, m)  # ditulis terakhir: menandai run selesai
    return m


def run_fold(config: str, fold: int, fold_table: pd.DataFrame, data_root: str, out_dir: str, cfg: TrainConfig,
             device, save_ckpt: bool, pretrained: bool = True) -> dict:
    table = fold_table[fold_table.fold == fold]
    if table.empty:
        raise ValueError(f"Fold {fold} tidak ada di fold table")
    return _run(config, table, f"fold{fold}", fold_table.fold.nunique(), data_root, out_dir, cfg, device,
                save_ckpt, pretrained)


def run_original_split(config: str, data_root: str, out_dir: str, cfg: TrainConfig, device,
                       pretrained: bool = True, save_ckpt: bool = False) -> dict:
    table = original_split_table(scan_dataset(data_root))
    return _run(config, table, "original_split", 1, data_root, out_dir, cfg, device, save_ckpt, pretrained)


def collect_results(out_dir: str) -> pd.DataFrame:
    rows = []
    for p in sorted(glob.glob(os.path.join(out_dir, "runs", "*", "*", "metrics.json"))):
        with open(p) as fh:
            m = json.load(fh)
        run = m.get("run", os.path.basename(os.path.dirname(p)))
        fold = int(run[4:]) if run.startswith("fold") else -1
        rows.append(dict(config=m["config"], fold=fold, run=run, **{k: m[k] for k in MACRO_KEYS},
                         n_params=m["n_params"], best_epoch=m["best_epoch"], best_val_loss=m["best_val_loss"],
                         train_seconds=m["train_seconds"], infer_ms_per_image=m["infer_ms_per_image"]))
    return pd.DataFrame(rows)


def collect_per_class(out_dir: str) -> pd.DataFrame:
    """Satu baris per (run fold, kelas): precision, recall, f1, support dari metrics.json."""
    rows = []
    for p in sorted(glob.glob(os.path.join(out_dir, "runs", "*", "fold*", "metrics.json"))):
        with open(p) as fh:
            m = json.load(fh)
        fold = int(m["run"][4:])
        for cls, v in m["per_class"].items():
            rows.append(dict(config=m["config"], fold=fold, class_name=cls, precision=v["precision"],
                             recall=v["recall"], f1=v["f1"], support=v["support"]))
    return pd.DataFrame(rows, columns=["config", "fold", "class_name", "precision", "recall", "f1", "support"])


def pooled_predictions(out_dir: str, config: str) -> pd.DataFrame:
    """Gabungan predictions.csv seluruh fold; ValueError bila ada fold yang belum selesai/terpotong."""
    base = os.path.join(out_dir, "runs", config)
    done = sorted(glob.glob(os.path.join(base, "fold*", "metrics.json")))
    if not done:
        raise ValueError(f"Belum ada fold selesai untuk {config}")
    with open(done[0]) as fh:
        n_folds = json.load(fh)["n_folds"]
    parts = []
    for k in range(n_folds):
        d = os.path.join(base, f"fold{k}")
        mpath = os.path.join(d, "metrics.json")
        if not os.path.exists(mpath):
            raise ValueError(f"{config} fold {k} belum selesai")
        with open(mpath) as fh:
            n_test = json.load(fh)["n_test"]
        pred = pd.read_csv(os.path.join(d, "predictions.csv"))
        if len(pred) != n_test:
            raise ValueError(f"{config} fold {k}: predictions.csv berisi {len(pred)} baris, seharusnya {n_test} "
                             "(file terpotong?). Hapus folder fold ini lalu jalankan ulang.")
        parts.append(pred.assign(fold=k))
    pooled = pd.concat(parts, ignore_index=True)
    if not pooled["relpath"].is_unique:
        raise ValueError(f"{config}: ada citra yang muncul di lebih dari satu fold uji")
    return pooled


def write_environment(path: str) -> None:
    import sklearn
    import timm
    import torchvision

    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None (CPU)"
    lines = [
        f"OS: {platform.platform()}",
        f"Python: {sys.version.split()[0]}",
        f"torch: {torch.__version__}",
        f"torchvision: {torchvision.__version__}",
        f"timm: {timm.__version__}",
        f"sklearn: {sklearn.__version__}",
        f"numpy: {np.__version__}",
        f"CUDA: {torch.version.cuda}",
        f"GPU: {gpu}",
        f"CPU: {platform.processor() or platform.machine()}",
    ]
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
