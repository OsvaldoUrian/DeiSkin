"""Metrik evaluasi, ringkasan lintas fold, uji McNemar, dan cek aturan metadata (shortcut)."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from . import CLASS_NAMES

MACRO_KEYS = ["accuracy", "macro_precision", "macro_recall", "macro_f1"]


def compute_metrics(y_true, y_pred, class_names) -> dict:
    labels = list(range(len(class_names)))
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    present = [i for i in labels if s[i] > 0]  # macro hanya atas kelas yang ada di data uji
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(np.mean(p[present])),
        "macro_recall": float(np.mean(r[present])),
        "macro_f1": float(np.mean(f[present])),
        "per_class": {c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
                      for i, c in enumerate(class_names)},
        "confusion": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def summarize(per_fold: pd.DataFrame) -> pd.DataFrame:
    """Rata-rata dan simpangan baku (ddof=1) metrik makro per config."""
    g = per_fold.groupby("config")
    out = pd.DataFrame({"n_folds": g.size()})
    for k in MACRO_KEYS:
        out[f"{k}_mean"] = g[k].mean()
        out[f"{k}_std"] = g[k].std(ddof=1)
    return out.reset_index()


def summarize_per_class(per_class: pd.DataFrame) -> pd.DataFrame:
    """Rata-rata ± SD (ddof=1) precision/recall/F1 per (config, kelas), plus total support; urut CLASS_NAMES."""
    g = per_class.groupby(["config", "class_name"])
    out = pd.DataFrame({"n_folds": g.size(), "support_total": g["support"].sum()})
    for k in ("precision", "recall", "f1"):
        out[f"{k}_mean"] = g[k].mean()
        out[f"{k}_std"] = g[k].std(ddof=1)
    out = out.reset_index()
    out["_order"] = out["class_name"].map(CLASS_NAMES.index)
    return out.sort_values(["config", "_order"]).drop(columns="_order").reset_index(drop=True)


def mcnemar_exact(y_true, pred_a, pred_b) -> dict:
    """McNemar eksak: b = A benar & B salah, c = A salah & B benar."""
    y_true, pred_a, pred_b = map(np.asarray, (y_true, pred_a, pred_b))
    a_ok, b_ok = pred_a == y_true, pred_b == y_true
    b = int(np.sum(a_ok & ~b_ok))
    c = int(np.sum(~a_ok & b_ok))
    p = 1.0 if b + c == 0 else float(binomtest(min(b, c), b + c, 0.5).pvalue)
    return {"b": b, "c": c, "p_value": p}


def _looks_normal(path: str) -> bool:
    with Image.open(path) as im:
        q = getattr(im, "quantization", None) or {}
        high_quality = bool(q) and q[0][0] <= 2
        return im.size[0] != 224 or high_quality


def metadata_rule_normal(root: str, df: pd.DataFrame) -> dict:
    """Tebak 'Normal' hanya dari metadata file (lebar ≠ 224 atau JPEG kualitas tinggi). Evaluasi biner."""
    normal = CLASS_NAMES.index("Normal")
    y = (df["label"].to_numpy() == normal)
    pred = np.array([_looks_normal(os.path.join(root, p)) for p in df["relpath"]])
    tp = int(np.sum(pred & y)); fp = int(np.sum(pred & ~y)); fn = int(np.sum(~pred & y))
    return {
        "n": int(len(y)), "n_normal": int(y.sum()), "tp": tp, "fp": fp, "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "accuracy": float(np.mean(pred == y)),
    }
