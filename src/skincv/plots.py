"""Gambar siap-paper (PNG 300 dpi)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import seaborn as sns  # noqa: E402

DPI = 300


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def plot_confusion(cm, class_names, title, path) -> None:
    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, square=True,
                xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(title)
    _save(fig, path)


def plot_history(history_df, title, path) -> None:
    h = history_df
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    a1.plot(h.epoch, h.train_loss, label="Train loss")
    a1.plot(h.epoch, h.val_loss, label="Validation loss")
    a2.plot(h.epoch, h.train_acc, label="Train accuracy")
    a2.plot(h.epoch, h.val_acc, label="Validation accuracy")
    stage2 = h.epoch[h.stage == 2]
    for ax, ylabel in ((a1, "Loss"), (a2, "Accuracy")):
        if len(stage2):
            ax.axvline(stage2.min() - 0.5, color="gray", linestyle="--", linewidth=1, label="Start of stage 2")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle(title)
    _save(fig, path)


def plot_f1_bars(summary_df, path) -> None:
    s = summary_df
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(s.config, s.macro_f1_mean, yerr=s.macro_f1_std, capsize=4, color="#4C72B0")
    ax.set_ylabel("Macro F1 (mean ± SD over folds)")
    ax.set_ylim(0, 1)
    ax.grid(axis="y", alpha=0.3)
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
    _save(fig, path)
