"""Scan dataset, pembagian fold (stratified group k-fold), dan Dataset PyTorch."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import Dataset
from torchvision import transforms

from . import CLASS_NAMES
from .grouping import find_groups

IMG_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "valid", "test")
ROLE_FROM_SPLIT = {"train": "train", "valid": "val", "test": "test"}
FOLD_COLUMNS = ["relpath", "label", "group", "fold", "role"]


def scan_dataset(root: str) -> pd.DataFrame:
    """Daftar citra di `<root>/<split>/<Kelas>/*` → kolom relpath, label, class_name, orig_split."""
    rows = []
    for split in sorted(os.listdir(root)):
        sdir = os.path.join(root, split)
        if not os.path.isdir(sdir) or split.startswith(("__", ".")):
            continue
        if split not in SPLITS:
            raise ValueError(f"Folder split tidak dikenal: {split!r} (harus salah satu {SPLITS})")
        for cls in sorted(os.listdir(sdir)):
            cdir = os.path.join(sdir, cls)
            if not os.path.isdir(cdir):
                continue
            if cls not in CLASS_NAMES:
                raise ValueError(f"Kelas tidak dikenal: {cls!r} di {sdir}")
            for f in sorted(os.listdir(cdir)):
                if os.path.splitext(f)[1].lower() in IMG_EXT:
                    rows.append(dict(relpath=f"{split}/{cls}/{f}", label=CLASS_NAMES.index(cls),
                                     class_name=cls, orig_split=split))
    if not rows:
        raise ValueError(f"Tidak ada citra ditemukan di {root}")
    return pd.DataFrame(rows, columns=["relpath", "label", "class_name", "orig_split"])


def make_fold_table(df: pd.DataFrame, groups: np.ndarray, n_splits: int = 5, inner_splits: int = 10,
                    seed: int = 42) -> pd.DataFrame:
    """Tabel panjang (n_splits × n_citra) berisi role train/val/test per fold.

    Outer: StratifiedGroupKFold(n_splits). Inner val: split pertama StratifiedGroupKFold(inner_splits)
    pada bagian latih. Grup tidak pernah terpecah lintas role.
    """
    y = df["label"].to_numpy()
    groups = np.asarray(groups)
    outer = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    parts = []
    for k, (tr_idx, te_idx) in enumerate(outer.split(np.zeros(len(df)), y, groups)):
        inner = StratifiedGroupKFold(n_splits=inner_splits, shuffle=True, random_state=seed)
        fit_rel, val_rel = next(inner.split(np.zeros(len(tr_idx)), y[tr_idx], groups[tr_idx]))
        role = np.empty(len(df), dtype=object)
        role[te_idx] = "test"
        role[tr_idx[fit_rel]] = "train"
        role[tr_idx[val_rel]] = "val"
        parts.append(pd.DataFrame(dict(relpath=df["relpath"].to_numpy(), label=y, group=groups, fold=k, role=role)))
    return pd.concat(parts, ignore_index=True)[FOLD_COLUMNS]


def load_or_make_fold_table(root: str, csv_path: str, n_splits: int = 5, inner_splits: int = 10,
                            seed: int = 42, max_hamming: int = 10) -> pd.DataFrame:
    """Muat `csv_path` bila ada (agar fold identik antar sesi); jika tidak, hitung lalu simpan (atomik).

    CSV yang dimuat divalidasi terhadap dataset di `root`; bila tidak cocok → ValueError.
    """
    df = scan_dataset(root)
    if os.path.exists(csv_path):
        table = pd.read_csv(csv_path)
        validate_fold_table(table, df, n_splits)
        return table
    groups = find_groups([os.path.join(root, p) for p in df["relpath"]], max_hamming=max_hamming)
    table = make_fold_table(df, groups, n_splits=n_splits, inner_splits=inner_splits, seed=seed)
    os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
    tmp = csv_path + ".tmp"
    table.to_csv(tmp, index=False)
    os.replace(tmp, csv_path)
    return table


def validate_fold_table(table: pd.DataFrame, df: pd.DataFrame, n_splits: int) -> None:
    """Pastikan fold table lengkap dan milik dataset `df` (mendeteksi file terpotong/basi)."""
    hint = " Hapus folds.csv agar dibuat ulang."
    if list(table.columns) != FOLD_COLUMNS:
        raise ValueError(f"Kolom folds.csv tidak sesuai: {list(table.columns)}." + hint)
    if len(table) != n_splits * len(df) or sorted(table["fold"].unique()) != list(range(n_splits)):
        raise ValueError(f"folds.csv berisi {len(table)} baris, seharusnya {n_splits * len(df)}." + hint)
    if set(table["relpath"]) != set(df["relpath"]):
        raise ValueError("Relpath di folds.csv tidak cocok dengan dataset." + hint)
    test_counts = table[table["role"] == "test"].groupby("relpath").size()
    if len(test_counts) != len(df) or not (test_counts == 1).all():
        raise ValueError("Setiap citra harus menjadi data uji tepat satu kali." + hint)


def original_split_table(df: pd.DataFrame) -> pd.DataFrame:
    """Split asli dataset dalam format tabel fold (fold = -1)."""
    return pd.DataFrame(dict(relpath=df["relpath"], label=df["label"], group=np.arange(len(df)), fold=-1,
                             role=df["orig_split"].map(ROLE_FROM_SPLIT)))[FOLD_COLUMNS]


class RandomGamma:
    """Koreksi gamma acak (gamma < 1 = lebih terang, > 1 = lebih gelap), meniru beda eksposur kamera."""

    def __init__(self, gamma_range=(0.7, 1.5), p: float = 0.5):
        self.lo, self.hi = gamma_range
        self.p = p

    def __call__(self, img):
        import random
        from torchvision.transforms import functional as F
        if random.random() >= self.p:
            return img
        return F.adjust_gamma(img, random.uniform(self.lo, self.hi))


def light_augmentations():
    """Augmentasi fotometrik untuk mengurangi bias cahaya: kecerahan, kontras, saturasi, sedikit hue, gamma."""
    return [
        transforms.RandomApply([transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3, hue=0.02)],
                               p=0.8),
        RandomGamma((0.7, 1.5), p=0.5),
    ]


def get_transforms(train: bool, light: bool = False):
    """Transform latih (augmentasi ringan) atau evaluasi (deterministik), keduanya normalisasi ImageNet.

    light=True menambah augmentasi cahaya (hanya untuk data latih).
    """
    norm = [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    if train:
        return transforms.Compose([
            transforms.RandomResizedCrop(IMG_SIZE, scale=(0.85, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            *(light_augmentations() if light else []),
            *norm,
        ])
    return transforms.Compose([transforms.Resize((IMG_SIZE, IMG_SIZE)), *norm])


class ImageDataset(Dataset):
    """Dataset dari tabel ber-kolom relpath & label; citra selalu dikonversi ke RGB."""

    def __init__(self, df: pd.DataFrame, root: str, transform):
        self.relpaths = df["relpath"].tolist()
        self.labels = [int(v) for v in df["label"]]
        self.root = root
        self.transform = transform

    def __len__(self) -> int:
        return len(self.relpaths)

    def __getitem__(self, i: int):
        with Image.open(os.path.join(self.root, self.relpaths[i])) as im:
            img = im.convert("RGB")
        return self.transform(img), self.labels[i]
