"""Smoke test: jalankan SEL-SEL notebook (Colab atau Kaggle) di CPU pada subset kecil data asli.

python scripts/smoke_cv.py --zip data/dataset_kulit_superclean.zip --out <folder-scratch> [--variant kaggle]
Bagian khusus platform (pip, Drive, /kaggle/...) diganti path lokal; 2 fold, epoch 1+1, tanpa bobot pretrained.
Varian Kaggle menyajikan dataset sebagai zip di folder input tiruan (meniru dataset Kaggle).
"""
import argparse
import os
import random
import shutil
import zipfile

import nbformat

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
NB = {
    "colab": os.path.join(ROOT, "notebooks", "02_cv_experiments.ipynb"),
    "kaggle": os.path.join(ROOT, "notebooks", "02_cv_experiments_kaggle.ipynb"),
}
PER_SPLIT = {"train": 8, "valid": 3, "test": 3}


def make_subset_zip(src_zip: str, work: str) -> str:
    full = os.path.join(work, "full")
    if not os.path.exists(full):
        with zipfile.ZipFile(src_zip) as z:
            z.extractall(full)
    rng = random.Random(0)
    out_zip = os.path.join(work, "subset.zip")
    with zipfile.ZipFile(out_zip, "w") as z:
        for split, n in PER_SPLIT.items():
            for cls in sorted(os.listdir(os.path.join(full, split))):
                files = sorted(os.listdir(os.path.join(full, split, cls)))
                for f in rng.sample(files, min(n, len(files))):
                    z.write(os.path.join(full, split, cls, f), f"{split}/{cls}/{f}")
    return out_zip


def platform_subs(variant: str, work: str, subset_zip: str, out: str):
    if variant == "colab":
        return [
            ("from google.colab import drive\n", ""),
            ("drive.mount('/content/drive')\n", ""),
            ("PROJECT = '/content/drive/MyDrive/Riset-Jenis-Kulit-DeiT'", f"PROJECT = {ROOT!r}"),
            ("ZIP     = '/content/drive/MyDrive/dataset_kulit_superclean.zip'", f"ZIP = {subset_zip!r}"),
            ("OUT     = os.path.join(PROJECT, 'hasil')", f"OUT = {out!r}"),
            ("DATA    = '/content/data'", f"DATA = {os.path.join(work, 'data')!r}"),
            ("DATA_H  = '/content/data_harmonized'", f"DATA_H = {os.path.join(work, 'data_h')!r}"),
        ]
    kin = os.path.join(work, "kaggle_input", "dataset-kulit")
    os.makedirs(kin, exist_ok=True)
    shutil.copy(subset_zip, os.path.join(kin, "dataset_kulit_superclean.zip"))
    return [
        ("WORK   = '/kaggle/working'", f"WORK = {work!r}"),
        ("INPUT  = '/kaggle/input'", f"INPUT = {os.path.dirname(kin)!r}"),
        ("TMP    = '/tmp'", f"TMP = {os.path.join(work, 'tmp')!r}"),
    ]


def patched_cells(variant: str, work: str, subset_zip: str):
    nb = nbformat.read(NB[variant], as_version=4)
    out = os.path.join(work, "hasil")
    subs = [("!pip install -q timm\n", "")] + platform_subs(variant, work, subset_zip, out) + [
        ("CFG = TrainConfig()", "CFG = TrainConfig(stage1_epochs=1, stage2_epochs=1, batch_size=8, num_workers=0)"),
        ("N_FOLDS = 5", "N_FOLDS = 2"),
        ("PRETRAINED = True", "PRETRAINED = False"),
        ("n_splits=N_FOLDS)", "n_splits=N_FOLDS, inner_splits=2)"),
    ]
    used = set()
    for cell in nb.cells:
        if cell.cell_type != "code":
            continue
        src = cell.source
        for a, b in subs:
            if a in src:
                src = src.replace(a, b)
                used.add(a)
        yield src
    missing = [a for a, _ in subs if a not in used]
    assert not missing, f"Pola notebook berubah, tidak ditemukan: {missing}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--variant", choices=sorted(NB), default="colab")
    a = ap.parse_args()
    base = os.path.abspath(a.out)
    work = os.path.join(base, a.variant)
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work, exist_ok=True)
    subset = make_subset_zip(os.path.abspath(a.zip), base)
    ns = {"display": print, "__name__": "__smoke__"}
    for i, src in enumerate(patched_cells(a.variant, work, subset)):
        print(f"\n===== sel kode {i} =====")
        exec(compile(src, f"<cell {i}>", "exec"), ns)
    out = os.path.join(work, "hasil")
    expected = ["folds.csv", "environment.txt", "summary_per_fold.csv", "summary_mean_std.csv", "mcnemar.csv",
                "summary_per_class.csv", "summary_per_class_pooled.csv",
                "metadata_rule_normal.json", "equivalence.json", "figures/macro_f1_bars.png",
                "figures/cm_deit_linear.png", "runs/deit_linear/original_split/metrics.json",
                "runs/deit_linear/fold0/best.pth"]
    if a.variant == "kaggle":
        expected.append(os.path.join("..", "hasil.zip"))
    missing = [e for e in expected if not os.path.exists(os.path.join(out, e))]
    assert not missing, f"Output hilang: {missing}"
    print(f"\nSMOKE OK ({a.variant}) — semua output ada di", out)


if __name__ == "__main__":
    main()
