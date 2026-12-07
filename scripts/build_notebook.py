"""Generate notebook eksperimen untuk Colab dan Kaggle (run: python scripts/build_notebook.py).

- notebooks/02_cv_experiments.ipynb         -> Google Colab (kode dibaca dari MyDrive/.../src)
- notebooks/02_cv_experiments_kaggle.ipynb  -> Kaggle (kode src/skincv disematkan di notebook)
"""
import glob
import os

import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
OUTS = {
    "colab": os.path.join(ROOT, "notebooks", "02_cv_experiments.ipynb"),
    "kaggle": os.path.join(ROOT, "notebooks", "02_cv_experiments_kaggle.ipynb"),
}

md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell

INTRO_COMMON = """# Eksperimen CV — Klasifikasi Jenis Kulit dengan DeiT-Tiny

Notebook ini menjalankan desain di `docs/2026-12-01-desain-eksperimen-cv.md`:
stratified group 5-fold CV untuk 4 konfigurasi (`deit_linear`, `deit_conv`, `cnn_mobilenetv2`,
`deit_linear_harmonized`) + 1 run split asli.
"""

INTRO = {
    "colab": INTRO_COMMON + """
**Persiapan (sekali saja):**
1. Di `MyDrive/`, buat folder `Riset-Jenis-Kulit-DeiT/` berisi subfolder `src/` dan `notebooks/`.
2. Pastikan `MyDrive/dataset_kulit_superclean.zip` ada.
3. Runtime → Change runtime type → **T4 GPU**.

Semua hasil tersimpan di `MyDrive/Riset-Jenis-Kulit-DeiT/hasil/`. Kalau runtime putus, jalankan ulang
dari atas — run yang sudah selesai otomatis dilewati.""",
    "kaggle": INTRO_COMMON + """
**Persiapan (sekali saja):**
1. *Add Input* → dataset berisi `dataset_kulit_superclean.zip` (Kaggle mengekstraknya otomatis).
2. Settings → Accelerator **GPU T4** dan **Internet on** (untuk mengunduh bobot pretrained).
3. Jalankan dengan **Save Version → Save & Run All (Commit)** agar berjalan di server sampai selesai.

Kode paket `skincv` sudah disematkan di sel pertama. Semua hasil ada di `/kaggle/working/hasil/`
dan dibungkus menjadi `/kaggle/working/hasil.zip` (tab *Output* setelah commit selesai).""",
}

COMMON_IMPORTS = """
import numpy as np, pandas as pd, torch
from skincv import CLASS_NAMES
from skincv.data import scan_dataset, load_or_make_fold_table
from skincv.grouping import find_groups
from skincv.harmonize import harmonize_dataset
from skincv.metrics import metadata_rule_normal, summarize, summarize_per_class, mcnemar_exact, compute_metrics
from skincv.models import PureLinearPatchEmbed
from skincv.runner import run_fold, run_original_split, collect_results, collect_per_class, pooled_predictions, write_environment
from skincv.train import TrainConfig
from skincv import plots

CFG = TrainConfig()  # nilai default = desain (batch 16, 5+35 epoch, patience 10, ...)
N_FOLDS = 5
PRETRAINED = True
HARMONIZE_SIZE = 128  # < 150 px (resolusi terkecil) agar semua citra di-resample; lihat bagian 4
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('Device:', DEVICE, torch.cuda.get_device_name(0) if DEVICE.type == 'cuda' else '')
write_environment(os.path.join(OUT, 'environment.txt'))
print(open(os.path.join(OUT, 'environment.txt')).read())"""


def embedded_src() -> str:
    files = {}
    for p in sorted(glob.glob(os.path.join(ROOT, "src", "skincv", "*.py"))):
        with open(p, encoding="utf-8") as fh:
            files["skincv/" + os.path.basename(p)] = fh.read()
    return "SKINCV_FILES = {\n" + "".join(f"    {k!r}: {v!r},\n" for k, v in files.items()) + "}\n"


SETUP = {
    "colab": """!pip install -q timm
import os, sys, json, zipfile
from google.colab import drive
drive.mount('/content/drive')

PROJECT = '/content/drive/MyDrive/Riset-Jenis-Kulit-DeiT'
ZIP     = '/content/drive/MyDrive/dataset_kulit_superclean.zip'
OUT     = os.path.join(PROJECT, 'hasil')
DATA    = '/content/data'
DATA_H  = '/content/data_harmonized'
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, os.path.join(PROJECT, 'src'))

if not os.path.exists(DATA):
    with zipfile.ZipFile(ZIP) as z:
        z.extractall(DATA)
""" + COMMON_IMPORTS,
    "kaggle": """!pip install -q timm
import os, sys, json, glob, zipfile, shutil
WORK   = '/kaggle/working'
INPUT  = '/kaggle/input'
TMP    = '/tmp'
OUT    = os.path.join(WORK, 'hasil')
SRC    = os.path.join(WORK, 'src')
DATA_H = os.path.join(TMP, 'data_harmonized')
os.makedirs(OUT, exist_ok=True)

# --- Paket skincv (disematkan dari src/skincv saat notebook dibuat) ---
@@EMBEDDED@@
for rel, txt in SKINCV_FILES.items():
    path = os.path.join(SRC, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as fh:
        fh.write(txt)
sys.path.insert(0, SRC)

def find_data_root(base):
    for root, dirs, _ in os.walk(base):
        if {'train', 'valid', 'test'} <= set(dirs):
            return root
    zips = sorted(glob.glob(os.path.join(base, '**', '*.zip'), recursive=True))
    if zips:
        dst = os.path.join(TMP, 'data')
        if not os.path.exists(dst):
            with zipfile.ZipFile(zips[0]) as z:
                z.extractall(dst)
        for root, dirs, _ in os.walk(dst):
            if {'train', 'valid', 'test'} <= set(dirs):
                return root
    raise FileNotFoundError(f'Folder train/valid/test tidak ditemukan di {base}. Tambahkan dataset lewat Add Input.')

DATA = find_data_root(INPUT)
print('DATA:', DATA)
""" + COMMON_IMPORTS,
}

BODY = [
    md("## 1. Data, grup duplikat, dan pembagian fold"),
    code("""df = scan_dataset(DATA)
print('Jumlah citra:', len(df))
print(pd.crosstab(df.class_name, df.orig_split))

groups = find_groups([os.path.join(DATA, p) for p in df.relpath])
sizes = pd.Series(groups).value_counts()
print('Grup berisi >1 citra:', (sizes > 1).sum(), '| ukuran grup:', sizes.value_counts().to_dict())
mixed = pd.DataFrame(dict(g=groups, l=df.label)).groupby('g').l.nunique().gt(1).sum()
print('Grup dengan label campur (harus 0):', mixed)

folds = load_or_make_fold_table(DATA, os.path.join(OUT, 'folds.csv'), n_splits=N_FOLDS)
print(pd.crosstab([folds[folds.role == 'test'].fold], folds[folds.role == 'test'].label.map(dict(enumerate(CLASS_NAMES)))))"""),
    md("## 2. Cek sanity: menebak kelas Normal hanya dari metadata file (tanpa training)"),
    code("""rule = metadata_rule_normal(DATA, df)
print(json.dumps(rule, indent=2))
json.dump(rule, open(os.path.join(OUT, 'metadata_rule_normal.json'), 'w'), indent=2)"""),
    md("## 3. Uji kesetaraan PureLinearPatchEmbed vs Conv2d (bobot pretrained)"),
    code("""import timm
deit = timm.create_model('deit_tiny_patch16_224', pretrained=PRETRAINED).eval()
lin = PureLinearPatchEmbed(deit.patch_embed).eval()
x = torch.randn(4, 3, 224, 224)
with torch.no_grad():
    diff = (deit.patch_embed(x) - lin(x)).abs().max().item()
print(f'Selisih maksimum: {diff:.2e}  (target < 1e-5)')
json.dump({'max_abs_diff': diff}, open(os.path.join(OUT, 'equivalence.json'), 'w'))"""),
    md("""## 4. Dataset harmonized (semua citra → HARMONIZE_SIZE px, JPEG q75)

Ukuran 128 px dipilih (lebih kecil dari resolusi terkecil di dataset, 150 px) supaya **semua** citra
di semua kelas melewati proses yang sama: decode → resize bicubic → JPEG q75. Dengan 150 px, 242 citra
Normal hanya akan di-encode ulang sementara kelas lain di-resample, sehingga jejak pemrosesan masih bisa
berbeda antar kelas. Sisa perbedaan yang mungkin tetap ada (mis. riwayat kompresi sebelum harmonisasi)
dibahas di Limitations."""),
    code("""n = harmonize_dataset(DATA, DATA_H, size=HARMONIZE_SIZE)
print('File harmonized:', n)
assert list(scan_dataset(DATA_H).relpath) == list(df.relpath)

from PIL import Image
def file_meta(root, rel):
    with Image.open(os.path.join(root, rel)) as im:
        return f"{im.size[0]}x{im.size[1]} q{'~95+' if im.quantization[0][0] <= 2 else '~75' if im.quantization[0][0] == 8 else im.quantization[0][0]}"
for name, root in [('ASLI', DATA), ('HARMONIZED', DATA_H)]:
    meta = df.relpath.map(lambda r: file_meta(root, r))
    print()
    print(f'Metadata file per kelas — {name}:')
    print(pd.crosstab(df.class_name, meta))"""),
    md("## 5. Training 5-fold per konfigurasi\nSetiap sel bisa dijalankan terpisah. Run yang sudah punya `metrics.json` dilewati."),
]

for config, root, ckpt in [
    ("deit_linear", "DATA", True),
    ("deit_conv", "DATA", False),
    ("cnn_mobilenetv2", "DATA", False),
    ("deit_linear_harmonized", "DATA_H", False),
]:
    BODY.append(md(f"### `{config}`"))
    BODY.append(code(
        f"""for k in range(N_FOLDS):
    m = run_fold('{config}', k, folds, {root}, OUT, CFG, DEVICE, save_ckpt={ckpt}, pretrained=PRETRAINED)
    print(f"{config} fold {{k}}: acc={{m['accuracy']:.4f}} macroF1={{m['macro_f1']:.4f}} best_epoch={{m['best_epoch']}}")"""))

BODY += [
    md("## 6. Run pembanding: split asli (1.008 / 71 / 79)"),
    code("""m = run_original_split('deit_linear', DATA, OUT, CFG, DEVICE, pretrained=PRETRAINED)
print(json.dumps({k: m[k] for k in ['accuracy', 'macro_precision', 'macro_recall', 'macro_f1']}, indent=2))"""),
    md("## 7. Ringkasan, McNemar, dan gambar"),
    code("""per_fold = collect_results(OUT)
per_fold = per_fold[per_fold.fold >= 0]
per_fold.to_csv(os.path.join(OUT, 'summary_per_fold.csv'), index=False)
summary = summarize(per_fold)
summary.to_csv(os.path.join(OUT, 'summary_mean_std.csv'), index=False)
display(summary)

per_class = summarize_per_class(collect_per_class(OUT))
per_class.to_csv(os.path.join(OUT, 'summary_per_class.csv'), index=False)
display(per_class)

pooled_rows = []
for config in sorted(per_fold.config.unique()):
    pp = pooled_predictions(OUT, config)
    for cls, v in compute_metrics(pp.y_true, pp.y_pred, CLASS_NAMES)['per_class'].items():
        pooled_rows.append(dict(config=config, class_name=cls, **v))
pd.DataFrame(pooled_rows).to_csv(os.path.join(OUT, 'summary_per_class_pooled.csv'), index=False)

base = pooled_predictions(OUT, 'deit_linear')
rows = []
for other in ['deit_conv', 'cnn_mobilenetv2', 'deit_linear_harmonized']:
    o = pooled_predictions(OUT, other).set_index('relpath').loc[base.relpath]
    r = mcnemar_exact(base.y_true.values, base.y_pred.values, o.y_pred.values)
    rows.append(dict(model_a='deit_linear', model_b=other, **r))
mc = pd.DataFrame(rows)
mc.to_csv(os.path.join(OUT, 'mcnemar.csv'), index=False)
display(mc)"""),
    code("""FIG = os.path.join(OUT, 'figures'); os.makedirs(FIG, exist_ok=True)
for config in ['deit_linear', 'deit_conv', 'cnn_mobilenetv2', 'deit_linear_harmonized']:
    pp = pooled_predictions(OUT, config)
    cm = np.array(compute_metrics(pp.y_true, pp.y_pred, CLASS_NAMES)['confusion'])
    plots.plot_confusion(cm, CLASS_NAMES, f'{config} (pooled over {N_FOLDS} folds)', os.path.join(FIG, f'cm_{config}.png'))
    for k in range(N_FOLDS):
        h = pd.read_csv(os.path.join(OUT, 'runs', config, f'fold{k}', 'history.csv'))
        plots.plot_history(h, f'{config} fold {k}', os.path.join(FIG, f'history_{config}_fold{k}.png'))
plots.plot_f1_bars(summary, os.path.join(FIG, 'macro_f1_bars.png'))
print('Gambar tersimpan di', FIG)"""),
]

TAIL = {
    "colab": [],
    "kaggle": [
        md("## 8. Bungkus semua hasil (unduh dari tab *Output*)"),
        code("""archive = shutil.make_archive(os.path.join(WORK, 'hasil'), 'zip', OUT)
print('Arsip hasil:', archive, f'({os.path.getsize(archive) / 2**20:.1f} MB)')"""),
    ],
}

METADATA = {
    "colab": {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
              "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
    "kaggle": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
               "language_info": {"name": "python"}},
}


def build(platform: str) -> nbf.NotebookNode:
    setup = SETUP[platform].replace("@@EMBEDDED@@", embedded_src())
    cells = [md(INTRO[platform]), code(setup)] + [nbf.from_dict(c) for c in BODY] + TAIL[platform]
    nb = nbf.v4.new_notebook(cells=cells, metadata=METADATA[platform])
    nbf.validate(nb)
    return nb


if __name__ == "__main__":
    for platform, path in OUTS.items():
        nb = build(platform)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        nbf.write(nb, path)
        print("wrote", os.path.relpath(path, ROOT), "cells:", len(nb.cells))
