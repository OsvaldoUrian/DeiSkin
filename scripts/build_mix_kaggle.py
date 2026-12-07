"""Paket Kaggle untuk eksperimen campuran (run_mix.py) — dijalankan di GPU karena RAM laptop tidak cukup.

python scripts/build_mix_kaggle.py --fig <root Figshare> --ext <root Roboflow>
  ->  data/deiskin_mix_data.zip      (upload sebagai Kaggle Dataset)
  ->  notebooks/03_mix_kaggle.ipynb  (kode skincv + run_mix.py + plot disematkan)

Isi zip: fig/<split>/<Kelas>/ (4 kelas, file asli) dan rf/<split>/<kelas>/ (1 file per foto sumber Roboflow,
di-resize 256×256, JPEG q95; data latih di-resize lagi ke 256 di cache, jadi tidak mengubah input model).
"""
import argparse
import io
import os
import sys
import zipfile

import nbformat
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from run_mix import scan  # noqa: E402

SRC_FILES = ["src/skincv/__init__.py", "src/skincv/grouping.py", "src/skincv/data.py", "src/skincv/models.py",
             "src/skincv/train.py", "src/skincv/metrics.py", "scripts/run_mix.py", "scripts/plot_mix.py"]


def _entries(fig, ext):
    """(nama di zip, bytes) untuk setiap citra pool."""
    df = scan(fig, ext)
    for r in df.itertuples():
        if r.source == "figshare":
            yield "fig/" + os.path.relpath(r.src_path, fig).replace("\\", "/"), open(r.src_path, "rb").read()
        else:
            buf = io.BytesIO()
            Image.open(r.src_path).convert("RGB").resize((256, 256), Image.BICUBIC).save(buf, "JPEG", quality=95)
            yield "rf/" + os.path.relpath(r.src_path, ext).replace("\\", "/"), buf.getvalue()


def build_zip(fig, ext, out):
    n = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in _entries(fig, ext):
            z.writestr(name, data)
            n += 1
    print("wrote", out, f"{os.path.getsize(out) / 1e6:.1f} MB,", n, "images")


def build_parts(fig, ext, out_dir, max_bytes=9_000_000):
    """Beberapa zip < 10 MB (batas upload lewat ekstensi browser); struktur fig/ & rf/ dipertahankan."""
    os.makedirs(out_dir, exist_ok=True)
    for f in os.listdir(out_dir):
        os.remove(os.path.join(out_dir, f))
    part, size, z = 0, 0, None
    for name, data in _entries(fig, ext):
        if z is None or size + len(data) > max_bytes:
            if z:
                z.close()
            part += 1
            z = zipfile.ZipFile(os.path.join(out_dir, f"deiskin_mix_part{part}.zip"), "w", zipfile.ZIP_STORED)
            size = 0
        z.writestr(name, data)
        size += len(data)
    z.close()
    for f in sorted(os.listdir(out_dir)):
        print(f, f"{os.path.getsize(os.path.join(out_dir, f)) / 1e6:.2f} MB")


def build_notebook(out):
    nb = nbformat.v4.new_notebook()
    cells = [nbformat.v4.new_markdown_cell(
        "# DeiSkin — eksperimen campuran Figshare + Roboflow (20 : 80)\n"
        "Saran dosen 2 Des 2026. Settings: **Accelerator = GPU T4**, Internet on. Tambahkan dataset "
        "`deiskin_mix_data` (berisi folder `fig/` dan `rf/`) lewat *Add Input*. Lalu **Run All**.\n\n"
        "Hasil: `/kaggle/working/hasil_mix.zip` (tab Output / panel kanan → download).")]
    cells.append(nbformat.v4.new_code_cell("!pip install -q timm"))
    writer = ["import os", "FILES = {}"]
    for rel in SRC_FILES:
        code = open(os.path.join(ROOT, rel), encoding="utf-8").read()
        writer.append(f"FILES[{rel!r}] = {code!r}")
    writer += ["for rel, code in FILES.items():",
               "    p = os.path.join('/kaggle/working/proj', rel)",
               "    os.makedirs(os.path.dirname(p), exist_ok=True)",
               "    open(p, 'w', encoding='utf-8').write(code)",
               "print('kode ditulis:', len(FILES), 'file')"]
    cells.append(nbformat.v4.new_code_cell("\n".join(writer)))
    cells.append(nbformat.v4.new_code_cell(
        "# Gabungkan semua bagian dataset (zip bisa sudah diekstrak Kaggle atau masih berupa .zip)\n"
        "import glob, os, shutil, zipfile, torch\n"
        "DATA = '/kaggle/working/data'\n"
        "os.makedirs(DATA, exist_ok=True)\n"
        "for z in glob.glob('/kaggle/input/**/*.zip', recursive=True):\n"
        "    zipfile.ZipFile(z).extractall(DATA)\n"
        "for top in ('fig', 'rf'):\n"
        "    for d in glob.glob(f'/kaggle/input/**/{top}', recursive=True):\n"
        "        if os.path.isdir(d) and not d.startswith(DATA):\n"
        "            shutil.copytree(d, os.path.join(DATA, top), dirs_exist_ok=True)\n"
        "n = {t: sum(len(f) for _, _, f in os.walk(os.path.join(DATA, t))) for t in ('fig', 'rf')}\n"
        "print('citra:', n, '(harus fig 907, rf 1430)')\n"
        "assert n == {'fig': 907, 'rf': 1430}, 'Dataset belum lengkap: cek Add Input'\n"
        "print('GPU:', torch.cuda.is_available() and torch.cuda.get_device_name(0))"))
    cells.append(nbformat.v4.new_code_cell(
        "%cd /kaggle/working/proj\n"
        "!python -u scripts/run_mix.py --fig {DATA}/fig --ext {DATA}/rf --work /kaggle/working/work "
        "--out /kaggle/working/proj/hasil/mix --workers 2 2>&1 | grep -v -i warning"))
    cells.append(nbformat.v4.new_code_cell(
        "!mkdir -p paper/figures && python scripts/plot_mix.py\n"
        "!cp paper/figures/'Figure 9.png' hasil/mix/\n"
        "!cd hasil && zip -qr /kaggle/working/hasil_mix.zip mix -x '*.pth' && ls -la /kaggle/working/hasil_mix.zip"))
    nb.cells = cells
    nb.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}}
    nbformat.write(nb, out)
    print("wrote", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fig", required=True)
    ap.add_argument("--ext", required=True)
    a = ap.parse_args()
    build_zip(a.fig, a.ext, os.path.join(ROOT, "data", "deiskin_mix_data.zip"))
    build_parts(a.fig, a.ext, os.path.join(ROOT, "data", "kaggle_parts"))
    build_notebook(os.path.join(ROOT, "notebooks", "03_mix_kaggle.ipynb"))
