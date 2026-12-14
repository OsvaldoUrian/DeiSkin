"""Build notebooks/05_evaluasi_lanjutan.ipynb and (optionally) execute it.

python scripts/build_eval_notebook.py            # build only
python scripts/build_eval_notebook.py --execute  # build and run every cell (CPU: about 1 hour)

The notebook carries the code that is NOT in 02_cv_experiments_kaggle.ipynb or 03_mix_kaggle.ipynb:
the evaluation scripts run after the Kaggle CV run (external test, explainability, lighting bias,
face-region experiments), the prototype app and the unit tests. All source files are embedded in the
notebook, written to a scratch folder (notebooks/_run05/) and run from there, so the original results
in hasil/ and paper/figures/ are never overwritten.
"""
import glob
import os
import sys

import nbformat as nbf

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
OUT = os.path.join(ROOT, "notebooks", "05_evaluasi_lanjutan.ipynb")

EMBED = (sorted(glob.glob(os.path.join(ROOT, "src", "skincv", "*.py")))
         + [os.path.join(ROOT, "scripts", f) for f in (
             "run_external.py", "run_xai.py", "run_light_bias.py", "region_demo.py", "run_region_external.py",
             "run_light_bias_regions.py", "finetune_regions.py", "plot_light_bias.py")]
         + [os.path.join(ROOT, "app", "deiskin_app.py"), os.path.join(ROOT, "app", "static", "index.html")]
         + sorted(glob.glob(os.path.join(ROOT, "tests", "*.py"))))

md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell


def embedded_files() -> str:
    lines = ["# Semua kode sumber disematkan di sini lalu ditulis ke folder kerja.", "FILES = {"]
    for p in EMBED:
        rel = os.path.relpath(p, ROOT).replace("\\", "/")
        lines.append(f"    {rel!r}: {open(p, encoding='utf-8').read()!r},")
    lines += ["}", "",
              "for rel, text in FILES.items():",
              "    dst = os.path.join(WORK, rel)",
              "    os.makedirs(os.path.dirname(dst), exist_ok=True)",
              "    with open(dst, 'w', encoding='utf-8') as f:",
              "        f.write(text)",
              "print(len(FILES), 'file kode ditulis ke', os.path.relpath(WORK, PROJECT))",
              "for rel in FILES: print('  ', rel)"]
    return "\n".join(lines)


SETUP = r'''import os, sys, json, shutil, zipfile, subprocess, time
import pandas as pd
from IPython.display import Image, display

# Folder proyek (notebook ada di notebooks/) dan folder kerja terpisah untuk run ini
PROJECT = os.path.abspath('..') if os.path.basename(os.getcwd()) == 'notebooks' else os.getcwd()
WORK = os.path.join(PROJECT, 'notebooks', '_run05')
os.makedirs(WORK, exist_ok=True)
PY = sys.executable

def run(script, *args, tail=25):
    """Jalankan satu skrip dari folder kerja dan tampilkan baris terakhir log-nya."""
    t0 = time.time()
    p = subprocess.run([PY, '-u', script, *args], cwd=WORK, capture_output=True, text=True,
                       encoding='utf-8', errors='replace', env={**os.environ, 'PYTHONIOENCODING': 'utf-8'})
    out = (p.stdout + p.stderr).strip().splitlines()
    print('\n'.join(out[-tail:]))
    print(f'--- {script} selesai dalam {time.time() - t0:.0f} s (exit {p.returncode})')
    if p.returncode != 0:
        raise RuntimeError(script + ' gagal')

import torch, timm, sklearn
print('Python', sys.version.split()[0], '| torch', torch.__version__, '| timm', timm.__version__,
      '| scikit-learn', sklearn.__version__, '| GPU:', torch.cuda.is_available())'''

DATA = r'''# Data: dataset Figshare (kurasi) dan Roboflow Skin types2 (uji eksternal), diekstrak ke folder kerja
FIG = os.path.join(WORK, 'data', 'figshare')
EXT = os.path.join(WORK, 'data', 'roboflow')
for zpath, dst in [(os.path.join(PROJECT, 'data', 'dataset_kulit_superclean.zip'), FIG),
                   (os.path.join(PROJECT, 'data', 'external', 'Skin types2.v1i.folder.zip'), EXT)]:
    if not os.path.isdir(dst):
        zipfile.ZipFile(zpath).extractall(dst)
    n = sum(len(fs) for _, _, fs in os.walk(dst))
    print(os.path.relpath(dst, WORK), ':', n, 'file')

# Checkpoint DeiSkin (deit_linear) 5 fold dan pembagian fold dari run Kaggle
os.makedirs(os.path.join(WORK, 'paper', 'figures'), exist_ok=True)  # skrip menyimpan figure di sini
RUN = os.path.join(WORK, 'hasil', 'kaggle_run1')
src_run = os.path.join(PROJECT, 'hasil', 'kaggle_run1')
os.makedirs(RUN, exist_ok=True)
shutil.copy(os.path.join(src_run, 'folds.csv'), RUN)
for k in range(5):
    d = os.path.join(RUN, 'runs', 'deit_linear', f'fold{k}')
    os.makedirs(d, exist_ok=True)
    if not os.path.exists(os.path.join(d, 'best.pth')):
        shutil.copy(os.path.join(src_run, 'runs', 'deit_linear', f'fold{k}', 'best.pth'), d)
print('checkpoint:', sorted(os.listdir(os.path.join(RUN, 'runs', 'deit_linear'))))'''

cells = [
    md("# DeiSkin: evaluasi lanjutan, prototipe aplikasi, dan unit test\n\n"
       "Notebook ini melengkapi dua notebook Kaggle:\n\n"
       "- `02_cv_experiments_kaggle.ipynb`: audit data, 5-fold CV, 4 konfigurasi (training di Kaggle GPU)\n"
       "- `03_mix_kaggle.ipynb`: training campuran Figshare : Roboflow = 20 : 80 (Kaggle GPU)\n\n"
       "Isinya adalah **semua kode lain** yang dipakai di penelitian, dan semuanya dijalankan di sini:\n\n"
       "| Bagian | Kode | Hasil di paper |\n|---|---|---|\n"
       "| 1. Unit test | `tests/` (66 test) | kode teruji |\n"
       "| 2. Uji eksternal | `scripts/run_external.py` | Figure 7, akurasi 13,3% |\n"
       "| 3. Explainable AI | `src/skincv/xai.py`, `scripts/run_xai.py` | Figure 6, deletion test |\n"
       "| 4. Bias cahaya | `scripts/run_light_bias.py` | Figure 8A–B |\n"
       "| 5. Uji per area wajah | `src/skincv/regions.py`, `scripts/run_region_external.py`, "
       "`scripts/run_light_bias_regions.py` | Figure 8C |\n"
       "| 6. Fine-tuning per area | `scripts/finetune_regions.py` | Discussion |\n"
       "| 7. Prototipe aplikasi | `app/deiskin_app.py`, `app/static/index.html` | demo |\n\n"
       "Model yang dievaluasi adalah lima checkpoint DeiSkin (`deit_linear`, satu per fold) dari run Kaggle. "
       "Semua kode ditulis dan dijalankan di folder kerja `notebooks/_run05/`, jadi hasil asli di `hasil/` "
       "tidak tertimpa. Angka di sini seharusnya sama dengan yang dilaporkan di paper. Dijalankan di CPU, "
       "total sekitar satu jam.\n\n"
       "Kode lengkap dan riwayatnya: https://github.com/OsvaldoUrian/DeiSkin (DOI 10.5281/zenodo.24940154)."),
    md("## 0. Persiapan"),
    code(SETUP),
    code(embedded_files()),
    code(DATA),
    md("## 1. Unit test\n\nMenguji pembagian fold, deteksi duplikat, harmonisasi, metrik, model, training, XAI, "
       "pemotongan area wajah, dan aplikasi."),
    code("run('-m', 'pytest', '-q', 'tests', tail=6)"),
    md("## 2. Uji eksternal (Roboflow Skin types2, 422 foto wajah, tanpa training ulang)\n\n"
       "Lima model fold dan ensemble-nya diuji pada citra utuh dan potongan tengah 50%. Skrip juga mengecek "
       "bahwa tidak ada foto eksternal yang sama dengan citra data latih."),
    code("run('scripts/run_external.py', '--ext', EXT, '--data', FIG, '--run', RUN, "
         "'--out', os.path.join(WORK, 'hasil', 'external'))\n"
         "ext = json.load(open(os.path.join(WORK, 'hasil', 'external', 'external_summary.json')))\n"
         "fi = ext['full_image']\n"
         "print(f\"\\nakurasi {fi['accuracy_mean']*100:.2f} ± {fi['accuracy_std']*100:.2f} % (paper: 13,32 %), \"\n"
         "      f\"prediksi Sensitive {fi['pred_sensitive_mean']*100:.1f} %, overlap dengan data latih: \"\n"
         "      f\"{ext['overlap']['overlapping_with_internal']}\")\n"
         "pd.read_csv(os.path.join(WORK, 'hasil', 'external', 'external_per_fold.csv'))"),
    code("display(Image(os.path.join(WORK, 'paper', 'figures', 'Figure 7.png'), width=560))"),
    md("## 3. Explainable AI: attention rollout vs Grad-CAM + deletion test\n\n"
       "Peta penjelasan dihitung untuk tiap citra uji (model fold k pada fold uji k). Deletion test menutup "
       "20% / 50% patch paling penting dan mengukur akurasi; peta yang setia harus menurunkan akurasi lebih "
       "banyak daripada patch acak."),
    code("run('scripts/run_xai.py', '--data', FIG, '--run', RUN, '--out', os.path.join(WORK, 'hasil', 'xai'))\n"
         "xai = json.load(open(os.path.join(WORK, 'hasil', 'xai', 'xai_summary.json')))\n"
         "print('paper: rollout_20 0.9853, gradcam_20 0.9465, random_20 0.9879')\n"
         "pd.DataFrame(xai['deletion'], index=['akurasi']).T"),
    md("Gambar contoh peta atensi (Figure 6 di paper) berisi foto wajah dari dataset, jadi tidak ditampilkan "
       "di notebook ini."),
    md("## 4. Bias cahaya: apakah foto terang diprediksi Oily?\n\n"
       "Citra uji digelapkan/diterangkan dengan faktor 0,5–1,8 sebelum diprediksi."),
    code("run('scripts/run_light_bias.py', '--data', FIG, '--ext', EXT, '--run', RUN, "
         "'--out', os.path.join(WORK, 'hasil', 'light_bias'))\n"
         "pd.read_csv(os.path.join(WORK, 'hasil', 'light_bias', 'brightness_overall.csv'))"),
    md("## 5. Uji per area wajah (dahi, pipi kiri, pipi kanan)\n\n"
       "Wajah dideteksi dengan Haar cascade OpenCV, lalu area dahi dan pipi dipotong dan diklasifikasi. "
       "Setelah itu potongan area diuji dengan berbagai tingkat kecerahan (Figure 8C)."),
    code("run('scripts/run_region_external.py', '--ext', EXT, '--out', os.path.join(WORK, 'hasil', 'region_external'))\n"
         "run('scripts/run_light_bias_regions.py', '--ext', EXT, '--run', RUN)\n"
         "run('scripts/plot_light_bias.py')\n"
         "display(Image(os.path.join(WORK, 'paper', 'figures', 'Figure 8.png'), width=900))"),
    md("## 6. Fine-tuning dengan potongan area wajah Roboflow\n\n"
       "Mencoba melatih ulang DeiSkin (mulai dari checkpoint fold 0) dengan potongan dahi dan pipi dari "
       "foto Roboflow. Ini bagian paling lama (sekitar 20 menit di CPU)."),
    code("run('scripts/finetune_regions.py', '--ext', EXT, '--work', os.path.join(WORK, 'tmp_crops'), "
         "'--out', os.path.join(WORK, 'hasil', 'region_finetune'), tail=30)"),
    md("## 7. Prototipe aplikasi\n\n"
       "Aplikasi Flask dijalankan dengan test client (tanpa membuka server): tiga foto close-up dikirim ke "
       "endpoint `/api/regions`, lalu ensemble lima model memberi label per area dan kesimpulan voting. "
       "Untuk demo langsung: `python app/deiskin_app.py` lalu buka http://127.0.0.1:5000."),
    code(r'''sys.path.insert(0, os.path.join(WORK, 'app')); sys.path.insert(0, os.path.join(WORK, 'src'))
import importlib, glob
import deiskin_app; importlib.reload(deiskin_app)
client = deiskin_app.create_app().test_client()
# tiga contoh close-up kulit kering dari data uji Figshare
paths = sorted(glob.glob(os.path.join(FIG, 'test', 'Dry', '*.jpg')))[:3]
files = {name: (open(p, 'rb'), os.path.basename(p)) for name, p in zip(['dahi', 'pipi_kiri', 'pipi_kanan'], paths)}
r = client.post('/api/regions', data=files, content_type='multipart/form-data')
res = r.get_json()
print('status', r.status_code)
for reg in res['regions']:
    print(f"{reg['name']:<11} -> {reg['label']:<12} {reg['confidence'] * 100:.1f} %")
print('Kesimpulan:', res['conclusion']['label'], '|', res['conclusion']['reason'])'''),
    md("## Ringkasan\n\n"
       "- Semua kode penelitian ada di tiga notebook: 02 (CV di Kaggle), 03 (training campuran di Kaggle), "
       "dan notebook ini (evaluasi lanjutan, aplikasi, unit test).\n"
       "- Hasil run ulang di atas bisa dibandingkan dengan angka di paper: uji eksternal 13,3%, deletion test "
       "Grad-CAM 94,65% vs rollout 98,53% vs acak 98,79%, recall Oily turun saat citra diterangkan."),
]

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}

if "--execute" in sys.argv:
    from nbclient import NotebookClient
    NotebookClient(nb, timeout=7200, kernel_name="python3",
                   resources={"metadata": {"path": os.path.join(ROOT, "notebooks")}}).execute()
nbf.write(nb, OUT)
print("wrote", OUT)
