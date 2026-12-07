"""Build and execute notebooks/04_ringkasan_hasil.ipynb.

The notebook does no training. It reads the result files that the Kaggle runs
(02_cv_experiments_kaggle, 03_mix_kaggle) and the local evaluation scripts wrote
under hasil/, and shows the tables and figures used in the paper and slides.

Run from the project root:  .venv/Scripts/python.exe scripts/make_results_notebook.py
"""
import os

import nbformat
from nbclient import NotebookClient

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "notebooks", "04_ringkasan_hasil.ipynb")

md = nbformat.v4.new_markdown_cell
code = nbformat.v4.new_code_cell

cells = [
    md("# DeiSkin: ringkasan hasil eksperimen\n\n"
       "Notebook ini **tidak melatih model**. Isinya membaca file hasil yang ditulis oleh:\n\n"
       "- `02_cv_experiments_kaggle.ipynb`: 5-fold CV, 4 konfigurasi (Kaggle GPU) → `hasil/kaggle_run1/`\n"
       "- skrip evaluasi lokal: uji eksternal, XAI, bias cahaya → `hasil/external/`, `hasil/xai/`, `hasil/light_bias/`\n"
       "- `03_mix_kaggle.ipynb`: training campuran Figshare:Roboflow 20:80 (Kaggle GPU) → `hasil/mix/`\n\n"
       "Kode lengkap: https://github.com/OsvaldoUrian/DeiSkin (DOI 10.5281/zenodo.24940154)."),
    code("import os, json\n"
         "import pandas as pd\n"
         "from IPython.display import Image, display\n"
         "pd.set_option('display.precision', 4)\n"
         "ROOT = os.path.abspath('..') if os.path.basename(os.getcwd()) == 'notebooks' else os.getcwd()\n"
         "H = lambda *p: os.path.join(ROOT, 'hasil', *p)\n"
         "F = lambda name: os.path.join(ROOT, 'paper', 'figures', name)\n"
         "print('folder hasil ada:', os.path.isdir(H()))"),
    md("## 1. Cross-validation 5-fold (dataset Figshare, 5 kelas, 1.158 citra)"),
    code("cv = pd.read_csv(H('kaggle_run1', 'summary_mean_std.csv'))\n"
         "tab = pd.DataFrame({\n"
         "    'config': cv.config,\n"
         "    'accuracy (%)': (cv.accuracy_mean*100).round(2).astype(str) + ' ± ' + (cv.accuracy_std*100).round(2).astype(str),\n"
         "    'macro-F1': cv.macro_f1_mean.round(3).astype(str) + ' ± ' + cv.macro_f1_std.round(3).astype(str),\n"
         "})\n"
         "tab"),
    code("pd.read_csv(H('kaggle_run1', 'summary_per_fold.csv'))"),
    md("### Uji McNemar (prediksi out-of-fold digabung)"),
    code("pd.read_csv(H('kaggle_run1', 'mcnemar.csv'))"),
    md("### Per kelas (pooled)"),
    code("pd.read_csv(H('kaggle_run1', 'summary_per_class_pooled.csv'))"),
    code("display(Image(H('kaggle_run1', 'figures', 'cm_deit_linear.png'), width=520))\n"
         "display(Image(H('kaggle_run1', 'figures', 'macro_f1_bars.png'), width=620))\n"
         "display(Image(H('kaggle_run1', 'figures', 'history_deit_linear_fold0.png'), width=620))"),
    md("## 2. Uji eksternal (Roboflow, 422 citra, 4 kelas bersama)"),
    code("ext = json.load(open(H('external', 'external_summary.json')))\n"
         "print('jumlah citra:', ext['n_images'], ext['class_counts'])\n"
         "print('overlap dengan data internal:', ext['overlap']['overlapping_with_internal'])\n"
         "fi = ext['full_image']\n"
         "print(f\"akurasi {fi['accuracy_mean']*100:.2f} ± {fi['accuracy_std']*100:.2f} %, macro-F1 {fi['macro_f1_mean']:.3f}\")\n"
         "print(f\"porsi prediksi 'Sensitive' (kelas yang tidak ada di data eksternal): {fi['pred_sensitive_mean']*100:.1f} %\")\n"
         "pd.read_csv(H('external', 'external_per_fold.csv'))"),
    code("display(Image(F('Figure 7.png'), width=760))"),
    md("## 3. Explainability (attention rollout vs Grad-CAM, uji deletion)"),
    code("xai = json.load(open(H('xai', 'xai_summary.json')))\n"
         "pd.DataFrame(xai['deletion'], index=['accuracy']).T"),
    md("Contoh peta atensi (Figure 6 di paper) tidak ditampilkan di sini karena berisi foto wajah orang."),
    md("## 4. Bias cahaya: apakah foto terang jadi diprediksi Oily?"),
    code("pd.read_csv(H('light_bias', 'brightness_overall.csv'))"),
    code("display(Image(F('Figure 8.png'), width=760))"),
    md("## 5. Training campuran Figshare : Roboflow = 20 : 80 (4 kelas)\n\n"
       "Baseline kelas mayoritas: Figshare 29,7 %, Roboflow 33,6 %."),
    code("mix = pd.read_csv(H('mix', 'summary_table.csv'))\n"
         "mix"),
    code("pd.read_csv(H('mix', 'light_sweep.csv')).head(20)"),
    code("display(Image(F('Figure 9.png'), width=760))"),
    md("## Kesimpulan singkat\n\n"
       "- DeiT-Tiny (DeiSkin) 98,88 % pada CV internal, lebih tinggi dari MobileNetV2 96,29 % (McNemar p < 0,001).\n"
       "- Pada data eksternal Roboflow akurasi turun ke 13 %: model belum generalisasi ke foto dari sumber lain.\n"
       "- Training campuran 20:80 menjaga akurasi Figshare (~96 %) tetapi akurasi Roboflow tetap ~34 %, setara baseline mayoritas.\n"
       "- Jadi kontribusi utamanya adalah evaluasi jujur atas keterbatasan dataset publik jenis kulit."),
]

nb = nbformat.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
NotebookClient(nb, timeout=300, kernel_name="python3",
               resources={"metadata": {"path": os.path.join(ROOT, "notebooks")}}).execute()
nbformat.write(nb, OUT)
print("wrote", OUT)
