# Riset Klasifikasi Jenis Kulit — DeiT-Tiny

Riset kelas Deep Learning dengan target naskah **PeerJ Computer Science**.
Desain eksperimen: [`docs/2026-12-01-desain-eksperimen-cv.md`](docs/2026-12-01-desain-eksperimen-cv.md)

## Struktur

| Folder | Isi |
|---|---|
| `data/` | `dataset_kulit_superclean.zip` (1.158 citra, dataset resmi). `arsip_dry_google/` = data Dry dari Google, **tidak dipakai** |
| `src/skincv/` | Paket Python: grouping duplikat, fold, model, training, metrik, runner, plot |
| `notebooks/` | `02_cv_experiments.ipynb` (eksperimen utama, Colab). `FaceTypeClassificationViT.ipynb` = notebook lama (arsip) |
| `tests/` | Tes pytest (CPU, data sintetis) |
| `scripts/` | `build_notebook.py` (membuat notebook), `smoke_cv.py` (menjalankan sel notebook di CPU pada subset data) |
| `hasil/` | Tempat menyimpan hasil eksperimen yang diunduh dari Drive |
| `referensi/`, `paper/`, `docs/` | Proposal/poster RTI, naskah PeerJ, dokumen desain & rencana |

## Menjalankan eksperimen di Google Colab

1. Di **MyDrive**, buat folder `Riset-Jenis-Kulit-DeiT/` lalu upload **hanya** subfolder `src/` dan
   `notebooks/` ke dalamnya (jangan upload `.venv/` — ukurannya ratusan MB dan tidak dipakai Colab).
   Pastikan `MyDrive/dataset_kulit_superclean.zip` ada.
2. Buka `notebooks/02_cv_experiments.ipynb` di Colab → Runtime → Change runtime type → **T4 GPU**.
3. Jalankan sel dari atas ke bawah. Sel training per konfigurasi bisa dicicil di sesi berbeda.
   Kalau runtime putus, jalankan ulang dari atas — run yang sudah punya `metrics.json` dilewati.
4. Hasil ada di `MyDrive/Riset-Jenis-Kulit-DeiT/hasil/`:
   `summary_mean_std.csv`, `summary_per_fold.csv`, `summary_per_class.csv`, `summary_per_class_pooled.csv`, `mcnemar.csv`, `metadata_rule_normal.json`,
   `equivalence.json`, `environment.txt`, `folds.csv`, `figures/*.png` (300 dpi), dan `runs/<config>/<fold>/`.

## Pengembangan lokal

```powershell
uv venv .venv --python 3.14
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
.venv\Scripts\python -m pytest -q
.venv\Scripts\python scripts\build_notebook.py
.venv\Scripts\python scripts\smoke_cv.py --zip data\dataset_kulit_superclean.zip --out $env:TEMP\smoke
```
Notebook dibuat dari `scripts/build_notebook.py` — ubah script itu, bukan file `.ipynb`-nya langsung.

## Eksperimen tambahan (masukan dosen 2 Des 2026)

| Skrip | Isi | Keluaran |
|---|---|---|
| `scripts/run_light_bias.py` | Uji bias cahaya: kecerahan 0,5–1,8× → proporsi prediksi Oily | `hasil/light_bias/` |
| `scripts/run_mix.py` | Training campuran Figshare : Roboflow = 20 : 80 (4 kelas) + augmentasi cahaya | `hasil/mix/` |
| `scripts/build_mix_kaggle.py` | Paket Kaggle untuk `run_mix.py` (`data/deiskin_mix_data.zip` + `notebooks/03_mix_kaggle.ipynb`) | |

Data eksternal: Roboflow Universe *Skin types2* v1 (CC BY 4.0), https://universe.roboflow.com/theaskin/skin-types2.
Data internal: Figshare *Skin Type Identification*, https://figshare.com/articles/dataset/Skin_Type_Identification/29634428.
Citra tidak didistribusikan ulang di repositori ini.

## Prototipe aplikasi DeiSkin

```powershell
.venv\Scripts\python app\deiskin_app.py
```
Buka http://127.0.0.1:5000. Tiga mode input: 3 foto close-up (dahi, pipi kiri, pipi kanan — disarankan), 1 foto wajah,
atau kamera. Setiap area dipotong persegi, di-resize ke 224×224, lalu diklasifikasi ensemble 5 model DeiSkin
(`hasil/kaggle_run1/runs/deit_linear/fold*/best.pth`). Semua diproses lokal. Prototipe riset — bukan alat diagnosis.
