# Desain Eksperimen: Evaluasi DeiT-Tiny dengan Stratified Group 5-Fold CV

Tanggal: 2026-12-01 · Status: disetujui (versi lengkap)

## 1. Tujuan dan alasan

Riset "Klasifikasi Jenis Kulit Wajah Menggunakan DeiT-Tiny" dilanjutkan dari proposal RTI menjadi riset sungguhan untuk kelas Deep Learning, dengan target naskah **PeerJ Computer Science** (jenis artikel *AI Application*). Semua angka di naskah harus berasal dari eksperimen nyata pada data asli.

Masalah yang diselesaikan desain ini:

- Test set asli hanya 79 citra, dan kelas **Dry hanya 5 citra uji / 3 citra validasi**. Satu skor dari satu split terlalu rapuh secara statistik.
- Tambahan 14 citra Dry dari teman ternyata diambil dari Google Images (tanpa lisensi dan tanpa label ahli), jadi **tidak dipakai**. Data itu diarsipkan di `data/arsip_dry_google/`.
- Hasil audit dataset menunjukkan dugaan *shortcut*: kelas **Normal** adalah satu-satunya kelas dengan resolusi 150/244 px dan JPEG kualitas ~95. Semua kelas lain 224 px dengan JPEG ~75. Ada juga watermark DermNet di Combination/Sensitive dan Clinikally di Dry.
- PeerJ menilai ketelitian metode, kekuatan statistik, dan kesimpulan yang tidak melebihi data. Penilaiannya **bukan** novelty. PeerJ juga mewajibkan pembandingan dengan metode lain dan pembahasan keterbatasan.

Keberhasilan diukur dari tiga hal:

1. Ada estimasi performa (rata-rata ± std) yang setiap citranya pernah diuji tepat sekali.
2. Ada bukti yang jelas apakah PureLinearPatchEmbed setara dengan Conv2d.
3. Ada pembanding CNN.
4. Ada jawaban berbasis eksperimen atas pertanyaan "apakah model memakai shortcut resolusi/kompresi kelas Normal?".

## 2. Goals / non-goals / anti-goals

**Goals**
- Mengevaluasi DeiT-Tiny + PureLinearPatchEmbed dengan stratified group 5-fold CV pada 1.158 citra asli.
- Membandingkannya dengan DeiT-Tiny standar (Conv2d) dan satu baseline CNN ringan, memakai protokol identik.
- Menguji shortcut kelas Normal dengan cara menyeragamkan resolusi dan kompresi semua citra.
- Menghasilkan tabel, grafik, dan confusion matrix yang siap dimasukkan ke naskah. Infrastruktur komputasi dicatat (syarat PeerJ).

**Non-goals**
- Menambah data baru.
- Hyperparameter search per model.
- Grad-CAM atau peta attention. Ini kandidat lanjutan setelah hasil CV keluar.
- Aplikasi mobile atau deployment.

**Anti-goals** (dianggap gagal walaupun kodenya jalan)
- Data uji fold dipakai untuk memilih model, epoch, atau threshold apa pun.
- Pasangan flip terpisah ke fold latih dan fold uji (leakage).
- Hanya melaporkan fold terbaik, atau mengklaim melebihi yang ditunjukkan data.
- Hasil tidak bisa direproduksi, misalnya karena seed atau versi library tidak dicatat.

## 3. Batasan

- Komputasi: Google Colab, GPU T4, runtime bisa putus. Karena itu hasil disimpan per (konfigurasi, fold) ke Google Drive dan eksperimen bisa dilanjutkan.
- Dataset sumber: `dataset_kulit_superclean.zip` (1.158 citra; train 1.008 / valid 71 / test 79). Sudah ada di Drive: `/content/drive/MyDrive/dataset_kulit_superclean.zip`.
- Kode nantinya dipublikasikan dengan DOI (GitHub + Zenodo). Repo dibuat setelah user setuju.
- Naskah ditulis dalam bahasa Inggris memakai template Word PeerJ. Notebook ditulis dalam bahasa Indonesia dengan komentar singkat.

## 4. Pendekatan yang dipertimbangkan

| Opsi | Isi | Trade-off | Keputusan |
|---|---|---|---|
| A | Buang data Google, gabungkan 1.158 citra asli, lalu stratified group 5-fold CV | Tidak butuh data baru dan bebas masalah lisensi. Training 5× lebih lama | **Dipilih user** |
| B | Cari data Dry berlisensi terbuka | Lama, sumber beda di satu kelas, lisensi harus dicek per gambar | Ditolak |
| C | Pertahankan data Google sebagai uji eksternal | Lisensi dan label bermasalah, tidak bisa dibagikan | Ditolak |

Cakupan model: **lengkap**, yaitu 4 konfigurasi dipilih user. Versi minimal (model utama + uji shortcut) ditolak karena bagian Discussion akan lemah tanpa pembanding.

## 5. Desain yang disetujui

### 5.1 Data dan pengelompokan
- Gabungkan train/valid/test asli menjadi satu pool berisi 1.158 citra. Label diambil dari nama folder.
- **Grup duplikat:** hitung dHash 256-bit (grayscale 17×16) untuk tiap citra dan versi mirror-nya. Dua citra satu grup jika `min(Hamming(h_i,h_j), Hamming(h_i,mirror(h_j))) ≤ 10`, digabung dengan union-find.
  - Ekspektasi dari audit: 331 pasangan mirror identik (Hamming 0) ditambah belasan pasangan sangat mirip (≤ 10), totalnya sekitar 346 pasangan. Semuanya ada di split yang sama dengan label yang sama.
  - Notebook mencetak jumlah grup dan memastikan tidak ada grup yang berisi lebih dari satu label.

### 5.2 Protokol CV
- `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` pada pool. Setiap fold uji berisi sekitar 230 citra, termasuk sekitar 26 citra Dry.
- Di dalam 4 fold latih, sisihkan **validasi dalam** sebanyak ~10% dengan `StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=42)`, ambil split pertama. Validasi ini hanya dipakai untuk early stopping dan pemilihan checkpoint.
- Pembagian fold disimpan ke `folds.csv` (path, label, group, fold, role) supaya semua konfigurasi memakai pembagian yang **persis sama** dan bisa diaudit.
- **Run pembanding split asli:** konfigurasi 1 dilatih sekali dengan split asli (1.008/71/79). Validasinya memakai 71 citra valid asli, dan ujinya memakai 79 citra test asli. Run ini untuk dibandingkan dengan notebook lama dan proposal.

### 5.3 Konfigurasi model
Semua konfigurasi memakai head yang sama: `LayerNorm → Dropout 0.3 → Linear(·,128) → GELU → Dropout 0.2 → Linear(128,5)`.

1. **`deit_linear`** (model utama): `deit_tiny_patch16_224` pretrained (timm). Patch embedding diganti PureLinearPatchEmbed (unfold + `nn.Linear(768,192)`, bobot disalin dari conv). Verifikasi: tidak ada Conv2d, dan total 5.550.149 parameter.
2. **`deit_conv`**: arsitektur yang sama dengan patch embedding Conv2d bawaan.
   - Sebelum training, notebook menguji kesetaraan numerik dengan memasukkan input acak ke kedua embedding (dibuat dari bobot pretrained yang sama). Targetnya: selisih maksimum < 1e-5 di FP32.
3. **`cnn_mobilenetv2`**: `mobilenetv2_100` pretrained (timm), dipilih karena dipakai pada studi skin-type terdahulu. Classifier diganti head yang sama.
4. **`deit_linear_harmonized`** (uji shortcut): model sama dengan nomor 1, tapi semua 1.158 citra diseragamkan dulu.
   - Proses: resize ke **128×128** (bicubic), lalu simpan ulang sebagai JPEG kualitas 75, subsampling 4:2:0.
   - Pipeline transform selanjutnya sama (resize ke 224).
   - Hasilnya, resolusi dan kompresi file tidak lagi berbeda antar kelas, dan semua citra melewati proses resampling yang sama.
   - *Revisi 2026-12-01 (keputusan user, setelah review kode):* semula 150×150. Diganti 128 karena dengan 150 px, 242 citra Normal (aslinya 150×150) hanya di-encode ulang sementara kelas lain di-resample, sehingga jejak resampling masih bisa membedakan kelas.

Ditambah **cek sanity tanpa training:** classifier aturan sederhana "Normal jika lebar citra ≠ 224 atau JPEG kualitas tinggi". Dihitung akurasi prediksi kelas Normal dari metadata saja, untuk menunjukkan besarnya peluang shortcut.

### 5.4 Pelatihan (identik untuk semua konfigurasi)
- Transform latih: RandomResizedCrop(224, scale 0.85–1.0), HorizontalFlip p=0.5, Rotation ±10°, normalisasi ImageNet.
- Transform evaluasi: Resize(224,224) dan normalisasi ImageNet.
- **Tahap 1:** backbone dibekukan, hanya head yang dilatih. 5 epoch, AdamW lr 1e-3, wd 1e-2.
- **Tahap 2:** semua parameter dibuka. Maksimal 35 epoch, AdamW lr 3e-5, wd 0.05, CosineAnnealingLR (η_min 1e-6). Early stopping dengan patience 10.
- **Pemilihan checkpoint: val loss terendah** (berubah dari notebook lama yang memakai val F1). Alasannya, validasi Dry per fold hanya beberapa citra sehingga F1 tidak stabil.
- Lainnya: batch 16, AMP, CrossEntropy dengan label smoothing 0.1, seed 42 (di-set ulang per fold), `cudnn.deterministic=True`.
- Hyperparameter tidak di-tuning per model. Ini disebut sebagai keterbatasan.

### 5.5 Evaluasi dan pelaporan
- **Per fold:** Accuracy, Precision/Recall/F1 per kelas dan macro, confusion matrix, val loss terbaik, epoch terbaik, durasi training.
- **Agregat per konfigurasi:** rata-rata ± std dari 5 fold, ditambah confusion matrix gabungan (jumlah dari 5 fold uji, total 1.158 prediksi).
- **Perbandingan antar model:**
  - selisih per fold;
  - uji **McNemar** pada prediksi gabungan untuk pasangan 1 vs 2, 1 vs 3, dan 1 vs 4.
  - Wilcoxon dengan 5 fold tidak bermakna, jadi tidak dipakai.
- **Efisiensi:** jumlah parameter, ukuran checkpoint, rata-rata waktu inferensi per citra di T4 (batch 1, setelah warm-up).
- **Infrastruktur:** dicetak dan disimpan ke `environment.txt` (GPU, CUDA, versi Python/torch/timm/sklearn, OS).

### 5.6 Output
Semua output masuk ke Drive `/MyDrive/Riset-Jenis-Kulit-DeiT/hasil/`, lalu diunduh user ke folder lokal `hasil/`:
- `folds.csv`, `environment.txt`
- `runs/<config>/fold<k>/metrics.json`, `predictions.csv`, `history.csv`. Checkpoint `.pth` hanya disimpan untuk konfigurasi 1.
- `summary_per_fold.csv`, `summary_mean_std.csv`, `mcnemar.csv`
- Gambar PNG 300 dpi: confusion matrix gabungan per konfigurasi, kurva loss/akurasi per fold, bar chart perbandingan macro F1.

Eksperimen bisa dilanjutkan: jika `metrics.json` untuk (config, fold) sudah ada, run itu dilewati.

## 6. Yang diserahkan ke pembangun (keputusan kecil, sudah ditetapkan)

- **Lokasi notebook:** `notebooks/02_cv_experiments.ipynb`. Notebook lama tetap dipertahankan sebagai arsip.
- **Threshold grup:** Hamming ≤ 10 dari 256 bit. Di audit sebelumnya, ambang ini menghasilkan 0 pasangan lintas split dan semua pasangan berlabel sama.
- **Baseline CNN:** MobileNetV2, karena paling sering dipakai di literatur skin-type yang dirujuk (Kothari 2021, Muttaqin & Widodo 2025).
- **Estimasi waktu:** sekitar 21 run training, kurang lebih 2–4 jam di T4. Notebook dibuat supaya bisa dijalankan per konfigurasi.

## 7. Tindak lanjut (di luar desain ini)

- Mengisi naskah Word PeerJ dengan hasil eksperimen dan 20 referensi yang sudah diverifikasi.
- Peta attention/Grad-CAM untuk memperkuat analisis shortcut, opsional.
- Menyiapkan repo GitHub + DOI Zenodo untuk kode (minta izin user dulu).
