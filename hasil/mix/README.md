# Hasil eksperimen campuran Figshare + Roboflow (20:80)

Dijalankan di Kaggle (notebook privat `osvaldourian/deiskin-mix-20-80`, Version 1, GPU T4, 7 Des 2026,
2286 s, container Kaggle terbaru dengan Python 3.13; versi paket tidak dicatat terpisah). Isi folder ini = output notebook (`hasil_mix.zip`, arsip asli di
`hasil/mix_kaggle/`), tanpa bobot model (*.pth).

- `summary_table.csv`, `summary_mean_std.csv`, `summary_per_fold.csv`: akurasi & macro-F1 per konfigurasi × sumber uji
- `light_sweep.csv`: akurasi & porsi prediksi Oily pada faktor kecerahan 0.7/1.0/1.3/1.6
- `pool.csv`, `folds_mix.csv`: daftar citra, grup dHash, dan pembagian fold yang dipakai
- `runs/<config>/fold<k>/`: history.csv, predictions.csv, metrics.json
- `Figure 9.png`: versi satu panel dari Kaggle; versi naskah (dua panel) ada di `paper/figures/`

Catatan: StratifiedGroupKFold(shuffle=True) bisa memberi pembagian fold berbeda di versi scikit-learn lain
(mis. 1.9.1 lokal), jadi untuk replikasi pakai `folds_mix.csv` ini.
