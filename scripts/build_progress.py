"""Dokumen progres final (Bahasa Indonesia) berbasis template dokumen progres lama.

python scripts/build_progress.py  ->  paper/DeiSkin_Progress_Final.docx
Gaya, footer dan ukuran halaman diambil dari referensi/DeiT_Tiny_DeepLearning_Progress_Revised.docx.
"""
import os

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
TEMPLATE = os.path.join(ROOT, "referensi", "DeiT_Tiny_DeepLearning_Progress_Revised.docx")
OUT = os.path.join(ROOT, "paper", "DeiSkin_Progress_Final.docx")
FIG = os.path.join(ROOT, "paper", "figures")
# Interpretasi hasil eksperimen tambahan (diisi setelah hasil keluar; lihat hasil/light_bias & hasil/mix)
LIGHT_BULLETS = [
    "**Data memang bias cahaya:** citra Oily (169) dan Dry (171) jauh lebih terang daripada Combination (136) dan "
    "Sensitive (133).",
    "**Gambar lebih terang tidak berubah menjadi Oily:** pada data internal, kelas lain yang diterangkan sampai "
    "1,8× hanya 0–4% yang ditebak Oily. Sebaliknya, citra Oily yang diterangkan justru kehilangan label Oily "
    "(98,8% → 53,3% pada 1,8×) dan akurasi total turun dari 98,9% ke 80,2%. Jadi model sensitif terhadap "
    "perubahan cahaya, tetapi arahnya bukan \"terang = Oily\".",
    "**Bias Oily muncul pada potongan dahi/pipi foto wajah asli:** 89,2% potongan ditebak Oily apa pun label "
    "aslinya (88–95%), paling tinggi justru pada kecerahan asli; digelapkan (0,7×) atau diterangkan (1,6×) "
    "malah turun (71% dan 61%).",
    "**Kesimpulan:** bias Oily yang dosen amati bukan karena cahaya semata, tetapi karena kelas Oily di dataset "
    "Figshare berisi foto kulit wajah biasa, sedangkan kelas lain berasal dari sumber berbeda (close-up lesi, "
    "kulit bersisik, kulit tubuh). Model belajar \"kulit wajah biasa = Oily\". Augmentasi cahaya membantu "
    "ketahanan, tetapi solusi utamanya data wajah dari satu protokol foto untuk semua kelas.",
]
MIX_BULLETS = [
    "**Figshare saja:** hampir sempurna di data Figshare (99,9%) tetapi hanya 25,7% di foto Roboflow, di bawah "
    "baseline menebak kelas terbanyak (33,6%).",
    "**Roboflow saja:** 34,5% di Roboflow, setara menebak \"Oily\" terus; label Roboflow praktis tidak bisa "
    "dipelajari dari foto wajah penuh (resolusi 224, label dari publisher).",
    "**Campuran 20 : 80:** akurasi Figshare tetap tinggi (95,3%), akurasi Roboflow naik dari 25,7% ke 34,3%, "
    "tetapi hanya sampai level baseline. Jadi model campuran \"bisa dua-duanya\" hanya karena masih mengenali "
    "gambar Figshare.",
    "**Augmentasi cahaya:** hasil hampir sama (96,6% / 34,6%; macro-F1 Roboflow 0,279 vs 0,268), tetapi lebih "
    "tahan saat gambar diterangkan (akurasi Figshare pada 1,6×: 90,5% vs 89,3%; Figshare saja 84,3%).",
    "**Di sini bias cahaya justru terlihat:** model yang dilatih dengan foto Roboflow menebak Oily untuk 47–55% "
    "foto (aslinya 33,6%), dan pada model campuran porsi Oily naik seiring kecerahan (44% pada 0,7× → 53–54% "
    "pada 1,6×). Ini cocok dengan pengamatan dosen \"terang sedikit dibilang oily\"; augmentasi cahaya tidak "
    "menghilangkannya.",
    "**Kesimpulan:** mencampur dataset tidak cukup bila label tidak tampak di foto. Yang dibutuhkan data wajah "
    "dengan protokol foto seragam dan label dari alat ukur (sebumeter) atau dermatolog.",
]
NAVY, BLUE, GREY, HEAD_FILL =RGBColor(0x17, 0x36, 0x5D), RGBColor(0x1F, 0x4E, 0x79), RGBColor(0x64, 0x64, 0x64), "24476B"

doc = Document(TEMPLATE)
body = doc.element.body
for el in list(body):
    if el.tag != qn("w:sectPr"):
        body.remove(el)
TEXT_W = doc.sections[0].page_width - doc.sections[0].left_margin - doc.sections[0].right_margin


def para(text="", style=None, bold=False, size=None, color=None, align=None, italic=False, space_after=None):
    p = doc.add_paragraph(style=style)
    if text:
        r = p.add_run(text)
        r.bold, r.italic = bold, italic
        if size:
            r.font.size = Pt(size)
        if color is not None:
            r.font.color.rgb = color
    if align is not None:
        p.alignment = align
    if space_after is not None:
        p.paragraph_format.space_after = Pt(space_after)
    return p


def rich(text, style=None):
    """**tebal** sederhana di dalam paragraf."""
    p = doc.add_paragraph(style=style)
    parts = text.split("**")
    for i, part in enumerate(parts):
        if part:
            p.add_run(part).bold = i % 2 == 1
    return p


def bullets(items):
    for it in items:
        rich(it, style="List Bullet")


def h1(t):
    doc.add_heading(t, level=1)


def h2(t):
    doc.add_heading(t, level=2)


def shade(cell, fill):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    tcPr.append(shd)


def table(header, rows, widths=None, bold_first_col=False, note=None):
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]
        c.text = ""
        r = c.paragraphs[0].add_run(h)
        r.bold, r.font.size, r.font.color.rgb = True, Pt(9), RGBColor(0xFF, 0xFF, 0xFF)
        shade(c, HEAD_FILL)
    for k, row in enumerate(rows):
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            r = cells[i].paragraphs[0].add_run(str(v))
            r.font.size = Pt(9)
            r.bold = (bold_first_col and i == 0) or str(row[0]).startswith(("Total", "DeiSkin"))
            if k % 2 == 1:
                shade(cells[i], "F4F6F8")
    if widths:
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Inches(w)
    if note:
        para(note, size=8, color=GREY, italic=True)
    else:
        para(space_after=2)
    return t


def figure(path, caption, width_in=6.6):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(path, width=Inches(width_in))
    para(caption, size=8.5, color=GREY, italic=True, align=WD_ALIGN_PARAGRAPH.CENTER)


def pagebreak():
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


# ============================== JUDUL ==============================
para("DEEP LEARNING PROJECT", bold=True, size=20, color=NAVY, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=2)
para("DeiSkin: Klasifikasi Lima Jenis Kulit dengan Vision Transformer DeiT-Tiny", bold=True, size=14,
     color=BLUE, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=2)
para("Research pipeline | Contribution | Tables | Figures | Manuscript", size=9, color=GREY,
     align=WD_ALIGN_PARAGRAPH.CENTER)
para("Kelompok: Osvaldo Urian Kurniawan (00000107564) • Nevan Anderton Lie (00000106618) • Aryaka Alif "
     "Septiano Dery (00000096731) • Richard Stern Chandra (00000136391) • Farell Timothy (00000108839)",
     size=9, align=WD_ALIGN_PARAGRAPH.CENTER)
rich("**Status (1 Desember 2026):** model sudah selesai dilatih dan diuji. Seluruh angka di dokumen ini "
     "berasal dari eksperimen nyata: 21 run training di Kaggle (GPU Tesla T4), analisis Explainable AI pada "
     "1.158 citra uji, pengujian eksternal pada 422 foto wajah dari dataset lain, eksperimen analisis per area "
     "wajah, dan prototipe aplikasi DeiSkin. Dokumen ini menggantikan "
     "versi progres sebelumnya yang masih berisi rencana.")
rich("**Temuan utama:** dengan cross-validation yang bebas data leakage, DeiSkin mencapai akurasi "
     "**98,88% ± 0,39%** (macro-F1 0,989). Namun pada foto wajah dari sumber lain akurasinya turun menjadi "
     "**13,3%**. Artinya akurasi internal yang tinggi belum mencerminkan kemampuan di dunia nyata, dan ini "
     "menjadi pesan utama paper.")

# ============================== 1. PIPELINE ==============================
h1("1. Research Pipeline")
para("Pipeline diperbarui sesuai masukan dosen: dari empat kotak umum menjadi 12 tahap dalam empat fase "
     "(Data, Model & Training, Evaluasi, Pelaporan) yang benar-benar dilakukan dalam penelitian ini. Setiap "
     "tahap mencantumkan metode yang dipakai, dan tahap yang menghasilkan temuan penting diberi baris "
     "\"Hasil\".")
figure(os.path.join(FIG, "pipeline_id.png"), "Figure 1. Pipeline penelitian DeiSkin (12 tahap, 4 fase).", 6.2)
h2("Penjelasan per fase")
bullets([
    "**A. Data.** Dataset publik Skin Type Identification (Figshare) dikurasi menjadi 1.158 citra lima kelas. "
    "Audit dataset menemukan 342 citra duplikat (hasil mirror atau hampir identik) yang dikelompokkan menjadi "
    "816 grup unik, serta shortcut: kelas Normal bisa ditebak 100% hanya dari resolusi dan kualitas JPEG. "
    "Data dibagi dengan Stratified Group 5-Fold Cross-Validation agar duplikat tidak pernah berada di data "
    "latih dan data uji sekaligus.",
    "**B. Model & Training.** Empat konfigurasi dilatih dengan fold, augmentasi dan hyperparameter yang identik: "
    "DeiSkin (DeiT-Tiny dengan patch embedding linear murni), DeiT-Tiny standar, MobileNetV2, dan DeiSkin pada "
    "citra yang diseragamkan (uji shortcut). Pelatihan dua tahap; checkpoint dipilih dari validation loss "
    "terendah tanpa menyentuh data uji.",
    "**C. Evaluasi.** Tiga lapis evaluasi: (1) performa internal 5-fold dengan uji statistik McNemar, "
    "(2) Explainable AI (Grad-CAM dan Attention Rollout) yang diuji kesetiaannya dengan deletion test, dan "
    "(3) pengujian eksternal pada dataset Roboflow yang sama sekali berbeda.",
    "**D. Pelaporan.** Analisis shortcut, pola kesalahan dan generalisasi, penulisan naskah untuk PeerJ "
    "Computer Science, dan prototipe aplikasi DeiSkin yang menganalisis dahi, pipi kiri dan pipi kanan "
    "(Section 5).",
])

# ============================== 2. KONTRIBUSI ==============================
h1("2. Research Contribution")
para("Kontribusi penelitian ada pada cara mengevaluasi model secara jujur dan menyeluruh, bukan pada "
     "pembuatan arsitektur baru.")
table(["No.", "Aspek", "Kontribusi dalam penelitian"], [
    ["1", "DeiSkin", "DeiT-Tiny dengan PureLinearPatchEmbed (tanpa Conv2d, 5.550.149 parameter) untuk lima "
                      "jenis kulit; terbukti setara secara numerik dengan DeiT-Tiny standar."],
    ["2", "Audit data leakage", "Mendeteksi 342 citra duplikat/mirror dan shortcut metadata pada kelas Normal "
                                "di dataset publik."],
    ["3", "Cross-validation bebas leakage", "Stratified Group 5-Fold CV; grup duplikat tidak pernah terpisah, "
                                             "test fold tidak dipakai untuk memilih model."],
    ["4", "Perbandingan terkontrol", "DeiSkin vs DeiT-Tiny standar vs MobileNetV2 vs DeiSkin-harmonisasi dengan "
                                      "fold dan setting identik, diuji dengan McNemar + koreksi Holm."],
    ["5", "Explainable AI", "Grad-CAM dan Attention Rollout untuk semua citra uji, plus deletion test untuk "
                            "membuktikan peta mana yang benar-benar dipakai model."],
    ["6", "Pengujian eksternal", "Uji tanpa retraining pada 422 foto wajah dari dataset Roboflow (CC BY 4.0) "
                                 "untuk mengukur generalisasi."],
], widths=[0.45, 1.6, 4.9])
h2("Aspek yang ditonjolkan (sesuai masukan dosen)")
table(["Aspek", "Yang dilakukan", "Hasil"], [
    ["Akurasi dataset", "5-fold CV, mean ± SD, metrik per kelas", "Akurasi 98,88% ± 0,39%, macro-F1 0,989"],
    ["Cross-validation", "Stratified Group 5-Fold + validasi dalam", "Tiap citra diuji tepat sekali; Dry diuji "
                                                                      "pada 22–29 citra per fold (dulu hanya 5)"],
    ["Data leakage", "dHash + mirror, union-find, audit metadata", "342 duplikat dikelompokkan; shortcut Normal "
                                                                   "ditemukan dan diuji"],
    ["XAI", "Grad-CAM, Attention Rollout, deletion test", "Grad-CAM faithful; rollout tidak (artefak sudut)"],
    ["Pengujian eksternal", "422 foto wajah Roboflow, 5 model + ensemble", "Akurasi turun ke 13,3% → belum "
                                                                           "menggeneralisasi"],
    ["Nama produk", "DeiSkin (DeiT + Skin)", "Dipakai di judul naskah; alternatif: KulitKita, LumaSkin"],
], widths=[1.4, 2.6, 3.0])
h2("Pertanyaan penelitian")
bullets([
    "**RQ1.** Seberapa akurat DeiSkin mengklasifikasikan lima jenis kulit jika evaluasi bebas dari data leakage?",
    "**RQ2.** Apakah patch embedding linear murni setara dengan Conv2d, dan apakah DeiSkin lebih baik dari CNN "
    "ringan (MobileNetV2)?",
    "**RQ3.** Bagian gambar mana yang dipakai model, dan apakah model memanfaatkan shortcut?",
    "**RQ4.** Apakah performanya bertahan pada data dari sumber lain?",
])

# ============================== 3. TABEL ==============================
pagebreak()
h1("3. Tables")
h2("Table 1. Distribusi dataset (setelah kurasi)")
table(["Kelas", "Train", "Valid", "Test", "Total", "Grup unik", "Resolusi", "JPEG"], [
    ["Combination", 227, 20, 22, 269, 170, "224×224", "≈75"],
    ["Dry", 124, 3, 5, 132, 80, "224×224", "≈75"],
    ["Normal", 229, 18, 19, 266, 265, "150×150 / 244×244", "≈95"],
    ["Oily", 214, 12, 14, 240, 142, "224×224", "≈75"],
    ["Sensitive", 214, 18, 19, 251, 159, "224×224", "≈75"],
    ["Total", 1008, 71, 79, 1158, 816, "", ""],
], note="Split asli (train/valid/test) hanya dipakai sebagai pembanding. Evaluasi utama memakai 5-fold CV. "
        "14 citra Dry tambahan dari Google tidak dipakai karena lisensi dan labelnya tidak bisa diverifikasi.")
h2("Table 2. Komposisi test fold (Stratified Group 5-Fold)")
table(["Fold", "Combination", "Dry", "Normal", "Oily", "Sensitive", "Total"], [
    [0, 54, 27, 52, 50, 50, 233], [1, 51, 27, 54, 41, 51, 224], [2, 57, 22, 53, 49, 49, 230],
    [3, 55, 29, 52, 51, 51, 238], [4, 52, 27, 55, 49, 50, 233], ["Total", 269, 132, 266, 240, 251, 1158]])
h2("Table 3. Konfigurasi model dan training (sama untuk semua model)")
table(["Parameter", "Pengaturan"], [
    ["Arsitektur utama", "DeiSkin: deit_tiny_patch16_224 (pretrained ImageNet) + PureLinearPatchEmbed"],
    ["Pembanding", "DeiT-Tiny standar (Conv2d), MobileNetV2, DeiSkin pada citra harmonisasi (128 px, JPEG q75)"],
    ["Head klasifikasi", "LayerNorm → Dropout 0,3 → Linear 128 → GELU → Dropout 0,2 → Linear 5"],
    ["Input & augmentasi", "224 × 224; RandomResizedCrop 0,85–1,0, flip horizontal, rotasi ±10° (data latih)"],
    ["Tahap 1", "Backbone beku, head saja; 5 epoch; AdamW lr 1e-3, weight decay 0,01"],
    ["Tahap 2", "Full fine-tuning; maks. 35 epoch; AdamW lr 3e-5, weight decay 0,05; CosineAnnealingLR"],
    ["Loss", "Cross-entropy dengan label smoothing 0,1"],
    ["Batch, presisi, seed", "16; Automatic Mixed Precision; seed 42"],
    ["Pemilihan checkpoint", "Validation loss terendah (tahap 1 & 2); early stopping patience 10"],
    ["Infrastruktur", "Kaggle, Tesla T4, Python 3.13, PyTorch 2.11, timm 1.0.30; 21 run ≈ 45 menit"],
], widths=[1.8, 5.2], bold_first_col=True,
   note="Perubahan dari rencana awal: early stopping memakai validation loss (bukan macro-F1) karena data "
        "validasi Dry hanya 7–12 citra per fold sehingga F1 tidak stabil.")
h2("Table 4. Hasil 5-fold cross-validation (mean ± SD)")
table(["Model", "Accuracy", "Macro precision", "Macro recall", "Macro-F1", "Parameter", "ms/citra"], [
    ["DeiSkin (deit_linear)", "98,88 ± 0,39%", "0,990 ± 0,004", "0,989 ± 0,005", "0,989 ± 0,004", "5.550.149", "5,26"],
    ["DeiT-Tiny standar", "98,88 ± 0,39%", "0,990 ± 0,004", "0,989 ± 0,005", "0,989 ± 0,004", "5.550.149", "5,52"],
    ["MobileNetV2", "96,29 ± 0,85%", "0,966 ± 0,007", "0,964 ± 0,011", "0,965 ± 0,009", "2.391.045", "6,06"],
    ["DeiSkin harmonisasi", "99,40 ± 0,38%", "0,995 ± 0,003", "0,993 ± 0,005", "0,994 ± 0,004", "5.550.149", "5,42"],
    ["DeiSkin, split asli", "96,20%", "0,972", "0,970", "0,971", "5.550.149", "—"],
], note="Split asli hanya satu run pada 79 citra uji (5 citra Dry), sehingga kurang stabil dibanding 5-fold.")
h2("Table 5. F1-score per kelas (mean ± SD)")
table(["Model", "Combination", "Dry", "Normal", "Oily", "Sensitive"], [
    ["DeiSkin", "0,985 ± 0,008", "0,996 ± 0,008", "0,998 ± 0,004", "0,992 ± 0,009", "0,976 ± 0,005"],
    ["MobileNetV2", "0,951 ± 0,007", "0,978 ± 0,024", "0,980 ± 0,012", "0,984 ± 0,015", "0,931 ± 0,014"],
    ["DeiSkin harmonisasi", "0,998 ± 0,004", "0,992 ± 0,012", "0,998 ± 0,004", "0,988 ± 0,008", "0,992 ± 0,008"],
], note="DeiT-Tiny standar identik dengan DeiSkin. Kesalahan terbanyak: Combination ↔ Sensitive (8 dari 13 "
        "kesalahan DeiSkin).")
h2("Table 6. Uji McNemar terhadap DeiSkin (prediksi gabungan 5 fold)")
table(["Perbandingan", "b (hanya DeiSkin benar)", "c (hanya pembanding benar)", "p", "p (Holm)"], [
    ["vs DeiT-Tiny standar", 0, 0, "1,000", "1,000"],
    ["vs MobileNetV2", 38, 8, "9,2 × 10⁻⁶", "2,8 × 10⁻⁵"],
    ["vs DeiSkin harmonisasi", 2, 8, "0,109", "0,219"],
], note="DeiSkin signifikan lebih baik dari MobileNetV2; patch embedding linear dan Conv2d memberi prediksi "
        "identik pada 1.158 citra; harmonisasi tidak menurunkan performa (shortcut file tidak dipakai).")
h2("Table 7. Explainable AI (1.158 citra uji)")
table(["Ukuran", "Attention Rollout", "Grad-CAM", "Acak / merata"], [
    ["Porsi relevansi di tepi gambar", "0,542", "0,490", "0,490"],
    ["Akurasi setelah 20% patch terpenting ditutup", "98,53%", "94,65%", "98,79%"],
    ["Akurasi setelah 50% patch terpenting ditutup", "96,89%", "84,37%", "97,93%"],
], note="Akurasi tanpa penutupan 98,88%. Grad-CAM menurunkan akurasi jauh lebih banyak daripada penutupan acak, "
        "jadi petanya setia (faithful). Attention Rollout didominasi artefak di sudut gambar.")
h2("Table 8. Pengujian eksternal (Roboflow Skin types2, 422 foto wajah, 4 kelas)")
table(["Input", "Accuracy (5 model)", "Macro-F1", "Ensemble", "Diprediksi Sensitive"], [
    ["Gambar penuh", "13,32% ± 3,08%", "0,149 ± 0,024", "13,27%", "49,2%"],
    ["Crop tengah 50%", "7,63% ± 2,72%", "0,094 ± 0,025", "7,35%", "66,4%"],
], note="Tebakan acak 4 kelas = 25%; selalu menebak kelas terbanyak = 34,1%. Tidak ada citra Dry yang dikenali. "
        "Tidak ada tumpang tindih dengan dataset internal.")

# ============================== 4. GAMBAR ==============================
pagebreak()
h1("4. Figures")
h2("Figure 1. Research pipeline")
para("Lihat Section 1 (diagram 12 tahap). Versi bahasa Inggris untuk naskah: paper/figures/Figure 2.png.")
h2("Figure 2. Alur klasifikasi DeiSkin")
table(["Urutan", "Bagian model", "Keterangan"], [
    ["1", "Input", "Citra RGB 224 × 224 × 3, dinormalisasi dengan mean/std ImageNet."],
    ["2", "PureLinearPatchEmbed", "Citra dipotong (unfold) menjadi 196 patch 16 × 16; tiap patch diratakan "
                                  "menjadi vektor 768 lalu diproyeksikan ke 192 dimensi dengan nn.Linear (tanpa Conv2d)."],
    ["3", "Token CLS + positional embedding", "Token klasifikasi ditambahkan dan posisi tiap patch dikodekan "
                                              "(197 token × 192)."],
    ["4", "12 Transformer encoder", "Multi-head self-attention (3 head, d = 64) + MLP; mempelajari hubungan "
                                    "antar-patch secara global."],
    ["5", "Classification head", "LayerNorm → Dropout 0,3 → Linear 192→128 → GELU → Dropout 0,2 → Linear 128→5."],
    ["6", "Prediksi", "Softmax lima kelas: Combination, Dry, Normal, Oily, Sensitive."],
], widths=[0.6, 1.9, 4.5])
for fname, head, cap, w in [
    ("Figure 4.png", "Figure 3. Training curves",
     "Kurva training & validation (loss dan akurasi) DeiSkin pada fold 0–4 (A–E); garis putus-putus = awal "
     "tahap 2.", 6.6),
    ("Figure 3.png", "Figure 4. Confusion matrix (5-fold, gabungan)",
     "(A) DeiSkin, (B) DeiT-Tiny standar, (C) MobileNetV2, (D) DeiSkin harmonisasi.", 6.2),
    ("Figure 5.png", "Figure 5. Perbandingan macro-F1", "Macro-F1 (mean ± SD) keempat konfigurasi.", 4.6),
    ("Figure 6.png", "Figure 6. Explainable AI (XAI)",
     "Citra, Attention Rollout, Grad-CAM (merah = paling relevan). Kolom terakhir: Sensitive yang salah "
     "diprediksi Combination.", 6.6),
    ("Figure 7.png", "Figure 7. Pengujian eksternal",
     "Confusion matrix pada 422 foto wajah Roboflow (ensemble 5 fold, gambar penuh).", 4.8),
]:
    h2(head)
    figure(os.path.join(FIG, fname), head + ". " + cap, w)
para("Catatan: contoh gambar per kelas sudah tampil di Figure 6. Sebagian gambar berasal dari pustaka "
     "dermatologi ber-watermark, sehingga untuk publikasi perlu izin atau diganti.", size=8.5, color=GREY,
     italic=True)

# ============================== 5. NASKAH ==============================
pagebreak()
h1("5. Prototipe Aplikasi DeiSkin")
para("Prototipe aplikasi web lokal menunjukkan cara DeiSkin dipakai pengguna. Semua foto diproses di komputer "
     "pengguna; tidak ada data yang diunggah ke internet atau disimpan.")
h2("Keputusan desain")
bullets([
    "**Model:** DeiSkin hasil training pada dataset awal (ensemble 5 model fold), yaitu model dengan akurasi "
    "internal 98,9%. Dataset eksternal tidak dipakai untuk melatih karena waktu terbatas dan labelnya tidak "
    "dapat dipelajari (Section 6); hasil uji eksternal tetap dilaporkan di naskah.",
    "**Area yang dianalisis:** dahi, pipi kiri dan pipi kanan. Setiap area dipotong persegi lalu diperkecil ke "
    "**224 × 224 piksel**, sama dengan ukuran input DeiSkin.",
    "**Cara memotret:** disarankan foto close-up tiap area dari jarak ±10–15 cm dengan cahaya terang dan tanpa "
    "makeup, agar mirip dengan data latih (close-up kulit). Mode foto wajah dan kamera memakai resolusi "
    "tertinggi agar tekstur kulit tetap terlihat setelah dipotong.",
    "**Kesimpulan jenis kulit:** Combination bila dahi Oily dan kedua pipi Normal/Dry; selain itu suara "
    "terbanyak dari 3 area; bila ketiganya berbeda, kelas dengan rata-rata probabilitas tertinggi.",
    "**Label prototipe:** aplikasi menampilkan keterangan \"prototipe riset — bukan alat diagnosis\" karena "
    "akurasinya pada foto dari luar dataset belum terbukti.",
])
h2("Alur aplikasi")
table(["Langkah", "Proses"], [
    ["1. Input", "Mode A: 3 foto close-up (dahi, pipi kiri, pipi kanan) — disarankan. Mode B: 1 foto wajah. "
                 "Mode C: kamera (ambil gambar wajah)."],
    ["2. Deteksi & potong", "Mode A: tengah setiap foto dipotong persegi. Mode B/C: wajah dideteksi (OpenCV), "
                            "lalu dahi dan kedua pipi dipotong otomatis berdasarkan posisi wajah."],
    ["3. Klasifikasi", "Setiap potongan di-resize ke 224 × 224 dan diklasifikasi ensemble 5 model DeiSkin."],
    ["4. Hasil", "Label dan probabilitas lima kelas per area, gambar wajah beranotasi (mode B/C), dan "
                 "kesimpulan jenis kulit."],
], widths=[1.5, 5.5], bold_first_col=True)
h2("Cara menjalankan")
para(r"Dari folder Riset-Jenis-Kulit-DeiT:  .venv\Scripts\python app\deiskin_app.py  → buka http://127.0.0.1:5000 "
     "di browser. Tombol \"Coba contoh\" menjalankan analisis dengan tiga contoh close-up dari dataset.",
     size=9)
figure(os.path.join(FIG, "app_home.jpg"), "Figure 8. Halaman awal prototipe DeiSkin (mode 3 foto close-up).", 5.6)
figure(os.path.join(FIG, "app_result_regions.jpg"), "Figure 9. Contoh hasil mode 3 foto: ketiga area dikenali "
       "sebagai Dry (90–94%), kesimpulan Dry.", 5.6)
figure(os.path.join(FIG, "app_result_face.jpg"), "Figure 10. Contoh hasil mode foto wajah (foto uji Roboflow "
       "berlabel Oily): area dahi dan kedua pipi dipotong otomatis; kesimpulan Oily (2/3 area).", 4.2)

pagebreak()
h1("6. Eksperimen Tambahan: Analisis per Area pada Foto Wajah")
para("Karena DeiSkin dilatih dengan close-up kulit, kami menguji apakah memotong dahi dan pipi dari foto wajah "
     "membuat input lebih cocok dengan data latih. Pengujian memakai 422 foto wajah Roboflow yang sama dengan uji "
     "eksternal; wajah terdeteksi pada 250 foto.")
table(["Skema (250 foto dengan wajah terdeteksi)", "Akurasi", "Macro-F1", "Catatan"], [
    ["Foto penuh", "14,0%", "0,156", "48% diprediksi Sensitive"],
    ["3 area (dahi, pipi kiri, pipi kanan)", "32,0%", "0,132", "≈97% diprediksi Oily"],
    ["5 area (+ hidung, dagu)", "33,6%", "0,155", "≈96% diprediksi Oily"],
    ["3 area setelah fine-tuning dengan potongan wajah Roboflow", "30,4%", "0,207", "Akurasi latih hanya 36–44%"],
    ["Pembanding: selalu menebak kelas terbanyak (Oily)", "33,2%", "—", ""],
], note="Fine-tuning: 4.758 potongan latih dari 645 foto sumber train Roboflow (dipisah per foto sumber), 543 "
        "potongan validasi, CPU ±19 menit.")
bullets([
    "Memotong per area menghilangkan prediksi Sensitive yang salah, tetapi model lalu menebak hampir semua "
    "wajah sebagai Oily; akurasinya setara dengan menebak kelas terbanyak, jadi belum ada daya pembeda nyata.",
    "3 area dan 5 area memberi hasil yang hampir sama, sehingga pilihan 3 area untuk aplikasi tidak merugikan.",
    "Fine-tuning dengan potongan wajah Roboflow juga gagal: model bahkan tidak bisa mempelajari data latihnya. "
    "Kemungkinan penyebab: label dataset eksternal tidak andal, resolusi potongan wajah rendah, dan jenis kulit "
    "memang sulit dinilai dari foto biasa.",
    "**Keputusan:** data eksternal tidak dikembangkan lebih lanjut karena waktu terbatas, tetapi hasilnya tetap "
    "dilaporkan sebagai keterbatasan. Langkah lanjut yang realistis adalah mengumpulkan foto wajah sendiri dengan "
    "kamera dan pencahayaan seragam serta label dari alat ukur (sebumeter/corneometer) atau dermatolog.",
])

pagebreak()
h1("7. Tindak Lanjut Masukan Dosen (2 Desember 2026)")
import pandas as pd  # noqa: E402

LB = os.path.join(ROOT, "hasil", "light_bias")
MIXD = os.path.join(ROOT, "hasil", "mix")
para("Empat masukan dosen pada konsultasi 2 Desember 2026 dan tindak lanjutnya:")
table(["No.", "Masukan dosen", "Tindak lanjut"], [
    ["1", "Augmentasi apa agar model tidak bias cahaya (Oily: sedikit terang langsung ditebak Oily)",
     "Bias diukur dengan uji kecerahan (7.1); augmentasi cahaya (ColorJitter + gamma) diuji dalam training "
     "campuran (7.3)."],
    ["2", "Area/lingkungan foto yang cocok dan setting di paper lain",
     "Rangkuman literatur + protokol foto yang diusulkan (7.2)."],
    ["3", "Training campuran internal (Figshare) : eksternal (Roboflow) ≈ 20 : 80",
     "Eksperimen 4 kelas, 5-fold, empat komposisi data latih (7.3)."],
    ["4", "Naskah: DOI Zenodo, figure & tabel terpisah, legend singkat, sitasi paper UMN",
     "Paket submit PeerJ dipisah, legend ditulis ulang, 5 paper penulis UMN disitasi, metadata Zenodo "
     "disiapkan (7.4)."],
], widths=[0.45, 2.6, 3.95])

h2("7.1 Uji bias cahaya")
lum_csv = os.path.join(LB, "luminance_per_class.csv")
ov_csv = os.path.join(LB, "brightness_overall.csv")
sw_csv = os.path.join(LB, "brightness_sweep.csv")
if os.path.exists(ov_csv):
    lum = pd.read_csv(lum_csv)
    table(["Kelas", "Kecerahan rata-rata (0–255)", "SD"],
          [[r.class_name, f"{r['mean']:.1f}".replace(".", ","), f"{r['std']:.1f}".replace(".", ",")]
           for _, r in lum.iterrows()],
          note="Luminans Y rata-rata per kelas pada 1.158 citra dataset Figshare.")
    sw = pd.read_csv(sw_csv)
    fs = sw[sw.source == "figshare"]
    facs = sorted(fs.factor.unique())
    rows = []
    for cls in ["Combination", "Dry", "Normal", "Oily", "Sensitive"]:
        s = fs[fs.true_class == cls].set_index("factor")
        rows.append([cls] + [f"{s.loc[f, 'oily_rate'] * 100:.0f}%" for f in facs])
    ov = pd.read_csv(ov_csv)
    for src, lab in (("figshare", "Akurasi internal"), ("roboflow", "Akurasi eksternal")):
        s = ov[ov.source == src].set_index("factor")
        if len(s):
            rows.append([lab] + [f"{s.loc[f, 'accuracy'] * 100:.1f}%".replace(".", ",") for f in facs])
    table(["Kelas asli ↓ / faktor kecerahan →"] + [str(f).replace(".", ",") for f in facs], rows,
          note="Isi tabel (baris kelas): persentase citra yang diprediksi Oily setelah kecerahan diubah. "
               "1,0 = gambar asli; < 1 lebih gelap; > 1 lebih terang. Model: DeiSkin 5 fold (tiap citra diuji "
               "dengan model fold-nya).")
    figure(os.path.join(FIG, "Figure 8.png"), "Figure 11. Uji bias cahaya: (A) proporsi prediksi Oily per "
           "kelas asli; (B) akurasi dan proporsi Oily pada data internal dan eksternal.", 6.6)
    for b in LIGHT_BULLETS:
        rich("• " + b)
else:
    para("Sedang dijalankan.")

h2("7.2 Augmentasi cahaya dan protokol pengambilan foto")
rich("**Augmentasi yang disarankan (poin 1).** (a) *Photometric augmentation* saat training: ColorJitter "
     "(brightness ±40%, contrast ±40%, saturation ±30%, hue ±0,02) dan koreksi gamma acak 0,7–1,5, yang umum "
     "untuk citra kulit (Perez et al., 2018); sudah diimplementasikan (`get_transforms(train, light=True)`). "
     "(b) *Color constancy* sebagai pra-pemrosesan di training dan inferensi, misalnya Shades of Gray "
     "(Finlayson & Trezzi, 2004), yang meningkatkan klasifikasi dermoskopi dari kondisi akuisisi berbeda "
     "(Barata, Celebi & Marques, 2015). (c) Untuk kilap minyak: augmentasi *specular highlight* acak bisa "
     "dicoba, tetapi tidak bisa menggantikan foto yang diambil dengan cahaya terkontrol, karena kilap asli "
     "memang informasi yang dipakai untuk menilai kulit berminyak.")
rich("**Setting foto di penelitian lain (poin 2).**")
bullets([
    "Fotografi wajah klinis menstandarkan posisi kamera, jarak, latar polos dan cahaya difus tanpa bayangan "
    "(dua lampu/flash sekitar 45° atau softbox) agar foto dari waktu berbeda bisa dibandingkan (Meneghini & "
    "Biondi, 2012). Alat komersial seperti VISIA memakai bilik tertutup dengan flash standar dan filter "
    "polarisasi.",
    "Dataset selfie konsumen (3.203 foto, Scientific Reports 2026) diambil dengan webcam/kamera depan ponsel "
    "tanpa kontrol cahaya, sehingga eksposur dan warna sangat bervariasi; mereka mensyaratkan wajah frontal "
    "tanpa senyum karena ekspresi mengubah tampilan kulit (Hartmann et al., 2026).",
    "Dataset kondisi kulit Korea (AI-Hub) memotret dengan DSLR di ruang ukur berlampu khusus, sedangkan foto "
    "ponsel/tablet diambil di bawah lampu plafon ruang tunggu; penelitian itu menunjukkan kalibrasi warna per "
    "area wajah diperlukan agar hasil antar-perangkat konsisten (Kang & Kim, arXiv:2512.21988, 2025).",
    "Pengukuran sebum dengan alat (Sebumeter) dilakukan di ruangan bersuhu dan berkelembapan terkontrol, "
    "setelah subjek beradaptasi dan dengan jeda waktu standar setelah mencuci muka (Piérard et al., 2000).",
])
rich("**Protokol yang kami usulkan untuk data sendiri:** ruangan dalam (indoor) tanpa sinar matahari langsung "
     "(jauhi jendela), cahaya difus putih ±5000–6500 K dari depan (ring light/softbox), latar polos, jarak dan "
     "posisi kamera tetap, wajah frontal tanpa senyum, tanpa makeup, foto diambil ±1–2 jam setelah cuci muka "
     "tanpa skincare, white balance dikunci, sertakan kartu warna/abu-abu untuk koreksi warna. Area yang "
     "difoto: dahi dan kedua pipi (T-zone dan U-zone). Label idealnya dari alat ukur (sebumeter/corneometer) "
     "atau dermatolog.")

h2("7.3 Training campuran Figshare : Roboflow = 20 : 80")
rich("**Desain.** Empat kelas bersama (Combination, Dry, Normal, Oily). Sensitive tidak dipakai karena Roboflow "
     "tidak punya kelas itu; kalau tetap dipakai, kelas Sensitive = \"gambar Figshare\" dan menjadi shortcut "
     "baru. Data: 907 citra Figshare + 1.430 foto Roboflow (1 file per foto sumber; split train Roboflow berisi "
     "3 augmentasi per foto). Duplikat dicek ulang dengan dHash pada gabungan (tidak ada yang lintas sumber). "
     "Stratified group 5-fold dengan strata sumber × kelas. Empat komposisi data latih: Figshare saja, Roboflow "
     "saja, campuran 20 : 80, dan campuran 20 : 80 + augmentasi cahaya. Semua diuji pada fold uji dari kedua "
     "sumber.")
mix_csv = os.path.join(MIXD, "summary_table.csv")
if os.path.exists(mix_csv):
    mt = pd.read_csv(mix_csv)
    names = {"fig_only": "Figshare saja", "rf_only": "Roboflow saja", "mix_20_80": "Campuran 20 : 80",
             "mix_20_80_light": "Campuran 20 : 80 + aug. cahaya"}
    rows = []
    for c in names:
        s = mt[mt.config == c].set_index("source")
        if len(s):
            f = lambda src: (f"{s.loc[src, 'acc_mean'] * 100:.1f} ± {s.loc[src, 'acc_sd'] * 100:.1f}%"
                             .replace(".", ",") if src in s.index else "—")
            g = lambda src: (f"{s.loc[src, 'f1_mean']:.3f}".replace(".", ",") if src in s.index else "—")
            rows.append([names[c], f("figshare"), g("figshare"), f("roboflow"), g("roboflow")])
    table(["Data latih", "Akurasi uji Figshare", "Macro-F1", "Akurasi uji Roboflow", "Macro-F1"], rows,
          note="Mean ± SD 5 fold, 4 kelas.")
    figure(os.path.join(FIG, "Figure 9.png"), "Figure 12. (A) Akurasi per sumber data uji untuk tiap komposisi "
           "data latih (garis putus-putus = menebak kelas terbanyak). (B) Porsi foto Roboflow yang ditebak Oily "
           "saat kecerahan diubah (garis titik = porsi Oily sebenarnya).", 6.4)
    rich("Dijalankan di Kaggle GPU T4 (notebook privat `deiskin-mix-20-80`, 20 run, 38 menit, 7 Des 2026).")
    for b in MIX_BULLETS:
        rich("• " + b)
else:
    rich("**Status:** skrip dan paket Kaggle sudah siap (`scripts/run_mix.py`, `notebooks/03_mix_kaggle.ipynb`, "
         "`data/deiskin_mix_data.zip`, 38,6 MB). Training penuh (20 run) tidak bisa dijalankan di laptop karena "
         "RAM hanya 8 GB, sehingga dijalankan di Kaggle GPU T4.")

h2("7.4 Perubahan naskah")
bullets([
    "**Figure dan tabel terpisah** sesuai panduan PeerJ: folder `paper/submission_peerj/` berisi "
    "Manuscript.docx (tanpa tabel/gambar tertanam), Table 1–N.docx dan Figure 1–9.png (300 dpi).",
    "**Legend singkat**: setiap figure punya judul tebal + 2–3 kalimat penjelasan (apa yang ditampilkan, arti "
    "warna/sumbu, temuan utama); setiap tabel punya catatan kaki untuk singkatan dan satuan.",
    "**Sitasi paper UMN** (penulis Universitas Multimedia Nusantara): Jonathan, Widjaja & Suryadibrata (2024) — "
    "fine-tuning CNN; Shabrina et al. (2021) — deteksi wajah + CNN; Aditiya, Overbeek & Pomalingo (2025) — "
    "saliency map (XAI); Sirapanji & Hansun (2014) — sistem pakar masalah kulit wajah; Ghani, Rusli & Iswari "
    "(2019) — face tracking berbasis raut wajah.",
    "**DOI Zenodo**: metadata `.zenodo.json`, `CITATION.cff`, `LICENSE` (MIT) dan `.gitignore` sudah disiapkan. "
    "Langkah berikutnya: buat repo GitHub, hubungkan ke Zenodo, buat release → DOI otomatis (perlu izin/akun "
    "kelompok).",
    "**Bagian baru**: Lighting-bias test dan Mixed-source training di Methods, Results dan Discussion; diskusi "
    "protokol akuisisi foto.",
])

pagebreak()
h1("8. Manuscript")
rich("Naskah lengkap sudah ditulis dalam bahasa Inggris mengikuti panduan PeerJ Computer Science (artikel AI "
     "Application): **paper/manuscript_class_version.docx** (tanpa nomor baris, untuk dosen) dan "
     "**paper/manuscript_peerj_draft.docx** (dengan nomor baris, untuk submit). Isinya sudah lengkap dengan "
     "hasil, 8 tabel, 7 gambar dan 35 referensi yang sudah diverifikasi.")
h2("Judul")
para("DeiSkin: a lightweight vision transformer for five-class skin type classification with leakage-controlled "
     "cross-validation, explainability and external testing", italic=True)
h2("Struktur naskah")
bullets([
    "**Abstract** (terstruktur: Background, Methods, Results, Conclusions; 344 kata) dan **Highlights**.",
    "**Introduction**: masalah penentuan jenis kulit, studi terdahulu (CNN, 3–4 kelas, split tunggal), ViT di "
    "dermatologi, data leakage & shortcut, lima kontribusi.",
    "**Materials & Methods**: dataset, audit, protokol CV, pra-pemrosesan, model, training, uji shortcut, XAI, "
    "uji eksternal, metrik & statistik, infrastruktur.",
    "**Results**: audit & shortcut metadata, performa CV, per kelas, McNemar, XAI, uji eksternal.",
    "**Discussion & Limitations**, **Conclusions**, **References** (35, format PeerJ).",
])
h2("Ringkasan hasil (untuk presentasi)")
bullets([
    "DeiSkin: akurasi **98,88% ± 0,39%**, macro-F1 **0,989** (5-fold CV tanpa leakage), lebih baik dari "
    "MobileNetV2 (96,29%, p < 0,001).",
    "Patch embedding linear = Conv2d: prediksi identik pada semua 1.158 citra.",
    "Shortcut resolusi/JPEG ada, tetapi tidak dipakai model (harmonisasi: 99,40%, tidak berbeda signifikan).",
    "Grad-CAM menunjukkan area yang benar-benar dipakai (lesi pada Combination/Sensitive); Attention Rollout tidak "
    "dapat diandalkan.",
    "Uji eksternal: akurasi **13,3%** pada foto wajah dari sumber lain → model mempelajari ciri sumber dataset, "
    "belum jenis kulit secara umum. DeiSkin belum siap dipakai sebagai produk; perlu data foto wajah terstandar.",
])
h2("Hal yang perlu dikonsultasikan ke dosen")
bullets([
    "Apakah dosen dicantumkan sebagai co-author, dan siapa corresponding author (alamat & email).",
    "Data dataset Figshare (nama penulis, lisensi, DOI) dan izin gambar ber-watermark untuk Figure 6.",
    "Apakah bagian Highlights dipertahankan (bukan bagian standar PeerJ) dan apakah naskah perlu disubmit ke "
    "PeerJ sekarang atau cukup untuk tugas kelas.",
    "Publikasi kode: repositori GitHub + DOI Zenodo (wajib untuk PeerJ).",
    "Konfirmasi nama produk DeiSkin atau alternatif lain.",
    "Apakah eksperimen analisis per area dan fine-tuning (Section 6) dimasukkan ke naskah, dan apakah prototipe "
    "aplikasi perlu dibahas di paper atau cukup sebagai demo kelas.",
])

os.makedirs(os.path.dirname(OUT), exist_ok=True)
doc.save(OUT)
print("wrote", os.path.relpath(OUT, ROOT))
