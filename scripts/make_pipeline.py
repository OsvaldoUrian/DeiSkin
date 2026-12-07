"""Diagram pipeline penelitian lengkap (11 tahap, 4 fase).

python scripts/make_pipeline.py  ->  paper/figures/Figure 2.png (EN) dan paper/figures/pipeline_id.png (ID)
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
COLORS = {"A": "#0F6658", "B": "#8B3C22", "C": "#463A8C", "D": "#8A5A12"}
LIGHT = {"A": "#E3F1EE", "B": "#F6E9E3", "C": "#ECEAF6", "D": "#F6EFE2"}

STAGES = {
    "id": {
        "phases": {"A": "A. DATA", "B": "B. MODEL &\nTRAINING", "C": "C. EVALUASI", "D": "D.\nPELAPORAN"},
        "result": "Hasil",
        "stages": [
            ("A", "1. Akuisisi & kurasi data",
             "Dataset publik Skin Type Identification (Figshare) → duplikat lintas partisi dihapus\n"
             "→ 1.158 citra, 5 kelas: Combination, Dry, Normal, Oily, Sensitive", None),
            ("A", "2. Audit dataset (data leakage & shortcut)",
             "dHash 256-bit + versi mirror (Hamming ≤ 10), digabung union-find • audit resolusi & kualitas JPEG\n"
             "per kelas • cek visual watermark dan sumber gambar",
             "816 grup unik (342 citra duplikat); aturan metadata menebak 266/266 citra Normal"),
            ("A", "3. Pembagian data tanpa leakage",
             "Stratified Group 5-Fold CV: grup duplikat tidak pernah terpisah • validasi dalam ±10% (per grup)\n"
             "untuk early stopping • folds.csv dipakai semua model • split asli 1.008/71/79 sebagai pembanding", None),
            ("A", "4. Pra-pemrosesan & augmentasi",
             "Resize 224×224, normalisasi ImageNet • augmentasi data latih: RandomResizedCrop (0,85–1,0),\n"
             "flip horizontal, rotasi ±10° • salinan harmonisasi: semua citra 128 px, JPEG q75", None),
            ("B", "5. Konfigurasi model (head klasifikasi sama)",
             "DeiSkin = DeiT-Tiny + PureLinearPatchEmbed (5,55 jt parameter, tanpa Conv2d) • DeiT-Tiny standar\n"
             "(Conv2d) • MobileNetV2 • DeiSkin pada citra harmonisasi • head: LN→Dropout→Linear 128→GELU→Linear 5", None),
            ("B", "6. Pelatihan dua tahap (Kaggle, GPU Tesla T4)",
             "Tahap 1: backbone beku, head saja, 5 epoch, AdamW lr 1e-3 • Tahap 2: full fine-tuning ≤ 35 epoch,\n"
             "lr 3e-5 + cosine • CE + label smoothing 0,1, batch 16, AMP, seed 42 • total 21 run", None),
            ("B", "7. Pemilihan model",
             "Checkpoint = validation loss terendah (tahap 1 & 2) • early stopping patience 10\n"
             "• fold uji tidak pernah dipakai untuk keputusan apa pun", None),
            ("C", "8. Evaluasi performa",
             "Accuracy, macro Precision/Recall/F1 (mean ± SD 5 fold) • confusion matrix gabungan & metrik per\n"
             "kelas • uji McNemar eksak + koreksi Holm • efisiensi (parameter, waktu inferensi)",
             "DeiSkin 98,88% ± 0,39%, macro-F1 0,989; MobileNetV2 96,29% (p < 0,001)"),
            ("C", "9. Explainable AI (XAI)",
             "Grad-CAM & Attention Rollout untuk setiap citra uji • border share (porsi relevansi di tepi)\n"
             "• deletion test: tutup 20%/50% patch terpenting vs patch acak (uji faithfulness)",
             "Grad-CAM faithful (akurasi 98,88% → 94,65% vs acak 98,79%); rollout tidak"),
            ("C", "10. Pengujian eksternal",
             "Roboflow Skin types2 (CC BY 4.0): 422 foto wajah, 4 kelas • cek tumpang tindih (0 duplikat)\n"
             "• 5 model fold + ensemble tanpa retraining • gambar penuh dan crop tengah 50%",
             "Akurasi turun ke 13,3% ± 3,1% → model belum menggeneralisasi"),
            ("C", "11. Uji bias cahaya & training campuran (masukan dosen)",
             "Brightness sweep 0,5–1,8× → proporsi prediksi Oily • 4 kelas bersama, Figshare : Roboflow = 20 : 80\n"
             "• pembanding: Figshare saja, Roboflow saja, campuran + augmentasi cahaya (ColorJitter + gamma)",
             "Terang ≠ Oily, tapi recall Oily turun • campuran 20:80: eksternal 34% = baseline"),
            ("D", "12. Analisis & pelaporan",
             "Analisis shortcut & pola kesalahan (Combination ↔ Sensitive) • interpretasi XAI dan generalisasi\n"
             "• penulisan naskah PeerJ Computer Science (DeiSkin)",
             "naskah DeiSkin (versi PeerJ & versi kelas), dokumen progres, kode + notebook"),
            ("D", "13. Prototipe aplikasi DeiSkin",
             "Input: 3 foto close-up (dahi, pipi kiri, pipi kanan) atau 1 foto wajah/kamera → deteksi wajah & potong\n"
             "3 area → resize 224×224 → ensemble 5 model DeiSkin → aturan kesimpulan (Combination / voting)",
             "aplikasi web lokal (Flask), tanpa upload ke internet; ditandai sebagai prototipe riset"),
        ],
    },
    "en": {
        "phases": {"A": "A. DATA", "B": "B. MODEL &\nTRAINING", "C": "C. EVALUATION", "D": "D.\nREPORTING"},
        "result": "Result",
        "stages": [
            ("A", "1. Data acquisition & curation",
             "Public Skin Type Identification dataset (Figshare) → cross-partition duplicates removed\n"
             "→ 1,158 images, 5 classes: Combination, Dry, Normal, Oily, Sensitive", None),
            ("A", "2. Dataset audit (data leakage & shortcuts)",
             "256-bit dHash incl. mirrored version (Hamming ≤ 10), union–find grouping • per-class resolution\n"
             "and JPEG-quality audit • visual check of watermarks and image sources",
             "816 unique groups (342 duplicate images); metadata rule identifies 266/266 Normal images"),
            ("A", "3. Leakage-free data splitting",
             "Stratified group 5-fold CV: duplicate groups never split • inner validation ≈10% (by group)\n"
             "for early stopping • one folds.csv for all models • original 1,008/71/79 split for comparison", None),
            ("A", "4. Pre-processing & augmentation",
             "Resize 224×224, ImageNet normalisation • training augmentation: RandomResizedCrop (0.85–1.0),\n"
             "horizontal flip, rotation ±10° • harmonised copy: all images 128 px, JPEG q75", None),
            ("B", "5. Model configurations (identical head)",
             "DeiSkin = DeiT-Tiny + PureLinearPatchEmbed (5.55 M parameters, no Conv2d) • standard DeiT-Tiny\n"
             "(Conv2d) • MobileNetV2 • DeiSkin on harmonised images • head: LN→Dropout→Linear 128→GELU→Linear 5", None),
            ("B", "6. Two-stage training (Kaggle, Tesla T4 GPU)",
             "Stage 1: frozen backbone, head only, 5 epochs, AdamW lr 1e-3 • Stage 2: full fine-tuning ≤ 35 epochs,\n"
             "lr 3e-5 + cosine • CE + label smoothing 0.1, batch 16, AMP, seed 42 • 21 runs in total", None),
            ("B", "7. Model selection",
             "Checkpoint = lowest validation loss (stages 1 & 2) • early stopping, patience 10\n"
             "• test folds never used for any decision", None),
            ("C", "8. Performance evaluation",
             "Accuracy, macro precision/recall/F1 (mean ± SD over 5 folds) • pooled confusion matrix & per-class\n"
             "metrics • exact McNemar test + Holm correction • efficiency (parameters, inference time)",
             "DeiSkin 98.88% ± 0.39%, macro-F1 0.989; MobileNetV2 96.29% (p < 0.001)"),
            ("C", "9. Explainable AI (XAI)",
             "Grad-CAM & attention rollout for every test image • border share (relevance at image edges)\n"
             "• deletion test: occlude top 20%/50% patches vs random patches (faithfulness)",
             "Grad-CAM faithful (accuracy 98.88% → 94.65% vs 98.79% random); rollout not"),
            ("C", "10. External testing",
             "Roboflow Skin types2 (CC BY 4.0): 422 facial photographs, 4 classes • overlap check (0 duplicates)\n"
             "• 5 fold models + ensemble, no retraining • full image and 50% central crop",
             "Accuracy drops to 13.3% ± 3.1% → no generalisation to other sources yet"),
            ("C", "11. Lighting-bias test & mixed-source training",
             "Brightness sweep 0.5–1.8× → share predicted Oily • 4 shared classes, Figshare : Roboflow = 20 : 80\n"
             "• baselines: Figshare only, Roboflow only, mix + lighting augmentation (ColorJitter + gamma)",
             "Brightening lowers Oily recall • 20:80 mix: external 34% = majority baseline"),
            ("D", "12. Analysis & reporting",
             "Shortcut and error analysis (Combination ↔ Sensitive) • interpretation of XAI and generalisation\n"
             "• manuscript for PeerJ Computer Science (DeiSkin)",
             "DeiSkin manuscript, code and notebooks for reproduction"),
        ],
    },
}


def draw(lang, path):
    cfg = STAGES[lang]
    W, BOX_X, BOX_W = 10.0, 1.25, 8.6
    heights = [0.98 if r else 0.78 for _, _, _, r in cfg["stages"]]
    gap = 0.22
    H = sum(heights) + gap * (len(heights) - 1) + 0.3
    fig, ax = plt.subplots(figsize=(W, H))
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    y = H - 0.15
    spans, centers = {}, []
    for (ph, title, detail, result), h in zip(cfg["stages"], heights):
        top, bot = y, y - h
        ax.add_patch(FancyBboxPatch((BOX_X, bot), BOX_W, h, boxstyle="round,pad=0,rounding_size=0.08",
                                    fc=LIGHT[ph], ec=COLORS[ph], lw=1.6))
        ax.text(BOX_X + 0.15, top - 0.13, title, fontsize=10.5, fontweight="bold", color=COLORS[ph], va="top")
        ax.text(BOX_X + 0.15, top - 0.38, detail, fontsize=7.6, color="#222222", va="top", linespacing=1.35)
        if result:
            ax.text(BOX_X + 0.15, bot + 0.1, f"▶ {cfg['result']}: {result}", fontsize=7.6, color=COLORS[ph],
                    fontweight="bold", va="bottom")
        spans.setdefault(ph, [top, bot])
        spans[ph][1] = bot
        centers.append((top, bot))
        y = bot - gap
    for (t1, b1), (t2, b2) in zip(centers, centers[1:]):
        ax.add_patch(FancyArrowPatch((BOX_X + BOX_W / 2, b1), (BOX_X + BOX_W / 2, t2), arrowstyle="-|>",
                                     mutation_scale=14, color="#555555", lw=1.3))
    for ph, (top, bot) in spans.items():
        ax.add_patch(FancyBboxPatch((0.12, bot), 0.95, top - bot, boxstyle="round,pad=0,rounding_size=0.08",
                                    fc=COLORS[ph], ec="none"))
        ax.text(0.595, (top + bot) / 2, cfg["phases"][ph], rotation=90, color="white",
                fontsize=10 if top - bot > 2 else 7.5,
                fontweight="bold", ha="center", va="center", linespacing=1.2)
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print("wrote", os.path.relpath(path, ROOT))


if __name__ == "__main__":
    out = os.path.join(ROOT, "paper", "figures")
    draw("en", os.path.join(out, "Figure 2.png"))
    draw("id", os.path.join(out, "pipeline_id.png"))
