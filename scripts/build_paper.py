"""Build the PeerJ Computer Science manuscript draft (Word).

python scripts/build_paper.py  ->  paper/manuscript_peerj_draft.docx

Formatting follows the PeerJ CS author instructions: Times New Roman 12 pt, 1" margins, left-aligned
text, line numbers, author cover page, standard sections for an AI Application article.
Yellow-highlighted text = PENDING (filled after the Kaggle run) or VERIFY (author must confirm).
"""
import json
import os

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_COLOR_INDEX
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import sys
CLASS_VERSION = "--class-version" in sys.argv  # tanpa nomor baris, untuk dosen/kelas
OUT = os.path.join(ROOT, "paper", "manuscript_class_version.docx" if CLASS_VERSION else "manuscript_peerj_draft.docx")
REFS = json.load(open(os.path.join(ROOT, "paper", "references_crossref.json"), encoding="utf-8"))

doc = Document()

# ---------- page & base style ----------
sec = doc.sections[0]
sec.page_width, sec.page_height = Inches(8.5), Inches(11)
for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
    setattr(sec, side, Inches(1))
ln = OxmlElement("w:lnNumType")  # continuous line numbering (required by PeerJ for review)
ln.set(qn("w:countBy"), "1")
ln.set(qn("w:restart"), "continuous")
ln.set(qn("w:distance"), "360")
if not CLASS_VERSION:
    sec._sectPr.append(ln)

normal = doc.styles["Normal"]
normal.font.name = "Times New Roman"
normal.font.size = Pt(12)
normal.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
normal.paragraph_format.line_spacing = 1.5
normal.paragraph_format.space_after = Pt(6)
normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
for lvl, size in ((1, 14), (2, 12), (3, 12)):
    st = doc.styles[f"Heading {lvl}"]
    st.font.name, st.font.size, st.font.bold = "Times New Roman", Pt(size), True
    st.font.italic = lvl == 3
    st.font.color.rgb = None
    rf = st.element.rPr.rFonts
    for attr in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):  # theme fonts override name
        if rf.get(qn(attr)) is not None:
            del rf.attrib[qn(attr)]
    for attr in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rf.set(qn(attr), "Times New Roman")
    st.paragraph_format.space_before, st.paragraph_format.space_after = Pt(12), Pt(6)
    st.paragraph_format.keep_with_next = True


def _runs(p, text):
    """Very small inline markup: **bold**, *italic*, [[PENDING/VERIFY text]] -> yellow highlight."""
    import re
    for tok in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*|\[\[[^\]]+\]\])", text):
        if not tok:
            continue
        if tok.startswith("**"):
            p.add_run(tok[2:-2]).bold = True
        elif tok.startswith("[["):
            r = p.add_run("[" + tok[2:-2] + "]")
            r.font.highlight_color = WD_COLOR_INDEX.YELLOW
        elif tok.startswith("*"):
            p.add_run(tok[1:-1]).italic = True
        else:
            p.add_run(tok)
    return p


def P(text, **kw):
    p = doc.add_paragraph()
    for k, v in kw.items():
        setattr(p.paragraph_format, k, v)
    return _runs(p, text)


def H(text, level=1):
    return doc.add_heading(text, level=level)


def BUL(items):
    for it in items:
        _runs(doc.add_paragraph(style="List Bullet"), it)


def EQ(text, number):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Inches(0.5)
    r = p.add_run(text)
    r.italic = True
    p.add_run(f"\t({number})")
    return p


TABLES = []  # (caption, header, rows, note); PeerJ: one file per table ('Table N.docx')

# Figure title (bold) + short self-contained legend, as required by the PeerJ author instructions.
FIGURE_LEGENDS = [
    "**Figure 1. Example images from each class of the curated dataset.** One close-up skin image per class "
    "(A–E: Combination, Dry, Normal, Oily, Sensitive), resized to the same display size; the original size is "
    "given below each image. The images are skin patches rather than whole faces, and Normal images are "
    "smaller than those of the other classes (Table 1).",
    "**Figure 2. Study pipeline.** The study consists of 12 stages in four phases. Data (green): acquisition, "
    "duplicate and shortcut audit, leakage-free splitting and pre-processing. Model and training (red): four "
    "configurations, two-stage training and checkpoint selection on validation loss. Evaluation (purple): "
    "cross-validated performance, explainability, external test, lighting-bias test and mixed-source "
    "training. Reporting (brown). Boxes marked ▶ give the key result of a stage.",
    "**Figure 3. Pooled confusion matrices of the four configurations.** Each matrix sums the predictions "
    "of the five test folds (1,158 images). Rows: true class; columns: predicted class; numbers are image "
    "counts and darker cells hold more images. (A) deit_linear (DeiSkin), (B) deit_conv, (C) "
    "cnn_mobilenetv2, (D) deit_linear_harmonized. Most errors lie between Combination and Sensitive.",
    "**Figure 4. Learning curves of DeiSkin.** Training (solid) and inner-validation (dashed) loss and "
    "accuracy per epoch for folds 0–4 (panels A–E). The vertical dashed line marks the start of stage 2 "
    "(full fine-tuning); the selected checkpoint is the epoch with the lowest validation loss.",
    "**Figure 5. Macro-F1 of the four configurations.** Bars show the mean over the five test folds and "
    "error bars one standard deviation. deit_linear and deit_conv give identical results; MobileNetV2 is "
    "lower; harmonised images do not lower the score.",
    "**Figure 6. Explanation maps of DeiSkin.** Columns: one correctly classified test image per class and "
    "one Sensitive image misclassified as Combination. Rows: input image, attention rollout and Grad-CAM; "
    "warmer colours mark patches with higher relevance for the predicted class. Grad-CAM focuses on "
    "inflamed lesions for Combination and Sensitive, whereas rollout highlights the image corners. "
    "Some images carry the watermark of the DermNet image library, as distributed in the public dataset.",
    "**Figure 7. Confusion matrix of the external test.** Predictions of the five-fold ensemble of DeiSkin "
    "on 422 facial photographs of the Roboflow Skin types2 dataset (full images, no retraining). Rows: true "
    "class (the external data have no Sensitive class); columns: predicted class; numbers are image counts. "
    "Half of the photographs are predicted as Sensitive and no Dry photograph is recognised.",
    "**Figure 8. Lighting-bias test.** Test images were darkened or brightened with a global factor (1.0 = "
    "original; dotted line) before prediction by DeiSkin. (A) Share of internal test images predicted as Oily, "
    "per true class: brightening does not turn other classes into Oily but removes the Oily label from Oily "
    "images. (B) Accuracy (solid) and share predicted as Oily (dashed) on the internal test folds and on 422 "
    "external full-face photographs. (C) Share predicted as Oily for 750 forehead and cheek crops of 250 "
    "external faces, per true class: most crops are called Oily whatever their label, most often at the "
    "original exposure.",
    "**Figure 9. Mixed-source training.** Models were trained on Figshare only, Roboflow only, a 20:80 "
    "Figshare:Roboflow mix, or the same mix with lighting augmentation (four classes: Combination, Dry, Normal, "
    "Oily). (A) Accuracy (mean ± SD over five folds) on internal (Figshare) and external (Roboflow) test images; "
    "dashed lines mark the majority-class accuracy of each source. (B) Share of external test images predicted "
    "as Oily after darkening or brightening (1.0 = original); the dotted line is the true Oily share. Mixing "
    "keeps internal accuracy high but external accuracy stays at the majority baseline.",
]


def TABLE(caption, header, rows, note=None):
    TABLES.append((caption, header, rows, note))
    if not CLASS_VERSION:  # PeerJ: tables are uploaded as separate files, not embedded in the manuscript
        return
    write_table(doc, caption, header, rows, note)


def write_table(d, caption, header, rows, note=None):
    _runs(d.add_paragraph(), caption)
    t = d.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    for i, h in enumerate(header):
        cell = t.rows[0].cells[i]
        cell.text = ""
        cell.paragraphs[0].add_run(h).bold = True
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            _runs(cells[i].paragraphs[0], str(v))
    for row in t.rows:
        for c in row.cells:
            for p in c.paragraphs:
                p.paragraph_format.line_spacing = 1.0
                p.paragraph_format.space_after = Pt(0)
                for r in p.runs:
                    r.font.size = Pt(10)
    if note:
        n = _runs(d.add_paragraph(), note)
        for r in n.runs:
            r.font.size = Pt(10)


def PAGEBREAK():
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


# =====================================================================
# COVER PAGE
# =====================================================================
TITLE = ("DeiSkin: a lightweight vision transformer for five-class skin type classification with "
         "leakage-controlled cross-validation, explainability and external testing")
t = doc.add_paragraph()
t.add_run(TITLE).bold = True
t.runs[0].font.size = Pt(16)
P("Osvaldo Urian Kurniawan¹, Nevan Anderton Lie¹, Aryaka Alif Septiano Dery¹, Richard Stern Chandra¹, "
  "Farell Timothy¹, David Agustriawan¹")
P("¹ Department of Informatics, Faculty of Engineering and Informatics, Universitas Multimedia Nusantara, "
  "Tangerang, Banten, Indonesia")
P("Corresponding Author:")
P("Osvaldo Urian Kurniawan¹")
P("Jl. Scientia Boulevard, Gading Serpong, Tangerang, Banten, 15810, Indonesia")
# Email korespondensi disimpan di file lokal (tidak ikut repo publik): paper/contact_email.txt
_email_file = os.path.join(ROOT, "paper", "contact_email.txt")
_email = open(_email_file, encoding="utf-8").read().strip() if os.path.exists(_email_file) else "[[EMAIL]]"
P(f"Email address: {_email}")
PAGEBREAK()

# =====================================================================
# ABSTRACT
# =====================================================================
H("Abstract")
P("**Background.** Knowing one's skin type (normal, dry, oily, combination or sensitive) guides the choice "
  "of skincare products, but assessment still relies on subjective inspection or instruments that are not "
  "widely available. Published deep-learning studies mostly use convolutional neural networks (CNNs) on "
  "three or four classes and report a single train/test split. We present DeiSkin, a five-class classifier "
  "based on the lightweight vision transformer DeiT-Tiny, and evaluate how far its accuracy can be trusted: "
  "without data leakage, under cross-validation, through explainability and on external data.")
P("**Methods.** We audited a public 1,158-image dataset for near-duplicates and acquisition artifacts and "
  "evaluated four configurations with stratified group 5-fold cross-validation in which duplicate groups never "
  "cross folds: DeiSkin (DeiT-Tiny with a purely linear patch embedding), standard DeiT-Tiny, MobileNetV2, and "
  "DeiSkin trained on images harmonised to a common resolution and JPEG quality. Predictions were explained "
  "with attention rollout and Grad-CAM, whose faithfulness was checked with a deletion test. The five fold "
  "models were applied without retraining to 422 facial photographs from an independent public dataset; we "
  "also tested sensitivity to image brightness and trained on a 20:80 mix of internal and external images.")
P("**Results.** The audit found 342 mirrored or near-identical images, and a rule using only file resolution "
  "and compression identified all 266 Normal images with no false positives. Under leakage-controlled "
  "cross-validation, DeiSkin reached 98.88% ± 0.39% accuracy and a macro-F1 of 0.989 ± 0.004, outperforming "
  "MobileNetV2 (96.29% ± 0.85%; exact McNemar p < 0.001); the linear and convolutional embeddings gave "
  "identical predictions, and harmonisation did not reduce performance (99.40% ± 0.38%). Grad-CAM maps were "
  "faithful (occluding the 20% most relevant patches lowered accuracy to 94.65%, versus 98.79% for random "
  "patches) whereas attention rollout was not. On the external photographs, accuracy fell to 13.32% ± 3.08% "
  "(macro-F1 0.149), below chance for four classes, with half of the images predicted as Sensitive and no Dry "
  "image recognised. Brightening did not turn other classes into Oily but lowered Oily recall (53.3% at "
  "factor 1.8). Mixed-source training kept internal accuracy at 95.27% but external accuracy stayed at the "
  "majority-class level (34.33%).")
P("**Conclusions.** Near-perfect accuracy under careful, leakage-free cross-validation did not transfer to "
  "images from another source. Within-dataset evaluation, even when duplicates are controlled, can greatly "
  "overestimate real-world performance in skin-type classification; external testing and faithful "
  "explanations should be standard, and DeiSkin requires training on diverse, standardised facial "
  "photographs before practical use.")

H("Highlights")
BUL([
    "Accuracy without data leakage: 342 duplicate images were grouped so they never cross training and test "
    "folds; DeiSkin reached 98.88% ± 0.39% accuracy in stratified group 5-fold cross-validation.",
    "Shortcut audit: file resolution and compression alone identify the Normal class perfectly, but "
    "harmonising them did not change DeiSkin's accuracy.",
    "Explainability: Grad-CAM maps were faithful in a deletion test; attention rollout was dominated by "
    "corner artifacts.",
    "External test: on 422 facial photographs from another source, accuracy dropped to 13.3%, showing that "
    "internal accuracy does not reflect real-world performance.",
    "Lighting and data mixing: brightness changes reduced Oily recall, and training on a 20:80 mix of internal "
    "and external images did not raise external accuracy above the majority class.",
])

# =====================================================================
# INTRODUCTION
# =====================================================================
H("Introduction")
P("Skin type is commonly described by five categories, normal, dry, oily, combination and sensitive, which "
  "reflect sebum production, stratum corneum hydration, pore size and barrier reactivity (Baumann, 2008). "
  "Misjudging one's skin type leads to inappropriate active ingredients and products, which can aggravate "
  "barrier damage or acne. In practice, skin type is judged by visual and tactile inspection, by "
  "self-report questionnaires such as the Baumann Skin Type Indicator, or by bioengineering instruments such "
  "as the Corneometer and Sebumeter; the first two are subjective and the last requires equipment that "
  "consumers rarely have (Oliveira et al., 2023). Rule-based expert systems that recommend care for facial "
  "skin problems (Sirapanji & Hansun, 2014) still depend on the user's own description of the skin. "
  "Image-based classification is therefore attractive as a fast, non-invasive first assessment.")
P("Most image-based skin-type studies use CNNs with transfer learning. Saiwaeo et al. (2023) compared "
  "several CNNs on 329 images of normal, oily and dry skin, expanded to 1,316 images by contrast enhancement "
  "and rotation, and reported 89.70% accuracy on unseen data. Muttaqin & Widodo (2025) classified normal, "
  "oily, dry and acne-prone faces collected from public repositories, reaching 90.12% accuracy with "
  "InceptionV3. Ran et al. (2024) combined skin images with physiological measurements to predict the "
  "dimensions of the Baumann indicator with a modified Inception-v3, and Kiranmai et al. (2026) combined CNN "
  "features with texture models for dry, normal and oily skin. Fine-tuning ImageNet-pretrained CNNs is "
  "likewise the usual strategy for small medical image datasets (Jonathan, Widjaja & Suryadibrata, 2024). "
  "Related facial-analysis work grades oiliness "
  "by facial region (Yao et al., 2026) and detects redness-dominated conditions such as rosacea with CNN "
  "ensembles (Park et al., 2023). Two gaps recur in this literature: few studies cover all five skin types, "
  "in particular the sensitive class, and almost all report a single split of a small dataset, sometimes "
  "after augmenting images before splitting, which lets near-copies of a training image reach the test set.")
P("Vision transformers (ViTs) model relations between all image patches through self-attention "
  "(Dosovitskiy et al., 2021) and have become competitive with CNNs in dermatology. In a comparison of 15 "
  "CNNs and 15 ViTs on dermoscopic skin-cancer datasets, transformers were generally more accurate "
  "(Aruk, Pacal & Toprak, 2026); lightweight or hybrid designs such as DermViT (Zhang et al., 2025) and "
  "EViT-Dens169 (Halawani et al., 2025) reduce computation or restore local detail lost when images are cut "
  "into patches; and on clinical photographs of inflammatory skin disease, transformer attention aligned "
  "more closely with clinically relevant regions than CNN attention (Yodrabum et al., 2025). Transformers "
  "are, however, data-hungry. The data-efficient image transformer (DeiT) was trained with strong "
  "regularisation on ImageNet-1k alone (Touvron et al., 2021), and DeiT-style models have outperformed plain "
  "ViTs on small medical datasets (Sevinc, Ucan & Kaya, 2025). With about 5.5 million parameters, "
  "DeiT-Tiny is a natural candidate for a small skin-type dataset and for later use on consumer devices.")
P("A high accuracy on a small public dataset is only meaningful if the test images are independent of the "
  "training images and if the labels cannot be predicted from incidental properties of the images. Both "
  "assumptions often fail in medical imaging. Duplicates within and across releases of the ISIC "
  "dermoscopy archive inflated reported performance (Cassidy et al., 2022), and splitting images of the same "
  "lesion across training and test sets measurably inflates skin-lesion metrics (Kesimal & Özcan, 2026). "
  "Image-level rather than patient-level splits inflated test accuracy in optical coherence tomography "
  "(Tampu, Eklund & Haj-Hosseini, 2022), public medical datasets are frequently re-uploaded with "
  "duplicates and altered labels (Jiménez-Sánchez et al., 2024), and train–test leakage is common in "
  "general-purpose visual datasets as well (Ramos, Ramos & Garcia, 2025). Separately, classifiers learn shortcuts: "
  "cues such as coloured patches, rulers or ink that correlate with the label in a given dataset "
  "(Geirhos et al., 2020; Nauta et al., 2021). Removing one artifact does not guarantee that a model then "
  "relies on clinically meaningful features (Bissoto et al., 2023).")
P("This study presents **DeiSkin**, a five-class skin-type classifier built on DeiT-Tiny with a purely linear "
  "patch embedding, and asks a question that accuracy alone cannot answer: how far can its accuracy be "
  "trusted? We therefore focus on four aspects of evaluation: accuracy measured without data leakage, "
  "cross-validation that respects duplicate images, explainability, and testing on external data. Our "
  "contributions are:")
BUL([
    "**Data-leakage audit.** We quantify mirrored and near-duplicate images in a public dataset and show that "
    "the Normal class can be identified from file resolution and JPEG compression alone.",
    "**Leakage-controlled cross-validation.** A stratified group 5-fold protocol in which duplicate groups "
    "never span training and test data and model selection never uses test data.",
    "**Controlled model comparison.** DeiSkin is compared with standard DeiT-Tiny and MobileNetV2 under "
    "identical folds and settings, and the linear patch embedding is shown to be equivalent to the "
    "convolutional one; a harmonisation experiment measures dependence on acquisition artifacts.",
    "**Explainability (XAI).** Attention rollout and Grad-CAM maps are computed for every test image and "
    "checked for faithfulness with a deletion test.",
    "**External test.** The trained models are applied, without retraining, to 422 facial photographs from "
    "an independent public dataset.",
])

# =====================================================================
# MATERIALS & METHODS
# =====================================================================
H("Materials & Methods")
H("Dataset", 2)
P("We used the *Skin Type Identification* dataset published on Figshare (Solanga Arachchi, 2025; "
  "DOI: 10.6084/m9.figshare.29634428.v1). The record specifies no licence and states that the data are "
  "intended for academic and research purposes only. The raw archive contained "
  "identical images and augmented variants spread across its training, validation and test folders. Before "
  "this study the archive was curated by removing duplicates that crossed partitions, giving 1,158 JPEG images "
  "in five classes with an original split of 1,008 training, 71 validation and 79 test images (Table 1). "
  "Fourteen additional dry-skin images that were collected from a web search during the study were not used, "
  "because their licence and labels could not be verified. The images are close-up photographs of skin "
  "patches rather than whole faces (Fig. 1). Figure 2 summarises the 12 stages of the study, from data "
  "acquisition to reporting.")
TABLE("**Table 1. Composition of the curated dataset.** Counts per class in the original split, number of "
      "unique duplicate groups, and file properties.",
      ["Class", "Train", "Valid", "Test", "Total", "Unique groups", "Resolution (px)", "JPEG quality"],
      [["Combination", 227, 20, 22, 269, 170, "224 × 224", "≈75"],
       ["Dry", 124, 3, 5, 132, 80, "224 × 224", "≈75"],
       ["Normal", 229, 18, 19, 266, 265, "150 × 150 (242), 244 × 244 (24)", "≈95"],
       ["Oily", 214, 12, 14, 240, 142, "224 × 224", "≈75"],
       ["Sensitive", 214, 18, 19, 251, 159, "224 × 224", "≈75"],
       ["Total", 1008, 71, 79, 1158, 816, "", ""]],
      note="JPEG quality was estimated from the luminance quantisation table (DC coefficient 8 ≈ quality 75; "
           "≤ 2 ≈ quality 95 or higher). Unique groups: connected components of images whose perceptual hashes "
           "(or the hash of the mirrored image) differ by at most 10 of 256 bits.")

H("Dataset audit", 2)
P("**Duplicates.** For every image we computed a 256-bit difference hash (dHash) from a 17 × 16 grayscale "
  "thumbnail, and the same hash of its horizontally mirrored version. Two images were linked when the "
  "Hamming distance between their hashes, or between one hash and the other image's mirrored hash, was at "
  "most 10 bits, and linked images were merged into groups with a union–find structure. This produced 816 "
  "groups: 333 pairs, three groups of four images and 480 singletons, so 342 images (29.5%) were copies of "
  "another image. All groups contained a single label and none crossed the original partitions. Duplicates "
  "were concentrated in four classes (Table 1); in the original training folder, roughly half of the "
  "Combination, Dry, Oily and Sensitive images were mirrored copies.")
P("**Acquisition properties.** All Combination, Dry, Oily and Sensitive images were 224 × 224 pixels with "
  "JPEG quality of about 75, whereas every Normal image was 150 × 150 or 244 × 244 pixels with quality of "
  "about 95 (Table 1). Visual inspection further showed watermarks of a dermatology image library on many "
  "Combination and Sensitive images and of a skincare retailer on some Dry images, and Normal images that "
  "appear to show body rather than facial skin. Because such properties can be learned instead of skin "
  "appearance, we measured them explicitly (see *Shortcut test*).")

H("Evaluation protocol", 2)
P("The original split leaves only five Dry images for testing, too few for a stable estimate. We therefore "
  "pooled all 1,158 images and used stratified group 5-fold cross-validation (scikit-learn "
  "StratifiedGroupKFold, shuffled, random state 42) with the duplicate groups as the grouping variable, so "
  "that copies of an image never appear in both training and test data. Each fold served once as the test "
  "set (224–238 images, including 22–29 Dry images; Table 2). Within the remaining four folds, about 10% of "
  "the groups were held out as an inner validation set (first split of a stratified group 10-fold partition; "
  "91–96 images, 7–12 of them Dry) and used only for early stopping and checkpoint selection; test folds were "
  "never used for any model or training decision. The fold assignment was saved and reused by every "
  "configuration. For comparison with earlier work, the main model was also trained once on the original "
  "split.")
TABLE("**Table 2. Test-fold composition** (number of images per class).",
      ["Fold", "Combination", "Dry", "Normal", "Oily", "Sensitive", "Total"],
      [[0, 54, 27, 52, 50, 50, 233], [1, 51, 27, 54, 41, 51, 224], [2, 57, 22, 53, 49, 49, 230],
       [3, 55, 29, 52, 51, 51, 238], [4, 52, 27, 55, 49, 50, 233], ["Total", 269, 132, 266, 240, 251, 1158]])

H("Pre-processing and augmentation", 2)
P("Training images were augmented on the fly with random resized cropping to 224 × 224 pixels "
  "(scale 0.85–1.0), horizontal flipping (p = 0.5) and rotation of up to ±10°. Validation and test images "
  "were only resized to 224 × 224 pixels. All images were converted to RGB and normalised with the ImageNet "
  "channel means and standard deviations.")

H("Models", 2)
P("We compared four configurations, chosen to isolate one factor at a time.")
P("**DeiSkin: DeiT-Tiny with linear patch embedding (deit_linear, main model).** DeiT-Tiny (deit_tiny_patch16_224, "
  "pretrained on ImageNet-1k; Touvron et al., 2021) splits a 224 × 224 × 3 image into N = 196 non-overlapping "
  "16 × 16 patches. We replaced the convolutional patch embedding with an explicit unfold-and-project "
  "operation: each patch is flattened to a 768-dimensional vector x_p and projected to D = 192 dimensions by "
  "a linear layer whose weights are copied from the pretrained convolution kernel:")
EQ("z₀ = [x_class ; x_p¹E ; x_p²E ; … ; x_pᴺE] + E_pos,   E ∈ ℝ^(768×192), E_pos ∈ ℝ^((N+1)×192)", 1)
P("Twelve transformer encoder blocks with three attention heads (d_k = 64) then apply multi-head "
  "self-attention,")
EQ("Attention(Q, K, V) = softmax(QKᵀ / √d_k) V", 2)
P("and the class token is passed to the classification head. Because a convolution whose stride equals its "
  "kernel size is a linear map applied to each patch, this embedding is mathematically equivalent to the "
  "original one; we verified the equivalence numerically with the pretrained weights "
  "(maximum absolute difference 5.2 × 10⁻⁶ on random inputs, i.e. floating-point rounding). The resulting network contains no "
  "convolutional layer and has 5,550,149 parameters.")
P("**Standard DeiT-Tiny (deit_conv).** The same network with the original convolutional patch embedding. "
  "Both DeiT configurations start from identical weights, including the randomly initialised head, so any "
  "difference between them reflects numerical non-determinism rather than the architecture.")
P("**MobileNetV2 (cnn_mobilenetv2).** A lightweight CNN (Sandler et al., 2018) pretrained on ImageNet, "
  "included because MobileNet variants are common baselines in skin-type studies (Saiwaeo et al., 2023; "
  "Muttaqin & Widodo, 2025).")
P("**DeiT-Tiny on harmonised images (deit_linear_harmonized).** The main model trained and tested on a copy "
  "of the dataset in which every image was resized to 128 × 128 pixels (bicubic) and re-encoded as JPEG with "
  "quality 75 and 4:2:0 chroma subsampling, before the usual resizing to 224 × 224 pixels (see "
  "*Shortcut test*).")
P("All configurations use the same classification head: layer normalisation, dropout (0.3), a linear layer "
  "to 128 units, GELU, dropout (0.2) and a linear layer to the five classes. Models were implemented in "
  "PyTorch with the timm library (Wightman, 2019).")

H("Training", 2)
P("Training followed two stages (Table 3). In stage 1 the backbone was frozen and only the head was trained; "
  "in stage 2 all parameters were fine-tuned with a lower learning rate and cosine annealing. The loss was "
  "cross-entropy with label smoothing (ε = 0.1; Müller, Kornblith & Hinton, 2019), optimised with AdamW "
  "(Loshchilov & Hutter, 2019) and automatic mixed precision. The checkpoint with the lowest inner-validation "
  "loss over both stages was restored for testing; stage 2 stopped early after 10 epochs without improvement. "
  "Validation loss was preferred over validation macro-F1 for selection because the inner validation set "
  "contains only 7–12 Dry images per fold, which makes F1 unstable. Hyperparameters were the same for all "
  "configurations and were not tuned per model. Random seeds were fixed (42) for every run.")
TABLE("**Table 3. Training configuration** (identical for all models).",
      ["Setting", "Stage 1 (head only)", "Stage 2 (full fine-tuning)"],
      [["Trainable parameters", "Classification head", "All"],
       ["Maximum epochs", "5", "35 (early stopping, patience 10)"],
       ["Optimizer", "AdamW", "AdamW"],
       ["Learning rate", "1 × 10⁻³ (constant)", "3 × 10⁻⁵ (cosine annealing to 1 × 10⁻⁶)"],
       ["Weight decay", "0.01", "0.05"],
       ["Batch size", "16", "16"],
       ["Loss", "Cross-entropy, label smoothing 0.1", "Cross-entropy, label smoothing 0.1"],
       ["Checkpoint selection", "Lowest inner-validation loss over both stages", ""]])

H("Shortcut test", 2)
P("To quantify how predictable the Normal class is from file properties alone, we applied a fixed rule "
  "without any training: an image is predicted Normal if its width differs from 224 pixels or its JPEG "
  "luminance DC quantisation value is at most 2 (quality ≈ 95). To measure how much the trained model depends "
  "on these properties, we compared the main model trained on original images with the same model trained "
  "on harmonised images. We chose 128 pixels, below the smallest resolution in the dataset (150 pixels), so "
  "that every image in every class undergoes the same decode–resample–re-encode pipeline; harmonising to "
  "150 pixels would have resampled all classes except most Normal images. Harmonisation removes differences in "
  "resolution and compression settings, but not in image content such as watermarks or anatomical site.")

H("Explainability analysis", 2)
P("Saliency maps are a common way to check which image regions a classifier relies on (Aditiya, Overbeek & "
  "Pomalingo, 2025). To see which image regions drive DeiSkin's predictions, we computed two explanation maps "
  "for every image, "
  "always with the fold model for which that image was a test image. **Attention rollout** (Abnar & Zuidema, "
  "2020) multiplies the head-averaged attention matrices of all 12 blocks, each augmented with the identity to "
  "account for residual connections, and reads the relevance of the 196 patches from the class-token row. "
  "**Grad-CAM** (Selvaraju et al., 2017), adapted to transformers, weights the patch tokens entering the last "
  "block (after its first layer normalisation) by the spatially averaged gradient of the predicted class score "
  "and keeps the positive part. Both maps were normalised to sum to one over the 14 × 14 patch grid.")
P("We summarised the maps in two ways. First, the **border share**: the fraction of relevance in the outer "
  "two-patch band of the grid, which covers 49.0% of the image area and contains most watermarks and "
  "background. Second, a **deletion test** to check whether a map is faithful to the model (Samek et al., "
  "2017): we replaced the 20% or 50% most relevant patches with the ImageNet mean and measured accuracy, and "
  "compared this with replacing the same number of randomly chosen patches. A faithful map should cause a "
  "much larger drop than random occlusion.")

H("External test", 2)
P("To test generalisation to images from a different source, we used the *Skin types2* dataset published on "
  "Roboflow Universe under a CC BY 4.0 licence (theaskin, 2024). It contains facial photographs letterboxed to "
  "640 × 640 pixels in four of our five classes (combination, dry, normal and oily; no sensitive class). Its "
  "training split contains augmented copies, so we used only the validation and test splits: 422 original "
  "images (59 combination, 97 dry, 122 normal and 144 oily). A perceptual-hash check found no overlap with our "
  "dataset. Each of the five fold models of DeiSkin was applied without any retraining, and we also averaged "
  "their predicted probabilities (ensemble). Because the external images show whole faces whereas our "
  "training images are skin close-ups, we evaluated both the full image and a central crop covering 50% of "
  "the width and height. A prediction of Sensitive counts as an error; macro-averaged metrics are computed "
  "over the four classes present.")

H("Lighting-bias test", 2)
P("Oily skin appears shiny, and in our dataset Oily and Dry images are on average brighter than the other "
  "classes (Table 9). To test whether DeiSkin associates brightness itself with oiliness, every test image was "
  "brightened or darkened with a global factor (0.5, 0.7, 0.85, 1.0, 1.15, 1.3, 1.5 and 1.8; Pillow "
  "ImageEnhance.Brightness) before the usual pre-processing, always with the fold model for which the image "
  "was a test image. We recorded accuracy and the share of images predicted as Oily, per true class. The same "
  "sweep was applied to the 422 external photographs with the five-fold ensemble, and, with factors 0.7, "
  "1.0, 1.3 and 1.6, to 750 forehead and cheek crops (three per face) cut from the 250 external photographs in "
  "which an OpenCV Haar-cascade detector found a face; this is the input format of our prototype application. "
  "Mean luminance (Y channel, 0–255) was computed per class.")

H("Mixed-source training", 2)
P("To test whether training data from more than one source improves generalisation, we pooled our dataset "
  "with all splits of the external Roboflow dataset. Because the external data contain no Sensitive class, "
  "keeping Sensitive would make that class equivalent to 'image from our dataset', a new source shortcut; this "
  "experiment therefore uses the four shared classes (Combination, Dry, Normal and Oily; 907 internal images). "
  "The external training split contains three augmented copies of each photograph, so one copy per source "
  "photograph was kept (1,430 external images). Duplicate groups were recomputed with the perceptual hash over "
  "the pooled images (no group spanned both sources). Stratified group 5-fold cross-validation was stratified "
  "by source × class, with an inner validation split as before. Four training compositions were compared, each "
  "evaluated on all test-fold images of both sources: internal data only, external data only, a mix of "
  "internal and external images in a 20:80 ratio (internal images subsampled per class to 25% of the number of "
  "external training images), and the same mix with **lighting augmentation**. Lighting augmentation added "
  "random brightness, contrast and saturation changes (ColorJitter 0.4/0.4/0.3, hue 0.02, p = 0.8) and random "
  "gamma correction (0.7–1.5, p = 0.5) to the training images only, a common photometric augmentation for "
  "skin images (Perez et al., 2018). Training settings were identical to Table 3, and these runs used the same "
  "Kaggle GPU environment as the main experiments. Each trained model was also evaluated with brightness factors 0.7, 1.0, 1.3 and "
  "1.6 to measure how the Oily share changes with lighting.")

H("Assessment metrics and statistical analysis", 2)
P("For each test fold we computed accuracy, per-class precision, recall and F1-score, their unweighted "
  "(macro) averages, and the confusion matrix:")
EQ("Precision_i = TP_i / (TP_i + FP_i),   Recall_i = TP_i / (TP_i + FN_i)", 3)
EQ("Macro-F1 = (1/K) Σᵢ 2 · Precision_i · Recall_i / (Precision_i + Recall_i),   K = 5", 4)
P("Macro-averaged metrics weight the small Dry class equally with the larger classes, which accuracy does "
  "not; we therefore treat macro-F1 as the primary metric. Results are reported as mean ± sample standard "
  "deviation over the five folds, together with confusion matrices pooled over all test folds (1,158 "
  "predictions per configuration) and per-class metrics. Paired comparisons with the main model used the "
  "exact McNemar test (McNemar, 1947) on pooled predictions, where b and c are the numbers of images "
  "classified correctly by only one of the two models and the two-sided p-value comes from a binomial test "
  "of min(b, c) with n = b + c and p = 0.5. The three p-values were adjusted for multiple comparisons with "
  "the Holm procedure. We also report parameter count and mean inference time per image (batch size 1, after warm-up).")

H("Computing infrastructure", 2)
P("Experiments ran on Kaggle Notebooks (Linux 6.18, glibc 2.39) on a single NVIDIA Tesla T4 GPU (16 GB) "
  "with Python 3.13.16, PyTorch 2.11.0, torchvision 0.26.0, timm 1.0.30, scikit-learn 1.6.1, NumPy 2.1.3 and "
  "CUDA 13.0. The code was developed and unit-tested (66 tests) on Windows 11 with Python 3.14, PyTorch 2.15 "
  "(CPU) and timm 1.0.31. One full experiment comprised 21 training runs and took about 45 minutes "
  "(84–139 s per run); the mixed-source experiment (20 training runs) also ran on a Kaggle T4 GPU. The "
  "explainability analysis, the external test and the lighting-bias test used the saved DeiSkin checkpoints and "
  "ran on the CPU of the development machine.")

H("Code and data availability", 2)
P("The code (data audit, fold construction, models, training, evaluation and the notebook used for all "
  "experiments), the fold assignments (folds.csv, folds_mix.csv) and all per-run outputs are available on "
  "GitHub (https://github.com/OsvaldoUrian/DeiSkin) and archived on Zenodo (Kurniawan et al., 2026; "
  "DOI: 10.5281/zenodo.24940154). The original images are available from Figshare (Solanga Arachchi, 2025) and Roboflow "
  "Universe (Skin types2, CC BY 4.0) and are not redistributed.")

# =====================================================================
# RESULTS
# =====================================================================
H("Results")
H("Dataset audit and metadata shortcut", 2)
P("The file-property rule predicted the Normal class for all 266 Normal images and for none of the 892 "
  "other images (precision 1.00, recall 1.00, accuracy 100%). In this dataset the Normal label is therefore "
  "fully determined by resolution and compression, before any model is trained.")
H("Cross-validated performance", 2)
P("DeiT-Tiny with the linear patch embedding reached a mean accuracy of 98.88% ± 0.39% and a macro-F1 of "
  "0.989 ± 0.004 over the five test folds (per-fold macro-F1 0.983–0.992; Table 4). MobileNetV2 was less "
  "accurate (96.29% ± 0.85%; macro-F1 0.965 ± 0.009). Pooled over all folds, DeiT-Tiny misclassified 13 of "
  "the 1,158 images and MobileNetV2 43 (Fig. 3). Trained once on the original split, DeiT-Tiny reached 96.20% accuracy "
  "and a macro-F1 of 0.971 on the 79 original test images (three errors), below the "
  "cross-validated range of 98.28%–99.16%. The selected checkpoints came from epoch 34.2 on average for DeiT-Tiny (range 21–40) "
  "and 22.6 for MobileNetV2 (range 15–30); in three of the 20 cross-validation runs (DeiT models only) the "
  "lowest validation loss occurred in the last allowed epoch (learning curves in Fig. 4). Inference took 5.3 ms per image for DeiT-Tiny "
  "and 6.1 ms for MobileNetV2 on the T4 GPU at batch size 1, despite MobileNetV2 having fewer parameters. "
  "Figure 5 compares the macro-F1 of the four configurations.")
TABLE("**Table 4. Five-fold cross-validation results** (mean ± SD over folds; original split: single run).",
      ["Configuration", "Accuracy (%)", "Macro precision", "Macro recall", "Macro-F1", "Parameters",
       "Inference (ms/image)"],
      [["deit_linear", "98.88 ± 0.39", "0.990 ± 0.004", "0.989 ± 0.005", "0.989 ± 0.004", "5,550,149", "5.26"],
       ["deit_conv", "98.88 ± 0.39", "0.990 ± 0.004", "0.989 ± 0.005", "0.989 ± 0.004", "5,550,149", "5.52"],
       ["cnn_mobilenetv2", "96.29 ± 0.85", "0.966 ± 0.007", "0.964 ± 0.011", "0.965 ± 0.009", "2,391,045", "6.06"],
       ["deit_linear_harmonized", "99.40 ± 0.38", "0.995 ± 0.003", "0.993 ± 0.005", "0.994 ± 0.004", "5,550,149",
        "5.42"],
       ["deit_linear, original split", "96.20", "0.972", "0.970", "0.971", "5,550,149", "—"]],
      note="Inference time: mean over 50 test images, batch size 1, after 10 warm-up passes, Tesla T4.")
H("Per-class performance and the effect of harmonisation", 2)
P("For DeiT-Tiny, per-class F1 ranged from 0.976 (Sensitive) to 0.998 (Normal) (Table 5). Eight of its 13 "
  "pooled errors were confusions between Combination and Sensitive skin (six Sensitive images predicted as "
  "Combination and two the other way round); the others were three Oily images predicted as Sensitive, one Dry "
  "image predicted as Oily and one Normal image predicted as Sensitive (Fig. 3). MobileNetV2 showed the same "
  "pattern more strongly, with 25 of its 43 errors between Combination and Sensitive.")
P("Training and testing on harmonised images did not reduce performance: accuracy was 99.40% ± 0.38% and "
  "macro-F1 0.994 ± 0.004. Normal images were recognised equally well with and without harmonisation (265 of "
  "266 correct in both cases; F1 0.998). The small overall gain came mainly from fewer Combination–Sensitive "
  "confusions (one instead of eight) and was not statistically significant (Table 6).")
TABLE("**Table 5. Per-class F1-score** (mean ± SD over folds).",
      ["Configuration", "Combination", "Dry", "Normal", "Oily", "Sensitive"],
      [["deit_linear", "0.985 ± 0.008", "0.996 ± 0.008", "0.998 ± 0.004", "0.992 ± 0.009", "0.976 ± 0.005"],
       ["deit_conv", "0.985 ± 0.008", "0.996 ± 0.008", "0.998 ± 0.004", "0.992 ± 0.009", "0.976 ± 0.005"],
       ["cnn_mobilenetv2", "0.951 ± 0.007", "0.978 ± 0.024", "0.980 ± 0.012", "0.984 ± 0.015", "0.931 ± 0.014"],
       ["deit_linear_harmonized", "0.998 ± 0.004", "0.992 ± 0.012", "0.998 ± 0.004", "0.988 ± 0.008",
        "0.992 ± 0.008"]])
H("Pairwise comparisons", 2)
P("The linear and convolutional patch embeddings produced identical class predictions for all 1,158 test "
  "images (b = c = 0) and identical per-fold metrics. Their predicted probabilities differed by at most 0.15, "
  "because in one fold small numerical differences led checkpoint selection to a different epoch (34 versus "
  "40). DeiT-Tiny was significantly more accurate than MobileNetV2 (b = 38, c = 8, Holm-adjusted p < 0.001), "
  "whereas the difference between original and harmonised images was not significant (b = 2, c = 8, "
  "Holm-adjusted p = 0.22).")
TABLE("**Table 6. Exact McNemar tests against deit_linear** (predictions pooled over the five test folds).",
      ["Comparison", "b (only deit_linear correct)", "c (only other correct)", "p-value", "Holm-adjusted p"],
      [["deit_linear vs deit_conv", "0", "0", "1.000", "1.000"],
       ["deit_linear vs cnn_mobilenetv2", "38", "8", "9.2 × 10⁻⁶", "2.8 × 10⁻⁵"],
       ["deit_linear vs deit_linear_harmonized", "2", "8", "0.109", "0.219"]])

H("Explainability", 2)
P("Grad-CAM maps of correctly classified Combination and Sensitive images concentrated on inflamed lesions, "
  "whereas maps of Dry and Normal images were spread across the texture and often reached the image edges "
  "(Fig. 6). Averaged over all test images, the Grad-CAM border share was 0.49, the value expected for "
  "uniformly spread relevance, but it differed by class: 0.37 for Combination and 0.42 for Oily against 0.61 "
  "for Normal and 0.62 for Dry (Table 7). Attention-rollout maps showed high relevance in the image corners for "
  "every class (border share 0.54), a pattern known from high-norm artifact tokens in vision transformers "
  "(Darcet et al., 2024).")
P("The deletion test separated the two methods (Table 7). Occluding the 20% of patches ranked most relevant by "
  "Grad-CAM lowered accuracy from 98.88% to 94.65%, and occluding 50% lowered it to 84.37%, whereas occluding "
  "the same numbers of random patches gave 98.79% and 97.93%. Occluding the top attention-rollout patches had "
  "almost no more effect than random occlusion (98.53% and 96.89%). Grad-CAM therefore identifies regions the "
  "model actually uses, while attention rollout does not.")
TABLE("**Table 7. Explainability summary** (DeiSkin, all 1,158 test predictions).",
      ["Measure", "Attention rollout", "Grad-CAM", "Random / uniform"],
      [["Border share, all classes", "0.542", "0.490", "0.490"],
       ["Border share, Combination / Dry / Normal / Oily / Sensitive", "0.53 / 0.54 / 0.55 / 0.55 / 0.54",
        "0.37 / 0.62 / 0.61 / 0.42 / 0.48", "0.49"],
       ["Accuracy after occluding top 20% of patches", "98.53%", "94.65%", "98.79%"],
       ["Accuracy after occluding top 50% of patches", "96.89%", "84.37%", "97.93%"]],
      note="Accuracy without occlusion: 98.88%. Border share: fraction of relevance in the outer two-patch band "
           "(49.0% of the image area). Occluded patches were set to the ImageNet mean.")

H("External test", 2)
P("None of the 422 external images overlapped with our dataset. Applied to the full facial photographs, the "
  "five fold models reached a mean accuracy of 13.32% ± 3.08% and a macro-F1 of 0.149 ± 0.024 (Table 8), below "
  "the 25% expected from random guessing among four classes and the 34.1% obtained by always predicting the "
  "most frequent class (Oily). On average 49.2% of the images were predicted as Sensitive, a class absent from "
  "the external data, and the ensemble recognised none of the 97 Dry images (Fig. 7). Central crops, which "
  "remove most of the background, gave even lower accuracy (7.63% ± 2.72%), with 66.4% of the predictions "
  "being Sensitive.")
TABLE("**Table 8. External test on 422 facial photographs** (Roboflow *Skin types2*, four classes).",
      ["Input", "Accuracy (mean ± SD over 5 fold models)", "Macro-F1", "Ensemble accuracy",
       "Predicted Sensitive"],
      [["Full image", "13.32% ± 3.08%", "0.149 ± 0.024", "13.27%", "49.2%"],
       ["Central 50% crop", "7.63% ± 2.72%", "0.094 ± 0.025", "7.35%", "66.4%"]],
      note="Ensemble recall per class (full image): Combination 0.22, Dry 0.00, Normal 0.21, Oily 0.13. "
           "Chance accuracy for four classes: 25%; majority-class accuracy: 34.1%.")

H("Lighting bias", 2)
P("Oily and Dry images were markedly brighter than Combination and Sensitive images (mean luminance 169 and "
  "171 versus 136 and 133; Table 9). Brightening did not, however, turn other classes into Oily: on the "
  "internal test folds, at most 4% of brightened Combination, Dry, Normal or Sensitive images were predicted as "
  "Oily even at factor 1.8 (Fig. 8A). Instead, changing the exposure removed the Oily label from Oily images, "
  "whose recall fell from 98.8% to 64.2% at factor 1.5 and 53.3% at 1.8, and very bright Dry images were "
  "misclassified (recall 42.4% at 1.8); overall internal accuracy fell from 98.9% to 80.2% (Fig. 8B). On the "
  "external full-face photographs the Oily share stayed between 3% and 8% at every factor. On forehead and "
  "cheek crops of the same faces, by contrast, 89.2% of crops were predicted as Oily at the original exposure, "
  "almost independently of the true class (88–95%), and the share decreased when the crops were darkened or "
  "brightened (71.3% at 0.7, 60.5% at 1.6; Fig. 8C).")
TABLE("**Table 9. Lighting-bias test.** Mean luminance per class and share of images predicted as Oily at "
      "different brightness factors.",
      ["Class", "Mean luminance (0–255)", "Predicted Oily, ×0.7", "×1.0", "×1.3", "×1.5", "×1.8"],
      [["Combination", "136.3 ± 20.4", "0.0%", "0.0%", "0.0%", "0.0%", "0.4%"],
       ["Dry", "170.6 ± 13.3", "0.8%", "0.8%", "0.8%", "0.8%", "3.8%"],
       ["Normal", "160.9 ± 26.5", "0.0%", "0.0%", "0.4%", "0.0%", "0.0%"],
       ["Oily", "169.0 ± 21.9", "94.2%", "98.8%", "82.1%", "64.2%", "53.3%"],
       ["Sensitive", "133.2 ± 17.4", "0.0%", "0.0%", "0.4%", "0.4%", "0.0%"],
       ["Internal accuracy", "", "97.5%", "98.9%", "94.5%", "89.2%", "80.2%"],
       ["External full faces, predicted Oily", "", "5.0%", "7.8%", "7.1%", "5.2%", "3.8%"],
       ["External face crops, predicted Oily", "", "71.3%", "89.2%", "74.4%", "60.5% (×1.6)", "—"]],
      note="Luminance: mean ± SD of the Y channel over the 1,158 internal images. Brightness factor: Pillow "
           "ImageEnhance.Brightness (1.0 = original). Internal rows: each image predicted by the fold model for "
           "which it was a test image. External rows: five-fold ensemble; face crops: 750 forehead and cheek "
           "crops from 250 photographs, factors 0.7, 1.0, 1.3 and 1.6.")

H("Mixed-source training", 2)
P("Training on one source did not transfer to the other in either direction (Table 10; Fig. 9A). The "
  "Figshare-only model was almost perfect on internal test images (99.89% ± 0.25%) but reached 25.66% ± 2.73% "
  "on external images, below the majority-class baseline of 33.6%; the Roboflow-only model reached 34.54% ± "
  "3.04% on external images (macro-F1 0.257), no better than always predicting Oily, and 27.00% ± 7.40% on "
  "internal images. The 20:80 mix kept high internal accuracy (95.27% ± 3.35%) and raised external accuracy "
  "to 34.33% ± 2.27% (macro-F1 0.268), but only to the level of the majority baseline. Lighting augmentation "
  "gave similar values (96.58% ± 1.68% internal, 34.61% ± 2.75% external, macro-F1 0.279) and made internal "
  "accuracy more stable under brightening (90.5% at factor 1.6, versus 89.3% without augmentation and 84.3% "
  "for the Figshare-only model). On external images, models trained with Roboflow data over-predicted Oily "
  "(47–55% of predictions at the original exposure versus a true share of 33.6%), and for both mixed models "
  "this share rose with brightness, from 44% at factor 0.7 to 53–54% at factor 1.6 (Fig. 9B).")
TABLE("**Table 10. Mixed-source training** (four classes; mean ± SD over five folds).",
      ["Training data", "Training images per fold (internal / external)", "Internal test accuracy",
       "Internal macro-F1", "External test accuracy", "External macro-F1", "Predicted Oily, external ×1.0"],
      [["Figshare only", "≈656 / 0", "99.89% ± 0.25%", "0.999 ± 0.003", "25.66% ± 2.73%", "0.213 ± 0.022",
        "25.4%"],
       ["Roboflow only", "0 / ≈1,029", "27.00% ± 7.40%", "0.220 ± 0.035", "34.54% ± 3.04%", "0.257 ± 0.030",
        "55.3%"],
       ["Mix 20:80", "≈257 / ≈1,029", "95.27% ± 3.35%", "0.945 ± 0.044", "34.33% ± 2.27%", "0.268 ± 0.042",
        "49.0%"],
       ["Mix 20:80 + lighting augmentation", "≈257 / ≈1,029", "96.58% ± 1.68%", "0.965 ± 0.015",
        "34.61% ± 2.75%", "0.279 ± 0.036", "47.0%"]],
      note="Internal: Figshare (907 images); external: Roboflow Skin types2, one image per source photograph "
           "(1,430 images). Every model was tested on the test folds of both sources. Majority-class accuracy: "
           "29.7% (internal) and 33.6% (external); true Oily share of the external images: 33.6%.")

# =====================================================================
# DISCUSSION
# =====================================================================
H("Discussion")
P("Under a protocol that keeps duplicate images out of the test folds and never uses test data for model "
  "selection, DeiSkin classified the five skin types in the curated dataset with a macro-F1 of 0.989 and was "
  "significantly more accurate than MobileNetV2 under identical folds and settings. The advantage is consistent "
  "with comparisons on dermoscopic images, where vision transformers generally outperformed CNNs (Aruk, "
  "Pacal & Toprak, 2026), and with the data efficiency of DeiT on small medical datasets (Sevinc, Ucan & Kaya, "
  "2025). Earlier skin-type studies reported 89.70% accuracy on three classes (Saiwaeo et al., 2023) and "
  "90.12% on four (Muttaqin & Widodo, 2025), but on different data and with single splits, so these figures "
  "cannot be compared directly with ours. Our own original-split result (96.20% on 79 images, five of them "
  "Dry) lay below the cross-validated range, which shows how much a single small split can vary.")
P("Replacing the convolutional patch embedding with an explicit linear projection made no measurable "
  "difference: both versions made the same prediction for every image, as expected because a "
  "stride-equals-kernel convolution is a per-patch linear map. The linear embedding yields a network without "
  "convolutional layers at no cost in accuracy, but it is not a source of accuracy gains.")
P("The external test changes how these internal results should be read. On facial photographs from another "
  "source, accuracy collapsed to 13%, below chance, and the model assigned half of the images to a class that "
  "does not exist in that dataset. Leakage control and cross-validation removed the optimism caused by "
  "duplicates, yet they cannot reveal cues that are shared by all images of a class within one dataset. In "
  "our data each class comes largely from its own sources: Combination and Sensitive images are mainly "
  "close-ups of inflamed, acne-prone skin from a dermatology library, Dry images are close-ups of scaling skin, "
  "and Normal images appear to show body skin. A model can separate such classes almost perfectly by learning "
  "what each source looks like. On facial photographs with visible redness or blemishes it then answers "
  "Sensitive, and it never encounters the close-up scaling texture it associates with Dry. The even lower "
  "accuracy on central crops is consistent with this: zooming in makes faces look more like the inflamed "
  "close-ups of the training data, not more like their true class. This is the same failure mode reported for "
  "dermatology classifiers that rely on dataset-specific cues (Geirhos et al., 2020; Nauta et al., 2021; "
  "Bissoto et al., 2023), and it mirrors the inflation documented for leakage and duplicates (Cassidy et al., "
  "2022; Kesimal & Özcan, 2026), except that here the cause is the composition of the dataset rather than its "
  "split.")
P("The explainability results support this interpretation and show why faithfulness must be checked. The "
  "file-level shortcut was not used, since harmonising resolution and compression did not lower accuracy. "
  "Grad-CAM, which passed the deletion test, located inflamed lesions for Combination and Sensitive, a "
  "clinically plausible cue but one that also matches the image source, and spread relevance over the whole "
  "texture, including image edges, for Dry and Normal. Attention rollout, a popular explanation for "
  "transformers, failed the deletion test and mostly highlighted corner tokens (Darcet et al., 2024); "
  "conclusions drawn from it alone would have been misleading.")
P("For practical use, DeiSkin needs 5.55 million parameters and about 5 ms per image on a T4 GPU, so a mobile "
  "or web application is technically feasible. The external test shows, however, that the model trained on "
  "this dataset should not be deployed. A usable product requires training data in which every class is "
  "represented by standardised facial photographs from the same devices and settings, labelled with "
  "instrument measurements such as sebum and hydration readings (Oliveira et al., 2023; Ran et al., 2024), "
  "and must be tested on data from independent sites before release.")
P("The lighting-bias test qualifies the common intuition that a brighter photograph is read as oily skin. "
  "DeiSkin did not label brightened images of other classes as Oily; rather, any departure from the exposure "
  "of the training images reduced its confidence in Oily, and forehead and cheek crops of real faces were "
  "called Oily regardless of their label and most often at their original exposure. The Oily class of the "
  "training data thus appears to stand for 'ordinary facial skin photographed under typical conditions', "
  "whereas the other classes stand for library close-ups of lesions, scaling skin or body skin: another "
  "instance of source rather than skin-type learning. A model trained on such data will call most real "
  "faces oily, which matches the behaviour observed in our application.")
P("Lighting is nevertheless a second source of bias, because oiliness is judged visually from shine. "
  "Augmentation can make a model less sensitive to global brightness and colour changes, and colour-constancy "
  "pre-processing such as Shades of Gray (Finlayson & Trezzi, 2004) has improved dermoscopy classification "
  "across acquisition conditions (Barata, Celebi & Marques, 2015), but neither can recover information that "
  "the photograph does not contain, such as specular highlights that are saturated or absent. A dataset for "
  "skin typing should therefore be acquired under a fixed protocol: clinical facial photography standardises "
  "camera position, distance, background and diffuse, shadow-free lighting so that images remain comparable "
  "(Meneghini & Biondi, 2012); consumer-selfie benchmarks prescribe a neutral frontal expression because "
  "smiling changes the appearance of skin features (Hartmann et al., 2026); and instrumental sebum "
  "measurements, which should provide the labels, are standardised for room climate, acclimatisation and time "
  "since cleansing (Piérard et al., 2000). Face detection followed by automatic cropping of the forehead and "
  "cheeks, as used in real-time facial applications (Ghani, Rusli & Iswari, 2019; Shabrina et al., 2021), "
  "would then give inputs comparable to skin close-ups.")
P("Mixing the two sources, as is often recommended to broaden what a model learns, did not solve the problem. "
  "Adding 80% external images let one model serve both test sources only in the sense that it recognised the "
  "internal images; on the external photographs it was no better than the majority class, exactly like a "
  "model trained on external images alone. The external labels therefore could not be learned from the "
  "photographs at this resolution, either because skin type is barely visible in whole-face images or because "
  "the publisher labels are noisy. In this setting the brightness bias that we did not find for DeiSkin did "
  "appear: models trained on the external faces predicted Oily more often as images became brighter, and "
  "lighting augmentation did not remove this tendency, although it made internal accuracy more robust. "
  "Combining data sources cannot replace labels that are visible in the images; consistent acquisition and "
  "instrument-based labels remain the prerequisite.")
H("Limitations", 2)
BUL([
    "The training images are skin patches from heterogeneous web sources, not standardised facial photographs; "
    "classes differ in source, anatomical site and watermarks, and the external test indicates that the model "
    "relies on such differences.",
    "Labels in both datasets come from their publishers and were not verified by dermatologists or instrument "
    "measurements, and no subject identifiers are available, so images of the same person could appear in "
    "different folds if they are not near-duplicates.",
    "The external dataset lacks a Sensitive class and contains whole faces rather than close-ups, so it tests "
    "both a change of source and a change of image type; we could not separate the two effects.",
    "The Dry class is the smallest (132 images, 80 unique groups), which limits the precision of its "
    "estimates.",
    "The lighting tests used a global brightness factor, which does not reproduce specular highlights, "
    "shadows or colour casts; the mixed-source experiment used one mixing ratio (20:80) and excluded the "
    "Sensitive class.",
    "Hyperparameters were not tuned per model; MobileNetV2 may benefit from a higher learning rate, and during "
    "stage 1 its batch-normalisation statistics continued to update. In three of 20 cross-validation runs the "
    "best checkpoint came from the last allowed epoch.",
    "Explanation maps were computed at the 14 × 14 patch resolution; the deletion test used one occlusion value "
    "(the ImageNet mean). Each configuration was trained once per fold with a fixed seed; GPU training is "
    "seeded but not bit-exactly reproducible.",
])

# =====================================================================
# CONCLUSIONS
# =====================================================================
H("Conclusions")
P("We chose DeiT-Tiny for DeiSkin because it combines global self-attention with a small parameter budget and "
  "was designed to train well on limited data. On a public five-class skin-type dataset, evaluated with "
  "duplicate-aware stratified group cross-validation, DeiSkin reached a macro-F1 of 0.989 and outperformed "
  "MobileNetV2, a purely linear patch embedding behaved identically to the original, and the model did not use "
  "the file-level shortcut present in the data. Faithful Grad-CAM explanations and an external test on "
  "independent facial photographs, however, showed that this accuracy reflects the composition of the "
  "dataset: performance fell to 13%, and mixing in external training images did not lift external accuracy "
  "above the majority class. Leakage-free cross-validation is necessary but not sufficient; skin-type "
  "classifiers should be reported together with faithful explanations and external tests. Future work should "
  "collect standardised facial photographs with instrument-based labels from several sources, retrain DeiSkin "
  "on them, and repeat the external evaluation.")

H("Acknowledgements")
P("We thank the Department of Informatics, Faculty of Engineering and Informatics, Universitas Multimedia "
  "Nusantara, for supporting this work as part of the Deep Learning course. We thank Sanjana Solanga Arachchi "
  "for publishing the Skin Type Identification dataset on Figshare and the contributors of the Skin types2 "
  "dataset (Roboflow Universe, CC BY 4.0) for making their images available. GPU time was provided free of "
  "charge by Kaggle.")

# =====================================================================
# REFERENCES (PeerJ style; standardised at production)
# =====================================================================
H("References")


def authors(lst):
    out = []
    for fam, given in lst:
        initials = "".join(part[0] for part in given.replace("-", " ").split() if part)
        out.append(f"{fam} {initials}".strip())
    return ", ".join(out)


def ref_doi(doi, kind="journal", proceedings=None):
    m = REFS[doi]
    a, y, title = authors(m["authors"]), m["year"], m["title"].rstrip(".")
    if kind == "journal":
        vol = f" {m['volume']}" if m["volume"] else ""
        pages = f":{m['pages']}" if m["pages"] else ""
        return f"{a}. {y}. {title}. *{m['journal']}*{vol}{pages} DOI: {doi}."
    return f"{a}. {y}. {title}. In: *{proceedings}*, {m['pages']}. DOI: {doi}."


entries = [
    ref_doi("10.1016/j.compbiolchem.2025.108713"),
    ref_doi("10.18653/v1/2020.acl-main.385", "proc", "Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics"),
    "Darcet T, Oquab M, Mairal J, Bojanowski P. 2024. Vision transformers need registers. In: *International "
    "Conference on Learning Representations (ICLR)*.",
    ref_doi("10.1109/TNNLS.2016.2599820"),
    ref_doi("10.1109/ICCV.2017.74", "proc", "Proceedings of the IEEE International Conference on Computer Vision (ICCV)"),
    "theaskin. 2024. Skin types2 dataset (version 1) [dataset]. Roboflow Universe, CC BY 4.0. Available at "
    "https://universe.roboflow.com/theaskin/skin-types2 (accessed 1 December 2026).",
    ref_doi("10.1016/j.det.2008.03.007"),
    ref_doi("10.1007/978-3-031-25069-9_10", "proc",
            "Computer Vision – ECCV 2022 Workshops, Lecture Notes in Computer Science"),
    ref_doi("10.1016/j.media.2021.102305"),
    "Dosovitskiy A, Beyer L, Kolesnikov A, Weissenborn D, Zhai X, Unterthiner T, Dehghani M, Minderer M, "
    "Heigold G, Gelly S, Uszkoreit J, Houlsby N. 2021. An image is worth 16x16 words: transformers for image "
    "recognition at scale. In: *International Conference on Learning Representations (ICLR)*.",
    "Solanga Arachchi S. 2025. Skin Type Identification [dataset]. *figshare* DOI: "
    "10.6084/m9.figshare.29634428.v1 (accessed 1 December 2026).",
    "Geirhos R, Jacobsen J-H, Michaelis C, Zemel R, Brendel W, Bethge M, Wichmann FA. 2020. Shortcut learning "
    "in deep neural networks. *Nature Machine Intelligence* 2:665–673 DOI: 10.1038/s42256-020-00257-z.",
    ref_doi("10.1038/s41598-025-18570-1"),
    ref_doi("10.52202/079017-3602", "proc", "Advances in Neural Information Processing Systems 37"),
    ref_doi("10.3390/app162311866"),
    ref_doi("10.3389/fdgth.2026.1812761"),
    "Kurniawan OU, Lie NA, Dery AAS, Chandra RS, Timothy F. 2026. DeiSkin: leakage-controlled skin type "
    "classification with DeiT-Tiny (code and results), version 1.0.0. *Zenodo* DOI: 10.5281/zenodo.24940154.",
    "Loshchilov I, Hutter F. 2019. Decoupled weight decay regularization. In: *International Conference on "
    "Learning Representations (ICLR)*.",
    ref_doi("10.1007/BF02295996"),
    "Müller R, Kornblith S, Hinton GE. 2019. When does label smoothing help? In: *Advances in Neural "
    "Information Processing Systems 32*, 4694–4703.",
    ref_doi("10.54082/jiki.264"),
    ref_doi("10.3390/diagnostics12010040"),
    ref_doi("10.3390/bioengineering12030275"),
    ref_doi("10.3390/cosmetics10010014"),
    ref_doi("10.3390/app13020970"),
    "Ramos P, Ramos R, Garcia N. 2025. Data leakage in visual datasets. In: *Proceedings of the IEEE/CVF "
    "International Conference on Computer Vision (ICCV) Workshops*. Available at https://openaccess.thecvf.com/"
    "content/ICCV2025W/Findings/papers/Ramos_Data_Leakage_in_Visual_Datasets_ICCVW_2025_paper.pdf.",
    ref_doi("10.3390/electronics14010049"),
    ref_doi("10.1016/j.heliyon.2023.e21176"),
    "Sandler M, Howard A, Zhu M, Zhmoginov A, Chen L-C. 2018. MobileNetV2: inverted residuals and linear "
    "bottlenecks. In: *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, "
    "4510–4520 DOI: 10.1109/CVPR.2018.00474.",
    ref_doi("10.3390/diagnostics15070929"),
    ref_doi("10.1038/s41597-022-01618-6"),
    "Touvron H, Cord M, Douze M, Massa F, Sablayrolles A, Jégou H. 2021. Training data-efficient image "
    "transformers & distillation through attention. In: *Proceedings of the 38th International Conference on "
    "Machine Learning, PMLR 139*, 10347–10357.",
    "Wightman R. 2019. PyTorch Image Models. Available at https://github.com/huggingface/pytorch-image-models "
    "(accessed 1 December 2026).",
    ref_doi("10.1038/s41598-026-61107-3"),
    # Universitas Multimedia Nusantara (UMN) authors
    "Jonathan J, Widjaja M, Suryadibrata A. 2024. Comparison of fine-tuned CNN architectures for COVID-19 "
    "infection diagnosis. *Ultimatics: Jurnal Teknik Informatika* 16:63–68 DOI: 10.31937/ti.v16i1.3652.",
    "Shabrina NH, Omar J, Bhakti AN, Patria A. 2021. Emotion recognition using convolutional neural network in "
    "virtual meeting environment. *Ultima Computing: Jurnal Sistem Komputer* 13:30–38 DOI: "
    "10.31937/sk.v13i1.2108.",
    "Aditiya Y, Overbeek MV, Pomalingo S. 2025. Using convolutional neural network and saliency maps for Cirebon "
    "batik recognition. *Ultimatics: Jurnal Teknik Informatika* 17:28–33 DOI: 10.31937/ti.v17i1.4026.",
    "Sirapanji S, Hansun S. 2014. Rancang bangun aplikasi sistem pakar untuk menangani masalah kecantikan pada "
    "wajah menggunakan metode decision tree [Design of an expert system application for facial beauty problems "
    "using the decision tree method]. *Ultimatics: Jurnal Teknik Informatika* 6:9–14 DOI: "
    "10.31937/ti.v6i1.326.",
    "Ghani MA, Rusli A, Iswari NMS. 2019. Rancang bangun aplikasi face tracking dan filter berdasarkan raut "
    "wajah menggunakan algoritma Fisher-Yates berbasis iOS [Design of an iOS face-tracking and filter "
    "application based on facial features using the Fisher-Yates algorithm]. *Ultima Computing: Jurnal Sistem "
    "Komputer* 11:1–8 DOI: 10.31937/sk.v11i1.1046.",
    # Lighting, colour constancy and acquisition
    "Finlayson GD, Trezzi E. 2004. Shades of gray and colour constancy. In: *Proceedings of the 12th Color and "
    "Imaging Conference*, 37–41 DOI: 10.2352/CIC.2004.12.1.art00008.",
    "Barata C, Celebi ME, Marques JS. 2015. Improving dermoscopy image classification using color constancy. "
    "*IEEE Journal of Biomedical and Health Informatics* 19:1146–1152 DOI: 10.1109/JBHI.2014.2336473.",
    "Perez F, Vasconcelos C, Avila S, Valle E. 2018. Data augmentation for skin lesion analysis. In: *OR 2.0 "
    "Context-Aware Operating Theaters, Computer Assisted Robotic Endoscopy, Clinical Image-Based Procedures, and "
    "Skin Image Analysis, Lecture Notes in Computer Science 11041*, 303–311 DOI: 10.1007/978-3-030-01201-4_33.",
    "Hartmann D, Müller D, Auer F, Lehner GM, Gockeln L, Rottenkolber A, Duttler G, Welzel J, Kramer F. 2026. "
    "Do not smile when acquiring consumer selfies for multi-attribute skin profiling and baseline deep learning "
    "evaluation. *Scientific Reports* 16:24546 DOI: 10.1038/s41598-026-65514-4.",
    "Meneghini F, Biondi P. 2012. Lighting techniques for clinical facial photography. In: *Clinical Facial "
    "Analysis*. Berlin, Heidelberg: Springer, 9–15 DOI: 10.1007/978-3-642-27228-8_2.",
    "Piérard GE, Piérard-Franchimont C, Marks R, Paye M, Rogiers V. 2000. EEMCO guidance for the in vivo "
    "assessment of skin greasiness. *Skin Pharmacology and Applied Skin Physiology* 13:372–389 DOI: "
    "10.1159/000029945.",
    ref_doi("10.1038/s41598-025-29562-6"),
    ref_doi("10.3390/bioengineering12040421"),
]
for e in sorted(entries, key=lambda s: s.lower()):
    p = _runs(doc.add_paragraph(), e)
    p.paragraph_format.left_indent = Inches(0.5)
    p.paragraph_format.first_line_indent = Inches(-0.5)

# =====================================================================
# FIGURE LEGENDS (figures are uploaded as separate files for a Word submission)
# =====================================================================
H("Figure legends")
P("Each figure is shown above its legend; for submission the figures are uploaded as separate files named "
  "'Figure N.png' (300 dpi)." if CLASS_VERSION else
  "Figures are uploaded as separate files named 'Figure N.png' (300 dpi); each legend below is "
  "self-contained.")
for i, fig in enumerate(FIGURE_LEGENDS, 1):
    img = os.path.join(ROOT, "paper", "figures", f"Figure {i}.png")
    if CLASS_VERSION and os.path.exists(img):  # versi baca untuk kelas: gambar ditampilkan di atas legend
        doc.add_picture(img, width=Inches(6.5))
        doc.paragraphs[-1].paragraph_format.keep_with_next = True
    P(fig)

os.makedirs(os.path.dirname(OUT), exist_ok=True)
doc.save(OUT)
print("wrote", OUT)

# =====================================================================
# PeerJ submission package: manuscript + one file per table + one file per figure
# =====================================================================
if not CLASS_VERSION:
    import shutil
    SUB = os.path.join(ROOT, "paper", "submission_peerj")
    os.makedirs(SUB, exist_ok=True)
    shutil.copy(OUT, os.path.join(SUB, "Manuscript.docx"))
    for i, (caption, header, rows, note) in enumerate(TABLES, 1):
        td = Document()
        s = td.sections[0]
        s.page_width, s.page_height = Inches(8.5), Inches(11)
        for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
            setattr(s, side, Inches(1))
        st = td.styles["Normal"]
        st.font.name, st.font.size = "Times New Roman", Pt(12)
        st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
        write_table(td, caption, header, rows, note)
        td.save(os.path.join(SUB, f"Table {i}.docx"))
    figdir = os.path.join(ROOT, "paper", "figures")
    for f in sorted(os.listdir(figdir)):
        if f.startswith("Figure ") and f.endswith(".png"):
            shutil.copy(os.path.join(figdir, f), os.path.join(SUB, f))
    print("wrote", SUB, f"({len(TABLES)} tables)")
