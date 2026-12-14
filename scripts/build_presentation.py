"""PPT presentasi akhir DeiSkin (Deep Learning, UMN).

python scripts/build_presentation.py  ->  paper/presentasi/DeiSkin_Presentasi_Akhir.pptx
"""
import os

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
FIG = os.path.join(ROOT, "paper", "figures")
OUT = os.path.join(ROOT, "paper", "presentasi", "DeiSkin_Presentasi_Akhir.pptx")

HEAD, BODY = "Cambria", "Calibri"
DARK, TEAL, TERRA = RGBColor(0x0E, 0x3B, 0x36), RGBColor(0x0F, 0x66, 0x58), RGBColor(0x8B, 0x3C, 0x22)
TINT, TINT2 = RGBColor(0xE6, 0xF1, 0xEF), RGBColor(0xF7, 0xEC, 0xE7)
TEXT, MUTED, WHITE = RGBColor(0x1F, 0x2A, 0x29), RGBColor(0x5F, 0x6B, 0x6A), RGBColor(0xFF, 0xFF, 0xFF)
SOFT = RGBColor(0xBF, 0xDB, 0xD6)
PHASE = [RGBColor(0x0F, 0x66, 0x58), RGBColor(0x8B, 0x3C, 0x22), RGBColor(0x46, 0x39, 0x8A),
         RGBColor(0x8A, 0x5A, 0x14)]

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
N = [0]


# ----------------------------------------------------------------------------- helpers
def text(slide, x, y, w, h, runs, size=16, color=TEXT, font=BODY, bold=False, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, name=None, margin=0.0):
    """runs: str atau list paragraf; tiap paragraf str atau list (teks, {opsi})."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    for side in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, side, Inches(margin))
    paras = runs if isinstance(runs, list) else [runs]
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        parts = para if isinstance(para, list) else [(para, {})]
        for t, o in parts:
            r = p.add_run()
            r.text = t
            f = r.font
            f.name = o.get("font", font)
            f.size = Pt(o.get("size", size))
            f.bold = o.get("bold", bold)
            f.italic = o.get("italic", False)
            f.color.rgb = o.get("color", color)
    return tb


def bullets(slide, x, y, w, h, items, size=15, color=TEXT, space=6, name=None):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    for side in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, side, Inches(0))
    for i, it in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(space)
        pPr = p._p.get_or_add_pPr()
        pPr.set("marL", str(Inches(0.25)))
        pPr.set("indent", str(-Inches(0.25)))
        bu = pPr.makeelement(qn("a:buChar"), {"char": "•"})
        pPr.append(bu)
        parts = it if isinstance(it, list) else [(it, {})]
        for t, o in parts:
            r = p.add_run()
            r.text = t
            r.font.name = BODY
            r.font.size = Pt(o.get("size", size))
            r.font.bold = o.get("bold", False)
            r.font.color.rgb = o.get("color", color)
    return tb


def box(slide, x, y, w, h, fill, shape=MSO_SHAPE.ROUNDED_RECTANGLE, line=None, name=None, radius=0.08):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        s.name = name
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = line
        s.line.width = Pt(1)
    s.shadow.inherit = False
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = radius
    return s


def circle_num(slide, x, y, d, label, fill=TEAL, size=16):
    c = box(slide, x, y, d, d, fill, shape=MSO_SHAPE.OVAL)
    tf = c.text_frame
    for side in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, side, Inches(0))
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    r = p.add_run()
    r.text = label
    r.font.name, r.font.size, r.font.bold, r.font.color.rgb = HEAD, Pt(size), True, WHITE
    return c


def picture(slide, path, x, y, w, h, name=None):
    """Gambar dipasang sebesar mungkin di dalam kotak (x, y, w, h), rasio dijaga, rata tengah."""
    iw, ih = Image.open(path).size
    s = min(w / iw, h / ih)
    pw, ph = iw * s, ih * s
    pic = slide.shapes.add_picture(path, Inches(x + (w - pw) / 2), Inches(y + (h - ph) / 2), Inches(pw), Inches(ph))
    if name:
        pic.name = name
    return pic


def new_slide(title=None, tag=None, rubric=False, dark=False, notes=""):
    N[0] += 1
    s = prs.slides.add_slide(BLANK)
    bg = s.background.fill
    bg.solid()
    bg.fore_color.rgb = DARK if dark else WHITE
    if title:
        text(s, 0.6, 0.38, 10.0, 0.9, title, size=32, font=HEAD, bold=True, color=TEXT,
             anchor=MSO_ANCHOR.MIDDLE, name="Title")
    if tag:
        t = box(s, 10.85, 0.6, 1.9, 0.42, TERRA if rubric else TINT, name="Tag")
        tf = t.text_frame
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        for side in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
            setattr(tf, side, Inches(0))
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = tag
        r.font.name, r.font.size, r.font.bold = BODY, Pt(11), True
        r.font.color.rgb = WHITE if rubric else TEAL
    if not dark:
        text(s, 0.6, 7.0, 6, 0.3, "DeiSkin · Deep Learning · Universitas Multimedia Nusantara", size=10,
             color=MUTED, name="Footer")
        text(s, 11.7, 7.0, 1.03, 0.3, str(N[0]), size=10, color=MUTED, align=PP_ALIGN.RIGHT, name="SlideNo")
    if notes:
        s.notes_slide.notes_text_frame.text = notes
    return s


def stat(slide, x, y, w, big, label, color=TEAL, big_size=36, label_size=14, h=1.45, fill=TINT):
    box(slide, x, y, w, h, fill)
    text(slide, x + 0.25, y + 0.15, w - 0.5, 0.65, big, size=big_size, font=HEAD, bold=True, color=color,
         anchor=MSO_ANCHOR.MIDDLE)
    text(slide, x + 0.25, y + 0.8, w - 0.5, h - 0.9, label, size=label_size, color=TEXT)


def style_chart(chart, colors, number_format='0.0"%"', vmin=None, vmax=None, label_size=12):
    chart.has_legend = False
    chart.font.name = BODY
    chart.font.size = Pt(12)
    chart.font.color.rgb = MUTED
    plot = chart.plots[0]
    plot.gap_width = 60
    plot.has_data_labels = True
    dl = plot.data_labels
    dl.number_format = number_format
    dl.number_format_is_linked = False
    dl.position = XL_LABEL_POSITION.OUTSIDE_END
    dl.font.size = Pt(label_size)
    dl.font.bold = True
    dl.font.color.rgb = TEXT
    ser = plot.series[0]
    for i, c in enumerate(colors):
        pt = ser.points[i]
        pt.format.fill.solid()
        pt.format.fill.fore_color.rgb = c
    va = chart.value_axis
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = RGBColor(0xE3, 0xE7, 0xE6)
    va.format.line.fill.background()
    va.tick_labels.font.size = Pt(11)
    va.tick_labels.number_format = '0"%"' if "%" in number_format else "General"
    va.tick_labels.number_format_is_linked = False
    if vmin is not None:
        va.minimum_scale = vmin
    if vmax is not None:
        va.maximum_scale = vmax
    ca = chart.category_axis
    ca.tick_labels.font.size = Pt(12)
    ca.tick_labels.font.color.rgb = TEXT
    ca.format.line.color.rgb = RGBColor(0xC9, 0xD1, 0xD0)


# ============================================================================= 1. Judul
s = new_slide(dark=True, notes=(
    "Selamat pagi. Kami dari kelompok DeiSkin. Proyek kami adalah klasifikasi lima jenis kulit dengan vision "
    "transformer DeiT-Tiny. Pertanyaan utamanya bukan hanya berapa akurasinya, tetapi seberapa bisa dipercaya "
    "akurasi itu di dunia nyata."))
text(s, 0.8, 0.8, 11, 0.4, "PRESENTASI AKHIR · DEEP LEARNING · UNIVERSITAS MULTIMEDIA NUSANTARA", size=13,
     bold=True, color=SOFT)
text(s, 0.8, 1.5, 11, 1.2, "DeiSkin", size=66, font=HEAD, bold=True, color=WHITE)
text(s, 0.8, 2.75, 10.5, 1.2, "Klasifikasi lima jenis kulit dengan DeiT-Tiny: seberapa bisa dipercaya akurasinya?",
     size=26, font=HEAD, color=WHITE)
team = [("Osvaldo Urian Kurniawan", "00000107564"), ("Nevan Anderton Lie", "00000106618"),
        ("Aryaka Alif Septiano Dery", "00000096731"), ("Richard Stern Chandra", "00000136391"),
        ("Farell Timothy", "00000108839")]
for i, (nm, nim) in enumerate(team):
    col, row = i % 3, i // 3
    x, y = 0.8 + col * 3.95, 4.55 + row * 0.95
    text(s, x, y, 3.8, 0.4, nm, size=16, bold=True, color=WHITE)
    text(s, x, y + 0.38, 3.8, 0.35, nim, size=13, color=SOFT)
text(s, 0.8, 6.65, 8, 0.4, "Desember 2026", size=13, color=SOFT)

# ============================================================================= 2. Latar belakang
s = new_slide("Latar belakang dan tujuan", notes=(
    "Jenis kulit menentukan pilihan skincare, tetapi penilaiannya masih subjektif. Studi deep learning sebelumnya "
    "umumnya memakai CNN, hanya tiga atau empat kelas, dan satu split train/test tanpa cek duplikat atau uji "
    "eksternal. Karena itu kami membangun DeiSkin dan mengujinya dengan protokol yang lebih ketat."))
text(s, 0.6, 1.4, 12.1, 0.8,
     "Jenis kulit (normal, kering, berminyak, kombinasi, sensitif) menentukan pilihan skincare, tetapi penilaiannya "
     "masih subjektif atau butuh alat khusus yang tidak semua orang punya.", size=17, color=TEXT)
gaps = [("CNN mendominasi", "Studi skin type sebelumnya hampir semuanya memakai CNN (MobileNet, VGG, ResNet)."),
        ("Hanya 3–4 kelas", "Kelas Sensitive jarang dipakai. Akurasi terlapor 89,70% (3 kelas) dan 90,12% (4 kelas)."),
        ("Satu split saja", "Tanpa cek duplikat dan tanpa uji eksternal, akurasi bisa terlalu optimistis.")]
for i, (h, d) in enumerate(gaps):
    x = 0.6 + i * 4.1
    box(s, x, 2.45, 3.85, 2.3, TINT)
    circle_num(s, x + 0.3, 2.7, 0.6, str(i + 1))
    text(s, x + 1.05, 2.72, 2.7, 0.6, h, size=18, bold=True, font=HEAD, anchor=MSO_ANCHOR.MIDDLE)
    text(s, x + 0.3, 3.5, 3.3, 1.2, d, size=14)
box(s, 0.6, 5.1, 12.1, 1.55, DARK)
text(s, 0.95, 5.25, 11.4, 1.3, [
    [("Tujuan  ", {"bold": True, "color": SOFT, "size": 16}),
     ("Membangun DeiSkin (DeiT-Tiny, 5 kelas) dan mengujinya secara jujur: audit data, cross-validation bebas "
      "kebocoran, explainable AI yang diuji kesetiaannya, dan uji pada data dari sumber lain.",
      {"color": WHITE, "size": 17})]], anchor=MSO_ANCHOR.MIDDLE)

# ============================================================================= 3. Dataset & audit
s = new_slide("Dataset dan audit data", "1 · COMPLEXITY", True, notes=(
    "Kami memakai dataset publik Skin Type Identification dari Figshare: 1.158 citra close-up kulit, lima kelas. "
    "Sebelum training kami mengaudit datanya. Ada 342 citra duplikat atau hasil mirror; semuanya kami kelompokkan "
    "dengan dHash supaya satu kelompok tidak pernah terpecah antara data latih dan data uji. Kami juga menemukan "
    "shortcut: kelas Normal bisa ditebak 100% hanya dari resolusi dan kualitas JPEG."))
cd = CategoryChartData()
cd.categories = ["Combination", "Dry", "Normal", "Oily", "Sensitive"]
cd.add_series("Jumlah citra", (269, 132, 266, 240, 251))
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.6), Inches(1.6), Inches(6.6), Inches(4.8), cd)
gf.name = "ClassChart"
ch = gf.chart
ch.has_title = True
ch.chart_title.text_frame.text = "Distribusi kelas (1.158 citra, Figshare)"
ch.chart_title.text_frame.paragraphs[0].runs[0].font.size = Pt(14)
ch.chart_title.text_frame.paragraphs[0].runs[0].font.bold = True
ch.chart_title.text_frame.paragraphs[0].runs[0].font.color.rgb = TEXT
style_chart(ch, [TEAL, TERRA, TEAL, TEAL, TEAL], number_format="0", vmin=0, vmax=320)
stat(s, 7.6, 1.6, 5.1, "342", "citra duplikat / mirror → dikelompokkan jadi 816 grup unik (dHash 256-bit)")
stat(s, 7.6, 3.25, 5.1, "266 / 266", "citra Normal tertebak hanya dari resolusi & kualitas JPEG: shortcut data",
     color=TERRA, fill=TINT2)
stat(s, 7.6, 4.9, 5.1, "0", "grup duplikat yang terpecah antara data latih dan uji (stratified group 5-fold)")
text(s, 0.75, 6.5, 6.4, 0.3, "Dry paling sedikit (132 citra, 80 grup unik)", size=11, color=MUTED)

# ============================================================================= 4. Pipeline
s = new_slide("Pipeline penelitian: 12 tahap", "1 · COMPLEXITY", True, notes=(
    "Ini alur lengkap penelitian kami dalam empat fase: data, model dan training, evaluasi, dan pelaporan. "
    "Tahap 11 adalah tindak lanjut masukan dosen: uji bias cahaya dan training dengan data campuran."))
phases = [("A. Data", ["1  Akuisisi & kurasi", "2  Audit duplikat & shortcut", "3  Split bebas kebocoran",
                       "4  Pre-processing & augmentasi"]),
          ("B. Model & training", ["5  Empat konfigurasi model", "6  Two-stage training (Kaggle T4)",
                                   "7  Seleksi checkpoint (val loss)"]),
          ("C. Evaluasi", ["8  Performa + uji McNemar", "9  Explainable AI + deletion test", "10  Uji eksternal",
                           "11  Uji cahaya & data campuran"]),
          ("D. Pelaporan", ["12  Analisis & naskah PeerJ", "Kode publik di GitHub", "DOI Zenodo"])]
for i, (h, items) in enumerate(phases):
    x = 0.6 + i * 3.1
    box(s, x, 1.65, 2.8, 0.75, PHASE[i])
    text(s, x, 1.65, 2.8, 0.75, h, size=17, bold=True, font=HEAD, color=WHITE, align=PP_ALIGN.CENTER,
         anchor=MSO_ANCHOR.MIDDLE)
    for j, it in enumerate(items):
        y = 2.6 + j * 0.98
        box(s, x, y, 2.8, 0.82, TINT if i != 1 else TINT2)
        text(s, x + 0.18, y, 2.5, 0.82, it, size=14, anchor=MSO_ANCHOR.MIDDLE)
    if i < 3:
        a = s.shapes.add_shape(MSO_SHAPE.CHEVRON, Inches(x + 2.86), Inches(1.86), Inches(0.18), Inches(0.33))
        a.fill.solid()
        a.fill.fore_color.rgb = MUTED
        a.line.fill.background()
text(s, 0.6, 6.55, 12, 0.35, "Tahap 11 = tindak lanjut masukan dosen (2 Desember 2026)", size=12, color=MUTED)

# ============================================================================= 5. Model & training
s = new_slide("Arsitektur DeiSkin dan protokol training", "1 · COMPLEXITY", True, notes=(
    "DeiSkin adalah DeiT-Tiny dengan patch embedding linear murni: citra dipotong menjadi 196 patch, tiap patch "
    "diproyeksikan dengan lapisan linear, tanpa konvolusi. Lalu 12 blok transformer dan head klasifikasi kecil. "
    "Training dua tahap di Kaggle T4, dengan stratified group 5-fold; total 21 run untuk empat konfigurasi."))
arch = [("Input", "Citra RGB 224 × 224, normalisasi ImageNet"),
        ("PureLinearPatchEmbed", "196 patch 16 × 16 → Linear 768 → 192 (tanpa Conv2d)"),
        ("Token CLS + posisi", "197 token × 192 dimensi"),
        ("12 Transformer encoder", "Multi-head self-attention (3 head) + MLP"),
        ("Head klasifikasi", "LayerNorm → Dropout → Linear 128 → GELU → Linear 5"),
        ("Output", "Softmax 5 kelas")]
for i, (h, d) in enumerate(arch):
    y = 1.55 + i * 0.86
    box(s, 0.6, y, 6.2, 0.72, TINT2 if i == 1 else TINT)
    text(s, 0.85, y, 2.4, 0.72, h, size=14, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    text(s, 3.25, y, 3.45, 0.72, d, size=13, anchor=MSO_ANCHOR.MIDDLE)
text(s, 0.6, 6.7, 6.2, 0.3, "5,55 juta parameter", size=12, color=MUTED)
box(s, 7.2, 1.55, 5.5, 5.0, DARK)
text(s, 7.5, 1.7, 5.0, 0.5, "Protokol training", size=18, bold=True, font=HEAD, color=WHITE)
bullets(s, 7.5, 2.3, 5.0, 4.2, [
    "Tahap 1: backbone dibekukan, head saja, 5 epoch, AdamW lr 1e-3",
    "Tahap 2: fine-tuning penuh ≤ 35 epoch, lr 3e-5 + cosine",
    "Cross-entropy + label smoothing 0,1; batch 16; AMP; seed 42",
    "Stratified group 5-fold + validasi dalam ±10%; checkpoint = val loss terendah",
    "4 konfigurasi: DeiSkin, DeiT-Tiny standar, MobileNetV2, DeiSkin + citra harmonisasi",
    "21 run di Kaggle (GPU Tesla T4)"], size=14, color=WHITE, space=7)

# ============================================================================= 6. Hasil (competitive)
s = new_slide("Hasil: DeiSkin unggul atas baseline CNN", "2 · COMPETITIVE", True, notes=(
    "Dalam 5-fold cross-validation tanpa kebocoran, DeiSkin mencapai 98,88 persen dengan macro-F1 0,989, lebih "
    "tinggi dari MobileNetV2 96,29 persen; perbedaannya signifikan dengan uji McNemar. DeiSkin hanya salah 13 dari "
    "1.158 citra, MobileNetV2 salah 43. Studi sebelumnya melaporkan sekitar 90 persen, tetapi dengan data dan "
    "split berbeda sehingga tidak bisa dibandingkan langsung."))
cd = CategoryChartData()
cd.categories = ["DeiSkin", "DeiT-Tiny\nstandar", "MobileNetV2", "DeiSkin +\nharmonisasi"]
cd.add_series("Akurasi", (98.88, 98.88, 96.29, 99.40))
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.6), Inches(1.55), Inches(6.9), Inches(5.0), cd)
gf.name = "AccChart"
ch = gf.chart
ch.has_title = True
ch.chart_title.text_frame.text = "Akurasi 5-fold cross-validation (rata-rata)"
r0 = ch.chart_title.text_frame.paragraphs[0].runs[0]
r0.font.size, r0.font.bold, r0.font.color.rgb = Pt(14), True, TEXT
style_chart(ch, [TEAL, SOFT, TERRA, SOFT], number_format='0.00"%"', vmin=90, vmax=100)
stat(s, 7.9, 1.55, 4.8, "98,88% ± 0,39", "akurasi DeiSkin, macro-F1 0,989 (salah 13 dari 1.158 citra)",
     big_size=30)
stat(s, 7.9, 3.15, 4.8, "p < 0,001", "uji McNemar DeiSkin vs MobileNetV2 (43 citra salah)", big_size=30,
     color=TERRA, fill=TINT2)
box(s, 7.9, 4.75, 4.8, 1.8, TINT)
text(s, 8.15, 4.85, 4.3, 1.65, [
    [("Studi sebelumnya", {"bold": True})],
    [("89,70% (3 kelas, Saiwaeo dkk., 2023)", {})],
    [("90,12% (4 kelas, Muttaqin & Widodo, 2025)", {})],
    [("Data & split berbeda, jadi hanya acuan", {"color": MUTED, "size": 12})]], size=14)

# ============================================================================= 7. Optimal
s = new_slide("Model yang efisien dan konfigurasi yang optimal", "3 · OPTIMAL", True, notes=(
    "DeiSkin punya 5,55 juta parameter dan butuh sekitar 5 milidetik per citra di GPU T4, bahkan lebih cepat dari "
    "MobileNetV2 walaupun parameternya lebih banyak. Patch embedding linear dan konvolusi memberi prediksi identik "
    "untuk semua citra. Harmonisasi resolusi dan JPEG tidak menurunkan akurasi, artinya model tidak memakai "
    "shortcut file. Checkpoint dipilih dari val loss terendah, data uji tidak pernah dipakai untuk keputusan."))
rows = [("Konfigurasi", "Akurasi", "Macro-F1", "Parameter", "Inferensi"),
        ("DeiSkin (linear)", "98,88%", "0,989", "5,55 M", "5,26 ms"),
        ("DeiT-Tiny standar (Conv2d)", "98,88%", "0,989", "5,55 M", "5,52 ms"),
        ("MobileNetV2", "96,29%", "0,965", "2,39 M", "6,06 ms"),
        ("DeiSkin + harmonisasi", "99,40%", "0,994", "5,55 M", "5,42 ms")]
tbl = s.shapes.add_table(len(rows), 5, Inches(0.6), Inches(1.55), Inches(12.1), Inches(2.6))
tbl.name = "EffTable"
t = tbl.table
for j, wd in enumerate([4.3, 1.95, 1.95, 1.95, 1.95]):
    t.columns[j].width = Inches(wd)
for i, row in enumerate(rows):
    for j, val in enumerate(row):
        c = t.cell(i, j)
        c.fill.solid()
        c.fill.fore_color.rgb = DARK if i == 0 else (TINT if i == 1 else WHITE)
        tf = c.text_frame
        tf.paragraphs[0].alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
        c.vertical_anchor = MSO_ANCHOR.MIDDLE
        r = tf.paragraphs[0].add_run()
        r.text = val
        r.font.name, r.font.size = BODY, Pt(15)
        r.font.bold = i <= 1
        r.font.color.rgb = WHITE if i == 0 else TEXT
cards = [("Linear = Conv2d", "Prediksi identik untuk semua citra: patch embedding linear setara konvolusi "
                            "stride = kernel, tanpa kehilangan akurasi."),
         ("Bebas shortcut file", "Harmonisasi resolusi & JPEG tidak menurunkan akurasi (p = 0,11), jadi model "
                                 "tidak memakai jalan pintas metadata."),
         ("Siap aplikasi", "± 5 ms per citra di GPU T4; checkpoint dipilih dari val loss, data uji tidak "
                           "pernah dipakai untuk keputusan.")]
for i, (h, d) in enumerate(cards):
    x = 0.6 + i * 4.1
    box(s, x, 4.45, 3.85, 2.15, TINT2 if i == 1 else TINT)
    text(s, x + 0.3, 4.6, 3.3, 0.5, h, size=17, bold=True, font=HEAD)
    text(s, x + 0.3, 5.15, 3.3, 1.4, d, size=14)

# ============================================================================= 8. XAI
s = new_slide("Explainable AI: peta mana yang bisa dipercaya?", "EVALUASI", notes=(
    "Kami membandingkan Grad-CAM dan attention rollout. Supaya tidak hanya melihat gambar, kami pakai deletion "
    "test: patch yang dianggap paling penting ditutup lalu akurasinya diukur. Kalau peta itu benar, akurasi harus "
    "turun lebih banyak daripada menutup patch acak. Grad-CAM lolos, attention rollout tidak; rollout lebih banyak "
    "menyorot sudut gambar."))
picture(s, os.path.join(FIG, "Figure 6.png"), 0.6, 1.5, 7.9, 4.6, name="XAIFigure")
text(s, 0.6, 6.2, 7.9, 0.5, "Baris: citra, attention rollout, Grad-CAM. Kolom terakhir: Sensitive yang salah "
     "diprediksi Combination.", size=11, color=MUTED)
box(s, 8.85, 1.5, 3.85, 5.1, TINT)
text(s, 9.1, 1.65, 3.4, 0.5, "Deletion test", size=18, bold=True, font=HEAD)
text(s, 9.1, 2.15, 3.4, 0.6, "Tutup 20% patch terpenting, lalu ukur akurasi:", size=13, color=MUTED)
for i, (lbl, v, c) in enumerate([("Grad-CAM", "94,65%", TERRA), ("Attention rollout", "98,53%", TEAL),
                                 ("Patch acak", "98,79%", MUTED)]):
    y = 2.85 + i * 0.8
    text(s, 9.1, y, 2.0, 0.6, lbl, size=15, anchor=MSO_ANCHOR.MIDDLE)
    text(s, 10.9, y, 1.6, 0.6, v, size=22, bold=True, font=HEAD, color=c, align=PP_ALIGN.RIGHT,
         anchor=MSO_ANCHOR.MIDDLE)
text(s, 9.1, 5.35, 3.4, 1.2, "Grad-CAM setia (akurasi turun jauh); rollout tidak, karena fokusnya ke sudut "
     "gambar.", size=14, bold=True)

# ============================================================================= 9. Uji eksternal
s = new_slide("Uji eksternal: akurasi jatuh di foto wajah nyata", "EVALUASI", notes=(
    "Lima model fold kami uji tanpa training ulang pada 422 foto wajah dari dataset lain, Roboflow Skin types2. "
    "Akurasinya hanya 13,3 persen, lebih rendah dari tebakan acak. Separuh foto ditebak Sensitive, padahal kelas "
    "itu tidak ada di data tersebut, dan tidak ada satu pun foto Dry yang dikenali. Kesimpulannya, model belajar "
    "mengenali sumber gambar, bukan jenis kulit."))
picture(s, os.path.join(FIG, "Figure 7.png"), 0.6, 1.5, 6.6, 4.75, name="ExtConfusion")
text(s, 0.6, 6.3, 6.6, 0.4, "Confusion matrix ensemble 5 model pada 422 foto wajah (Roboflow Skin types2)",
     size=11, color=MUTED)
stat(s, 7.6, 1.5, 5.1, "13,3%", "akurasi; acak 25%, menebak kelas terbanyak 34,1%", color=TERRA, fill=TINT2,
     h=1.35)
stat(s, 7.6, 3.0, 5.1, "49%", "foto ditebak Sensitive, kelas yang tidak ada di data ini", h=1.35)
stat(s, 7.6, 4.5, 5.1, "0", "foto Dry yang dikenali", h=1.35)
box(s, 7.6, 6.0, 5.1, 0.75, DARK)
text(s, 7.85, 6.0, 4.7, 0.75, "Model belajar mengenali sumber gambar, bukan jenis kulit", size=15, bold=True,
     color=WHITE, anchor=MSO_ANCHOR.MIDDLE)

# ============================================================================= 10. Bias cahaya
s = new_slide("Bias cahaya: apakah foto terang jadi Oily?", "SARAN DOSEN", notes=(
    "Masukan pertama dan kedua dari dosen adalah soal bias cahaya. Kami mengubah kecerahan citra uji dari 0,5 "
    "sampai 1,8 kali. Hasilnya, kelas lain yang diterangkan tidak berubah menjadi Oily; yang terjadi justru citra "
    "Oily kehilangan label Oily. Pada potongan dahi dan pipi foto wajah asli, hampir 90 persen ditebak Oily apa "
    "pun labelnya. Jadi Oily di dataset ini mewakili kulit wajah biasa. Solusinya protokol foto yang seragam."))
picture(s, os.path.join(FIG, "Figure 8.png"), 0.6, 1.45, 12.1, 3.0, name="LightFigure")
cards = [("Terang ≠ Oily", "Kelas lain yang diterangkan sampai 1,8× hanya 0–4% yang ditebak Oily."),
         ("Yang terjadi", "Recall Oily turun 98,8% → 53,3% pada 1,8×; akurasi total 98,9% → 80,2%."),
         ("Protokol foto", "Ruangan tanpa matahari langsung, lampu putih 5000–6500 K dari depan, jarak tetap, "
                           "white balance terkunci, area dahi & pipi.")]
for i, (h, d) in enumerate(cards):
    x = 0.6 + i * 4.1
    box(s, x, 4.65, 3.85, 2.0, TINT2 if i == 2 else TINT)
    text(s, x + 0.3, 4.78, 3.3, 0.45, h, size=17, bold=True, font=HEAD)
    text(s, x + 0.3, 5.28, 3.3, 1.35, d, size=14)

# ============================================================================= 11. Data campuran
s = new_slide("Training campuran Figshare : Roboflow 20 : 80", "SARAN DOSEN", notes=(
    "Masukan ketiga: mencampur data internal dan eksternal 20 banding 80. Kami jalankan di Kaggle dengan empat "
    "kelas. Akurasi pada foto Roboflow naik dari 25,7 ke 34,3 persen, tetapi itu sama dengan menebak kelas "
    "terbanyak. Model yang dilatih hanya dengan Roboflow pun mentok di 34,5 persen, artinya label foto wajah utuh "
    "sulit dipelajari. Augmentasi cahaya membuat model lebih tahan terhadap foto terang, tetapi bias Oily pada "
    "foto terang tetap ada."))
picture(s, os.path.join(FIG, "Figure 9.png"), 0.6, 1.45, 8.0, 3.6, name="MixFigure")
bullets(s, 8.95, 1.55, 3.75, 3.5, [
    [("Campuran 20:80: ", {"bold": True}), ("Figshare 95,3%, Roboflow 34,3%, setara menebak kelas terbanyak (33,6%)", {})],
    [("Roboflow saja: ", {"bold": True}), ("34,5%; label foto wajah utuh sulit dipelajari", {})],
    [("Augmentasi cahaya: ", {"bold": True}), ("lebih tahan foto terang (90,5% vs 84,3% pada 1,6×)", {})]],
    size=14, space=9)
box(s, 0.6, 5.35, 12.1, 1.3, DARK)
text(s, 0.95, 5.35, 11.4, 1.3, [
    [("Kesimpulan  ", {"bold": True, "color": SOFT}),
     ("Mencampur dataset dan augmentasi cahaya belum menaikkan akurasi eksternal. Yang dibutuhkan data wajah dengan "
      "protokol foto seragam dan label dari alat ukur (sebumeter) atau dermatolog.", {"color": WHITE})]],
     size=16, anchor=MSO_ANCHOR.MIDDLE)

# ============================================================================= 12. Prototipe
s = new_slide("Prototipe aplikasi DeiSkin", "PROTOTIPE", notes=(
    "Kami juga membuat prototipe aplikasi web lokal. Pengguna mengunggah tiga foto close-up: dahi, pipi kiri, dan "
    "pipi kanan. Tiap foto dipotong persegi, diperkecil ke 224 piksel, lalu diklasifikasi ensemble lima model "
    "DeiSkin. Hasil akhirnya dari voting tiga area. Ini prototipe riset, bukan alat diagnosis. Sekarang kami "
    "tunjukkan demonya."))
picture(s, os.path.join(FIG, "app_home.jpg"), 0.6, 1.5, 5.9, 4.2, name="AppHome")
picture(s, os.path.join(FIG, "app_result_regions.jpg"), 6.8, 1.5, 5.9, 4.2, name="AppResult")
steps = ["Upload 3 foto: dahi, pipi kiri, pipi kanan", "Crop persegi → 224 × 224", "Ensemble 5 model DeiSkin",
         "Voting 3 area → jenis kulit"]
for i, st in enumerate(steps):
    x = 0.6 + i * 3.1
    box(s, x, 5.95, 2.8, 0.75, TINT if i % 2 == 0 else TINT2)
    text(s, x + 0.15, 5.95, 2.5, 0.75, st, size=13, bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    if i < 3:
        a = s.shapes.add_shape(MSO_SHAPE.CHEVRON, Inches(x + 2.86), Inches(6.17), Inches(0.18), Inches(0.3))
        a.fill.solid()
        a.fill.fore_color.rgb = MUTED
        a.line.fill.background()

# ============================================================================= 13. Draft manuscript
s = new_slide("Draft manuscript dan jurnal tujuan", "4 · MANUSCRIPT", True, notes=(
    "Naskah kami tujukan ke PeerJ Computer Science, jenis artikel AI Application. PeerJ menilai ketepatan metode, "
    "bukan besar kecilnya akurasi, sehingga cocok untuk temuan kami. Naskah sudah lengkap dengan 10 tabel dan 9 "
    "figure yang dipisah sesuai panduan PeerJ, mensitasi lima paper penulis UMN, dan kodenya sudah publik di "
    "GitHub dengan DOI Zenodo. Penulisnya kami berlima bersama dosen pembimbing, Bapak David Agustriawan."))
box(s, 0.6, 1.55, 5.4, 5.05, DARK)
text(s, 0.95, 1.75, 4.8, 0.4, "JURNAL TUJUAN", size=12, bold=True, color=SOFT)
text(s, 0.95, 2.15, 4.8, 1.0, "PeerJ Computer Science", size=28, bold=True, font=HEAD, color=WHITE)
text(s, 0.95, 3.15, 4.8, 0.5, "Jenis artikel: AI Application · open access", size=14, color=SOFT)
text(s, 0.95, 3.85, 4.8, 2.6,
     "“DeiSkin: a lightweight vision transformer for five-class skin type classification with "
     "leakage-controlled cross-validation, explainability and external testing”", size=15, color=WHITE)
done = [("Struktur PeerJ lengkap", "Abstract, Introduction, Methods, Results, Discussion, Conclusions"),
        ("Figure & tabel terpisah", "10 tabel dan 9 figure + legend singkat, sesuai panduan PeerJ"),
        ("Sitasi paper UMN", "5 paper penulis Universitas Multimedia Nusantara"),
        ("Kode & DOI", "github.com/OsvaldoUrian/DeiSkin · DOI 10.5281/zenodo.24940154")]
for i, (h, d) in enumerate(done):
    y = 1.55 + i * 1.02
    circle_num(s, 6.4, y + 0.12, 0.55, "✓", size=16)
    text(s, 7.15, y, 5.55, 0.45, h, size=16, bold=True)
    text(s, 7.15, y + 0.42, 5.55, 0.5, d, size=13, color=MUTED)
box(s, 6.4, 5.7, 6.3, 0.9, TINT2)
text(s, 6.65, 5.7, 5.9, 0.9, [[("Penulis: ", {"bold": True, "color": TERRA}),
                               ("5 anggota kelompok + David Agustriawan, Ph.D. (pembimbing)", {})]],
     size=14, anchor=MSO_ANCHOR.MIDDLE)

# ============================================================================= 14. Kesimpulan
s = new_slide(dark=True, notes=(
    "Kesimpulannya: DeiSkin sangat akurat dan efisien di dataset internal, tetapi akurasi itu tidak berlaku di foto "
    "wajah dari sumber lain, dan campuran data maupun augmentasi cahaya belum menolong. Kontribusi kami adalah "
    "protokol evaluasi yang jujur dan rekomendasi protokol foto. Langkah berikutnya: mengumpulkan data wajah "
    "sendiri dengan protokol seragam dan label objektif. Terima kasih, kami siap menjawab pertanyaan."))
text(s, 0.8, 0.6, 11, 0.9, "Kesimpulan", size=40, bold=True, font=HEAD, color=WHITE)
concl = [("Akurat dan efisien di data internal",
          "98,88% (macro-F1 0,989), unggul atas MobileNetV2, 5,55 M parameter, ± 5 ms per citra."),
         ("Belum menggeneralisasi",
          "13,3% di foto wajah lain; data campuran 20:80 dan augmentasi cahaya hanya mencapai baseline."),
         ("Kontribusi utama",
          "Protokol evaluasi jujur: audit data, CV bebas kebocoran, XAI teruji, uji eksternal, uji cahaya.")]
for i, (h, d) in enumerate(concl):
    y = 1.75 + i * 1.3
    circle_num(s, 0.8, y + 0.05, 0.62, str(i + 1), fill=TERRA)
    text(s, 1.65, y, 10.5, 0.45, h, size=19, bold=True, color=WHITE)
    text(s, 1.65, y + 0.48, 10.5, 0.6, d, size=15, color=SOFT)
box(s, 0.8, 5.75, 11.7, 1.0, TEAL)
text(s, 1.1, 5.75, 11.1, 1.0, [[("Langkah berikutnya  ", {"bold": True}),
                               ("Foto wajah dengan protokol seragam + label blotting paper / sebumeter.   "
                                "Terima kasih!", {})]], size=16, color=WHITE, anchor=MSO_ANCHOR.MIDDLE)

os.makedirs(os.path.dirname(OUT), exist_ok=True)
prs.core_properties.title = "DeiSkin — Presentasi Akhir"
prs.core_properties.author = "Kelompok DeiSkin"
prs.save(OUT)
print("wrote", OUT, "slides:", len(prs.slides))
