"""Markdown → HTML bergaya → PDF (Microsoft Edge headless).

python scripts/md_to_pdf.py paper/naskah_presentasi_konsultasi.md  ->  .pdf di folder yang sama
"""
import os
import re
import subprocess
import sys
import tempfile

import markdown

EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
CSS = """
@page { size: A4; margin: 18mm 18mm 18mm 18mm; }
body { font-family: Arial, Helvetica, sans-serif; font-size: 10.5pt; color: #1d2430; line-height: 1.5; }
h1 { color: #17365D; font-size: 20pt; margin: 0 0 4pt; border-bottom: 3px solid #17365D; padding-bottom: 6pt; }
h2 { color: #1F4E79; font-size: 13pt; margin: 16pt 0 4pt; page-break-after: avoid; }
p { margin: 4pt 0 6pt; }
ul, ol { margin: 2pt 0 6pt 18pt; padding: 0; }
li { margin: 2pt 0; }
.cue { color: #0F6658; font-style: italic; font-size: 9.5pt; background: #E3F1EE; border-left: 3px solid #0F6658;
       padding: 3pt 8pt; display: block; margin: 4pt 0; }
table { border-collapse: collapse; width: 100%; margin: 6pt 0; font-size: 9.5pt; }
th { background: #24476B; color: #fff; text-align: left; padding: 4pt 6pt; }
td { border: 1px solid #c9d1da; padding: 4pt 6pt; }
tr:nth-child(even) td { background: #F4F6F8; }
hr { border: 0; border-top: 1px solid #c9d1da; margin: 12pt 0; }
code { font-family: Consolas, monospace; font-size: 9pt; background: #f1f3f5; padding: 0 3px; }
.meta { color: #5b6575; font-size: 9pt; }
"""


def convert(md_path: str) -> str:
    text = open(md_path, encoding="utf-8").read()
    # Markdown butuh baris kosong sebelum daftar; tambahkan bila daftar langsung menempel pada paragraf
    text = re.sub(r"(?m)^(?!\s*(?:[-*]|\d+\.)\s)(.+)\n(?=(?:[-*]|\d+\.)\s)", r"\1\n\n", text)
    html_body = markdown.markdown(text, extensions=["tables", "sane_lists"])
    # Petunjuk panggung [ ... ] → blok berwarna (bukan untuk dibacakan)
    html_body = re.sub(r"<p>\[([^\]]+)\]</p>", r'<span class="cue">▶ \1</span>', html_body)
    html_body = re.sub(r"\[(Tampilkan [^\]]+|Demo[^\]]*)\]", r'<span class="cue">▶ \1</span>', html_body)
    html_body = html_body.replace("<p>Durasi", '<p class="meta">Durasi', 1)
    html = f"<!doctype html><html lang='id'><head><meta charset='utf-8'><style>{CSS}</style></head>" \
           f"<body>{html_body}</body></html>"
    pdf_path = os.path.splitext(os.path.abspath(md_path))[0] + ".pdf"
    with tempfile.TemporaryDirectory() as tmp:
        html_path = os.path.join(tmp, "doc.html")
        open(html_path, "w", encoding="utf-8").write(html)
        subprocess.run([EDGE, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                        f"--user-data-dir={os.path.join(tmp, 'profile')}",
                        f"--print-to-pdf={pdf_path}", "file:///" + html_path.replace("\\", "/")],
                       check=True, timeout=120, capture_output=True)
    return pdf_path


if __name__ == "__main__":
    print("wrote", convert(sys.argv[1]))
