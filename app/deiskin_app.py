"""DeiSkin — prototipe aplikasi web lokal.

Jalankan:  .venv\\Scripts\\python app\\deiskin_app.py   lalu buka http://127.0.0.1:5000
Semua foto diproses di komputer ini; tidak ada data yang dikirim ke internet atau disimpan.
"""
from __future__ import annotations

import base64
import io
import os
import sys

import numpy as np
from flask import Flask, jsonify, request, send_from_directory
from PIL import Image, ImageDraw, ImageFont, UnidentifiedImageError

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from skincv import CLASS_NAMES  # noqa: E402
from skincv.regions import (REGIONS, center_square, conclude, crop_regions, detect_face,  # noqa: E402
                            load_ensemble, region_boxes)

STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
FIELDS = {"dahi": "Dahi", "pipi_kiri": "Pipi kiri", "pipi_kanan": "Pipi kanan"}
COLORS = {"Combination": "#E67E22", "Dry": "#C0392B", "Normal": "#27AE60", "Oily": "#2980B9",
          "Sensitive": "#8E44AD"}
MAX_SIDE = 2000  # foto besar diperkecil dulu agar cepat


class BadImage(ValueError):
    pass


def _open(file_storage) -> Image.Image:
    try:
        img = Image.open(file_storage.stream)
        img.load()
    except (UnidentifiedImageError, OSError) as e:
        raise BadImage("File bukan gambar yang valid.") from e
    img = img.convert("RGB")
    if max(img.size) > MAX_SIDE:
        img.thumbnail((MAX_SIDE, MAX_SIDE))
    return img


def _data_url(img: Image.Image, size=None) -> str:
    if size:
        img = img.copy()
        img.thumbnail(size)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def _result(names, crops, probs, annotated=None):
    label, reason = conclude(names, probs)
    regions = []
    for name, crop, p in zip(names, crops, probs):
        regions.append(dict(name=name, label=CLASS_NAMES[int(np.argmax(p))], confidence=round(float(np.max(p)), 4),
                            probs={c: round(float(v), 4) for c, v in zip(CLASS_NAMES, p)},
                            thumb=_data_url(crop.resize((224, 224)))))
    return dict(regions=regions, conclusion=dict(label=label, reason=reason), annotated=annotated)


def _annotate(img, boxes, probs, verdict):
    ann = img.copy()
    d = ImageDraw.Draw(ann)
    fs = max(14, img.width // 40)
    try:
        font = ImageFont.truetype("arialbd.ttf", fs)
    except OSError:
        font = ImageFont.load_default()
    for (name, box), p in zip(boxes, probs):
        lab = CLASS_NAMES[int(np.argmax(p))]
        col = COLORS[lab]
        d.rectangle(box, outline=col, width=max(3, img.width // 300))
        txt = f"{name}: {lab} {np.max(p) * 100:.0f}%"
        tw = d.textlength(txt, font=font)
        ty = box[3] if name.startswith("Pipi") else box[1] - fs - 8
        d.rectangle((box[0], ty, box[0] + tw + 10, ty + fs + 8), fill=col)
        d.text((box[0] + 5, ty + 3), txt, fill="white", font=font)
    d.rectangle((0, img.height - fs - 20, img.width, img.height), fill=(0, 0, 0))
    d.text((10, img.height - fs - 14), f"Kesimpulan: {verdict}", fill="white", font=font)
    return ann


def create_app(predictor=None) -> Flask:
    app = Flask(__name__, static_folder=STATIC)
    app.config["MAX_CONTENT_LENGTH"] = 40 * 1024 * 1024
    state = {"predict": predictor}

    def predict(images):
        if state["predict"] is None:
            state["predict"] = load_ensemble(os.path.join(ROOT, "hasil", "kaggle_run1"))
        return state["predict"](images)

    @app.get("/")
    def index():
        return send_from_directory(STATIC, "index.html")

    @app.post("/api/regions")
    def api_regions():
        missing = [label for key, label in FIELDS.items() if key not in request.files]
        if missing:
            return jsonify(error=f"Foto belum lengkap: {', '.join(missing)}."), 400
        try:
            crops = [center_square(_open(request.files[k])) for k in FIELDS]
        except BadImage as e:
            return jsonify(error=str(e)), 400
        probs = predict(crops)
        return jsonify(_result(list(FIELDS.values()), crops, probs))

    @app.post("/api/face")
    def api_face():
        if "image" not in request.files:
            return jsonify(error="Foto wajah belum dipilih."), 400
        try:
            img = _open(request.files["image"])
        except BadImage as e:
            return jsonify(error=str(e)), 400
        face = detect_face(np.asarray(img))
        if face is None:
            return jsonify(error="Wajah tidak terdeteksi. Pastikan wajah menghadap kamera, terang, dan tidak "
                                 "terlalu dekat atau terlalu jauh."), 422
        named = crop_regions(img, face)
        names, crops = [n for n, _ in named], [c for _, c in named]
        probs = predict(crops)
        res = _result(names, crops, probs)
        res["annotated"] = _data_url(_annotate(img, region_boxes(img, face), probs, res["conclusion"]["label"]),
                                     size=(900, 900))
        res["face_crop_px"] = int(face[2] * REGIONS[1][3])
        return jsonify(res)

    @app.errorhandler(413)
    def too_large(_):
        return jsonify(error="Ukuran file terlalu besar (maks. 40 MB)."), 413

    return app


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    print(f"DeiSkin prototipe: http://127.0.0.1:{port}  (Ctrl+C untuk berhenti)")
    create_app().run(host="127.0.0.1", port=port, debug=False)
