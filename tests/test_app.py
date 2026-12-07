import io
import os
import sys

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app"))
from deiskin_app import create_app  # noqa: E402

from skincv import CLASS_NAMES  # noqa: E402


def stub_predictor(images):
    out = np.full((len(images), 5), 0.05)
    out[:, CLASS_NAMES.index("Oily")] = 0.8
    return out


@pytest.fixture
def client():
    app = create_app(predictor=stub_predictor)
    app.config["TESTING"] = True
    return app.test_client()


def _jpg(size=(300, 300), color=(200, 150, 130)):
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG")
    buf.seek(0)
    return buf


def test_index_served(client):
    r = client.get("/")
    assert r.status_code == 200 and b"DeiSkin" in r.data


def test_regions_endpoint(client):
    data = {"dahi": (_jpg(), "d.jpg"), "pipi_kiri": (_jpg(), "l.jpg"), "pipi_kanan": (_jpg((400, 300)), "r.jpg")}
    r = client.post("/api/regions", data=data, content_type="multipart/form-data")
    assert r.status_code == 200
    j = r.get_json()
    assert [x["name"] for x in j["regions"]] == ["Dahi", "Pipi kiri", "Pipi kanan"]
    assert j["conclusion"]["label"] == "Oily"
    assert set(j["regions"][0]["probs"]) == set(CLASS_NAMES)
    assert j["regions"][0]["thumb"].startswith("data:image/jpeg;base64,")


def test_regions_missing_file(client):
    r = client.post("/api/regions", data={"dahi": (_jpg(), "d.jpg")}, content_type="multipart/form-data")
    assert r.status_code == 400 and "error" in r.get_json()


def test_regions_not_an_image(client):
    data = {k: (io.BytesIO(b"bukan gambar"), "x.jpg") for k in ("dahi", "pipi_kiri", "pipi_kanan")}
    r = client.post("/api/regions", data=data, content_type="multipart/form-data")
    assert r.status_code == 400


def test_face_without_face_returns_422(client):
    r = client.post("/api/face", data={"image": (_jpg(), "f.jpg")}, content_type="multipart/form-data")
    assert r.status_code == 422 and "wajah" in r.get_json()["error"].lower()
