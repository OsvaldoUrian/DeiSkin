"""Fine-tune DeiSkin pada potongan area wajah (dahi, pipi kiri, pipi kanan) dari split TRAIN Roboflow,
lalu uji pada 422 foto valid+test Roboflow (tidak ada foto sumber yang sama dengan train).

python scripts/finetune_regions.py --ext <root roboflow> --work <folder kerja>   ->  hasil/region_finetune/
- Validasi dalam dipisah per FOTO SUMBER (prefiks sebelum '.rf.'), karena train Roboflow berisi 3 augmentasi/foto.
- Label potongan = label foto (catatan: untuk Combination ini menambah noise label).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from region_demo import REGIONS, detect_face  # noqa: E402  (3 area)
from run_region_external import conclude, metrics  # noqa: E402
from skincv import CLASS_NAMES  # noqa: E402
from skincv.data import ImageDataset, get_transforms  # noqa: E402
from skincv.models import build_model  # noqa: E402
from skincv.train import TrainConfig, predict, seed_everything, train_two_stage  # noqa: E402

EXT_MAP = {"combination": 0, "dry": 1, "normal": 2, "oily": 3}


def region_crops(img):
    face = detect_face(np.asarray(img))
    if face is None:
        return None
    x, y, w, h = map(int, face)
    out = []
    for name, cx, cy, size in REGIONS:
        s = int(size * w)
        left, top = int(x + cx * w - s / 2), int(y + cy * h - s / 2)
        out.append((name, img.crop((max(left, 0), max(top, 0), min(left + s, img.width), min(top + s, img.height)))))
    return out


def build_crops(ext, split_names, work):
    """Simpan potongan ke <work>/crops/<split>/...; kembalikan DataFrame (relpath, label, source, split, region)."""
    csv = os.path.join(work, f"crops_{'_'.join(split_names)}.csv")
    if os.path.exists(csv):
        return pd.read_csv(csv)
    rows = []
    for sp in split_names:
        for cls in sorted(os.listdir(os.path.join(ext, sp))):
            if cls.lower() not in EXT_MAP:
                continue
            for f in sorted(os.listdir(os.path.join(ext, sp, cls))):
                img = Image.open(os.path.join(ext, sp, cls, f)).convert("RGB")
                crops = region_crops(img)
                if crops is None:
                    continue
                for name, c in crops:
                    rel = f"crops/{sp}/{cls}/{os.path.splitext(f)[0]}__{name.replace(' ', '_')}.jpg"
                    os.makedirs(os.path.dirname(os.path.join(work, rel)), exist_ok=True)
                    c.resize((224, 224), Image.BICUBIC).save(os.path.join(work, rel), quality=95)
                    rows.append(dict(relpath=rel, label=EXT_MAP[cls.lower()], source=f.split(".rf.")[0], split=sp,
                                     region=name, image=f))
    df = pd.DataFrame(rows)
    df.to_csv(csv, index=False)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ext", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", default=os.path.join(ROOT, "hasil", "region_finetune"))
    ap.add_argument("--stage1", type=int, default=2)
    ap.add_argument("--stage2", type=int, default=8)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    train_all = build_crops(a.ext, ["train"], a.work)
    test = build_crops(a.ext, ["valid", "test"], a.work)
    print(f"potongan train: {len(train_all)} dari {train_all.image.nunique()} file ({train_all.source.nunique()} "
          f"foto sumber); potongan uji: {len(test)} dari {test.image.nunique()} foto  [{time.time() - t0:.0f}s]",
          flush=True)

    gss = GroupShuffleSplit(n_splits=1, test_size=0.1, random_state=42)
    tr_idx, va_idx = next(gss.split(train_all, train_all.label, train_all.source))
    tr, va = train_all.iloc[tr_idx].reset_index(drop=True), train_all.iloc[va_idx].reset_index(drop=True)
    assert not set(tr.source) & set(va.source)
    seed_everything(42)
    cfg = TrainConfig(stage1_epochs=a.stage1, stage2_epochs=a.stage2, patience=3, batch_size=32, num_workers=0)
    model = build_model("deit_linear", pretrained=False)
    model.load_state_dict(torch.load(os.path.join(ROOT, "hasil", "kaggle_run1", "runs", "deit_linear", "fold0",
                                                  "best.pth"), map_location="cpu", weights_only=True))
    dev = torch.device("cpu")
    g = torch.Generator().manual_seed(42)
    tl = DataLoader(ImageDataset(tr, a.work, get_transforms(True)), batch_size=32, shuffle=True, generator=g)
    vl = DataLoader(ImageDataset(va, a.work, get_transforms(False)), batch_size=64)
    res = train_two_stage(model, tl, vl, cfg, dev)
    res.history.to_csv(os.path.join(a.out, "history.csv"), index=False)
    torch.save(model.state_dict(), os.path.join(a.out, "deiskin_face_regions.pth"))
    print(res.history.round(4).to_string(), flush=True)

    # Evaluasi pada potongan uji → agregasi per foto (3 area)
    y, pred, probs = predict(model, DataLoader(ImageDataset(test, a.work, get_transforms(False)), batch_size=64), dev)
    test = test.assign(pred=pred)
    crop_acc = float((test.pred == test.label).mean())
    per_img = []
    for img_name, g_ in test.groupby("image", sort=False):
        p = probs[g_.index.to_numpy()]
        per_img.append(dict(image=img_name, label=int(g_.label.iloc[0]),
                            pred=CLASS_NAMES.index(conclude(list(g_.region), p, {"Dahi"}))))
    per_img = pd.DataFrame(per_img)
    per_img.to_csv(os.path.join(a.out, "per_image.csv"), index=False)
    m = metrics(per_img.label, per_img.pred)
    majority = float(per_img.label.value_counts(normalize=True).max())
    summary = dict(n_train_crops=len(tr), n_val_crops=len(va), n_test_images_detected=len(per_img),
                   best_epoch=res.best_epoch, train_minutes=round(res.seconds / 60, 1), crop_accuracy=round(crop_acc, 4),
                   image_level=m, majority_baseline=round(majority, 4),
                   before_finetune=json.load(open(os.path.join(ROOT, "hasil", "region_external",
                                                               "region_external_summary.json")))["detected_only"]["3_area"])
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k != "before_finetune"}, indent=2))
    print(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
