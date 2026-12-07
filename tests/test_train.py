import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from conftest import random_image
from skincv import train as train_mod
from skincv.data import ImageDataset, get_transforms
from skincv.models import build_model
from skincv.train import TrainConfig, predict, seed_everything, train_two_stage

FAST = dict(stage1_epochs=1, stage2_epochs=2, batch_size=4, num_workers=0)


def _tiny_df(root, n=10):
    rows = []
    os.makedirs(root, exist_ok=True)
    for i in range(n):
        rel = f"img_{i}.jpg"
        random_image(i, size=64).save(os.path.join(root, rel))
        rows.append(dict(relpath=rel, label=i % 5))
    return pd.DataFrame(rows)


def _loaders(tmp_path, batch=4):
    root = str(tmp_path / "imgs")
    df = _tiny_df(root)
    tr = DataLoader(ImageDataset(df, root, get_transforms(True)), batch_size=batch, shuffle=True)
    va = DataLoader(ImageDataset(df, root, get_transforms(False)), batch_size=batch)
    return tr, va


def test_dataset_converts_rgb(tmp_path):
    root = str(tmp_path)
    random_image(1, mode="L").save(os.path.join(root, "g.png"))
    random_image(2, mode="RGBA").save(os.path.join(root, "a.png"))
    df = pd.DataFrame(dict(relpath=["g.png", "a.png"], label=[0, 3]))
    ds = ImageDataset(df, root, get_transforms(False))
    for i in range(2):
        x, y = ds[i]
        assert x.shape == (3, 224, 224)
    assert ds[1][1] == 3


def test_train_runs_and_history(tmp_path):
    seed_everything(0)
    tr, va = _loaders(tmp_path)
    res = train_two_stage(build_model("deit_linear", pretrained=False), tr, va, TrainConfig(**FAST), torch.device("cpu"))
    h = res.history
    assert len(h) == 3
    assert list(h.columns) == ["epoch", "stage", "train_loss", "train_acc", "val_loss", "val_acc", "val_f1", "lr"]
    assert list(h.stage) == [1, 2, 2]
    assert res.best_epoch == int(h.loc[h.val_loss.idxmin(), "epoch"])
    assert res.best_val_loss == h.val_loss.min()
    assert res.seconds > 0 and isinstance(res.best_state, dict)


def test_stage1_freezes_backbone(tmp_path):
    seed_everything(0)
    tr, va = _loaders(tmp_path)
    model = build_model("deit_linear", pretrained=False)
    pe_before = model.backbone.patch_embed.proj.weight.detach().clone()
    head_before = model.backbone.head[-1].weight.detach().clone()
    train_two_stage(model, tr, va, TrainConfig(**{**FAST, "stage2_epochs": 0}), torch.device("cpu"))
    assert torch.equal(model.backbone.patch_embed.proj.weight, pe_before)
    assert not torch.equal(model.backbone.head[-1].weight, head_before)


def test_early_stopping(tmp_path, monkeypatch):
    seed_everything(0)
    tr, va = _loaders(tmp_path)
    real_eval = train_mod.evaluate
    calls = {"n": 0}

    def rising_eval(model, loader, criterion, device):
        loss, acc, f1 = real_eval(model, loader, criterion, device)[:3]
        calls["n"] += 1
        return 1.0 + calls["n"], acc, f1  # val loss strictly increasing

    monkeypatch.setattr(train_mod, "evaluate", rising_eval)
    cfg = TrainConfig(**{**FAST, "stage2_epochs": 10, "patience": 1})
    res = train_two_stage(build_model("deit_linear", pretrained=False), tr, va, cfg, torch.device("cpu"))
    assert (res.history.stage == 2).sum() < 10
    assert res.best_epoch == 1  # first epoch had the lowest (rising) loss


def test_predict_shapes(tmp_path):
    tr, va = _loaders(tmp_path)
    y, yhat, probs = predict(build_model("deit_linear", pretrained=False), va, torch.device("cpu"))
    assert probs.shape == (10, 5) and y.shape == yhat.shape == (10,)
    assert np.allclose(probs.sum(1), 1.0, atol=1e-5)
