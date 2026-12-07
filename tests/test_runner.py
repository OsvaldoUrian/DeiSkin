import json
import os

import pytest
import torch

from conftest import make_dataset
from skincv import runner
from skincv.data import load_or_make_fold_table
from skincv.train import TrainConfig

FAST = TrainConfig(stage1_epochs=1, stage2_epochs=1, batch_size=8, num_workers=0)
CPU = torch.device("cpu")


@pytest.fixture
def setup(tmp_path):
    root = make_dataset(str(tmp_path / "ds"), per_class=6, n_mirror_pairs=1)
    ft = load_or_make_fold_table(root, str(tmp_path / "folds.csv"), n_splits=2, inner_splits=2)
    return root, ft, str(tmp_path / "out")


def _run(root, ft, out, fold=0, save_ckpt=False):
    return runner.run_fold("deit_linear", fold, ft, root, out, FAST, CPU, save_ckpt=save_ckpt, pretrained=False)


def test_run_fold_writes_outputs(setup):
    root, ft, out = setup
    m = _run(root, ft, out, save_ckpt=True)
    d = os.path.join(out, "runs", "deit_linear", "fold0")
    for f in ["history.csv", "predictions.csv", "metrics.json", "best.pth"]:
        assert os.path.exists(os.path.join(d, f)), f
    with open(os.path.join(d, "metrics.json")) as fh:
        saved = json.load(fh)
    for k in ["accuracy", "macro_f1", "n_params", "best_epoch", "best_val_loss", "train_seconds", "infer_ms_per_image"]:
        assert k in saved
    assert saved["macro_f1"] == m["macro_f1"]


def test_resume_skips(setup, monkeypatch):
    root, ft, out = setup
    first = _run(root, ft, out)
    calls = {"n": 0}
    real = runner.train_two_stage

    def counting(*a, **k):
        calls["n"] += 1
        return real(*a, **k)

    monkeypatch.setattr(runner, "train_two_stage", counting)
    second = _run(root, ft, out)
    assert calls["n"] == 0 and second == first


def test_partial_run_not_counted(setup, monkeypatch):
    root, ft, out = setup
    d = os.path.join(out, "runs", "deit_linear", "fold0")
    os.makedirs(d)
    open(os.path.join(d, "history.csv"), "w").write("stale")
    calls = {"n": 0}
    real = runner.train_two_stage

    def counting(*a, **k):
        calls["n"] += 1
        return real(*a, **k)

    monkeypatch.setattr(runner, "train_two_stage", counting)
    _run(root, ft, out)
    assert calls["n"] == 1


def test_atomic_metrics(setup):
    root, ft, out = setup
    _run(root, ft, out)
    leftovers = [f for dp, _, fs in os.walk(out) for f in fs if f.endswith(".tmp")]
    assert leftovers == []


def test_collect_results(setup):
    root, ft, out = setup
    _run(root, ft, out, fold=0)
    _run(root, ft, out, fold=1)
    df = runner.collect_results(out)
    assert len(df) == 2 and set(df.fold) == {0, 1} and set(df.config) == {"deit_linear"}


def test_pooled_predictions(setup):
    root, ft, out = setup
    _run(root, ft, out, fold=0)
    with pytest.raises(ValueError):
        runner.pooled_predictions(out, "deit_linear")
    _run(root, ft, out, fold=1)
    pp = runner.pooled_predictions(out, "deit_linear")
    n_images = ft.relpath.nunique()
    assert len(pp) == n_images and pp.relpath.is_unique and "fold" in pp.columns


def test_run_original_split(setup):
    root, ft, out = setup
    m = runner.run_original_split("deit_linear", root, out, FAST, CPU, pretrained=False)
    assert os.path.exists(os.path.join(out, "runs", "deit_linear", "original_split", "metrics.json"))
    assert 0.0 <= m["accuracy"] <= 1.0


def test_write_environment(tmp_path):
    p = str(tmp_path / "env.txt")
    runner.write_environment(p)
    txt = open(p).read()
    for key in ["python", "torch", "timm", "sklearn", "gpu", "os"]:
        assert key in txt.lower()


def test_batchnorm_singleton_last_batch(setup):
    """Regresi: MobileNetV2 (BatchNorm2d) tetap jalan bila batch terakhir berisi 1 citra."""
    root, ft, out = setup
    n_train = int(((ft.fold == 0) & (ft.role == "train")).sum())
    assert n_train > 2
    cfg = TrainConfig(stage1_epochs=1, stage2_epochs=1, batch_size=n_train - 1, num_workers=0)
    m = runner.run_fold("cnn_mobilenetv2", 0, ft, root, out, cfg, CPU, save_ckpt=False, pretrained=False)
    assert "macro_f1" in m


def test_pooled_predictions_detects_truncated_csv(setup):
    root, ft, out = setup
    _run(root, ft, out, fold=0)
    _run(root, ft, out, fold=1)
    p = os.path.join(out, "runs", "deit_linear", "fold1", "predictions.csv")
    lines = open(p).read().splitlines()
    with open(p, "w") as fh:  # meniru upload Drive yang terpotong
        fh.writelines(line + "\n" for line in lines[:-2])
    with pytest.raises(ValueError):
        runner.pooled_predictions(out, "deit_linear")


def test_collect_per_class(setup):
    root, ft, out = setup
    _run(root, ft, out, fold=0)
    _run(root, ft, out, fold=1)
    pc = runner.collect_per_class(out)
    assert len(pc) == 2 * 5
    assert list(pc.columns) == ["config", "fold", "class_name", "precision", "recall", "f1", "support"]
