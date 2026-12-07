import os

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from conftest import random_image
from skincv import CLASS_NAMES
from skincv.metrics import compute_metrics, mcnemar_exact, metadata_rule_normal, summarize


def test_compute_metrics_known():
    m = compute_metrics([0, 0, 1, 1, 2], [0, 1, 1, 1, 2], CLASS_NAMES)
    assert m["accuracy"] == pytest.approx(0.8)
    assert m["confusion"][0] == [1, 1, 0, 0, 0]
    assert len(m["confusion"]) == 5  # absent classes still get a row
    assert m["per_class"]["Combination"]["recall"] == pytest.approx(0.5)
    assert m["per_class"]["Oily"]["support"] == 0
    assert set(m) >= {"accuracy", "macro_precision", "macro_recall", "macro_f1", "per_class", "confusion"}


def test_summarize_std():
    df = pd.DataFrame(dict(config=["a", "a"], fold=[0, 1], accuracy=[0.8, 0.9],
                           macro_precision=[0.8, 0.9], macro_recall=[0.8, 0.9], macro_f1=[0.8, 0.9]))
    s = summarize(df).set_index("config")
    assert s.loc["a", "macro_f1_mean"] == pytest.approx(0.85)
    assert s.loc["a", "macro_f1_std"] == pytest.approx(0.0707107, rel=1e-4)
    assert s.loc["a", "n_folds"] == 2


def test_mcnemar():
    y = np.zeros(5, int)
    r = mcnemar_exact(y, y, np.ones(5, int))  # A right, B wrong on all 5
    assert (r["b"], r["c"]) == (5, 0) and r["p_value"] == pytest.approx(0.0625)
    r0 = mcnemar_exact(y, y, y)
    assert (r0["b"], r0["c"], r0["p_value"]) == (0, 0, 1.0)


def test_metadata_rule(tmp_path):
    root = str(tmp_path)
    rows = []
    for i in range(4):
        random_image(i, size=150).save(os.path.join(root, f"n{i}.jpg"), quality=95)
        rows.append(dict(relpath=f"n{i}.jpg", label=CLASS_NAMES.index("Normal")))
        random_image(10 + i, size=224).save(os.path.join(root, f"o{i}.jpg"), quality=75)
        rows.append(dict(relpath=f"o{i}.jpg", label=CLASS_NAMES.index("Oily")))
    r = metadata_rule_normal(root, pd.DataFrame(rows))
    assert r["recall"] == 1.0 and r["precision"] == 1.0 and r["accuracy"] == 1.0


def test_summarize_per_class():
    from skincv.metrics import summarize_per_class
    df = pd.DataFrame(dict(config=["a"] * 4, fold=[0, 0, 1, 1], class_name=["Dry", "Normal", "Dry", "Normal"],
                           precision=[0.5, 1.0, 0.7, 1.0], recall=[0.4, 1.0, 0.6, 0.8],
                           f1=[0.44, 1.0, 0.65, 0.9], support=[5, 10, 6, 10]))
    s = summarize_per_class(df).set_index(["config", "class_name"])
    assert s.loc[("a", "Dry"), "recall_mean"] == pytest.approx(0.5)
    assert s.loc[("a", "Normal"), "f1_std"] == pytest.approx(0.0707107, rel=1e-4)
    assert s.loc[("a", "Dry"), "support_total"] == 11
    assert list(s.index.get_level_values("class_name")) == ["Dry", "Normal"]  # urutan CLASS_NAMES
