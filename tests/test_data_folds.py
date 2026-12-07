import os

import numpy as np
import pandas as pd
import pytest

from conftest import make_dataset, random_image
from skincv import CLASS_NAMES
from skincv.data import load_or_make_fold_table, make_fold_table, original_split_table, scan_dataset
from skincv.grouping import find_groups


def _table(root, n_splits=5):
    df = scan_dataset(root)
    groups = find_groups([os.path.join(root, p) for p in df.relpath])
    return df, groups, make_fold_table(df, groups, n_splits=n_splits, inner_splits=5, seed=42)


def test_scan_columns_and_relpath(synth_root):
    df = scan_dataset(synth_root)
    assert list(df.columns) == ["relpath", "label", "class_name", "orig_split"]
    assert len(df) == 100
    assert all("\\" not in p for p in df.relpath)
    assert set(df.orig_split) == {"train", "valid", "test"}


def test_each_image_tested_once(synth_root):
    df, _, ft = _table(synth_root)
    assert len(ft) == 5 * len(df)
    counts = ft[ft.role == "test"].groupby("relpath").size()
    assert len(counts) == len(df) and (counts == 1).all()


def test_groups_never_split(synth_root):
    _, groups, ft = _table(synth_root)
    assert len(set(groups)) < len(groups)  # fixture really contains mirror pairs
    for _, sub in ft.groupby("fold"):
        roles_per_group = sub.groupby("group")["role"].nunique()
        assert (roles_per_group == 1).all()


def test_stratified(synth_root):
    _, _, ft = _table(synth_root)
    for _, sub in ft[ft.role == "test"].groupby("fold"):
        assert set(sub.label) == set(range(5))


def test_inner_val_disjoint(synth_root):
    _, _, ft = _table(synth_root)
    for _, sub in ft.groupby("fold"):
        val = set(sub[sub.role == "val"].relpath)
        test = set(sub[sub.role == "test"].relpath)
        assert val and not (val & test)
        assert set(sub.role) == {"train", "val", "test"}


def test_unknown_class_raises(synth_root):
    d = os.path.join(synth_root, "train", "Foo")
    os.makedirs(d)
    random_image(99).save(os.path.join(d, "x.jpg"))
    with pytest.raises(ValueError):
        scan_dataset(synth_root)


def test_label_from_class_names(tmp_path):
    root = tmp_path / "ds"
    for cls in reversed(CLASS_NAMES):  # create folders in reverse order
        d = root / "train" / cls
        d.mkdir(parents=True)
        random_image(len(cls)).save(d / "a.jpg")
    df = scan_dataset(str(root))
    assert df.set_index("class_name").loc["Dry", "label"] == 1
    assert dict(zip(df.class_name, df.label)) == {c: i for i, c in enumerate(CLASS_NAMES)}


def test_load_or_make_reuses_csv(synth_root, tmp_path):
    csv = str(tmp_path / "folds.csv")
    first = load_or_make_fold_table(synth_root, csv, n_splits=5, inner_splits=5)
    saved = pd.read_csv(csv)
    saved.loc[0, "group"] = 99999  # perubahan yang tetap valid
    saved.to_csv(csv, index=False)
    second = load_or_make_fold_table(synth_root, csv, n_splits=5, inner_splits=5)
    assert second.loc[0, "group"] == 99999
    assert len(second) == len(first)


def test_original_split_table(synth_root):
    df = scan_dataset(synth_root)
    ot = original_split_table(df)
    assert (ot.fold == -1).all()
    mapping = dict(zip(df.relpath, df.orig_split))
    expected = {"train": "train", "valid": "val", "test": "test"}
    assert all(expected[mapping[p]] == r for p, r in zip(ot.relpath, ot.role))


def test_load_or_make_rejects_truncated_csv(synth_root, tmp_path):
    csv = str(tmp_path / "folds.csv")
    load_or_make_fold_table(synth_root, csv, n_splits=5, inner_splits=5)
    pd.read_csv(csv).iloc[:-7].to_csv(csv, index=False)  # meniru file terpotong (sinkronisasi Drive)
    with pytest.raises(ValueError):
        load_or_make_fold_table(synth_root, csv, n_splits=5, inner_splits=5)


def test_load_or_make_rejects_foreign_csv(synth_root, tmp_path):
    csv = str(tmp_path / "folds.csv")
    load_or_make_fold_table(synth_root, csv, n_splits=5, inner_splits=5)
    t = pd.read_csv(csv)
    t["relpath"] = t["relpath"].str.replace(".jpg", ".png")  # fold table milik dataset lain
    t.to_csv(csv, index=False)
    with pytest.raises(ValueError):
        load_or_make_fold_table(synth_root, csv, n_splits=5, inner_splits=5)


def test_fold_csv_written_atomically(synth_root, tmp_path):
    load_or_make_fold_table(synth_root, str(tmp_path / "folds.csv"), n_splits=5, inner_splits=5)
    assert [f for f in os.listdir(tmp_path) if f.endswith(".tmp")] == []
