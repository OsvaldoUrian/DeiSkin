import os

import numpy as np
import pandas as pd
from PIL import Image

from skincv import CLASS_NAMES
from skincv.plots import plot_confusion, plot_f1_bars, plot_history


def _dpi(path):
    with Image.open(path) as im:
        return round(im.info["dpi"][0])


def test_plots_write_png(tmp_path):
    p1, p2, p3 = (str(tmp_path / n) for n in ["cm.png", "hist.png", "bars.png"])
    plot_confusion(np.eye(5, dtype=int) * 3, CLASS_NAMES, "CM", p1)
    hist = pd.DataFrame(dict(epoch=[1, 2, 3], stage=[1, 2, 2], train_loss=[1, 0.8, 0.6], train_acc=[0.5, 0.6, 0.7],
                             val_loss=[1.1, 0.9, 0.95], val_acc=[0.4, 0.5, 0.5], val_f1=[0.3, 0.4, 0.4], lr=[1e-3, 3e-5, 2e-5]))
    plot_history(hist, "fold 0", p2)
    summary = pd.DataFrame(dict(config=["deit_linear", "deit_conv"], macro_f1_mean=[0.9, 0.88], macro_f1_std=[0.02, 0.03]))
    plot_f1_bars(summary, p3)
    for p in (p1, p2, p3):
        assert os.path.getsize(p) > 0 and _dpi(p) == 300
