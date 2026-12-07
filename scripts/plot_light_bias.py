"""Figure 8: uji bias cahaya (3 panel) dari hasil/light_bias/*.csv  ->  paper/figures/Figure 8.png"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
LB = os.path.join(ROOT, "hasil", "light_bias")
CLASSES = ["Combination", "Dry", "Normal", "Oily", "Sensitive"]


def main():
    sw = pd.read_csv(os.path.join(LB, "brightness_sweep.csv"))
    ov = pd.read_csv(os.path.join(LB, "brightness_overall.csv"))
    rg = pd.read_csv(os.path.join(LB, "regions_sweep_raw.csv"))
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
    fs = sw[sw.source == "figshare"]
    for c in CLASSES:
        s = fs[fs.true_class == c]
        ax[0].plot(s.factor, s.oily_rate * 100, marker="o", label=c)
    ax[0].set(title="(A) Internal test images (Figshare)", xlabel="Brightness factor (1.0 = original)",
              ylabel="Predicted as Oily (%)", ylim=(-3, 103))
    ax[0].legend(title="True class", fontsize=8)
    for src, lab, col in (("figshare", "Internal", "#0F6658"), ("roboflow", "External (full faces)", "#8B3C22")):
        s = ov[ov.source == src]
        ax[1].plot(s.factor, s.accuracy * 100, marker="o", color=col, label=f"{lab}: accuracy")
        ax[1].plot(s.factor, s.oily_rate * 100, marker="s", ls="--", color=col, label=f"{lab}: predicted Oily")
    ax[1].set(title="(B) Accuracy and Oily share", xlabel="Brightness factor (1.0 = original)", ylabel="%",
              ylim=(-3, 103))
    ax[1].legend(fontsize=8)
    rg["oily"] = rg.pred == "Oily"
    for c in CLASSES[:4]:
        s = rg[rg.true_class == c].groupby("factor").oily.mean()
        ax[2].plot(s.index, s.values * 100, marker="o", label=c)
    ax[2].set(title="(C) Forehead/cheek crops of external faces", xlabel="Brightness factor (1.0 = original)",
              ylabel="Predicted as Oily (%)", ylim=(-3, 103))
    ax[2].legend(title="True class", fontsize=8)
    for a in ax:
        a.axvline(1.0, color="grey", lw=0.8, ls=":")
    fig.tight_layout()
    out = os.path.join(ROOT, "paper", "figures", "Figure 8.png")
    fig.savefig(out, dpi=300)
    print("wrote", out)


if __name__ == "__main__":
    main()
