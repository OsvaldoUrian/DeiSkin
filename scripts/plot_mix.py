"""Figure 9: akurasi per sumber data uji untuk tiap konfigurasi eksperimen campuran.

python scripts/plot_mix.py  ->  paper/figures/Figure 9.png  (+ hasil/mix/summary_table.csv)
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MIX = os.path.join(ROOT, "hasil", "mix")
ORDER = ["fig_only", "rf_only", "mix_20_80", "mix_20_80_light"]
LABELS = {"fig_only": "Figshare only", "rf_only": "Roboflow only", "mix_20_80": "Mix 20:80",
          "mix_20_80_light": "Mix 20:80\n+ lighting aug."}


def main():
    pool = pd.read_csv(os.path.join(MIX, "pool.csv"))
    base = {s: g.label.value_counts(normalize=True).max() for s, g in pool.groupby("source")}
    per_fold = os.path.join(MIX, "summary_per_fold.csv")
    if os.path.exists(per_fold):
        pf = pd.read_csv(per_fold)
        agg = pf.groupby(["config", "source"]).agg(acc_mean=("accuracy", "mean"), acc_sd=("accuracy", "std"),
                                                   f1_mean=("macro_f1", "mean"), f1_sd=("macro_f1", "std"),
                                                   folds=("fold", "nunique")).reset_index()
        agg.round(4).to_csv(os.path.join(MIX, "summary_table.csv"), index=False)
    else:  # hanya ringkasan (disalin dari log Kaggle)
        agg = pd.read_csv(os.path.join(MIX, "summary_table.csv"))
    cfgs = [c for c in ORDER if c in set(agg.config)]
    x = np.arange(len(cfgs))
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 4.4), gridspec_kw=dict(width_ratios=[1.5, 1]))
    colors = {"figshare": "#0F6658", "roboflow": "#8B3C22"}
    names = {"figshare": "Internal test (Figshare)", "roboflow": "External-source test (Roboflow)"}
    for i, src in enumerate(("figshare", "roboflow")):
        s = agg[agg.source == src].set_index("config").reindex(cfgs)
        ax.bar(x + (i - 0.5) * 0.38, s.acc_mean * 100, 0.38, yerr=s.acc_sd * 100, capsize=3,
               color=colors[src], label=names[src])
        ax.axhline(base[src] * 100, color=colors[src], ls="--", lw=1)
    ax.set_xticks(x, [LABELS[c] for c in cfgs], fontsize=8)
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 100)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=8, frameon=False)
    ax.set_title("A. Accuracy by test source (dashed = majority class)", fontsize=9, loc="left")

    sw_path = os.path.join(MIX, "light_sweep.csv")
    if os.path.exists(sw_path):
        sw = pd.read_csv(sw_path)
        sw = sw[sw.source == "roboflow"]
        styles = {"fig_only": ("#0F6658", "o"), "rf_only": ("#8B3C22", "s"), "mix_20_80": ("#555555", "^"),
                  "mix_20_80_light": ("#C08A1E", "D")}
        for c in cfgs:
            d = sw[sw.config == c].sort_values("factor")
            bx.plot(d.factor, d.oily_rate * 100, marker=styles[c][1], color=styles[c][0], lw=1.5,
                    label=LABELS[c].replace(chr(10), " "))
        true_oily = pool[pool.source == "roboflow"].label.eq(3).mean() * 100
        bx.axhline(true_oily, color="black", ls=":", lw=1, label="True Oily share")
        bx.set_xlabel("Brightness factor")
        bx.set_ylabel("Predicted Oily (%)")
        bx.set_ylim(0, 70)
        bx.set_xticks([0.7, 1.0, 1.3, 1.6])
        bx.legend(fontsize=7, loc="lower right")
        bx.set_title("B. Oily predictions on external images", fontsize=9, loc="left")
    fig.tight_layout()
    out = os.path.join(ROOT, "paper", "figures", "Figure 9.png")
    fig.savefig(out, dpi=300)
    print(agg.round(4).to_string(), "\nwrote", out)


if __name__ == "__main__":
    main()
