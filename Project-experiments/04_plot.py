"""
Step 4: figures from results/<tag>/metrics.csv.

  fig_lowpass_ideal.png / fig_lowpass_gauss.png : metric vs cutoff radius r (mean ± std over seeds)
  fig_super_vs_leaf.png                         : superclass acc vs leaf acc as blur increases
                                                  (controls for different starting leaf accuracy)
  fig_sampling.png                              : 32->16/8->32, anti-aliased (solid) vs aliased (hatched)

Usage:
  python 04_plot.py --tag google__vit-base-patch16-224-in21k__cls
"""
import os
import argparse

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import common as C

# categorical slots 1-3 of the validated reference palette; markers + legend as secondary encoding
STYLE = {
    "ce_linear": dict(color="#257de0", marker="o", label="CE (linear probe)"),
    "ce_mlp": dict(color="#f47230", marker="s", label="CE (same MLP head)"),
    "hiercos": dict(color="#00b894", marker="^", label="Hier-COS"),
}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
    "lines.linewidth": 2, "legend.frameon": False,
})

LP_PANELS = [
    ("leaf_acc", "Leaf (100-way) accuracy"),
    ("super_acc", "Superclass (20-way) accuracy"),
    ("super_kept_given_leaf_wrong", "P(superclass right | leaf wrong)"),
    ("mistake_severity", "Mistake severity (LCA height, lower=better)"),
    ("hops", "HOPS"),
    ("fpa", "Full-path accuracy"),
]
CLEAN_X = 26  # where 'clean' (r = ∞) is drawn on the radius axis


def lowpass_frame(df, family):
    clean = df[df.condition == "clean"].copy()
    clean["param"] = CLEAN_X
    sub = df[df.family == family]
    return pd.concat([sub, clean])


def plot_lowpass(df, family, xlabel, path):
    d = lowpass_frame(df, family)
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5))
    for ax, (col, title) in zip(axes.flat, LP_PANELS):
        for m, st in STYLE.items():
            g = d[d.method == m].groupby("param")[col]
            if g.ngroups == 0:
                continue
            mu, sd = g.mean(), g.std().fillna(0)
            ax.plot(mu.index, mu.values, marker=st["marker"], markersize=6, color=st["color"], label=st["label"])
            ax.fill_between(mu.index, mu - sd, mu + sd, color=st["color"], alpha=0.18, linewidth=0)
        ax.set_title(title, loc="left")
        ax.set_xlabel(xlabel)
        ticks = sorted(d.param.unique())
        ax.set_xticks(ticks)
        ax.set_xticklabels(["clean" if t == CLEAN_X else f"{t:g}" for t in ticks], fontsize=8)
    axes[0, 0].legend(loc="lower right")
    fig.suptitle(f"Low-pass sweep ({family}) — CIFAR-100 test, frozen ViT", x=0.01, ha="left",
                 fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_super_vs_leaf(df, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    for ax, fam in zip(axes, ["lp_ideal", "lp_gauss"]):
        d = lowpass_frame(df, fam)
        for m, st in STYLE.items():
            g = d[d.method == m].groupby("param")[["leaf_acc", "super_acc"]].mean().sort_index()
            if len(g) == 0:
                continue
            ax.plot(g.leaf_acc, g.super_acc, marker=st["marker"], markersize=6, color=st["color"], label=st["label"])
        lim = [0, 1]
        ax.plot(lim, lim, color=INK2, linewidth=1, linestyle="--")
        ax.text(0.62, 0.57, "superclass = leaf\n(every mistake crosses superclass)", fontsize=8, color=INK2,
                rotation=0)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Leaf accuracy")
        ax.set_title(f"{fam}: superclass vs leaf as blur grows", loc="left")
    axes[0].set_ylabel("Superclass accuracy")
    axes[0].legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


SAMPLING_PANELS = [
    ("leaf_acc", "Leaf accuracy"),
    ("cross_super_error", "Cross-superclass error (all images)"),
    ("super_kept_given_leaf_wrong", "P(superclass right | leaf wrong)"),
    ("mistake_severity", "Mistake severity (lower=better)"),
    ("hops", "HOPS"),
]


def plot_sampling(df, path):
    d = df[df.family.isin(["rs_ideal", "rs_practical"])]
    resamplers = [r for r in ["rs_ideal", "rs_practical"] if (d.family == r).any()]
    fig, axes = plt.subplots(len(SAMPLING_PANELS), len(resamplers), squeeze=False,
                             figsize=(6.5 * len(resamplers), 3.0 * len(SAMPLING_PANELS)))
    methods = [m for m in STYLE if m in d.method.unique()]
    cats = [(m, r) for r in (16, 8) for m in methods]
    x = np.arange(len(cats))
    w = 0.38
    for j, rs in enumerate(resamplers):
        for i, (col, title) in enumerate(SAMPLING_PANELS):
            ax = axes[i, j]
            for k, aa in enumerate([True, False]):
                mu, sd = [], []
                for m, res in cats:
                    v = d[(d.family == rs) & (d.method == m) & (d.resolution == res) & (d.antialias == aa)][col]
                    mu.append(v.mean())
                    sd.append(v.std() if len(v) > 1 else 0)
                colors = [STYLE[m]["color"] for m, _ in cats]
                ax.bar(x + (k - 0.5) * w, mu, w * 0.92, yerr=sd, color=colors if aa else "white",
                       edgecolor=colors, linewidth=1.5, hatch=None if aa else "////",
                       error_kw=dict(ecolor=INK2, lw=1, capsize=2),
                       label="anti-aliased" if aa else "aliased (no pre-filter)")
            ax.set_xticks(x)
            ax.set_xticklabels([f"{STYLE[m]['label'].split(' (')[0]}\n{'MLP' if m == 'ce_mlp' else ('lin' if m == 'ce_linear' else '')}\n{r}px"
                                for m, r in cats], fontsize=7)
            ax.set_title(f"{title} — {rs.replace('rs_', '')} resampling", loc="left", fontsize=10)
            ax.grid(axis="x", visible=False)
            if i == 0 and j == 0:  # neutral swatches: colour = method, fill/hatch = condition
                from matplotlib.patches import Patch
                ax.legend(handles=[Patch(facecolor=INK2, edgecolor=INK2, label="anti-aliased"),
                                   Patch(facecolor="white", edgecolor=INK2, hatch="////",
                                         label="aliased (no pre-filter)")], loc="upper right", fontsize=8)
    fig.suptitle("32→16/8→32: aliasing vs blur at the same resolution", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    out = os.path.join(C.RESULTS_DIR, args.tag)
    df = pd.read_csv(os.path.join(out, "metrics.csv"))
    if (df.family == "lp_ideal").any():
        plot_lowpass(df, "lp_ideal", "cutoff radius r (cycles/image; Nyquist = 16)",
                     os.path.join(out, "fig_lowpass_ideal.png"))
        plot_super_vs_leaf(df, os.path.join(out, "fig_super_vs_leaf.png"))
    if (df.family == "lp_gauss").any():
        plot_lowpass(df, "lp_gauss", "Gaussian mask σ (cycles/image)", os.path.join(out, "fig_lowpass_gauss.png"))
    if df.family.str.startswith("rs_").any():
        plot_sampling(df, os.path.join(out, "fig_sampling.png"))
    print(f"[plot] figures in {out}")


if __name__ == "__main__":
    main()
