"""
Band-pass sweep (ideas.md #1): where do leaf and superclass cues live in frequency?

A correct top-1 leaf implies a correct superclass, so "keeps the leaf, loses the superclass" cannot be read from
top-1 predictions. Instead two separate tasks are scored on every image:

  super  : 20-way superclass, read natively from the model          (chance 5%)
  within : 5-way leaf, restricted to the TRUE superclass (oracle)   (chance 20%)

Each is turned into chance-corrected retention R = (acc - chance) / (clean acc - chance).
delta = R_within - R_super.  "leaf = high frequency, superclass = low frequency" predicts delta < 0 in low bands
and delta > 0 in high bands.

Needs steps 01 (conditions dc_only, bp_*, hp_*) and 02. Writes to results/<tag>/
  band_metrics.csv   per (method, condition): accuracies, retentions, delta with bootstrap 95% CI over test images
  band_inputs.csv    per condition: share of non-DC image energy kept, contrast gain, pixels outside [0, 1]
  fig_bandpass.png, fig_highpass.png, fig_band_examples.png

Usage:
  python 06_bandpass.py --tag edumunozsala__vit_base-224-in21k-ft-cifar100__cls
"""
import os
import glob
import argparse

import numpy as np
import pandas as pd
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import common as C

CHANCE = {"leaf": 0.01, "super": 0.05, "super_top1": 0.05, "within": 0.2}
STYLE = {
    "ce_linear": dict(color="#257de0", marker="o", label="CE (linear probe)"),
    "ce_mlp": dict(color="#f47230", marker="s", label="CE (same MLP head)"),
    "hiercos": dict(color="#00b894", marker="^", label="Hier-COS"),
}
BAND_CONDS = [f"bp_{lo}_{hi}" for lo, hi in C.BANDS]
HP_CONDS = [f"hp_ideal_r{r}" for r in C.HP_RADII] + [f"hp_gauss_s{s}" for s in C.HP_GAUSS_SIGMAS]


LP_CONDS = [f"lp_ideal_r{r}" for r in C.HP_RADII]  # low-pass complements of the high-pass cutoffs (cached in step 1)


def conditions():
    base = BAND_CONDS + HP_CONDS
    return ["clean", "dc_only"] + LP_CONDS + base + [c + "_cm" for c in base]


def correctness(tag, hier, dev):
    """-> {(method, condition): dict(task -> per-image correctness averaged over seeds)}."""
    H = hier.torch(dev)
    heads = []
    for hf in sorted(glob.glob(os.path.join(C.CACHE_DIR, tag, "heads", "*__seed*.pt"))):
        ck = torch.load(hf, map_location=dev)
        heads.append((ck["method"], ck["seed"], ck["state_dict"]))
    assert heads, "no heads found - run 02_train_heads.py first"
    out = {}
    for c in conditions():
        f, y = C.load_features(tag, "test", c)
        f, y = f.to(dev), y.numpy()
        sup = hier.paths[y, 3]
        siblings = hier.paths[:, 3][None, :] == sup[:, None]  # (N, 100): leaves of each image's true superclass
        assert (siblings.sum(1) == 5).all()
        acc = {}
        for method, seed, sd in heads:
            head = C.build_head(method, f.shape[1], hier, seed).to(dev)
            head.load_state_dict(sd)
            leaf, levels = C.head_scores(method, head, f, H)
            pred = leaf.argmax(1)
            ok = dict(leaf=pred == y,
                      super=levels[3].argmax(1) == sup,
                      super_top1=hier.paths[pred, 3] == sup,
                      within=np.where(siblings, leaf, -np.inf).argmax(1) == y)
            acc.setdefault(method, []).append(np.stack([ok[t] for t in CHANCE]))
        for method, v in acc.items():
            out[method, c] = dict(zip(CHANCE, np.mean(v, axis=0)))
    return out


def summarise(ok, n_boot=2000):
    n = len(next(iter(ok.values()))["leaf"])
    boot = np.random.RandomState(0).randint(0, n, (n_boot, n))
    rows = []
    for (method, c), v in ok.items():
        ref = ok[method, "clean"]
        row = dict(method=method, condition=c, **C.parse_condition(c))
        ret, ret_b = {}, {}
        for t, ch in CHANCE.items():
            row[f"{t}_acc"] = v[t].mean()
            ret[t] = (v[t].mean() - ch) / (ref[t].mean() - ch)
            ret_b[t] = (v[t][boot].mean(1) - ch) / (ref[t][boot].mean(1) - ch)
            row[f"{t}_retained"] = ret[t]
        for sfx, sup in (("", "super"), ("_top1", "super_top1")):
            row["delta" + sfx] = ret["within"] - ret[sup]
            row["delta" + sfx + "_lo"], row["delta" + sfx + "_hi"] = np.percentile(
                ret_b["within"] - ret_b[sup], [2.5, 97.5])
        rows.append(row)
    return pd.DataFrame(rows)


def input_stats(x):
    conds = C.get_conditions()
    ac = lambda t: t - t.mean(dim=(-2, -1), keepdim=True)
    energy = lambda t: ac(t).pow(2).sum(dim=(1, 2, 3))
    e = energy(x)
    rows = []
    for c in conditions():
        y = conds[c](x)
        ey = energy(y)
        rows.append(dict(condition=c, energy_share=(ey / e).mean().item(),
                         rms_ratio_median=(ey / e).sqrt().median().item(),
                         frac_pixels_outside_01=((y < -1e-5) | (y > 1 + 1e-5)).float().mean().item()))
    return pd.DataFrame(rows)


def examples(x, path):
    conds = C.get_conditions()
    names = ["clean", "dc_only"] + BAND_CONDS
    idx = [0, 7, 21]
    fig, axes = plt.subplots(2 * len(idx), len(names), figsize=(1.5 * len(names), 3.1 * len(idx)))
    for j, name in enumerate(names):
        for r, i in enumerate(idx):
            for k, sfx in enumerate(["", "_cm"]):
                n = name if name in ("clean", "dc_only") else name + sfx
                ax = axes[2 * r + k, j]
                ax.imshow(conds[n](x[i:i + 1])[0].clamp(0, 1).permute(1, 2, 0).numpy(), interpolation="nearest")
                ax.set_xticks([])
                ax.set_yticks([])
                if r == 0 and k == 0:
                    ax.set_title(name, fontsize=8)
                if j == 0:
                    ax.set_ylabel("contrast\nmatched" if k else "as filtered", fontsize=7)
    fig.suptitle("Band-pass inputs (each image keeps its mean colour; display clipped to [0, 1])", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _draw(ax, d, conds, col, band=None):
    xs = np.arange(len(conds))
    for k, (m, st) in enumerate(STYLE.items()):
        g = d[d.method == m].set_index("condition").loc[conds]
        off = (k - 1) * 0.08
        if band:
            err = [g[col] - g[band[0]], g[band[1]] - g[col]]
            ax.errorbar(xs + off, g[col], yerr=err, color=st["color"], marker=st["marker"], capsize=2,
                        label=st["label"])
        else:
            ax.plot(xs, g[col], color=st["color"], marker=st["marker"], label=st["label"])
    ax.set_xticks(xs)
    ax.grid(color="#e6e6e6")


def plot(df, conds, labels, xlabel, title, path):
    fig, axes = plt.subplots(2, 4, figsize=(17, 7.5))
    for row, sfx in enumerate(["", "_cm"]):
        names = [c + sfx for c in conds]
        for ax, col, t in zip(axes[row], ["leaf_acc", "super_acc", "within_acc", "delta"],
                              ["Leaf accuracy (100-way)", "Superclass accuracy (20-way)",
                               "Leaf within true superclass (5-way)",
                               "delta = retained(within) − retained(super)"]):
            _draw(ax, df, names, col, ("delta_lo", "delta_hi") if col == "delta" else None)
            if col == "delta":
                ax.axhline(0, color="#191919", lw=1)
            else:
                ch = CHANCE[col[:-4]]
                ax.axhline(ch, color="#666666", lw=1, ls="--")
                ax.set_ylim(0, 1)
            ax.set_xticklabels(labels, fontsize=8)
            ax.set_xlabel(xlabel)
            ax.set_title(f"{t}\n{'contrast matched' if sfx else 'as filtered'}", loc="left", fontsize=10)
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle(title + "  (dashed = chance; bars = 95% bootstrap over test images)", x=0.01, ha="left",
                 fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    hier = C.Hierarchy()
    out = os.path.join(C.RESULTS_DIR, args.tag)
    os.makedirs(out, exist_ok=True)

    df = summarise(correctness(args.tag, hier, dev))
    df.to_csv(os.path.join(out, "band_metrics.csv"), index=False)
    x = torch.from_numpy(C.load_cifar100("test")[0]).float() / 255.0
    stats = input_stats(x)
    stats.to_csv(os.path.join(out, "band_inputs.csv"), index=False)
    examples(x, os.path.join(out, "fig_band_examples.png"))
    plot(df, BAND_CONDS, [f"{lo}–{hi}" for lo, hi in C.BANDS], "band (cycles/image)", "Band-pass sweep",
         os.path.join(out, "fig_bandpass.png"))
    plot(df, [f"hp_ideal_r{r}" for r in C.HP_RADII], [str(r) for r in C.HP_RADII],
         "high-pass cutoff r (keep > r)", "High-pass sweep (ideal)", os.path.join(out, "fig_highpass.png"))

    pd.set_option("display.width", 200)
    cols = ["condition", "leaf_acc", "super_acc", "within_acc", "super_retained", "within_retained",
            "delta", "delta_lo", "delta_hi", "delta_top1"]
    for m in C.METHODS:
        print(f"\n=== {m} ===")
        print(df[df.method == m][cols].round(3).to_string(index=False))
    print("\n=== inputs ===")
    print(stats.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
