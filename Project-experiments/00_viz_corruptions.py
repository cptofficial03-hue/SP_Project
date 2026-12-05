"""
Step 0 (sanity check, no model needed): look at the corruptions and quantify the aliasing.

Writes to results/corruptions/
  examples.png        a few test images under each corruption, with log-magnitude spectra
  aliasing_energy.csv for every resampler/factor: energy of (aliased - anti-aliased) relative to the
                      anti-aliased image, i.e. how much false content aliasing injects into the passband
  lowpass_energy.csv  fraction of image energy (DC removed) kept by each low-pass radius

Usage:
  python 00_viz_corruptions.py
"""
import os

import numpy as np
import pandas as pd
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import common as C

SHOW = ["clean", "lp_ideal_r4", "lp_ideal_r8", "lp_gauss_s4",
        "rs_ideal_k2_aa", "rs_ideal_k2_alias", "rs_ideal_k4_aa", "rs_ideal_k4_alias",
        "rs_practical_k4_aa", "rs_practical_k4_alias"]


def spectrum(img):
    g = img.mean(0)  # luminance-ish
    s = torch.fft.fftshift(torch.fft.fft2(g - g.mean())).abs()
    return torch.log1p(s).numpy()


def main():
    out = os.path.join(C.RESULTS_DIR, "corruptions")
    os.makedirs(out, exist_ok=True)
    x, y, _ = C.load_cifar100("test")
    x = torch.from_numpy(x).float() / 255.0
    conds = C.get_conditions()

    # ---- example grid ---------------------------------------------------------------------------------------- #
    idx = [0, 7, 21]
    fig, axes = plt.subplots(2 * len(idx), len(SHOW), figsize=(1.6 * len(SHOW), 3.3 * len(idx)))
    for r, i in enumerate(idx):
        for c, name in enumerate(SHOW):
            img = conds[name](x[i:i + 1])[0]
            axes[2 * r, c].imshow(img.clamp(0, 1).permute(1, 2, 0).numpy(), interpolation="nearest")
            axes[2 * r + 1, c].imshow(spectrum(img), cmap="magma")
            if r == 0:
                axes[0, c].set_title(name.replace("_", "\n", 1), fontsize=7)
    for a in axes.flat:
        a.set_xticks([])
        a.set_yticks([])
    fig.tight_layout()
    fig.savefig(os.path.join(out, "examples.png"), dpi=150)
    plt.close(fig)

    # ---- energy stats over the whole test set ---------------------------------------------------------------- #
    def energy(t):
        t = t - t.mean(dim=(-2, -1), keepdim=True)
        return (t ** 2).sum(dim=(1, 2, 3))

    e_clean = energy(x)
    rows = []
    for name in C.get_conditions():
        if not name.startswith("rs_") or not name.endswith("_alias"):
            continue
        a = conds[name](x)
        b = conds[name[:-5] + "aa"](x)
        ratio = ((a - b) ** 2).sum(dim=(1, 2, 3)) / energy(b)
        info = C.parse_condition(name)
        rows.append(dict(resampler=info["family"], factor=info["factor"], resolution=info["resolution"],
                         alias_to_signal_energy_mean=ratio.mean().item(),
                         alias_to_signal_energy_median=ratio.median().item(),
                         aa_energy_kept=(energy(b) / e_clean).mean().item()))
    pd.DataFrame(rows).to_csv(os.path.join(out, "aliasing_energy.csv"), index=False)
    print(pd.DataFrame(rows).round(4).to_string(index=False))

    rows = []
    for name in conds:
        if name.startswith("lp_"):
            rows.append(dict(condition=name, energy_kept=(energy(conds[name](x)) / e_clean).mean().item()))
    pd.DataFrame(rows).to_csv(os.path.join(out, "lowpass_energy.csv"), index=False)
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    print(f"[viz] wrote {out}")


if __name__ == "__main__":
    main()
