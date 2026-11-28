"""
Step 5: test each claim of the hypothesis from the step-3 outputs (and cached CE heads).

Writes to results/<tag>/
  check_hiercos_gap.csv      Hier-COS minus each CE baseline, per condition (mean and 95% CI over paired seeds)
  check_retention.csv        chance-corrected retention of leaf vs superclass accuracy, relative to clean
  check_matched_leaf.csv     resampled images vs low-pass blur AT THE SAME LEAF ACCURACY (interpolated)
  check_posthoc_hops.csv     control: CE probabilities re-ranked with ancestor mass (no retraining)
                             (added after seeing the HOPS gap, so treat it as exploratory)

Usage:
  python 05_check_hypothesis.py --tag edumunozsala__vit_base-224-in21k-ft-cifar100__cls
"""
import os
import glob
import argparse

import numpy as np
import pandas as pd
import torch
from scipy import stats

import common as C

METRICS = ["leaf_acc", "super_acc", "super_kept_given_leaf_wrong", "mistake_severity", "hops"]
CONDS = ["clean", "lp_ideal_r12", "lp_ideal_r8", "lp_ideal_r6", "lp_ideal_r4", "lp_ideal_r2",
         "lp_gauss_s8", "lp_gauss_s4", "lp_gauss_s2",
         "rs_ideal_k2_aa", "rs_ideal_k2_alias", "rs_ideal_k4_aa", "rs_ideal_k4_alias"]


def hiercos_gap(df):
    rows = []
    for c in CONDS:
        d = df[df.condition == c]
        for base in ["ce_linear", "ce_mlp"]:
            for m in METRICS:
                p = d.pivot(index="seed", columns="method", values=m)
                diff = (p["hiercos"] - p[base]).values
                n = len(diff)
                half = stats.t.ppf(0.975, n - 1) * diff.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
                rows.append(dict(condition=c, baseline=base, metric=m, diff=diff.mean(), ci95=half))
    return pd.DataFrame(rows)


def retention(df):
    g = df.groupby(["method", "condition"])[["leaf_acc", "super_acc"]].mean()
    rows = []
    for method in C.METHODS:
        x = g.loc[method]
        for c in CONDS:
            rows.append(dict(method=method, condition=c,
                             leaf_retained=(x.leaf_acc[c] - 0.01) / (x.leaf_acc["clean"] - 0.01),
                             super_retained=(x.super_acc[c] - 0.05) / (x.super_acc["clean"] - 0.05)))
    return pd.DataFrame(rows)


def matched_leaf(df):
    g = df.groupby(["method", "condition"])[["leaf_acc", "super_acc", "mistake_severity"]].mean()
    rows = []
    for method in C.METHODS:
        x = g.loc[method]
        for fam in ["lp_ideal", "lp_gauss"]:
            blur = x[x.index.str.startswith(fam) | (x.index == "clean")].sort_values("leaf_acc")
            for c in x.index[x.index.str.startswith("rs_")]:
                r = x.loc[c]
                rows.append(dict(
                    method=method, condition=c, blur_reference=fam, leaf_acc=r.leaf_acc,
                    d_super_acc=r.super_acc - np.interp(r.leaf_acc, blur.leaf_acc, blur.super_acc),
                    d_mistake_severity=r.mistake_severity
                    - np.interp(r.leaf_acc, blur.leaf_acc, blur.mistake_severity)))
    return pd.DataFrame(rows)


def posthoc_hops(tag, df):
    """CE leaf score := sum_l w_l * P(level-l ancestor), same path weights as the Hier-COS target."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    hier = C.Hierarchy()
    H = hier.torch(dev)
    hops = C.HOPS(hier.dist)
    rows = []
    for c in ["clean", "lp_ideal_r8", "lp_ideal_r4", "lp_ideal_r2"]:
        f, y = C.load_features(tag, "test", c)
        f, y = f.to(dev), y.numpy()
        for method in ["ce_linear", "ce_mlp"]:
            for hf in sorted(glob.glob(os.path.join(C.CACHE_DIR, tag, "heads", f"{method}__seed*.pt"))):
                ck = torch.load(hf, map_location=dev)
                head = C.build_head(method, f.shape[1], hier, ck["seed"]).to(dev)
                head.load_state_dict(ck["state_dict"])
                p, levels = C.head_scores(method, head, f, H)
                score = hier.path_weights[4] * p
                for l in range(4):
                    score = score + hier.path_weights[l] * levels[l][:, hier.paths[:, l]]
                pred = score.argmax(1)
                wrong = pred != y
                rows.append(dict(condition=c, method=method + "+posthoc", seed=ck["seed"],
                                 leaf_acc=(~wrong).mean(), super_acc=(hier.paths[pred, 3] == hier.paths[y, 3]).mean(),
                                 mistake_severity=hier.dist[pred, y][wrong].mean(), hops=hops(score, y).mean()))
    post = pd.DataFrame(rows)
    cols = ["leaf_acc", "super_acc", "mistake_severity", "hops"]
    base = df[df.condition.isin(post.condition.unique())]
    both = pd.concat([base[["condition", "method", "seed"] + cols], post])
    return both.groupby(["condition", "method"])[cols].mean().reset_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    out = os.path.join(C.RESULTS_DIR, args.tag)
    df = pd.read_csv(os.path.join(out, "metrics.csv"))
    tables = {"check_hiercos_gap": hiercos_gap(df), "check_retention": retention(df),
              "check_matched_leaf": matched_leaf(df), "check_posthoc_hops": posthoc_hops(args.tag, df)}
    pd.set_option("display.width", 200)
    for name, t in tables.items():
        t.to_csv(os.path.join(out, name + ".csv"), index=False)
        print(f"\n=== {name} ===")
        if name == "check_hiercos_gap":
            t = t[t.condition.isin(["clean", "lp_ideal_r8", "lp_ideal_r4", "lp_ideal_r2", "lp_gauss_s2",
                                    "rs_ideal_k2_alias"])]
        if name == "check_retention":
            t = t[t.method == "hiercos"]
        if name == "check_matched_leaf":
            t = t[t.method == "hiercos"]
        print(t.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
