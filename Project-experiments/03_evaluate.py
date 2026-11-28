"""
Step 3: evaluate every trained head on every cached test condition.

Writes to results/<tag>/
  metrics.csv           one row per (method, seed, condition)
  metrics_summary.csv   mean / std over seeds
  aliasing_tests.csv    paired test per (method, seed, resampler, factor):
                        does aliasing cause more cross-superclass mistakes than blur at the same resolution?
                        McNemar exact test on per-image "top-1 in wrong superclass", same images, same head.

Usage:
  python 03_evaluate.py --tag google__vit-base-patch16-224-in21k__cls
"""
import os
import glob
import argparse

import numpy as np
import pandas as pd
import torch
from scipy.stats import binomtest

import common as C


def mcnemar(a_wrong, b_wrong):
    """a_wrong, b_wrong: bool arrays over the same images. Returns (n_a_only, n_b_only, p two-sided exact)."""
    a_only = int((a_wrong & ~b_wrong).sum())
    b_only = int((~a_wrong & b_wrong).sum())
    n = a_only + b_only
    p = binomtest(b_only, n, 0.5).pvalue if n > 0 else 1.0
    return a_only, b_only, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    hier = C.Hierarchy()
    H = hier.torch(dev)
    hops = C.HOPS(hier.dist)
    meta_feat_dim = C.load_features(args.tag, "test", "clean")[0].shape[1]

    feat_files = sorted(glob.glob(os.path.join(C.CACHE_DIR, args.tag, "features", "test__*.pt")))
    conditions = [os.path.basename(f)[len("test__"):-3] for f in feat_files]
    head_files = sorted(glob.glob(os.path.join(C.CACHE_DIR, args.tag, "heads", "*__seed*.pt")))
    assert head_files, "no heads found - run 02_train_heads.py first"
    print(f"[eval] {len(head_files)} heads x {len(conditions)} conditions")

    test = {}
    for c in conditions:
        f, y = C.load_features(args.tag, "test", c)
        test[c] = (f.to(dev), y.numpy())

    rows, super_wrong, preds = [], {}, {}
    for hf in head_files:
        ck = torch.load(hf, map_location=dev)
        method, seed = ck["method"], ck["seed"]
        head = C.build_head(method, meta_feat_dim, hier, seed).to(dev)
        head.load_state_dict(ck["state_dict"])
        for c in conditions:
            f, y = test[c]
            leaf, levels = C.head_scores(method, head, f, H)
            m, pred = C.compute_metrics(leaf, levels, y, hier, hops)
            rows.append(dict(method=method, seed=seed, condition=c, **C.parse_condition(c), **m))
            super_wrong[(method, seed, c)] = hier.paths[pred, 3] != hier.paths[y, 3]
            preds[(method, seed, c)] = (pred, y)
        print(f"  {method:10s} seed {seed}: clean leaf {[r for r in rows if r['method'] == method and r['seed'] == seed and r['condition'] == 'clean'][0]['leaf_acc']:.4f}")

    out_dir = os.path.join(C.RESULTS_DIR, args.tag)
    os.makedirs(out_dir, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "metrics.csv"), index=False)

    metric_cols = [c for c in df.columns if c not in
                   ("method", "seed", "condition", "family", "param", "factor", "resolution", "antialias")]
    summ = df.groupby(["method", "condition"])[metric_cols].agg(["mean", "std"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ.to_csv(os.path.join(out_dir, "metrics_summary.csv"))

    # ---- paired aliasing tests ---------------------------------------------------------------------------- #
    tests = []
    for (method, seed, c), sw_alias in super_wrong.items():
        if not (c.startswith("rs_") and c.endswith("_alias")):
            continue
        c_aa = c[:-len("alias")] + "aa"
        if (method, seed, c_aa) not in super_wrong:
            continue
        sw_aa = super_wrong[(method, seed, c_aa)]
        aa_only, alias_only, p = mcnemar(sw_aa, sw_alias)
        pa, y = preds[(method, seed, c)]
        pb, _ = preds[(method, seed, c_aa)]
        wa, wb = pa != y, pb != y
        info = C.parse_condition(c)
        tests.append(dict(
            method=method, seed=seed, resampler=info["family"], factor=info["factor"],
            resolution=info["resolution"],
            leaf_err_aa=wb.mean(), leaf_err_alias=wa.mean(),
            cross_super_err_aa=sw_aa.mean(), cross_super_err_alias=sw_alias.mean(),
            # severity conditional on being wrong: isolates "worse mistakes" from "more mistakes"
            super_wrong_given_leaf_wrong_aa=sw_aa[wb].mean() if wb.any() else np.nan,
            super_wrong_given_leaf_wrong_alias=sw_alias[wa].mean() if wa.any() else np.nan,
            ms_aa=hier.dist[pb, y][wb].mean() if wb.any() else np.nan,
            ms_alias=hier.dist[pa, y][wa].mean() if wa.any() else np.nan,
            n_super_wrong_only_aa=aa_only, n_super_wrong_only_alias=alias_only, mcnemar_p=p,
        ))
    tdf = pd.DataFrame(tests).sort_values(["resampler", "factor", "method", "seed"])
    tdf.to_csv(os.path.join(out_dir, "aliasing_tests.csv"), index=False)

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)
    show = ["leaf_acc", "super_acc", "super_kept_given_leaf_wrong", "mistake_severity", "hops"]
    print("\n=== mean over seeds (selected) ===")
    print(df.groupby(["condition", "method"])[show].mean().round(4).to_string())
    print("\n=== aliasing vs anti-aliasing (mean over seeds) ===")
    print(tdf.groupby(["resampler", "factor", "method"]).mean(numeric_only=True)
          .drop(columns=["seed", "resolution"]).round(4).to_string())
    print(f"\n[eval] wrote {out_dir}. Next: python 04_plot.py --tag {args.tag}")


if __name__ == "__main__":
    main()
