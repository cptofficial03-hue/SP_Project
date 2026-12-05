"""
Step 1: run the frozen ViT once per (split, condition) and cache the features.

  train / val  : clean only (heads are trained on clean features)
  test         : clean + every corruption in common.get_conditions()

Usage:
  python 01_cache_features.py                                   # default backbone, all conditions
  python 01_cache_features.py --limit 512                       # quick smoke test
  python 01_cache_features.py --only "rs_*"                     # subset of test conditions (fnmatch)
"""
import os
import time
import fnmatch
import argparse

import numpy as np
import torch

import common as C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="edumunozsala/vit_base-224-in21k-ft-cifar100",
                    help="HF ViT checkpoint. Default = paper's CIFAR-100 backbone (already CE fine-tuned on CIFAR-100 "
                         "leaf labels). Generic alternative: google/vit-base-patch16-224-in21k")
    ap.add_argument("--pool", default="cls", choices=["cls", "pooler"],
                    help="cls token; the default checkpoint has no trained pooler weights")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--limit", type=int, default=None, help="use only the first N images of each split (smoke test)")
    ap.add_argument("--only", default="*", help="fnmatch pattern over test condition names")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tag = C.cache_tag(args.backbone, args.pool) + (f"__limit{args.limit}" if args.limit else "")
    out_dir = os.path.join(C.CACHE_DIR, tag, "features")
    os.makedirs(out_dir, exist_ok=True)
    print(f"[cache] tag={tag}  device={dev}")

    hier = C.Hierarchy()
    model = C.FrozenViT(args.backbone, args.pool).to(dev)
    conds = C.get_conditions()

    jobs = [("train", "clean"), ("val", "clean")]
    jobs += [("test", c) for c in conds if fnmatch.fnmatch(c, args.only) or c == "clean"]

    data = {}
    for split, cond in jobs:
        path = os.path.join(out_dir, f"{split}__{cond}.pt")
        if os.path.exists(path) and not args.overwrite:
            print(f"  skip {split}/{cond} (exists)")
            continue
        if split not in data:
            x, y, yc = C.load_cifar100(split)
            if args.limit:  # fixed random subset (splits are ordered by class, so a prefix would be 1-2 classes)
                sel = np.sort(np.random.RandomState(0).permutation(len(y))[:args.limit])
                x, y, yc = x[sel], y[sel], yc[sel]
            if split == "test":
                assert C.check_superclasses_match(hier, y, yc) or args.limit, "tree L4 != CIFAR coarse labels"
            data[split] = (torch.from_numpy(x), torch.from_numpy(y))
        x, y = data[split]
        fn = conds[cond]
        t0 = time.time()
        feats = []
        for i in range(0, len(x), args.batch_size):
            xb = x[i:i + args.batch_size].to(dev).float() / 255.0
            xb = fn(xb)  # corruption at native 32x32 resolution, before the ViT's own resize
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(dev == "cuda")):
                feats.append(model(xb).float().cpu().half())
        feats = torch.cat(feats)
        torch.save({"feats": feats, "labels": y.clone()}, path)
        print(f"  {split:5s} {cond:28s} {tuple(feats.shape)}  {time.time() - t0:5.1f}s")

    C.save_json(dict(backbone=args.backbone, pool=args.pool, limit=args.limit,
                     feat_dim=int(model.model.config.hidden_size)), os.path.join(C.CACHE_DIR, tag, "meta.json"))
    print(f"[cache] done. Next: python 02_train_heads.py --tag {tag}")


if __name__ == "__main__":
    main()
