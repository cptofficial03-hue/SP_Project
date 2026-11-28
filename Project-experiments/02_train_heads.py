"""
Step 2: train heads on CLEAN cached train features.

  ce_linear : linear probe 768 -> 100 with CE (paper's ViT CE baseline)
  ce_mlp    : same transformation module as Hier-COS + linear 134 -> 100 with CE (capacity-matched control)
  hiercos   : transformation module + fixed orthogonal layer, KL(path-weighted target) + alpha * L_aux

Optimiser follows the repo's CIFAR recipe: SGD(momentum 0.9, wd 5e-4), cosine LR from 0.1.

Usage:
  python 02_train_heads.py --tag google__vit-base-patch16-224-in21k__cls --seeds 0 1 2 3 4
"""
import os
import argparse

import numpy as np
import torch
import torch.nn.functional as F

import common as C


def train_one(method, seed, tr, va, hier, H, args, dev):
    torch.manual_seed(seed)
    np.random.seed(seed)
    xtr, ytr = tr
    head = C.build_head(method, xtr.shape[1], hier, seed).to(dev)
    opt = torch.optim.SGD(head.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.wd)
    n = xtr.shape[0]
    steps_per_epoch = n // args.batch_size
    for ep in range(args.epochs):
        lr = args.lr / 2 * (np.cos(np.pi * ep / args.epochs) + 1)  # repo: cosine_anneal_schedule
        for g in opt.param_groups:
            g["lr"] = lr
        head.train()
        perm = torch.randperm(n, device=dev)
        tot = 0.0
        for s in range(steps_per_epoch):
            idx = perm[s * args.batch_size:(s + 1) * args.batch_size]
            f, y = xtr[idx], ytr[idx]
            out = head(f)
            loss = C.hiercos_loss(out, y, H, args.alpha) if method == "hiercos" else F.cross_entropy(out, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.item()
        if ep == args.epochs - 1 or (ep + 1) % max(1, args.epochs // 5) == 0:
            leaf, _ = C.head_scores(method, head, va[0], H)
            acc = (leaf.argmax(1) == va[1].cpu().numpy()).mean()
            print(f"    [{method} s{seed}] ep {ep + 1:3d}  loss {tot / steps_per_epoch:.4f}  val leaf acc {acc:.4f}")
    return head, float(acc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="cache tag printed by 01_cache_features.py")
    ap.add_argument("--methods", nargs="+", default=C.METHODS, choices=C.METHODS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--wd", type=float, default=5e-4)
    ap.add_argument("--alpha", type=float, default=0.05, help="L_aux weight (repo uses 0.05 for CIFAR-100)")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    hier = C.Hierarchy()
    H = hier.torch(dev)
    tr = [t.to(dev) for t in C.load_features(args.tag, "train")]
    va = [t.to(dev) for t in C.load_features(args.tag, "val")]
    print(f"[train] tag={args.tag} train {tuple(tr[0].shape)} val {tuple(va[0].shape)}")

    head_dir = os.path.join(C.CACHE_DIR, args.tag, "heads")
    os.makedirs(head_dir, exist_ok=True)
    summary = {}
    for method in args.methods:
        for seed in args.seeds:
            head, acc = train_one(method, seed, tr, va, hier, H, args, dev)
            torch.save({"state_dict": head.state_dict(), "method": method, "seed": seed, "args": vars(args)},
                       os.path.join(head_dir, f"{method}__seed{seed}.pt"))
            summary[f"{method}__seed{seed}"] = acc
    C.save_json(summary, os.path.join(head_dir, "val_leaf_acc.json"))
    print(f"[train] done. Next: python 03_evaluate.py --tag {args.tag}")


if __name__ == "__main__":
    main()
