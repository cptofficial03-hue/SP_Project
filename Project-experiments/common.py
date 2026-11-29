"""
Shared code for the "sampling & frequency content" experiment on CIFAR-100.

Contents
  * Hierarchy      - the 5-level CIFAR-100 tree (2/4/8/20/100 nodes, 134 total) used by the paper,
                     LCA distances, Hier-COS subspace memberships, HOPS ranking.
  * CIFAR-100 I/O  - raw pickle loader (no torchvision needed), paper's train/val split.
  * Corruptions    - FFT low-pass (ideal / Gaussian) and 32->16/8->32 resampling with/without anti-aliasing.
  * Heads          - Hier-COS head (BN + narrow residual transformation + fixed orthogonal layer),
                     CE baselines (linear probe, same-capacity MLP).
  * Loss + metrics - Hier-COS loss (KL to path-weighted target + L_aux), leaf/level accuracy,
                     mistake severity, HOPS, FPA.

Everything mirrors the official repo (../util/hiercos_construction.py, ../util/arch/*,
"Code for Analysis (HOPS, FPA, Tree).ipynb") but is re-written to run on cached backbone features.
"""
import os
import sys
import json
import pickle
import tarfile
import hashlib
import urllib.request

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(ROOT)
DATA_DIR = os.path.join(ROOT, "data")
CACHE_DIR = os.path.join(ROOT, "cache")
RESULTS_DIR = os.path.join(ROOT, "results")

LEVEL_NAMES = ["L1", "L2", "L3", "L4", "L5"]  # L4 = the 20 CIFAR superclasses, L5 = 100 leaves
METHODS = ["ce_linear", "ce_mlp", "hiercos"]


# ----------------------------------------------------------------------------------------------------------------- #
# Hierarchy
# ----------------------------------------------------------------------------------------------------------------- #
class Hierarchy:
    """Top-down class paths, defaulting to the paper's five-level CIFAR-100 tree."""

    def __init__(self, paths=None):
        if paths is None:
            sys.path.insert(0, REPO)
            from _cifar100.cifar100_get_tree_target_level5 import trees  # rows: [leaf, L4, L3, L2, L1]
            paths = np.asarray(trees)[:, ::-1]
        self.paths = np.ascontiguousarray(paths, dtype=np.int64)
        n_classes, self.n_levels = self.paths.shape
        if not np.array_equal(self.paths[:, -1], np.arange(n_classes)):
            raise ValueError("Hierarchy rows must be in leaf-index order")
        self.level_sizes = [len(np.unique(col)) for col in self.paths.T]
        for column, size in zip(self.paths.T, self.level_sizes):
            if not np.array_equal(np.unique(column), np.arange(size)):
                raise ValueError("Hierarchy node indices must be contiguous within each level")
        self.offsets = np.concatenate([[0], np.cumsum(self.level_sizes)[:-1]])
        self.n_nodes = int(sum(self.level_sizes))  # 134 = dimension of Hier-COS space
        self.node_ids = self.paths + self.offsets[None, :]  # (100, 5) global node id per level
        self.level_node_ids = [np.arange(o, o + s) for o, s in zip(self.offsets, self.level_sizes)]

        # LCA height distance between leaves (0 = same class, 5 = only root in common)
        same = self.paths[:, None, :] == self.paths[None, :, :]  # (100, 100, 5)
        prefix = np.cumprod(same, axis=2).sum(2)  # number of shared top-down levels
        self.dist = (self.n_levels - prefix).astype(np.int64)

        # Leaf subspace = ancestors + leaf node (leaves have no descendants)
        self.leaf_membership = np.zeros((n_classes, self.n_nodes), np.float32)
        for c in range(n_classes):
            self.leaf_membership[c, self.node_ids[c]] = 1.0
        # Level-l node subspace = ancestors + node + all descendants (fa=True, fd=True in the repo)
        self.level_membership = []
        for l in range(self.n_levels):
            m = np.zeros((self.level_sizes[l], self.n_nodes), np.float32)
            for c in range(n_classes):
                m[self.paths[c, l], self.node_ids[c]] = 1.0
            self.level_membership.append(m)
        # Leaf -> node aggregation matrix for summing CE probabilities into level nodes
        self.leaf_to_level = [np.eye(size, dtype=np.float32)[col] for col, size in zip(self.paths.T, self.level_sizes)]

        # Path-weighted target: w_l ∝ exp(1/(h+1-l)), squared & normalised to sum 1 (repo: node_prob_distribution)
        arr = np.arange(self.n_levels, 0, -1)
        w = np.exp(1.0 / arr)
        self.path_weights = np.square(w / np.linalg.norm(w)).astype(np.float32)

    def torch(self, device):
        """Device copies of the arrays the loss / scoring functions need."""
        g = lambda a, dt=torch.float32: torch.as_tensor(a, dtype=dt, device=device)
        return dict(
            paths=g(self.paths, torch.long),
            node_ids=g(self.node_ids, torch.long),
            level_node_ids=[g(i, torch.long) for i in self.level_node_ids],
            leaf_membership=g(self.leaf_membership),
            level_membership=[g(m) for m in self.level_membership],
            leaf_to_level=[g(m) for m in self.leaf_to_level],
            path_weights=g(self.path_weights),
            level_sizes=self.level_sizes,
        )


# ----------------------------------------------------------------------------------------------------------------- #
# CIFAR-100 (raw python pickle; avoids a torchvision dependency)
# ----------------------------------------------------------------------------------------------------------------- #
CIFAR_URL = "https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz"
CIFAR_MD5 = "eb9058c3a382ffc7106e4002c42a8d85"


def _ensure_cifar(data_dir=DATA_DIR):
    folder = os.path.join(data_dir, "cifar-100-python")
    if os.path.isdir(folder):
        return folder
    os.makedirs(data_dir, exist_ok=True)
    tgz = os.path.join(data_dir, "cifar-100-python.tar.gz")
    if not os.path.exists(tgz):
        print(f"Downloading CIFAR-100 to {tgz} ...")
        urllib.request.urlretrieve(CIFAR_URL, tgz)
    md5 = hashlib.md5(open(tgz, "rb").read()).hexdigest()
    if md5 != CIFAR_MD5:
        raise RuntimeError(f"CIFAR-100 archive checksum mismatch ({md5}); delete {tgz} and retry.")
    with tarfile.open(tgz) as tf:
        tf.extractall(data_dir, filter="data")
    return folder


def load_cifar100(split):
    """split in {'train', 'val', 'test'} -> (uint8 images N x 3 x 32 x 32, fine labels, coarse labels).

    train/val follow the paper's split (../util/data_loader.py): the last 50 images of each class are val.
    """
    folder = _ensure_cifar()
    fname = "test" if split == "test" else "train"
    with open(os.path.join(folder, fname), "rb") as f:
        d = pickle.load(f, encoding="bytes")
    x = d[b"data"].reshape(-1, 3, 32, 32)
    y = np.array(d[b"fine_labels"], dtype=np.int64)
    yc = np.array(d[b"coarse_labels"], dtype=np.int64)
    if split in ("train", "val"):
        tr, va = [], []
        for c in range(100):
            idx = np.where(y == c)[0]
            tr.extend(idx[:-50])
            va.extend(idx[-50:])
        idx = np.array(tr if split == "train" else va)
        x, y, yc = x[idx], y[idx], yc[idx]
    return x, y, yc


def check_superclasses_match(hier, y, yc):
    """The tree's L4 level should be exactly CIFAR's 20 coarse labels (up to renaming)."""
    l4 = hier.paths[y, 3]
    pairs = set(zip(l4.tolist(), yc.tolist()))
    ok = len(pairs) == 20 and len({a for a, _ in pairs}) == 20 and len({b for _, b in pairs}) == 20
    return ok


# ----------------------------------------------------------------------------------------------------------------- #
# Corruptions (operate on float images in [0, 1], shape B x 3 x N x N; all linear, no clipping)
# ----------------------------------------------------------------------------------------------------------------- #
def _freq_grid(n, device):
    f = torch.fft.fftfreq(n, d=1.0 / n).to(device)  # integer cycles/image in [-n/2, n/2)
    fy, fx = torch.meshgrid(f, f, indexing="ij")
    return fy, fx


def lowpass_ideal(x, r):
    """Keep frequencies with sqrt(fx^2 + fy^2) <= r (cycles per image). r >= 16*sqrt(2) is the identity."""
    fy, fx = _freq_grid(x.shape[-1], x.device)
    mask = ((fx ** 2 + fy ** 2) <= r ** 2).to(x.dtype)
    return torch.fft.ifft2(torch.fft.fft2(x) * mask).real


def lowpass_gauss(x, s):
    """Gaussian frequency mask exp(-|f|^2 / (2 s^2)); no ringing, unlike the ideal mask."""
    fy, fx = _freq_grid(x.shape[-1], x.device)
    mask = torch.exp(-(fx ** 2 + fy ** 2) / (2.0 * s ** 2)).to(x.dtype)
    return torch.fft.ifft2(torch.fft.fft2(x) * mask).real


def _apply_keep_dc(x, mask):
    """Multiply the spectrum by `mask`, always keeping DC (each image's own mean colour)."""
    mask = mask.clone()
    mask[0, 0] = 1.0
    return torch.fft.ifft2(torch.fft.fft2(x) * mask).real


def bandpass_ideal(x, lo, hi):
    """Annulus lo < sqrt(fx^2 + fy^2) <= hi (cycles/image) + DC."""
    fy, fx = _freq_grid(x.shape[-1], x.device)
    f2 = fx ** 2 + fy ** 2
    return _apply_keep_dc(x, ((f2 > lo ** 2) & (f2 <= hi ** 2)).to(x.dtype))


def highpass_ideal(x, r):
    """Keep sqrt(fx^2 + fy^2) > r + DC: the complement of lowpass_ideal(x, r)."""
    fy, fx = _freq_grid(x.shape[-1], x.device)
    return _apply_keep_dc(x, ((fx ** 2 + fy ** 2) > r ** 2).to(x.dtype))


def highpass_gauss(x, s):
    """1 - Gaussian mask, + DC. Ringing-free control for highpass_ideal."""
    fy, fx = _freq_grid(x.shape[-1], x.device)
    return _apply_keep_dc(x, (1.0 - torch.exp(-(fx ** 2 + fy ** 2) / (2.0 * s ** 2))).to(x.dtype))


def match_contrast(y, x):
    """Rescale the non-DC part of y (one gain per image) to the RMS of x's non-DC part. No clipping."""
    mean = lambda t: t.mean(dim=(-2, -1), keepdim=True)
    ac_x, ac_y = x - mean(x), y - mean(y)
    rms = lambda t: t.pow(2).mean(dim=(1, 2, 3), keepdim=True).sqrt()
    return mean(y) + ac_y * (rms(ac_x) / rms(ac_y).clamp_min(1e-8))


def _box_mask(n, k, device, dtype):
    fy, fx = _freq_grid(n, device)
    c = n / (2.0 * k)  # new Nyquist after downsampling by k (Nyquist bin itself dropped)
    return ((fx.abs() < c) & (fy.abs() < c)).to(dtype)


def resample_ideal(x, k, antialias):
    """Ideal (sinc) 32 -> 32/k -> 32 pipeline, done in the frequency domain.

    anti-aliased : band-limit to the new Nyquist, sample, ideal reconstruction  == pure square low-pass
    aliased      : sample with no pre-filter (zero-insertion keeps the folded spectrum), ideal reconstruction
    Both outputs have the SAME passband; they differ only by the aliased energy folded into it.
    """
    n = x.shape[-1]
    if antialias:
        y = x
    else:
        y = torch.zeros_like(x)
        y[..., ::k, ::k] = x[..., ::k, ::k] * (k * k)
    return torch.fft.ifft2(torch.fft.fft2(y) * _box_mask(n, k, x.device, x.dtype)).real


def resample_practical(x, k, antialias):
    """What libraries do: bilinear (+antialias box/triangle filter) down, bilinear up.
    aliased = plain decimation (pick one pixel per k x k block, offset k//2 to stay <=0.5px from the block centre)."""
    n = x.shape[-1]
    if antialias:
        d = F.interpolate(x, size=n // k, mode="bilinear", antialias=True, align_corners=False)
    else:
        d = x[..., k // 2::k, k // 2::k]
    return F.interpolate(d, size=n, mode="bilinear", align_corners=False)


LP_RADII = [1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 20]
GAUSS_SIGMAS = [1, 2, 3, 4, 6, 8, 12]
FACTORS = [2, 4]  # 32 -> 16 and 32 -> 8
# disjoint annuli that cover every non-DC bin of a 32x32 spectrum (the corners reach 16*sqrt(2) = 22.6)
BANDS = [(0, 2), (2, 4), (4, 8), (8, 12), (12, 16), (16, 23)]
HP_RADII = [2, 4, 6, 8, 12]
HP_GAUSS_SIGMAS = [2, 4, 8]


def get_conditions():
    """name -> function(x). 'clean' plus every corruption used in the experiment."""
    conds = {"clean": lambda x: x}
    for r in LP_RADII:
        conds[f"lp_ideal_r{r}"] = (lambda r: lambda x: lowpass_ideal(x, r))(r)
    for s in GAUSS_SIGMAS:
        conds[f"lp_gauss_s{s}"] = (lambda s: lambda x: lowpass_gauss(x, s))(s)
    for k in FACTORS:
        for name, fn in (("ideal", resample_ideal), ("practical", resample_practical)):
            for aa in (True, False):
                tag = "aa" if aa else "alias"
                conds[f"rs_{name}_k{k}_{tag}"] = (lambda fn, k, aa: lambda x: fn(x, k, aa))(fn, k, aa)
    # band-pass sweep (ideas.md #1); "_cm" = same filter, contrast restored to the clean image's
    conds["dc_only"] = lambda x: highpass_ideal(x, 23)
    filters = {f"bp_{lo}_{hi}": (lambda lo, hi: lambda x: bandpass_ideal(x, lo, hi))(lo, hi) for lo, hi in BANDS}
    filters.update({f"hp_ideal_r{r}": (lambda r: lambda x: highpass_ideal(x, r))(r) for r in HP_RADII})
    filters.update({f"hp_gauss_s{s}": (lambda s: lambda x: highpass_gauss(x, s))(s) for s in HP_GAUSS_SIGMAS})
    for name, fn in filters.items():
        conds[name] = fn
        conds[f"{name}_cm"] = (lambda fn: lambda x: match_contrast(fn(x), x))(fn)
    return conds


def parse_condition(name):
    """'lp_ideal_r8' -> dict(family='lp_ideal', param=8) etc."""
    if name == "clean":
        return dict(family="clean", param=None)
    if name == "dc_only":
        return dict(family="dc_only", param=None)
    if name.startswith(("bp_", "hp_")):
        cm = name.endswith("_cm")
        base = name[:-3] if cm else name
        suffix = "_cm" if cm else ""
        if base.startswith("bp_"):
            _, lo, hi = base.split("_")
            return dict(family="bp" + suffix, param=(int(lo) + int(hi)) / 2)
        fam, p = base.rsplit("_", 1)
        return dict(family=fam + suffix, param=float(p[1:]))
    if name.startswith("lp_"):
        fam, p = name.rsplit("_", 1)
        return dict(family=fam, param=float(p[1:]))
    _, rs, k, tag = name.split("_")
    return dict(family=f"rs_{rs}", factor=int(k[1:]), resolution=32 // int(k[1:]), antialias=(tag == "aa"))


# ----------------------------------------------------------------------------------------------------------------- #
# Backbone
# ----------------------------------------------------------------------------------------------------------------- #
def cache_tag(backbone, pool):
    return backbone.replace("/", "__") + f"__{pool}"


class FrozenViT(nn.Module):
    """HF ViT; images (B,3,32,32) in [0,1] are bilinearly upsampled to 224 and normalised inside."""

    def __init__(self, name, pool="cls"):
        super().__init__()
        from transformers import ViTModel, AutoImageProcessor
        self.model = ViTModel.from_pretrained(name).eval()
        try:
            proc = AutoImageProcessor.from_pretrained(name)
            mean, std, size = proc.image_mean, proc.image_std, proc.size.get("height", 224)
        except Exception:
            mean, std, size = [0.5] * 3, [0.5] * 3, 224
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))
        self.size, self.pool = size, pool
        for p in self.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def forward(self, x):
        x = F.interpolate(x, size=self.size, mode="bilinear", align_corners=False)
        x = (x - self.mean) / self.std
        out = self.model(pixel_values=x)
        if self.pool == "pooler" and out.pooler_output is not None:
            return out.pooler_output
        return out.last_hidden_state[:, 0]


def load_features(tag, split, condition="clean"):
    d = torch.load(os.path.join(CACHE_DIR, tag, "features", f"{split}__{condition}.pt"))
    return d["feats"].float(), d["labels"].long()


# ----------------------------------------------------------------------------------------------------------------- #
# Heads (copied from ../util/arch/HAF_resnet.py and ../util/arch/custom_vit.py)
# ----------------------------------------------------------------------------------------------------------------- #
class PointResidualTransformationLayer(nn.Module):
    def __init__(self, cin, chid, cout):
        super().__init__()
        self.linear1 = nn.Linear(cin, chid, bias=False)
        self.bn1 = nn.BatchNorm1d(chid)
        self.act1 = nn.PReLU(chid)
        self.linear2 = nn.Linear(chid, cout, bias=False)
        self.bn2 = nn.BatchNorm1d(cout)
        self.act2 = nn.PReLU(cout)
        self.residual = nn.Identity() if cin == cout else nn.Linear(cin, cout, bias=False)

    def forward(self, x):
        return self.act2(self.bn2(self.linear2(self.act1(self.bn1(self.linear1(x)))))) + self.residual(x)


class TransformationHead(nn.Module):
    """BN(feat) -> two point-residual layers -> n-dim.  5 Linear layers in total, BN + PReLU (paper)."""

    def __init__(self, feat_dim, n):
        super().__init__()
        self.bn = nn.BatchNorm1d(feat_dim)
        self.l1 = PointResidualTransformationLayer(feat_dim, n, n)
        self.l2 = PointResidualTransformationLayer(n, n, n)

    def forward(self, f):
        return self.l2(self.l1(self.bn(f)))


class HierCOSHead(nn.Module):
    """Transformation module + fixed random orthogonal final layer (repo: haf_cls_weights = orthonormal basis)."""

    def __init__(self, feat_dim, hier, seed):
        super().__init__()
        n = hier.n_nodes
        self.transform = TransformationHead(feat_dim, n)
        rng = np.random.RandomState(seed)
        u, _, vt = np.linalg.svd(rng.randn(n, n))
        self.register_buffer("W", torch.tensor(u @ vt, dtype=torch.float32))  # frozen, bias = 0

    def forward(self, f):
        return self.transform(f) @ self.W.t()  # z in R^134; coordinate i <-> tree node i


class CEHead(nn.Module):
    def __init__(self, feat_dim, hier, mlp):
        super().__init__()
        self.transform = TransformationHead(feat_dim, hier.n_nodes) if mlp else nn.Identity()
        self.fc = nn.Linear(hier.n_nodes if mlp else feat_dim, hier.level_sizes[-1])

    def forward(self, f):
        return self.fc(self.transform(f))


def build_head(method, feat_dim, hier, seed):
    if method == "hiercos":
        return HierCOSHead(feat_dim, hier, seed)
    if method == "ce_mlp":
        return CEHead(feat_dim, hier, mlp=True)
    if method == "ce_linear":
        return CEHead(feat_dim, hier, mlp=False)
    raise ValueError(method)


# ----------------------------------------------------------------------------------------------------------------- #
# Hier-COS loss and scoring (repo: HierCOS_Loss, get_distances with identity basis)
# ----------------------------------------------------------------------------------------------------------------- #
def hiercos_loss(z, y, H, alpha):
    B = z.shape[0]
    target = torch.zeros_like(z)
    target.scatter_(1, H["node_ids"][y], H["path_weights"].expand(B, -1))  # w_l on the true node of each level
    l_kl = F.kl_div(F.log_softmax(z.abs(), dim=1), target, reduction="batchmean")
    l_aux = 0.0
    for l, idx in enumerate(H["level_node_ids"]):
        p = z[:, idx].abs()
        cos = p / p.norm(dim=1, keepdim=True).clamp_min(1e-12)
        onehot = F.one_hot(H["paths"][y, l], H["level_sizes"][l]).float()
        l_aux = l_aux + (onehot - cos).abs().sum(1).mean()
    return l_kl + alpha * l_aux


def subspace_scores(z, membership):
    """||P_S z|| for every subspace S, where membership is (n_subspaces, 134) 0/1 over the identity basis."""
    return torch.sqrt((z ** 2) @ membership.t() + 1e-12)


@torch.no_grad()
def head_scores(method, head, feats, H, batch=4096):
    """Return leaf scores and native scores for each ancestor level as NumPy arrays."""
    head.eval()
    levels = [[] for _ in H["level_sizes"][:-1]]
    leaf = []
    for i in range(0, feats.shape[0], batch):
        out = head(feats[i:i + batch])
        if method == "hiercos":
            leaf.append(subspace_scores(out, H["leaf_membership"]))
            for l in range(len(levels)):
                levels[l].append(subspace_scores(out, H["level_membership"][l]))
        else:
            p = out.softmax(1)
            leaf.append(p)
            for l in range(len(levels)):
                levels[l].append(p @ H["leaf_to_level"][l])
    return torch.cat(leaf).cpu().numpy(), [torch.cat(v).cpu().numpy() for v in levels]


def train_one(method, seed, tr, va, hier, H, args, dev):
    torch.manual_seed(seed)
    np.random.seed(seed)
    xtr, ytr = tr
    head = build_head(method, xtr.shape[1], hier, seed).to(dev)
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
            loss = hiercos_loss(out, y, H, args.alpha) if method == "hiercos" else F.cross_entropy(out, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.item()
        if ep == args.epochs - 1 or (ep + 1) % max(1, args.epochs // 5) == 0:
            leaf, _ = head_scores(method, head, va[0], H)
            acc = (leaf.argmax(1) == va[1].cpu().numpy()).mean()
            print(f"    [{method} s{seed}] ep {ep + 1:3d}  loss {tot / steps_per_epoch:.4f}  val leaf acc {acc:.4f}")
    return head, float(acc)


# ----------------------------------------------------------------------------------------------------------------- #
# Metrics
# ----------------------------------------------------------------------------------------------------------------- #
def _generate_weights(A):
    """Verbatim from the HOPS notebook (cell 23)."""
    B = []
    for row in A:
        unique_values = np.unique(row)
        B_row = np.zeros_like(row, dtype=float)
        for i, value in enumerate(unique_values):
            indices = np.where(row == value)[0]
            if i == 0:
                next_value = 0.0
            elif i < len(unique_values) - 1:
                next_value = unique_values[i - 1]
            else:
                next_value = 1.0
            B_row[indices] = np.linspace(value, next_value, len(indices) + 1)[:-1]
        B.append(B_row)
    return np.array(B)


class HOPS:
    """Hierarchically Ordered Preference Score, vectorised version of the notebook (cells 16, 23, 26)."""

    def __init__(self, dist):
        self.rank = np.stack([np.unique(row, return_inverse=True)[1] for row in dist])  # 0 = most similar
        self.expected = np.sort(self.rank, axis=1)
        self.weights = _generate_weights(1.0 / np.power(2.0, self.expected))  # per class

    def __call__(self, scores, y, k=None):
        expected = self.expected[y]
        obtained = self.rank[y[:, None], np.argsort(scores, axis=1)[:, ::-1]]
        worst = expected.copy()
        if k is None:
            worst = expected[:, ::-1]
        else:
            worst[:, :k] = expected[:, :k][:, ::-1]
        w = self.weights[y].copy()
        worst_metric = (w * np.abs(expected - worst)).sum(1)
        if k is not None:
            w[:, k:] = 0
        metric = (w * np.abs(expected - obtained)).sum(1) / worst_metric
        return np.clip(1 - metric, 0, 1)


def compute_metrics(leaf_scores, level_scores, y, hier, hops):
    pred = leaf_scores.argmax(1)
    leaf_ok = pred == y
    m = {"leaf_acc": leaf_ok.mean()}
    native_ok = []
    for l in range(4):
        name = LEVEL_NAMES[l]
        m[f"{name}_acc"] = (hier.paths[pred, l] == hier.paths[y, l]).mean()  # level of the top-1 leaf
        ok = level_scores[l].argmax(1) == hier.paths[y, l]
        m[f"{name}_acc_native"] = ok.mean()  # level read directly from the model
        native_ok.append(ok)
    m["super_acc"] = m["L4_acc"]
    m["super_acc_native"] = m["L4_acc_native"]
    d = hier.dist[pred, y]
    wrong = ~leaf_ok
    m["mistake_severity"] = d[wrong].mean() if wrong.any() else np.nan
    m["avg_hdist"] = d.mean()
    super_ok = hier.paths[pred, 3] == hier.paths[y, 3]
    m["super_kept_given_leaf_wrong"] = super_ok[wrong].mean() if wrong.any() else np.nan
    m["cross_super_error"] = 1 - super_ok.mean()  # fraction of ALL images whose top-1 is in a wrong superclass
    m["fpa"] = (np.stack(native_ok, 1).all(1) & leaf_ok).mean()
    m["hops"] = hops(leaf_scores, y).mean()
    m["hops@20"] = hops(leaf_scores, y, 20).mean()
    m["hops@5"] = hops(leaf_scores, y, 5).mean()
    return {k: float(v) for k, v in m.items()}, pred


def save_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)
