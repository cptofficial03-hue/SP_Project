"""Train frozen-feature probes and evaluate controlled DCT ablations on FGVC-Aircraft."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import time

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet18_Weights, resnet18

import common as C
from dct_bands import BANDS, BlockDCT

LEVELS = ("manufacturer", "family", "variant")
METHODS = ("ce_mlp", "hiercos")
DEFAULT_CHECKPOINT = Path(C.CACHE_DIR) / "resnet18-f37072fd.pth"


def read_labels(root, level, split):
    labels = {}
    path = root / f"images_{level}_{split}.txt"
    if split == "val" and not path.exists():
        # The official archive omits images_family_val.txt.
        train = read_labels(root, level, "train")
        trainval = read_labels(root, level, "trainval")
        if any(trainval.get(image_id) != label for image_id, label in train.items()):
            raise ValueError(f"{level} train annotations disagree with trainval")
        return {image_id: label for image_id, label in trainval.items() if image_id not in train}
    for line in path.read_text().splitlines():
        image_id, label = line.split(maxsplit=1)
        if image_id in labels:
            raise ValueError(f"Duplicate image {image_id} in {path}")
        if not image_id.isdecimal() or not label.strip():
            raise ValueError(f"Invalid annotation in {path}: {line!r}")
        labels[image_id] = label.strip()
    return labels


def read_split(root, split):
    manufacturer, family, variant = (read_labels(root, level, split) for level in LEVELS)
    if manufacturer.keys() != variant.keys() or family.keys() != variant.keys():
        raise ValueError(f"Annotations disagree on image IDs in {split}")
    return {k: (manufacturer[k], family[k], v) for k, v in sorted(variant.items())}


def load_aircraft(root, limit):
    samples = {split: read_split(root, split) for split in ("train", "val", "test")}
    if sum(map(len, samples.values())) != len(set().union(*samples.values())):
        raise ValueError("Aircraft image IDs overlap across splits")
    variants = {}
    for path in samples["train"].values():
        leaf = path[-1]
        if variants.setdefault(leaf, path) != path:
            raise ValueError(f"Variant {leaf} has conflicting ancestor labels")
    for split, rows in samples.items():
        if any(variants.get(path[-1]) != path for path in rows.values()):
            raise ValueError(f"{split} paths disagree with the training taxonomy")
    ordered_paths = [variants[v] for v in sorted(variants)]
    # Prefixes keep nodes distinct if the same family name appears under two manufacturers.
    nodes = [sorted({p[: l + 1] for p in ordered_paths}) for l in range(len(LEVELS) - 1)]
    nodes.append(ordered_paths)
    indices = [{name: i for i, name in enumerate(level)} for level in nodes]
    paths = [[lookup[p[: l + 1]] for l, lookup in enumerate(indices)] for p in ordered_paths]
    splits = {}
    for split, rows in samples.items():
        groups = {}
        for image_id, p in rows.items():
            groups.setdefault(indices[-1][p], []).append(image_id)
        rng = np.random.default_rng(0)
        splits[split] = [
            (image_id, label)
            for label, images in sorted(groups.items())
            for image_id in (images if limit is None else sorted(rng.permutation(images)[:limit]))
        ]
    return C.Hierarchy(paths), splits


class AircraftImages(Dataset):
    def __init__(self, root, samples, size):
        self.root, self.samples, self.size = root, samples, size

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image_id, label = self.samples[index]
        with Image.open(self.root / "images" / f"{image_id}.jpg") as source:
            width, height = source.size
            image = source.convert("RGB").crop((0, 0, width, height - 20))
            image = image.resize((self.size, self.size), Image.Resampling.LANCZOS)
            rgb = torch.from_numpy(np.array(image)).permute(2, 0, 1)
        return rgb, label


def save_tensor(path, data):
    """Commit each completed feature cache or head atomically."""
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name, delete=False) as f:
        temporary = Path(f.name)
    try:
        torch.save(data, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def encoder(checkpoint, device):
    weights = ResNet18_Weights.IMAGENET1K_V1
    if checkpoint.is_file():
        model = resnet18()
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    else:
        torch.hub.set_dir(str(Path(C.CACHE_DIR) / "torch-hub"))
        model = resnet18(weights=weights)
    model.fc = torch.nn.Identity()
    model.requires_grad_(False)
    return model.eval().to(device)


def condition_name(band, strength):
    return "clean" if band is None else f"{band}_{strength}"


@torch.inference_mode()
def cache_features(cache_dir, args, splits, device):
    clean = (None, 0.0)
    conditions = [clean] + [(band, s) for band in BANDS for s in args.strengths]
    model = None
    dct = BlockDCT(device=device)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device)[None, :, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device=device)[None, :, None, None]
    for split, samples in splits.items():
        jobs = conditions if split == "test" else [clean]
        pending = {
            (band, strength): cache_dir / f"{split}__{condition_name(band, strength)}.pt"
            for band, strength in jobs
        }
        pending = {job: path for job, path in pending.items() if not path.exists()}
        if not pending:
            print(f"[features] {split}: cache hit", flush=True)
            continue
        if model is None:
            model = encoder(args.checkpoint, device)
        loader = DataLoader(
            AircraftImages(args.aircraft, samples, args.size), batch_size=args.feature_batch,
            num_workers=args.workers, pin_memory=device.type == "cuda",
        )
        # Group conditions so completed groups remain cached if the job is interrupted.
        jobs = list(pending)
        for offset in range(0, len(jobs), args.conditions_per_pass):
            group = jobs[offset:offset + args.conditions_per_pass]
            features = {job: [] for job in group}
            sums = {job: torch.zeros(3, dtype=torch.float64, device=device) for job in group}
            started = time.monotonic()
            print(f"[features] {split}: {', '.join(condition_name(*job) for job in group)}", flush=True)
            labels = []
            pixel_count = 0
            for batch, y in loader:
                images = batch.to(device).float() / 255
                pixel_count += images.numel()
                labels.append(y)
                coefficients = dct.forward(images) if any(band for band, _ in group) else None
                for job in group:
                    band, strength = job
                    if band is None:
                        transformed = images
                    else:
                        transformed, *stats = dct.attenuate(coefficients, band, strength)
                        sums[job] += torch.stack(stats)
                    features[job].append(model((transformed - mean) / std).cpu())
            for job in group:
                removed, total, clipped = sums[job].tolist()
                save_tensor(pending[job], {
                    "feats": torch.cat(features[job]), "labels": torch.cat(labels),
                    "removed_ac_fraction": removed / total if total else 0.0,
                    "clipped_fraction": clipped / pixel_count,
                })
            print(f"[features] group done in {time.monotonic() - started:.1f}s", flush=True)
    return conditions


def load_tensor(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def train_and_predict(args, cache_dir, hierarchy, conditions, device):
    train, val = (load_tensor(cache_dir / f"{split}__clean.pt") for split in ("train", "val"))
    tr, va = ((d["feats"].to(device), d["labels"].to(device)) for d in (train, val))
    if len(tr[1]) < args.batch_size:
        raise ValueError("Training split is smaller than the head batch size")
    H = hierarchy.torch(device)
    heads = {}
    validation = {}
    for method in METHODS:
        for seed in args.seeds:
            checkpoint = cache_dir / f"{method}_{seed}_{args.epochs}ep_{args.batch_size}bs.pt"
            if checkpoint.exists():
                state = load_tensor(checkpoint)
                head = C.build_head(method, tr[0].shape[1], hierarchy, seed).to(device)
                head.load_state_dict(state["head"])
                acc = state["validation_accuracy"]
            else:
                head, acc = C.train_one(method, seed, tr, va, hierarchy, H, args, device)
                save_tensor(checkpoint, {"head": head.state_dict(), "validation_accuracy": acc})
            heads[method, seed] = head
            validation[f"{method}/{seed}"] = acc

    predictions, diagnostics = {}, {}
    labels = None
    for band, strength in conditions:
        name = condition_name(band, strength)
        d = load_tensor(cache_dir / f"test__{name}.pt")
        y = d["labels"].numpy()
        if labels is not None and not np.array_equal(labels, y):
            raise RuntimeError(f"Test cache labels disagree for {name}")
        labels = y
        feats = d["feats"].to(device)
        diagnostics[name] = {k: d[k] for k in ("removed_ac_fraction", "clipped_fraction")}
        for (method, seed), head in heads.items():
            scores, _ = C.head_scores(method, head, feats, H)
            predictions[name, method, seed] = scores.argmax(axis=1)
    return labels, predictions, diagnostics, validation


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--aircraft", type=Path, required=True, help="Official annotations and images/ directory")
    ap.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    ap.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    ap.add_argument("--size", type=int, default=160, help="Input and DCT resolution, divisible by 8")
    ap.add_argument("--strengths", type=float, nargs="+", default=[0.25, 0.5, 0.75, 1.0])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--feature-batch", type=int, default=32)
    ap.add_argument("--conditions-per-pass", type=int, default=3)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--limit-per-class", type=int, help="Stratified smoke-test subset per split")
    ap.add_argument("--out", type=Path, default=Path(C.RESULTS_DIR) / "dct_aircraft")
    args = ap.parse_args()
    positive = ("size", "epochs", "feature_batch", "conditions_per_pass", "threads")
    if any(getattr(args, k) < 1 for k in positive) or args.batch_size < 2 or args.workers < 0:
        ap.error("Invalid batch, epoch, resolution or worker count")
    if args.size % 8 or (args.limit_per_class is not None and args.limit_per_class < 1):
        ap.error("Size must be divisible by 8 and any per-class limit must be positive")
    args.strengths = sorted(set(args.strengths))
    if any(not 0 < s <= 1 for s in args.strengths):
        ap.error("Strengths must be > 0 and <= 1")
    if len(set(args.seeds)) != len(args.seeds):
        ap.error("Seeds must be unique")
    if not (args.aircraft / "images").is_dir():
        ap.error("--aircraft must contain the official images/ directory")
    if args.checkpoint != DEFAULT_CHECKPOINT and not args.checkpoint.is_file():
        ap.error("The specified --checkpoint does not exist")
    args.lr, args.wd, args.alpha = 0.1, 5e-4, 0.05
    return args


def main():
    from dct_report import write_results

    started = time.monotonic()
    args = parse_args()
    torch.set_num_threads(args.threads)
    dev = args.device
    if dev == "auto":
        dev = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(dev)
    hierarchy, splits = load_aircraft(args.aircraft, args.limit_per_class)
    weights = ResNet18_Weights.IMAGENET1K_V1.url
    if args.checkpoint.is_file():
        with args.checkpoint.open("rb") as stream:
            weights = hashlib.file_digest(stream, "sha256").hexdigest()
    identity = {
        "version": 1, "size": args.size, "data": str(args.aircraft.resolve()),
        "paths": hierarchy.paths.tolist(), "samples": splits, "device_type": device.type,
        "weights": weights,
    }
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
    cache_dir = Path(C.CACHE_DIR) / "dct_aircraft" / digest
    cache_dir.mkdir(parents=True, exist_ok=True)
    print(f"[run] {device}, ResNet-18, {args.size}px, cache {digest}", flush=True)
    conditions = cache_features(cache_dir, args, splits, device)
    labels, predictions, diagnostics, validation = train_and_predict(
        args, cache_dir, hierarchy, conditions, device,
    )
    write_results(
        args, hierarchy, labels, predictions, diagnostics, validation,
        elapsed=time.monotonic() - started, device=str(device), cache_id=digest,
    )


if __name__ == "__main__":
    main()
