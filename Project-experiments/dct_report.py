"""Summaries and paired test-image intervals for the DCT ablation."""
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision

from dct_bands import BANDS

CE, HIER = "ce_mlp", "hiercos"


def summarize_outcomes(labels, predictions, paths):
    exact = predictions == labels
    family = paths[predictions, 1] == paths[labels, 1]
    manufacturer = paths[predictions, 0] == paths[labels, 0]
    return exact, family, manufacturer


def within_family(exact, family, axis=None):
    wrong = (~exact).sum(axis=axis)
    within = (family & ~exact).sum(axis=axis)
    return np.divide(within, wrong, out=np.full(np.shape(wrong), np.nan), where=wrong > 0)


def paired_interval(outcomes, indices):
    """Resample images jointly, keeping paired predictions and all head seeds."""
    values = []
    for method in (CE, HIER):
        exact, family, _ = outcomes[method]
        wrong = (~exact).sum(axis=0)
        within = (family & ~exact).sum(axis=0)
        denominators = wrong[indices].sum(axis=1)
        ratios = np.divide(
            within[indices].sum(axis=1), denominators,
            out=np.full(len(indices), np.nan), where=denominators > 0,
        )
        values.append(ratios)
    differences = values[1] - values[0]
    finite = differences[np.isfinite(differences)]
    return np.percentile(finite, [2.5, 97.5]).tolist() if len(finite) else [np.nan, np.nan]


def make_plot(rows, out):
    colors = dict(low="#2166ac", mid="#9c4221", high="#278059")
    styles = {CE: ("--", "s", "CE"), HIER: ("-", "o", "Hier-COS")}
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained")
    for method, (line, marker, title) in styles.items():
        clean = next(row for row in rows if row["condition"] == "clean" and row["method"] == method)
        for band, color in colors.items():
            series = [clean] + [r for r in rows if r["band"] == band and r["method"] == method]
            strength = [100 * r["strength"] for r in series]
            leaf = [100 * r["variant_accuracy"] for r in series]
            within = [100 * r["within_family_given_error"] for r in series]
            axes[0].plot(strength, leaf, line, marker=marker, color=color, label=f"{band} / {title}")
            axes[1].plot(leaf, within, line, marker=marker, color=color)
    axes[0].set(xlabel="Band attenuation (% of coefficient amplitude)", ylabel="Variant accuracy (%)")
    axes[1].set(xlabel="Variant accuracy (%)", ylabel="Wrong variants in the correct family (%)")
    axes[0].legend(ncol=2, fontsize=8)
    for axis in axes:
        axis.grid(alpha=0.2)
    figure.savefig(out / "dct_ablation.png", dpi=160)
    plt.close(figure)


def accuracy_curve(rows, band, method):
    groups = {}
    for row in rows:
        if row["method"] == method and row["band"] in ("clean", band):
            value = row["within_family_given_error"]
            if np.isfinite(value):
                groups.setdefault(row["variant_accuracy"], []).append(value)
    x = sorted(groups)
    return x, [np.mean(groups[a]) for a in x]


def accuracy_matched(curves):
    """Interpolate only inside the accuracy range shared by all given curves."""
    if any(len(x) < 2 for x, _ in curves):
        return []
    low = max(x[0] for x, _ in curves)
    high = min(x[-1] for x, _ in curves)
    if high <= low:
        return []
    anchors = low + (high - low) * np.array([0.25, 0.5, 0.75])
    return list(zip(anchors, *(np.interp(anchors, x, y) for x, y in curves)))


def pct(value):
    return f"{100 * value:.2f}%" if np.isfinite(value) else "—"


def write_results(args, hierarchy, labels, predictions, diagnostics, validation, *, elapsed, device, cache_id):
    args.out.mkdir(parents=True, exist_ok=True)
    indices = np.random.default_rng(42).integers(0, len(labels), size=(1000, len(labels)))
    rows, gaps = [], {}
    for condition, diagnostic in diagnostics.items():
        if condition == "clean":
            band, strength = "clean", 0.0
        else:
            band, strength_text = condition.split("_")
            strength = float(strength_text)
        outcomes = {}
        for method in (CE, HIER):
            p = np.stack([predictions[condition, method, seed] for seed in args.seeds])
            exact, family, manufacturer = summarize_outcomes(labels, p, hierarchy.paths)
            outcomes[method] = (exact, family, manufacturer)
            rows.append({
                "condition": condition, "band": band, "strength": strength, "method": method,
                "variant_accuracy": exact.mean(), "family_accuracy": family.mean(),
                "manufacturer_accuracy": manufacturer.mean(),
                "within_family_given_error": float(within_family(exact, family)),
                "variant_errors_pooled": int((~exact).sum()), **diagnostic,
            })
        gaps[condition] = paired_interval(outcomes, indices)
    with (args.out / "metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metadata = {
        "arguments": vars(args), "device": device, "seconds_this_invocation": round(elapsed, 2),
        "cache_id": cache_id, "test_images": len(labels), "level_sizes": hierarchy.level_sizes,
        "validation_variant_accuracy": validation,
        "versions": {"torch": torch.__version__, "torchvision": torchvision.__version__, "numpy": np.__version__},
    }
    (args.out / "run.json").write_text(json.dumps(metadata, indent=2, default=str) + "\n")
    np.savez_compressed(
        args.out / "predictions.npz", labels=labels, paths=hierarchy.paths,
        **{"__".join(map(str, key)): value for key, value in predictions.items()},
    )
    make_plot(rows, args.out)

    lines = [
        "# FGVC-Aircraft DCT band attenuation", "",
        f"Frozen ImageNet ResNet-18 at {args.size} px. {len(labels):,} test images and "
        f"{len(args.seeds)} training seed(s). This invocation took {elapsed / 60:.1f} minutes on {device}.",
    ]
    if args.limit_per_class is not None:
        lines.append(f"**Smoke test** with at most {args.limit_per_class} images per variant per split.")
    lines += [
        "", "Each band is attenuated separately. Block means are retained. Removed energy is the fraction "
        "of all non-DC energy removed before clipping. Family scores refer to the family of the predicted variant.",
        "", "| Condition | Removed AC energy | Clipped pixels | CE variant | Hier-COS variant | "
        "CE within family given error | Hier-COS within family given error | Hier-COS − CE (95% interval, pp) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for ce, hier in zip(rows[::2], rows[1::2]):
        condition = ce["condition"]
        lo, hi = gaps[condition]
        diff = 100 * (hier["within_family_given_error"] - ce["within_family_given_error"])
        interval = f"{diff:+.2f} [{100 * lo:+.2f}, {100 * hi:+.2f}]" if np.isfinite(lo) else "—"
        lines.append(
            f"| {condition} | {pct(ce['removed_ac_fraction'])} | {pct(ce['clipped_fraction'])} | "
            f"{pct(ce['variant_accuracy'])} | {pct(hier['variant_accuracy'])} | "
            f"{pct(ce['within_family_given_error'])} | {pct(hier['within_family_given_error'])} | {interval} |"
        )
    lines += [
        "", "Within-family fractions pool predictions across head seeds. Intervals resample test images "
        "jointly across methods and keep the fitted heads fixed. The intervals are pointwise.",
        "", "## Matched variant accuracy", "",
        "Within each band, interpolate each method's within-family error fraction at three points in the "
        "overlapping variant-accuracy interval. These are descriptive curve comparisons.",
        "", "| Band | Matched variant accuracy | CE within family | Hier-COS within family | Difference (pp) |",
        "|---|---:|---:|---:|---:|",
    ]
    for band in BANDS:
        matches = accuracy_matched([accuracy_curve(rows, band, m) for m in (CE, HIER)])
        if not matches:
            lines.append(f"| {band} | No shared interval | — | — | — |")
        for acc, ce, hier in matches:
            lines.append(f"| {band} | {pct(acc)} | {pct(ce)} | {pct(hier)} | {100 * (hier - ce):+.2f} |")
    lines += [
        "", "### Across bands", "",
        "Compare bands within each head over the accuracy range shared by low, middle and high attenuation.",
        "", "| Head | Matched variant accuracy | Low within family | Middle within family | High within family |",
        "|---|---:|---:|---:|---:|",
    ]
    for method in (CE, HIER):
        matches = accuracy_matched([accuracy_curve(rows, band, method) for band in BANDS])
        if not matches:
            lines.append(f"| {method} | No shared interval | — | — | — |")
        for acc, low, mid, high in matches:
            lines.append(f"| {method} | {pct(acc)} | {pct(low)} | {pct(mid)} | {pct(high)} |")
    lines += ["", "![DCT band attenuation results](dct_ablation.png)", ""]
    report = args.out / "RESULTS.md"
    report.write_text("\n".join(lines))
    print(f"[results] {report}", flush=True)
