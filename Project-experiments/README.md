# Experiment 3: Sampling and frequency content of input images (CIFAR-100)

**Hypothesis.** Fine-grained (leaf) cues live in high spatial frequencies. Coarse cues ("vehicle vs. animal",
the 20 superclasses) survive blurring. A hierarchy-aware model (Hier-COS) should therefore degrade
*gracefully*: as the input is low-passed it should lose the leaf class but keep the superclass, more than a
cross-entropy (CE) model does.

**Sub-question (sampling).** Downsample 32→16→32 and 32→8→32, with and without an anti-aliasing filter.
Aliasing folds high frequencies into the passband as *false* low-frequency content. At the same resolution,
does it cause more cross-superclass mistakes than plain blur?

## Outcome

The main hypothesis is **mostly not supported** with the paper's CIFAR-100 backbone:

- Hier-COS and cross-entropy lose leaf and superclass accuracy almost identically under blur.
- Hier-COS has much higher HOPS, but re-ranking the CE outputs with the hierarchy matches it.
- Aliasing causes more cross-superclass errors than ideal anti-aliasing, but no worse a kind of error than
  a blur that costs the same leaf accuracy.

Numbers, caveats and next steps are in [RESULTS.md](RESULTS.md).

## Setup

| Piece | Choice | Where it comes from |
|---|---|---|
| Backbone | frozen `edumunozsala/vit_base-224-in21k-ft-cifar100` (the paper's CIFAR-100 ViT), CLS token (768-d; this checkpoint has no trained pooler). Images are corrupted at 32×32, then bilinearly resized to 224 | paper freezes a ViT |
| Hier-COS head | BN → 2 point-residual blocks (5 Linear layers, BN, PReLU) → 134-d → fixed random orthogonal layer | `../util/arch/custom_vit.py`, `HAF_resnet.py` |
| Hier-COS loss | KL(softmax\|z\| ‖ path-weighted target w_l ∝ exp(1/(h+1−l))) + α·L_aux, α = 0.05 | `../util/hiercos_construction.py` |
| Leaf score (Hier-COS) | ‖P_S z‖, S = span(ancestors + leaf) | same |
| Baselines | `ce_linear` (linear probe, the paper's ViT CE baseline), `ce_mlp` (same transformation head + linear, capacity-matched) | — |
| Hierarchy | 2/4/8/20/100 = 134 nodes. Checked to match `../data/cifar-l5/original/cifar_100_tree.pkl` and the LCA distances file exactly; L4 = CIFAR's 20 coarse labels | `../_cifar100/` |
| Training | heads only, on clean cached features; SGD(0.9, wd 5e-4), cosine LR from 0.1, 30 epochs, 5 seeds. Train/val split as in the paper (last 50 per class = val) | repo CIFAR recipe |

### Corruptions (all linear, applied at 32×32, no clipping)

| Name | What it is |
|---|---|
| `lp_ideal_r{r}` | ideal circular FFT mask: keep √(fx²+fy²) ≤ r (cycles/image; Nyquist = 16). r ∈ {1,…,20} |
| `lp_gauss_s{s}` | Gaussian FFT mask. Control for the ringing (Gibbs) that the ideal mask adds |
| `rs_ideal_k{2,4}_aa` | ideal band-limit to the new Nyquist → sample → sinc reconstruction (= square low-pass) |
| `rs_ideal_k{2,4}_alias` | sample with **no** pre-filter → same sinc reconstruction. **Same passband as `_aa`**, so the only difference is the folded (aliased) energy. This is the clean "aliasing vs. blur at the same resolution" contrast |
| `rs_practical_k{2,4}_{aa,alias}` | what libraries do: `F.interpolate(bilinear, antialias=True)` vs plain decimation, then bilinear upsampling |

### Metrics (per method × seed × condition)

- `leaf_acc`; `super_acc` (superclass of the top-1 leaf); `*_acc_native` (level read straight from the model:
  summed softmax for CE, level-subspace projection norm for Hier-COS)
- `super_kept_given_leaf_wrong` = P(superclass right | leaf wrong). **The graceful-degradation number.**
- `mistake_severity` (MS) = mean LCA height of mistakes (1 = sibling, 5 = only the root in common); `avg_hdist`
- `hops`, `hops@20`, `hops@5`: implementation from the repo's notebook, vectorised; `fpa` = full-path accuracy
- `aliasing_tests.csv`: per head, paired McNemar test (same images) on "top-1 in wrong superclass", aliased vs
  anti-aliased, plus P(superclass wrong | leaf wrong) and MS for both

## What you need to do

```bash
conda activate ir-coil          # torch+CUDA, transformers, scipy, pandas; matplotlib was installed into it
cd "Project-experiments"

# 0. sanity check the corruptions (no model): example images + spectra, aliasing energy
python 00_viz_corruptions.py                       # -> results/corruptions/

# 1. cache ViT features: train/val clean + test x 57 conditions (~70 min on the RTX 4050, ~150 img/s; resumable)
python 01_cache_features.py                        # prints the TAG
# 2. train 3 methods x 5 seeds of heads on clean features (minutes)
python 02_train_heads.py --tag edumunozsala__vit_base-224-in21k-ft-cifar100__cls
# 3. evaluate every head on every condition, plus paired aliasing tests
python 03_evaluate.py   --tag edumunozsala__vit_base-224-in21k-ft-cifar100__cls
# 4. figures
python 04_plot.py       --tag edumunozsala__vit_base-224-in21k-ft-cifar100__cls
# 5. test each claim (paired gaps, retention, matched-leaf-accuracy, CE re-ranking control)
python 05_check_hypothesis.py --tag edumunozsala__vit_base-224-in21k-ft-cifar100__cls

# 6. band-pass / high-pass sweep (findings in RESULTS_bandpass.md)
python 06_bandpass.py --tag edumunozsala__vit_base-224-in21k-ft-cifar100__cls

# or all at once
bash run_all.sh
```

Quick smoke test first (random 2000 images per split, ~3 min): `python 01_cache_features.py --limit 2000 --only "rs_ideal*"`, then use
`--tag edumunozsala__vit_base-224-in21k-ft-cifar100__cls__limit2000 --seeds 0` for steps 2-4.

## How to read the results (what would confirm or refute the hypothesis)

1. **Clean sanity check.** In `metrics_summary.csv` at `clean`, the paper leads you to expect lower MS and
   higher HOPS for Hier-COS at similar leaf accuracy. In the current run only HOPS is higher, and `--alpha` /
   `--epochs` have not been tuned.
2. **Low-pass, part 1** (`fig_lowpass_ideal.png`, `fig_lowpass_gauss.png`). As r drops, leaf accuracy should
   fall well before superclass accuracy, and that holds for **both** models. The hypothesis is about the
   **gap**: Hier-COS should have a flatter `super_acc` curve, a higher `super_kept_given_leaf_wrong`, and MS
   that grows more slowly.
3. **Low-pass, controlling for leaf accuracy** (`fig_super_vs_leaf.png`). The models start at different leaf
   accuracies, so compare superclass accuracy *at equal leaf accuracy*. Hier-COS sitting above CE on this
   curve is the cleanest evidence for "keeps the superclass while losing the leaf". Check that the ideal and
   Gaussian masks agree, so ringing isn't the cause.
4. **Sampling** (`fig_sampling.png`, `aliasing_tests.csv`). With `rs_ideal` the passband is identical, so:
   - `cross_super_err_alias > cross_super_err_aa` with small `mcnemar_p` across seeds → aliasing causes more
     cross-superclass mistakes than blur.
   - Separate "more mistakes" from "worse mistakes". Compare `super_wrong_given_leaf_wrong_alias` vs `_aa` and
     `ms_alias` vs `ms_aa`. If these rise too, aliasing changes the *kind* of mistake, not just how many.
   - Does Hier-COS's advantage shrink under aliasing compared with blur? A plausible SP story: aliasing
     injects false structure the model reads as a different coarse category, whereas blur only removes
     detail.
   - `results/corruptions/aliasing_energy.csv` gives how much energy aliasing injects (8 px ≫ 16 px). Use it
     on the x-axis if you want a dose-response plot.

## Caveats worth stating in the report

- Every corrupted 32×32 image is bilinearly upsampled to 224 for the ViT. That step is itself a (weak) low-pass
  and is identical across conditions.
- The ideal circular mask rings (Gibbs). The Gaussian sweep is the control.
- Heads are trained on clean images only; this tests robustness, not adaptation.
- Backbone choice. The default (the paper's CIFAR ViT) is already fine-tuned with CE on CIFAR-100 leaf
  labels, so its features already encode leaf classes. That partly confounds the CE vs Hier-COS comparison.
  As a robustness check, rerun with a generic backbone:
  `BACKBONE=google/vit-base-patch16-224-in21k bash run_all.sh` (results go to a separate tag folder).
- Practical aliased decimation picks pixel `k//2` of each k×k block. That is ≤ 0.5 px off the block centre
  that bilinear assumes, a small extra shift beyond aliasing. The ideal pipeline has no such shift.

## Files

```
common.py               hierarchy, CIFAR I/O, corruptions, heads, Hier-COS loss, HOPS / metrics
00_viz_corruptions.py   example images + spectra, aliasing / low-pass energy tables
01_cache_features.py    frozen ViT features  -> cache/<tag>/features/{split}__{condition}.pt
02_train_heads.py       ce_linear / ce_mlp / hiercos x seeds -> cache/<tag>/heads/
03_evaluate.py          -> results/<tag>/metrics.csv, metrics_summary.csv, aliasing_tests.csv
04_plot.py              -> results/<tag>/fig_*.png
05_check_hypothesis.py  -> results/<tag>/check_*.csv
06_bandpass.py          -> results/<tag>/band_*.csv, fig_band*.png, fig_highpass.png
RESULTS.md              findings
RESULTS_bandpass.md     findings of the band-pass sweep
run_all.sh              everything
```

## FGVC-Aircraft DCT experiment

`07_dct_aircraft.py` compares a Hier-COS head and a CE head with the same trainable feature transformation. Both train on clean, frozen ImageNet ResNet-18 features from the official train split. The official validation split tracks training accuracy. The main metric is the fraction of incorrect variant predictions that fall in the correct family. The report shows this fraction at each attenuation setting and at matched variant accuracy.

For each RGB channel, the experiment uses an orthonormal 8×8 DCT. It leaves block means in place and attenuates one band at a time by multiplying its coefficients by `1 - strength`.

| Band | DCT indices | Coefficients per block |
|---|---|---:|
| Low | `1 <= u + v <= 5` | 20 |
| Middle | `6 <= u + v <= 8` | 22 |
| High | `9 <= u + v <= 14` | 21 |

Images are cropped by 20 pixels at the bottom to remove the source banner, resized to a common square, transformed, reconstructed, and clipped to the RGB range. This is a controlled ablation of JPEG-style block frequencies. It uses the original decoded JPEGs as its reference and does not apply codec quantization or chroma subsampling. Equal attenuation removes different amounts of energy across bands. The report records removed non-DC energy and clipping, and the accuracy-matched comparisons interpolate only within overlapping observed ranges.

Use Python 3.11 or newer with PyTorch, torchvision, Pillow, NumPy and matplotlib. Download the [official aircraft archive](https://www.robots.ox.ac.uk/~vgg/data/fgvc-aircraft/) and unpack it under the ignored `data/` directory. From the repository root, run:

```bash
python Project-experiments/07_dct_aircraft.py \
  --aircraft Project-experiments/data/fgvc-aircraft-2013b/data
```

The command selects CUDA if available and otherwise uses CPU. It downloads the standard ResNet-18 weights through torchvision on first use, or accepts the same checkpoint via `--checkpoint`. Completed feature groups and trained heads are reused on reruns. For a quick check, add `--limit-per-class 2 --epochs 2 --seeds 0 --strengths 1` and set `--out` to a separate directory.

Outputs live in `results/dct_aircraft/` by default and include the Markdown results, a plot, metrics CSV, per-image predictions, and run settings. The paired bootstrap captures test-image variation conditional on the fitted heads. The annotated data and pretrained weights are never modified by the experiment.
