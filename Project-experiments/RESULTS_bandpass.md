# Results: band-pass sweep (ideas.md #1)

**Question.** Where do leaf and superclass cues live in frequency? "Leaf = high frequency, superclass = low
frequency" predicts that high-pass input hurts the superclass task more than the fine task, and low-pass input
does the reverse.

**Verdict: not supported.** Neither backbone shows that pattern consistently across the three heads.

## Setup

Same pipeline as Experiment 3: frozen ViT, the same heads (trained on clean images only, 5 seeds), 10,000 test
images, filters applied at 32×32. Two backbones: the paper's CIFAR-100 ViT and the generic ImageNet-21k ViT.

| Input | Filter |
|---|---|
| `bp_lo_hi` | ideal annulus lo < f ≤ hi: 0–2, 2–4, 4–8, 8–12, 12–16, 16–23 cycles/image (the last one is the spectrum's corners) |
| `hp_ideal_r{r}` | keep f > r, for r = 2, 4, 6, 8, 12 |
| `hp_gauss_s{s}` | 1 − Gaussian mask (ringing control), σ = 2, 4, 8 |
| `*_cm` | same filter, then non-DC RMS rescaled to the clean image's (no clipping; about 6% of pixels leave [0, 1]) |
| `dc_only` | mean colour only (floor) |
| `lp_ideal_r{r}` | Experiment 3's low-pass at the same cutoffs, for comparison |

Every filtered image keeps its own mean colour (DC).

**How the two levels are compared.** A correct top-1 leaf implies a correct superclass, so the two are scored as
separate tasks: *super* (20-way, chance 5%) and *within* (5-way leaf choice among the true superclass's leaves,
chance 20%). Retention is (acc − chance) / (clean acc − chance), and
**delta = retention(within) − retention(super)**.

## 1. A single band is close to useless to the model

Best value over all heads and all single bands:

| Backbone | Input | Leaf acc | Superclass acc |
|---|---|---|---|
| paper | as filtered | 4.9% (4–8) | 11.2% (4–8) |
| paper | contrast matched | 6.4% (4–8) | 13.7% (4–8) |
| generic | as filtered | 5.3% (0–2) | 14.3% (0–2) |

Clean accuracy is about 91% / 96% (paper) and 84% / 91% (generic). With both tasks this close to chance, the
per-band deltas are small (|delta| < 0.05) and change sign between heads and bands. They carry little
information about where either cue lives.

## 2. High-pass vs low-pass (leaf accuracy, CE linear probe)

| Cutoff r | Paper: keep f > r | Paper: keep f ≤ r | Generic: keep f > r | Generic: keep f ≤ r |
|---|---|---|---|---|
| 2 | 77.7% | 3.2% | 52.1% | 5.3% |
| 4 | 47.7% | 12.8% | 17.9% | 12.2% |
| 8 | 5.7% | 59.0% | 4.1% | 43.3% |

- The paper backbone keeps most of its leaf accuracy without the lowest frequencies (f ≤ 2), although those hold
  55% of the non-DC energy as a per-image average.
- Contrast explains part of the high-pass loss. With a Gaussian high-pass at σ = 8, restoring contrast raises
  leaf accuracy from 26% to 55% (paper) and from 8% to 36% (generic).

## 3. The two-task comparison

delta at r = 4 (95% bootstrap interval over test images). Positive means the fine task holds up better.

| Backbone | Head | High-pass (f > 4) | Low-pass (f ≤ 4) |
|---|---|---|---|
| paper | CE linear | −0.009 [−0.023, 0.003] | 0.001 [−0.012, 0.014] |
| paper | CE MLP | −0.049 [−0.060, −0.039] | −0.042 [−0.053, −0.031] |
| paper | Hier-COS | −0.022 [−0.035, −0.011] | −0.031 [−0.042, −0.020] |
| generic | CE linear | 0.096 [0.081, 0.110] | 0.039 [0.024, 0.053] |
| generic | CE MLP | 0.038 [0.027, 0.048] | 0.009 [−0.002, 0.020] |
| generic | Hier-COS | 0.009 [−0.001, 0.019] | −0.013 [−0.022, −0.003] |

- **Paper backbone:** where delta differs from zero under mild filtering, it is negative for *both* high-pass
  and low-pass. The fine task is slightly more fragile whichever end is removed.
- **Generic backbone:** the CE heads lean the predicted way (high-pass delta above low-pass delta), strongest
  for the linear probe. The Hier-COS head on the same features shows little of it. With the Gaussian high-pass
  (σ = 4), contrast matching also shrinks the linear probe's delta from 0.092 to 0.011.
- Hier-COS shows no advantage over CE on superclass accuracy that stands out in the high-pass or band-pass
  conditions.

## Limitations

- This measures what a model trained on clean images can still use. Filtered images, especially single bands,
  are far from its training data, so a low score does not show that the band holds no class information.
  Idea #10 (data-level discriminability) or training heads on filtered features would separate the two.
- Ideal annuli ring strongly (see `fig_band_examples.png`). The Gaussian control covers high-pass only.
- Retention of a 5-way and a 20-way task need not be comparable under equal damage. The change in delta between
  conditions is safer to read than its sign.
- High-pass and low-pass at the same cutoff are not matched in energy or in accuracy.
- Intervals cover test-image sampling with predictions averaged over seeds; they do not cover seed variation and
  are not corrected for multiple comparisons.
- The within-superclass task uses the true superclass, so it is a diagnostic, not a deployable accuracy.

## Files

`06_bandpass.py` writes to `results/<tag>/`: `band_metrics.csv`, `band_inputs.csv`, `fig_bandpass.png`,
`fig_highpass.png`, `fig_band_examples.png`.

```bash
conda activate ir-coil
python 01_cache_features.py --backbone <name> --only '[bhd][pc]_*'
python 06_bandpass.py --tag <tag>
```
