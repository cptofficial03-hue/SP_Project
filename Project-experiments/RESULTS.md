# Results: sampling and frequency content (CIFAR-100)

Backbone: frozen `edumunozsala/vit_base-224-in21k-ft-cifar100` (CLS token). Heads trained on clean features,
5 seeds each; test set of 10,000 images. Source tables and figures:
[`results/edumunozsala__vit_base-224-in21k-ft-cifar100__cls/`](results/edumunozsala__vit_base-224-in21k-ft-cifar100__cls/).

## Verdict

| Claim | Verdict |
|---|---|
| Hier-COS degrades more gracefully than CE (loses the leaf, keeps the superclass) | **Not supported** for top-1 predictions |
| Coarse cues survive blur better than fine cues | **Weakly supported** |
| Aliasing causes more cross-superclass mistakes than blur at the same resolution | **Supported** as a count (ideal resampling) |
| Aliasing causes a worse *kind* of mistake than equally damaging blur | **Not supported** |

## 1. Hier-COS vs cross-entropy under low-pass

`r` = cutoff radius of the ideal FFT mask in cycles/image (Nyquist = 16).

| Input | Model | Leaf acc | Superclass acc | Mistake severity (lower is better) | HOPS |
|---|---|---|---|---|---|
| clean | CE linear | 91.6% | 96.2% | 1.92 | 0.56 |
| clean | CE MLP | 91.4% | 96.0% | 1.95 | 0.52 |
| clean | Hier-COS | 91.6% | 96.2% | 1.94 | 0.98 |
| r = 8 | CE linear | 59.0% | 71.9% | 2.72 | 0.50 |
| r = 8 | CE MLP | 57.5% | 70.6% | 2.74 | 0.46 |
| r = 8 | Hier-COS | 59.0% | 72.0% | 2.72 | 0.83 |
| r = 4 | CE linear | 12.8% | 22.5% | 3.87 | 0.31 |
| r = 4 | CE MLP | 12.3% | 23.0% | 3.68 | 0.32 |
| r = 4 | Hier-COS | 13.0% | 23.5% | 3.77 | 0.45 |

Paired over seeds (`check_hiercos_gap.csv`):

- **Against the CE linear probe**, Hier-COS is indistinguishable on clean and r = 8 accuracy. Under heavy blur
  it has about 1 point more superclass accuracy (r = 4: +1.0 ± 0.9; Gaussian σ = 2: +1.0 ± 0.7) and about 0.1
  lower mistake severity. The effect is small.
- **Against the capacity-matched CE MLP**, Hier-COS is about 1.3 points ahead on superclass accuracy at r = 8
  (its leaf accuracy is also 1.5 points higher), and shows no clear superclass or severity advantage at r = 4.
- Intervals are 95% over 5 head seeds, not corrected for multiple comparisons, and do not include test-set
  sampling noise.

## 2. The HOPS lead can be reproduced without Hier-COS

Control added after seeing the HOPS gap (exploratory). Each CE leaf probability is re-scored as a
path-weighted sum of the probability mass of its ancestors. Nothing is retrained.

| Input | CE linear | CE linear + re-ranking | Hier-COS |
|---|---|---|---|
| clean | 0.562 | 0.980 | 0.979 |
| r = 8 | 0.500 | 0.836 | 0.828 |
| r = 4 | 0.312 | 0.472 | 0.451 |
| r = 2 | 0.231 | 0.251 | 0.254 |

Top-1 accuracy is essentially unchanged by the re-ranking. In this setup, the HOPS advantage comes from
using the hierarchy when ranking classes, which ordinary CE outputs can also do after training.

## 3. Do coarse cues survive blur?

Accuracy retained relative to clean, corrected for chance (Hier-COS; `check_retention.csv`):

| Input | Leaf (100-way) | Superclass (20-way) |
|---|---|---|
| r = 12 | 92% | 95% |
| r = 8 | 64% | 73% |
| r = 6 | 39% | 50% |
| r = 4 | 13% | 20% |
| r = 2 | 2% | 3% |

Superclass accuracy lasts somewhat longer, but both collapse together. P(superclass right | leaf wrong) falls
from about 54% (clean) to 32% (r = 8), 12% (r = 4) and 5% (r = 2). A coarser task being easier may explain
part of the difference.

## 4. Aliasing vs anti-aliasing

Ideal resampling, where both versions keep the same passband (Hier-COS; the CE heads behave alike):

| Resolution | Version | Leaf acc | Cross-superclass error | Mistake severity |
|---|---|---|---|---|
| 16 px | anti-aliased | 63.1% | 24.8% | 2.63 |
| 16 px | aliased | 52.9% | 33.3% | 2.79 |
| 8 px | anti-aliased | 12.4% | 77.4% | 3.72 |
| 8 px | aliased | 9.3% | 81.3% | 3.78 |

- The increase in cross-superclass error is significant for every method and seed (paired exact McNemar,
  all p < 1e-16).
- Leaf accuracy falls too. Compared with a low-pass blur at the **same leaf accuracy**
  (`check_matched_leaf.csv`, interpolated), aliased images keep superclass accuracy as well or slightly
  better (+0.5 points against the ideal mask; about the same excess as the anti-aliased images against the
  Gaussian mask) and have no higher mistake severity.
- So aliasing destroys more information than the anti-aliasing filter removes, with no evidence that the
  false low-frequency content pushes mistakes further across the hierarchy.

**Practical (bilinear) resampling reverses the ranking**: at 16 px the aliased version has 71.5% leaf
accuracy against 57.5% anti-aliased. Bilinear anti-aliasing plus bilinear upsampling blurs far more than the
ideal filter (72% vs 92% of non-DC image energy kept at 16 px), so the two arms are not matched in blur.

## Limitations

- The backbone was already fine-tuned with CE on CIFAR-100 leaf labels. The nearly identical accuracies of
  the three heads may reflect that the features dominate.
- Hier-COS did not lower mistake severity on clean images, so this setup does not reproduce that benefit.
  `alpha`, learning rate and epochs were not tuned.
- One dataset, one backbone. Corruption is applied at 32×32 before bilinear resizing to 224.
- Heads see only clean images during training.

## Not yet done

- Repeat with the generic backbone:
  `BACKBONE=google/vit-base-patch16-224-in21k bash run_all.sh` (about 40 minutes).
- Tune the Hier-COS head on the validation split, then re-run steps 2 to 5.
