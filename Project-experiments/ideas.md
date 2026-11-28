# Ideas: further signal-processing experiments on Hier-COS (CIFAR-100)

Builds on Experiment 3 (low-pass and aliasing; see [RESULTS.md](RESULTS.md)). Its main finding: Hier-COS and
CE degrade almost identically under blur. The ideas below try to explain that finding or test the hypothesis
from other angles.

Cost notes assume the current pipeline. Caching features for one new test condition takes about 1 minute
(10k images at ~150 img/s). Experiments that use only cached features take minutes.

## A. New input conditions (add to `common.py`, rerun steps 01–05)

### 1. Band-pass sweep: where do leaf and superclass cues live?
- Exp 3 only low-passed. Add annular band-pass masks (e.g. 0–2, 2–4, 4–8, 8–12, 12–16 cycles/image) and
  high-pass masks.
- Measure leaf and superclass accuracy for each band.
- This tests the hypothesis directly. If a high-pass-only image keeps leaf accuracy but loses the superclass,
  "leaf = high frequency" holds. If both survive or fail together, the cues aren't separated by frequency.
- Cost: about 1 minute per condition.

### 2. Amplitude vs. phase swap (Oppenheim–Lim)
- Build hybrid images with the magnitude spectrum |F(A)| of image A and the phase ∠F(B) of image B.
- Record whether the model predicts A's class or B's.
- Split the pairs into two groups: A and B in the same superclass, and A and B in different superclasses.
- Question: does phase carry the leaf while amplitude carries the superclass?
- Cheap, and it gives a striking figure.

### 3. A family of LTI blurs and "effective bandwidth"
- Kernels: box, disk (defocus), motion (horizontal and vertical), Gaussian.
- For each kernel, compute the retained energy E = Σ |H(f)|² · S(f), where S is the average image power
  spectrum.
- Plot accuracy against E. If every kernel falls on one curve, accuracy depends on how much spectral energy
  is kept, not on the kernel's shape.
- Extension: Wiener deconvolution of the blurred images at several SNRs. Check how much leaf vs. superclass
  accuracy the inverse filter recovers, and where it breaks down by amplifying noise.

### 4. Coloured noise at matched SNR
- Add white, pink (1/f), brown (1/f²) and blue noise at equal SNR.
- Natural images are roughly 1/f², so each colour of noise hides a different band of the signal.
- Question: which colour causes the most cross-superclass errors?

### 5. JPEG / DCT truncation
- Sweep JPEG quality.
- Separately, keep only the first k zigzag DCT coefficients of each 8×8 block. This is a block-wise low-pass,
  so compare it with the global FFT low-pass from Exp 3.
- Variant: low-pass only chroma (YCbCr) vs. only luma.

### 6. Reconstruction kernel for the 32 → 224 upsample
- Exp 3 treats the bilinear upsample as a fixed low-pass applied to every condition. Make it the variable.
- Kernels, in order: nearest (zero-order hold), bilinear (first-order hold), bicubic, Lanczos, FFT
  zero-padding (ideal sinc).
- Run on clean images and on the aliased and anti-aliased images from Exp 3.

## B. Analysing the model

### 7. Fourier sensitivity heatmap (after Yin et al. 2019, "A Fourier Perspective on Model Robustness")
- Add a single Fourier basis image at each frequency (fx, fy), with fixed ℓ₂ norm, and record the error rate.
  The result is a 32×32 heatmap.
- Draw two maps: leaf error and cross-superclass error. Their difference shows which frequencies flip the
  coarse category.
- Make the maps for Hier-COS and for CE.
- Cost: about 1 hour with conjugate symmetry and a 1000-image subset.

### 8. Hier-COS subspaces as a multiresolution decomposition (recommended first)
- Hier-COS splits z into orthogonal subspaces, one per level from the root down to the leaf. That is
  structurally like a Haar/wavelet decomposition: ancestors are the "coarse coefficients" and the leaf is
  the "detail coefficients".
- Measure the energy in each level's subspace, ‖P_level z‖², as the blur radius r decreases (and under
  aliasing).
- If blur does not move energy from the leaf subspace to the ancestor subspaces, the head never learned that
  "less detail → fall back to coarse". That would explain the negative result in Exp 3.
- Cost: minutes, cached features only.

### 9. Shift invariance and aliasing in the patch embedding
- The ViT patch embedding is a stride-16 convolution, which is downsampling with no anti-aliasing filter.
- Apply sub-pixel and integer circular shifts using the Fourier shift theorem (multiply by a phase ramp).
- Measure how consistent the leaf and superclass predictions stay under shifts.
- A circular shift leaves the magnitude spectrum unchanged. If predictions still flip, that is evidence of
  aliasing inside the backbone (cf. Zhang 2019, "Making Convolutional Networks Shift-Invariant Again").

## C. Analysing the data (no model)

### 10. Spectral discriminability per frequency band
- For each radial frequency band, compute a Fisher ratio twice:
  - between superclasses
  - between leaves within the same superclass
- If superclass separability peaks at lower frequencies than within-superclass leaf separability, the
  hypothesis holds *in the data*, whatever the model does.
- Good opening figure for the report.

### 11. Per-superclass robustness vs. spectral slope
- Fit the slope α of each superclass's mean radial power spectrum (power ∝ 1/f^α).
- Check whether α correlates with how fast that superclass's accuracy drops under blur. For example,
  "large natural outdoor scenes" may hold up while "insects" collapse.

## Suggested order

Best value for effort first:

1. **#8** subspace energy: minutes, and may explain the Exp 3 result.
2. **#1** band-pass sweep: the most direct test of the hypothesis.
3. **#10** data-level discriminability: separates "the data" from "the model".
4. **#2** amplitude/phase swap: cheap and visual.
5. **#7** Fourier heatmap: about 1 hour of compute.
6. The rest (#3–#6, #9, #11) as time allows.

One question could tie them together: *where do hierarchy levels live in frequency, and does the model's
hierarchy reflect it?* #10 answers it for the data, #1/#2/#7 for the model's input, and #8 for the
representation.
