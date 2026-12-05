# FGVC-Aircraft DCT band attenuation

Frozen ImageNet ResNet-18 at 160 px. 3,333 test images and 3 training seed(s). This invocation took 19.9 minutes on cpu.

Each band is attenuated separately. Block means are retained. Removed energy is the fraction of all non-DC energy removed before clipping. Family scores refer to the family of the predicted variant.

| Condition | Removed AC energy | Clipped pixels | CE variant | Hier-COS variant | CE within family given error | Hier-COS within family given error | Hier-COS − CE (95% interval, pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| clean | 0.00% | 0.00% | 33.91% | 31.73% | 13.51% | 16.20% | +2.69 [+1.69, +3.71] |
| low_0.25 | 39.53% | 0.04% | 31.58% | 29.30% | 13.51% | 15.46% | +1.96 [+0.99, +2.84] |
| low_0.5 | 67.77% | 0.05% | 22.69% | 21.54% | 9.57% | 11.82% | +2.24 [+1.47, +3.00] |
| low_0.75 | 84.71% | 0.06% | 10.12% | 10.15% | 4.82% | 7.31% | +2.49 [+1.89, +3.18] |
| low_1.0 | 90.35% | 0.08% | 4.02% | 3.97% | 1.80% | 2.52% | +0.72 [+0.30, +1.15] |
| mid_0.25 | 3.41% | 0.24% | 33.37% | 31.53% | 13.42% | 16.30% | +2.88 [+1.90, +3.91] |
| mid_0.5 | 5.85% | 0.33% | 32.54% | 30.31% | 13.21% | 15.73% | +2.52 [+1.45, +3.49] |
| mid_0.75 | 7.31% | 0.43% | 29.90% | 27.85% | 11.90% | 14.56% | +2.66 [+1.73, +3.61] |
| mid_1.0 | 7.80% | 0.54% | 26.52% | 25.55% | 11.08% | 13.30% | +2.22 [+1.39, +3.13] |
| high_0.25 | 0.81% | 0.24% | 33.78% | 31.69% | 13.29% | 16.27% | +2.98 [+1.91, +4.04] |
| high_0.5 | 1.38% | 0.29% | 33.76% | 31.30% | 13.47% | 16.07% | +2.60 [+1.56, +3.64] |
| high_0.75 | 1.73% | 0.34% | 33.39% | 31.09% | 13.30% | 16.17% | +2.87 [+1.87, +3.84] |
| high_1.0 | 1.84% | 0.39% | 32.82% | 30.55% | 13.12% | 16.24% | +3.13 [+2.12, +4.17] |

Within-family fractions pool predictions across head seeds. Intervals resample test images jointly across methods and keep the fitted heads fixed. The intervals are pointwise.

## Matched variant accuracy

Within each band, interpolate each method's within-family error fraction at three points in the overlapping variant-accuracy interval. These are descriptive curve comparisons.

| Band | Matched variant accuracy | CE within family | Hier-COS within family | Difference (pp) |
|---|---:|---:|---:|---:|
| low | 10.95% | 5.13% | 7.63% | +2.50 |
| low | 17.88% | 7.75% | 10.37% | +2.62 |
| low | 24.80% | 10.51% | 13.35% | +2.84 |
| mid | 27.83% | 11.40% | 14.54% | +3.14 |
| mid | 29.13% | 11.71% | 15.16% | +3.45 |
| mid | 30.43% | 12.16% | 15.78% | +3.62 |
| high | No shared interval | — | — | — |

### Across bands

Compare bands within each head over the accuracy range shared by low, middle and high attenuation.

| Head | Matched variant accuracy | Low within family | Middle within family | High within family |
|---|---:|---:|---:|---:|
| ce_mlp | 33.10% | 13.51% | 13.35% | 13.21% |
| ce_mlp | 33.37% | 13.51% | 13.42% | 13.30% |
| ce_mlp | 33.64% | 13.51% | 13.47% | 13.41% |
| hiercos | 30.85% | 15.93% | 15.98% | 16.20% |
| hiercos | 31.14% | 16.02% | 16.12% | 16.15% |
| hiercos | 31.44% | 16.11% | 16.26% | 16.14% |

![DCT band attenuation results](dct_ablation.png)
