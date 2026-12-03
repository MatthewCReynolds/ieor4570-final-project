# Loss by position in the context window: ladder

Whole validation split, 9,765 windows of 1024 tokens, the same windows for every run. Position *p* means predicting a token from the *p* tokens before it. Loss in nats/token.

## Loss by position

| Run | 1 | 2-4 | 5-16 | 17-64 | 65-256 | 257-1024 | all | trainer's val_loss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `r0-baseline` | 6.0527 | 4.8908 | 4.0480 | 3.5231 | 3.2702 | 3.1787 | 3.2300 | 3.2300 |
| `r1-rope` | 6.0225 | 4.8938 | 4.0101 | 3.4599 | 3.2036 | 3.1149 | 3.1662 | 3.1662 |
| `r2-rmsnorm` | 6.0194 | 4.8915 | 4.0097 | 3.4607 | 3.2041 | 3.1155 | 3.1668 | 3.1668 |
| `r3-swiglu` | 6.0501 | 4.8873 | 3.9951 | 3.4536 | 3.2016 | 3.1159 | 3.1662 | 3.1662 |
| `r4-mla` | 5.8928 | 4.8536 | 4.0060 | 3.4689 | 3.2186 | 3.1291 | 3.1798 | 3.1798 |
| `x1-baseline-seed2` | 6.0497 | 4.8967 | 4.0527 | 3.5292 | 3.2770 | 3.1860 | 3.2371 | 3.2371 |

## Difference from `r0-baseline`, paired by window

Negative is better. ± is one standard error of the per-window difference; "tie" means the gap is under two standard errors. This is evaluation noise only: training noise (another seed) is not in it, see `x1-baseline-seed2`.

| Run | 1 | 2-4 | 5-16 | 17-64 | 65-256 | 257-1024 |
|---|---:|---:|---:|---:|---:|---:|
| `r1-rope` | -0.0302 ± 0.0084 | +0.0030 ± 0.0048 (tie) | -0.0380 ± 0.0025 | -0.0633 ± 0.0013 | -0.0665 ± 0.0006 | -0.0638 ± 0.0003 |
| `r2-rmsnorm` | -0.0334 ± 0.0083 | +0.0007 ± 0.0048 (tie) | -0.0384 ± 0.0025 | -0.0625 ± 0.0013 | -0.0661 ± 0.0006 | -0.0632 ± 0.0003 |
| `r3-swiglu` | -0.0027 ± 0.0083 (tie) | -0.0035 ± 0.0049 (tie) | -0.0529 ± 0.0025 | -0.0695 ± 0.0013 | -0.0686 ± 0.0006 | -0.0628 ± 0.0004 |
| `r4-mla` | -0.1600 ± 0.0085 | -0.0372 ± 0.0049 | -0.0420 ± 0.0024 | -0.0543 ± 0.0013 | -0.0516 ± 0.0006 | -0.0496 ± 0.0003 |
| `x1-baseline-seed2` | -0.0031 ± 0.0084 (tie) | +0.0059 ± 0.0045 (tie) | +0.0047 ± 0.0023 | +0.0061 ± 0.0012 | +0.0068 ± 0.0006 | +0.0073 ± 0.0003 |

## Beyond the trained length (2048 tokens, trained on 1024)

Each RoPE run scored on longer windows. *Inside* is positions 1 to the trained length of those same windows, *beyond* is the rest; the gap is paired by window.

| Run | inside | beyond | gap |
|---|---:|---:|---:|
| `r0-baseline` | | cannot run: learned positions stop at 1024 | |
| `r1-rope` | 3.1677 | 4.7102 | +1.5426 ± 0.0057 |
| `r2-rmsnorm` | 3.1685 | 4.7238 | +1.5554 ± 0.0058 |
| `r3-swiglu` | 3.1676 | 4.6787 | +1.5111 ± 0.0058 |
| `r4-mla` | 3.1818 | 5.0348 | +1.8530 ± 0.0066 |
| `x1-baseline-seed2` | | cannot run: learned positions stop at 1024 | |

_Generated 2026-12-03T18:16:45Z by `mgpt.position_loss`._
