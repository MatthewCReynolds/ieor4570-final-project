# Results: rehearsal

Generated 2026-12-01T19:00:53Z.

Outcome: **complete** after 48m41s of machine time, estimated cost $0.24.

| run | pos | norm | mlp | attn | params (M) | val loss | vs prev | vs base | HellaSwag | tok/s | train time | loss @ equal time | KV floats/token |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| r0-baseline | learned | layernorm | gelu | mha | 3.32 | 7.2597 | - | - | 26.0% ±4.4 | 1,938 | 5m17s | 7.2167 | 256 |
| r1-rope | rope | layernorm | gelu | mha | 3.32 | 7.1211 | -0.1386 | -0.1386 | 28.0% ±4.5 | 1,655 | 6m11s | 7.1357 | 256 |
| r2-rmsnorm | rope | rmsnorm | gelu | mha | 3.32 | 7.2246 | +0.1034 | -0.0352 | 27.0% ±4.4 | 1,803 | 5m40s | 7.2018 | 256 |
| r3-swiglu | rope | rmsnorm | swiglu | mha | 3.32 | 7.1443 | -0.0803 | -0.1155 | 27.0% ±4.4 | 1,989 | 5m09s | 7.1050 | 256 |
| r4-mla | rope | rmsnorm | swiglu | mla | 3.33 | 7.1711 | +0.0268 | -0.0887 | 27.0% ±4.4 | 1,747 | 5m51s | 7.1541 | 144 |

## Tokens needed to match the baseline

Target: the baseline's last learning-curve loss, 7.2116 (evaluation subset), reached at 614,400 tokens. Each run's own curve is read at the point after which it stays at or below that loss; nothing is extrapolated. Time is training time inside optimizer steps, so a slower component (for example MLA's attention) shows up there.

| run | gap to baseline (final val loss) | tokens to match | vs baseline's tokens | time to match | vs baseline's time |
|---|---:|---:|---|---:|---|
| r1-rope | -0.1386 | 385,831 | 37.2% fewer tokens | 4m07s | 21.9% less time |
| r2-rmsnorm | -0.0352 | 534,618 | 13.0% fewer tokens | 4m44s | 10.3% less time |
| r3-swiglu | -0.1155 | 403,461 | 34.3% fewer tokens | 3m22s | 36.2% less time |
| r4-mla | -0.0887 | 428,275 | 30.3% fewer tokens | 4m15s | 19.3% less time |

No `x1-baseline-seed2` result yet, so there is no measured noise floor: treat small gaps as inconclusive.

How to read this:

- **val loss** is next-token cross-entropy in nats on the full held-out split, identical tokens for every run. Lower is better.
- **vs prev / vs base** are differences in val loss against the previous rung and against the baseline. Negative means the added component helped.
- Every run saw the same number of training tokens (the fixed budget). **loss @ equal time** instead reads each run's curve at the training time of the fastest run (5m09s), which is the fair comparison if a component makes steps slower. It uses the periodic evaluation subset, so compare it across runs, not against the val loss column.
- **HellaSwag** is multiple-choice accuracy (chance = 25%), ± one standard error.
- **KV floats/token** is how many numbers an inference-time attention cache must hold per token across all layers; it is what multi-head latent attention is designed to shrink.
- The reference row is OpenAI's released GPT-2 scored with the same code. It was trained on different data for far longer, so it is context, not a rung.
- A single run per rung cannot tell a real gap from seed noise. The optional `x1-baseline-seed2` run measures that noise; treat gaps smaller than it as ties.
