# Results: ladder

Generated 2026-12-03T05:31:16Z.

Outcome: **complete** after 32h57m of machine time, estimated cost $72.43.

| run | pos | norm | mlp | attn | params (M) | val loss | vs prev | vs base | HellaSwag | tok/s | train time | loss @ equal time | KV floats/token |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| r0-baseline | learned | layernorm | gelu | mha | 124.44 | 3.2300 | - | - | 28.2% ±0.4 | 182,843 | 4h33m | 3.2258 | 18,432 |
| r1-rope | rope | layernorm | gelu | mha | 123.65 | 3.1662 | -0.0638 | -0.0638 | 29.3% ±0.5 | 172,319 | 4h50m | 3.1676 | 18,432 |
| r2-rmsnorm | rope | rmsnorm | gelu | mha | 123.63 | 3.1668 | +0.0006 | -0.0632 | 29.3% ±0.5 | 174,514 | 4h46m | 3.1670 | 18,432 |
| r3-swiglu | rope | rmsnorm | swiglu | mha | 123.65 | 3.1662 | -0.0007 | -0.0639 | 29.6% ±0.5 | 170,663 | 4h52m | 3.1696 | 18,432 |
| r4-mla | rope | rmsnorm | swiglu | mla | 118.61 | 3.1798 | +0.0137 | -0.0502 | 28.6% ±0.5 | 142,916 | 5h49m | 3.2137 | 3,456 |
| x1-baseline-seed2 | learned | layernorm | gelu | mha | 124.44 | 3.2371 | - | +0.0071 | 28.0% ±0.4 | 183,400 | 4h32m | 3.2328 | 18,432 |
| *OpenAI GPT-2 124M (reference)* | learned | layernorm | gelu | mha | 124.44 | 3.2898 | | | 29.5% ±0.5 | | | | 18,432 |

## Tokens needed to match the baseline

Target: the baseline's last learning-curve loss, 3.2256 (evaluation subset), reached at 3,000,238,080 tokens. Each run's own curve is read at the point after which it stays at or below that loss; nothing is extrapolated. Time is training time inside optimizer steps, so a slower component (for example MLA's attention) shows up there.

| run | gap to baseline (final val loss) | tokens to match | vs baseline's tokens | time to match | vs baseline's time |
|---|---:|---:|---|---:|---|
| r1-rope | -0.0638 | 2,093,222,960 | 30.2% fewer tokens | 3h22m | 26.0% less time |
| r2-rmsnorm | -0.0632 | 2,097,774,652 | 30.1% fewer tokens | 3h20m | 26.8% less time |
| r3-swiglu | -0.0639 | 2,087,276,871 | 30.4% fewer tokens | 3h23m | 25.5% less time |
| r4-mla | -0.0502 | 2,215,071,846 | 26.2% fewer tokens | 4h18m | 5.6% less time |

Noise floor: the second baseline seed ended 0.0071 nats from the first. This is one pair of seeds, so it is a rough estimate; gaps smaller than it are marked as within noise.

How to read this:

- **val loss** is next-token cross-entropy in nats on the full held-out split, identical tokens for every run. Lower is better.
- **vs prev / vs base** are differences in val loss against the previous rung and against the baseline. Negative means the added component helped.
- Every run saw the same number of training tokens (the fixed budget). **loss @ equal time** instead reads each run's curve at the training time of the fastest run (4h32m), which is the fair comparison if a component makes steps slower. It uses the periodic evaluation subset, so compare it across runs, not against the val loss column.
- **HellaSwag** is multiple-choice accuracy (chance = 25%), ± one standard error.
- **KV floats/token** is how many numbers an inference-time attention cache must hold per token across all layers; it is what multi-head latent attention is designed to shrink.
- The reference row is OpenAI's released GPT-2 scored with the same code. It was trained on different data for far longer, so it is context, not a rung.
- A single run per rung cannot tell a real gap from seed noise. The optional `x1-baseline-seed2` run measures that noise; treat gaps smaller than it as ties.
