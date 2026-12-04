# Experimental design

This is the "what are we measuring and why should anyone believe it" document.
For how to run it, see [RUNBOOK.md](RUNBOOK.md).

## The question

GPT-2 (2019) and a 2025 open model such as DeepSeek-V2 share one skeleton, the
decoder-only transformer, but nearly every part inside it has been replaced.
**Which of those replacements actually buys something when you train a small
model on a small budget, and how much?**

We answer it the way Professor Peticolas framed it: train our own vanilla GPT-2
baseline, then add modern components one at a time and measure what each one
buys at a fixed compute budget.

## The ladder

Each rung keeps everything from the rung above it and swaps exactly one
component. All are GPT-2 small sized (12 layers, 12 heads, width 768, context
1024, GPT-2 BPE vocabulary).

| Run | Change from the previous rung | Position | Norm | Feed-forward | Attention | Parameters |
|---|---|---|---|---|---|---:|
| `r0-baseline` | vanilla GPT-2 small | learned absolute | LayerNorm | GELU, 4x | multi-head | 124,439,808 |
| `r1-rope` | rotary position embeddings | **RoPE** | LayerNorm | GELU, 4x | multi-head | 123,653,376 |
| `r2-rmsnorm` | RMSNorm | RoPE | **RMSNorm** | GELU, 4x | multi-head | 123,634,176 |
| `r3-swiglu` | SwiGLU at matched size | RoPE | RMSNorm | **SwiGLU, 8/3x** | multi-head | 123,646,464 |
| `r4-mla` | multi-head latent attention | RoPE (decoupled) | RMSNorm | SwiGLU, 8/3x | **MLA** | 118,612,992 |

Optional runs (configs/ladder.yaml). x1-baseline-seed2 was turned on and ran; x2-moe stayed off.

| Run | What it is for | Parameters |
|---|---|---:|
| `x1-baseline-seed2` | The baseline again with a different seed. Its gap to `r0` is the run-to-run noise: any difference between rungs smaller than that is a tie. | 124,439,808 |
| `x2-moe` | Stretch goal: DeepSeekMoE-style mixture of experts in place of the dense SwiGLU (1 shared + 8 routed experts, top-2). | 231,938,928 |

The parameter counts are checked two ways: `tests/test_model.py` asserts them
against numbers derived by hand (below), and the baseline's count is the
published GPT-2 small figure.

`tests/test_config.py::test_ladder_changes_exactly_one_switch_per_rung` fails
if any rung differs from its predecessor by more than its one switch, or if
any two rungs have different training settings. The design cannot drift by a
stray edit to the YAML.

### Why this order

RoPE first because MLA requires it (MLA's position signal *is* a rotary key).
RMSNorm and SwiGLU next because they are independent drop-in swaps. MLA last
because it is the largest change and the one we are least sure about at this
scale. If the budget runs out partway, the runs that finished are still a
complete, interpretable prefix of the ladder.

## What "fixed compute budget" means here

Every run trains on the same number of tokens: `train.max_tokens`
(3.0 billion = 11,445 optimizer steps of 262,144 tokens; the code default is 2.0B). That is the
budget. Concretely, every run gets:

- **the same batches in the same order.** The batch for step *s* is a pure
  function of `(seed, s)`, see `TokenData.train_batch`; there is no data-loader
  state. Rung-to-rung comparisons are therefore paired: differences come from
  the architecture, not from which text a run happened to see;
- **the same optimizer recipe**: AdamW (betas 0.9/0.95, weight decay 0.1 on
  matrices only), peak learning rate 6e-4 with 400 warmup steps and cosine
  decay to 10%, gradient clipping at 1.0, bf16 autocast, no dropout;
- **the same evaluation tokens**: fixed validation windows, independent of
  batch size.

Equal tokens is not the only reasonable reading of "equal compute": a component
that makes each step slower gets more GPU time for the same tokens. So every
run also logs cumulative training time at every evaluation, and the report has
a second view, **loss at equal training time**, read off each run's curve at
the training time of the fastest run. If a rung wins at equal tokens but loses
at equal time, the table shows it.

## What we measure

| Metric | Where it comes from | Notes |
|---|---|---|
| Validation loss (nats/token) | full held-out split, ~10M tokens, at the end of each run | the headline number; periodic evals during training use a fixed 1.3M-token subset to draw curves |
| Loss at equal training time | interpolated from the periodic evals | the "equal wall-clock" view |
| HellaSwag accuracy | 10,042 validation items, scored by average per-token loss of each ending | a benchmark none of the models trained on; chance is 25% |
| Throughput (tokens/s), step time | measured on the training GPU | cost of each component |
| Parameters, by group | counted | SwiGLU is matched to the GELU MLP; MLA is smaller (see below) |
| Loss by position in the window | `mgpt.position_loss`, on each run's final checkpoint, whole validation split | how fast loss falls with more context (positions bucketed 1, 2-4, 5-16, ..., 257-1024), paired against the baseline window by window; its mean over positions must equal the reported validation loss, and is checked |
| Loss past the trained length | `mgpt.position_loss --extrapolate 2` | RoPE rungs only, rotary tables extended to 2048, no fine-tuning; learned positions cannot run there and are listed as such |
| KV-cache size per token | computed analytically | what MLA is *for*: 18,432 numbers per token for standard attention vs 3,456 for MLA (5.3x smaller) |
| OpenAI GPT-2 124M, same eval code | `mgpt.evaluate --pretrained gpt2` | context row. It also validates our eval: `tests/test_evaluate.py` checks our model with OpenAI's weights against the reference implementation logit for logit |

## Data

FineWeb-edu, the `sample-10BT` subset, pinned to dataset commit `87f09149`.
Tokenised once with the GPT-2 BPE (tiktoken) into checksummed shards: the first
~10M tokens of documents are the validation split, the next 3.0B tokens are
training. Each document is prefixed with `<|endoftext|>`. Windows are drawn uniformly at random, with
replacement, so a 3.0B budget over 3.0B tokens exposes each token about once on average. About 37% of
the text is never seen and about 26% is seen twice or more. At 124M parameters that repetition is
harmless (a few epochs are nearly as good as fresh data), and every rung sees exactly the same windows.

## The components

Code for all of these is in [`mgpt/model.py`](../mgpt/model.py).

**Baseline.** GPT-2 exactly: pre-norm blocks, learned absolute positions,
LayerNorm (eps 1e-5), GELU (tanh approximation) MLP with 4x expansion, biases
everywhere, tied input/output embeddings, N(0, 0.02) init with residual
projections scaled by 1/sqrt(2 * layers).

**RoPE** (Su et al., 2021). No position embedding is added to the input.
Instead each attention layer rotates query and key vectors by an angle
proportional to position, so their dot product depends only on relative
offset. Removes the 1024 x 768 position table (-786,432 parameters).

**RMSNorm** (Zhang & Sennrich, 2019). Rescales to unit root-mean-square with a
learned gain; no mean subtraction, no bias. 25 norms each lose a 768-wide bias
(-19,200 parameters).

**SwiGLU** (Shazeer, 2020; used in LLaMA). `W_out(SiLU(W_gate x) * (W_up x))`.
Three matrices instead of two, so the hidden width is 8/3 x 768 = 2048, which
gives exactly the weight count of the 4x GELU MLP (3 x 768 x 2048 =
2 x 768 x 3072). With biases kept on, the net change is +1,024 per block.

**MLA** (DeepSeek-V2, 2024). Keys and values are not projected from the hidden
state directly: the hidden state is compressed to a 256-wide latent, and every
head's content key and value are expanded back out of it. Queries go through
their own 384-wide latent. Because rotation does not commute with the
expansion, position is carried by a separate small rotary component
(32 dims per head) concatenated to each head's query and key; the rotary key is
shared across heads. Ratios follow the paper (KV latent = 4 x head dim, rotary
= head dim / 2), and the two latents are RMS-normalised as in DeepSeek's
released code. Per block the attention drops from 2,362,368 to 1,942,912
parameters (-419,456), so this rung is about 4% smaller overall. That is
inherent to the technique, and the table reports it rather than hiding it.

**MoE** (DeepSeekMoE, 2024), stretch. Each feed-forward becomes 1 shared expert
plus 8 routed experts of which the top 2 run per token, each expert a SwiGLU of
width 682, so the *active* width per token matches the dense layer while total
parameters roughly double. Gates are the un-renormalised softmax scores; an
expert-level balance loss (coefficient 0.01) discourages routing collapse. The
auxiliary loss is optimised but never included in reported losses. One wrinkle:
the balance loss is computed per forward pass, so for this run (only) the
micro-batch size is part of the objective rather than a pure memory setting.
It is therefore fixed in the run's identity, and if the trainer has to halve it
after an out-of-memory error the result file records the size actually used.

## What this design cannot tell you

These travel with the numbers. They are not fine print.

1. **One seed per rung.** A gap between two rungs might be noise. Run
   `x1-baseline-seed2` if at all possible and treat anything smaller than the
   r0-vs-x1 gap as a tie.
2. **Hyperparameters were chosen for the baseline.** The learning rate and
   schedule are a standard GPT-2 recipe and are not re-tuned per rung. A
   component that wants a different learning rate is being handicapped; a real
   speed-up from "this lets you train with a higher LR" would be missed.
3. **Order matters.** This is a cumulative ladder, not a factorial design. The
   measured effect of SwiGLU is its effect *given RoPE and RMSNorm*.
4. **Short training.** 3B tokens is far from convergence for a 124M model.
   Components that help early optimisation look better here than they might at
   20B tokens, and vice versa.
5. **MLA is judged on the wrong axis by loss alone.** It is an inference-memory
   technique. Matching the previous rung's loss with a 5.3x smaller KV cache
   would be a success; we report the cache size next to the loss for that reason.
6. **MLA changes two things at once**: low-rank attention *and* a different
   (decoupled, lower-dimensional) rotary scheme. They cannot be separated here.
7. **OpenAI's GPT-2 is not a fair opponent.** It was trained on different data
   for far longer. On FineWeb-edu validation it is out of distribution; on
   HellaSwag it has the advantage of much more training. It is a reference
   point, not a rung.
8. **Throughput is hardware- and compiler-specific.** Tokens/s on one A100 with
   `torch.compile` says little about another setup. If compilation falls back to
   eager mode for a run, the result file records `compiled: false` and that
   run's timing is not comparable.

## References

- Radford et al., 2019. *Language Models are Unsupervised Multitask Learners* (GPT-2).
- Su et al., 2021. *RoFormer: Enhanced Transformer with Rotary Position Embedding*. arXiv:2104.09864.
- Zhang & Sennrich, 2019. *Root Mean Square Layer Normalization*. arXiv:1910.07467.
- Shazeer, 2020. *GLU Variants Improve Transformer*. arXiv:2002.05202.
- DeepSeek-AI, 2024. *DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model*. arXiv:2405.04434 (MLA: section 2.1 and appendix C).
- Dai et al., 2024. *DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models*. arXiv:2401.06066.
- Penedo et al., 2024. *The FineWeb Datasets*. arXiv:2406.17557.
- Zellers et al., 2019. *HellaSwag: Can a Machine Really Finish Your Sentence?* arXiv:1905.07830.
- Karpathy, *nanoGPT* and *build-nanogpt*; Jordan et al., *modded-nanogpt*. The training recipe and the idea of measuring architectural changes at a fixed budget follow these.
