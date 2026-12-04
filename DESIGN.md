# Design: the GPT-2 modernization ladder

Details: [docs/EXPERIMENT_DESIGN.md](docs/EXPERIMENT_DESIGN.md).

## User story

As a student or practitioner who trains small language models on a limited budget, I want to know which of the changes made since GPT-2 actually improve a model of my size, and by how much, so that I spend my compute on the upgrades that pay off instead of copying whatever the largest labs use.

## Design

We train vanilla GPT-2 small, then add one modern component at a time. Each rung keeps everything from the rung before it and changes exactly one thing:

```
r0 (GPT-2) -> r1 (+RoPE) -> r2 (+RMSNorm) -> r3 (+SwiGLU) -> r4 (+MLA)

where

r0        GPT-2 small: learned positions, LayerNorm, GELU MLP, multi-head attention
+RoPE     rotary position embeddings
+RMSNorm  simpler normalization
+SwiGLU   gated feed-forward, matched in size to the GELU MLP
+MLA      DeepSeek's multi-head latent attention
```
RoPE comes first because MLA depends on it. MLA comes last because it is the biggest change and the one we were least sure about. Two optional runs exist: the baseline with a second seed, to measure run-to-run noise, and a mixture-of-experts version of r4 (not run: no budget left).

The comparison is only fair if everything else is identical. Every rung trains on 3 billion tokens of FineWeb-edu, sees the same batches in the same order, and uses the same optimizer, learning rate schedule and evaluation windows. A test fails if any rung differs from the one before it by more than one switch, so the design cannot drift through a careless config edit.

The pipeline reads its settings from a YAML file and FineWeb-edu from Hugging Face, and writes checkpoints, metrics and results to a Cloud Storage bucket. Training runs on one A100 GPU VM in Compute Engine. Scripts on a laptop launch the VM, watch it, and restart it if a spot instance is preempted. Training checkpoints every ten minutes and resumes from the last good checkpoint, so a preemption costs at most ten minutes of work. The same code runs a tiny version of the whole ladder (configs/smoke.yaml) on a laptop CPU in a few minutes, which is how we test it.

## Evaluation

The main measure is validation loss on about 10 million held-out tokens (lower is better). We also report:

- **HellaSwag accuracy**, a benchmark none of the models trained on (chance is 25%).
- **Loss at equal training time**, because a component can win per token but lose per GPU-hour.
- **Tokens to match the baseline**: how much earlier a rung reaches r0's final loss.
- **KV-cache size per token**, the thing MLA is designed to shrink (18,432 numbers per token for
  standard attention vs 3,456 for MLA).
- **Loss by position in the context window** (mgpt/position_loss.py): where each change helps,
  with little context or a lot. It also tests RoPE models on 2048-token windows, twice their
  training length.

We trust the numbers because the evaluation is checked against known answers. Our evaluation code, loaded with OpenAI's real GPT-2 weights, matches the reference implementation logit for logit. The position analysis must average back to exactly the validation loss each run reported. Every rung is scored on the same text, so differences between rungs are paired. A gap smaller than the second-seed noise floor counts as a tie.

## Token cost

This project trains models rather than calling an LLM, so the cost is GPU time, not API tokens. Each rung processes 3 billion training tokens, 11,445 optimizer steps of 262,144 tokens. The GPU check on 2026-12-01 measured 137k to 177k tokens/s on a spot A100 at $2.21/h. The five rungs plus the second-seed baseline actually took 32h57m of machine time, about $72.43, or roughly $10 to $13 per rung (one task). A spending guard stops training if the estimated cost reaches the cap ($85 by default).

## Metrics

If many people used this pipeline to compare architectures, we would track:

- Cost per completed run and per rung, against the projection.
- Throughput (tokens per second) and step time per component and per GPU type.
- Preemptions per run and minutes of work lost to each.
- Failed runs and their causes (out of memory, NaN losses, storage errors).
- Spread of results across seeds, so users know how big a gap must be to mean anything.

## Risks

**MLA at small scale.** It was designed for models far larger than ours, it is the most complex component, and it makes the model about 4% smaller. We were least sure it would train stably or help at 124M parameters. It trained stably, but was 0.014 nats worse than r3 (about 2x the noise floor) and 16% slower per step, for a KV cache 5.3x smaller. It is a memory trade, not a gain.

**One seed per rung.** Small gaps between rungs could be noise. The second-seed baseline is the guard against over-reading them. It ran: the noise floor is 0.0071 nats. RoPE's gain is about 9x that; RMSNorm (+0.0006) and SwiGLU (-0.0007) are ties.

**Cloud reliability.** Spot GPUs can disappear at any moment and the cloud scripts had never run against real Google Cloud. We built resume-from-checkpoint and a cheap rehearsal stage to find
problems before spending GPU money. There were 13 preemptions, all restarted by the watcher and resumed from their last checkpoint. The save at preemption never fired, so each resume used the 10-minute checkpoint (about 70 minutes redone in total; cause unknown).

**Budget and quota.** GPU quota approval can take days, and a full run takes most of a day. The ladder order means a partial run is still useful. The whole ladder and the second seed finished, under the $85 cap.

**One learning rate for all rungs.** We used GPT-2's recipe for every rung. A component that prefers a different learning rate may look worse than it really is.
