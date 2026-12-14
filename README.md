# GPT-2 modernization ladder

IEOR 4570 final project by Matthew Reynolds and Rachel Wong. Design doc: [DESIGN.md](DESIGN.md).

We trained a vanilla GPT-2 small (124M) baseline, then added four modern components one at a time
(RoPE, RMSNorm, SwiGLU, multi-head latent attention) and measured what each one buys. Every model saw
the same 3 billion tokens in the same order. RoPE gave the whole gain, RMSNorm and SwiGLU tied, and
latent attention traded a little quality for a 5.3x smaller cache.

**Deployed demo:** https://gpt2-ladder-demo.cloud.run/

This is an approved Moonshot, a training experiment rather than an agent. What is deployed is a web
page for talking to the final model (`r4-mla`), running on Cloud Run.

## Three things to try

Task 1 needs only a browser. Tasks 2 and 3 need [uv](https://docs.astral.sh/uv/) and run from the repo root.

**1. Talk to the trained model.**

1. Open https://gpt2-ladder-demo.cloud.run/. The first load after a quiet spell can take up to a minute
   while the service starts.
2. Choose **Continue**, type `The meaning of life is`, and send it.

You should see the header read `r4-mla`, `118.6M parameters`, `validation loss 3.180`, and a reply that
streams in word by word. It is different every time, but it should read like this sample from the same
model: fluent and grammatical, and it wanders.

> The meaning of life is dependent on the quality of it. One thing that is known as life is that it’s a
> mystery to man. Life is not something which you can’t know.

**2. Run the whole ladder on toy models** (a few minutes).

```bash
uv sync
uv run python -m mgpt.orchestrate --experiment configs/smoke.yaml --work-dir work
```

You should see six toy runs (`r0-baseline` to `r4-mla`, plus `x2-moe`) train one after another, ending
with a line that the report was written. `work/experiments/smoke/summary.md` then has one row per run.
The numbers mean nothing (tiny models, synthetic data). The point is that the real experiment's code
runs end to end.

**3. Break the loss down by position in the context.** Run this after task 2.

```bash
uv run python -m mgpt.position_loss --experiment configs/smoke.yaml --work-dir work --extrapolate 2
```

You should see a table of loss by context position for each run, compared against the baseline, and the
RoPE runs scored on windows twice their trained length. It is saved to
`work/experiments/smoke/position_loss/position_loss.md`. Each run's average must equal its reported
validation loss; a mismatch is printed as `MISMATCH`.

## More

- Full results: [results/experiments/ladder/summary.md](results/experiments/ladder/summary.md)
- The experiment and its limits: [docs/EXPERIMENT_DESIGN.md](docs/EXPERIMENT_DESIGN.md)
- Running notes: [RESEARCH_LOG.md](RESEARCH_LOG.md)
- The demo and the cloud procedure: [demo/README.md](demo/README.md), [docs/RUNBOOK.md](docs/RUNBOOK.md)
