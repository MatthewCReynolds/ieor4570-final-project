# GPT-2 modernization ladder

IEOR 4570 final project by Matthew Reynolds and Rachel Wong. Design doc: [DESIGN.md](DESIGN.md).

For our moonshot final project, we trained a vanilla GPT-2 small (124M) baseline, then added four modern components one at a time
(RoPE, RMSNorm, SwiGLU, multi-head latent attention) and measured what each one yields. Every model saw
the same 3 billion tokens in the same order via same batches in same sequence with same optimizier. RoPE was the whole gain, RMSNorm and SwiGLU tied, and the
latent attention was a small tradeoff with quality for a 5.3x smaller cache.

**Deployed demo:** https://gpt2-ladder-demo.cloud.run/
The deployed model is the final model, with RoPE, RMSNorm, SwiGLU, and MLA.


## Three things to try


1. Choose **Continue**, type `The meaning of life is`, and send it.

What you'll see is the model sort of "finished the sentence" and expands on it. It'll follow along with your initial prompt but it'll be a bit different everytime.
e.g. The meaning of life is: not clear. It is possible to read life and tell yourself that life is a work of art and science.

2. Choose **ask**, then click "What do plants need to grow"

The model will answer your question as if it was a teacher being asked by a student.
e.g. Every plant needs something to grow, and here are the top five things that plants need

3. Choose **ask**, then set the temperature to 1.5, length 260, and then click "What do plants need to grow"

It'll be similar to above
e.g. There are 4 basic plant needs when it comes to growing plants, including: • Sunlight • Moisture Level • Nutrient needs• Soap & Soap. *




## More

- Full results: [results/experiments/ladder/summary.md](results/experiments/ladder/summary.md)
- The experiment and its limits: [docs/EXPERIMENT_DESIGN.md](docs/EXPERIMENT_DESIGN.md)
- Running notes: [RESEARCH_LOG.md](RESEARCH_LOG.md)
- The demo and the cloud procedure: [demo/README.md](demo/README.md), [docs/RUNBOOK.md](docs/RUNBOOK.md)
