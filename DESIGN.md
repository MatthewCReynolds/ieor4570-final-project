# Design Doc 

GPT-2 Modernization by Matthew Reynolds and Rachel Wong

(To note, it's a little confusing on the courseworks the original design doc info vs the Moonshot design doc info. We err'd towards following just the details in the Moonshot on outlining our process, results, findings, and )

## Our Proposal and outcome

The project pitched to the professor was for us to explore creating a several layers of language models at the GPT-2 scale that incorporated architectures found in modern language models to see what their individual gains are. To do this, we trained a base GPT-2 scale LLM and modernized it one piece at a time.

r0 -> r1 (RoPE) -> r2 -> (RMSNorm) -> r3 (SwiGLU) -> r4 (MLA)

We trained each version on the same batches, in the same order, on the same optimizer, on the Fineweb-edu dataset (3 billion tokens). 

## Our Process

We kick started this project by sitting down and reading through the original paper to build our understanding. From there we used Claude to build out our test suite and match implementation to the originl papers. Once we validated everything at a toy-scale locally, we stood up a Google Cloud instance with some tight constraints to make sure everything was within budget, and started the training process.

## Our Findings

To check intra model variance, we re ran the original baseline with a secondary seed. Findings a noise of 0.0071 nats. In the end we found that RoPE was the totality of the gain at -0.064, 9x the model noise and beats the baseline's final loss with 30% fewer tokens. Within that result, we found that RoPE's gain was found by the 32nd token of context. RMSNorm and SwiGLU statistically tie, with 0.0006 and -0.0007 respectively, well within the noise. And lastly MLA was a trade off in favor of memory, coming out 0.014 worse and 16% slower to train, yet resuting in a 5.3x smaller KV-Cache.

| run | val loss | vs previous rung | HellaSwag | tokens/s |
|---|---:|---:|---:|---:|
| r0-baseline | 3.2300 | | 28.2% | 182.8k |
| r1-rope | 3.1662 | −0.0638 | 29.3% | 172.3k |
| r2-rmsnorm | 3.1668 | +0.0006 | 29.3% | 174.5k |
| r3-swiglu | 3.1662 | −0.0007 | 29.6% | 170.7k |
| r4-mla | 3.1798 | +0.0137 | 28.6% | 142.9k |
| x1-baseline-seed2 | 3.2371 | +0.0071 vs r0 | 28.0% | 183.4k |
| OpenAI GPT-2 124M | 3.2898 | | 29.5% | |


## Experiment Design

We constructed this project as a ladder. Each rung builds on the prior with just one new change. We began with RoPE since MLA is dependent on it, and MLA last since we theorized it would be the most likely to be problematic. To keep intra rung training consistent, we trained on the fineweb-edu dataset, using the same batches, in the same order, with the same optimizer. 

Finally, we validated with HellaSwag, using OpenAI's weights it achieved a 29.5% against the 29.6% published.


## Failures && Lessons Learned

If we were to redo this project, or had more time, we'd want to do several seeds per rung to explore the true variation at each rung. Another consideration was that we only had one learning rate for all the rungs, which isn't the biggest flaw, but it's possible one of the components would have needed a different rate would have been handicapped by that. I would've liked to throw more tokens at each of the models, while 3B tokens are a lot, I think we were short of convergence at this scale.


## Differences from Original Proposal

In the end there were a few differences from what we originally proposed. We ended up training on 3B, 50% more than the 2 we proposed. We also added the sixth run realizing there would be a need to have a controlled run to see the intra run variance to see how impactful the actual architectural changes are. Professor Peticolas made a suggestion to experiment with Karpathy's Autoresearch, we did not have the credit's available or time to keep tinkering around and training new models like we would have liked. We also added several new measurements for evaluation beyond the proposed, including tokens each rung needs to match the baseline, loss at equal training time, and loss by position in context window.



