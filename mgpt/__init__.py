"""mgpt: a GPT-2 modernization ladder.

Train a vanilla GPT-2 baseline, then add modern components one at a time
(rotary embeddings, RMSNorm, SwiGLU, DeepSeek-style multi-head latent
attention) and measure what each buys at a fixed training-token budget.
"""

__version__ = "0.1.0"
