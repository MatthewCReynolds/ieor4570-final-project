"""The model: GPT-2, with each classic component swappable for a modern one.

With the default config this is exactly GPT-2 small -- the parameter names
match OpenAI's checkpoint, so the original weights load straight in (that is
how the tests prove the baseline is faithful). Four config switches each
replace one component:

    pos_encoding: learned -> rope      rotary position embeddings on q and k
    norm:         layernorm -> rmsnorm RMSNorm (no mean subtraction, no bias)
    mlp:          gelu -> swiglu       gated SiLU MLP at matched parameter count
    attention:    mha -> mla           DeepSeek-V2 multi-head latent attention

and ``mlp: moe`` is the stretch goal: a DeepSeekMoE-style mixture of experts.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from mgpt.config import ModelConfig

# --------------------------------------------------------------------------
# Normalisation
# --------------------------------------------------------------------------


class RMSNorm(nn.Module):
    """Root-mean-square norm (Zhang & Sennrich 2019), as used in LLaMA.

    Rescales to unit RMS with a learned per-channel gain. Unlike LayerNorm it
    does not subtract the mean and has no bias.
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()  # normalise in float32 even under bf16 autocast
        out = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return out.type_as(x) * self.weight


def make_norm(cfg: ModelConfig) -> nn.Module:
    if cfg.norm == "rmsnorm":
        return RMSNorm(cfg.n_embd)
    return nn.LayerNorm(cfg.n_embd, eps=1e-5, bias=cfg.bias)


# --------------------------------------------------------------------------
# Rotary position embeddings
# --------------------------------------------------------------------------


def build_rope_cache(seq_len: int, dim: int, base: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    """cos/sin tables of shape (seq_len, dim/2) for rotating ``dim``-wide vectors."""
    if dim % 2 != 0:
        raise ValueError(f"rotary dim must be even, got {dim}")
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    angles = torch.outer(torch.arange(seq_len, dtype=torch.float32), inv_freq)
    return angles.cos(), angles.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate the last dim of ``x`` (..., T, D) by position-dependent angles.

    Dimension i is paired with dimension i + D/2. Because q and k are rotated
    the same way, their dot product depends only on the *difference* of their
    positions -- which is the whole point of RoPE.
    """
    d = x.shape[-1] // 2
    x1, x2 = x[..., :d], x[..., d:]
    cos, sin = cos.to(x.dtype), sin.to(x.dtype)
    return torch.cat((x1 * cos + x2 * sin, x2 * cos - x1 * sin), dim=-1)


# --------------------------------------------------------------------------
# Attention
# --------------------------------------------------------------------------


class CausalSelfAttention(nn.Module):
    """Standard multi-head self-attention (GPT-2), optionally with RoPE."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_head = cfg.n_head
        self.dropout = cfg.dropout
        self.c_attn = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=cfg.bias)
        self.c_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.resid_dropout = nn.Dropout(cfg.dropout)
        self.use_rope = cfg.pos_encoding == "rope"
        if self.use_rope:
            cos, sin = build_rope_cache(cfg.block_size, cfg.head_dim, cfg.rope_base)
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.c_attn(x).split(C, dim=2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)  # (B, H, T, hd)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        if self.use_rope:
            q = apply_rope(q, self.rope_cos[:T], self.rope_sin[:T])
            k = apply_rope(k, self.rope_cos[:T], self.rope_sin[:T])
        y = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.dropout if self.training else 0.0, is_causal=True
        )
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.c_proj(y))


class MultiHeadLatentAttention(nn.Module):
    """Multi-head latent attention (DeepSeek-V2, arXiv:2405.04434, section 2.1).

    Keys and values are not projected from the hidden state directly. Instead
    the hidden state is compressed to a small latent ``c_kv`` and every head's
    content key and value are expanded back out of it. At inference only the
    latent (plus one small rotary key) has to be cached per token, instead of
    full keys and values for every head -- that is what MLA buys.

    RoPE cannot be applied to keys that are re-expanded from a latent (the
    rotation would not commute with the up-projection), so the paper
    *decouples* it: each head's query/key is the concatenation of a content
    part (no position information) and a small rotary part, and the rotary key
    is shared by all heads.

        c_q  = norm(W_dq h)            c_kv = norm(W_dkv h)
        q_i  = [ W_uq c_q ; RoPE(W_qr c_q) ]_i
        k_i  = [ W_uk c_kv ; RoPE(W_kr h) ]      (rotary part shared across heads)
        v_i  = [ W_uv c_kv ]_i
        out  = W_o concat_i( softmax(q_i k_i^T / sqrt(d_c + d_r)) v_i )
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_head = cfg.n_head
        self.dropout = cfg.dropout
        self.d_c = cfg.head_dim  # content dims per head
        self.d_r = cfg.mla_rope_dim_  # rotary dims per head
        inner = cfg.n_head * self.d_c

        self.q_down = nn.Linear(cfg.n_embd, cfg.mla_q_latent_dim, bias=False)  # W_dq
        self.q_norm = RMSNorm(cfg.mla_q_latent_dim)
        self.q_up = nn.Linear(cfg.mla_q_latent_dim, inner, bias=False)  # W_uq
        self.q_rope = nn.Linear(cfg.mla_q_latent_dim, cfg.n_head * self.d_r, bias=False)  # W_qr

        self.kv_down = nn.Linear(cfg.n_embd, cfg.mla_kv_latent_dim, bias=False)  # W_dkv
        self.kv_norm = RMSNorm(cfg.mla_kv_latent_dim)
        self.k_up = nn.Linear(cfg.mla_kv_latent_dim, inner, bias=False)  # W_uk
        self.v_up = nn.Linear(cfg.mla_kv_latent_dim, inner, bias=False)  # W_uv
        self.k_rope = nn.Linear(cfg.n_embd, self.d_r, bias=False)  # W_kr

        self.c_proj = nn.Linear(inner, cfg.n_embd, bias=cfg.bias)  # W_o
        self.resid_dropout = nn.Dropout(cfg.dropout)

        cos, sin = build_rope_cache(cfg.block_size, self.d_r, cfg.rope_base)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        H, d_c, d_r = self.n_head, self.d_c, self.d_r
        cos, sin = self.rope_cos[:T], self.rope_sin[:T]

        c_q = self.q_norm(self.q_down(x))
        q_c = self.q_up(c_q).view(B, T, H, d_c).transpose(1, 2)  # (B, H, T, d_c)
        q_r = apply_rope(self.q_rope(c_q).view(B, T, H, d_r).transpose(1, 2), cos, sin)

        c_kv = self.kv_norm(self.kv_down(x))  # <- the only per-token state an inference cache needs,
        k_r = apply_rope(self.k_rope(x).view(B, 1, T, d_r), cos, sin)  # <- plus this
        k_c = self.k_up(c_kv).view(B, T, H, d_c).transpose(1, 2)
        v = self.v_up(c_kv).view(B, T, H, d_c).transpose(1, 2)

        q = torch.cat((q_c, q_r), dim=-1)
        k = torch.cat((k_c, k_r.expand(B, H, T, d_r)), dim=-1)
        # scaled_dot_product_attention divides by sqrt(q.size(-1)) = sqrt(d_c + d_r), as in the paper.
        y = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.dropout if self.training else 0.0, is_causal=True
        )
        y = y.transpose(1, 2).contiguous().view(B, T, H * d_c)
        return self.resid_dropout(self.c_proj(y))


def make_attention(cfg: ModelConfig) -> nn.Module:
    if cfg.attention == "mla":
        return MultiHeadLatentAttention(cfg)
    return CausalSelfAttention(cfg)


# --------------------------------------------------------------------------
# Feed-forward
# --------------------------------------------------------------------------


class MLP(nn.Module):
    """GPT-2's feed-forward block: Linear -> GELU (tanh approximation) -> Linear."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.c_fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd, bias=cfg.bias)
        self.act = nn.GELU(approximate="tanh")
        self.c_proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.c_proj(self.act(self.c_fc(x))))


class SwiGLU(nn.Module):
    """Gated feed-forward (Shazeer 2020; LLaMA): W_out( SiLU(W_gate x) * (W_up x) )."""

    def __init__(self, n_embd: int, hidden: int, bias: bool, dropout: float = 0.0):
        super().__init__()
        self.w_gate = nn.Linear(n_embd, hidden, bias=bias)
        self.w_up = nn.Linear(n_embd, hidden, bias=bias)
        self.c_proj = nn.Linear(hidden, n_embd, bias=bias)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.c_proj(F.silu(self.w_gate(x)) * self.w_up(x)))


class MoEFeedForward(nn.Module):
    """Mixture of experts in the style of DeepSeekMoE (arXiv:2401.06066).

    ``n_shared`` experts see every token. A linear router scores the
    ``n_routed`` remaining experts per token; only the top-k run, weighted by
    their (un-renormalised) softmax score. An auxiliary loss pushes the router
    toward using all experts evenly.

    Returns ``(output, aux_loss)``.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        h = cfg.moe_expert_hidden_dim
        self.top_k = cfg.moe_top_k
        self.n_routed = cfg.moe_n_routed
        self.balance_coef = cfg.moe_balance_coef
        self.shared = nn.ModuleList(SwiGLU(cfg.n_embd, h, cfg.bias, cfg.dropout) for _ in range(cfg.moe_n_shared))
        self.experts = nn.ModuleList(SwiGLU(cfg.n_embd, h, cfg.bias, cfg.dropout) for _ in range(cfg.moe_n_routed))
        self.router = nn.Linear(cfg.n_embd, cfg.moe_n_routed, bias=False)

    def route(self, flat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Router scores (N, E), and the top-k weights and expert ids (N, k)."""
        scores = F.softmax(self.router(flat).float(), dim=-1)
        top_w, top_i = scores.topk(self.top_k, dim=-1)
        return scores, top_w, top_i

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, C = x.shape
        flat = x.reshape(B * T, C)
        n = flat.shape[0]
        scores, top_w, top_i = self.route(flat)

        out = None
        for expert in self.shared:
            y = expert(flat)
            out = y if out is None else out + y

        # Sparse dispatch: each expert only processes the tokens routed to it.
        routed = None
        for e, expert in enumerate(self.experts):
            hit = top_i == e  # (N, k); at most one True per row
            tok = hit.any(dim=-1).nonzero(as_tuple=True)[0]
            gate = (top_w * hit).sum(dim=-1)[tok]
            y = expert(flat[tok])
            y = y * gate.unsqueeze(-1).to(y.dtype)
            if routed is None:
                routed = y.new_zeros((n, C))
            routed.index_add_(0, tok, y)
        out = routed if out is None else out + routed.to(out.dtype)

        # Expert-level balance loss: sum_e f_e * P_e, where f_e is the (scaled)
        # fraction of tokens that selected expert e and P_e its mean score.
        # Uniform routing gives 1.0; collapse onto few experts gives more.
        counts = F.one_hot(top_i, self.n_routed).sum(dim=(0, 1)).to(scores.dtype)
        f = counts * (self.n_routed / (self.top_k * n))
        aux = self.balance_coef * (f.detach() * scores.mean(dim=0)).sum()
        return out.view(B, T, C), aux


def make_mlp(cfg: ModelConfig) -> nn.Module:
    if cfg.mlp == "swiglu":
        return SwiGLU(cfg.n_embd, cfg.swiglu_hidden_dim, cfg.bias, cfg.dropout)
    if cfg.mlp == "moe":
        return MoEFeedForward(cfg)
    return MLP(cfg)


# --------------------------------------------------------------------------
# The transformer
# --------------------------------------------------------------------------


class Block(nn.Module):
    """Pre-norm residual block, as in GPT-2."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.ln_1 = make_norm(cfg)
        self.attn = make_attention(cfg)
        self.ln_2 = make_norm(cfg)
        self.mlp = make_mlp(cfg)
        self.has_aux = cfg.mlp == "moe"

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        x = x + self.attn(self.ln_1(x))
        if self.has_aux:
            m, aux = self.mlp(self.ln_2(x))
            return x + m, aux
        return x + self.mlp(self.ln_2(x)), None


class GPT(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        cfg.validate()
        self.cfg = cfg

        modules: dict[str, nn.Module] = {"wte": nn.Embedding(cfg.vocab_size, cfg.n_embd)}
        if cfg.pos_encoding == "learned":
            modules["wpe"] = nn.Embedding(cfg.block_size, cfg.n_embd)
        modules["drop"] = nn.Dropout(cfg.dropout)
        modules["h"] = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        modules["ln_f"] = make_norm(cfg)
        self.transformer = nn.ModuleDict(modules)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.transformer.wte.weight = self.lm_head.weight  # weight tying, as in GPT-2
        self.has_wpe = cfg.pos_encoding == "learned"

        # GPT-2 initialisation: N(0, 0.02) everywhere, with the projections
        # that write into the residual stream scaled down by sqrt(2 * n_layer).
        self.apply(self._init_weights)
        for name, p in self.named_parameters():
            if name.endswith("c_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        """Returns ``(logits, loss, aux)``.

        ``loss`` is the plain next-token cross-entropy (None without targets).
        ``aux`` is the sum of auxiliary losses (zero unless the model has MoE
        layers); the trainer optimises ``loss + aux`` but always *reports*
        ``loss``, so numbers stay comparable across the ladder.
        """
        B, T = idx.shape
        if T > self.cfg.block_size:
            raise ValueError(f"sequence length {T} exceeds block_size {self.cfg.block_size}")
        x = self.transformer.wte(idx)
        if self.has_wpe:
            pos = torch.arange(T, dtype=torch.long, device=idx.device)
            x = x + self.transformer.wpe(pos)
        x = self.transformer.drop(x)
        aux = x.new_zeros(())
        for block in self.transformer.h:
            x, a = block(x)
            if a is not None:
                aux = aux + a
        x = self.transformer.ln_f(x)
        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
        return logits, loss, aux

    # --- bookkeeping ------------------------------------------------------

    def num_params(self) -> int:
        """Unique trainable parameters (the tied embedding is counted once)."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def param_breakdown(self) -> dict[str, int]:
        groups = {"embeddings": 0, "attention": 0, "mlp": 0, "norm": 0}
        for name, p in self.named_parameters():
            if ".attn." in name:
                groups["attention"] += p.numel()
            elif ".mlp." in name:
                groups["mlp"] += p.numel()
            elif ".ln_" in name or "ln_f" in name:
                groups["norm"] += p.numel()
            else:
                groups["embeddings"] += p.numel()
        groups["total"] = sum(groups.values())
        return groups

    def configure_optimizer(
        self, *, lr: float, weight_decay: float, betas: tuple[float, float], eps: float, device_type: str
    ) -> torch.optim.AdamW:
        """AdamW with weight decay on matrices only (not biases, gains or norms)."""
        params = [p for p in self.parameters() if p.requires_grad]
        groups = [
            {"params": [p for p in params if p.dim() >= 2], "weight_decay": weight_decay},
            {"params": [p for p in params if p.dim() < 2], "weight_decay": 0.0},
        ]
        return torch.optim.AdamW(groups, lr=lr, betas=betas, eps=eps, fused=(device_type == "cuda"))

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = 50,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Sample a continuation of ``idx`` (B, T). Simple, no KV cache."""
        for _ in range(max_new_tokens):
            window = idx[:, -self.cfg.block_size:]
            logits, _, _ = self(window)
            logits = logits[:, -1, :].float() / max(temperature, 1e-6)
            if top_k is not None:
                kth = torch.topk(logits, min(top_k, logits.size(-1))).values[:, [-1]]
                logits = logits.masked_fill(logits < kth, float("-inf"))
            probs = F.softmax(logits, dim=-1)
            # Sample on CPU so the same generator gives the same text on every device.
            nxt = torch.multinomial(probs.cpu(), num_samples=1, generator=generator).to(idx.device)
            idx = torch.cat((idx, nxt), dim=1)
        return idx


def kv_cache_floats_per_token(cfg: ModelConfig) -> int:
    """Numbers an inference KV cache must hold per token, summed over layers.

    Standard attention caches every head's key and value (2 * n_embd per
    layer). MLA caches only the shared latent plus one rotary key.
    """
    if cfg.attention == "mla":
        per_layer = cfg.mla_kv_latent_dim + cfg.mla_rope_dim_
    else:
        per_layer = 2 * cfg.n_embd
    return per_layer * cfg.n_layer
