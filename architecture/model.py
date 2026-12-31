
"""Unified_Hybrid.ipynb - Stage 1 Pre-training with Hybrid Link Adapter
Combines:
  - Prelude - Looped Core - Coda ("Sandwich-Loop") layout
  - Adaptive-Delta Loop Updates (Dory 2.0) + Loop Conditioning Adapters
  - Hybrid 3:1 Linear Recurrent (Delta/Gated-Conv proxy) : MLA Global Attention
  - Sparse MoE (1 Shared Expert + N Routed Experts, top-2 + aux-free load balancing)
  - Multi-Head Latent Attention (MLA) compressed KV cache
  - Engram static n-gram / hash lookup residual memory
  - HybridLinkAdapter + Stage 1 MSE Alignment Loss (prepares for latent reasoning)
  - Last-loop KV caching readiness & stochastic loop sampling (k in 1..4)
  - T4-safe FP16 + GradScaler floor + PagedAdamW8bit + Atomic Drive Checkpointing
"""

import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# 1. MODEL PRESET SELECTOR
#    Choose: "tiny_t4" (~180M, super fast on free T4),
#            "600M"    (~605M total / ~165M active),
#            "1B"      (~1.02B total / ~260M active)
# ============================================================
MODEL_SIZE = "600M"

PRESETS = {
    "tiny_t4": dict(
        vocab_size=32000, n_embd=512, n_head=8,
        mla_latent_dim=96, mla_rope_dim=16,
        n_core_layers=4, n_routed_experts=8, expert_dim=256,
        engram_buckets=8192, engram_dim=64, adapter_rank=32,
        block_size=512, batch_size=8, grad_accum=4,
    ),
    "600M": dict(
        vocab_size=32000, n_embd=768, n_head=12,
        mla_latent_dim=128, mla_rope_dim=32,
        n_core_layers=8, n_routed_experts=16, expert_dim=384,
        engram_buckets=32768, engram_dim=128, adapter_rank=64,
        block_size=512, batch_size=4, grad_accum=8,
    ),
    "1B": dict(
        vocab_size=32000, n_embd=1024, n_head=16,
        mla_latent_dim=192, mla_rope_dim=32,
        n_core_layers=12, n_routed_experts=32, expert_dim=512,
        engram_buckets=65536, engram_dim=128, adapter_rank=128,
        block_size=512, batch_size=2, grad_accum=16,
    ),
}

CFG = PRESETS[MODEL_SIZE]

# Training Hyperparameters
DEFAULT_LOOPS = 2
MIN_TRAIN_LOOPS = 1
MAX_TRAIN_LOOPS = 4
BPTT_STEPS = 4  # Track gradients through up to 4 loops

TOTAL_STEPS = 50000
WARMUP_STEPS = 2000
SAVE_INTERVAL = 500
LOG_INTERVAL = 50

BASE_LR = 3e-4
WEIGHT_DECAY = 0.1
MIN_LR_RATIO = 0.1
AUX_LOSS_WEIGHT = 0.01    # Light load-balancing loss for MoE router
ALIGN_LOSS_WEIGHT = 0.05  # Stage 1 HybridLink MSE alignment loss

AMP_DTYPE = torch.float16
MIN_GRAD_SCALE = 128.0
RESET_GRAD_SCALE = 1024.0

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
if DEVICE != "cuda":
    raise RuntimeError("This script requires a CUDA GPU runtime.")

torch.manual_seed(1337)
np.random.seed(1337)
random.seed(1337)
torch.cuda.manual_seed_all(1337)


# ============================================================
# 2. CORE BUILDING BLOCKS
# ============================================================

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        x_fp32 = x.float()
        norm = torch.rsqrt(x_fp32.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x_fp32 * norm).to(x.dtype) * self.weight


class HybridLinkAdapter(nn.Module):
    """Lightweight 2-layer residual projection mapping final hidden states h_t
    back into the token-embedding space for latent reasoning."""
    def __init__(self, n_embd: int, hidden_mult: int = 2):
        super().__init__()
        hidden = n_embd * hidden_mult
        self.norm = RMSNorm(n_embd)
        self.fc1 = nn.Linear(n_embd, hidden, bias=False)
        self.fc2 = nn.Linear(hidden, n_embd, bias=False)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return h + self.fc2(F.silu(self.fc1(self.norm(h))))


class EngramMemory(nn.Module):
    """Lightweight static hash-indexed n-gram lookup residual module (DeepSeek-style).
    Offloads frequent local bigram/trigram recall from the Looped MoE core."""
    def __init__(self, n_embd: int, num_buckets: int = 32768, engram_dim: int = 128):
        super().__init__()
        self.num_buckets = num_buckets
        self.table = nn.Embedding(num_buckets, engram_dim)
        self.proj = nn.Linear(engram_dim, n_embd, bias=False)
        self.gate = nn.Parameter(torch.tensor(0.1))
        nn.init.normal_(self.table.weight, std=0.02)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        prev = torch.roll(idx, shifts=1, dims=1)
        prev[:, 0] = 0
        h = (idx * 1000003 ^ prev * 999983) % self.num_buckets
        return self.gate * self.proj(self.table(h))


class MultiHeadLatentAttention(nn.Module):
    """Compressed KV Latent Attention (MLA-style) with QK-Norm."""
    def __init__(self, n_embd: int, n_head: int, latent_dim: int, rope_dim: int = 32):
        super().__init__()
        assert n_embd % n_head == 0
        self.n_head = n_head
        self.head_dim = n_embd // n_head
        self.latent_dim = latent_dim

        self.q_proj = nn.Linear(n_embd, n_embd, bias=False)
        self.kv_down_proj = nn.Linear(n_embd, latent_dim, bias=False)
        self.kv_norm = RMSNorm(latent_dim)
        self.k_up_proj = nn.Linear(latent_dim, n_embd, bias=False)
        self.v_up_proj = nn.Linear(latent_dim, n_embd, bias=False)
        self.out_proj = nn.Linear(n_embd, n_embd, bias=False)

        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)

    def forward(self, x):
        B, T, C = x.shape
        q = self.q_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        c_kv = self.kv_norm(self.kv_down_proj(x))
        k = self.k_up_proj(c_kv).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = self.v_up_proj(c_kv).view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        q = self.q_norm(q)
        k = self.k_norm(k)

        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.out_proj(out)


class GatedLinearDeltaMixer(nn.Module):
    """Fast hardware-friendly linear sequence mixer (GDP / Mamba-3 style proxy)."""
    def __init__(self, n_embd: int, kernel_size: int = 4):
        super().__init__()
        self.in_proj = nn.Linear(n_embd, 3 * n_embd, bias=False)
        self.conv = nn.Conv1d(
            in_channels=n_embd,
            out_channels=n_embd,
            kernel_size=kernel_size,
            groups=n_embd,
            padding=kernel_size - 1,
            bias=False,
        )
        self.norm = RMSNorm(n_embd)
        self.out_proj = nn.Linear(n_embd, n_embd, bias=False)

    def forward(self, x):
        B, T, C = x.shape
        v, forget_logit, out_gate = self.in_proj(x).chunk(3, dim=-1)
        forget = torch.sigmoid(forget_logit)
        v_conv = self.conv(v.transpose(1, 2))[..., :T].transpose(1, 2)
        h = forget * v_conv + (1.0 - forget) * v
        y = self.norm(h) * F.silu(out_gate)
        return self.out_proj(y)


class SwiGLUExpert(nn.Module):
    def __init__(self, n_embd: int, hidden_dim: int):
        super().__init__()
        self.gate_proj = nn.Linear(n_embd, hidden_dim, bias=False)
        self.up_proj = nn.Linear(n_embd, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, n_embd, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class SparseMoELayer(nn.Module):
    """DeepSeek-style Sparse MoE: 1 always-active Shared Expert + N Routed Experts (Top-2)."""
    def __init__(self, n_embd: int, n_routed: int, expert_dim: int, top_k: int = 2):
        super().__init__()
        self.n_routed = n_routed
        self.top_k = top_k
        self.router = nn.Linear(n_embd, n_routed, bias=False)

        self.shared_expert = SwiGLUExpert(n_embd, expert_dim)
        self.experts = nn.ModuleList([
            SwiGLUExpert(n_embd, expert_dim) for _ in range(n_routed)
        ])

    def forward(self, x):
        B, T, C = x.shape
        x_flat = x.view(-1, C)

        shared_out = self.shared_expert(x_flat)

        router_logits = self.router(x_flat).float()
        probs = F.softmax(router_logits, dim=-1)
        topk_probs, topk_indices = torch.topk(probs, self.top_k, dim=-1)
        topk_probs = (topk_probs / (topk_probs.sum(dim=-1, keepdim=True) + 1e-6)).to(x.dtype)

        expert_mask = F.one_hot(topk_indices, num_classes=self.n_routed).float()
        tokens_per_expert = expert_mask.mean(dim=(0, 1))
        router_prob_mean = probs.mean(dim=0)
        aux_loss = self.n_routed * torch.sum(tokens_per_expert * router_prob_mean)

        routed_out = torch.zeros_like(x_flat)
        for k in range(self.top_k):
            idx_k = topk_indices[:, k]
            w_k = topk_probs[:, k].unsqueeze(-1)
            for e in range(self.n_routed):
                mask = (idx_k == e)
                if mask.any():
                    routed_out[mask] += w_k[mask] * self.experts[e](x_flat[mask])

        out = (shared_out + routed_out).view(B, T, C)
        return out, aux_loss


class UnifiedBlock(nn.Module):
    """Single Hybrid Block: either Linear (GDP proxy) or MLA Global Attention + MoE or Dense FFN."""
    def __init__(
        self,
        n_embd: int,
        n_head: int,
        mla_latent_dim: int,
        mla_rope_dim: int,
        mixer_type: str,
        ffn_type: str,
        n_routed_experts: int,
        expert_dim: int,
        adapter_rank: int = 0,
    ):
        super().__init__()
        self.ffn_type = ffn_type
        self.mixer_norm = RMSNorm(n_embd)
        if mixer_type == "mla":
            self.mixer = MultiHeadLatentAttention(n_embd, n_head, mla_latent_dim, mla_rope_dim)
        else:
            self.mixer = GatedLinearDeltaMixer(n_embd)

        self.ffn_norm = RMSNorm(n_embd)
        if ffn_type == "moe":
            self.ffn = SparseMoELayer(n_embd, n_routed_experts, expert_dim, top_k=2)
        else:
            self.ffn = SwiGLUExpert(n_embd, expert_dim * 2)

        self.use_adapter = adapter_rank > 0
        if self.use_adapter:
            self.adapter_down = nn.Linear(n_embd, adapter_rank, bias=False)
            self.adapter_up = nn.Linear(adapter_rank, n_embd, bias=False)
            nn.init.zeros_(self.adapter_up.weight)

    def forward(self, x, loop_cond=None):
        h = self.mixer_norm(x)
        if self.use_adapter and loop_cond is not None:
            h = h + self.adapter_up(F.silu(self.adapter_down(h + loop_cond)))
        x = x + self.mixer(h)

        h2 = self.ffn_norm(x)
        if self.ffn_type == "moe":
            ffn_out, aux = self.ffn(h2)
            x = x + ffn_out
            return x, aux
        else:
            x = x + self.ffn(h2)
            return x, x.new_zeros((), dtype=torch.float32)


class UnifiedLoopedMoE(nn.Module):
    """Unified Frontier Architecture + Hybrid Link Adapter:
       Engram -> Prelude (2 unique) -> Adaptive-Delta Looped Core (Rθ, k passes) -> Coda (2 unique)
       -> HybridLinkAdapter (projects hidden states back to token-embedding space)
    """
    def __init__(self, cfg: dict, max_loops: int = 8, bptt_steps: int = 4):
        super().__init__()
        self.cfg = cfg
        n_embd = cfg["n_embd"]
        n_head = cfg["n_head"]
        self.block_size = cfg["block_size"]
        self.max_loops = max_loops
        self.bptt_steps = bptt_steps

        # Special mode-switch token IDs reserved at the end of vocab
        self.bot_token_id = cfg["vocab_size"] - 2  # <|begin_latent|>
        self.eot_token_id = cfg["vocab_size"] - 1  # <|end_latent|>

        self.tok_emb = nn.Embedding(cfg["vocab_size"], n_embd)
        self.pos_emb = nn.Embedding(self.block_size, n_embd)
        self.engram = EngramMemory(n_embd, cfg["engram_buckets"], cfg["engram_dim"])

        # Hybrid Link Adapter for latent reasoning
        self.hybrid_link = HybridLinkAdapter(n_embd, hidden_mult=2)

        # Loop conditioning embeddings: (current_loop_idx, total_k_budget)
        self.loop_step_emb = nn.Embedding(max_loops, n_embd)
        self.loop_budget_emb = nn.Embedding(max_loops + 1, n_embd)

        # Prelude (2 unique layers)
        self.prelude = nn.ModuleList([
            UnifiedBlock(n_embd, n_head, cfg["mla_latent_dim"], cfg["mla_rope_dim"],
                         "linear", "dense", cfg["n_routed_experts"], cfg["expert_dim"]),
            UnifiedBlock(n_embd, n_head, cfg["mla_latent_dim"], cfg["mla_rope_dim"],
                         "mla", "moe", cfg["n_routed_experts"], cfg["expert_dim"]),
        ])

        # Looped Core (3:1 hybrid ratio: 3 linear -> 1 MLA)
        self.core = nn.ModuleList([
            UnifiedBlock(
                n_embd, n_head, cfg["mla_latent_dim"], cfg["mla_rope_dim"],
                mixer_type="mla" if (i + 1) % 4 == 0 else "linear",
                ffn_type="moe",
                n_routed_experts=cfg["n_routed_experts"],
                expert_dim=cfg["expert_dim"],
                adapter_rank=cfg["adapter_rank"],
            )
            for i in range(cfg["n_core_layers"])
        ])

        # Dory 2.0 Adaptive-Delta Gate
        self.delta_gate_norm = RMSNorm(n_embd)
        self.delta_gate_proj = nn.Linear(2 * n_embd, n_embd, bias=True)
        nn.init.constant_(self.delta_gate_proj.bias, 1.0)

        # Coda (2 unique layers)
        self.coda = nn.ModuleList([
            UnifiedBlock(n_embd, n_head, cfg["mla_latent_dim"], cfg["mla_rope_dim"],
                         "linear", "moe", cfg["n_routed_experts"], cfg["expert_dim"]),
            UnifiedBlock(n_embd, n_head, cfg["mla_latent_dim"], cfg["mla_rope_dim"],
                         "mla", "dense", cfg["n_routed_experts"], cfg["expert_dim"]),
        ])

        self.final_norm = RMSNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, cfg["vocab_size"], bias=False)
        self.tok_emb.weight = self.lm_head.weight  # weight tying

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def _run_core_pass(self, s_prev, loop_idx: int, total_loops: int):
        cond = self.loop_step_emb.weight[loop_idx] + self.loop_budget_emb.weight[total_loops]
        r = s_prev
        aux_total = s_prev.new_zeros((), dtype=torch.float32)
        for blk in self.core:
            r, aux = blk(r, loop_cond=cond)
            aux_total = aux_total + aux

        gate_in = torch.cat([self.delta_gate_norm(s_prev), self.delta_gate_norm(r)], dim=-1)
        beta = torch.sigmoid(self.delta_gate_proj(gate_in))
        s_next = s_prev + beta * (r - s_prev)
        return s_next, aux_total

    def forward_hidden(
        self,
        idx: torch.Tensor = None,
        inputs_embeds: torch.Tensor = None,
        n_loops: int = 2,
    ):
        """Runs the model from either token IDs (`idx`) or raw embeddings (`inputs_embeds`).
        Returns (logits, final_hidden_states, total_aux_loss)."""
        if inputs_embeds is not None:
            B, T, C = inputs_embeds.shape
            device = inputs_embeds.device
            x = inputs_embeds
        else:
            B, T = idx.shape
            device = idx.device
            x = self.tok_emb(idx) + self.engram(idx)

        pos = torch.arange(0, T, dtype=torch.long, device=device)
        x = x + self.pos_emb(pos)

        total_aux = x.new_zeros((), dtype=torch.float32)

        # 1. Prelude
        for blk in self.prelude:
            x, aux = blk(x)
            total_aux = total_aux + aux

        # 2. Looped Core with Truncated BPTT
        grad_start = max(0, n_loops - self.bptt_steps) if self.training else n_loops
        if grad_start > 0:
            with torch.no_grad():
                for i in range(grad_start):
                    x, _ = self._run_core_pass(x, i, n_loops)
            if self.training:
                x = x.detach()

        for i in range(grad_start, n_loops):
            x, aux = self._run_core_pass(x, i, n_loops)
            total_aux = total_aux + aux

        # 3. Coda
        for blk in self.coda:
            x, aux = blk(x)
            total_aux = total_aux + aux

        h = self.final_norm(x)
        logits = self.lm_head(h)
        return logits, h, total_aux

    def forward(self, idx: torch.Tensor, n_loops: int = 2):
        logits, _, total_aux = self.forward_hidden(idx=idx, n_loops=n_loops)
        return logits, total_aux


@torch.no_grad()
def generate_hybrid(model, prompt_ids, max_new_tokens=64, max_latent_steps=8, n_loops=2):
    """Inference helper with dynamic mode switching and nearest-token thought inspection."""
    model.eval()
    cur_embeds = model.tok_emb(prompt_ids) + model.engram(prompt_ids)
    in_latent = False
    latent_count = 0
    out_tokens = []
    latent_trace = []

    for _ in range(max_new_tokens):
        if cur_embeds.size(1) > model.block_size:
            cur_embeds = cur_embeds[:, -model.block_size:, :]

        logits, h, _ = model.forward_hidden(inputs_embeds=cur_embeds, n_loops=n_loops)
        last_logits = logits[:, -1, :]
        last_h = h[:, -1, :]

        if in_latent:
            latent_vec = model.hybrid_link(last_h)
            sims = F.cosine_similarity(
                latent_vec.unsqueeze(1), model.tok_emb.weight.unsqueeze(0), dim=-1
            )
            nearest_id = sims.argmax(dim=-1).item()
            latent_trace.append(nearest_id)
            latent_count += 1

            if nearest_id == model.eot_token_id or latent_count >= max_latent_steps:
                in_latent = False
                latent_count = 0
                eot_tensor = torch.tensor([[model.eot_token_id]], device=prompt_ids.device)
                next_embed = model.tok_emb(eot_tensor)
                out_tokens.append(model.eot_token_id)
            else:
                next_embed = latent_vec.unsqueeze(1)
        else:
            next_id = last_logits.argmax(dim=-1, keepdim=True)
            tok = next_id.item()
            out_tokens.append(tok)
            next_embed = model.tok_emb(next_id)
            if tok == model.bot_token_id:
                in_latent = True

        cur_embeds = torch.cat([cur_embeds, next_embed], dim=1)

    return out_tokens, latent_trace