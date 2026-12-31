"""hdc_dac_tool.py - Reference Bridge Tool for Hybrid HDC-DAC + UnifiedLoopedMoE

Maps the README's conceptual architecture directly onto UnifiedLoopedMoE:
  1. Hindbrain (Reactive Layer)      : Fast n_loops=1 pass + divergence/norm safety guards
  2. Hippocampus (HDC Memory Layer)  : One-shot hyperdimensional associative memory
                                       (bipolar binding, bundling, cosine retrieval)
  3. Neocortex (Contextual / RSI)    : Deep n_loops=2..4 latent reasoning via HybridLinkAdapter
  4. DAG Execution Guard             : Acyclic, loop-bounded step runner to prevent runaway RSI
"""

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# 1. HIPPOCAMPUS — Hyperdimensional Computing (HDC) Memory
# ============================================================

class HippocampalHDCMemory(nn.Module):
    """One-shot episodic memory using Hyperdimensional Computing (HDC).

    Projects model hidden states (n_embd) into a high-dimensional bipolar
    hypervector space (hv_dim, e.g., 4096 or 10000). Supports:
      - bind(a, b)   : elementwise product (association)
      - bundle(vecs) : normalized superposition (set/context)
      - write()      : one-shot episodic encoding
      - query()      : noise-robust cosine-similarity retrieval
    """

    def __init__(
        self,
        n_embd: int,
        hv_dim: int = 4096,
        max_episodes: int = 512,
        device: str = "cuda",
    ):
        super().__init__()
        self.n_embd = n_embd
        self.hv_dim = hv_dim
        self.max_episodes = max_episodes
        self.device = device

        # Fixed random projection matrix (Johnson-Lindenstrauss style)
        proj = torch.randn(n_embd, hv_dim, device=device) / (n_embd ** 0.5)
        self.register_buffer("proj", proj)

        # Stored hypervectors (keys) and original latent vectors (values)
        self.register_buffer("keys_hv", torch.empty(0, hv_dim, device=device))
        self.register_buffer("values_emb", torch.empty(0, n_embd, device=device))
        self.metadata: List[Dict[str, Any]] = []

    @staticmethod
    def bind(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """HDC binding (Hadamard product for bipolar vectors)."""
        return a * b

    @staticmethod
    def bundle(vecs: torch.Tensor) -> torch.Tensor:
        """HDC bundling (superposition + bipolarization)."""
        return torch.sign(vecs.sum(dim=0)).clamp(min=-1.0, max=1.0)

    @torch.no_grad()
    def encode(self, emb: torch.Tensor) -> torch.Tensor:
        """Maps an embedding (..., n_embd) to a bipolar hypervector (..., hv_dim)."""
        hv = emb.float() @ self.proj.float()
        return torch.where(hv >= 0, torch.ones_like(hv), -torch.ones_like(hv))

    @torch.no_grad()
    def write(self, emb: torch.Tensor, meta: Optional[Dict[str, Any]] = None):
        """One-shot write of a single latent state (n_embd,) into episodic memory."""
        emb = emb.detach().float().view(1, -1).to(self.device)
        key_hv = self.encode(emb)

        if self.keys_hv.size(0) >= self.max_episodes:
            # FIFO eviction
            self.keys_hv = self.keys_hv[1:]
            self.values_emb = self.values_emb[1:]
            self.metadata.pop(0)

        self.keys_hv = torch.cat([self.keys_hv, key_hv], dim=0)
        self.values_emb = torch.cat([self.values_emb, emb], dim=0)
        self.metadata.append(meta or {})

    @torch.no_grad()
    def query(
        self, emb: torch.Tensor, top_k: int = 3, min_sim: float = 0.05
    ) -> Tuple[Optional[torch.Tensor], List[float], List[Dict[str, Any]]]:
        """Retrieves the top_k most similar episodic memories via HDC cosine similarity."""
        if self.keys_hv.size(0) == 0:
            return None, [], []

        q_hv = self.encode(emb.detach().float().view(1, -1).to(self.device))
        sims = F.cosine_similarity(q_hv, self.keys_hv, dim=-1)  # (N,)

        k = min(top_k, sims.size(0))
        scores, idxs = torch.topk(sims, k)

        valid_embs, valid_scores, valid_meta = [], [], []
        for s, i in zip(scores.tolist(), idxs.tolist()):
            if s >= min_sim:
                valid_embs.append(self.values_emb[i])
                valid_scores.append(s)
                valid_meta.append(self.metadata[i])

        if not valid_embs:
            return None, [], []

        # Weighted recall embedding
        w = torch.tensor(valid_scores, device=self.device).unsqueeze(-1)
        w = w / (w.sum() + 1e-6)
        recalled = (torch.stack(valid_embs) * w).sum(dim=0)
        return recalled, valid_scores, valid_meta

    def __len__(self) -> int:
        return self.keys_hv.size(0)


# ============================================================
# 2. DAG EXECUTION GUARD — Safe Acyclic RSI Runner
# ============================================================

@dataclass
class DAGNode:
    name: str
    fn: Callable[[Dict[str, Any]], Any]
    deps: List[str] = field(default_factory=list)


class SafeDAGRunner:
    """Executes cognitive/RSI nodes in strict topological order.
    Guarantees termination and rejects cycles before running."""

    def __init__(self, nodes: List[DAGNode]):
        self.nodes = {n.name: n for n in nodes}
        self.order = self._topological_sort()

    def _topological_sort(self) -> List[str]:
        in_degree = {name: 0 for name in self.nodes}
        children: Dict[str, List[str]] = {name: [] for name in self.nodes}

        for name, node in self.nodes.items():
            for d in node.deps:
                if d not in self.nodes:
                    raise ValueError(f"Unknown dependency '{d}' in node '{name}'.")
                children[d].append(name)
                in_degree[name] += 1

        queue = [name for name, deg in in_degree.items() if deg == 0]
        order = []
        while queue:
            cur = queue.pop(0)
            order.append(cur)
            for ch in children[cur]:
                in_degree[ch] -= 1
                if in_degree[ch] == 0:
                    queue.append(ch)

        if len(order) != len(self.nodes):
            raise RuntimeError("Cycle detected in DAG! Refusing to execute RSI graph.")
        return order

    def run(self, context: Dict[str, Any]) -> Dict[str, Any]:
        for name in self.order:
            context[name] = self.nodes[name].fn(context)
        return context


# ============================================================
# 3. HYBRID HDC-DAC AGENT (Hindbrain + Hippocampus + Cerebrum)
# ============================================================

class HybridHDCDACAgent:
    """Unified tool wrapping UnifiedLoopedMoE with HDC-DAC control layers.

    Usage:
        agent = HybridHDCDACAgent(model, device="cuda")
        result = agent.step(prompt_ids, max_new_tokens=32, store_memory=True)
    """

    def __init__(
        self,
        model: nn.Module,
        hv_dim: int = 4096,
        max_episodes: int = 512,
        reactive_entropy_threshold: float = 1.5,
        max_norm: float = 50.0,
        mem_blend: float = 0.15,
        device: str = "cuda",
    ):
        self.model = model
        self.device = device
        self.reactive_entropy_threshold = reactive_entropy_threshold
        self.max_norm = max_norm
        self.mem_blend = mem_blend

        n_embd = model.cfg["n_embd"]
        self.hippocampus = HippocampalHDCMemory(
            n_embd=n_embd, hv_dim=hv_dim, max_episodes=max_episodes, device=device
        )

        # Build the acyclic cognitive control graph
        self.dag = SafeDAGRunner([
            DAGNode("hindbrain", self._hindbrain_reactive),
            DAGNode("hippocampus", self._hippocampus_recall, deps=["hindbrain"]),
            DAGNode("cerebrum", self._cerebrum_deliberate, deps=["hindbrain", "hippocampus"]),
            DAGNode("consolidate", self._consolidate_memory, deps=["cerebrum"]),
        ])

    @torch.no_grad()
    def _hindbrain_reactive(self, ctx: Dict[str, Any]) -> Dict[str, Any]:
        """Fast 1-loop pass. Estimates uncertainty (entropy) and enforces norm safety."""
        self.model.eval()
        prompt_ids = ctx["prompt_ids"]
        logits, h, _ = self.model.forward_hidden(idx=prompt_ids, n_loops=1)
        last_logits = logits[:, -1, :].float()
        probs = F.softmax(last_logits, dim=-1)
        entropy = -(probs * (probs.clamp(min=1e-9)).log()).sum(dim=-1).mean().item()

        last_h = h[:, -1, :].float()
        norm = last_h.norm(dim=-1).mean().item()
        if norm > self.max_norm:
            last_h = last_h * (self.max_norm / (norm + 1e-6))

        # Route to deeper loops only when entropy is high
        needs_deliberation = entropy >= self.reactive_entropy_threshold
        chosen_loops = ctx.get("max_loops", 3) if needs_deliberation else 1

        return {
            "entropy": entropy,
            "norm": norm,
            "last_h": last_h.squeeze(0),
            "needs_deliberation": needs_deliberation,
            "chosen_loops": chosen_loops,
        }

    @torch.no_grad()
    def _hippocampus_recall(self, ctx: Dict[str, Any]) -> Dict[str, Any]:
        """Queries HDC memory using the hindbrain's summary state."""
        recalled, scores, meta = self.hippocampus.query(
            ctx["hindbrain"]["last_h"], top_k=3
        )
        return {"recalled": recalled, "scores": scores, "meta": meta}

    @torch.no_grad()
    def _cerebrum_deliberate(self, ctx: Dict[str, Any]) -> Dict[str, Any]:
        """Runs UnifiedLoopedMoE with chosen_loops and optional HDC memory blending."""
        prompt_ids = ctx["prompt_ids"]
        n_loops = ctx["hindbrain"]["chosen_loops"]
        recalled = ctx["hippocampus"]["recalled"]

        cur_embeds = self.model.tok_emb(prompt_ids) + self.model.engram(prompt_ids)

        # Blend recalled HDC episodic vector into the final prompt position if available
        if recalled is not None:
            recalled_t = recalled.to(cur_embeds.dtype).view(1, 1, -1)
            cur_embeds[:, -1:, :] = (
                (1.0 - self.mem_blend) * cur_embeds[:, -1:, :]
                + self.mem_blend * recalled_t
            )

        out_tokens = []
        latent_trace = []
        in_latent = False
        latent_count = 0
        max_new = ctx.get("max_new_tokens", 32)
        max_latent = ctx.get("max_latent_steps", 6)

        last_h_final = None
        for _ in range(max_new):
            if cur_embeds.size(1) > self.model.block_size:
                cur_embeds = cur_embeds[:, -self.model.block_size:, :]

            logits, h, _ = self.model.forward_hidden(
                inputs_embeds=cur_embeds, n_loops=n_loops
            )
            last_logits = logits[:, -1, :]
            last_h = h[:, -1, :]
            last_h_final = last_h

            if in_latent:
                latent_vec = self.model.hybrid_link(last_h)
                sims = F.cosine_similarity(
                    latent_vec.unsqueeze(1),
                    self.model.tok_emb.weight.unsqueeze(0),
                    dim=-1,
                )
                nearest_id = sims.argmax(dim=-1).item()
                latent_trace.append(nearest_id)
                latent_count += 1

                if nearest_id == self.model.eot_token_id or latent_count >= max_latent:
                    in_latent = False
                    latent_count = 0
                    eot = torch.tensor([[self.model.eot_token_id]], device=self.device)
                    next_embed = self.model.tok_emb(eot)
                    out_tokens.append(self.model.eot_token_id)
                else:
                    next_embed = latent_vec.unsqueeze(1)
            else:
                next_id = last_logits.argmax(dim=-1, keepdim=True)
                tok = next_id.item()
                out_tokens.append(tok)
                next_embed = self.model.tok_emb(next_id)
                if tok == self.model.bot_token_id:
                    in_latent = True

            cur_embeds = torch.cat([cur_embeds, next_embed], dim=1)

        return {
            "tokens": out_tokens,
            "latent_trace": latent_trace,
            "n_loops_used": n_loops,
            "final_h": last_h_final.squeeze(0) if last_h_final is not None else None,
        }

    @torch.no_grad()
    def _consolidate_memory(self, ctx: Dict[str, Any]) -> Dict[str, Any]:
        """Writes the deliberated thought back into HDC episodic memory if enabled."""
        if not ctx.get("store_memory", True):
            return {"stored": False, "memory_size": len(self.hippocampus)}

        final_h = ctx["cerebrum"]["final_h"]
        if final_h is not None:
            meta = {
                "entropy": ctx["hindbrain"]["entropy"],
                "n_loops": ctx["cerebrum"]["n_loops_used"],
                "n_tokens": len(ctx["cerebrum"]["tokens"]),
            }
            self.hippocampus.write(final_h, meta=meta)
            return {"stored": True, "memory_size": len(self.hippocampus)}

        return {"stored": False, "memory_size": len(self.hippocampus)}

    def step(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int = 32,
        max_loops: int = 3,
        max_latent_steps: int = 6,
        store_memory: bool = True,
    ) -> Dict[str, Any]:
        """Executes one full Hindbrain -> Hippocampus -> Cerebrum -> Consolidate cycle."""
        ctx = {
            "prompt_ids": prompt_ids.to(self.device),
            "max_new_tokens": max_new_tokens,
            "max_loops": max_loops,
            "max_latent_steps": max_latent_steps,
            "store_memory": store_memory,
        }
        return self.dag.run(ctx)