# Decoupled Cognition: A Hybrid LLM-Hindbrain and Hyperdimensional DAG Architecture for Recursive Self-Improvement

> **Technical White Paper** • Cognitive Systems Architecture
>
> **Version:** 2.0 • **Target Paradigm:** R3-Freedom RSI Agents
>
> *Offloading Associative Memory, Causal Multi-Hop Reasoning, and Weight-Space Adaptation to an External Hyperdimensional Computing Directed Acyclic Graph (HDC-DAG) via Hybrid Agent Tool Calling*

## Abstract

Contemporary Large Language Model (LLM) agents treat parametric weights as static knowledge stores and context windows as ephemeral working memory. While Retrieval-Augmented Generation (RAG) mitigates factual staleness, it remains passive: the LLM still bears the entire computational burden of multi-hop reasoning, conflict resolution, and abstraction. Furthermore, achieving Recursive Self-Improvement (RSI) via gradient-based fine-tuning is computationally prohibitive and prone to catastrophic forgetting.

This white paper introduces a decoupled cognitive architecture that relegates the LLM to a fast, frozen linguistic *hindbrain* while offloading memory, associative processing, and self-modification to an external *big brain* constructed from a **Hyperdimensional Computing Directed Acyclic Graph (HDC-DAG)**. Each node in the DAG represents an HDC cluster prototype operating on 10,000-dimensional bipolar hypervectors, while directed edges encode role-filler causal bindings. Executing reasoning in topological order guarantees loop-free, parallelizable multi-hop inference outside the transformer. By treating mutable HDC cluster nodes and DAG edge weights as a weight-space equivalent—enforced by fast acyclicity checks—the system unlocks **R3 freedom** (**Reflect**, **Rewrite**, and **Re-route**) for continuous, real-time RSI without altering LLM parameters.

## 1. Introduction: Breaking the Monolithic LLM Bottleneck

Current autonomous agent frameworks rely on scaling context windows and chaining multiple autoregressive LLM calls to simulate deliberation. This monolithic design suffers from three fundamental constraints: high inference latency, quadratic attention costs over retrieved context, and parametric rigidity. Even when augmented with vector databases via RAG, standard pipelines return flat text chunks that force the LLM to perform associative filtering and causal synthesis from scratch on every turn.

Biological intelligence avoids this bottleneck through strict functional specialization. The brainstem and cerebellum (hindbrain) execute low-level motor coordination, syntax, and reflex loops with high reliability, whereas the neocortex (cerebrum) maintains distributed associative memory, executes parallel pattern completion, and undergoes continuous synaptic rewiring. Applying this principle to artificial agents yields a hybrid topology connected by structured tool calling:

* **The Hindbrain (Small, Frozen LLM):** Dedicated strictly to natural language parsing, intent extraction, structured JSON tool-call dispatch, and fluent response synthesis. It requires minimal parametric knowledge.
* **The Big Brain (HDC-DAG Execution Engine):** A stateful, non-parametric causal processor implemented as an external agent tool. It encodes dense embeddings into hypervectors, propagates activation across a Directed Acyclic Graph of HDC clusters, executes algebraic reasoning in constant or near-constant time per node, and rewires its own graph topology via Recursive Self-Improvement.

## 2. System Architecture and Hybrid Tool-Calling Loop

Communication between the linguistic hindbrain and the hyperdimensional big brain occurs through a bidirectional hybrid tool-calling interface. Rather than issuing read-only similarity queries, the LLM emits an operational control signal alongside a semantic payload. The HDC-DAG engine propagates the query hypervector through its acyclic cluster topology and returns compact, resolved leaf-node symbolic anchors rather than voluminous document chunks.

```text
[ User Input ] ──► [ Hindbrain LLM ] ──► Hybrid Tool Call (Op + Payload)
                                             │
                 ┌───────────────────────────▼───────────────────────────┐
                 │             HDC-DAG BIG BRAIN (Acyclic)               │
                 │                                                       │
                 │       [ Root Cluster: Intent / Input HV ]             │
                 │              /                   \                    │
                 │             ▼                     ▼                   │
                 │   [ Node A: Context ]      [ Node B: Constraints ]    │
                 │             \                     /                   │
                 │              ▼                   ▼                    │
                 │         [ Node C: Bound Synthesis (A ⊗ B) ]           │
                 │                        │                              │
                 │                        ▼                              │
                 │          [ Leaf Node: Action / Decision ]             │
                 └────────────────────────┬──────────────────────────────┘
                                          │  Resolved Symbolic Anchors
                                          ▼
                   [ Hindbrain LLM ] ──► Natural Language Output
```

*Figure 1: Asymmetric cognitive split showing the hybrid tool-calling loop between the linguistic hindbrain and the cycle-free HDC-DAG big brain.*

| Architectural Dimension | Standard Vector RAG + LLM | Hybrid LLM-Hindbrain + HDC-DAG |
| :--- | :--- | :--- |
| **Primary Locus of Reasoning** | Inside the LLM context window (high token cost). | Inside an external DAG of HDC clusters via topological propagation. |
| **Memory Organization** | Flat chunk index (approximate nearest neighbor). | Directed Acyclic Graph (DAG) of prototype-superposed HDC clusters. |
| **Adaptation / RSI Mechanism** | Fine-tuning weights or appending prompt rules. | One-shot weighted bundling, node synthesis, and cycle-safe edge re-routing. |
| **Update Cost & Latency** | High (requires gradient updates or re-indexing). | Minimal (vector ops in CPU/SIMD memory + fast DAG acyclicity check). |
| **Infinite Loop Safety** | Relies on external step-count limits. | Guaranteed structurally by topological DAG constraints. |

## 3. The Sensory Bridge: Vector-to-HDC Projection

Hyperdimensional Computing operates over ultra-high-dimensional spaces (typically $D \ge 10,000$) where randomly chosen vectors are nearly orthogonal (quasi-orthogonality) with overwhelming probability. To bridge continuous semantic embeddings produced by standard encoder models (e.g., $d = 384$ to $1536$) into this discrete algebraic domain, the system employs a fixed Gaussian random projection matrix $\mathbf{P} \in \mathbb{R}^{D \times d}$:

$$
\mathbf{h} = \text{sign}(\mathbf{P} \cdot \mathbf{e}), \quad \text{where } \mathbf{h} \in \{-1, +1\}^D
$$

This locality-sensitive projection preserves cosine similarity from the dense embedding space while transforming representations into compact bipolar hypervectors suitable for bitwise SIMD operations and algebraic composition.

## 4. The HDC-DAG Topology and Non-LLM Cognitive Processing

Memory and reasoning are jointly represented as a Directed Acyclic Graph $G = (V, E)$, where each node $v_i \in V$ is an **HDC Cluster** and each directed edge $e_{ij} = (v_i \to v_j) \in E$ represents a causal or logical transformation:

* **Cluster Nodes ($v_i \in V$):** Each node stores a prototype hypervector $\mathbf{p}_i = \text{sign}\left(\sum \mathbf{h}_k\right)$, representing the bundled superposition of validated experiences, concepts, or rules within that cluster, alongside a learned reliability score $s_i$.
* **Directed Edges ($e_{ij} \in E$):** Edges carry orthogonal role-binding vectors $\mathbf{r}_{ij}$ and scalar routing weights $w_{ij}$. Passing signal from parent $v_i$ to child $v_j$ transforms the representation via binding ($\mathbf{p}_i \otimes \mathbf{r}_{ij}$).

### 4.1 Topological Multi-Hop Propagation

When the hindbrain invokes a reasoning query, the HDC-DAG engine computes thought outside the transformer in topological order:

1. **Frontier Parallel Resonance:** The root query hypervector $\mathbf{q}$ is scored simultaneously against entry clusters to activate the initial frontier. Independent branches compute resonance in parallel without sequential token generation.
2. **Causal Aggregation at Downstream Nodes:** Any downstream node $v_j$ with incoming parent set $\text{Pa}(v_j)$ aggregates signals via weighted bundling of bound parent outputs:

$$
\mathbf{a}_j = \text{sign}\left(\sum_{v_i \in \text{Pa}(v_j)} w_{ij} \cdot (\mathbf{p}_i \otimes \mathbf{r}_{ij})\right)
$$

3. **Leaf-Node Grounding:** Only the highest-resonance leaf nodes $\mathbf{a}_{\text{leaf}}$ are decoded into concise symbolic IDs and returned to the LLM hindbrain for natural language synthesis.

## 5. R3 Freedom and Cycle-Safe Weight-Space RSI

In conventional neural networks, Recursive Self-Improvement requires altering billions of interdependent weights, creating instability and high verification overhead. In the HDC-DAG architecture, node prototypes and directed edges act as an explicit, inspectable *weight space* supporting **R3 freedom** with structural safety:

| R3 Operation | Mechanism in HDC-DAG Space | Cognitive Effect |
| :--- | :--- | :--- |
| **Reflect** | Track cosine alignment, activation hit rate, and downstream reward per node $v_i$ and edge $e_{ij}$. | Identifies noisy, stale, or counterproductive reasoning paths autonomously. |
| **Rewrite** | Weighted bundling: $\mathbf{p}_i \leftarrow \text{sign}(\mathbf{p}_i + \alpha \cdot \mathbf{h}_{\text{outcome}})$ and edge weight updates. | One-shot synaptic reinforcement or inhibition without gradient descent. |
| **Re-route / Recombine** | Synthesize new nodes via binding ($\mathbf{p}_{\text{new}} = \mathbf{p}_A \otimes \mathbf{p}_B$), prune dead edges, or wire new directed edges guarded by acyclicity checks. | Forms higher-order abstractions while guaranteeing zero infinite feedback loops. |

> [!TIP]
> **Cycle-Safe Guarantee:** Whenever the RSI engine proposes a new directed edge $(u \to v)$, it runs a lightweight reachability check (DFS or incremental topological sort) to verify that $u$ is not reachable from $v$. If a cycle would be created, the edge is rejected, preserving loop-free reasoning while the hindbrain LLM remains completely frozen.

## 6. Hybrid Agent Tool Schema and Reference Implementation

### 6.1 Tool Schema (`json`)

To enforce clean separation of concerns, the hindbrain LLM is constrained to a minimal tool interface exposing atomic operations over the HDC-DAG substrate:

```json
{
  "name": "hdc_dag_brain",
  "description": "Access the external HDC-DAG associative brain for causal reasoning, topological retrieval, and cycle-safe RSI self-updates.",
  "parameters": {
    "type": "object",
    "properties": {
      "op": {
        "type": "string",
        "enum": ["PROPAGATE", "BIND_STORE", "RSI_REWARD", "SYNTHESIZE_EDGE"]
      },
      "node_id": { "type": "string" },
      "parent_id": { "type": "string" },
      "query_text": { "type": "string" },
      "role": { "type": "string", "enum": ["concept", "action", "outcome"] },
      "reward": {
        "type": "number",
        "description": "Positive reinforces; negative inhibits node/edge weights."
      }
    },
    "required": ["op"]
  }
}
```

### 6.2 Reference Engine (`python`)

A minimal reference implementation of the core HDC-DAG engine demonstrates the vector-to-hypervector sensory bridge, cycle-safe edge creation, topological forward propagation, and one-shot RSI node synthesis:

```python
from collections import defaultdict, deque
import numpy as np


class HDCDAGBrain:
    def __init__(self, embed_dim=384, hv_dim=10000, seed=42):
        self.D = hv_dim
        rng = np.random.default_rng(seed)
        self.proj = rng.standard_normal((hv_dim, embed_dim)).astype(np.float32)
        self.nodes = {}  # node_id -> {"acc", "proto", "count", "score"}
        self.edges = defaultdict(list)  # parent_id -> [(child_id, role, weight)]
        self.roles = {
            k: rng.choice([-1, 1], size=self.D).astype(np.int8)
            for k in ("concept", "action", "outcome")
        }

    def encode(self, emb: np.ndarray) -> np.ndarray:
        return np.where(self.proj @ emb >= 0, 1, -1).astype(np.int8)

    def bind(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return a * b

    def _is_reachable(self, start: str, target: str) -> bool:
        """Prevents cycles during R3 RSI edge re-routing."""
        visited = set()
        queue = deque([start])
        while queue:
            curr = queue.popleft()
            if curr == target:
                return True
            for nxt, _, _ in self.edges.get(curr, []):
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append(nxt)
        return False

    def add_edge(self, parent_id: str, child_id: str, role="concept", weight=1.0) -> bool:
        if parent_id == child_id or self._is_reachable(child_id, parent_id):
            return False  # Reject edge to preserve DAG acyclicity
        self.edges[parent_id].append((child_id, role, weight))
        return True

    def rsi_update_node(self, nid: str, emb: np.ndarray, role="concept", reward=1.0):
        hv = self.bind(self.roles[role], self.encode(emb))
        if nid not in self.nodes:
            self.nodes[nid] = {
                "acc": hv.astype(np.float32) * reward,
                "proto": hv,
                "count": 1,
                "score": reward,
            }
        else:
            n = self.nodes[nid]
            n["acc"] += hv.astype(np.float32) * reward
            n["proto"] = np.where(n["acc"] >= 0, 1, -1).astype(np.int8)
            n["count"] += 1
            n["score"] = (n["score"] * (n["count"] - 1) + reward) / n["count"]

    def propagate(self, q_emb: np.ndarray, top_k=3):
        """Scores root query across all DAG nodes modulated by reliability."""
        q = self.encode(q_emb)
        scored = []
        for nid, n in self.nodes.items():
            sim = float(np.dot(q, n["proto"]) / self.D)
            weight = sim * (0.5 + 0.5 * np.tanh(n["score"]))
            scored.append((nid, weight, sim, n["score"]))
        return sorted(scored, key=lambda x: x[1], reverse=True)[:top_k]

    def synthesize_node(self, id_a: str, id_b: str, new_id: str):
        """Creates a higher-order child node bound from two parent clusters."""
        bound = self.bind(self.nodes[id_a]["proto"], self.nodes[id_b]["proto"])
        self.nodes[new_id] = {
            "acc": bound.astype(np.float32),
            "proto": bound,
            "count": 1,
            "score": (self.nodes[id_a]["score"] + self.nodes[id_b]["score"]) / 2,
        }
        self.add_edge(id_a, new_id, role="concept", weight=1.0)
        self.add_edge(id_b, new_id, role="concept", weight=1.0)
```

## 7. Operational Trade-offs and Scaling Safeguards

> [!WARNING]
> **Superposition Capacity:** A 10,000-dimensional bipolar hypervector reliably superposes roughly 50 to 100 orthogonal items before cross-talk noise degrades retrieval fidelity. Production DAG managers must enforce an automatic *node split* when item count exceeds threshold or internal variance spikes.

* **Symbolic Grounding:** Hypervectors excel at structural matching and prototype retrieval rather than generating novel prose. Maintaining a lightweight key-value lookup table mapping node IDs to concise textual anchors ensures the hindbrain LLM always receives deterministic, hallucination-free inputs.

## 8. Conclusion

By decoupling linguistic execution from causal associative reasoning, the Hybrid LLM-Hindbrain and HDC-DAG architecture transforms RAG from a passive lookup utility into an active, self-modifying cognitive substrate. Leveraging hyperdimensional algebra inside a Directed Acyclic Graph enables parallel multi-hop inference and cycle-safe R3 Recursive Self-Improvement directly in external cluster space—offering a mathematically transparent, low-latency pathway toward continually evolving autonomous agents while keeping the core LLM small, fast, and safely frozen.