# UnifiedLoopedMoE-Hybrid: A Hybrid Recurrent-Attention, Sparse MoE, Adaptive-Delta Looped Architecture with Latent Reasoning

## 1. Architectural Overview

**UnifiedLoopedMoE-Hybrid** is a decoder-only causal language model designed to decouple total parameter capacity from per-token active compute while supporting continuous latent reasoning at inference time. It organizes computation into a three-stage **Sandwich-Loop** topology coupled with a **Hybrid Link Adapter**:

$$\text{Input} \xrightarrow{\text{Emb + Engram}} \text{Prelude} \xrightarrow{\mathbf{s}_0} \underbrace{\mathcal{R}_\theta^{(k)}}_{\text{Looped Core}} \xrightarrow{\mathbf{s}_k} \text{Coda} \xrightarrow{\text{RMSNorm}} \mathbf{h} \begin{cases} \xrightarrow{\mathbf{W}_{\text{LM}}} \text{Logits} \\ \xrightarrow{\text{HybridLinkAdapter}} \hat{\mathbf{e}}_{t+1} \end{cases}$$

Given an input token sequence $\mathbf{x} = (x_1, \dots, x_T) \in \{1, \dots, V\}^T$ (or raw continuous embeddings $\mathbf{E}_{\text{in}} \in \mathbb{R}^{T \times d}$ during latent decoding), the initial representation $\mathbf{h}^{(0)} \in \mathbb{R}^{T \times d}$ combines tied token embeddings, learned positional embeddings, and a static hash-indexed bigram residual (**Engram Memory**):

$$\mathbf{h}^{(0)} = \mathbf{E}_{\text{tok}}[\mathbf{x}] + \mathbf{E}_{\text{pos}}[0{:}T-1] + \text{Engram}(\mathbf{x})$$

The final two vocabulary indices are reserved as mode-switching control tokens:
- $x_{\text{BOT}} = V - 2$ (`<|begin_latent|>`): enters continuous latent reasoning mode.
- $x_{\text{EOT}} = V - 1$ (`<|end_latent|>`): exits latent reasoning mode and resumes discrete token generation.

---

## 2. Component Formulations

### 2.1 Root Mean Square Normalization (`RMSNorm`)

All pre-normalization layers, attention QK-normalizations, latent KV normalizations, and the adapter input norm use RMSNorm computed in FP32 and cast back to the activation dtype:

$$\text{RMSNorm}(\mathbf{u}) = \frac{\mathbf{u}}{\sqrt{\frac{1}{d}\sum_{j=1}^{d} u_j^2 + \epsilon}} \odot \boldsymbol{\gamma}, \qquad \epsilon = 10^{-6}$$

### 2.2 Engram Memory (`EngramMemory`)

To offload local bigram recall from the looped core, `EngramMemory` performs a deterministic hash lookup over adjacent token pairs $(x_t, x_{t-1})$ with $x_0 = 0$:

$$h_t = \big(x_t \cdot p_1 \oplus x_{t-1} \cdot p_2\big) \bmod B_{\text{eng}}, \qquad p_1 = 1000003,\; p_2 = 999983$$

$$\text{Engram}(\mathbf{x})_t = \alpha \cdot \mathbf{W}_{\text{eng}} \mathbf{E}_{\text{eng}}[h_t]$$

where $\mathbf{E}_{\text{eng}} \in \mathbb{R}^{B_{\text{eng}} \times d_{\text{eng}}}$, $\mathbf{W}_{\text{eng}} \in \mathbb{R}^{d \times d_{\text{eng}}}$, and $\alpha \in \mathbb{R}$ is a learned scalar gate initialized to $0.1$.

### 2.3 Hybrid Sequence Mixers (3:1 Ratio)

Every `UnifiedBlock` alternates between an $O(T)$ linear mixer and a compressed-KV attention layer in a **3:1 ratio** within the core:

#### Gated Linear Delta Mixer (`GatedLinearDeltaMixer`)
A hardware-efficient local state mixer combining a depthwise causal 1D convolution ($K=4$, $\text{groups}=d$) with a sigmoid forget gate and a SiLU output gate:

$$[\mathbf{v}, \mathbf{f}_{\text{logit}}, \mathbf{g}] = \mathbf{W}_{\text{in}}\mathbf{u} \in \mathbb{R}^{T \times 3d}$$

$$\mathbf{h} = \sigma(\mathbf{f}_{\text{logit}}) \odot \text{Conv1D}_{\text{causal}}(\mathbf{v}) + \big(1 - \sigma(\mathbf{f}_{\text{logit}})\big) \odot \mathbf{v}$$

$$\text{GLDM}(\mathbf{u}) = \mathbf{W}_{\text{out}}\big(\text{RMSNorm}(\mathbf{h}) \odot \text{SiLU}(\mathbf{g})\big)$$

#### Multi-Head Latent Attention (`MultiHeadLatentAttention`)
Compresses keys and values into a shared low-rank latent vector $\mathbf{c}_{KV} \in \mathbb{R}^{T \times d_{\text{lat}}}$ ($d_{\text{lat}} \ll d$) prior to per-head up-projection and QK-normalized causal scaled dot-product attention:

$$\mathbf{q} = \text{RMSNorm}_h(\mathbf{W}_Q \mathbf{u}), \qquad \mathbf{c}_{KV} = \text{RMSNorm}(\mathbf{W}_{\text{down}}^{KV}\mathbf{u})$$

$$\mathbf{k} = \text{RMSNorm}_h(\mathbf{W}_{\text{up}}^K \mathbf{c}_{KV}), \qquad \mathbf{v} = \mathbf{W}_{\text{up}}^V \mathbf{c}_{KV}$$

$$\text{MLA}(\mathbf{u}) = \mathbf{W}_O \,\text{SDPA}_{\text{causal}}(\mathbf{q}, \mathbf{k}, \mathbf{v})$$

*Note: Although `mla_rope_dim` is defined in the configuration signature, rotary position embeddings are not currently applied; positional information is supplied by $\mathbf{E}_{\text{pos}}$.*

### 2.4 Feed-Forward Layers

#### Dense SwiGLU Expert (`SwiGLUExpert`)
$$\text{SwiGLU}(\mathbf{u}) = \mathbf{W}_{\text{down}}\big(\text{SiLU}(\mathbf{W}_{\text{gate}}\mathbf{u}) \odot \mathbf{W}_{\text{up}}\mathbf{u}\big)$$

Dense Prelude and Coda blocks use an intermediate width of $2 d_{\text{exp}}$.

#### Sparse Mixture-of-Experts (`SparseMoELayer`)
Each MoE layer consists of **1 always-active shared expert** $E_{\text{shared}}$ and **$N$ routed experts** $\{E_1, \dots, E_N\}$ (each of width $d_{\text{exp}}$). A linear router produces logits $\mathbf{z} = \mathbf{W}_r \mathbf{u}$ in FP32, selects the top-$2$ experts $\mathcal{T}_2(\mathbf{u})$, and renormalizes their softmax weights:

$$\mathbf{p} = \text{Softmax}(\mathbf{z}), \qquad \tilde{p}_e = \frac{p_e}{\sum_{j \in \mathcal{T}_2(\mathbf{u})} p_j + 10^{-6}}$$

$$\text{MoE}(\mathbf{u}) = E_{\text{shared}}(\mathbf{u}) + \sum_{e \in \mathcal{T}_2(\mathbf{u})} \tilde{p}_e E_e(\mathbf{u})$$

Each MoE layer also returns a Switch-style load-balancing statistic computed in FP32:

$$\mathcal{L}_{\text{aux}} = N \sum_{e=1}^{N} f_e \cdot \bar{p}_e$$

where $f_e$ is the fraction of tokens routed to expert $e$ and $\bar{p}_e$ is the mean routing probability assigned to expert $e$.

### 2.5 Loop Conditioning & Adaptive-Delta Updates (Dory 2.0)

For pass index $i \in \{0, \dots, k-1\}$ under total loop budget $k$, the core is conditioned on a combined embedding:

$$\mathbf{c}_{i,k} = \mathbf{E}_{\text{step}}[i] + \mathbf{E}_{\text{budget}}[k] \in \mathbb{R}^d$$

Inside each core block, a zero-initialized low-rank adapter of rank $r$ injects $\mathbf{c}_{i,k}$ prior to the sequence mixer:

$$\tilde{\mathbf{h}} = \mathbf{h} + \mathbf{W}_{\text{up}}^{\text{adp}}\,\text{SiLU}\big(\mathbf{W}_{\text{down}}^{\text{adp}}(\mathbf{h} + \mathbf{c}_{i,k})\big)$$

After applying all $L_{\text{core}}$ blocks to the previous state $\mathbf{s}_{i-1}$ to obtain the candidate state $\mathbf{r}_i$, the core performs an **Adaptive-Delta** gated residual update (gate bias initialized to $+1.0$):

$$\boldsymbol{\beta}_i = \sigma\Big(\mathbf{W}_\beta \big[\text{RMSNorm}(\mathbf{s}_{i-1}) \,\|\, \text{RMSNorm}(\mathbf{r}_i)\big] + \mathbf{b}_\beta\Big)$$

$$\mathbf{s}_i = \mathbf{s}_{i-1} + \boldsymbol{\beta}_i \odot (\mathbf{r}_i - \mathbf{s}_{i-1})$$

### 2.6 Hybrid Link Adapter & Latent Decoding (`HybridLinkAdapter`)

To enable continuous latent reasoning without discrete sampling bottlenecks, a 2-layer residual adapter maps final normalized hidden states $\mathbf{h}_t$ back into the token-embedding space:

$$\hat{\mathbf{e}}_{t+1} = \text{HybridLink}(\mathbf{h}_t) = \mathbf{h}_t + \mathbf{W}_2 \,\text{SiLU}\big(\mathbf{W}_1 \,\text{RMSNorm}(\mathbf{h}_t)\big)$$

with hidden width $2d$. During inference (`generate_hybrid`), emitting `<|begin_latent|>` switches the decoder into latent mode:
1. At each latent step, $\hat{\mathbf{e}}_{t+1} = \text{HybridLink}(\mathbf{h}_t)$ is fed directly as the next continuous input embedding.
2. The nearest vocabulary token is monitored via cosine similarity against $\mathbf{E}_{\text{tok}}$ for interpretability (`latent_trace`).
3. Latent reasoning terminates when the nearest token is `<|end_latent|>` or `max_latent_steps` is reached, appending $\mathbf{E}_{\text{tok}}[x_{\text{EOT}}]$ and returning to standard discrete decoding.

---

## 3. Block-Level Layer Topology

| Stage | Layer Index | Sequence Mixer | FFN Type | Loop Adapter |
| :--- | :---: | :--- | :--- | :---: |
| **Prelude** | $0$ | `GatedLinearDeltaMixer` | Dense `SwiGLU` ($2 d_{\text{exp}}$) | — |
| **Prelude** | $1$ | `MultiHeadLatentAttention` | `SparseMoELayer` ($1 + N$, top-$2$) | — |
| **Core** ($\times k$) | $i:\, (i+1) \bmod 4 \neq 0$ | `GatedLinearDeltaMixer` | `SparseMoELayer` ($1 + N$, top-$2$) | Rank $r$ |
| **Core** ($\times k$) | $i:\, (i+1) \bmod 4 = 0$ | `MultiHeadLatentAttention` | `SparseMoELayer` ($1 + N$, top-$2$) | Rank $r$ |
| **Coda** | $0$ | `GatedLinearDeltaMixer` | `SparseMoELayer` ($1 + N$, top-$2$) | — |
| **Coda** | $1$ | `MultiHeadLatentAttention` | Dense `SwiGLU` ($2 d_{\text{exp}}$) | — |

---

## 4. Model Configurations

All variants share vocabulary size $V = 32{,}000$ (with $V-2, V-1$ reserved for `<|begin_latent|>` and `<|end_latent|>`), maximum context length $T_{\max} = 512$, weight-tied input/output embeddings, $L_{\text{pre}} = 2$, $L_{\text{coda}} = 2$, and a $2d$ `HybridLinkAdapter`.

| Hyperparameter | Symbol | `tiny_t4` | `600M` (Default) | `1B` |
| :--- | :---: | :---: | :---: | :---: |
| Hidden dimension | $d$ | 512 | 768 | 1,024 |
| Attention heads | $n_h$ | 8 | 12 | 16 |
| Head dimension | $d_h$ | 64 | 64 | 64 |
| MLA latent dimension | $d_{\text{lat}}$ | 96 | 128 | 192 |
| MLA RoPE dimension *(unused)* | $d_{\text{rope}}$ | 16 | 32 | 32 |
| Core layers per loop | $L_{\text{core}}$ | 4 | 8 | 12 |
| Routed experts per MoE | $N$ | 8 | 16 | 32 |
| Expert hidden dimension | $d_{\text{exp}}$ | 256 | 384 | 512 |
| Engram hash buckets | $B_{\text{eng}}$ | 8,192 | 32,768 | 65,536 |
| Engram embedding dim | $d_{\text{eng}}$ | 64 | 128 | 128 |
| Loop adapter rank | $r$ | 32 | 64 | 128 |