# Project CarryKV: Client-Owned KV Cache Persistence for LLM Inference

> **Core Thesis:** *What if an AI conversation could own its computational memory rather than rent it from an inference server?*

**Research Category:** LLM Inference Systems, Distributed Computing, Memory Management, Inference Optimization  
**Verdict:** **Partially Validated** (Google Colab `Tesla T4` 15.64 GB VRAM with `Qwen/Qwen2.5-1.5B-Instruct` up to 32K tokens + Local `GTX 860M` / Ollama baseline + User-Centric Cost Model)

---

## Executive Summary

CarryKV investigates whether transferring ownership of persistent LLM Key-Value (KV) caches from inference servers to client devices—or user-controlled zero-egress storage (e.g., Cloudflare R2 / S3 / VPS NVMe)—improves continuation latency, GPU memory efficiency, multi-day conversation durability, and serving economics.

1. **The Linear-Regime Bit-Rate Barrier ($\le 4\text{K}$ tokens):** Because both KV cache size $S(N) = c_{\text{kv}} N$ and linear prefill time $T_{\text{prefill}}(N) \approx N / R_{\text{prefill}}$ scale linearly with context length $N$, the crossover bandwidth $B_{\text{req}} = c_{\text{kv}} R_{\text{prefill}}$ is invariant to context length. On an H100 (`Llama-3.1-8B`, $35{,}000\text{ tok/s}$), beating recomputation requires **39.6 Gbps** (FP16), **11.1 Gbps** (INT4), or **1.98 Gbps** (20× KVTC). Under `\$0.09/GB` cloud internet egress, exporting an 8K FP16 cache costs **\$90.04 per 1,000 continuations** vs. **\$0.188** to recompute (**480× costlier**).
2. **The Quadratic-Attention Crossover ($\ge 16\text{K}$–$32\text{K}$ tokens on Tesla T4):** On `Qwen/Qwen2.5-1.5B-Instruct`, quadratic attention slows T4 prefill from **5,846 tok/s** (2K) to **1,843 tok/s** (32,437 tokens, **17.60 seconds** to recompute). At 32K tokens, `CarryKV INT8+Zstd` (`279.8 MB`, `3.32×`) restores in **2.07 s** and beats T4 recomputation over any **$\ge 155.6\text{ Mbps}$** uplink with **100% exact token match**.
3. **Hybrid Block Ownership (`CKB2-SEC`) Beats Full-Upload & Stateless Incremental:** Pure stateless incremental upload still forces full prefix uploads on every turn (`28.72 s` P50 at 32K, 100 Mbps). Combining **authoritative client-owned `CKB2-SEC` blocks** (`256`-token chunks, `INT8+Zstd`, `HMAC-SHA256`) with **ephemeral worker hot-block caches (LRU+TTL)** cuts 20-turn 32K transfer by **39.9×** (`11.78 GB → 295.2 MB`), P50 latency by **21.8×** (`28.71 s → 1.32 s`, **9.6× faster** than T4 recomputation), and achieves **20/20 (100%) exact greedy token equivalence**.
4. **Versus Conventional Shared Server Caching:** Inside a well-provisioned datacenter with 10+ Gbps shared RAM/NVMe (e.g., LMCache or Mooncake), `Shared Server Cache` outperforms CarryKV over 100 Mbps WAN by **7.8×** on 16K worker crash recovery (`1.68 s` vs `13.08 s`) and **3.9×** under 100-session memory pressure (`1.18 s` vs `4.56 s`). CarryKV's real value is **zero-compaction, multi-day conversation ownership** across independent GPUs or zero-egress storage.

---

## 1. System Architecture

```mermaid
flowchart LR
    C["Client Device\n(Authoritative CKB2-SEC Blocks on SSD)"]
    R["Router\n(Prefer Sticky, Fallback Any Worker)"]
    W0["Worker A\n(LRU+TTL Hot Cache)"]
    W1["Worker B\n(LRU+TTL Hot Cache)"]
    S["Shared Cluster Cache\n(Optional: LMCache/Mooncake)"]

    C -- "1. Hash Manifest + New Tokens" --> R
    R -- "Sticky Hit (0 MB prefix upload)" --> W0
    R -- "Crash / Migration" --> W1
    W1 -. "Check Hot / Shared" .-> S
    W1 -- "2. Request Missing Hashes" --> C
    C -- "3. Upload Only Missing Blocks\n(INT8+Zstd, HMAC, RoPE FP, SHA-256)" --> W1
    W1 -- "4. Incremental Prefill + Delta Block" --> C
```

---

## 2. Literature & Existing-System Comparison

| System / Paper | Problem Solved | Where KV Lives | Cache Movement | Latency / Memory Trade-off | Overlap with CarryKV | Unexplored / Gap |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **PagedAttention / vLLM** | GPU VRAM fragmentation & shared prefix recompute | GPU HBM (paged blocks) | Intra-GPU block table + APC hash lookup | <4% fragmentation; 2–4× throughput | Both manage non-contiguous KV blocks | Loses state on server eviction |
| **SGLang RadixAttention** | Redundant prefill for multi-turn chat & RAG | GPU HBM indexed by CPU radix tree | Logical tree match → physical block reuse | Near-zero TTFT on hit; LRU eviction | Both target multi-turn prefix reuse | Server-owned; evicted branches recompute |
| **LMCache** | GPU VRAM ceiling & cross-instance isolation | Tiered: HBM → RAM → NVMe → Redis/Mooncake | Async connectors across vLLM/SGLang | Trades NVMe/RDMA BW for HBM capacity | Decouples KV lifecycle from engine | Storage remains server/cluster-side |
| **Mooncake (Kimi)** | Prefill/decode interference & SLO violations | Disaggregated Mooncake Store (DRAM + SSD) | Custom Transfer Engine (RDMA/RoCE/GPUDirect) | High throughput; early rejection | Proves disaggregated KV transfer at scale | Requires 100–400 Gbps RDMA, not WAN |
| **KIVI / KVQuant** | HBM footprint at long contexts | GPU HBM (INT4 / INT2) | In-kernel dequantization | 4×–8× memory reduction; <0.1 ppl loss | Compression primitive for KV transfer | Focuses on compute-time memory |
| **KVTC (Transform Coding)** | Extreme KV size for off-GPU storage | Off-GPU RAM / SSD | PCA decorrelation + DP bits + entropy coding | **20×–40× compression** without retraining | Key enabler for CarryKV over WAN | Compression compute vs H100 prefill |
| **kvstore ("Can I Buy Your KV Cache?")** | Disk KV save/reload across sessions | Server local disk | Save/reload KV tensors (8.6–49.7× compute savings on Qwen3-4B) | Trades disk I/O for prefill compute | Closest precedent for persistent KV reload | Server-managed, no client ownership or WAN/user-time cost model |
| **Quartermaster** | Disk KV save/restore for `llama.cpp` | Single-slot server disk | `llama.cpp` slot save/restore | Eliminates cold prompt eval on restart | Validates disk-backed KV persistence | Single-slot, server-managed, not multi-worker portable |
| **CarryKV (Yoon-Jeong-ho, 2026)** | Relational memory binding in transformers | Model attention memory | Retains contextualized KV states | Improves relational recall | Name collision only (distinct problem) | Not a distributed systems / client-persistence architecture |
| **Safetensors / GPUDirect** | Slow CPU-bounce deserialization | NVMe → GPU HBM | Zero-copy DMA (bypassing CPU DRAM) | Line-rate NVMe-to-VRAM (~7+ GB/s) | Fast server-side restoration | Requires local NVMe, not WAN uploads |

---

## 3. KV Cache Size Calculator & Theoretical H100 Parity

$$S_{\text{raw}}(N) = 2 \cdot L \cdot H_{kv} \cdot d_h \cdot N \cdot b$$

| Model | Context $N$ | FP16 Size | INT4 (grp64) | KVTC (20×) | H100 Prefill (ms) | Req. BW (FP16) | Req. BW (INT4) | Req. BW (KVTC-20×) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **SmolLM2-135M** | 8,192 | 180.00 MiB | 50.62 MiB | 9.00 MiB | 45.51 ms | 35.83 Gbps | 10.08 Gbps | 1.79 Gbps |
| **Qwen2.5-1.5B** | 8,192 | 224.00 MiB | 63.00 MiB | 11.20 MiB | 91.02 ms | 22.29 Gbps | 6.27 Gbps | 1.11 Gbps |
| **Llama-3.1-8B** | 8,192 | 1,024.00 MiB | 288.00 MiB | 51.20 MiB | 234.06 ms | 39.64 Gbps | 11.15 Gbps | 1.98 Gbps |
| **Llama-3.1-70B** | 8,192 | 2,560.00 MiB | 720.00 MiB | 128.00 MiB | 1,260.31 ms | 18.40 Gbps | 5.18 Gbps | **920.13 Mbps** |

![KV Cache Size and Bandwidth Crossover](figures/fig1_kv_size_and_bandwidth_crossover.png)

---

## 4. Measured Tesla T4 Benchmarks (`Qwen/Qwen2.5-1.5B-Instruct`, 128–32K)

**Testbed:** NVIDIA Tesla T4 (`15.64 GB` VRAM), Python `3.13.18`, PyTorch `2.14.1+cu130`, Transformers `5.24.1`, Zstandard `0.25.0`.  
*(Local `GTX 860M` 2 GB VRAM baseline with `SmolLM2-135M-Instruct` and Ollama `Q4_K_M` is preserved in `results/carrykv_benchmark.json` and `results/ollama_benchmark.json`.)*

### 4.1 Single-Continuation Latency & WAN Crossover

| Context (Actual Tok) | `B: Recompute` p50 (tok/s) | `C: FP16` Local (Size) | `D: INT8+Zstd` Local (Size, Ratio) | `D: INT4+Zstd` Local (Size, Ratio) | Crossover `INT8+Zstd` |
| ---: | ---: | ---: | ---: | ---: | ---: |
| **128** (125) | 54.1 ms (2,309) | 47.3 ms (3.58 MB) | 52.6 ms (1.60 MB, 2.25×) | 46.6 ms (0.63 MB, 5.67×) | 8,933.1 Mbps |
| **1,024** (1,014) | 181.3 ms (5,593) | 64.5 ms (29.07 MB) | 81.7 ms (11.62 MB, 2.50×) | 60.8 ms (2.72 MB, 10.67×) | 1,008.5 Mbps |
| **4,096** (4,054) | 731.4 ms (5,543) | 206.2 ms (116.24 MB) | 286.6 ms (40.76 MB, 2.85×) | 165.8 ms (8.56 MB, 13.58×) | 791.8 Mbps |
| **8,192** (8,107) | 1,720.7 ms (4,712) | 563.4 ms (232.44 MB) | 693.6 ms (77.05 MB, 3.02×) | 284.5 ms (15.80 MB, 14.71×) | 648.1 Mbps |
| **16,384** (16,219) | 4,916.1 ms (3,299) | 960.6 ms (465.03 MB) | 1,030.0 ms (148.20 MB, 3.14×) | 485.7 ms (30.31 MB, 15.34×) | **329.5 Mbps** |
| **32,768** (32,437) | **17,596.3 ms** (1,843) | **5,113.1 ms** (930.03 MB) | **2,066.8 ms** (279.75 MB, 3.32×) | **954.9 ms** (57.85 MB, 16.08×) | **155.6 Mbps** |

![Empirical Latency Crossover on Tesla T4](figures/fig2_empirical_latency_crossover.png)

### 4.2 Quantization Quality & Multi-Prompt Correctness (`t4_quality.json`, `t4_multi_prompt_audit.json`)

Single-prompt perplexity (`2,035` tokens):

| Precision (+Zstd) | Ratio | Perplexity | PPL Delta | Top-1 Agreement | KL Divergence | Layer-0 Cosine (K / V) |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| **FP16** | 1.10× | 91.664 | 0.000% | 100.0% | 0.0000 | 1.00000 / 1.00000 |
| **BF16** | 1.31× | 91.679 | +0.017% | 100.0% | 0.0022 | 1.00000 / 1.00000 |
| **INT8** | **2.40×** | 91.613 | -0.055% | **96.8%** | 0.0153 | 0.99996 / 0.99995 |
| **INT4** | **8.13×** | **108.884** | **+18.786%** | **88.7%** | **8.6564** | 0.99776 / 0.98391 |

Multi-prompt logit & edge-case audit across **5 diverse prompts** (`technical_prose`, `python_code`, `math_reasoning`, `json_structured`, `multi_turn_chat`; 386–1,246 tokens):
- **FP16:** `max_logit_diff = 0.00000`, `token_mismatch_rate = 0.0000` (0%), `kl_div = 0.000000`.
- **INT8+Zstd:** `token_mismatch_rate = 0.0000` (0% across all 5 prompts), `max_logit_diff = 0.56641` (`math_reasoning`) to `2.35156` (`python_code`), `mean_logit_diff = 0.060–0.274`, `kl_div = 0.0092–0.0899`.
- **Edge Cases:** Changing 1 token in the prompt invalidates the prefix SHA-256 hash (`one_token_mutation_invalidates_hash = True`), and changing the model version/architecture invalidates `ModelFingerprint` (`model_version_change_detected = True`).

![Compression and Quality](figures/fig4_compression_and_quality.png)

---

## 5. Full-Conversation Lifecycle (20 Turns, 100 Mbps, INT8+Zstd)

Comparing **V1 (Full Upload Every Turn)**, **V2 (Incremental Stateless: Upload All, Download 80-tok Delta)**, and **V3 (Hybrid: Server Hot-Block TTL + Client Durable Storage)**:

| Context | Topology | Return Interval | Variant | Total Transfer (MB) | P50 Turn (ms) | Total Cost (\$ USD) |
| ---: | :--- | ---: | :--- | ---: | ---: | ---: |
| **32K** | Single-Worker | 10s | `V1_full_upload` | 11,778.7 | 28,707.8 | \$0.5421 |
| **32K** | Single-Worker | 10s | `V2_incremental_stateless` | 6,037.0 | 28,719.8 | \$0.0390 |
| **32K** | Single-Worker | 10s | **`V3_hybrid` (Hot)** | **295.2** | **1,318.7** | **\$0.0319** |
| **32K** | 3-Worker RR | 10s | **`V3_hybrid` (Portability)** | **883.3** | **1,463.7** | **\$0.0327** |
| **32K** | Any | 3600s | `V3_hybrid` (Cold Miss) | 6,037.0 | 28,775.0 | \$0.0538 |

*20-Turn Numerical Equivalence (4K prefix):* Both `FP16` and `INT8+Zstd` achieved **20/20 (100%) exact greedy token agreement** with full recomputation.

![Transfer Volume](figures/fig5_phase2_transfer_volume.png)
![Lifecycle Latency and Cost](figures/fig6_phase2_latency_and_cost.png)

---

## 6. Systems Validation: Crash Recovery, Migration, Concurrency & Network Reliability

### 6.1 Worker Crash Recovery (Real Localhost TCP + T4 GPU, 3 Trials)

| Context | `A: Sticky Server` (Recompute) | `B: Shared Server` (10 Gbps TCP) | `C: CarryKV Hybrid` (100 Mbps TCP) | Exact Match |
| ---: | ---: | ---: | ---: | :---: |
| **4K** (3,856 tok) | 591.2 ms (std 5.1) | **480.3 ms** (std 23.8) | 3,593.3 ms (std 105.7) | 100% |
| **8K** (7,711 tok) | 1,477.1 ms (std 34.0) | **888.1 ms** (std 3.3) | 6,827.8 ms (std 121.8) | 100% |
| **16K** (15,425 tok) | 4,072.7 ms (std 14.3) | **1,675.5 ms** (std 30.2) | 13,080.7 ms (std 8.2) | 100% |

### 6.2 3-Worker Migration (8K Context, 10 Turns)
- `sticky`: `1.00` hit rate, `6.18 MB` transferred, `52.0 ms` P50 / `52.0 ms` P95.
- `explicit_migration` (W0→W1 at Turn 5): `0.90` hit rate, `83.59 MB`, `52.0 ms` P50 / `3,451.5 ms` P95.
- `random` / `round_robin`: `0.30` / `0.00` hit rate, `163.5–165.3 MB`, `6.0–6.1 s` P95.

![Crash Recovery and Migration](figures/fig7_phase3_recovery_and_migration.png)

### 6.3 Concurrency & Memory Pressure (10, 50, 100 × 4K Sessions)
- T4 VRAM (`15,637 MB`) saturates at **83 FP16 sessions**. At `N=100`, `A_sticky_vram` incurs `17` evictions/recomputes (`1,260.3 ms` P95), whereas `B_shared_ram` holds all 100 `INT8+Zstd` sessions in `3,917 MB` host RAM (`100%` hit, `1,175.9 ms` P95). `C_carrykv_hybrid` (20-slot VRAM cap + client spillover) avoids recompute (`0`) and caps VRAM at `6,596 MB`, but pays `4,560.2 ms` P95 over 100 Mbps WAN.

### 6.4 Network Reliability & Security Audit
- **Interrupted TCP Resume (`20–500 Mbps`, 4K `INT8+Zstd`):** Dropping the TCP stream after 8/16 blocks resumes cleanly with **0 bytes wasted retransmission** and **100% integrity**.
- **Security Audit (`carrykv/phase3_security.py`):** 6/6 tests passed (`HMAC-SHA256` ownership, `ModelFingerprint` + RoPE check, `session_id` + `epoch` replay protection, payload tamper rejection).

![Concurrency and Network Reliability](figures/fig8_phase3_concurrency_and_network.png)
![User-Centric Cost Model](figures/fig3_cost_model_crossover.png)
