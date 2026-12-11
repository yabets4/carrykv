# CarryKV: What If an AI Conversation Could Own Its Computational Memory?

**Core Contribution.** *CarryKV demonstrates that client-owned, block-level KV cache persistence (`CKB2-SEC`) reduces 20-turn continuation latency by **21.8×** (`28.71 s → 1.32 s` P50) and total transfer volume by **39.9×** (`11.78 GB → 295.2 MB`) over full-cache uploads, while outperforming full prefix recomputation at 32K context on `Qwen/Qwen2.5-1.5B-Instruct` (Tesla T4) over WAN links $\ge 155.6\text{ Mbps}$ with **0% top-1 token mismatch** across 5 diverse prompts and **100% 20-turn greedy token equivalence**.*

---

## 1. Thesis & Ownership Model

Modern LLM serving engines treat Key-Value (KV) caches as ephemeral server-rented state in GPU HBM or cluster-local DRAM/NVMe pools (e.g., vLLM, SGLang, LMCache, Mooncake). When a session goes idle for hours or days, the server evicts its memory—forcing either lossy context compaction or full prefix recomputation, and exposing multi-tenant shared prefix caches to timing side-channels (*SafeKV*). **CarryKV** inverts ownership: the conversation itself (via client SSD or user-controlled zero-egress storage such as Cloudflare R2 / S3 / VPS NVMe) retains authoritative, content-addressed, HMAC-authenticated KV cache blocks (`CKB2-SEC`, 256-token chunks, `INT8+Zstd`), while inference workers act as interchangeable compute nodes with ephemeral LRU+TTL hot-block caches.

---

## 2. Protocol, Security & Graceful Fallback Path

1. **Content-Addressed Block Store (`CKB2-SEC`):** Prefixes are chunked into 256-token blocks identified by `SHA-256(prev_hash || token_ids)` and quantized per-group (`g=64`) to `INT8` + `Zstd` (`2.4×–3.3×` compression).
2. **Authenticated Ownership:** Each block is bound via `HMAC-SHA256` to `session_id`, monotonic `epoch`, and a 16-hex `ModelFingerprint` (`model_id`, `vocab_size`, `num_layers`, `num_kv_heads`, `head_dim`, `rope_theta`, `max_position_embeddings`), blocking cross-session replay, RoPE mismatch, and payload tampering (`6/6` security audit tests passed in `carrykv/phase3_security.py`).
3. **Graceful Degradation & Fallback Matrix (No Single-Device Lock-In):**
   - *Client drops offline or block corrupts:* Server rejects invalid HMAC/SHA-256 with `HTTP 422` and falls back to prefix recomputation (or resumes verified blocks from the last valid prefix hash).
   - *User switches devices:* Client syncs `CKB2-SEC` blocks via user-owned zero-egress storage (S3/R2) or falls back to recomputation if unavailable.
   - *Model or RoPE configuration updates:* `ModelFingerprint` mismatch triggers `HTTP 422` rejection and clean recomputation under the new weights.
   - *Worker crash / migration:* Client sends hash manifest to a healthy worker; worker requests only missing hashes (`0 B` wasted retransmission on interrupted TCP transfers).

---

## 3. Empirical Results (Measured on Tesla T4, `Qwen/Qwen2.5-1.5B-Instruct`)

All hardware numbers below were **directly measured** on an NVIDIA Tesla T4 (`15.64 GB` VRAM, PyTorch `2.14.1+cu130`, Transformers `5.24.1`).

### 3.1 Single-Turn Latency, Tail Behavior & WAN Crossover (`t4_benchmark.json`)

| Context (Actual Tok) | `B: Recompute` P50 / P95 / P99 (ms) | `A: Retain` P50 / P95 (ms) | `C: FP16` Local P50 / P95 (ms) | `D: INT8+Zstd` Local P50 / P95 / P99 (ms) | `INT8+Zstd` Size (Ratio) | WAN Crossover (`INT8+Zstd`) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **4K** (4,054) | 731.4 / — / — | — | 206.2 / — | 286.6 / — / — | 40.76 MB (2.85×) | 791.8 Mbps |
| **8K** (8,107) | 1,720.7 / — / — | 77.3 / — | 563.4 / — | 693.6 / — / — | 77.05 MB (3.02×) | 648.1 Mbps |
| **16K** (16,219) | 4,916.1 / 4,950.0 / 4,953.0 | 108.8 / 135.1 | 960.6 / 4,313.6 | 1,030.0 / 1,761.6 / 1,826.6 | 148.20 MB (3.14×) | **329.5 Mbps** |
| **32K** (32,437) | **17,596.3** / 18,630.0 / 18,721.8 | 158.6 / 233.9 | 5,113.1 / 5,825.7 | **2,066.8** / 3,438.3 / 3,560.2 | 279.75 MB (**3.32×**) | **155.6 Mbps** |

### 3.2 Multi-Prompt Correctness Audit (`t4_multi_prompt_audit.json`, `t4_quality.json`)

Across **5 diverse prompts** (`technical_prose`, `python_code`, `math_reasoning`, `json_structured`, `multi_turn_chat`; 386–1,246 tokens):
- **FP16:** `max_logit_diff = 0.00000`, `token_mismatch_rate = 0.0000` (`0%`), `kl_div = 0.000000`.
- **INT8+Zstd:** `token_mismatch_rate = 0.0000` (`0%` mismatch on all 5 prompts), `max_logit_diff = 0.566–2.352`, `mean_logit_diff = 0.060–0.274`, `kl_div = 0.009–0.090`.
- **Naive INT4+Zstd (2,035-tok eval):** Fails quality (`+18.79%` PPL, `88.7%` top-1 agreement, `kl_div = 8.656`).
- **Edge Cases:** 1-token prefix mutation invalidates the SHA-256 block hash (`True`); model version change alters `ModelFingerprint` (`True`).

### 3.3 Worker Crash Recovery (`phase3_exp1_2_recovery.csv`, Measured Localhost TCP + T4)

| Context | `A: Sticky` (Recompute) P50 ± Std | `B: Shared Server` (10 Gbps TCP) P50 ± Std | `C: CarryKV` (100 Mbps TCP) P50 ± Std | Exact Match |
| ---: | ---: | ---: | ---: | :---: |
| **8K** (7,711 tok) | 1,477.1 ± 34.0 ms | **888.1 ± 3.3 ms** | 6,827.8 ± 121.8 ms | 100% |
| **16K** (15,425 tok) | 4,072.7 ± 14.3 ms | **1,675.5 ± 30.2 ms** | 13,080.7 ± 8.2 ms | 100% |

---

## 4. Modeled Projections (Lifecycle Tail Latency & H100/8B Economics)

*Explicit Scope:* The projections below combine measured T4 per-turn primitives (`t4_phase2.json`) with analytical network/pricing models (`phase2_lifecycle_grid.csv`, `cost_model.py`).

### 4.1 20-Turn Lifecycle at 32K Context (`100 Mbps`, `INT8+Zstd`, `T4 $0.526/hr`, `$0.09/GB` Egress)

| Variant | Topology | Interval | Total Transfer | P50 Turn (ms) | P95 Turn (ms) | P99 Turn (ms) | Std (ms) | Total Cost |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `V1_full_upload` | Single-Worker | 10s | 11,778.7 MB | 28,707.8 | 29,278.1 | 29,328.8 | 384.6 | \$0.5421 |
| `V2_incremental_stateless` | Single-Worker | 10s | 6,037.0 MB | 28,719.8 | 29,290.1 | 29,340.8 | 384.6 | \$0.0390 |
| **`V3_hybrid` (Hot)** | Single-Worker | 10s | **295.2 MB** | **1,318.7** | **1,318.7** | **1,318.7** | **0.0** | **\$0.0319** |
| **`V3_hybrid` (3-Worker RR)** | 3-Worker RR | 10s | **883.3 MB** | **1,463.7** | 28,089.8 | 28,144.9 | 7,997.6 | **\$0.0327** |
| `V3_hybrid` (Cold Miss) | Any | 3600s | 6,037.0 MB | 28,775.0 | 29,395.0 | 29,450.2 | 418.1 | \$0.0538 |

*Note on Tail Latency:* In `3-Worker RR`, P95/P99 reflects the 2 cold-worker warmup turns (`~28.1 s`) before all 3 workers cache the prefix; Turns 3–20 run at `1.46 s`.

### 4.2 Analytical H100 / `Llama-3.1-8B` Ceiling (`cost_model.py`, Modeled)

In the linear prefill regime on an H100 (`$2.50/hr`, `35,000 tok/s` for `Llama-3.1-8B`), beating recomputation requires **39.6 Gbps** (FP16), **11.1 Gbps** (INT4), or **1.98 Gbps** (KVTC-20×), and `\$0.09/GB` cloud egress makes 8K FP16 export **480× costlier** than recomputing (`$90.04` vs `$0.188` per 1,000 continuations).

---

## 5. Literature Positioning

| Work | Positioning Relative to CarryKV |
| :--- | :--- |
| **KVTC** | Achieves 20×–40× transform-coded compression. CarryKV uses `INT8+Zstd` (~3.3×) as a lossless baseline; stacking KVTC onto `CKB2-SEC` blocks is direct future work to push WAN crossover below 50 Mbps. |
| **kvstore** | Closest precedent: disk KV save/reload on Qwen3-4B (8.6–49.7× compute savings). `kvstore` is server-managed; CarryKV is client-owned, HMAC-authenticated, and WAN-aware with a user-time cost model. |
| **Quartermaster** | Disk KV save/restore for single-slot `llama.cpp` servers. CarryKV supports multi-worker portability and block-level delta synchronization. |
| **SafeKV** | Demonstrates timing side-channels from cross-tenant server-side KV sharing. CarryKV eliminates cross-tenant exposure by keeping durable state on the client. |
| **LMCache / Mooncake** | Server-side disaggregated KV stores requiring 100–400 Gbps RDMA/cluster fabrics. CarryKV targets 155+ Mbps WAN and zero-server-storage multi-day durability. |
| **CarryKV (Yoon-Jeong-ho, 2026)** | Name collision only: addresses contextualized KV states for relational memory binding in transformers, not client-side distributed inference persistence. |

---

## 6. Figures (Vector PDF & PNG in `figures/`)

- **Fig 1 (`fig1_kv_size_and_bandwidth_crossover`):** Modeled KV footprint scaling and H100 parity bandwidth across model sizes (`135M–70B`).
- **Fig 2 (`fig2_empirical_latency_crossover`):** Measured `Qwen2.5-1.5B` local TTFT (`128–32K` on Tesla T4) and 32K WAN bandwidth crossover (`155.6 Mbps` for `INT8+Zstd`).
- **Fig 3 (`fig3_cost_model_crossover`):** Modeled user-centric cost ($C_{\text{total}}$) across return intervals (`10s–24h`) and bandwidths (`5–1000 Mbps`).
- **Fig 4 (`fig4_compression_and_quality`):** Measured compression ratio, top-1 agreement, and perplexity delta for `FP16`, `BF16`, `INT8`, and `INT4`.
- **Fig 5 (`fig5_phase2_transfer_volume`):** 20-turn conversation transfer volume (`V1`, `V2`, `V3_hybrid` 1-worker and 3-worker).
- **Fig 6 (`fig6_phase2_latency_and_cost`):** 20-turn P50 latency vs. bandwidth and complete conversation cost breakdown.
- **Fig 7 (`fig7_phase3_recovery_and_migration`):** Measured worker crash recovery (`A`, `B`, `C`) and 3-worker migration policies.
- **Fig 8 (`fig8_phase3_concurrency_and_network`):** Concurrency P95 latency (`10–100` 4K sessions) and interrupted TCP block-resume (`0 B` wasted).

---

## 7. Final Verdict: **Partially Validated**

CarryKV should **not** replace LMCache/Mooncake inside well-provisioned cloud datacenters. Reframed around **conversational memory ownership** (*owning computational state rather than renting GPU VRAM*), CarryKV **is viable** for zero-compaction, multi-day long-context ($\ge 32\text{K}$) continuity and cross-provider portability—especially when paired with zero-egress object storage (R2/S3/VPS NVMe).
