# Project CarryKV: Client-Owned KV Cache Persistence for LLM Inference

> **Core Thesis:** *What if an AI conversation could own its computational memory rather than rent it from an inference server?*

An empirical and analytical investigation into whether transferring ownership of persistent LLM Key-Value (KV) caches from inference servers to client devices—or user-controlled zero-egress storage (e.g., S3/R2/VPS NVMe)—enables zero-compaction, multi-day conversation durability and cross-provider portability, and where the latency/economic trade-offs break down.

## System Architecture (15-Second Overview)

```mermaid
flowchart LR
    C["Client Device\n(Authoritative CKB2-SEC Blocks on SSD)"]
    R["Router\n(Prefer Sticky, Fallback Any Worker)"]
    W0["Worker A\n(LRU+TTL Hot Cache)"]
    W1["Worker B\n(LRU+TTL Hot Cache)"]

    C -- "1. Hash Manifest + New Tokens" --> R
    R -- "Sticky Hit (0 MB prefix upload)" --> W0
    R -- "Crash / Migration" --> W1
    W1 -- "2. Request Missing Hashes" --> C
    C -- "3. Upload Only Missing Blocks\n(INT8+Zstd, HMAC, RoPE FP, SHA-256)" --> W1
    W1 -- "4. Incremental Prefill + Delta Block" --> C
```

- **Client** stores durable, content-addressed `CKB2-SEC` (`256`-token) KV blocks compressed with `INT8+Zstd` and authenticated via `HMAC-SHA256`.
- **Workers** keep short-lived LRU+TTL hot-block caches; active sessions pay zero prefix upload, while idle/failed sessions recover from the client without server-side durable storage.

![CarryKV Recovery and Migration](figures/fig7_phase3_recovery_and_migration.png)

## Final Verdict: **Partially Validated**

- **Versus Shared Server Cache (LMCache/Mooncake-style):** Conventional datacenter shared caching (`10+ Gbps` cluster fabric) outperforms CarryKV over `100 Mbps` WAN by **7.8×** on 16K crash recovery (`1.68 s` vs `13.08 s`) and **3.9×** under 100-session memory pressure (`1.18 s` vs `4.56 s`).
- **Where CarryKV Wins:** Long-context ($\ge 32\text{K}$ tokens, `155.6 Mbps` crossover on T4), zero-compaction multi-day durability with zero-egress storage (S3/R2/VPS NVMe), 3-worker portability (`1.46 s` P50 at 32K), and interrupted TCP transfer resume (**0 B** wasted retransmission) with HMAC-authenticated `CKB2-SEC` blocks.

Read the [Full Research Report (REPORT.md)](REPORT.md) and the [Technical Paper (PAPER_CARRYKV.md)](PAPER_CARRYKV.md).

## Key Findings

- **Linear Regime ($\le 4\text{K}$ tokens) & Cloud Egress:** Client-owned KV persistence is **falsified** for short-to-medium contexts over consumer WAN and under standard \$0.09/GB cloud egress. Beating H100 recomputation on `Llama-3.1-8B` requires **39.6 Gbps** (FP16) or **1.98 Gbps** (20× KVTC), while \$0.09/GB egress makes exporting an 8K FP16 cache **480× costlier** than recomputing it (\$90.04 vs. \$0.188 per 1,000 continuations).
- **Quadratic-Attention Crossover ($16\text{K}$–$32\text{K}$ tokens on Tesla T4):** On `Qwen/Qwen2.5-1.5B-Instruct`, quadratic attention slows T4 prefill to **1,843 tok/s** at 32,437 tokens (**17.60 seconds** to recompute). At 32K tokens, `CarryKV INT8+Zstd` (279.8 MB, 3.32×) restores in **2.07 s** and beats T4 recomputation over any **$\ge 155.6\text{ Mbps}$** uplink with **100% next-token match**.
- **Hybrid Block Ownership (`V3_hybrid`):** Pure stateless incremental (`V2`) is falsified for latency (`28.72 s` P50 at 32K) because stateless workers force full prefix uploads every turn. Combining client-owned `CKB2-SEC` blocks with ephemeral worker hot-block caches cuts 20-turn 32K transfer **39.9×** (`11.78 GB → 295 MB`), P50 latency **21.8×** (`28.71 s → 1.32 s`), and preserves **20/20 (100%)** exact token equivalence.

## Limitations & Measurement Scope

To keep claims strictly grounded, this repository separates **directly measured GPU results**, **localhost TCP experiments**, and **modeled WAN economics**:

1. **Directly Measured GPU Results:**
   - **Tesla T4 (`15.64 GB` VRAM, Google Colab):** `Qwen/Qwen2.5-1.5B-Instruct` prefill, incremental turn latency, `DynamicCache` export/restore, `INT8+Zstd` / `INT4+Zstd` compression ratios, perplexity/KL-divergence, 20-turn exact token equivalence, and VRAM saturation limits (`83` concurrent 4K FP16 sessions max) were directly measured on T4 hardware.
   - **GTX 860M (`2 GB` VRAM, Local):** `HuggingFaceTB/SmolLM2-135M-Instruct` (FastAPI + PyTorch) and `hf.co/bartowski/SmolLM2-135M-Instruct-GGUF:Q4_K_M` (Ollama) were directly measured locally up to 2K–4K tokens.
2. **Measured Localhost TCP Experiments (Loopback, Not Physical WAN):**
   - Loopback TCP experiments transmitted real `CKB2-SEC` byte payloads over `127.0.0.1` TCP sockets with token-bucket bandwidth pacing (`20–500 Mbps`), Gaussian RTT jitter (`40 ms ± 15 ms`), and mid-stream connection drops (`50%` block cutoff). These capture real OS socket framing, serialization, and retry behavior, but do not include physical WAN BGP routing, TCP slow-start across real ISPs, or hardware NIC offload.
   - Multi-worker experiments (`Worker A/B/C`) isolated per-worker `WorkerHotCache` states over shared read-only model weights on one T4 GPU rather than running 3 separate `3.1 GB` weight replicas.
3. **Modeled Economics & Extrapolated Concurrency:**
   - H100/A100/T4 cloud hourly rates, \$0.09/GB internet egress, multi-turn lifecycle grids (`phase2_lifecycle_grid.csv`), and 100-session eviction latency breakdowns above T4's 83-session VRAM ceiling are analytical/simulation models parameterized by our measured T4 per-turn and encode/decode timings.
   - Symmetric `HMAC-SHA256` keys require fleet-wide key rotation in production, and KV blocks are non-portable across different model weights or RoPE configurations.

## Reproducibility Guide

| Experiment / Script | Hardware Required | Runtime | Raw Outputs Stored In |
| :--- | :--- | :--- | :--- |
| `python -m carrykv.calculator` | Any CPU | < 1s | stdout tables |
| `python -m carrykv.cost_model` | Any CPU | < 1s | stdout tables |
| `python -m carrykv.phase3_security` | Any CPU | < 1s | stdout (6 security assertions) |
| `python -m carrykv.phase2_analysis` | Any CPU (reads `t4_phase2.json`) | ~2s | `results/phase2_lifecycle_grid.csv` |
| `python -m carrykv.plot_results` / `phase2_plots` / `phase3_plots` | Any CPU (reads `results/*`) | ~3s | `figures/fig1..fig8.png` |
| `python -m carrykv.bench_ollama` | Local Ollama + 2 GB+ GPU/CPU | ~1 min | `results/ollama_benchmark.json` |
| `python -m carrykv.bench_carrykv` & `eval_quality` | Local 2 GB+ GPU or CPU | ~2 min | `results/carrykv_benchmark.json`, `results/quality_eval.json` |
| `python -m carrykv.t4_benchmark_suite` | **16 GB VRAM GPU (Tesla T4+)** | ~4 min | Reproduces `128–32K` crossover (`results/t4_repro_run.json`) |
| **Full T4 Suite** (16K–32K `Qwen2.5-1.5B`) | **16 GB VRAM GPU (Tesla T4+)** | ~5 min | `results/t4_benchmark.json`, `results/t4_quality.json`, `results/t4_multi_prompt_audit.json`, `results/t4_phase2.json`, `results/t4_phase3_exp1_3.json`, `results/t4_phase3_exp4_5.json`, `results/phase3_exp*.csv` |

### Quickstart & Docker Reproducibility

```bash
# Option A: Local Python
pip install -r requirements.txt
python -m carrykv.calculator
python -m carrykv.cost_model
python -m carrykv.phase3_security
python -m carrykv.phase2_analysis

# Option B: Docker (CUDA 12.4 + PyTorch 2.4.1)
docker build -t carrykv .
docker run --rm --gpus all carrykv python -m carrykv.t4_benchmark_suite

# Regenerate all 8 PNG + vector PDF figures from preserved results/
python -m carrykv.plot_results
python -m carrykv.phase2_plots
python -m carrykv.phase3_plots
```

## Repository Structure

```text
carrykv/
  calculator.py      # KV cache size & H100 parity bandwidth calculator
  cost_model.py      # User-centric cost model (C_total = C_compute + C_net + C_storage + C_restore + λT_user)
  kv_codec.py        # Binary CKV1 serialization, FP16/BF16/INT8/INT4, Zstd, SHA-256
  server.py          # FastAPI inference server (Retain, Recompute, CarryKV)
  bench_ollama.py    # Ollama GGUF baseline (SmolLM2-135M-Instruct-GGUF)
  bench_carrykv.py   # End-to-end client-server CarryKV benchmark & corruption test
  eval_quality.py    # Perplexity, KL-divergence, top-1 agreement, cosine similarity
  phase2_blocks.py   # Content-addressed CKB2 block store & 3 synchronization variants
  phase2_analysis.py # 1,536-run lifecycle & economic simulator
  phase3_security.py # CKS3/CKB2-SEC HMAC-SHA256 & ModelFingerprint security audit
  plot_results.py    # Analytical & single-turn figures (fig1–fig4)
  phase2_plots.py    # Lifecycle transfer & cost figures (fig5–fig6)
  phase3_plots.py    # Crash recovery, migration, concurrency & network figures (fig7–fig8)
  t4_benchmark_suite.py # Self-contained 16 GB GPU 128–32K crossover reproduction script
Dockerfile           # Reproducible CUDA 12.4 + PyTorch container environment
results/             # Preserved raw JSON and CSV outputs from GTX 860M and Tesla T4
figures/             # Generated PNG & vector PDF analysis charts (fig1–fig8)
REPORT.md            # Unified research report
PAPER_CARRYKV.md     # Concise technical paper (Markdown)
paper/main.tex       # LaTeX manuscript (ScholarXIV / arXiv / Overleaf ready)
paper/references.bib # BibTeX bibliography
LICENSE              # MIT License
requirements.txt
```
