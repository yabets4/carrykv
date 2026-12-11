"""Generate publication-quality figures for Project CarryKV."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from carrykv.calculator import (
    MODELS,
    kv_cache_bytes,
    required_bandwidth_mbps_for_crossover,
    transfer_time_seconds,
)
from carrykv.cost_model import H100_CLOUD, InfraPricing, evaluate_approach

ROOT_DIR = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT_DIR / "figures"
RESULTS_DIR = ROOT_DIR / "results"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 150,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 10,
})


def plot_fig1_theoretical():
    contexts = [128, 512, 1024, 2048, 4096, 8192, 16384, 32768]
    m8b = MODELS["llama3.1-8b"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # Left: KV cache size vs context length
    for label, prec, comp, ls in [
        ("Llama-3.1-8B FP16/BF16", "FP16", 1.0, "-"),
        ("Llama-3.1-8B INT8", "INT8", 1.0, "--"),
        ("Llama-3.1-8B INT4 (grp64)", "INT4", 1.0, "-."),
        ("Llama-3.1-8B KVTC (20x)", "FP16", 20.0, ":"),
        ("SmolLM2-135M FP16", "FP16", 1.0, "-"),
    ]:
        model = MODELS["smollm2-135m"] if "SmolLM2" in label else m8b
        sizes_mib = [kv_cache_bytes(model, c, prec, comp) / (1024**2) for c in contexts]
        ax1.plot(contexts, sizes_mib, marker="o", markersize=4, linestyle=ls, label=label)

    ax1.set_xscale("log", base=2)
    ax1.set_yscale("log")
    ax1.set_xticks(contexts)
    ax1.set_xticklabels([str(c) if c < 1024 else f"{c//1024}K" for c in contexts])
    ax1.set_xlabel("Context Length (tokens)")
    ax1.set_ylabel("KV Cache Size (MiB, log scale)")
    ax1.set_title("A. KV Cache Footprint Scaling")
    ax1.legend(fontsize=8, loc="upper left")

    # Right: Required bandwidth for H100 prefill parity
    model_keys = ["smollm2-135m", "qwen2.5-1.5b", "llama3.1-8b", "llama3.1-70b"]
    x = np.arange(len(model_keys))
    width = 0.25

    bw_fp16 = [required_bandwidth_mbps_for_crossover(MODELS[k], 8192, MODELS[k].h100_prefill_tps, "FP16", 1.0) for k in model_keys]
    bw_int4 = [required_bandwidth_mbps_for_crossover(MODELS[k], 8192, MODELS[k].h100_prefill_tps, "INT4", 1.0) for k in model_keys]
    bw_kvtc = [required_bandwidth_mbps_for_crossover(MODELS[k], 8192, MODELS[k].h100_prefill_tps, "FP16", 20.0) for k in model_keys]

    ax2.bar(x - width, bw_fp16, width, label="FP16 (1x)", color="#d62728")
    ax2.bar(x, bw_int4, width, label="INT4 (3.56x)", color="#ff7f0e")
    ax2.bar(x + width, bw_kvtc, width, label="KVTC (20x)", color="#2ca02c")
    ax2.axhline(1000, color="navy", linestyle="--", linewidth=1.2, label="1 Gbps Fiber")
    ax2.axhline(100, color="teal", linestyle=":", linewidth=1.2, label="100 Mbps Broadband")

    ax2.set_yscale("log")
    ax2.set_xticks(x)
    ax2.set_xticklabels(["SmolLM2\n135M", "Qwen2.5\n1.5B", "Llama-3.1\n8B", "Llama-3.1\n70B"])
    ax2.set_ylabel("Required Uplink Bandwidth (Mbps, log)")
    ax2.set_title("B. Bandwidth Needed to Beat H100 Recomputation (8K ctx)")
    ax2.legend(fontsize=8, loc="upper right")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_kv_size_and_bandwidth_crossover.png")
    fig.savefig(FIG_DIR / "fig1_kv_size_and_bandwidth_crossover.pdf")
    plt.close(fig)


def plot_fig2_empirical():
    t4_path = RESULTS_DIR / "t4_benchmark.json"
    bench_path = t4_path if t4_path.exists() else (RESULTS_DIR / "carrykv_benchmark.json")
    if not bench_path.exists():
        print("Skipping fig2: no benchmark json found")
        return
    raw = json.loads(bench_path.read_text(encoding="utf-8"))
    df = pd.DataFrame(raw if isinstance(raw, list) else raw["rows"])
    ttft_col = "ttft_p50_ms" if "ttft_p50_ms" in df.columns else "ttft_compute_p50_ms"
    ctx_col = "ctx_target" if "ctx_target" in df.columns else "context_target"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # Left: Measured compute/restore TTFT (0ms WAN, local SSD) on Tesla T4
    for app, label, color in [
        ("B_recompute", "B: Recompute Prefix (T4)", "#d62728"),
        ("A_server_retain", "A: Server Retain (VRAM)", "#2ca02c"),
        ("C_FP16", "C: CarryKV FP16 (Local+Restore)", "#1f77b4"),
        ("D_INT8_zstd", "D: CarryKV INT8+Zstd (Local+Restore)", "#ff7f0e"),
        ("D_INT4_zstd", "D: CarryKV INT4+Zstd (Local+Restore)", "#9467bd"),
    ]:
        sub = df[df["approach"] == app].sort_values("actual_tokens")
        if not sub.empty:
            ax1.plot(sub["actual_tokens"], sub[ttft_col], marker="o", markersize=4, label=label, color=color)

    ax1.set_xscale("log", base=2)
    ax1.set_yscale("log")
    ax1.set_xlabel("Context Length (tokens, log2)")
    ax1.set_ylabel("Measured Local TTFT p50 (ms, log)")
    ax1.set_title("A. Measured Local TTFT (Qwen2.5-1.5B on Tesla T4)")
    ax1.legend(fontsize=8)

    # Right: Measured compute/restore + Simulated WAN Bandwidths for largest measured context (32K on T4)
    max_ctx = int(df[ctx_col].max())
    bws = [5, 10, 25, 50, 100, 500, 1000]
    row_b = df[(df[ctx_col] == max_ctx) & (df["approach"] == "B_recompute")].iloc[0]
    row_c = df[(df[ctx_col] == max_ctx) & (df["approach"] == "C_FP16")].iloc[0]
    row_d8 = df[(df[ctx_col] == max_ctx) & (df["approach"] == "D_INT8_zstd")].iloc[0]
    row_d4 = df[(df[ctx_col] == max_ctx) & (df["approach"] == "D_INT4_zstd")].iloc[0]

    recomp_ms = [row_b[ttft_col] + 40.0 for _ in bws]
    c_ms = [row_c[ttft_col] + 40.0 + transfer_time_seconds(row_c["wire_bytes"], bw) * 1000.0 for bw in bws]
    d8_ms = [row_d8[ttft_col] + 40.0 + transfer_time_seconds(row_d8["wire_bytes"], bw) * 1000.0 for bw in bws]
    d4_ms = [row_d4[ttft_col] + 40.0 + transfer_time_seconds(row_d4["wire_bytes"], bw) * 1000.0 for bw in bws]

    ax2.plot(bws, recomp_ms, linestyle="--", color="#d62728", linewidth=2, label="B: Recompute on Tesla T4 (17.6s)")
    ax2.plot(bws, c_ms, marker="o", color="#1f77b4", label="C: CarryKV FP16 (930 MB) + WAN")
    ax2.plot(bws, d8_ms, marker="^", color="#ff7f0e", label="D: CarryKV INT8+Zstd (280 MB) + WAN")
    ax2.plot(bws, d4_ms, marker="s", color="#9467bd", label="D: CarryKV INT4+Zstd (58 MB) + WAN")
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xticks(bws)
    ax2.set_xticklabels([str(b) for b in bws])
    ax2.set_xlabel("Client Uplink Bandwidth (Mbps)")
    ax2.set_ylabel("End-to-End Continuation TTFT (ms, log)")
    ax2.set_title(f"B. WAN Crossover at {int(row_b['actual_tokens']):,} Tokens (Tesla T4)")
    ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_empirical_latency_crossover.png")
    fig.savefig(FIG_DIR / "fig2_empirical_latency_crossover.pdf")
    plt.close(fig)


def plot_fig3_cost_model():
    m8b = MODELS["llama3.1-8b"]
    intervals = [10, 60, 300, 1800, 3600, 86400]
    iv_labels = ["10s", "1m", "5m", "30m", "1h", "24h"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # Left: Infra cost per 1k continuations vs return interval (8K ctx, 100 Mbps)
    zero_egress = InfraPricing(
        name="Zero-Egress Cloud",
        gpu_hourly_usd=2.50,
        gpu_vram_gb=80.0,
        egress_usd_per_gb=0.00,
        ingress_usd_per_gb=0.00,
        client_storage_usd_per_gb_month=0.02,
        pcie_h2d_gbps=25.0,
        nvme_gbps=7.0,
    )
    series = {
        "A: Server Retain (H100 VRAM)": [evaluate_approach("A_server_retain", m8b, 8192, 100, iv, H100_CLOUD).cost_per_1000_usd for iv in intervals],
        "B: Server Recompute (H100)": [evaluate_approach("B_server_recompute", m8b, 8192, 100, iv, H100_CLOUD).cost_per_1000_usd for iv in intervals],
        "C: Client FP16 ($0.09/GB egress)": [evaluate_approach("C_client_uncompressed", m8b, 8192, 100, iv, H100_CLOUD).cost_per_1000_usd for iv in intervals],
        "D: Client KVTC-20x ($0.09/GB egress)": [evaluate_approach("D_client_compressed", m8b, 8192, 100, iv, H100_CLOUD, "FP16", 20.0).cost_per_1000_usd for iv in intervals],
        "D: Client KVTC-20x ($0 egress)": [evaluate_approach("D_client_compressed", m8b, 8192, 100, iv, zero_egress, "FP16", 20.0).cost_per_1000_usd for iv in intervals],
    }
    x = np.arange(len(intervals))
    for label, vals in series.items():
        ax1.plot(x, vals, marker="o", label=label)
    ax1.set_yscale("log")
    ax1.set_xticks(x)
    ax1.set_xticklabels(iv_labels)
    ax1.set_xlabel("Return Interval")
    ax1.set_ylabel("Infra Cost per 1,000 Continuations ($ USD, log)")
    ax1.set_title("A. Infrastructure Economics (Llama-3.1-8B, 8K ctx, H100)")
    ax1.legend(fontsize=7.5)

    # Right: User-centric C_total with lambda = $0.01/sec ($36/hr) across bandwidths
    bws = [5, 10, 25, 50, 100, 500, 1000]
    lam = 0.01  # $0.01/sec = $36/hr user attention valuation
    for label, app, prec, comp in [
        ("B: Server Recompute", "B_server_recompute", "FP16", 1.0),
        ("C: Client FP16", "C_client_uncompressed", "FP16", 1.0),
        ("D: Client INT4", "D_client_compressed", "INT4", 1.15),
        ("D: Client KVTC-20x", "D_client_compressed", "FP16", 20.0),
    ]:
        vals = [evaluate_approach(app, m8b, 8192, bw, 300, H100_CLOUD, prec, comp, lam).cost_per_1000_usd for bw in bws]
        ax2.plot(bws, vals, marker="o", label=label)

    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xticks(bws)
    ax2.set_xticklabels([str(b) for b in bws])
    ax2.set_xlabel("Client Uplink Bandwidth (Mbps)")
    ax2.set_ylabel("Total Cost per 1K Continuations incl. λT_user ($)")
    ax2.set_title("B. User-Centric Cost C_total (λ=$0.01/s, 8K ctx, 5m)")
    ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_cost_model_crossover.png")
    fig.savefig(FIG_DIR / "fig3_cost_model_crossover.pdf")
    plt.close(fig)


def plot_fig4_quality():
    t4_q = RESULTS_DIR / "t4_quality.json"
    q_path = t4_q if t4_q.exists() else (RESULTS_DIR / "quality_eval.json")
    if not q_path.exists():
        print("Skipping fig4: quality json not found")
        return
    df = pd.DataFrame(json.loads(q_path.read_text(encoding="utf-8")))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    x = np.arange(len(df))
    ax1.bar(x, df["compression_ratio"], color=["#1f77b4", "#17becf", "#ff7f0e", "#9467bd"])
    ax1.set_xticks(x)
    ax1.set_xticklabels(df["precision"])
    ax1.set_ylabel("Compression Ratio (vs Raw FP16)")
    ax1.set_title("A. Measured Compression Ratio (Qwen2.5-1.5B + Zstd)")
    for i, v in enumerate(df["compression_ratio"]):
        ax1.text(i, v + 0.15, f"{v:.2f}x", ha="center", fontsize=9)

    ax2.bar(x - 0.18, df["top1_agreement"] * 100.0, width=0.35, label="Top-1 Token Agreement (%)", color="#2ca02c")
    ax2_twin = ax2.twinx()
    ax2_twin.bar(x + 0.18, df["ppl_delta_pct"], width=0.35, label="Perplexity Delta (%)", color="#d62728")
    ax2.set_xticks(x)
    ax2.set_xticklabels(df["precision"])
    ax2.set_ylabel("Top-1 Token Agreement (%)")
    ax2.set_ylim(0, 118)
    ax2_twin.set_ylabel("Perplexity Delta (%)")
    ax2.set_title("B. Generation Fidelity vs FP16 Baseline (2,035 tok)")
    ax2.legend(loc="upper left", fontsize=8)
    ax2_twin.legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_compression_and_quality.png")
    fig.savefig(FIG_DIR / "fig4_compression_and_quality.pdf")
    plt.close(fig)


if __name__ == "__main__":
    plot_fig1_theoretical()
    plot_fig2_empirical()
    plot_fig3_cost_model()
    plot_fig4_quality()
    print("Generated figures in", FIG_DIR)
