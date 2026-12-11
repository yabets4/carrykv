"""Generate publication-quality comparison charts for CarryKV Phase 3."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT_DIR / "results"
FIG_DIR = ROOT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 150,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 10,
})


def main():
    df12 = pd.read_csv(RESULTS_DIR / "phase3_exp1_2_recovery.csv")
    df3 = pd.read_csv(RESULTS_DIR / "phase3_exp3_migration.csv")
    df4 = pd.read_csv(RESULTS_DIR / "phase3_exp4_concurrency.csv")
    df5 = pd.read_csv(RESULTS_DIR / "phase3_exp5_network.csv")

    # Fig 7: Worker Crash Recovery (Exp 1/2) & 3-Worker Migration (Exp 3)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    ctxs = [4096, 8192, 16384]
    x = np.arange(len(ctxs))
    w = 0.25

    for i, (arch, label, color) in enumerate([
        ("A_sticky_server", "A: Sticky Server (Recompute)", "#d62728"),
        ("B_shared_server", "B: Shared Server Cache (10Gbps)", "#2ca02c"),
        ("C_carrykv_hybrid", "C: CarryKV Hybrid (100Mbps WAN)", "#1f77b4"),
    ]):
        sub = df12[df12["arch"] == arch].sort_values("ctx_target")
        ax1.bar(x + (i - 1) * w, sub["recovery_p50_ms"], w, yerr=sub["recovery_std_ms"], label=label, color=color, capsize=3)

    ax1.set_yscale("log")
    ax1.set_xticks(x)
    ax1.set_xticklabels(["4K", "8K", "16K"])
    ax1.set_xlabel("Context Length")
    ax1.set_ylabel("Worker Crash Recovery P50 Latency (ms, log)")
    ax1.set_title("A. Worker Crash & Recovery Latency (Tesla T4, TCP)")
    ax1.legend(fontsize=8)

    # Right: Exp 3 Migration Policies
    x3 = np.arange(len(df3))
    ax2.bar(x3 - 0.18, df3["total_bytes_mb"], 0.35, label="Total Transferred (MB)", color="#1f77b4")
    ax2_t = ax2.twinx()
    ax2_t.bar(x3 + 0.18, df3["hit_rate"] * 100.0, 0.35, label="Cache Hit Rate (%)", color="#ff7f0e")
    ax2.set_xticks(x3)
    ax2.set_xticklabels(["Sticky", "Round-Robin", "Random", "Explicit Mig."])
    ax2.set_ylabel("Total Transferred (MB)")
    ax2_t.set_ylabel("Cache Hit Rate (%)")
    ax2_t.set_ylim(0, 115)
    ax2.set_title("B. 3-Worker Migration Policies (8K ctx, 10 Turns)")
    ax2.legend(loc="upper left", fontsize=8)
    ax2_t.legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig7_phase3_recovery_and_migration.png")
    fig.savefig(FIG_DIR / "fig7_phase3_recovery_and_migration.pdf")
    plt.close(fig)

    # Fig 8: Concurrent Sessions (Exp 4) & Interrupted TCP Resume (Exp 5)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    concs = [10, 50, 100]
    for arch, label, color, marker in [
        ("A_sticky_vram", "A: Sticky VRAM (Evicts >83)", "#d62728", "o"),
        ("B_shared_ram", "B: Shared Host RAM (100% Hit)", "#2ca02c", "s"),
        ("C_carrykv_hybrid", "C: CarryKV Hybrid (VRAM Cap + Client)", "#1f77b4", "^"),
    ]:
        sub = df4[df4["arch"] == arch].sort_values("concurrency")
        ax1.plot(sub["concurrency"], sub["p95_ms"], marker=marker, color=color, label=label)

    ax1.set_xticks(concs)
    ax1.set_xlabel("Concurrent 4K-Token Sessions")
    ax1.set_ylabel("P95 Continuation Latency (ms)")
    ax1.set_title("A. Concurrency & Memory Pressure (Tesla T4, 15.6 GB)")
    ax1.legend(fontsize=8)

    # Right: Exp 5 Interrupted TCP transfer vs Normal
    x5 = np.arange(len(df5))
    ax2.bar(x5 - 0.18, df5["normal_p50_ms"], 0.35, label="Normal Paced TCP (Jitter)", color="#1f77b4")
    ax2.bar(x5 + 0.18, df5["interrupted_total_ms"], 0.35, label="50% Drop + Block Resume (0B Wasted)", color="#2ca02c")
    ax2.set_yscale("log")
    ax2.set_xticks(x5)
    ax2.set_xticklabels([f"{int(b)} Mbps" for b in df5["bw_mbps"]])
    ax2.set_xlabel("Network Bandwidth")
    ax2.set_ylabel("Transfer Time (ms, log)")
    ax2.set_title("B. Network Reliability & Interrupted Resume (4K INT8+Zstd)")
    ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig8_phase3_concurrency_and_network.png")
    fig.savefig(FIG_DIR / "fig8_phase3_concurrency_and_network.pdf")
    plt.close(fig)
    print("Generated Phase 3 figures in", FIG_DIR)


if __name__ == "__main__":
    main()
