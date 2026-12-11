"""Generate publication-quality figures for CarryKV Phase 2."""

import json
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
    df = pd.read_csv(RESULTS_DIR / "phase2_lifecycle_grid.csv")

    # Fig 5: Total transfer volume over 1, 5, 10, 20 turns (32K, INT8+Zstd, 100 Mbps)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    turns_list = [1, 5, 10, 20]

    for label, var, topo, iv, color, marker in [
        ("V1: Full Upload Every Turn", "V1_full_upload", "single_worker", 10.0, "#d62728", "o"),
        ("V2: Incremental Stateless (Upload All, Down Delta)", "V2_incremental_stateless", "single_worker", 10.0, "#ff7f0e", "s"),
        ("V3: Hybrid (3-Worker RR, 10s Hot)", "V3_hybrid", "multi_worker_rr3", 10.0, "#1f77b4", "^"),
        ("V3: Hybrid (1-Worker, 10s Hot)", "V3_hybrid", "single_worker", 10.0, "#2ca02c", "D"),
    ]:
        sub = df[
            (df["ctx_target"] == 32768)
            & (df["precision"] == "INT8")
            & (df["bw_mbps"] == 100)
            & (df["variant"] == var)
            & (df["topology"] == topo)
            & (df["return_interval_s"] == iv)
        ].sort_values("turns")
        ax1.plot(sub["turns"], sub["total_transfer_mb"], marker=marker, color=color, label=label)

    ax1.set_yscale("log")
    ax1.set_xticks(turns_list)
    ax1.set_xlabel("Continuation Turns")
    ax1.set_ylabel("Total Conversation Transfer (MB, log)")
    ax1.set_title("A. Total Transfer Volume (32K Context, INT8+Zstd)")
    ax1.legend(fontsize=8)

    # Right panel: Upload vs Download breakdown at 20 turns, 32K
    cats = ["V1 Full", "V2 Stateless", "V3 Cold (1h)", "V3 3-Worker", "V3 1-Worker"]
    filters = [
        ("V1_full_upload", "single_worker", 10.0),
        ("V2_incremental_stateless", "single_worker", 10.0),
        ("V3_hybrid", "single_worker", 3600.0),
        ("V3_hybrid", "multi_worker_rr3", 10.0),
        ("V3_hybrid", "single_worker", 10.0),
    ]
    ups, downs = [], []
    for var, topo, iv in filters:
        r = df[
            (df["ctx_target"] == 32768)
            & (df["precision"] == "INT8")
            & (df["bw_mbps"] == 100)
            & (df["turns"] == 20)
            & (df["variant"] == var)
            & (df["topology"] == topo)
            & (df["return_interval_s"] == iv)
        ].iloc[0]
        ups.append(r["total_upload_mb"])
        downs.append(r["total_download_mb"])

    x = np.arange(len(cats))
    ax2.bar(x, ups, label="Upload (Client → Server)", color="#1f77b4")
    ax2.bar(x, downs, bottom=ups, label="Download (Server → Client)", color="#ff7f0e")
    ax2.set_xticks(x)
    ax2.set_xticklabels(cats, rotation=15, ha="right")
    ax2.set_ylabel("Total MB Transferred (20 Turns)")
    ax2.set_title("B. Upload vs. Download Breakdown (32K, 20 Turns)")
    ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_phase2_transfer_volume.png")
    fig.savefig(FIG_DIR / "fig5_phase2_transfer_volume.pdf")
    plt.close(fig)

    # Fig 6: P50 Latency vs Bandwidth & Cost Breakdown (32K, 20 turns, INT8+Zstd)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    bws = [50, 100, 200, 500]
    for label, var, topo, iv, color in [
        ("V1: Full Upload", "V1_full_upload", "single_worker", 10.0, "#d62728"),
        ("V2: Incremental Stateless", "V2_incremental_stateless", "single_worker", 10.0, "#ff7f0e"),
        ("V3: Hybrid 3-Worker (10s)", "V3_hybrid", "multi_worker_rr3", 10.0, "#1f77b4"),
        ("V3: Hybrid 1-Worker (10s)", "V3_hybrid", "single_worker", 10.0, "#2ca02c"),
    ]:
        sub = df[
            (df["ctx_target"] == 32768)
            & (df["precision"] == "INT8")
            & (df["turns"] == 20)
            & (df["variant"] == var)
            & (df["topology"] == topo)
            & (df["return_interval_s"] == iv)
        ].sort_values("bw_mbps")
        ax1.plot(sub["bw_mbps"], sub["p50_turn_ms"], marker="o", color=color, label=label)

    # Reference line: 32K T4 recomputation (~12.67s)
    ax1.axhline(12672.6, color="black", linestyle="--", linewidth=1.4, label="Baseline: Full Recompute on T4 (12.7s)")
    ax1.set_yscale("log")
    ax1.set_xticks(bws)
    ax1.set_xlabel("Client Uplink Bandwidth (Mbps)")
    ax1.set_ylabel("P50 Continuation Latency (ms, log)")
    ax1.set_title("A. P50 Turn Latency vs. Bandwidth (32K, 20 Turns)")
    ax1.legend(fontsize=8)

    # Right: Cost per complete 20-turn conversation (100 Mbps, 32K, INT8)
    c_comp, c_net, c_stor = [], [], []
    for var, topo, iv in filters:
        r = df[
            (df["ctx_target"] == 32768)
            & (df["precision"] == "INT8")
            & (df["bw_mbps"] == 100)
            & (df["turns"] == 20)
            & (df["variant"] == var)
            & (df["topology"] == topo)
            & (df["return_interval_s"] == iv)
        ].iloc[0]
        c_comp.append(r["cost_compute_usd"])
        c_net.append(r["cost_network_usd"])
        c_stor.append(r["cost_storage_usd"])

    ax2.bar(x, c_comp, label="Compute + Restore ($)", color="#2ca02c")
    ax2.bar(x, c_net, bottom=c_comp, label="Network Egress ($0.09/GB)", color="#d62728")
    ax2.bar(x, c_stor, bottom=np.array(c_comp) + np.array(c_net), label="Server VRAM Retention ($)", color="#9467bd")
    ax2.set_xticks(x)
    ax2.set_xticklabels(cats, rotation=15, ha="right")
    ax2.set_ylabel("Total Cost per 20-Turn Conversation ($ USD)")
    ax2.set_title("B. Complete Conversation Cost (32K, 20 Turns, 100 Mbps)")
    ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig6_phase2_latency_and_cost.png")
    fig.savefig(FIG_DIR / "fig6_phase2_latency_and_cost.pdf")
    plt.close(fig)
    print("Generated Phase 2 figures in", FIG_DIR)


if __name__ == "__main__":
    main()
