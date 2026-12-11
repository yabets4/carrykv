"""KV Cache Size Calculator and Crossover Theoretical Estimator for Project CarryKV."""

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class ModelArch:
    name: str
    num_layers: int
    num_kv_heads: int
    head_dim: int
    # Approximate prefill throughput on a modern datacenter GPU (e.g. H100/A100) in tokens/s
    # and on local GTX 860M (measured empirically in benchmarks).
    h100_prefill_tps: float
    a100_prefill_tps: float
    notes: str = ""

    @property
    def bytes_per_token_fp16(self) -> int:
        """2 (K and V) * layers * kv_heads * head_dim * 2 bytes."""
        return 2 * self.num_layers * self.num_kv_heads * self.head_dim * 2


MODELS: Dict[str, ModelArch] = {
    "smollm2-135m": ModelArch(
        name="HuggingFaceTB/SmolLM2-135M-Instruct",
        num_layers=30,
        num_kv_heads=3,
        head_dim=64,
        h100_prefill_tps=180_000.0,
        a100_prefill_tps=95_000.0,
        notes="Tiny GQA model (L=30, H_kv=3, d_h=64) -> 22.5 KiB/tok FP16",
    ),
    "qwen2.5-1.5b": ModelArch(
        name="Qwen/Qwen2.5-1.5B-Instruct",
        num_layers=28,
        num_kv_heads=2,
        head_dim=128,
        h100_prefill_tps=90_000.0,
        a100_prefill_tps=45_000.0,
        notes="Small GQA model (L=28, H_kv=2, d_h=128) -> 28.0 KiB/tok FP16",
    ),
    "llama3.1-8b": ModelArch(
        name="meta-llama/Llama-3.1-8B-Instruct",
        num_layers=32,
        num_kv_heads=8,
        head_dim=128,
        h100_prefill_tps=35_000.0,
        a100_prefill_tps=16_000.0,
        notes="Standard 8B GQA (L=32, H_kv=8, d_h=128) -> 128.0 KiB/tok FP16",
    ),
    "llama3.1-70b": ModelArch(
        name="meta-llama/Llama-3.1-70B-Instruct",
        num_layers=80,
        num_kv_heads=8,
        head_dim=128,
        h100_prefill_tps=6_500.0,
        a100_prefill_tps=2_800.0,
        notes="Large 70B GQA (L=80, H_kv=8, d_h=128) -> 320.0 KiB/tok FP16",
    ),
}

PRECISION_BYTES_PER_ELEM: Dict[str, float] = {
    "FP16": 2.0,
    "BF16": 2.0,
    "INT8": 1.0,
    "INT4": 0.5,
}


def kv_cache_bytes(
    model: ModelArch,
    context_tokens: int,
    precision: str = "FP16",
    compression_ratio: float = 1.0,
    quant_group_size: int = 64,
) -> float:
    """Compute KV cache byte size for a given model, context length, precision, and compression ratio.

    For INT8 and INT4, includes per-group (scale + zero_point in FP16 = 4 bytes per group) overhead.
    """
    bpe = PRECISION_BYTES_PER_ELEM[precision]
    num_elements = 2 * model.num_layers * model.num_kv_heads * model.head_dim * context_tokens
    raw_bytes = num_elements * bpe
    if precision in ("INT8", "INT4") and quant_group_size > 0:
        # 2 bytes scale + 2 bytes zero/min per group (FP16)
        meta_bytes = (num_elements / quant_group_size) * 4.0
        raw_bytes += meta_bytes
    return raw_bytes / compression_ratio


def transfer_time_seconds(size_bytes: float, bandwidth_mbps: float, protocol_overhead: float = 1.08) -> float:
    """Network transfer time in seconds for a payload at a given link bandwidth in Mbps."""
    if bandwidth_mbps <= 0:
        return float("inf")
    bits = size_bytes * 8.0 * protocol_overhead
    return bits / (bandwidth_mbps * 1_000_000.0)


def required_bandwidth_mbps_for_crossover(
    model: ModelArch,
    context_tokens: int,
    prefill_tps: float,
    precision: str = "FP16",
    compression_ratio: float = 1.0,
    restoration_overhead_s: float = 0.0,
    protocol_overhead: float = 1.08,
) -> float:
    """Minimum network bandwidth (Mbps) required so that transfer + restoration <= prefill recomputation."""
    prefill_time_s = context_tokens / prefill_tps
    available_net_s = prefill_time_s - restoration_overhead_s
    if available_net_s <= 0:
        return float("inf")
    size_bytes = kv_cache_bytes(model, context_tokens, precision, compression_ratio)
    return (size_bytes * 8.0 * protocol_overhead) / (available_net_s * 1_000_000.0)


def format_bytes(num_bytes: float) -> str:
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if num_bytes < 1024.0:
            return f"{num_bytes:.2f} {unit}"
        num_bytes /= 1024.0
    return f"{num_bytes:.2f} PiB"


def generate_summary_table() -> List[Dict[str, object]]:
    rows = []
    for key, m in MODELS.items():
        for ctx in [128, 512, 1024, 2048, 4096, 8192, 16384, 32768]:
            fp16_b = kv_cache_bytes(m, ctx, "FP16", 1.0)
            int8_b = kv_cache_bytes(m, ctx, "INT8", 1.0)
            int4_b = kv_cache_bytes(m, ctx, "INT4", 1.0)
            kvtc_20x_b = kv_cache_bytes(m, ctx, "FP16", 20.0)
            bw_h100_fp16 = required_bandwidth_mbps_for_crossover(m, ctx, m.h100_prefill_tps, "FP16", 1.0)
            bw_h100_int4 = required_bandwidth_mbps_for_crossover(m, ctx, m.h100_prefill_tps, "INT4", 1.0)
            bw_h100_kvtc = required_bandwidth_mbps_for_crossover(m, ctx, m.h100_prefill_tps, "FP16", 20.0)
            rows.append({
                "model": key,
                "context_tokens": ctx,
                "fp16_mib": fp16_b / (1024**2),
                "int8_mib": int8_b / (1024**2),
                "int4_mib": int4_b / (1024**2),
                "kvtc20x_mib": kvtc_20x_b / (1024**2),
                "h100_prefill_ms": (ctx / m.h100_prefill_tps) * 1000.0,
                "req_bw_h100_fp16_mbps": bw_h100_fp16,
                "req_bw_h100_int4_mbps": bw_h100_int4,
                "req_bw_h100_kvtc20x_mbps": bw_h100_kvtc,
            })
    return rows


if __name__ == "__main__":
    import pandas as pd
    df = pd.DataFrame(generate_summary_table())
    for model_key in ["smollm2-135m", "llama3.1-8b", "llama3.1-70b"]:
        print(f"\n=== {MODELS[model_key].name} ===")
        sub = df[df["model"] == model_key][
            ["context_tokens", "fp16_mib", "int4_mib", "kvtc20x_mib", "h100_prefill_ms", "req_bw_h100_fp16_mbps", "req_bw_h100_int4_mbps", "req_bw_h100_kvtc20x_mbps"]
        ]
        print(sub.to_string(index=False, float_format=lambda x: f"{x:,.2f}"))
