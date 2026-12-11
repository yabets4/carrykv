"""KV Cache Serialization, Quantization (FP16/BF16/INT8/INT4), Compression (Zstd),
and Integrity Verification for Project CarryKV.
"""

import hashlib
import json
import struct
import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch
import zstandard as zstd
from transformers.cache_utils import DynamicCache

MAGIC = b"CKV1"


@dataclass
class EncodeStats:
    raw_fp16_bytes: int
    wire_bytes: int
    serialize_ms: float
    compress_ms: float
    sha256: str


@dataclass
class DecodeStats:
    decompress_ms: float
    deserialize_ms: float
    h2d_ms: float
    verified: bool


def _pack_int4(q: torch.Tensor) -> torch.Tensor:
    """Pack int8 tensor with values in [-8, 7] into uint8 (2 values per byte) along last dim."""
    u = (q + 8).to(torch.uint8)
    even = u[..., 0::2]
    odd = u[..., 1::2]
    return (even << 4) | odd


def _unpack_int4(packed: torch.Tensor) -> torch.Tensor:
    """Unpack uint8 tensor into int8 values in [-8, 7] along last dim."""
    even = ((packed >> 4) & 0x0F).to(torch.int8) - 8
    odd = (packed & 0x0F).to(torch.int8) - 8
    out = torch.empty((*packed.shape[:-1], packed.shape[-1] * 2), dtype=torch.int8, device=packed.device)
    out[..., 0::2] = even
    out[..., 1::2] = odd
    return out


def quantize_tensor(t: torch.Tensor, precision: str, group_size: int = 64) -> Tuple[bytes, bytes]:
    """Quantize a (num_kv_heads, seq_len, head_dim) tensor.
    Returns (data_bytes, scale_bytes).
    """
    if precision == "FP16":
        arr = t.detach().to(torch.float16).cpu().contiguous().numpy()
        return arr.tobytes(), b""
    if precision == "BF16":
        # Store bfloat16 as uint16 bit-pattern for portable numpy serialization
        arr = t.detach().to(torch.bfloat16).cpu().contiguous().view(torch.uint16).numpy()
        return arr.tobytes(), b""

    # Per-group quantization along last dim
    t_fp = t.detach().to(torch.float32)
    orig_shape = t_fp.shape
    flat = t_fp.reshape(-1, group_size)
    max_abs = flat.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)

    if precision == "INT8":
        scales = (max_abs / 127.0).to(torch.float16)
        q = torch.round(flat / scales.to(torch.float32)).clamp(-127, 127).to(torch.int8)
        return q.reshape(orig_shape).cpu().contiguous().numpy().tobytes(), scales.cpu().contiguous().numpy().tobytes()

    if precision == "INT4":
        scales = (max_abs / 7.0).to(torch.float16)
        q = torch.round(flat / scales.to(torch.float32)).clamp(-8, 7).to(torch.int8)
        packed = _pack_int4(q.reshape(orig_shape))
        return packed.cpu().contiguous().numpy().tobytes(), scales.cpu().contiguous().numpy().tobytes()

    raise ValueError(f"Unsupported precision: {precision}")


def dequantize_tensor(
    data_bytes: bytes,
    scale_bytes: bytes,
    shape: Tuple[int, ...],
    precision: str,
    target_dtype: torch.dtype,
    device: str,
    group_size: int = 64,
) -> Tuple[torch.Tensor, float]:
    """Dequantize bytes back to tensor on `device`. Returns (tensor, h2d_ms)."""
    if precision == "FP16":
        arr = np.frombuffer(data_bytes, dtype=np.float16).reshape(shape).copy()
        cpu_t = torch.from_numpy(arr).to(target_dtype)
        t0 = time.perf_counter()
        dev_t = cpu_t.to(device, non_blocking=False)
        h2d_ms = (time.perf_counter() - t0) * 1000.0
        return dev_t, h2d_ms

    if precision == "BF16":
        arr = np.frombuffer(data_bytes, dtype=np.uint16).reshape(shape).copy()
        cpu_t = torch.from_numpy(arr).view(torch.bfloat16).to(target_dtype)
        t0 = time.perf_counter()
        dev_t = cpu_t.to(device, non_blocking=False)
        h2d_ms = (time.perf_counter() - t0) * 1000.0
        return dev_t, h2d_ms

    num_elements = int(np.prod(shape))
    num_groups = num_elements // group_size
    scales_np = np.frombuffer(scale_bytes, dtype=np.float16).reshape(num_groups, 1).copy()

    if precision == "INT8":
        q_np = np.frombuffer(data_bytes, dtype=np.int8).reshape(shape).copy()
        t0 = time.perf_counter()
        q_dev = torch.from_numpy(q_np).to(device)
        s_dev = torch.from_numpy(scales_np).to(device=device, dtype=target_dtype)
        h2d_ms = (time.perf_counter() - t0) * 1000.0
        t_out = (q_dev.reshape(num_groups, group_size).to(target_dtype) * s_dev).reshape(shape)
        return t_out, h2d_ms

    if precision == "INT4":
        packed_shape = (*shape[:-1], shape[-1] // 2)
        p_np = np.frombuffer(data_bytes, dtype=np.uint8).reshape(packed_shape).copy()
        t0 = time.perf_counter()
        p_dev = torch.from_numpy(p_np).to(device)
        s_dev = torch.from_numpy(scales_np).to(device=device, dtype=target_dtype)
        h2d_ms = (time.perf_counter() - t0) * 1000.0
        q_dev = _unpack_int4(p_dev)
        t_out = (q_dev.reshape(num_groups, group_size).to(target_dtype) * s_dev).reshape(shape)
        return t_out, h2d_ms

    raise ValueError(f"Unsupported precision: {precision}")


def encode_kv_cache(
    past_key_values: DynamicCache,
    model_id: str,
    precision: str = "FP16",
    use_zstd: bool = False,
    zstd_level: int = 3,
    group_size: int = 64,
) -> Tuple[bytes, EncodeStats]:
    """Serialize, quantize, and optionally compress a DynamicCache into wire bytes."""
    t0 = time.perf_counter()
    num_layers = len(past_key_values)
    # transformers >=4.57 DynamicCache stores .layers[i].keys / .values or key_cache / value_cache
    if hasattr(past_key_values, "key_cache"):
        keys_list = past_key_values.key_cache
        vals_list = past_key_values.value_cache
    else:
        keys_list = [layer.keys for layer in past_key_values.layers]
        vals_list = [layer.values for layer in past_key_values.layers]

    sample_k = keys_list[0]
    # shape: (batch=1, num_kv_heads, seq_len, head_dim)
    _, num_kv_heads, seq_len, head_dim = sample_k.shape
    raw_fp16_bytes = 2 * num_layers * num_kv_heads * seq_len * head_dim * 2

    chunks: List[bytes] = []
    data_lens: List[int] = []
    scale_lens: List[int] = []

    for l_idx in range(num_layers):
        for tensor in (keys_list[l_idx][0], vals_list[l_idx][0]):
            d_bytes, s_bytes = quantize_tensor(tensor, precision, group_size=group_size)
            chunks.append(d_bytes)
            chunks.append(s_bytes)
            data_lens.append(len(d_bytes))
            scale_lens.append(len(s_bytes))

    raw_payload = b"".join(chunks)
    t_ser = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    if use_zstd:
        cctx = zstd.ZstdCompressor(level=zstd_level)
        wire_payload = cctx.compress(raw_payload)
        comp_mode = "zstd"
    else:
        wire_payload = raw_payload
        comp_mode = "none"
    t_comp = (time.perf_counter() - t1) * 1000.0

    sha256 = hashlib.sha256(wire_payload).hexdigest()
    header = {
        "model_id": model_id,
        "num_layers": num_layers,
        "num_kv_heads": num_kv_heads,
        "seq_len": seq_len,
        "head_dim": head_dim,
        "precision": precision,
        "compression": comp_mode,
        "group_size": group_size,
        "data_lens": data_lens,
        "scale_lens": scale_lens,
        "sha256": sha256,
    }
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    blob = MAGIC + struct.pack("<I", len(header_bytes)) + header_bytes + wire_payload
    return blob, EncodeStats(
        raw_fp16_bytes=raw_fp16_bytes,
        wire_bytes=len(blob),
        serialize_ms=t_ser,
        compress_ms=t_comp,
        sha256=sha256,
    )


def decode_kv_cache(
    blob: bytes,
    expected_model_id: str,
    expected_layers: int,
    expected_kv_heads: int,
    expected_head_dim: int,
    target_dtype: torch.dtype,
    device: str,
) -> Tuple[DynamicCache, Dict[str, object], DecodeStats]:
    """Verify compatibility & integrity, decompress, dequantize, and restore DynamicCache."""
    if len(blob) < 8 or blob[:4] != MAGIC:
        raise ValueError("Invalid CarryKV magic header")

    header_len = struct.unpack("<I", blob[4:8])[0]
    header_bytes = blob[8 : 8 + header_len]
    wire_payload = blob[8 + header_len :]
    header = json.loads(header_bytes.decode("utf-8"))

    # Compatibility checks
    if header["model_id"] != expected_model_id:
        raise ValueError(f"Model mismatch: {header['model_id']} != {expected_model_id}")
    if (
        header["num_layers"] != expected_layers
        or header["num_kv_heads"] != expected_kv_heads
        or header["head_dim"] != expected_head_dim
    ):
        raise ValueError("Architecture dimension mismatch")

    # Integrity check
    actual_sha = hashlib.sha256(wire_payload).hexdigest()
    if actual_sha != header["sha256"]:
        raise ValueError(f"Checksum mismatch: {actual_sha} != {header['sha256']}")

    t0 = time.perf_counter()
    if header["compression"] == "zstd":
        dctx = zstd.ZstdDecompressor()
        raw_payload = dctx.decompress(wire_payload)
    else:
        raw_payload = wire_payload
    t_decomp = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    cache = DynamicCache()
    shape = (header["num_kv_heads"], header["seq_len"], header["head_dim"])
    precision = header["precision"]
    group_size = header["group_size"]
    data_lens = header["data_lens"]
    scale_lens = header["scale_lens"]

    offset = 0
    total_h2d_ms = 0.0
    for l_idx in range(header["num_layers"]):
        idx_k = 2 * l_idx
        dk_len, sk_len = data_lens[idx_k], scale_lens[idx_k]
        dk_bytes = raw_payload[offset : offset + dk_len]
        offset += dk_len
        sk_bytes = raw_payload[offset : offset + sk_len]
        offset += sk_len

        idx_v = 2 * l_idx + 1
        dv_len, sv_len = data_lens[idx_v], scale_lens[idx_v]
        dv_bytes = raw_payload[offset : offset + dv_len]
        offset += dv_len
        sv_bytes = raw_payload[offset : offset + sv_len]
        offset += sv_len

        k_t, h2d_k = dequantize_tensor(dk_bytes, sk_bytes, shape, precision, target_dtype, device, group_size)
        v_t, h2d_v = dequantize_tensor(dv_bytes, sv_bytes, shape, precision, target_dtype, device, group_size)
        total_h2d_ms += h2d_k + h2d_v
        cache.update(k_t.unsqueeze(0), v_t.unsqueeze(0), l_idx)

    t_deser = (time.perf_counter() - t1) * 1000.0
    return cache, header, DecodeStats(
        decompress_ms=t_decomp,
        deserialize_ms=t_deser,
        h2d_ms=total_h2d_ms,
        verified=True,
    )
