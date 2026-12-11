"""CarryKV Inference Server (FastAPI + PyTorch + HuggingFace Transformers).

Supports:
- Approach A: Server-side in-memory KV cache retention (/v1/retain/init, /v1/retain/continue)
- Approach B: Stateless full-prefix recomputation (/v1/recompute/continue)
- Approach C/D: Client-owned KV cache export & restore (/v1/carrykv/init, /v1/carrykv/continue)
- Corruption & compatibility rejection with HTTP 422 / fallback signaling
"""

import json
import os
import time
from typing import Dict, Optional

import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

from carrykv.kv_codec import decode_kv_cache, encode_kv_cache

MODEL_ID = os.environ.get("CARRYKV_MODEL_ID", "HuggingFaceTB/SmolLM2-135M-Instruct")
DEVICE = os.environ.get("CARRYKV_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32

app = FastAPI(title="CarryKV Inference Server")

print(f"[CarryKV Server] Loading {MODEL_ID} on {DEVICE} ({DTYPE})...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=DTYPE).to(DEVICE)
model.eval()

NUM_LAYERS = model.config.num_hidden_layers
NUM_KV_HEADS = getattr(model.config, "num_key_value_heads", model.config.num_attention_heads)
HEAD_DIM = getattr(model.config, "head_dim", model.config.hidden_size // model.config.num_attention_heads)

# Approach A: server-side retained sessions (session_id -> (DynamicCache, seq_len))
RETAINED_SESSIONS: Dict[str, tuple] = {}


def _sync():
    if DEVICE == "cuda":
        torch.cuda.synchronize()


def _vram_mb() -> float:
    if DEVICE == "cuda":
        return torch.cuda.memory_allocated() / (1024**2)
    return 0.0


def _clone_cache(cache: DynamicCache) -> DynamicCache:
    new_cache = DynamicCache()
    if hasattr(cache, "key_cache"):
        for i, (k, v) in enumerate(zip(cache.key_cache, cache.value_cache)):
            new_cache.update(k.clone(), v.clone(), i)
    else:
        for i, layer in enumerate(cache.layers):
            new_cache.update(layer.keys.clone(), layer.values.clone(), i)
    return new_cache


def _generate_greedy(input_ids: torch.Tensor, past_kv: Optional[DynamicCache], max_new_tokens: int):
    """Run prefill (on input_ids given past_kv) + greedy decode for max_new_tokens."""
    _sync()
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model(input_ids=input_ids, past_key_values=past_kv, use_cache=True)
    _sync()
    t_prefill = (time.perf_counter() - t0) * 1000.0

    past = out.past_key_values
    next_token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    generated = [next_token.item()]

    t_first = time.perf_counter()
    ttft_compute_ms = (t_first - t0) * 1000.0

    with torch.no_grad():
        for _ in range(max_new_tokens - 1):
            out = model(input_ids=next_token, past_key_values=past, use_cache=True)
            past = out.past_key_values
            next_token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            generated.append(next_token.item())
    _sync()
    t_total = (time.perf_counter() - t0) * 1000.0
    text = tokenizer.decode(generated, skip_special_tokens=True)
    return past, generated, text, t_prefill, ttft_compute_ms, t_total


class TextReq(BaseModel):
    session_id: str = "default"
    prompt: str
    max_new_tokens: int = 8
    precision: str = "FP16"
    use_zstd: bool = False


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_id": MODEL_ID,
        "device": DEVICE,
        "dtype": str(DTYPE),
        "num_layers": NUM_LAYERS,
        "num_kv_heads": NUM_KV_HEADS,
        "head_dim": HEAD_DIM,
        "vram_allocated_mb": round(_vram_mb(), 2),
        "retained_sessions": len(RETAINED_SESSIONS),
    }


@app.post("/v1/retain/init")
def retain_init(req: TextReq):
    ids = tokenizer(req.prompt, return_tensors="pt").input_ids.to(DEVICE)
    past, gen_ids, text, t_prefill, ttft_ms, t_total = _generate_greedy(ids, None, req.max_new_tokens)
    RETAINED_SESSIONS[req.session_id] = (past, ids.shape[1] + len(gen_ids))
    return {
        "session_id": req.session_id,
        "prompt_tokens": int(ids.shape[1]),
        "generated_text": text,
        "prefill_ms": t_prefill,
        "ttft_compute_ms": ttft_ms,
        "total_compute_ms": t_total,
        "vram_allocated_mb": _vram_mb(),
    }


@app.post("/v1/retain/continue")
def retain_continue(req: TextReq):
    if req.session_id not in RETAINED_SESSIONS:
        raise HTTPException(status_code=404, detail="Session evicted or missing")
    past, prev_len = RETAINED_SESSIONS[req.session_id]
    # Clone so repeated benchmark iterations don't mutate the retained prefix
    past_copy = _clone_cache(past)
    ids = tokenizer(req.prompt, return_tensors="pt", add_special_tokens=False).input_ids.to(DEVICE)
    _, gen_ids, text, t_prefill, ttft_ms, t_total = _generate_greedy(ids, past_copy, req.max_new_tokens)
    return {
        "new_tokens": int(ids.shape[1]),
        "prefix_tokens": prev_len,
        "generated_text": text,
        "prefill_ms": t_prefill,
        "ttft_compute_ms": ttft_ms,
        "total_compute_ms": t_total,
        "vram_allocated_mb": _vram_mb(),
    }


@app.post("/v1/retain/clear")
def retain_clear():
    RETAINED_SESSIONS.clear()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    return {"cleared": True, "vram_allocated_mb": _vram_mb()}


@app.post("/v1/recompute/continue")
def recompute_continue(req: TextReq):
    ids = tokenizer(req.prompt, return_tensors="pt").input_ids.to(DEVICE)
    _, gen_ids, text, t_prefill, ttft_ms, t_total = _generate_greedy(ids, None, req.max_new_tokens)
    return {
        "prompt_tokens": int(ids.shape[1]),
        "generated_text": text,
        "prefill_ms": t_prefill,
        "ttft_compute_ms": ttft_ms,
        "total_compute_ms": t_total,
        "vram_allocated_mb": _vram_mb(),
    }


@app.post("/v1/carrykv/init")
def carrykv_init(req: TextReq):
    ids = tokenizer(req.prompt, return_tensors="pt").input_ids.to(DEVICE)
    past, gen_ids, text, t_prefill, ttft_ms, t_total = _generate_greedy(ids, None, req.max_new_tokens)
    blob, enc_stats = encode_kv_cache(
        past,
        model_id=MODEL_ID,
        precision=req.precision,
        use_zstd=req.use_zstd,
    )
    meta = {
        "prompt_tokens": int(ids.shape[1]),
        "generated_tokens": len(gen_ids),
        "generated_text": text,
        "prefill_ms": t_prefill,
        "ttft_compute_ms": ttft_ms,
        "total_compute_ms": t_total,
        "raw_fp16_bytes": enc_stats.raw_fp16_bytes,
        "wire_bytes": enc_stats.wire_bytes,
        "serialize_ms": enc_stats.serialize_ms,
        "compress_ms": enc_stats.compress_ms,
        "sha256": enc_stats.sha256,
        "vram_allocated_mb": _vram_mb(),
    }
    return Response(
        content=blob,
        media_type="application/octet-stream",
        headers={"X-CarryKV-Meta": json.dumps(meta)},
    )


@app.post("/v1/carrykv/continue")
async def carrykv_continue(
    new_prompt: str = Form(...),
    max_new_tokens: int = Form(8),
    kv_blob: UploadFile = File(...),
):
    raw_bytes = await kv_blob.read()
    t_dec_start = time.perf_counter()
    try:
        cache, header, dec_stats = decode_kv_cache(
            raw_bytes,
            expected_model_id=MODEL_ID,
            expected_layers=NUM_LAYERS,
            expected_kv_heads=NUM_KV_HEADS,
            expected_head_dim=HEAD_DIM,
            target_dtype=DTYPE,
            device=DEVICE,
        )
    except ValueError as e:
        raise HTTPException(status_code=422, detail=f"CarryKV validation failed: {e}")
    t_restore_total = (time.perf_counter() - t_dec_start) * 1000.0

    ids = tokenizer(new_prompt, return_tensors="pt", add_special_tokens=False).input_ids.to(DEVICE)
    _, gen_ids, text, t_prefill, ttft_compute_ms, t_total_compute = _generate_greedy(
        ids, cache, max_new_tokens
    )
    return JSONResponse({
        "prefix_tokens": header["seq_len"],
        "new_tokens": int(ids.shape[1]),
        "precision": header["precision"],
        "compression": header["compression"],
        "generated_text": text,
        "decompress_ms": dec_stats.decompress_ms,
        "deserialize_ms": dec_stats.deserialize_ms,
        "h2d_ms": dec_stats.h2d_ms,
        "restore_total_ms": t_restore_total,
        "incremental_prefill_ms": t_prefill,
        "ttft_after_upload_ms": t_restore_total + ttft_compute_ms,
        "total_server_ms": t_restore_total + t_total_compute,
        "vram_allocated_mb": _vram_mb(),
    })
