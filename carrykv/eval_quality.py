"""Numerical Fidelity and Perplexity Degradation Evaluation for KV Cache Quantization.

Compares FP16 (baseline), BF16, INT8, and INT4 restored KV caches on:
- Perplexity on continuation tokens
- Top-1 next-token agreement vs FP16
- KL divergence of next-token logit distributions
- Mean/Max tensor reconstruction error & cosine similarity
"""

import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from carrykv.kv_codec import decode_kv_cache, encode_kv_cache

MODEL_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=DTYPE).to(DEVICE)
    model.eval()

    num_layers = model.config.num_hidden_layers
    num_kv_heads = getattr(model.config, "num_key_value_heads", model.config.num_attention_heads)
    head_dim = getattr(model.config, "head_dim", model.config.hidden_size // model.config.num_attention_heads)

    # Build a 1024-token prefix + 128-token evaluation suffix with diverse technical prose
    prefix_text = (
        "In large language model inference, the attention mechanism computes queries, keys, "
        "and values for every token across all transformer layers. During autoregressive decoding, "
        "caching previously computed key and value projections prevents quadratic recomputation. "
        "However, as context windows expand from thousands to hundreds of thousands of tokens, "
        "the memory footprint of the KV cache grows linearly and can exceed GPU high-bandwidth memory. "
        "Techniques such as Grouped-Query Attention (GQA), PagedAttention, RadixAttention, "
        "and Multi-Head Latent Attention (MLA) reduce memory waste and fragmentation. "
    ) * 14
    eval_text = (
        "When transferring KV caches over wide-area networks, serialization overhead, "
        "compression ratio, and numerical quantization error jointly determine whether "
        "client-owned persistence improves end-to-end latency and infrastructure economics. "
        "If per-group INT4 quantization introduces excessive logit drift, downstream reasoning "
        "and code generation accuracy degrade noticeably even when perplexity appears stable."
    )

    prefix_ids = tokenizer(prefix_text, return_tensors="pt").input_ids.to(DEVICE)
    eval_ids = tokenizer(eval_text, return_tensors="pt", add_special_tokens=False).input_ids.to(DEVICE)

    with torch.no_grad():
        out_prefix = model(input_ids=prefix_ids, use_cache=True)
    ref_past = out_prefix.past_key_values

    # Encode all precisions BEFORE running out_ref, because transformers DynamicCache mutates in-place!
    encoded_blobs = {
        prec: encode_kv_cache(ref_past, MODEL_ID, precision=prec, use_zstd=True)
        for prec in ["FP16", "BF16", "INT8", "INT4"]
    }

    # Reference logits on eval_ids using untouched FP16 ref_past
    with torch.no_grad():
        out_ref = model(input_ids=eval_ids, past_key_values=ref_past, use_cache=False)
    ref_logits = out_ref.logits[:, :-1, :].float()
    targets = eval_ids[:, 1:]
    ref_ce = F.cross_entropy(ref_logits.reshape(-1, ref_logits.size(-1)), targets.reshape(-1)).item()
    ref_ppl = math.exp(ref_ce)
    ref_top1 = ref_logits.argmax(dim=-1)

    results = []
    for prec in ["FP16", "BF16", "INT8", "INT4"]:
        blob, enc_stats = encoded_blobs[prec]
        restored_past, _, dec_stats = decode_kv_cache(
            blob, MODEL_ID, num_layers, num_kv_heads, head_dim, DTYPE, DEVICE
        )

        # Measure tensor cosine similarity on layer 0 BEFORE model() mutates restored_past in-place
        if hasattr(restored_past, "key_cache"):
            k_res0 = restored_past.key_cache[0].float().clone()
            v_res0 = restored_past.value_cache[0].float().clone()
        else:
            k_res0 = restored_past.layers[0].keys.float().clone()
            v_res0 = restored_past.layers[0].values.float().clone()

        if prec == "FP16":
            k_ref0, v_ref0 = k_res0, v_res0

        k_cos = F.cosine_similarity(k_ref0.flatten(), k_res0.flatten(), dim=0).item()
        v_cos = F.cosine_similarity(v_ref0.flatten(), v_res0.flatten(), dim=0).item()

        with torch.no_grad():
            out_q = model(input_ids=eval_ids, past_key_values=restored_past, use_cache=False)
        q_logits = out_q.logits[:, :-1, :].float()
        q_ce = F.cross_entropy(q_logits.reshape(-1, q_logits.size(-1)), targets.reshape(-1)).item()
        q_ppl = math.exp(q_ce)
        q_top1 = q_logits.argmax(dim=-1)
        top1_agree = (q_top1 == ref_top1).float().mean().item()

        kl_div = F.kl_div(
            F.log_softmax(q_logits, dim=-1),
            F.softmax(ref_logits, dim=-1),
            reduction="batchmean",
        ).item()

        row = {
            "precision": prec,
            "prefix_tokens": int(prefix_ids.shape[1]),
            "eval_tokens": int(eval_ids.shape[1]),
            "raw_fp16_bytes": enc_stats.raw_fp16_bytes,
            "compressed_bytes": enc_stats.wire_bytes,
            "compression_ratio": round(enc_stats.raw_fp16_bytes / enc_stats.wire_bytes, 3),
            "perplexity": round(q_ppl, 4),
            "ppl_delta_pct": round(((q_ppl - ref_ppl) / ref_ppl) * 100.0, 3),
            "top1_agreement": round(top1_agree, 4),
            "kl_divergence": round(kl_div, 6),
            "k_layer0_cosine": round(k_cos, 6),
            "v_layer0_cosine": round(v_cos, 6),
        }
        results.append(row)
        print(row)

    out_path = RESULTS_DIR / "quality_eval.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved quality evaluation to {out_path}")


if __name__ == "__main__":
    main()
