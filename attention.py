from dataclasses import dataclass
from dependencies import flash_attn_varlen_func

import torch
import torch.nn.functional as F

@dataclass
class AttnMetadata:
    slot_mapping: torch.Tensor # T
    query_start_loc: torch.Tensor # [B + 1]
    cu_seqlens_k: torch.Tensor
    block_table: torch.Tensor # [B x max_blocks]
    num_seqs: int
    max_query_len: int
    max_seq_len: int
    query_start_loc_cpu: list[int]
    seq_lens_cpu: list[int]

def torch_ref_attention(
    q,          # T x H x D
    k_cache,    # [n_pages x bs x Hkv x D]
    v_cache, 
    meta,       # query_start_loc, seq_lens, block_table
    scale       # 1 / sqrt(D)
):
    out = torch.empty_like(q)

    # H = query heads, Hkv = KV heads (GQA if H > Hkz), bs = page size
    H, Hkv, bs = q.shape[1], k_cache.shape[2], k_cache.shape[1]

    # qsl[i]:qsl[i+1] = request's slice of packed q
    # seq_lens[i] = full context length after step (kv_len)
    qsl, seq_lens = meta.query_start_loc_cpu, meta.seq_lens_cpu

    for i in range(meta.num_seqs):
        start, end, kv_len = qsl[i], qsl[i+1], seq_lens[i]
        q_len = end - start

        blocks = meta.block_table[i, :-(-kv_len // bs)].long()
        k = k_cache[blocks].flatten(0,1)[:kv_len]
        v = v_cache[blocks].flatten(0,1)[:kv_len]

        k = k.transpose(0, 1).repeat_interleave(H // Hkv, 0)
        v = v.transpose(0, 1).repeat_interleave(H // Hkv, 0)

        q_pos = torch.arange(kv_len - q_len, kv_len, device = q.device)
        mask = torch.arange(kv_len, device = q.device)[None, :] <= q_pos[:, None]

        o = F.scaled_dot_product_attention(q[start:end].transpose(0, 1), k, v, attn_mask = mask, scale = scale)

        out[start:end] = o.transpose(0, 1)

    return out

def flash_attention(q, k_cache, v_cache, meta, scale):
    return flash_attn_varlen_func(
        q, k_cache, v_cache,
        cu_seqlens_q = meta.query_start_loc, cu_seqlens_k = meta.cu_seqlens_k,
        max_seqlen_q = meta.max_query_len, max_seqlen_k = meta.max_seq_len,
        softmax_scale = scale, causal = True, block_table = meta.block_table
    )

ATTENTION_BACKENDS = {"flash_attn": flash_attention, "torch": torch_ref_attention}
ATTN_META: AttnMetadata | None = None
ATTN_FN = flash_attention
