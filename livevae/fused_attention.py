"""Fused BF16 streaming attention kernels (Triton, Hopper GPUs) for the 2x7x7 window used by H3 and Wan2.2.

With `window_size = (2, 7, 7)` a window holds at most two latents: the current one and one cached. The two
kernels fuse, per latent step, (1) q/k RMSNorm + RoPE for the current latent and the cached keys, and
(2) the patch-query attention over both latents' local 7x7 windows and all carrier tokens, merged in one
online-softmax pass.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

WINDOW = 7  # spatial window the kernels are written for; (kt, kh, kw) = (2, 7, 7)
MAX_LATENTS = 2  # current latent plus at most one cached latent (kt - 1 = 1)


@triton.jit
def _qk_norm_rope_kernel(
    q_raw_ptr, k_raw_ptr, previous_k_ptr,
    cos_ptr, sin_ptr, q_norm_ptr, k_norm_ptr, q_rot_ptr, rotated_keys_ptr,
    batch: tl.constexpr, total_tokens: tl.constexpr, frame_tokens: tl.constexpr,
    heads: tl.constexpr, dim: tl.constexpr, rotary_dim: tl.constexpr,
    num_latents: tl.constexpr, eps: tl.constexpr, BLOCK_M: tl.constexpr,
):
    flat_token = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    head = tl.program_id(1)
    dims = tl.arange(0, dim)
    valid = flat_token < batch * total_tokens
    batch_index = flat_token // total_tokens
    token = flat_token % total_tokens
    patch = valid & (token < frame_tokens)
    offsets = ((flat_token * heads + head) * dim)[:, None] + dims[None, :]

    q_raw = tl.load(q_raw_ptr + offsets, mask=valid[:, None], other=0.0).to(tl.float32)
    k_raw = tl.load(k_raw_ptr + offsets, mask=valid[:, None], other=0.0).to(tl.float32)
    q_scale = tl.rsqrt(tl.sum(q_raw * q_raw, axis=1) / dim + eps)
    k_scale = tl.rsqrt(tl.sum(k_raw * k_raw, axis=1) / dim + eps)
    q_norm = (q_raw * q_scale[:, None]).to(tl.bfloat16)
    k_norm = (k_raw * k_scale[:, None]).to(tl.bfloat16)
    tl.store(q_norm_ptr + offsets, q_norm, mask=valid[:, None])
    tl.store(k_norm_ptr + offsets, k_norm, mask=valid[:, None])

    half_rotary: tl.constexpr = rotary_dim // 2
    partner_dims = tl.where(dims < half_rotary, dims + half_rotary, dims - half_rotary)
    partner_offsets = ((flat_token * heads + head) * dim)[:, None] + partner_dims[None, :]
    rotary_mask = patch[:, None] & (dims[None, :] < rotary_dim)
    q_partner_raw = tl.load(q_raw_ptr + partner_offsets, mask=rotary_mask, other=0.0).to(tl.float32)
    k_partner_raw = tl.load(k_raw_ptr + partner_offsets, mask=rotary_mask, other=0.0).to(tl.float32)
    q_partner = (q_partner_raw * q_scale[:, None]).to(tl.bfloat16)
    k_partner = (k_partner_raw * k_scale[:, None]).to(tl.bfloat16)
    sign = tl.where(dims < half_rotary, -1.0, 1.0)
    q_partner *= sign
    k_partner *= sign

    current_rope_offsets = ((num_latents - 1) * frame_tokens + token)[:, None] * rotary_dim + dims[None, :]
    current_cos = tl.load(cos_ptr + current_rope_offsets, mask=rotary_mask, other=1.0)
    current_sin = tl.load(sin_ptr + current_rope_offsets, mask=rotary_mask, other=0.0)
    q_rot = tl.where(dims[None, :] < rotary_dim, q_norm * current_cos + q_partner * current_sin, q_norm)
    patch_offsets = ((batch_index * frame_tokens + token) * heads + head)[:, None] * dim + dims[None, :]
    tl.store(q_rot_ptr + patch_offsets, q_rot, mask=patch[:, None])

    for latent in range(num_latents):
        if latent == num_latents - 1:  # the current latent
            latent_key = k_norm
            latent_partner = k_partner
        else:  # the cached latent
            latent_key = tl.load(previous_k_ptr + offsets, mask=patch[:, None], other=0.0)
            latent_partner = tl.load(previous_k_ptr + partner_offsets, mask=rotary_mask, other=0.0) * sign
        rope_offsets = (latent * frame_tokens + token)[:, None] * rotary_dim + dims[None, :]
        latent_cos = tl.load(cos_ptr + rope_offsets, mask=rotary_mask, other=1.0)
        latent_sin = tl.load(sin_ptr + rope_offsets, mask=rotary_mask, other=0.0)
        rotated = tl.where(
            dims[None, :] < rotary_dim,
            latent_key * latent_cos + latent_partner * latent_sin,
            latent_key,
        )
        key_offsets = ((((batch_index * num_latents + latent) * frame_tokens + token) * heads + head)[:, None] * dim
                       + dims[None, :])
        tl.store(rotated_keys_ptr + key_offsets, rotated, mask=patch[:, None])


@triton.jit
def _local_carrier_attention_kernel(
    q_rot_ptr, q_raw_ptr, rotated_keys_ptr,
    value0_ptr, value1_ptr,
    carrier_k_ptr, carrier_v_ptr, out_ptr,
    height: tl.constexpr, width: tl.constexpr, heads: tl.constexpr,
    total_tokens: tl.constexpr, scale: tl.constexpr,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr, REGION_H: tl.constexpr,
    REGION_W: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_C: tl.constexpr,
    DIM: tl.constexpr, NUM_LATENTS: tl.constexpr, WINDOW: tl.constexpr,
    NUM_CARRIERS: tl.constexpr,
):
    tile = tl.program_id(0)
    batch_head = tl.program_id(1)
    batch_index = batch_head // heads
    head = batch_head % heads
    tiles_w = tl.cdiv(width, BLOCK_W)
    tile_h = tile // tiles_w
    tile_w = tile % tiles_w

    rows = tl.arange(0, BLOCK_H * BLOCK_W)
    dims = tl.arange(0, DIM)
    qh = tile_h * BLOCK_H + rows // BLOCK_W
    qw = tile_w * BLOCK_W + rows % BLOCK_W
    q_valid = (qh < height) & (qw < width)
    q_index = qh * width + qw
    frame_tokens: tl.constexpr = height * width
    q_offsets = (((batch_index * frame_tokens + q_index) * heads + head) * DIM)[:, None] + dims[None, :]
    q_raw_offsets = (((batch_index * total_tokens + q_index) * heads + head) * DIM)[:, None] + dims[None, :]
    query = tl.load(q_rot_ptr + q_offsets, mask=q_valid[:, None], other=0.0)
    raw_query = tl.load(q_raw_ptr + q_raw_offsets, mask=q_valid[:, None], other=0.0)

    radius: tl.constexpr = WINDOW // 2
    region_h0 = tl.maximum(0, tl.minimum(tile_h * BLOCK_H - radius, height - REGION_H))
    region_w0 = tl.maximum(0, tl.minimum(tile_w * BLOCK_W - radius, width - REGION_W))
    q_start_h = tl.maximum(0, tl.minimum(qh - radius, height - WINDOW))
    q_start_w = tl.maximum(0, tl.minimum(qw - radius, width - WINDOW))
    m_i = tl.full((BLOCK_H * BLOCK_W,), -float("inf"), tl.float32)
    l_i = tl.zeros((BLOCK_H * BLOCK_W,), tl.float32)
    acc = tl.zeros((BLOCK_H * BLOCK_W, DIM), tl.float32)
    region_size: tl.constexpr = REGION_H * REGION_W
    total_keys: tl.constexpr = NUM_LATENTS * region_size

    for start_n in range(0, total_keys, BLOCK_N):
        cols = start_n + tl.arange(0, BLOCK_N)
        latent = cols // region_size
        spatial = cols % region_size
        kh = region_h0 + spatial // REGION_W
        kw = region_w0 + spatial % REGION_W
        key_valid = (cols < total_keys) & (kh < height) & (kw < width)
        key_index = kh * width + kw
        key_offsets = (((((batch_index * NUM_LATENTS + latent) * frame_tokens + key_index) * heads + head) * DIM)[:, None]
                       + dims[None, :])
        key = tl.load(rotated_keys_ptr + key_offsets, mask=key_valid[:, None], other=0.0)
        scores = tl.dot(query, tl.trans(key), out_dtype=tl.float32) * scale
        visible = (
            q_valid[:, None] & key_valid[None, :]
            & (kh[None, :] >= q_start_h[:, None]) & (kh[None, :] < q_start_h[:, None] + WINDOW)
            & (kw[None, :] >= q_start_w[:, None]) & (kw[None, :] < q_start_w[:, None] + WINDOW)
        )
        scores = tl.where(visible, scores, -float("inf"))
        has_visible = tl.max(visible.to(tl.int32), axis=1) != 0
        m_ij = tl.where(has_visible, tl.maximum(m_i, tl.max(scores, axis=1)), m_i)
        alpha = tl.where(has_visible, tl.exp2((m_i - m_ij) * 1.4426950408889634), 1.0)
        probability = tl.exp2((scores - m_ij[:, None]) * 1.4426950408889634)
        probability = tl.where(visible, probability, 0.0)
        l_i = l_i * alpha + tl.sum(probability, axis=1)
        value_offsets = ((((batch_index * total_tokens + key_index) * heads + head) * DIM)[:, None] + dims[None, :])
        value = tl.load(value0_ptr + value_offsets, mask=key_valid[:, None] & (latent[:, None] == 0), other=0.0)
        if NUM_LATENTS >= 2:
            value += tl.load(value1_ptr + value_offsets, mask=key_valid[:, None] & (latent[:, None] == 1), other=0.0)
        acc = acc * alpha[:, None] + tl.dot(probability.to(value.dtype), value, out_dtype=tl.float32)
        m_i = m_ij

    carrier = tl.arange(0, BLOCK_C)
    carrier_valid = carrier < NUM_CARRIERS
    carrier_offsets = ((((batch_index * NUM_CARRIERS + carrier) * heads + head) * DIM)[:, None] + dims[None, :])
    carrier_key = tl.load(carrier_k_ptr + carrier_offsets, mask=carrier_valid[:, None], other=0.0)
    scores = tl.dot(raw_query, tl.trans(carrier_key), out_dtype=tl.float32) * scale
    visible = q_valid[:, None] & carrier_valid[None, :]
    scores = tl.where(visible, scores, -float("inf"))
    m_ij = tl.maximum(m_i, tl.max(scores, axis=1))
    alpha = tl.exp2((m_i - m_ij) * 1.4426950408889634)
    probability = tl.exp2((scores - m_ij[:, None]) * 1.4426950408889634)
    probability = tl.where(visible, probability, 0.0)
    l_i = l_i * alpha + tl.sum(probability, axis=1)
    carrier_value = tl.load(carrier_v_ptr + carrier_offsets, mask=carrier_valid[:, None], other=0.0)
    acc = acc * alpha[:, None] + tl.dot(probability.to(carrier_value.dtype), carrier_value, out_dtype=tl.float32)
    tl.store(out_ptr + q_offsets, acc / l_i[:, None], mask=q_valid[:, None])


def fused_qk_norm_rope(
    raw_query: torch.Tensor,
    raw_key: torch.Tensor,
    cached_keys: list[torch.Tensor],
    cos: torch.Tensor,
    sin: torch.Tensor,
    patch_tokens: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    batch, total_tokens, heads, dim = raw_query.shape
    num_latents = len(cached_keys) + 1
    rotary_dim = cos.shape[-1]
    if raw_query.dtype != torch.bfloat16 or dim != 64 or rotary_dim % 2 or rotary_dim > dim:
        raise ValueError("fused QK norm/RoPE requires BF16, head_dim=64 and an even rotary_dim <= 64")
    if num_latents > MAX_LATENTS or cos.shape[0] != num_latents:
        raise ValueError(f"fused QK norm/RoPE supports at most {MAX_LATENTS} latents in the window, got {num_latents}")
    query = torch.empty_like(raw_query)
    key = torch.empty_like(raw_key)
    rotated_query = torch.empty((batch, patch_tokens, heads, dim), device=raw_query.device, dtype=raw_query.dtype)
    rotated_keys = torch.empty(
        (batch, num_latents, patch_tokens, heads, dim), device=raw_query.device, dtype=raw_query.dtype
    )
    previous = cached_keys[0] if cached_keys else raw_key  # unused placeholder when there is no cached latent
    block_m = 8
    _qk_norm_rope_kernel[(triton.cdiv(batch * total_tokens, block_m), heads)](
        raw_query, raw_key, previous, cos, sin, query, key, rotated_query, rotated_keys,
        batch=batch, total_tokens=total_tokens, frame_tokens=patch_tokens, heads=heads,
        dim=dim, rotary_dim=rotary_dim, num_latents=num_latents, eps=eps, BLOCK_M=block_m,
        num_warps=4, num_stages=2,
    )
    return query, key, rotated_query, rotated_keys


def fused_local_carrier_attention(
    rotated_query: torch.Tensor,
    query: torch.Tensor,
    rotated_keys: torch.Tensor,
    latent_values: list[torch.Tensor],
    carrier_key: torch.Tensor,
    carrier_value: torch.Tensor,
    height: int,
    width: int,
    window: int,
) -> torch.Tensor:
    batch, _, heads, dim = rotated_query.shape
    total_tokens = query.shape[1]
    num_latents = len(latent_values)
    num_carriers = carrier_key.shape[1]
    if window != WINDOW or min(height, width) < window:
        raise ValueError(f"fused local attention requires a {WINDOW}x{WINDOW} window, got {window}")
    if dim != 64 or num_latents > MAX_LATENTS or num_carriers != 5 * num_latents:
        raise ValueError(f"fused local attention requires head_dim=64, at most {MAX_LATENTS} latents "
                         "and five carrier tokens per latent")
    output = torch.empty_like(rotated_query)
    block_h, block_w = 4, 8
    grid = (triton.cdiv(height, block_h) * triton.cdiv(width, block_w), batch * heads)
    _local_carrier_attention_kernel[grid](
        rotated_query, query, rotated_keys, latent_values[0], latent_values[-1],
        carrier_key, carrier_value, output,
        height=height, width=width, heads=heads, total_tokens=total_tokens, scale=dim**-0.5,
        BLOCK_H=block_h, BLOCK_W=block_w, REGION_H=block_h + window - 1, REGION_W=block_w + window - 1,
        BLOCK_N=64, BLOCK_C=16, DIM=dim, NUM_LATENTS=num_latents, WINDOW=window,
        NUM_CARRIERS=num_carriers, num_warps=4, num_stages=3,
    )
    return output
