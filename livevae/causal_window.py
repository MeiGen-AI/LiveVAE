"""Causal window attention (causal in time, local in space) and the transformer block built on it.

There is only a streaming path: every call processes all tokens of **one latent**.

The tokens of one latent are `h*w` patch tokens plus the latent's carrier tokens (`num_register_tokens` learnable
registers and one zero token). With `window_size = (kt, kh, kw)` in latents / tokens:

- A patch query attends, in each latent of the window (itself and the previous kt-1, never the future), to the
  kh x kw patch keys centered on its own position (the window shifts inward at the borders, no padding). Only
  this branch uses RoPE. It also attends to all carrier keys of every latent in the window. Each branch is one
  kernel call (NATTEN's windowed kernel for patches, NATTEN FMHA for carriers), and the branches are merged
  exactly with log-sum-exp, which equals one softmax over the union of keys.
- A carrier query attends to all tokens of every latent in the window, one FMHA call per latent, merged the
  same way.

The K/V cache (`WindowCache`) stores the K / V of all tokens of the previous kt-1 latents, after q/k normalization
and **before rotation**: each step rotates them again with coordinates rebased so that the oldest latent in the
window is at time 0.

**Compute regions and torch.compile.** Projection, normalization, rotation, merging and the output projection are
written as four pure tensor functions, the "compute regions":

    norm              the block's first RMSNorm
    qkv               Q/K/V projections, q/k normalization, kernel layout and RoPE
    attention_output  log-sum-exp merge of the attention branches and the output projection
    block_tail        residual, second RMSNorm, SwiGLU FFN, residual

The attention kernels themselves are C++ / Triton calls, and the streaming loop and K/V cache stay in Python, so
none of those are compile candidates. Each region has an eager implementation (the function itself) and a compiled
one generated on first use (`dynamic=False, fullgraph=True`, specialized per shape); `bind_regions` selects one
per block. Weights are passed as arguments, so all layers, and the encoder and decoder, share one compiled
artifact per shape. Eager and compiled results are not bit-identical (the compiled graph fuses the fp32
intermediates into one kernel).

Requires torch and natten 0.21.0 (the Hopper kernel is called through NATTEN's internal interface).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from natten._libnatten import hopper_na2d_forward
from natten.backends.configs.cutlass_hopper import check_cutlass_hopper_fna_forward_config
from natten.backends.fna import cutlass_fna_generic
from natten.functional import attention as fmha
from natten.token_permute import maybe_pad, token_permute
from natten.utils.checks import check_all_args

from .fp8 import fp8_ffn, swiglu_zero_padding, to_te_linear
from .fused_attention import fused_local_carrier_attention, fused_qk_norm_rope

BACKENDS = ("hopper-fna", "cutlass-fna")
FUSED_WINDOW = (2, 7, 7)  # the window size the fused Triton kernels are written for
REGIONS = ("norm", "qkv", "attention_output", "block_tail")


def resolve_backend(backend: str) -> str:
    """`auto` picks hopper-fna on compute capability 9.x GPUs (H100 / H800) and cutlass-fna elsewhere."""
    if backend == "auto":
        return "hopper-fna" if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 9 else "cutlass-fna"
    if backend not in BACKENDS:
        raise ValueError(f"backend must be auto / {' / '.join(BACKENDS)}, got {backend!r}")
    return backend


# ----------------------------------------------------------------------------------------------- torch.compile of the regions

_COMPILED: dict = {}  # eager function -> its compiled version


def compiled(fn):
    """The full-graph compiled version of `fn` (wrapped once per function). Graphs are specialized per shape, so
    each resolution and each cache length compiles once. Dynamo keeps 8 cache entries per function by default,
    which three resolutions already exhaust, so the limit is raised to 64 the first time a region is compiled."""
    wrapped = _COMPILED.get(fn)
    if wrapped is None:
        config = torch._dynamo.config
        config.cache_size_limit = max(config.cache_size_limit, 64)
        wrapped = _COMPILED[fn] = torch.compile(fn, dynamic=False, fullgraph=True)
    return wrapped


def select(fn, region: str, regions) -> object:
    """The compiled version of `fn` if `region` is in `regions`, otherwise `fn` itself."""
    return compiled(fn) if region in regions else fn


def as_regions(value) -> frozenset[str]:
    """Validate a collection of region names."""
    regions = frozenset(str(item) for item in value)
    unknown = regions - set(REGIONS)
    if unknown:
        raise ValueError(f"unknown compile regions {sorted(unknown)}; expected a subset of {REGIONS}")
    return regions


# ----------------------------------------------------------------------------------------------- formulas and small modules


def rms_norm(x: torch.Tensor, normalized_shape, weight: torch.Tensor | None, eps: float) -> torch.Tensor:
    """RMSNorm computed in fp32, returned in the dtype of `x`."""
    return F.rms_norm(x.float(), normalized_shape, weight, eps).to(x.dtype)


def swiglu(x: torch.Tensor, w_proj: torch.Tensor, b_proj: torch.Tensor | None, w_out: torch.Tensor,
           b_out: torch.Tensor | None) -> torch.Tensor:
    """SwiGLU FFN: Linear(D -> 2*inner), split in two, inner * silu(gate), Linear(inner -> D)."""
    inner, gate = F.linear(x, w_proj, b_proj).chunk(2, dim=-1)
    return F.linear(inner * F.silu(gate), w_out, b_out)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate-half RoPE on the first `rot` channels (channel i pairs with channel i + rot/2); the remaining channels
    pass through. `cos` / `sin` of shape (N, 1, rot) broadcast to (B, N, heads, rot)."""
    rotary_dim = cos.shape[-1]
    x_rotary, x_pass = x[..., :rotary_dim], x[..., rotary_dim:]
    first, second = x_rotary.chunk(2, dim=-1)
    return torch.cat([x_rotary * cos + torch.cat([-second, first], dim=-1) * sin, x_pass], dim=-1)


class RMSNorm(nn.Module):
    """Parameter holder for `rms_norm`. With `elementwise_affine=False` it has no weight (q / k normalization)."""

    def __init__(self, dim: int, eps: float, elementwise_affine: bool = True) -> None:
        super().__init__()
        self.normalized_shape = (dim,)
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim)) if elementwise_affine else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return rms_norm(x, self.normalized_shape, self.weight, self.eps)


class _GateProjection(nn.Module):
    def __init__(self, dim: int, inner_dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, 2 * inner_dim)


class FeedForward(nn.Module):
    """SwiGLU FFN with inner = ffn_mult * D. The submodule layout matches the checkpoint keys: `net.0.proj`
    (D -> 2*inner) and `net.2` (inner -> D); `net.1` is an empty placeholder."""

    def __init__(self, dim: int, ffn_mult: int) -> None:
        super().__init__()
        inner_dim = ffn_mult * dim
        self.net = nn.ModuleList([_GateProjection(dim, inner_dim), nn.Identity(), nn.Linear(inner_dim, dim)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, out = self.net[0].proj, self.net[2]
        return swiglu(x, gate.weight, gate.bias, out.weight, out.bias)


# ----------------------------------------------------------------------------------------------- K/V cache and tile layout


class WindowCache:
    """K/V cache of one attention layer: K / V of all tokens of the previous latents in the window (oldest first,
    at most kt-1), each (B, h*w + carriers, heads, head_dim) in token order. K is normalized and not rotated."""

    def __init__(self, max_latents: int) -> None:
        self.max_latents = max_latents
        self.keys: list[torch.Tensor] = []
        self.values: list[torch.Tensor] = []

    def __len__(self) -> int:
        return len(self.keys)

    def push(self, key: torch.Tensor, value: torch.Tensor) -> None:
        self.keys.append(key)
        self.values.append(value)
        if len(self.keys) > self.max_latents:
            del self.keys[0], self.values[0]


class _TileLayout:
    """Token layout of the patch window attention for one (backend, h, w, heads, head_dim, device, dtype).

    The hopper-fna kernel expects tokens padded to a multiple of the tile size and permuted tile by tile. The
    permutation is precomputed as gather indices (`q_index` / `kv_index`: permuted position -> original token),
    so it runs inside the compiled QKV region, the kernel consumes the permuted tensors directly, the merge also
    happens in permuted order, and `inverse_index` gathers back to token order once at the end. q and kv may use
    different tile shapes, so each has its own indices. Padded positions point at token 0: the kernel only looks
    at the real (h, w) grid, so padded keys are never read, and padded query outputs are dropped by the final
    gather. cutlass-fna (non-Hopper GPUs) uses NATTEN's generic entry point and identity indices.
    """

    def __init__(self, backend: str, height: int, width: int, heads: int, head_dim: int, device: torch.device, dtype: torch.dtype) -> None:
        self.backend = backend
        self.height, self.width = height, width
        num_tokens = height * width
        if backend != "hopper-fna":
            self.q_index = self.kv_index = self.inverse_index = torch.arange(num_tokens, device=device)
            return
        probe = torch.empty(1, height, width, heads, head_dim, device=device, dtype=dtype)
        (self.q_tile, self.kv_tile), self.schedule = check_cutlass_hopper_fna_forward_config(
            input_tensor=probe, q_tile_shape=None, kv_tile_shape=None
        )
        # Run "token id + 1" through NATTEN's own pad + permute; padded positions come out as 0.
        serial = torch.arange(1, num_tokens + 1, dtype=torch.float32, device=device).view(1, height, width, 1, 1)
        layouts = []
        for tile in (self.q_tile, self.kv_tile):
            padded, _ = maybe_pad(serial, tile)
            permuted, padded_shape, _ = token_permute(padded, tile)
            permuted = permuted.flatten().long()
            layouts.append((permuted.clamp(min=1) - 1, permuted, tuple(padded_shape)))
        (self.q_index, q_serial, self.q_shape), (self.kv_index, _, self.kv_shape) = layouts
        real = q_serial.nonzero().squeeze(1)
        self.inverse_index = torch.empty(num_tokens, dtype=torch.long, device=device)
        self.inverse_index[q_serial[real] - 1] = real

    def window_attention(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, kernel_size: tuple[int, int],
                         scale: float) -> tuple[torch.Tensor, torch.Tensor]:
        """kh x kw window attention of permuted q (B, N_q, heads, d) over the permuted k / v (B, N_kv, heads, d) of
        one latent. Returns (out, lse) with lse of shape (B, N_q, heads)."""
        if self.backend != "hopper-fna":
            shape = (query.shape[0], self.height, self.width, *query.shape[2:])
            out, lse = cutlass_fna_generic(
                query.view(shape), key.view(shape), value.view(shape), kernel_size=kernel_size, stride=(1, 1),
                dilation=(1, 1), is_causal=(False, False), scale=scale, return_lse=True,
            )
            return out.view(query.shape), lse.view(query.shape[:3])
        kernel_size, stride, dilation, is_causal = check_all_args(2, kernel_size, 1, 1, False)
        query, key, value = query.contiguous(), key.contiguous(), value.contiguous()
        out = torch.empty_like(query)
        lse = torch.empty(query.shape[:-1], dtype=torch.float32, device=query.device)
        hopper_na2d_forward(
            out, query, key, value, lse, kernel_size, stride, dilation, is_causal, scale,
            self.q_shape, self.kv_shape, (self.height, self.width), self.q_tile, self.kv_tile, self.schedule.value,
        )
        return out, lse


_TILE_LAYOUTS: dict[tuple, _TileLayout] = {}


def _tile_layout(backend: str, height: int, width: int, heads: int, head_dim: int, device: torch.device, dtype: torch.dtype) -> _TileLayout:
    key = (backend, height, width, heads, head_dim, device, dtype)
    if key not in _TILE_LAYOUTS:
        _TILE_LAYOUTS[key] = _TileLayout(backend, height, width, heads, head_dim, device, dtype)
    return _TILE_LAYOUTS[key]


# ----------------------------------------------------------------------------------------------- compute regions


def _norm(hidden_states: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """The block's first RMSNorm."""
    return rms_norm(hidden_states, weight.shape, weight, eps)


def _qkv(
    hidden_states: torch.Tensor,
    w_q: torch.Tensor, b_q: torch.Tensor | None,
    w_k: torch.Tensor, b_k: torch.Tensor | None,
    w_v: torch.Tensor, b_v: torch.Tensor | None,
    eps: float,
    heads: int,
    patch_tokens: int,
    q_index: torch.Tensor,
    kv_index: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    cached_keys: list[torch.Tensor],
    cached_values: list[torch.Tensor],
):
    """Q/K/V stage: three projections, q/k normalization, gather of the patch rows into kernel layout, RoPE.

    `cos` / `sin` have shape (latents in window, h*w, 1, rot), ordered oldest to current. q and the current
    latent's k use the last table; the i-th cached latent uses the i-th table.

    Returns q / k / v (all tokens, token order, not rotated), the patch q (permuted, not rotated, for the carrier
    branch), the patch q (permuted, rotated), the patch k (permuted, rotated) and patch v (permuted) of every
    latent in the window (oldest first, current last), and the carrier k / v of the whole window concatenated.
    """
    dtype = hidden_states.dtype
    dim_head = w_q.shape[0] // heads
    query = rms_norm(F.linear(hidden_states, w_q, b_q).unflatten(2, (heads, dim_head)), (dim_head,), None, eps)
    key = rms_norm(F.linear(hidden_states, w_k, b_k).unflatten(2, (heads, dim_head)), (dim_head,), None, eps)
    value = F.linear(hidden_states, w_v, b_v).unflatten(2, (heads, dim_head))
    cos, sin = cos.to(dtype), sin.to(dtype)
    patch_query = query[:, :patch_tokens].index_select(1, q_index)
    rotated_query = apply_rope(patch_query, cos[-1].index_select(0, q_index), sin[-1].index_select(0, q_index))
    kv_cos, kv_sin = cos.index_select(1, kv_index), sin.index_select(1, kv_index)
    latent_keys = [k[:, :patch_tokens] for k in cached_keys] + [key[:, :patch_tokens]]
    latent_values = [v[:, :patch_tokens] for v in cached_values] + [value[:, :patch_tokens]]
    rotated_keys = [apply_rope(k.index_select(1, kv_index), kv_cos[i], kv_sin[i]) for i, k in enumerate(latent_keys)]
    permuted_values = [v.index_select(1, kv_index) for v in latent_values]
    register_key = torch.cat([k[:, patch_tokens:] for k in cached_keys] + [key[:, patch_tokens:]], dim=1)
    register_value = torch.cat([v[:, patch_tokens:] for v in cached_values] + [value[:, patch_tokens:]], dim=1)
    return query, key, value, patch_query, rotated_query, rotated_keys, permuted_values, register_key, register_value


def _attention_output(
    patch_outs: list[torch.Tensor],
    patch_lses: list[torch.Tensor],
    register_outs: list[torch.Tensor],
    register_lses: list[torch.Tensor],
    inverse_index: torch.Tensor,
    w_out: torch.Tensor,
    b_out: torch.Tensor | None,
) -> torch.Tensor:
    """Exact log-sum-exp merge of the branches (one softmax per key set for the same queries equals one softmax
    over the union: out = sum_i exp(lse_i - logsumexp_i lse_i) * out_i), gather of the patch rows back to token
    order, concatenation with the carrier rows, and the output projection."""

    def merge(outs, lses):
        lse = torch.stack([l.float() for l in lses])
        weights = (lse - lse.logsumexp(dim=0)).exp().unsqueeze(-1).unbind(0)
        return sum(out.float() * weight for out, weight in zip(outs, weights)).to(outs[0].dtype)

    patch_rows = merge(patch_outs, patch_lses).index_select(1, inverse_index)
    hidden_states = torch.cat([patch_rows, merge(register_outs, register_lses)], dim=1).flatten(2, 3)
    return F.linear(hidden_states, w_out, b_out)


def _fused_attention_output(
    patch_rows: torch.Tensor,
    register_outs: list[torch.Tensor],
    register_lses: list[torch.Tensor],
    w_out: torch.Tensor,
    b_out: torch.Tensor | None,
) -> torch.Tensor:
    """Merge the carrier-query branches and project the fused patch rows in one graph."""
    lse = torch.stack([item.float() for item in register_lses])
    weights = (lse - lse.logsumexp(dim=0)).exp().unsqueeze(-1).unbind(0)
    register_rows = sum(out.float() * weight for out, weight in zip(register_outs, weights)).to(patch_rows.dtype)
    hidden_states = torch.cat([patch_rows, register_rows], dim=1).flatten(2, 3)
    return F.linear(hidden_states, w_out, b_out)


def _block_tail(
    hidden_states: torch.Tensor,
    attn_out: torch.Tensor,
    scale1: torch.Tensor,
    norm2_weight: torch.Tensor,
    eps: float,
    w_proj: torch.Tensor, b_proj: torch.Tensor | None,
    w_out: torch.Tensor, b_out: torch.Tensor | None,
    scale2: torch.Tensor,
) -> torch.Tensor:
    """Second half of the block: LayerScale residual, RMSNorm, SwiGLU FFN, LayerScale residual."""
    hidden_states = hidden_states + attn_out * scale1
    normed = rms_norm(hidden_states, norm2_weight.shape, norm2_weight, eps)
    return hidden_states + swiglu(normed, w_proj, b_proj, w_out, b_out) * scale2


def _residual_norm(
    hidden_states: torch.Tensor,
    branch: torch.Tensor,
    scale: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """FP8 FFN path: the part of `_block_tail` before the FFN."""
    hidden_states = hidden_states + branch * scale
    return hidden_states, rms_norm(hidden_states, norm_weight.shape, norm_weight, eps)


def _residual_add(hidden_states: torch.Tensor, branch: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """FP8 FFN path: the part of `_block_tail` after the FFN."""
    return hidden_states + branch * scale


# ----------------------------------------------------------------------------------------------- modules


class CausalWindowAttention(nn.Module):
    """Causal window attention (see the module docstring). Parameter names match the checkpoints: `to_q` / `to_k` /
    `to_v` / `to_out.0`; the q / k normalization has no parameters.

    `forward(x, rope, grid, cache)`: `x` holds the tokens of **one latent**, `[h*w patches][carriers]`, shape
    (B, h*w + carriers, dim); `grid = (h, w)`; `rope = (cos, sin)` covers the patches of every latent in the window
    (cached ones and the current one, oldest first), each (1, (len(cache)+1)*h*w, 1, rot). It reads the K / V of
    past latents from `cache` and pushes the current latent's K / V afterwards. Returns (B, h*w + carriers, dim).
    """

    def __init__(self, *, dim: int, num_heads: int, head_dim: int, window_size, eps: float, backend: str) -> None:
        super().__init__()
        window_size = tuple(int(k) for k in window_size)
        if len(window_size) != 3 or min(window_size) < 1:
            raise ValueError(f"window_size must be 3 positive integers (kt, kh, kw), got {window_size}")
        self.num_heads, self.head_dim, self.window_size = num_heads, head_dim, window_size
        self.backend = resolve_backend(backend)
        inner_dim = num_heads * head_dim
        self.norm_q = RMSNorm(head_dim, eps, elementwise_affine=False)
        self.norm_k = RMSNorm(head_dim, eps, elementwise_affine=False)
        self.to_q = nn.Linear(dim, inner_dim)
        self.to_k = nn.Linear(dim, inner_dim)
        self.to_v = nn.Linear(dim, inner_dim)
        self.to_out = nn.ModuleList([nn.Linear(inner_dim, dim)])
        self.fused = False
        self._qkv_fn, self._attention_output_fn = _qkv, _attention_output  # see CausalWindowBlock.bind_regions
        self._fused_attention_output_fn = _fused_attention_output
        self._layouts: dict[tuple[int, int], tuple[_TileLayout, tuple[int, int]]] = {}  # (h, w) -> (layout, spatial window)

    def new_cache(self) -> WindowCache:
        return WindowCache(max_latents=self.window_size[0] - 1)

    def _apply(self, fn, recurse=True):
        self._layouts.clear()  # layouts depend on device / dtype and are invalidated by .to()
        return super()._apply(fn, recurse)

    def _layout(self, height: int, width: int, x: torch.Tensor) -> tuple[_TileLayout, tuple[int, int]]:
        entry = self._layouts.get((height, width))
        if entry is None:
            layout = _tile_layout(self.backend, height, width, self.num_heads, self.head_dim, x.device, x.dtype)
            kernel_size = (min(self.window_size[1], height), min(self.window_size[2], width))  # NATTEN forbids window > grid
            entry = self._layouts[(height, width)] = (layout, kernel_size)
        return entry

    def enable_fused_attention(self) -> bool:
        """Enable the fused BF16 Triton kernels. They are written for Hopper GPUs; on any other GPU this is a
        no-op and the standard NATTEN path is used. Returns whether the fused path is active."""
        if self.window_size != FUSED_WINDOW or self.head_dim != 64:
            raise ValueError(f"fused attention requires window_size={FUSED_WINDOW} and head_dim=64")
        self.fused = self.backend == "hopper-fna"
        return self.fused

    def _fused_forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        height: int,
        width: int,
        patch_tokens: int,
        cache: WindowCache,
    ) -> torch.Tensor:
        shape = (self.num_heads, self.head_dim)
        raw_query = F.linear(x, self.to_q.weight, self.to_q.bias).unflatten(2, shape)
        raw_key = F.linear(x, self.to_k.weight, self.to_k.bias).unflatten(2, shape)
        value = F.linear(x, self.to_v.weight, self.to_v.bias).unflatten(2, shape)
        query, key, rotated_query, rotated_keys = fused_qk_norm_rope(
            raw_query, raw_key, cache.keys, cos, sin, patch_tokens, self.norm_q.eps
        )
        latent_keys = [*cache.keys, key]
        latent_values = [*cache.values, value]
        register_key = torch.cat([item[:, patch_tokens:] for item in latent_keys], dim=1)
        register_value = torch.cat([item[:, patch_tokens:] for item in latent_values], dim=1)
        patch_rows = fused_local_carrier_attention(
            rotated_query, query, rotated_keys, latent_values,
            register_key, register_value, height, width, self.window_size[1],
        )
        register_query = query[:, patch_tokens:].contiguous()
        register_outs, register_lses = [], []
        for latent_key, latent_value in zip(latent_keys, latent_values):
            out, lse = fmha(register_query, latent_key, latent_value, scale=self.head_dim**-0.5, return_lse=True)
            register_outs.append(out)
            register_lses.append(lse)
        cache.push(key, value)
        return self._fused_attention_output_fn(
            patch_rows, register_outs, register_lses, self.to_out[0].weight, self.to_out[0].bias
        )

    def forward(self, x: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor], grid: tuple[int, int], cache: WindowCache) -> torch.Tensor:
        height, width = grid
        patch_tokens = height * width
        num_latents = len(cache) + 1
        cos, sin = rope
        cos, sin = cos.view(num_latents, patch_tokens, 1, -1), sin.view(num_latents, patch_tokens, 1, -1)
        if (
            self.fused
            and min(height, width) >= self.window_size[1]
            and x.dtype == torch.bfloat16
            and x.shape[1] - patch_tokens == 5
        ):
            return self._fused_forward(x, cos, sin, height, width, patch_tokens, cache)
        layout, kernel_size = self._layout(height, width, x)
        query, key, value, patch_query, rotated_query, rotated_keys, permuted_values, register_key, register_value = self._qkv_fn(
            x,
            self.to_q.weight, self.to_q.bias,
            self.to_k.weight, self.to_k.bias,
            self.to_v.weight, self.to_v.bias,
            self.norm_q.eps, self.num_heads, patch_tokens, layout.q_index, layout.kv_index, cos, sin, cache.keys, cache.values,
        )
        scale = self.head_dim**-0.5
        # Patch queries: one kh x kw window attention per latent in the window, plus one FMHA over all carriers.
        patch_outs, patch_lses = [], []
        for latent_key, latent_value in zip(rotated_keys, permuted_values):
            out, lse = layout.window_attention(rotated_query, latent_key, latent_value, kernel_size, scale)
            patch_outs.append(out)
            patch_lses.append(lse)
        out, lse = fmha(patch_query, register_key, register_value, scale=scale, return_lse=True)
        patch_outs.append(out)
        patch_lses.append(lse)
        # Carrier queries: one FMHA over all tokens of each latent in the window.
        register_query = query[:, patch_tokens:].contiguous()
        register_outs, register_lses = [], []
        for latent_key, latent_value in zip([*cache.keys, key], [*cache.values, value]):
            out, lse = fmha(register_query, latent_key, latent_value, scale=scale, return_lse=True)
            register_outs.append(out)
            register_lses.append(lse)
        cache.push(key, value)
        return self._attention_output_fn(
            patch_outs, patch_lses, register_outs, register_lses, layout.inverse_index, self.to_out[0].weight, self.to_out[0].bias
        )


class CausalWindowBlock(nn.Module):
    """`RMSNorm -> CausalWindowAttention -> LayerScale -> RMSNorm -> FeedForward -> LayerScale` with two residuals.
    Parameter names match the checkpoints: `norm1` / `attn` / `scale1` / `norm2` / `ff` / `scale2`.
    `forward(x, rope, grid, cache)` has the same signature as the attention."""

    def __init__(self, *, dim: int, num_heads: int, head_dim: int, window_size, ffn_mult: int, norm_eps: float, backend: str) -> None:
        super().__init__()
        self.norm1 = RMSNorm(dim, norm_eps)
        self.attn = CausalWindowAttention(dim=dim, num_heads=num_heads, head_dim=head_dim, window_size=window_size, eps=norm_eps,
                                          backend=backend)
        self.scale1 = nn.Parameter(torch.zeros(dim))
        self.norm2 = RMSNorm(dim, norm_eps)
        self.ff = FeedForward(dim, ffn_mult)
        self.scale2 = nn.Parameter(torch.zeros(dim))
        self.fp8 = False
        self._norm_fn, self._tail_fn = _norm, _block_tail  # see bind_regions
        self._residual_norm_fn, self._residual_add_fn, self._swiglu_fn = _residual_norm, _residual_add, None  # FP8 FFN path

    def new_cache(self) -> WindowCache:
        return self.attn.new_cache()

    def bind_regions(self, regions) -> None:
        """Bind an implementation to every compute region of this block: compiled if the region name is in
        `regions` (a subset of `REGIONS`), eager otherwise. The three small functions of the FP8 FFN path follow
        `block_tail`; the fused attention merge follows `attention_output`."""
        self._norm_fn = select(_norm, "norm", regions)
        self._tail_fn = select(_block_tail, "block_tail", regions)
        self.attn._qkv_fn = select(_qkv, "qkv", regions)
        self.attn._attention_output_fn = select(_attention_output, "attention_output", regions)
        if self.attn.fused:
            self.attn._fused_attention_output_fn = select(_fused_attention_output, "attention_output", regions)
        if self.fp8:
            self._residual_norm_fn = select(_residual_norm, "block_tail", regions)
            self._residual_add_fn = select(_residual_add, "block_tail", regions)
            self._swiglu_fn = select(swiglu_zero_padding, "block_tail", regions)

    def enable_fp8(self) -> None:
        """Replace the two FFN linears with FP8 Transformer Engine linears holding the same weights."""
        if not self.fp8:
            self.ff.net[0].proj = to_te_linear(self.ff.net[0].proj)
            self.ff.net[2] = to_te_linear(self.ff.net[2])
            self.fp8 = True

    def forward(self, x: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor], grid: tuple[int, int], cache: WindowCache) -> torch.Tensor:
        # Submodules are called through .forward (skipping nn.Module.__call__): per-latent streaming at 480p / 720p
        # is bound by CPU dispatch, and this saves a few microseconds per layer.
        attn_out = self.attn.forward(self._norm_fn(x, self.norm1.weight, self.norm1.eps), rope, grid, cache)
        gate, out = self.ff.net[0].proj, self.ff.net[2]
        if self.fp8:
            hidden_states, normed = self._residual_norm_fn(x, attn_out, self.scale1, self.norm2.weight, self.norm2.eps)
            return self._residual_add_fn(hidden_states, fp8_ffn(gate, out, normed, self._swiglu_fn), self.scale2)
        return self._tail_fn(x, attn_out, self.scale1, self.norm2.weight, self.norm2.eps, gate.weight, gate.bias, out.weight, out.bias,
                           self.scale2)
