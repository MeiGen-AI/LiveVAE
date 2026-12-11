"""Optional FP8 (E4M3) inference through NVIDIA Transformer Engine.

Transformer Engine is only needed when a config has an `fp8` section; this module imports without it, and
`_transformer_engine()` raises a clear installation hint the moment FP8 is actually requested. The loaded BF16
linears are replaced by weight-identical Transformer Engine linears, so the same checkpoint runs with or
without FP8.
"""
from __future__ import annotations

from contextlib import nullcontext

import torch
import torch.nn as nn
import torch.nn.functional as F


def _transformer_engine():
    try:
        import transformer_engine.pytorch as tex
    except ImportError as error:
        raise ImportError(
            "FP8 inference needs NVIDIA Transformer Engine (pip install transformer_engine[pytorch]). "
            "Use a config without an `fp8` section to run in plain BF16."
        ) from error
    return tex


def make_fp8_recipe():
    _transformer_engine()
    from transformer_engine.common.recipe import DelayedScaling, Format

    return DelayedScaling(
        fp8_format=Format.E4M3,
        amax_history_len=16,
        amax_compute_algo="max",
    )


def fp8_autocast(recipe):
    """The Transformer Engine FP8 context for `recipe`, or a null context when FP8 is off (`recipe` is None)."""
    if recipe is None:
        return nullcontext()
    return _transformer_engine().fp8_autocast(enabled=True, fp8_recipe=recipe)


def to_te_linear(linear: nn.Linear) -> nn.Module:
    """Replace a loaded nn.Linear with a weight-identical TE Linear (padded to TE's shape requirements)."""
    if linear.weight.device.type != "cuda":
        raise RuntimeError("FP8 must be enabled after moving the loaded model to CUDA")

    tex = _transformer_engine()
    original_in = linear.in_features
    original_out = linear.out_features
    padded_in = (original_in + 15) // 16 * 16
    padded_out = (original_out + 7) // 8 * 8
    converted = tex.Linear(
        padded_in,
        padded_out,
        bias=linear.bias is not None,
        params_dtype=linear.weight.dtype,
        device=linear.weight.device,
    )
    with torch.no_grad():
        converted.weight.zero_()
        converted.weight[:original_out, :original_in].copy_(linear.weight)
        converted.weight.requires_grad_(linear.weight.requires_grad)
        if linear.bias is not None:
            converted.bias.zero_()
            converted.bias[:original_out].copy_(linear.bias)
            converted.bias.requires_grad_(linear.bias.requires_grad)
    converted._livevae_in_features = original_in
    converted._livevae_out_features = original_out
    converted._livevae_first_microbatch = True
    converted.train(linear.training)
    return converted


def _call_te_linear(linear: nn.Module, x: torch.Tensor) -> torch.Tensor:
    y = linear(x, is_first_microbatch=linear._livevae_first_microbatch)
    linear._livevae_first_microbatch = False
    return y


def swiglu_zero_padding(projected: torch.Tensor, valid_rows: int) -> torch.Tensor:
    """SwiGLU activation that zeroes the rows TE's row padding added."""
    inner, gate = projected.chunk(2, dim=-1)
    activated = inner * F.silu(gate)
    rows = torch.arange(projected.shape[0], device=projected.device).unsqueeze(1)
    return torch.where(rows < valid_rows, activated, 0)


def fp8_linear(linear: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Run a converted TE Linear with transparent M/K padding."""
    original_out = linear._livevae_out_features
    shape = x.shape
    rows = x.numel() // shape[-1]
    x = x.reshape(rows, shape[-1])
    if shape[-1] < linear.in_features:
        x = F.pad(x, (0, linear.in_features - shape[-1]))
    padded_rows = (rows + 7) // 8 * 8
    if rows < padded_rows:
        x = F.pad(x, (0, 0, 0, padded_rows - rows))
    y = _call_te_linear(linear, x)[:rows, :original_out]
    return y.reshape(*shape[:-1], original_out)


def fp8_ffn(gate: nn.Module, out: nn.Module, x: torch.Tensor, activation=None) -> torch.Tensor:
    """Run both FP8 FFN GEMMs with one shared row-padding allocation.

    ``activation``: the implementation of ``swiglu_zero_padding`` to use (eager or compiled, bound by
    ``CausalWindowBlock.bind_regions``); None means the eager one."""
    shape = x.shape
    rows = x.numel() // shape[-1]
    x = x.reshape(rows, shape[-1])
    if shape[-1] < gate.in_features:
        x = F.pad(x, (0, gate.in_features - shape[-1]))
    padded_rows = (rows + 7) // 8 * 8
    if rows < padded_rows:
        x = F.pad(x, (0, 0, 0, padded_rows - rows))
    activated = (activation or swiglu_zero_padding)(_call_te_linear(gate, x), rows)
    if activated.shape[-1] < out.in_features:
        activated = F.pad(activated, (0, out.in_features - activated.shape[-1]))
    y = _call_te_linear(out, activated)[:rows, :out._livevae_out_features]
    return y.reshape(*shape[:-1], out._livevae_out_features)
