"""`LiveVAE`: the main inference entry point. One object is one model (one JSON config), loaded on construction,
with streaming encode and decode. `load_config` / `load_model` below are the loading steps it is built from,
usable on their own."""
from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Iterable, Iterator

import torch
from safetensors.torch import load_file

from .causal_window import as_regions
from .model import LiveVAEDecoder, LiveVAEEncoder, apply_switches, latent_span

REPO_ROOT = Path(__file__).resolve().parents[1]
DTYPES = {"bf16": torch.bfloat16}
CLASSES = {"encoder": LiveVAEEncoder, "decoder": LiveVAEDecoder}
PARTS = ("encoder", "decoder")
RUNTIME_KEYS = ("ckpt", "fp8")  # keys of the encoder / decoder sections that are not constructor arguments


# ----------------------------------------------------------------------------------------------- loading


def load_config(path: str | Path) -> dict:
    """Read a config. A relative path is looked up in the working directory first, then in the repository root."""
    path = Path(path).expanduser()
    if not path.is_absolute() and not path.is_file():
        path = REPO_ROOT / path
    cfg = json.loads(path.read_text())
    if cfg["runtime"]["dtype"] not in DTYPES:
        raise ValueError(f"{path}: runtime.dtype must be one of {tuple(DTYPES)}")
    return cfg


def resolve_checkpoint(ckpt: str | Path) -> Path:
    """Relative checkpoint paths are resolved against the repository root, not the working directory."""
    path = Path(ckpt).expanduser()
    path = path if path.is_absolute() else REPO_ROOT / path
    if not path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {path} (see the Weights section of the README)")
    return path


def parse_runtime(runtime: dict) -> tuple[frozenset[str], bool]:
    """The `runtime` section of a config -> (regions to compile, whether to compile the whole model on top).

    `compile_policy`: "local" (default) compiles the regions in `compile_regions` (all four when absent),
    "global" adds one top-level `nn.Module.compile`, and null disables torch.compile entirely.
    """
    policy = runtime.get("compile_policy", "local")
    if policy not in ("local", "global", None):
        raise ValueError(f"runtime.compile_policy must be \"local\", \"global\" or null, got {policy!r}")
    if policy is None:
        if "compile_regions" in runtime:
            raise ValueError("runtime.compile_regions has no effect when runtime.compile_policy is null")
        return frozenset(), False
    return as_regions(runtime.get("compile_regions", ("norm", "qkv", "attention_output", "block_tail"))), policy == "global"


def load_model(cfg: dict | str | Path, part: str, device: str | torch.device = "cuda") -> torch.nn.Module:
    """Build the `part` ("encoder" / "decoder") of a config: construct the class, load the weights strictly, move
    to `device` in the configured dtype, and apply the inference switches of the config."""
    if not isinstance(cfg, dict):
        cfg = load_config(cfg)
    section, runtime = cfg[part], cfg["runtime"]
    arch = {key: value for key, value in section.items() if key not in RUNTIME_KEYS}
    model = CLASSES[part](**cfg["latent"], **cfg["geometry"], **cfg["rope"], **arch, backend=runtime.get("backend", "auto"))
    model.load_state_dict(load_file(resolve_checkpoint(section["ckpt"])), strict=True)
    model = model.to(device=device, dtype=DTYPES[runtime["dtype"]]).eval().requires_grad_(False)
    fp8 = section.get("fp8")
    if fp8 and "layers" not in fp8:
        raise ValueError(f"{part}.fp8 must list the FFN layers to run in FP8, e.g. \"layers\": [0, 1, ..., {len(model.transformer_blocks) - 1}]")
    compile_regions, compile_model = parse_runtime(runtime)
    apply_switches(
        model,
        fused_attention=bool(runtime.get("fused_attention", False)),
        fp8_groups=fp8["groups"] if fp8 else (),
        fp8_layers=fp8["layers"] if fp8 else (),
        compile_regions=compile_regions,
        compile_model=compile_model,
    )
    if runtime.get("fused_attention") and not model.runtime_report()["fused_attention"]:
        warnings.warn("fused attention needs a Hopper GPU (H100 / H800); using the standard NATTEN path on this device",
                      stacklevel=2)
    return model


# ----------------------------------------------------------------------------------------------- the public interface


class LiveVAE:
    """A streaming video VAE working in the latent space of its base diffusion model.

        vae = LiveVAE("configs/h3.json", device="cuda:0")
        for latents in vae.encode_stream(frame_chunks): ...
        for frames in vae.decode_stream(latent_chunks): ...

    Tensors:
        pixels   (B, 3, T, H, W) in [-1, 1]; H and W multiples of `spatial_factor` (16).
        latents  (B, latent_channels, T', H/16, W/16), normalized: the space the diffusion model denoises in, so
                 they are exchanged with a generation pipeline as they are, without any mean / std scaling.
                 The encoder returns the posterior mean (no sampling).
    Inputs of any floating dtype are accepted; outputs are BF16. Decoded pixels are not clamped: clamp to [-1, 1]
    before converting to 8-bit (`livevae.video.VideoWriter` does).

    Both streams take any iterable (a list, a generator, a sampler that yields latents as it produces them) and
    are generators themselves: output is produced as soon as its input has arrived. Each stream is one video; the
    model state is reset when a stream starts and when it ends. One `LiveVAE` runs one encode stream and one
    decode stream at a time; videos of the same resolution can share the batch dimension.

    `parts` selects what to load: `("decoder",)` is enough for generation, `("encoder",)` for encoding only.
    The underlying stateful modules are available as `vae.encoder` / `vae.decoder` (see `decode_stream`).
    """

    def __init__(self, config: str | Path | dict, device: str | torch.device = "cuda", parts: Iterable[str] = PARTS) -> None:
        parts = tuple(parts)
        if not parts or set(parts) - set(PARTS):
            raise ValueError(f"parts must be a non-empty subset of {PARTS}, got {parts}")
        self.config = config if isinstance(config, dict) else load_config(config)
        self.device = torch.device(device)
        self.encoder = load_model(self.config, "encoder", self.device) if "encoder" in parts else None
        self.decoder = load_model(self.config, "decoder", self.device) if "decoder" in parts else None
        self.name: str = self.config["name"]
        self.dtype = DTYPES[self.config["runtime"]["dtype"]]
        self.latent_channels: int = self.config["latent"]["latent_channels"]
        geometry = self.config["geometry"]
        self.spatial_factor: int = geometry["patch_size"]
        self._frames_per_latent = tuple(int(f) for f in geometry["frames_per_latent"])
        self._repeat = bool(geometry["frames_per_latent_repeat"])

    # ------------------------------------------------------------------ streaming encode / decode

    @torch.inference_mode()
    def encode_stream(self, frames: Iterable[torch.Tensor]) -> Iterator[torch.Tensor]:
        """Encode one video given as chunks of frames.

        frames: iterable of (B, 3, k, H, W) pixel chunks in [-1, 1]; k is free and may differ per chunk (single
            frames, groups of frames, or the whole video as one chunk all give the same latents).
        Yields (B, latent_channels, m, H/16, W/16) with m >= 1, each time the frames received so far complete
        new latents. Frames left over at the end that do not fill a latent are dropped; use `valid_num_frames`
        to avoid that.
        """
        encoder = self._part("encoder")
        encoder.reset()
        try:
            for chunk in frames:
                latents = encoder(chunk.to(self.device))
                if latents.shape[2]:
                    yield latents
        finally:
            encoder.reset()

    @torch.inference_mode()
    def decode_stream(self, latents: Iterable[torch.Tensor]) -> Iterator[torch.Tensor]:
        """Decode one video given as chunks of latents.

        latents: iterable of (B, latent_channels, m, h, w) normalized latent chunks, in temporal order; m is free
            (one latent at a time, as a sampler produces them, or all latents as one chunk).
        Yields (B, 3, k, 16h, 16w) pixels in [-1, 1] for each chunk: exactly the frames those latents cover.

        When the latents arrive through a callback rather than an iterator, drive the decoder directly:
        `vae.decoder.reset()` once per video, then `frames = vae.decoder(latent)` for every latent.
        """
        decoder = self._part("decoder")
        decoder.reset()
        try:
            for chunk in latents:
                if chunk.shape[2]:
                    yield decoder(chunk.to(self.device))
        finally:
            decoder.reset()

    # ------------------------------------------------------------------ frames <-> latents

    def num_frames(self, num_latents: int) -> int:
        """Number of frames covered by the first `num_latents` latents of a video."""
        return sum(latent_span(self._frames_per_latent, self._repeat, index) for index in range(num_latents))

    def num_latents(self, num_frames: int) -> int:
        """Number of latents that `num_frames` frames encode to (trailing frames that do not fill a latent are
        not counted)."""
        count = covered = 0
        while covered + latent_span(self._frames_per_latent, self._repeat, count) <= num_frames:
            covered += latent_span(self._frames_per_latent, self._repeat, count)
            count += 1
        return count

    def valid_num_frames(self, num_frames: int) -> int:
        """The largest frame count <= `num_frames` that encodes without dropping frames."""
        return self.num_frames(self.num_latents(num_frames))

    def _part(self, part: str):
        model = getattr(self, part)
        if model is None:
            raise RuntimeError(f"this LiveVAE was created without its {part}; pass parts=(..., \"{part}\")")
        return model

    def __repr__(self) -> str:
        loaded = [part for part in PARTS if getattr(self, part) is not None]
        return f"LiveVAE(name={self.name!r}, parts={loaded}, device={str(self.device)!r})"
