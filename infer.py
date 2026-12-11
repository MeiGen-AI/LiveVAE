#!/usr/bin/env python3
"""LiveVAE streaming inference. One JSON config defines one model (architecture + weights + runtime switches).

    python infer.py --config configs/h3.json     --input <video file or directory> --output <output directory>
    python infer.py --config configs/wan2.2.json --input <video file or directory> --output <output directory> --task encode

--task
  reconstruct (default)  video -> encoder -> decoder -> mp4, prints the PSNR of every video
  encode                 video -> latent .pt ({"latent": (1, C, T, h, w) normalized BF16 latent, "fps", "name", "source"})
  decode                 latent .pt -> mp4

Every video is streamed from start to end: ffmpeg decodes frame by frame, each frame goes into the encoder, every
finished latent goes into the decoder, and the decoded frames are piped into the ffmpeg encoder. No frame count is
needed. Trailing frames that do not fill a latent (at most 3) are dropped. Pixels are in [-1, 1]; height and width
must be multiples of 16 (the script does not resize). Outputs are clamped to [-1, 1] and written at the source
frame rate (libx264, crf 10, yuv420p). PSNR uses the BF16 input as reference and is the mean of per-frame PSNR
computed in float64.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from livevae import LiveVAE
from livevae.video import VideoWriter, probe, read_frames


def log(msg: str) -> None:
    print(f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}", flush=True)


def frame_psnr(reference: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
    """Per-frame PSNR of two (1, 3, k, H, W) clips in [-1, 1], computed in float64 on [0, 1] values
    (an MSE below 1e-10 counts as 100 dB)."""
    ref = reference[0].transpose(0, 1).to(torch.float64).add(1).div(2).clamp(0, 1)
    out = output[0].transpose(0, 1).float().clamp(-1, 1).add(1).div(2).clamp(0, 1).to(torch.float64)
    mse = (ref - out).square().mean(dim=(1, 2, 3))
    return torch.where(mse >= 1e-10, 10.0 * torch.log10(1.0 / mse.clamp_min(1e-300)), torch.full_like(mse, 100.0))


# ----------------------------------------------------------------------------------------------- tasks


def reconstruct(vae: LiveVAE, path: Path, out: Path) -> tuple[int, int, float]:
    """video -> encode_stream -> decode_stream -> mp4, with the PSNR against the input frames."""
    source, psnr = [], []

    def frames():
        for frame in read_frames(path, vae.device):
            source.append(frame)
            yield frame

    read = 0
    with VideoWriter(out, probe(path)["fps"]) as writer:
        for pixels in vae.decode_stream(vae.encode_stream(frames())):
            count = pixels.shape[2]
            psnr.append(frame_psnr(torch.cat(source[:count], dim=2), pixels))
            del source[:count]
            read += count
            writer.write(pixels)
        return read + len(source), writer.frames, float(torch.cat(psnr).mean()) if psnr else float("nan")


def encode(vae: LiveVAE, path: Path, out: Path) -> tuple[int, int]:
    """video -> encode_stream -> latent .pt"""
    read = 0

    def frames():
        nonlocal read
        for frame in read_frames(path, vae.device):
            read += 1
            yield frame

    z = torch.cat([latents.cpu() for latents in vae.encode_stream(frames())], dim=2).contiguous()
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"latent": z, "fps": probe(path)["fps"], "name": vae.name, "source": str(path)}, out)
    return read, z.shape[2]


def decode(vae: LiveVAE, path: Path, out: Path) -> tuple[int, int]:
    """latent .pt -> decode_stream -> mp4"""
    data = torch.load(path, map_location="cpu", weights_only=True)
    z, fps = (data["latent"], data.get("fps", 24.0)) if isinstance(data, dict) else (data, 24.0)
    if isinstance(data, dict) and data.get("name", vae.name) != vae.name:
        raise ValueError(f"{path} holds {data['name']} latents but the config is {vae.name}")
    with VideoWriter(out, fps) as writer:
        for pixels in vae.decode_stream(z.split(1, dim=2)):  # one latent at a time
            writer.write(pixels)
        return z.shape[2], writer.frames


def inputs(root: Path, suffix: str) -> list[Path]:
    if root.is_file():
        return [root]
    found = sorted(root.glob(f"*{suffix}"))
    if not found:
        raise FileNotFoundError(f"no *{suffix} files in {root}")
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="model config, e.g. configs/h3.json or configs/wan2.2.json")
    parser.add_argument("--input", required=True, type=Path, help="video file or directory (decode: latent .pt file or directory)")
    parser.add_argument("--output", required=True, type=Path, help="output directory")
    parser.add_argument("--task", default="reconstruct", choices=("reconstruct", "encode", "decode"))
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    parts = {"reconstruct": ("encoder", "decoder"), "encode": ("encoder",), "decode": ("decoder",)}[args.task]
    vae = LiveVAE(args.config, args.device, parts)
    for part in parts:
        model = getattr(vae, part)
        report = model.runtime_report()
        fp8 = f"{'+'.join(report['fp8_groups'])} (FFN layers {report['fp8_layers']})" if report["fp8_groups"] else "off"
        log(f"{vae.name} {part}: {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M parameters, {vae.config[part]['ckpt']}; "
            f"fused attention {'on' if report['fused_attention'] else 'off'}, FP8 {fp8}, "
            f"compiled regions {report['compile_regions'] or 'none'}{' + whole model' if report['compile_model'] else ''}")

    for path in inputs(args.input, ".pt" if args.task == "decode" else ".mp4"):
        start = time.time()
        if args.task == "reconstruct":
            read, wrote, psnr = reconstruct(vae, path, args.output / f"{path.stem}.mp4")
            log(f"{path.name}: {read} frames -> {wrote} frames, PSNR {psnr:.2f} dB ({time.time() - start:.1f} s)")
        elif args.task == "encode":
            read, latents = encode(vae, path, args.output / f"{path.stem}.pt")
            log(f"{path.name}: {read} frames -> {latents} latents ({time.time() - start:.1f} s)")
        else:
            latents, wrote = decode(vae, path, args.output / f"{path.stem}.mp4")
            log(f"{path.name}: {latents} latents -> {wrote} frames ({time.time() - start:.1f} s)")


if __name__ == "__main__":
    main()
