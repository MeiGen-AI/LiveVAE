"""Video files as frame streams, through ffmpeg pipes: `read_frames` feeds `LiveVAE.encode_stream`, and
`VideoWriter` consumes what `LiveVAE.decode_stream` yields. Needs `ffmpeg` and `ffprobe` (with libx264) on the PATH."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import torch


def probe(path: str | Path) -> dict:
    """Width, height and frame rate of the first video stream."""
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,avg_frame_rate",
                          "-of", "json", str(path)], capture_output=True, text=True, check=True).stdout
    stream = json.loads(out)["streams"][0]
    num, den = map(int, stream["avg_frame_rate"].split("/"))
    return {"width": int(stream["width"]), "height": int(stream["height"]), "fps": num / den if den else 24.0}


def read_frames(path: str | Path, device: str | torch.device = "cpu"):
    """Yield the frames of a video one by one as (1, 3, 1, H, W) BF16 tensors in [-1, 1] (rgb24 / 127.5 - 1)."""
    meta = probe(path)
    width, height = meta["width"], meta["height"]
    if width % 16 or height % 16:
        raise ValueError(f"{path}: {width}x{height} is not a multiple of 16 (crop or resize the video first)")
    size = width * height * 3
    proc = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:v:0", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
                            stdout=subprocess.PIPE)
    try:
        while len(raw := proc.stdout.read(size)) == size:
            frame = torch.from_numpy(np.frombuffer(raw, dtype=np.uint8).copy().reshape(height, width, 3))
            yield frame.permute(2, 0, 1).float().div(127.5).sub(1.0)[None, :, None].to(torch.bfloat16).to(device)
    finally:
        proc.stdout.close()
        if proc.wait():
            raise RuntimeError(f"ffmpeg failed to decode {path}")


class VideoWriter:
    """Write an mp4 chunk by chunk (libx264, crf 10, yuv420p). The video size is taken from the first chunk.

        with VideoWriter("out.mp4", fps=24) as writer:
            for frames in vae.decode_stream(latents):
                writer.write(frames)          # (1, 3, k, H, W) in [-1, 1]
    """

    def __init__(self, path: str | Path, fps: float = 24.0) -> None:
        self.path, self.fps = Path(path), fps
        self.frames = 0
        self._proc = None

    def write(self, pixels: torch.Tensor) -> None:
        if pixels.shape[0] != 1:
            raise ValueError(f"VideoWriter writes one video; got a batch of {pixels.shape[0]}")
        if self._proc is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            height, width = pixels.shape[-2:]
            self._proc = subprocess.Popen(
                ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
                 "-r", str(self.fps), "-i", "pipe:0", "-an", "-c:v", "libx264", "-crf", "10", "-pix_fmt", "yuv420p",
                 "-movflags", "+faststart", str(self.path)], stdin=subprocess.PIPE)
        frames = pixels[0].float().clamp(-1, 1).add(1).mul(127.5).round().to(torch.uint8).permute(1, 2, 3, 0).cpu().numpy()
        self._proc.stdin.write(frames.tobytes())
        self.frames += frames.shape[0]

    def close(self) -> None:
        if self._proc is not None:
            self._proc.stdin.close()
            if self._proc.wait():
                raise RuntimeError(f"ffmpeg failed to encode {self.path}")
            self._proc = None

    def __enter__(self) -> "VideoWriter":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
