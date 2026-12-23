<h1 align="center">LiveVAE: Causal Window Attention Makes Efficient Streaming Video VAE</h1>

<p align="center">
  <a href="https://ddxsg24.github.io/">Jiachen An</a><sup>1,2,4,*</sup> ·
  <a href="https://sijeh.github.io/">Sijie Zhao</a><sup>2,*</sup> ·
  <a href="https://github.com/lile839">Le Li</a><sup>2,*</sup> ·
  <a href="https://kumapowerliu.github.io/">Hongyu Liu</a><sup>2,3</sup> ·
  <a href="https://huai-chang.github.io/">Zhiyuan Li</a><sup>1,2,4</sup> ·
  <a href="https://tianyu-yang.com/">Tianyu Yang</a><sup>2</sup><br>
  <a href="https://scholar.google.com/citations?user=28FH5F0AAAAJ">Xiaoyu Kong</a><sup>2</sup> ·
  <a href="https://scholar.google.com/citations?user=ZEAfy1QAAAAJ">Xunliang Cai</a><sup>2</sup> ·
  <a href="https://auto202603.github.io/">Yong Zhang</a><sup>2,‡</sup> ·
  <a href="https://cmpun.github.io/">Chi-Man Pun</a><sup>4,†</sup> ·
  <a href="https://scholar.google.com/citations?user=JXV5yrZxj5MC">Xiaoming Wei</a><sup>2,†</sup> ·
  <a href="https://vinthony.github.io/academic/">Xiaodong Cun</a><sup>1,†</sup>
</p>

<p align="center">
  <sup>1</sup>GVC Lab, Great Bay University &nbsp; <sup>2</sup>Meituan &nbsp;
  <sup>3</sup>The Hong Kong University of Science and Technology &nbsp; <sup>4</sup>University of Macau<br>
  <sup>*</sup>Equal contribution &nbsp; <sup>†</sup>Corresponding authors &nbsp; <sup>‡</sup>Project lead
</p>

<p align="center">
  <a href="https://livevae.github.io/"><b>Project page</b></a> ·
  <a href="https://arxiv.org/abs/2611.34912"><b>Paper</b></a> ·
  <a href="https://huggingface.co/MeiGen-AI/LiveVAE"><b>Models</b></a>
</p>

<p align="center">
  <img src="assets/teaser.jpg" width="100%" alt="Speed and PSNR at 720p, reconstruction close-ups, and reference to video generation, in the MiniMax-H3 latent space">
</p>

LiveVAE is a streaming video VAE: an encoder and a decoder built on causal window attention. It is distilled from a
pretrained video VAE and keeps that VAE's latent space, so it replaces the original encoder and decoder directly,
with no change to the diffusion model.

In the MiniMax-H3 latent space, on one NVIDIA H100:

- **5.2–6.2× faster encoding** than the official VAE.
- **3.0–3.3× faster decoding**, with higher PSNR.
- **Up to 13.4× faster end to end** with our inference optimizations, at almost no quality loss.
- **Half the memory**: 4.4 GB against 8.8 GB at 480p, and 14.1 GB at 2160p.
- **Trained at 480p and 720p, runs up to 2160p** without finetuning, with higher PSNR than the official VAE at every
  resolution.

**Contents:** [Method](#method) · [Speed](#speed) · [Results](#results) · [Installation](#installation) ·
[Weights](#weights) · [Demo](#demo) · [Command line](#command-line) · [Python API](#python-api) ·
[Generation pipelines](#using-livevae-in-a-generation-pipeline) · [FP8](#fp8) · [Limitations](#limitations) · [Citation](#citation)

## Why a window is enough

Existing video VAEs and their fast variants rely on heavy convolutions or full frame attention. We measured the
effective receptive fields of the pretrained MiniMax-H3 and Wan2.2 VAEs and found that both encoding and decoding
depend almost entirely on spatial and temporal neighbors:

- A **7 × 7** spatial window holds 95–100% of the influence on a latent.
- The current and previous latent frames (**T = 2**) hold 71–99% of it.

<p align="center">
  <img src="assets/motivation.png" width="88%" alt="Effective receptive field maps of the MiniMax-H3 and Wan2.2 encoders and decoders, and the share of influence inside spatial and temporal windows">
</p>

## Method

<p align="center">
  <img src="assets/method_overview.png" width="100%" alt="Streaming encoder and decoder, causal window attention, the three training stages, and streaming inference">
</p>

- **Streaming encoder and decoder (a).** Both are transformers made of causal window attention (CWA) blocks between
  a patchify and an unpatchify layer. The encoder output is normalized with the latent statistics of the pretrained
  VAE.
- **Causal window attention (b).** A query in frame *t* attends to the 7 × 7 window around it in frame *t* and to
  the same window in frame *t* − 1. Later frames are masked. This cuts the compute per frame and fixes how far back
  the model looks.
- **Training (c).** Three stages keep the pretrained latent space:
  1. *Encoder distillation.* The streaming encoder learns to match the latents of the pretrained encoder (L2 + KL),
     with a reconstruction loss (L1 + LPIPS) through the frozen pretrained decoder.
  2. *Decoder distillation.* The streaming decoder learns to reconstruct video from the latents of the frozen
     pretrained encoder (L1 + LPIPS).
  3. *Joint finetuning.* Both are trained together with the same losses plus a GAN loss.
- **Streaming inference (d).** Each frame computes its keys and values once and stores them in a one frame KV cache.
  The next frame reads them from the cache, so memory stays constant however long the video is. The encoder and the
  decoder each keep their own cache.

On top of this, LiveVAE-Opt adds three inference optimizations: fused attention kernels, region-wise compilation and
an FP8 feedforward path trained with quantization-aware training.

## Speed

End to end time at 720p on one NVIDIA H100 with batch size 1, as the median latency after warm up. Clips have 22
frames (21 for Wan2.2). Decoder only methods keep the official encoder, so their speedup includes the official
encoder time.

**MiniMax-H3 latent space**

| Method | Replaces | Encoder (ms) | Decoder (ms) | Speedup | PSNR (dB) |
|---|---|---:|---:|---:|---:|
| MiniMax-H3 (official) | — | 1453.5 | 1010.6 | 1.0× | 34.31 |
| TAEH3 | Encoder + decoder | 15.4 | 20.3 | 69.0× | 28.72 |
| LightVAE-Lite | Encoder + decoder | 789.5 | 341.3 | 2.2× | 31.05 |
| LynnReal-Omni | Decoder only | — | 659.5 | 1.2× | 34.43 |
| Solar-X | Decoder only | — | 619.7 | 1.2× | 32.93 |
| StreamRender-H3 | Decoder only | — | 647.0 | 1.2× | 33.13 |
| **LiveVAE** | Encoder + decoder | 234.3 | 303.4 | **4.6×** | **34.74** |
| **LiveVAE-Opt** | Encoder + decoder | 92.5 | 126.7 | **11.2×** | **34.74** |

**Wan2.2 latent space**

| Method | Replaces | Encoder (ms) | Decoder (ms) | Speedup | PSNR (dB) |
|---|---|---:|---:|---:|---:|
| Wan2.2 (official) | — | 382.8 | 1264.2 | 1.0× | 37.66 |
| TAEW2.2 | Encoder + decoder | 17.9 | 22.8 | 40.5× | 31.49 |
| TAEW2.2-Super | Encoder + decoder | 18.0 | 46.8 | 25.4× | 32.89 |
| LightTAE | Encoder + decoder | 18.4 | 23.2 | 39.6× | 28.88 |
| LightVAE-Lite | Decoder only | — | 438.5 | 2.0× | 34.28 |
| LightVAE-Pro | Decoder only | — | 786.2 | 1.4× | 36.91 |
| Turbo-VAED | Decoder only | — | 708.7 | 1.5× | 34.37 |
| **LiveVAE** | Encoder + decoder | 261.5 | 254.9 | **3.2×** | 36.24 |

The 480p, 1080p and 2160p numbers are on the [project page](https://livevae.github.io/#speed) and in Table 1 of the
[paper](https://arxiv.org/abs/2611.34912). The 13.4× speedup of
LiveVAE-Opt is measured at 1080p.

## Results

These are short previews. The [project page](https://livevae.github.io/#results) plays every comparison at full
quality.

**Reconstruction** (MiniMax-H3 latent space). Top: ground truth and LiveVAE, with the zoomed region marked. Bottom,
left to right: ground truth, MiniMax-H3, TAEH3, LightVAE-Lite, LynnReal-Omni, Solar-X, StreamRender-H3, LiveVAE.

<p align="center">
  <img src="assets/recon_h3_text.gif" width="100%" alt="Reconstruction of small text: ground truth and LiveVAE in full, and a zoomed region for eight methods">
</p>

**Reference to video.** Left to right: reference image, code video, generation decoded by the MiniMax-H3 VAE, the
same latents decoded by LiveVAE.

<p align="center">
  <img src="assets/r2v_architectural_cinematics_01.gif" width="100%" alt="Reference to video: reference image, code video, MiniMax-H3 decode, LiveVAE decode">
</p>

**Text to video.** The same latents decoded by the MiniMax-H3 VAE (left) and by LiveVAE (right).

<p align="center">
  <img src="assets/t2v_h3_fox.gif" width="100%" alt="Text to video: MiniMax-H3 decode and LiveVAE decode of the same latents">
</p>

**Generation quality.** Swapping in LiveVAE leaves generation scores close to the official VAE. Text to video
uses frozen few-step DiTs (3-step FastWan2.2-TI2V-5B, 4-step MiniMax-H3 Turbo LoRA) on VBench-2.0, where LiveVAE
replaces the decoder; reference to video uses MiniMax-H3 on CodeVideoBench, where LiveVAE replaces both the encoder
and the decoder.

| Task (benchmark) | Base model | Official VAE | LiveVAE |
|---|---|---:|---:|
| Text to video (VBench-2.0 total) | Wan2.2 | 0.582 | 0.581 |
| Text to video (VBench-2.0 total) | MiniMax-H3 | 0.680 | 0.665 |
| Reference to video (CodeVideoBench total) | MiniMax-H3 | 84.1 | 84.0 |

The per-dimension scores are in Table 2 of the [paper](https://arxiv.org/abs/2611.34912).

## Installation

Models and configs in this repository:

| Base model | Config | Latent | Encoder / decoder |
|---|---|---|---|
| MiniMax-H3 | `configs/h3.json` (BF16), `configs/h3_fp8.json` (FP8) | 24 channels, 16x spatial, 4x temporal | 12 layers x 2048 / 12 layers x 2560 |
| Wan2.2 (TI2V-5B) | `configs/wan2.2.json` | 48 channels, 16x spatial, 4x temporal | 12 layers x 2560 / 12 layers x 2496 |

<details>
<summary>Repository layout</summary>

```
LiveVAE/
├── infer.py              command-line tool (reconstruct / encode / decode)
├── demo/                 two sample clips (UltraVideo): 4K, and a one-minute stream
├── configs/              one JSON per model
├── checkpoints/          model weights (not in git, see "Weights")
├── pyproject.toml        dependencies (uv)
├── uv.lock
└── livevae/
    ├── vae.py            LiveVAE (the public interface: encode_stream / decode_stream) + config and weight loading
    ├── model.py          LiveVAEEncoder and LiveVAEDecoder, with their patchify / RoPE pieces
    ├── causal_window.py  causal window attention, K/V cache, transformer block, torch.compile regions
    ├── fused_attention.py  fused Triton attention kernels for the 2x7x7 window (Hopper GPUs)
    ├── fp8.py            optional FP8 execution through Transformer Engine
    └── video.py          video files as frame streams (ffmpeg)
```

</details>

### Requirements

- Linux x86-64 with an NVIDIA GPU and a CUDA 12 driver. The model runs in BF16.
- The fast path (fused attention kernels) needs a Hopper GPU (H100 / H800). On any other GPU the code falls back
  to the standard NATTEN kernels automatically, which is slower.
- `ffmpeg` and `ffprobe` with libx264 on the `PATH` (used by `infer.py` for video IO).
- FP8 (`configs/h3_fp8.json`) additionally needs NVIDIA Transformer Engine and a GPU with FP8 support (Hopper or newer).

The Python environment is managed with [uv](https://docs.astral.sh/uv/). `pyproject.toml` declares the
dependencies and `uv.lock` pins every package:

| Package | Version |
|---|---|
| PyTorch / torchvision | 2.7.1 / 0.22.1, CUDA 12.6 build |
| NATTEN | 0.21.0 (`0.21.0+torch270cu126`) |
| Triton | 3.3.1 |
| Transformer Engine (optional, `fp8` extra) | 2.8.0 |

NATTEN must be exactly 0.21.0: the code calls NATTEN's Hopper kernel directly, and that internal interface is not
stable across releases.

### Environment setup

```bash
# 1. Install uv (skip if `uv --version` works)
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. Get the code
git clone https://github.com/MeiGen-AI/LiveVAE.git
cd LiveVAE

# 3. Create the environment in .venv from uv.lock
uv sync

# 4. ffmpeg with libx264 (skip if `ffmpeg -version` already works), for example:
conda install -c conda-forge ffmpeg     # or: sudo apt install ffmpeg
```

`uv sync` downloads a compatible Python if needed, PyTorch from the CUDA 12.6 wheel index and the matching pre-built NATTEN
wheel from <https://whl.natten.org>. Run everything through `uv run`, or activate the environment once with
`source .venv/bin/activate` and use plain `python`.

This is everything `configs/h3.json` and `configs/wan2.2.json` need.

**FP8 (optional, for `configs/h3_fp8.json`).** Transformer Engine's PyTorch extension has no pre-built wheel: it
is compiled on your machine against the installed PyTorch, which takes about ten minutes and needs

- a C++20 compiler (tested with g++ 12; for example `conda install -c conda-forge gxx_linux-64=12`),
- the CUDA toolkit headers (`nvcc` installed, typically under `/usr/local/cuda`),
- the cuDNN and NCCL headers, which already ship inside the environment created by `uv sync`.

```bash
uv sync                                               # first, so that PyTorch and its NVIDIA packages exist
NV=$(ls -d $PWD/.venv/lib/python3*/site-packages/nvidia)
export CPATH="$(ls -d $NV/*/include | tr '\n' ':')${CUDA_HOME:-/usr/local/cuda}/include"
export LIBRARY_PATH="$(ls -d $NV/*/lib | tr '\n' ':')${CUDA_HOME:-/usr/local/cuda}/lib64"
export CC=gcc CXX=g++                                 # point these at the C++20 compiler
uv sync --extra fp8
uv run python -c "import transformer_engine.pytorch; print('Transformer Engine OK')"
```

Check the installation:

```bash
uv run python -c "
import torch, natten, triton
print('torch', torch.__version__, '| natten', natten.__version__, '| triton', triton.__version__)
print('GPU:', torch.cuda.get_device_name(0), '| capability', torch.cuda.get_device_capability(0))
import livevae; print('livevae OK')
"
ffmpeg -version | head -1
```

A compute capability of `(9, 0)` means the fused attention kernels will be used.

## Weights

The weights are on Hugging Face at [MeiGen-AI/LiveVAE](https://huggingface.co/MeiGen-AI/LiveVAE): three models, each an
encoder and a decoder in BF16 safetensors, 13 GB in total.

### Download

Run this from the repository root. It puts the weights in `checkpoints/`, which is where the configs look for them:

```bash
uvx --from huggingface_hub hf download MeiGen-AI/LiveVAE --local-dir checkpoints
```

To get one model only, add `--include "h3/*"` (or `"h3_fp8/*"`, `"wan2.2/*"`). The result is:

```
LiveVAE/
└── checkpoints/
    ├── h3/                          MiniMax-H3, BF16
    │   ├── encoder.safetensors      1.5 GB
    │   ├── decoder.safetensors      2.4 GB
    │   └── LICENSE, NOTICE          MiniMax H3 Community License
    ├── h3_fp8/                      MiniMax-H3, fine-tuned for FP8
    │   ├── encoder.safetensors      1.5 GB
    │   ├── decoder.safetensors      2.4 GB
    │   └── LICENSE, NOTICE          MiniMax H3 Community License
    └── wan2.2/                      Wan2.2 (TI2V-5B), BF16
        ├── encoder.safetensors      2.4 GB
        └── decoder.safetensors      2.2 GB
```

### Which weights go with which config

You never pass a weight file on the command line: you pick a config, and the config names its weights.

| Config | Loads | Use it for |
|---|---|---|
| `configs/h3.json` | `checkpoints/h3/encoder.safetensors`, `checkpoints/h3/decoder.safetensors` | MiniMax-H3 latents, BF16. The default. |
| `configs/h3_fp8.json` | `checkpoints/h3_fp8/encoder.safetensors`, `checkpoints/h3_fp8/decoder.safetensors` | MiniMax-H3 latents with FP8 FFNs, faster from 1080p up. Needs Transformer Engine. |
| `configs/wan2.2.json` | `checkpoints/wan2.2/encoder.safetensors`, `checkpoints/wan2.2/decoder.safetensors` | Wan2.2 latents, BF16. |

```bash
# Command line: the config decides which weights are loaded
uv run python infer.py --config configs/h3.json     --input demo --output outputs/h3
uv run python infer.py --config configs/h3_fp8.json --input demo --output outputs/h3_fp8
uv run python infer.py --config configs/wan2.2.json --input demo --output outputs/wan2.2
```

```python
# Python: the same
from livevae import LiveVAE
vae = LiveVAE("configs/h3.json", device="cuda:0")                       # loads h3/encoder + h3/decoder
vae = LiveVAE("configs/h3.json", device="cuda:0", parts=("decoder",))   # loads h3/decoder only
```

A task that needs only one half loads only that file: `--task encode` reads the encoder, `--task decode` and
`parts=("decoder",)` the decoder. So for decoding generated video, `--include "h3/decoder.safetensors"` is enough.

`h3/` and `h3_fp8/` are two different sets of weights and are not interchangeable: FP8 is lossy, and `h3_fp8/` was
trained for exactly the FP8 layers in `configs/h3_fp8.json` (see [FP8](#fp8)). Each config already points at its
own set; keep them paired.

### Keeping the weights somewhere else

The `ckpt` paths in the configs are relative to the repository root, not to the working directory, so the commands
work from anywhere as long as the files are in `checkpoints/`. To store them elsewhere, either link the folder:

```bash
ln -s /data/livevae-checkpoints checkpoints
```

or download with `--local-dir /data/livevae-checkpoints` and change the two `ckpt` entries of the config to absolute
paths:

```json
"encoder": { "ckpt": "/data/livevae-checkpoints/h3/encoder.safetensors", "...": "..." },
"decoder": { "ckpt": "/data/livevae-checkpoints/h3/decoder.safetensors", "...": "..." }
```

Weights are loaded strictly: a missing file, or a file that belongs to another config, fails at load time with an
error naming the file.

## Demo

`demo/` holds two different clips from the UltraVideo dataset — different content and different frame counts,
chosen as the two extremes the streaming design has to cover:

- `demo/3840x2160_22f.mp4` — 22 frames of 4K: the largest frame size.
- `demo/832x480_1433f.mp4` — a one-minute 480p night aerial, 1433 frames: a long stream. State is a fixed-size
  K/V cache, so memory does not grow with duration.

One command runs both through the full pipeline — streaming encode to latents, streaming decode back to pixels —
writes the reconstructions to `outputs/demo/` and prints the PSNR against the input:

```bash
uv run python infer.py --config configs/h3.json --input demo --output outputs/demo
```

Reconstruction PSNR of the demo clips (dB, measured on an H100):

| Clip | Frames | `h3.json` | `h3_fp8.json` | `wan2.2.json` |
|---|---:|---:|---:|---:|
| `demo/3840x2160_22f.mp4` | 22 | 36.13 | 35.97 | 37.47 |
| `demo/832x480_1433f.mp4` | 1433 | 30.54 | 30.49 | 29.21 |

1433 frames satisfy both models' grouping (17n + 5 and 4n + 1 at once), so the long clip reconstructs without
dropping a frame; the 22-frame clip loses its last frame under Wan2.2 (its frame counts are 4n + 1). The first
clip at each resolution includes torch.compile / Triton warm-up for that shape, so per-clip timings in a fresh
process are not representative; see [Benchmarks per config](#benchmarks-per-config) for benchmarked speed.

## Command line

`infer.py` wraps the same streams for files:

```bash
# Reconstruct: video -> encoder -> decoder -> mp4, prints the PSNR of each video
uv run python infer.py --config configs/h3.json     --input path/to/videos --output outputs/h3
uv run python infer.py --config configs/wan2.2.json --input path/to/video.mp4 --output outputs/wan2.2

# Encode: video -> latent .pt
uv run python infer.py --config configs/h3.json --input path/to/videos --output outputs/latents --task encode

# Decode: latent .pt -> mp4
uv run python infer.py --config configs/h3.json --input outputs/latents --output outputs/decoded --task decode
```

| Argument | Meaning |
|---|---|
| `--config` | Model config: `configs/h3.json`, `configs/h3_fp8.json` or `configs/wan2.2.json` |
| `--input` | An `.mp4` file or a directory of them; for `decode`, a latent `.pt` file or directory |
| `--output` | Output directory; one file per input, with the same stem |
| `--task` | `reconstruct` (default), `encode` or `decode` |
| `--device` | CUDA device, default `cuda:0` |

- Videos are streamed frame by frame, so there is no frame-count limit. Height and width must be multiples of 16;
  the script does not resize or crop.
- Output videos are written with libx264, crf 10, yuv420p, at the source frame rate.
- A latent file holds `{"latent": (1, C, T', H/16, W/16) BF16 tensor, "fps", "name", "source"}`.
- The first video at each resolution is slower because torch.compile and Triton compile for that shape.

## Python API

`LiveVAE` is the interface: one object is one model, and encoding and decoding are streams.

```python
from livevae import LiveVAE

vae = LiveVAE("configs/h3.json", device="cuda:0")                       # encoder + decoder
vae = LiveVAE("configs/h3.json", device="cuda:0", parts=("decoder",))   # decoder only, enough for generation

for latents in vae.encode_stream(frame_chunks):    # frame_chunks: iterable of (B, 3, k, H, W) in [-1, 1]
    ...                                            # latents: (B, C, m, H/16, W/16), as soon as they are complete

for frames in vae.decode_stream(latent_chunks):    # latent_chunks: iterable of (B, C, m, H/16, W/16)
    ...                                            # frames: (B, 3, k, H, W), the frames those latents cover
```

| Tensor | Shape | Values |
|---|---|---|
| pixels | `(B, 3, T, H, W)`, H and W multiples of 16 | `[-1, 1]`; decoded pixels are not clamped |
| latents | `(B, C, T', H/16, W/16)`, C = 24 (H3) or 48 (Wan2.2) | normalized, i.e. the space the diffusion model denoises in |

- **Streams in, streams out.** Both methods take any iterable (a list, a generator, a sampler that yields latents as
  it makes them) and are generators: output appears as soon as its input has arrived. Chunk sizes are free and do
  not change the result. If you already hold a whole clip, pass it as a one-element list:
  `vae.decode_stream([latents])`.
- **One stream is one video.** The model state (K/V caches) is reset when a stream starts and when it ends, so there
  is nothing to reset by hand. One `LiveVAE` runs one encode stream and one decode stream at a time; several
  videos of the same resolution can share the batch dimension.
- **Latents are exchanged as they are.** They are already normalized with the base model's latent statistics, so do
  not apply the `latents_mean` / `latents_std` scaling a pipeline does around its own VAE. The encoder returns the
  posterior mean (no sampling).
- Inputs of any floating dtype are accepted; outputs are BF16.

Frame counts follow the base model. Trailing frames that do not fill a latent are dropped, so round first:

```python
vae.num_latents(num_frames)        # H3: 22 -> 7, 124 -> 37      Wan2.2: 21 -> 6, 121 -> 31
vae.num_frames(num_latents)        # H3: 7 -> 22                 Wan2.2: 6 -> 21
vae.valid_num_frames(num_frames)   # largest count <= num_frames that drops nothing (Wan2.2: 4n + 1)
```

H3 groups frames as 1, 4, 4, 4, 4 and repeats (17 frames per 5 latents); Wan2.2 as 1, 4, 4, 4, ... A single image
is one frame and one latent in both.

`livevae.video` connects the streams to video files:

```python
from livevae.video import VideoWriter, read_frames

with VideoWriter("reconstruction.mp4", fps=24) as writer:
    for frames in vae.decode_stream(vae.encode_stream(read_frames("input.mp4", vae.device))):
        writer.write(frames)
```

## Using LiveVAE in a generation pipeline

LiveVAE replaces the base model's VAE at the two points where a pipeline touches pixels.

**Decoding generated video (text-to-video and every other mode).** Stop the pipeline before its own VAE decode,
take the latents the transformer denoised, and decode them with `decode_stream`. With diffusers and Wan2.2:

```python
latents = pipe(prompt=prompt, num_frames=vae.valid_num_frames(121), output_type="latent").frames
with VideoWriter("video.mp4", fps=24) as writer:
    for frames in vae.decode_stream(latents.split(1, dim=2)):
        writer.write(frames)
```

For MiniMax-H3 the hand-over is the same tensor: the normalized `(B, 24, T', H/16, W/16)` latents, taken before the pipeline's video decode step.

**Streaming generation.** When the sampler produces latents over time, pass it to `decode_stream` as a generator
and frames come out while generation is still running. If the sampler calls you back instead, drive the decoder
directly; this is exactly what `decode_stream` does internally:

```python
vae.decoder.reset()                        # once per video
def on_latent(latent):                     # (B, C, 1, h, w), in temporal order
    with torch.inference_mode():
        return vae.decoder(latent)         # the frames this latent covers
```

**Conditioning (image-to-video, reference video, first frame).** Encode the condition with `encode_stream` and
hand the latents to the pipeline in place of its own VAE encoding, without further normalization. A single image
is a one-frame video:

```python
image = image[:, :, None]                                   # (B, 3, H, W) -> (B, 3, 1, H, W), in [-1, 1]
condition = next(vae.encode_stream([image]))                # (B, C, 1, H/16, W/16)
```

Two things differ from the original H3 VAE and are worth knowing when swapping it out: LiveVAE takes pixels in
`[-1, 1]` (not ImageNet-normalized), and it returns the posterior mean where the H3 pipeline samples.

## FP8

FP8 runs the FFN matrix products of selected transformer blocks in 8-bit floating point (E4M3, through NVIDIA
Transformer Engine). It is configured per half in the config, with the layers listed explicitly:

```json
"encoder": {
  "ckpt": "checkpoints/h3_fp8/encoder.safetensors",
  "...": "...",
  "fp8": {"groups": ["ffn"], "layers": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]}
},
"decoder": {
  "ckpt": "checkpoints/h3_fp8/decoder.safetensors",
  "...": "...",
  "fp8": {"groups": ["ffn"], "layers": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]}
}
```

- No `fp8` key: plain BF16, Transformer Engine is not needed.
- `"groups"`: `"ffn"` is the two FFN linears of each listed block; adding `"io"` also covers `proj_in` / `proj_out`.
- `"layers"`: the block indices (0 to 11) that run in FP8. The list is required.

FP8 is lossy, so the weights have to match the mode. The H3 weights therefore come in two sets: `checkpoints/h3`
is the BF16 model, and `checkpoints/h3_fp8` was fine-tuned from it with quantization-aware training for exactly
the layers listed in `configs/h3_fp8.json` (encoder: all 12; decoder: 0 to 10). Each set is best in its own mode
and loses quality in the other (PSNR at 832x480):

| Weights | BF16 (`h3.json` settings) | FP8 (`h3_fp8.json` settings) |
|---|---:|---:|
| `checkpoints/h3` | **33.06** | 31.71 |
| `checkpoints/h3_fp8` | about 1 dB below its FP8 result | **33.00** |

Use each config with its own weights, and keep the `layers` lists of `h3_fp8.json` unchanged. On an H100, FP8 pays
off from 1080p upwards; at 480p and 720p `h3.json` is faster (see [Benchmarks per config](#benchmarks-per-config)). FP8 also
adds 1.4–1.7 GB of peak memory.

The Wan2.2 weights are provided to show that the architecture carries over to another base model; there is no
FP8 version of them.

## Benchmarks per config

UltraVideo clips, H100, batch size 1. Quality is over 200 clips per resolution. Enc / Dec is the median time to
encode / decode one whole clip in streaming mode, after warm-up.
These configs enable the fused attention kernels and region-wise compilation, so the times correspond to LiveVAE-Opt,
not to the plain LiveVAE rows in [Speed](#speed).
These are our own measurements, repeated separately from the runs in the [paper](https://arxiv.org/abs/2611.34912),
so they can differ slightly from its tables; the differences are within run-to-run variation.

**MiniMax-H3, `configs/h3.json`** (BF16, 22-frame clips)

| Resolution | PSNR | SSIM | LPIPS | Enc ms | Dec ms |
|---|---:|---:|---:|---:|---:|
| 832x480 | 33.06 | 0.9039 | 0.0545 | 78.6 | 78.6 |
| 1280x720 | 34.75 | 0.9220 | 0.0490 | 92.5 | 126.7 |
| 1920x1088 | 36.77 | 0.9418 | 0.0418 | 200.0 | 279.0 |
| 3840x2160 | 39.06 | 0.9662 | 0.0337 | 780.1 | 1135.1 |

**MiniMax-H3, `configs/h3_fp8.json`** (FP8, 22-frame clips)

| Resolution | PSNR | SSIM | LPIPS | Enc ms | Dec ms |
|---|---:|---:|---:|---:|---:|
| 832x480 | 33.00 | 0.9034 | 0.0542 | 133.3 | 129.7 |
| 1280x720 | 34.67 | 0.9214 | 0.0486 | 130.7 | 133.4 |
| 1920x1088 | 36.64 | 0.9412 | 0.0414 | 167.9 | 228.7 |
| 3840x2160 | 38.90 | 0.9654 | 0.0330 | 656.9 | 909.9 |

**Wan2.2, `configs/wan2.2.json`** (BF16, 21-frame clips)

| Resolution | PSNR | SSIM | LPIPS | Enc ms | Dec ms |
|---|---:|---:|---:|---:|---:|
| 832x480 | 34.46 | 0.9266 | 0.0418 | 67.8 | 66.0 |
| 1280x720 | 36.24 | 0.9412 | 0.0379 | - | - |
| 1920x1088 | 38.40 | 0.9570 | 0.0325 | 242.0 | 233.4 |
| 3840x2160 | 42.24 | 0.9776 | 0.0245 | - | - |

## Config reference

<details>
<summary>All config keys and <code>compile_policy</code></summary>

All three configs share one schema. Key names equal the constructor argument names.

| Section | Key | Meaning |
|---|---|---|
| top level | `name` | Base model, `h3` or `wan2.2`; stored in latent files and checked on decode |
| `latent` | `latent_channels`, `latent_mean`, `latent_std` | Latent width and the base model's per-channel statistics |
| `geometry` | `patch_size`, `patch_size_t` | Pixels per token (16) and frame slots per latent (4) |
| `geometry` | `frames_per_latent`, `frames_per_latent_repeat` | Frames covered by each latent, and whether the list cycles |
| `rope` | `rope_*` | 3D RoPE setup; must match the weights |
| `encoder` / `decoder` | `ckpt` | Weight file, relative to the repository root or absolute |
| `encoder` / `decoder` | `num_layers`, `num_attention_heads`, `attention_head_dim`, `window_size`, `num_register_tokens`, `ffn_mult`, `norm_eps` | Transformer architecture |
| `encoder` / `decoder` | `fp8` | Optional FP8 execution of this half, see [FP8](#fp8) |
| `runtime` | `dtype` | `bf16` |
| `runtime` | `backend` | NATTEN attention backend: `auto` (default; `hopper-fna` on Hopper GPUs, `cutlass-fna` elsewhere), or one of the two by name |
| `runtime` | `fused_attention` | Use the fused Triton attention kernels in the encoder and the decoder (Hopper only, ignored elsewhere) |
| `runtime` | `compile_policy` | What goes through torch.compile, see below |
| `runtime` | `compile_regions` | Optional subset of `norm`, `qkv`, `attention_output`, `block_tail` to compile; all four by default |

`compile_policy` takes one of three values:

| Value | Meaning |
|---|---|
| `"local"` | Default. Compiles the four tensor-only regions of every transformer block (`norm`, `qkv`, `attention_output`, `block_tail`). All published numbers use this setting. |
| `"global"` | `"local"` plus one top-level compile of the whole encoder / decoder. Needs a C++17 compiler (g++ 7 or newer) on the `PATH`. It is slower than `"local"` at 480p and about equal from 720p upwards, so it is not the default. |
| `null` | No torch.compile at all. Fastest start-up, slower steady state. |

Weights are loaded strictly, so a wrong layer count, width or channel count fails immediately. `window_size`,
`frames_per_latent` and the RoPE keys do not change any tensor shape: a wrong value loads fine and silently
degrades the output, so do not edit them.

</details>

## Limitations

LiveVAE still has a perceptual quality gap to the official VAE. On MiniMax-H3 its PSNR is higher, but so is its
LPIPS (0.054 against 0.041 at 480p, 0.034 against 0.029 at 2160p); on Wan2.2 its PSNR is 0.5–1.6 dB below the
official VAE (1.4–2.2 dB on 89-frame clips). Fine detail can blur: dense texture, small text, small faces and fast motion are the hardest cases. In text to video on MiniMax-H3, VBench-2.0 Human
Fidelity (0.784 against 0.830) and Physics (0.781 against 0.802) stay below the official decoder.

## License

The code and the Wan2.2 weights (`wan2.2/`) are released under the Apache License 2.0, see [LICENSE](LICENSE).

The MiniMax-H3 weights (`h3/` and `h3_fp8/`) are distilled from MiniMax-H3 and are subject to the
[MiniMax H3 Community License Agreement](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE), including its
territorial and use restrictions.

## Acknowledgements

- [MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) and
  [Wan2.2](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers) (TI2V-5B) — the base models whose latent
  spaces LiveVAE works in.
- [Neighborhood Attention Transformer](https://github.com/SHI-Labs/Neighborhood-Attention-Transformer) and the
  [NATTEN](https://github.com/SHI-Labs/NATTEN) library — the neighborhood-attention work this implementation
  builds on; the attention kernels are called through NATTEN.
- The demo clips come from the UltraVideo dataset.

## Citation

```bibtex
@article{an2026livevae,
  title   = {LiveVAE: Causal Window Attention Makes Efficient Streaming Video VAE},
  author  = {An, Jiachen and Zhao, Sijie and Li, Le and Liu, Hongyu and Li, Zhiyuan and
             Yang, Tianyu and Kong, Xiaoyu and Cai, Xunliang and Zhang, Yong and
             Pun, Chi-Man and Wei, Xiaoming and Cun, Xiaodong},
  journal = {arXiv preprint arXiv:2611.34912},
  year    = {2026},
  url     = {https://arxiv.org/abs/2611.34912}
}
```

Questions are welcome through the [issue tracker](https://github.com/MeiGen-AI/LiveVAE/issues).
