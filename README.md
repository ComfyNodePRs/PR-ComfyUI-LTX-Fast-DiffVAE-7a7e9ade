# ComfyUI-LTX-Fast-DiffVAE

~2x faster, lower-VRAM lossless decoding in ComfyUI for the **LTX-2.5 Diffusion Video VAE** (`ltx-2.5-video-vae-bf16.safetensors` / DiffVAE). This only accelerates the DiffVAE — not the convolutional VAE (`ltx-2.5-video-vae-conv-bf16.safetensors`).


## Features

- **~2x Faster Decoding:** Uses a custom 3D-cube-tiled Triton Neighborhood Attention kernel and fused Stage 5 ops to speed up DiffVAE decoding with no quality loss (tests showed 99.98% identical outputs).
- **Low-VRAM Friendly (up to ~40% less peak VRAM):** Uses width chunking (auto-scaled by video size and GPU VRAM) and chunked output projections to cut peak VRAM — helping prevent OOMs and slow system-RAM spillover on low-VRAM GPUs.

## Installation

Install via **ComfyUI Manager** (search `LTX Fast DiffVAE`), or clone into `ComfyUI/custom_nodes/` and install requirements:

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/WhatDreamsCost/ComfyUI-LTX-Fast-DiffVAE.git
cd ComfyUI-LTX-Fast-DiffVAE
pip install -r requirements.txt
```

> **Requirements:** Requires an NVIDIA GPU (RTX 30-series or newer) and **Triton** (`triton-windows` on Windows, `triton` on Linux). If you see `No module named 'triton'` (for example on ComfyUI Desktop), run `pip install triton-windows` inside your ComfyUI Python environment and restart ComfyUI.

## Usage

Place the **`LTX Fast DiffVAE Patch`** node between your VAE loader and **`VAE Decode`** (or **`VAE Decode (Tiled)`**).

<img width="1025" height="398" alt="Screenshot 2026-12-16 174123" src="https://github.com/user-attachments/assets/84c63496-6648-4f35-a869-eb63acf06097" />


### Low-VRAM & Tiled Decode Tip

- **Push `tile_size` higher when using `VAE Decode (Tiled)`:** For very long/high-resolution videos, the extra VRAM headroom can potentially let you raise `tile_size` (e.g. `1024` instead of `512`) — cutting down redundant tile overlap so tiled decoding finishes noticeably faster.
- **Try untiled `VAE Decode`:** Because width chunking cuts peak VRAM significantly, many clips that previously OOM'd or spilled into system RAM can now decode untiled on some hardware.

## Additional Info

Potential room for improvements. I simply used Gemini to throw this together, and spent a few hours optimizing it, cleaning up the code, and running a bunch of tests.

I got the original idea from this PR: https://github.com/Lightricks/LTX-2/pull/350
