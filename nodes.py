# Copyright 2026 WhatDreamsCost
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""ComfyUI nodes for ComfyUI-LTX-Fast-DiffVAE."""

from __future__ import annotations

import logging

logger = logging.getLogger("ComfyUI-LTX-Fast-DiffVAE")

try:
    from .ltx_fast_diffvae import clone_and_patch_comfy_vae
    _TRITON_READY = True
except Exception as exc:  # pragma: no cover
    _TRITON_READY = False
    _IMPORT_ERR = exc


class LTXFastDiffVAEPatch:
    """Patch an LTX-2.5 DiffVAE (NADiffusionDecoder) with lossless Triton kernels."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "vae": ("VAE",),
                "enabled": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Enable lossless Triton 3D-cube NA3D + W-chunked decoding. Turn off to restore stock ComfyUI decoding.",
                    },
                ),
                "w_chunks": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 32,
                        "step": 1,
                        "tooltip": (
                            "Width chunks for Stage 5 attention (exact global boundaries, zero seams). "
                            "0 = automatic (scales by W × H × Frames and total GPU VRAM so 16 GB+ GPUs avoid "
                            "VRAM spillover and 24 GB+ GPUs run at max speed). Increase manually if decoding "
                            "very long/high-res clips feels slow from VRAM spilling into system RAM."
                        ),
                    },
                ),
            }
        }

    RETURN_TYPES = ("VAE",)
    RETURN_NAMES = ("vae",)
    FUNCTION = "apply"
    CATEGORY = "LTX/VAE"
    DESCRIPTION = (
        "~2x faster LTX-2.5 DiffVAE decoding and up to ~40% less peak VRAM (ltx-2.5-video-vae-bf16) "
        "with lossless k=11 parity using a 3D-cube Triton NA3D kernel, VRAM-aware W-chunking, "
        "and fused Stage 5 ops. Conv VAEs and other VAEs pass through untouched."
    )

    def apply(self, vae, enabled: bool, w_chunks: int):
        if not _TRITON_READY:
            logger.warning(
                "Triton backend unavailable (%s); returning VAE unpatched.",
                _IMPORT_ERR,
            )
            return (vae,)

        out_vae = clone_and_patch_comfy_vae(
            vae,
            enabled=enabled,
            preset="lossless",
            w_chunks=w_chunks,
            fused_swiglu=True,
        )
        if out_vae is not vae and enabled:
            logger.info(
                "Cloned and patched LTX DiffVAE (lossless, w_chunks=%s).",
                "auto" if w_chunks == 0 else w_chunks,
            )
        return (out_vae,)


NODE_CLASS_MAPPINGS = {
    "LTXFastDiffVAEPatch": LTXFastDiffVAEPatch,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "LTXFastDiffVAEPatch": "LTX Fast DiffVAE Patch",
}
