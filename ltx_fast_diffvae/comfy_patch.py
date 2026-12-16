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

"""Non-destructive runtime patcher for ComfyUI's LTX-2.5 NADiffusionDecoder.

For ComfyUI ``VAE`` objects, ``clone_and_patch_comfy_vae`` clones the ``VAE``
wrapper and shallow-copies only the top-level Stage 5 shell modules while
sharing 100% of underlying weights/submodules (zero extra weight VRAM). This
prevents mutating ComfyUI's cached ``Load VAE`` instance across workflows or
parallel graph branches.
"""

from __future__ import annotations

import copy
import logging
import types
from dataclasses import dataclass

import torch

from .fused_ops import _is_power_of_two, fused_swiglu_mlp, fused_w_chunked_attention

logger = logging.getLogger("ComfyUI-LTX-Fast-DiffVAE")

PRESET_STAGE5_KERNELS: dict[str, tuple[int, int, int] | None] = {
    "lossless": None,        # Keep checkpoint's exact stage5_kernel (11, 11, 11)
    "balanced": (7, 7, 7),   # Faster Stage 5 attention with minimal perceptual diff
    "fast": (5, 5, 5),       # Fastest Stage 5 attention for previews
}

_STATE_ATTR = "_ltx_fast_diffvae_state"
_ORIG_FSM_ATTR = "_ltx_fast_diffvae_orig_fsm"


@dataclass
class PatchConfig:
    preset: str = "lossless"
    w_chunks: int = 0            # 0 = auto based on B*T*H*W + total GPU VRAM
    fused_swiglu: bool = True
    chunked_norm_out: bool = True


def _resolve_decoder(vae_or_decoder):
    """Accept a ComfyUI VAE wrapper, CausalDiffusionVAE, or NADiffusionDecoder."""
    obj = vae_or_decoder
    if hasattr(obj, "first_stage_model"):
        obj = obj.first_stage_model
    if hasattr(obj, "decoder") and hasattr(obj.decoder, "diff_blocks"):
        obj = obj.decoder
    if hasattr(obj, "diff_blocks") and hasattr(obj, "forward_diff_step"):
        return obj
    return None


def _can_use_triton_fastpath(x: torch.Tensor, head_dim: int) -> bool:
    if not x.is_cuda or x.dtype not in (torch.bfloat16, torch.float16) or x.requires_grad:
        return False
    c = x.shape[-1]
    return _is_power_of_two(c) and head_dim in (16, 32, 64, 128)


def _make_patched_diff_block_forward(orig_forward, cfg_getter):
    def forward(self, x, latent_context, modulation):
        cfg: PatchConfig = cfg_getter()
        if not _can_use_triton_fastpath(x, self.attn.head_dim):
            return orig_forward(x, latent_context, modulation)

        table = self.scale_shift_table
        if table.device != modulation[0].device or table.dtype != modulation[0].dtype:
            table = table.to(device=modulation[0].device, dtype=modulation[0].dtype)

        scale_msa = modulation[0] + table[0].view(1, 1, 1, 1, -1)
        shift_msa = modulation[1] + table[1].view(1, 1, 1, 1, -1)
        scale_mlp = modulation[3] + table[3].view(1, 1, 1, 1, -1)
        shift_mlp = modulation[4] + table[4].view(1, 1, 1, 1, -1)

        # Stream context projection into x in-place (mirrors ComfyUI's memory-bounded loop)
        hw = x.shape[2] * x.shape[3]
        ctx_chunk = max(1, 131072 // max(hw, 1))
        for t0 in range(0, x.shape[1], ctx_chunk):
            t1 = min(t0 + ctx_chunk, x.shape[1])
            x[:, t0:t1].add_(self.context_proj(latent_context[:, t0:t1]))

        ks_override = PRESET_STAGE5_KERNELS.get(cfg.preset, None)
        x = fused_w_chunked_attention(
            x,
            self.attn,
            self.norm1,
            scale_msa,
            shift_msa,
            add_to=x,
            kernel_size_override=ks_override,
            w_chunks=cfg.w_chunks,
        )

        if cfg.fused_swiglu:
            x = fused_swiglu_mlp(x, self.mlp, self.norm2, scale_mlp, shift_mlp, add_to=x)
        else:
            x = self.mlp(x, pre=lambda s: self.norm2(s) * (1.0 + scale_mlp) + shift_mlp, add_to=x)
        return x

    return forward


def _make_patched_forward_diff_step(orig_forward, cfg_getter):
    def forward_diff_step(self, context, x_t, t):
        cfg: PatchConfig = cfg_getter()
        if not cfg.chunked_norm_out or not context.is_cuda or context.requires_grad or x_t.requires_grad:
            return orig_forward(context, x_t, t)

        from einops import rearrange

        # On large volumes (e.g. 720p 121f), flush cached allocator fragmentation left over
        # from Stages 1-4 upsampling so Stage 5 stays inside VRAM without WDDM paging.
        b, t_len, h, w, _ = context.shape
        if b * t_len * h * w >= 2_500_000:
            torch.cuda.empty_cache()

        ps = self.patch_size
        if ps == 1:
            x_in = x_t.permute(0, 2, 3, 4, 1)
        else:
            x_in = rearrange(x_t, "b c f (h q) (w r) -> b f h w (c r q)", q=ps, r=ps)

        # Chunk conv_in_x_t along T to avoid extra full-volume temporary
        x = torch.empty((b, t_len, h, w, self.context_channels), device=context.device, dtype=context.dtype)
        t_chunk = max(1, 131072 // max(h * w, 1))
        for t0 in range(0, t_len, t_chunk):
            t1 = min(t0 + t_chunk, t_len)
            x[:, t0:t1].copy_(self.conv_in_x_t(x_in[:, t0:t1]))
        del x_in

        t_emb = self.t_embedder(self.timestep_scale_multiplier * t, dtype=x.dtype)
        modulation = self.shared_adaln(t_emb)
        for block in self.diff_blocks:
            x = block(x, context, modulation)

        # Chunk norm_out + conv_out + unpatchify along T to save a full 3.65 GB copy at 720p 121f
        out_pixels = torch.empty(
            (b, self.out_channels, t_len, h * ps, w * ps),
            device=x.device,
            dtype=x.dtype,
        )
        for t0 in range(0, t_len, t_chunk):
            t1 = min(t0 + t_chunk, t_len)
            y = self.conv_out(self.norm_out(x[:, t0:t1]))
            if ps == 1:
                out_pixels[:, :, t0:t1].copy_(y.permute(0, 4, 1, 2, 3))
            else:
                out_pixels[:, :, t0:t1].copy_(
                    rearrange(y, "b f h w (c r q) -> b c f (h q) (w r)", c=self.out_channels, q=ps, r=ps)
                )
        del x
        return out_pixels

    return forward_diff_step


def _shallow_copy_module(mod: torch.nn.Module) -> torch.nn.Module:
    """Shallow-copy an nn.Module with its own _modules dict while sharing all weights/submodules."""
    c = copy.copy(mod)
    c._modules = dict(mod._modules)
    return c


def _shallow_clone_first_stage_model(fsm: torch.nn.Module) -> torch.nn.Module:
    """Create a shallow CausalDiffusionVAE + NADiffusionDecoder Stage 5 shell sharing all weights."""
    fsm_copy = _shallow_copy_module(fsm)
    dec = fsm.decoder
    dec_copy = _shallow_copy_module(dec)

    diff_blocks_copy = _shallow_copy_module(dec.diff_blocks)
    for i, blk in enumerate(dec.diff_blocks):
        diff_blocks_copy[i] = _shallow_copy_module(blk)
    dec_copy.diff_blocks = diff_blocks_copy

    fsm_copy.decoder = dec_copy
    return fsm_copy


def clone_and_patch_comfy_vae(
    vae,
    *,
    enabled: bool = True,
    preset: str = "lossless",
    w_chunks: int = 0,
    fused_swiglu: bool = True,
    chunked_norm_out: bool = True,
):
    """Clone a ComfyUI ``VAE`` wrapper cleanly without mutating the input ``VAE`` or shared model.

    Always leaves ``vae`` (and ComfyUI's cached ``Load VAE`` instance) untouched so other
    workflows or parallel branches in the same graph are never affected.
    """
    if not hasattr(vae, "first_stage_model") or not hasattr(vae, "clone"):
        raise TypeError(
            "clone_and_patch_comfy_vae expects a ComfyUI VAE wrapper; "
            "use patch_comfy_diffvae() for a raw NADiffusionDecoder."
        )

    if _resolve_decoder(vae) is None:
        logger.info("Input VAE is not an LTX DiffVAE (NADiffusionDecoder); passing through unchanged.")
        return vae

    was_patched = hasattr(vae.first_stage_model, _ORIG_FSM_ATTR)
    orig_fsm = getattr(vae.first_stage_model, _ORIG_FSM_ATTR, vae.first_stage_model)

    if not enabled:
        if not was_patched:
            return vae
        out_vae = vae.clone()
        out_vae.first_stage_model = orig_fsm
        out_vae.first_stage_model.current_patcher = out_vae.patcher
        return out_vae

    out_vae = vae.clone()
    fsm_copy = _shallow_clone_first_stage_model(orig_fsm)
    setattr(fsm_copy, _ORIG_FSM_ATTR, orig_fsm)
    out_vae.first_stage_model = fsm_copy
    out_vae.first_stage_model.current_patcher = out_vae.patcher

    patch_comfy_diffvae(
        fsm_copy.decoder,
        preset=preset,
        w_chunks=w_chunks,
        fused_swiglu=fused_swiglu,
        chunked_norm_out=chunked_norm_out,
    )
    return out_vae


def patch_comfy_diffvae(
    vae_or_decoder,
    *,
    preset: str = "lossless",
    w_chunks: int = 0,
    fused_swiglu: bool = True,
    chunked_norm_out: bool = True,
) -> bool:
    """Patch a ComfyUI LTX-2.5 DiffVAE / ``NADiffusionDecoder`` Stage 5 in-place.

    For ComfyUI nodes, prefer ``clone_and_patch_comfy_vae(vae, ...)`` so the cached
    ``Load VAE`` instance is never mutated across workflows.
    """
    if preset not in PRESET_STAGE5_KERNELS:
        raise ValueError(f"Unknown preset '{preset}'. Expected one of {list(PRESET_STAGE5_KERNELS.keys())}")

    decoder = _resolve_decoder(vae_or_decoder)
    if decoder is None:
        logger.info("Input VAE is not an LTX DiffVAE (NADiffusionDecoder); passing through unchanged.")
        return False

    cfg = PatchConfig(
        preset=preset,
        w_chunks=int(w_chunks),
        fused_swiglu=bool(fused_swiglu),
        chunked_norm_out=bool(chunked_norm_out),
    )

    state = getattr(decoder, _STATE_ATTR, None)
    if state is not None:
        state["config"] = cfg
        return True

    state = {
        "config": cfg,
        "orig_diff_forwards": [],
        "orig_forward_diff_step": decoder.forward_diff_step,
    }
    cfg_getter = lambda: state["config"]

    for blk in decoder.diff_blocks:
        orig_fwd = blk.forward
        state["orig_diff_forwards"].append((blk, orig_fwd))
        blk.forward = types.MethodType(_make_patched_diff_block_forward(orig_fwd, cfg_getter), blk)

    decoder.forward_diff_step = types.MethodType(
        _make_patched_forward_diff_step(state["orig_forward_diff_step"], cfg_getter),
        decoder,
    )

    setattr(decoder, _STATE_ATTR, state)
    return True


def unpatch_comfy_diffvae(vae_or_decoder) -> bool:
    """Restore stock ComfyUI ``NADiffusionDecoder`` Stage 5 methods."""
    decoder = _resolve_decoder(vae_or_decoder)
    if decoder is None:
        return False

    state = getattr(decoder, _STATE_ATTR, None)
    if state is None:
        return False

    for blk, orig_fwd in state["orig_diff_forwards"]:
        blk.forward = orig_fwd

    decoder.forward_diff_step = state["orig_forward_diff_step"]
    delattr(decoder, _STATE_ATTR)
    return True
