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

"""Fused Triton ops for LTX-2.5 DiffVAE (W-chunked attention + SwiGLU).

Adapted for ComfyUI's ``NADiffusionDecoder`` with exact global-boundary W-chunking
(no edge-replication seams at chunk borders; mathematically equivalent to untiled
``NADiffusionDecoder`` up to BF16/FP16 rounding).

Inspired by the Apache-2.0 pre/post-attention fusion pattern in Lightricks/LTX-2#350,
paired with our clean-room 3D-cube-tiled ``cube_na3d`` kernel.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from .na3d_triton import cube_na3d


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


# ---------------------------------------------------------------------------
# 1. Vectorized W-slab cut + left-halo stitch + FP32 RMSNorm + optional AdaLN
#    Processes BLOCK_TOK tokens per CTA so norm_w/scale/shift are loaded once.
# ---------------------------------------------------------------------------
@triton.jit
def _wslab_rmsnorm_adaln_kernel(
    x_ptr,
    lh_ptr,
    norm_w_ptr,
    scale_ptr,
    shift_ptr,
    y_ptr,
    n_toks,
    T,
    H,
    W,
    ext_w,
    slab_start,
    lh_len,
    HAS_LH: tl.constexpr,
    HAS_ADALN: tl.constexpr,
    BLOCK_TOK: tl.constexpr,
    C: tl.constexpr,
    EPS: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    tok = pid * BLOCK_TOK + tl.arange(0, BLOCK_TOK)
    valid = tok < n_toks
    tok_safe = tl.minimum(tok, n_toks - 1)

    ew = (tok_safe % ext_w).to(tl.int32)
    bth = tok_safe // ext_w
    offs_c = tl.arange(0, C)

    if HAS_LH:
        use_lh = ew < lh_len
        lh_offs = (bth * lh_len + tl.minimum(ew, lh_len - 1))[:, None] * C + offs_c[None, :]
        x_offs = (bth * W + (slab_start + ew))[:, None] * C + offs_c[None, :]
        v_lh = tl.load(lh_ptr + lh_offs, mask=(valid & use_lh)[:, None], other=0.0).to(tl.float32)
        v_x = tl.load(x_ptr + x_offs, mask=(valid & (~use_lh))[:, None], other=0.0).to(tl.float32)
        v = tl.where(use_lh[:, None], v_lh, v_x)
    else:
        x_offs = (bth * W + (slab_start + ew))[:, None] * C + offs_c[None, :]
        v = tl.load(x_ptr + x_offs, mask=valid[:, None], other=0.0).to(tl.float32)

    w_norm = tl.load(norm_w_ptr + offs_c).to(tl.float32)
    mean_sq = tl.sum(v * v, axis=1) * (1.0 / C)
    inv_rms = tl.rsqrt(mean_sq + EPS)
    out = v * inv_rms[:, None] * w_norm[None, :]

    if HAS_ADALN:
        b = bth // (T * H)
        sc = tl.load(scale_ptr + b[:, None] * C + offs_c[None, :], mask=valid[:, None], other=0.0).to(tl.float32)
        sh = tl.load(shift_ptr + b[:, None] * C + offs_c[None, :], mask=valid[:, None], other=0.0).to(tl.float32)
        out = out * (1.0 + sc) + sh

    dst_offs = tok_safe[:, None] * C + offs_c[None, :]
    tl.store(y_ptr + dst_offs, out.to(y_ptr.dtype.element_ty), mask=valid[:, None])


# ---------------------------------------------------------------------------
# 2. Vectorized Q/K FP32 RMSNorm + attn_scale + 3D interleaved RoPE + Q/K/V split
#    Processes BLOCK_TOK tokens x ALL heads per CTA with 100% coalesced loads/stores
#    via tl.reshape + tl.split/tl.join (zero stride-2 memory transactions!).
# ---------------------------------------------------------------------------
@triton.jit
def _qkv_norm_rope3d_kernel(
    qkv_ptr,
    q_norm_w_ptr,
    k_norm_w_ptr,
    cos_t_ptr,
    sin_t_ptr,
    cos_h_ptr,
    sin_h_ptr,
    cos_w_ptr,
    sin_w_ptr,
    q_out_ptr,
    k_out_ptr,
    v_out_ptr,
    n_toks,
    T,
    H,
    ext_w,
    slab_start,
    attn_scale,
    BLOCK_TOK: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HALF_D: tl.constexpr,
    DT_HALF: tl.constexpr,
    DH_HALF: tl.constexpr,
    DW_HALF: tl.constexpr,
    EPS: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    tok = pid * BLOCK_TOK + tl.arange(0, BLOCK_TOK)
    valid = tok < n_toks
    tok_safe = tl.minimum(tok, n_toks - 1)

    ew = (tok_safe % ext_w).to(tl.int32)
    bth = tok_safe // ext_w
    h = (bth % H).to(tl.int32)
    t = ((bth // H) % T).to(tl.int32)
    gw = slab_start + ew

    # Load 3D axis RoPE cos/sin ONCE for these BLOCK_TOK tokens and reuse across all heads
    j = tl.arange(0, HALF_D)
    is_t = j < DT_HALF
    is_h = (j >= DT_HALF) & (j < DT_HALF + DH_HALF)
    j_t = tl.where(is_t, j, 0)
    j_h = tl.where(is_h, j - DT_HALF, 0)
    j_w = tl.where(~(is_t | is_h), j - (DT_HALF + DH_HALF), 0)

    c_t = tl.load(cos_t_ptr + t[:, None] * DT_HALF + j_t[None, :])
    s_t = tl.load(sin_t_ptr + t[:, None] * DT_HALF + j_t[None, :])
    c_h = tl.load(cos_h_ptr + h[:, None] * DH_HALF + j_h[None, :])
    s_h = tl.load(sin_h_ptr + h[:, None] * DH_HALF + j_h[None, :])
    c_w = tl.load(cos_w_ptr + gw[:, None] * DW_HALF + j_w[None, :])
    s_w = tl.load(sin_w_ptr + gw[:, None] * DW_HALF + j_w[None, :])

    c = tl.where(is_t[None, :], c_t, tl.where(is_h[None, :], c_h, c_w))
    s = tl.where(is_t[None, :], s_t, tl.where(is_h[None, :], s_h, s_w))

    # Load Q/K RMSNorm weights ONCE (contiguous [HEAD_DIM])
    d_off = tl.arange(0, HEAD_DIM)
    qw = tl.load(q_norm_w_ptr + d_off).to(tl.float32)
    kw = tl.load(k_norm_w_ptr + d_off).to(tl.float32)

    dim: tl.constexpr = NUM_HEADS * HEAD_DIM
    base_qkv = tok_safe * (3 * dim)
    base_out = tok_safe * dim

    for head in tl.static_range(NUM_HEADS):
        h_off = head * HEAD_DIM
        out_ptrs = (base_out + h_off)[:, None] + d_off[None, :]

        # --- Q: contiguous load -> FP32 RMSNorm + scale -> interleaved RoPE -> contiguous store ---
        q_in = tl.load(qkv_ptr + (base_qkv + h_off)[:, None] + d_off[None, :], mask=valid[:, None], other=0.0).to(tl.float32)
        q_rms = tl.rsqrt(tl.sum(q_in * q_in, axis=1) * (1.0 / HEAD_DIM) + EPS) * attn_scale
        q_normed = q_in * q_rms[:, None] * qw[None, :]
        qe, qo = tl.split(tl.reshape(q_normed, (BLOCK_TOK, HALF_D, 2)))
        q_rot = tl.reshape(tl.join(qe * c - qo * s, qe * s + qo * c), (BLOCK_TOK, HEAD_DIM))
        tl.store(q_out_ptr + out_ptrs, q_rot.to(q_out_ptr.dtype.element_ty), mask=valid[:, None])

        # --- K: contiguous load -> FP32 RMSNorm -> interleaved RoPE -> contiguous store ---
        k_in = tl.load(qkv_ptr + (base_qkv + dim + h_off)[:, None] + d_off[None, :], mask=valid[:, None], other=0.0).to(tl.float32)
        k_rms = tl.rsqrt(tl.sum(k_in * k_in, axis=1) * (1.0 / HEAD_DIM) + EPS)
        k_normed = k_in * k_rms[:, None] * kw[None, :]
        ke, ko = tl.split(tl.reshape(k_normed, (BLOCK_TOK, HALF_D, 2)))
        k_rot = tl.reshape(tl.join(ke * c - ko * s, ke * s + ko * c), (BLOCK_TOK, HEAD_DIM))
        tl.store(k_out_ptr + out_ptrs, k_rot.to(k_out_ptr.dtype.element_ty), mask=valid[:, None])

        # --- V: direct contiguous copy ---
        v_in = tl.load(qkv_ptr + (base_qkv + 2 * dim + h_off)[:, None] + d_off[None, :], mask=valid[:, None], other=0.0)
        tl.store(v_out_ptr + out_ptrs, v_in, mask=valid[:, None])


# ---------------------------------------------------------------------------
# 3. Vectorized RMSNorm + optional AdaLN for contiguous [N, C] MLP slices
# ---------------------------------------------------------------------------
@triton.jit
def _rmsnorm_adaln_flat_kernel(
    x_ptr,
    norm_w_ptr,
    scale_ptr,
    shift_ptr,
    y_ptr,
    n_rows,
    tokens_per_batch,
    HAS_ADALN: tl.constexpr,
    BLOCK_R: tl.constexpr,
    C: tl.constexpr,
    EPS: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    row = pid * BLOCK_R + tl.arange(0, BLOCK_R)
    valid = row < n_rows
    row_safe = tl.minimum(row, n_rows - 1)
    offs_c = tl.arange(0, C)

    v = tl.load(x_ptr + row_safe[:, None] * C + offs_c[None, :], mask=valid[:, None], other=0.0).to(tl.float32)
    w_norm = tl.load(norm_w_ptr + offs_c).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(v * v, axis=1) * (1.0 / C) + EPS)
    out = v * inv_rms[:, None] * w_norm[None, :]

    if HAS_ADALN:
        b = row_safe // tokens_per_batch
        sc = tl.load(scale_ptr + b[:, None] * C + offs_c[None, :], mask=valid[:, None], other=0.0).to(tl.float32)
        sh = tl.load(shift_ptr + b[:, None] * C + offs_c[None, :], mask=valid[:, None], other=0.0).to(tl.float32)
        out = out * (1.0 + sc) + sh

    tl.store(y_ptr + row_safe[:, None] * C + offs_c[None, :], out.to(y_ptr.dtype.element_ty), mask=valid[:, None])


# ---------------------------------------------------------------------------
# 4. Vectorized SiLU(gate) * up on packed [N, 2 * HIDDEN] -> [N, HIDDEN]
# ---------------------------------------------------------------------------
@triton.jit
def _silu_mul_packed_kernel(
    gu_ptr,
    out_ptr,
    n_rows,
    HIDDEN: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    pid_r = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1)

    rows = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    cols = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = (rows[:, None] < n_rows) & (cols[None, :] < HIDDEN)

    base_in = rows[:, None] * (2 * HIDDEN)
    g = tl.load(gu_ptr + base_in + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    u = tl.load(gu_ptr + base_in + HIDDEN + cols[None, :], mask=mask, other=0.0).to(tl.float32)

    y = (g * tl.sigmoid(g)) * u
    tl.store(out_ptr + rows[:, None] * HIDDEN + cols[None, :], y.to(out_ptr.dtype.element_ty), mask=mask)


# ---------------------------------------------------------------------------
# Cached 1D RoPE tables (exact fp64 inv_freq -> fp32 cos/sin matching ComfyUI)
# ---------------------------------------------------------------------------
_ROPE_1D_CACHE: dict[tuple, tuple[torch.Tensor, ...]] = {}


def get_rope_tables_1d(
    t: int,
    h: int,
    w: int,
    rope_split: tuple[int, int, int],
    rope_base: float,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Cached 1D (cos_t, sin_t, cos_h, sin_h, cos_w, sin_w) fp32 tables."""
    key = (t, h, w, rope_split, float(rope_base), str(device))
    cached = _ROPE_1D_CACHE.get(key)
    if cached is not None:
        return cached

    if len(_ROPE_1D_CACHE) >= 16:
        _ROPE_1D_CACHE.clear()

    tables = []
    for length, dim in zip((t, h, w), rope_split):
        # Compute tiny 1D fp64 inv_freq on CPU (matches ComfyUI's fp64 fallback for all GPUs)
        exponents = torch.arange(0, dim, 2, dtype=torch.float64) / dim
        inv = (1.0 / torch.pow(torch.tensor(float(rope_base), dtype=torch.float64), exponents)).to(
            dtype=torch.float32, device=device
        )
        pos = torch.arange(length, dtype=torch.float32, device=device)
        ang = pos[:, None] * inv[None, :]
        tables.append(ang.cos().contiguous())
        tables.append(ang.sin().contiguous())

    res = tuple(tables)
    _ROPE_1D_CACHE[key] = res
    return res


def _balanced_chunks(total: int, n_chunks: int) -> list[tuple[int, int]]:
    base = total // n_chunks
    rem = total % n_chunks
    chunks = []
    pos = 0
    for i in range(n_chunks):
        size = base + (1 if i < rem else 0)
        chunks.append((pos, pos + size))
        pos += size
    return chunks


def _choose_w_chunks(
    b: int,
    t: int,
    h: int,
    w: int,
    c: int,
    kw: int,
    elem_bytes: int,
    w_chunks_cfg: int,
    device: torch.device | None = None,
    total_vram_override: int | None = None,
) -> int:
    """Choose W chunk count: explicit >0, or automatic (0) using B*T*H*W + Total GPU VRAM.

    Uses total GPU memory (``total_memory``, never fluctuating with ComfyUI's model cache)
    so peak VRAM stays safely below ~72% of total VRAM — preventing silent Windows NVIDIA
    Shared GPU Memory (PCIe) spillover on 8-16 GB cards while keeping chunks minimal on
    24-32+ GB cards. Automatically scales up for long or high-FPS videos because it uses
    the full 4D token volume ``B * T * H * W``.
    """
    max_valid = max(1, w // max(kw, 1))
    if w_chunks_cfg > 0:
        return min(w_chunks_cfg, max_valid)

    # Small volumes (<= 400k tokens) always run unchunked with zero halo overhead
    tokens = b * t * h * w
    if tokens <= 400_000 or max_valid == 1:
        return 1

    # Query rock-solid total GPU VRAM (does not fluctuate with ComfyUI cached models)
    if total_vram_override is not None:
        total_vram = int(total_vram_override)
    elif device is not None and device.type == "cuda":
        total_vram = int(torch.cuda.get_device_properties(device).total_memory)
    else:
        total_vram = 16 * (1024 ** 3)

    # Fixed Stage 5 footprint: ~1.10 GiB weights + ~2.35x volume (x + context + x_t)
    gib = 1024 ** 3
    vol_bytes = tokens * c * elem_bytes
    base_bytes = int(1.10 * gib + 2.35 * vol_bytes)

    # Target <= 72% of total VRAM to leave headroom for Windows DWM + allocator fragmentation
    target_bytes = int(0.72 * total_vram)
    avail_for_slab = target_bytes - base_bytes

    # Soft per-slab cap (~12-15% of total VRAM, >= 1.2 GiB) so mid-sized clips don't grab
    # unnecessary VRAM when chunking costs <3% runtime (and leaves headroom for other ComfyUI tensors).
    soft_cap = max(int(1.2 * gib), int(0.12 * total_vram))
    budget = min(avail_for_slab, soft_cap) if avail_for_slab > 0 else 0

    halo = kw // 2
    # Keep each chunk >= max(kw, 16) when possible so chunks stay GPU-saturated
    max_auto = min(max_valid, max(1, w // max(kw, 16)))

    def _workspace_bytes(n: int) -> int:
        max_cl = (w + n - 1) // n
        if n == 1:
            max_ext_w = w
        elif n == 2:
            max_ext_w = min(w, max_cl + halo)
        else:
            max_ext_w = min(w, max_cl + 2 * halo)
        # Peak workspace = q_flat + k_flat + v_flat + qkv = 6x slab
        return 6 * b * t * h * max_ext_w * c * elem_bytes

    if budget <= 0:
        n_min = max_auto
    else:
        n_min = max_auto
        for n in range(1, max_auto + 1):
            if _workspace_bytes(n) <= budget:
                n_min = n
                break

    # If n_min > 1, check a small upward window [n_min, n_min + 4] for an exact divisor of W
    # whose chunk width is a multiple of QW=4 (avoids partial 3D query-cube edge lanes).
    if n_min > 1:
        upper = min(max_auto, n_min + 4)
        for cand in range(n_min, upper + 1):
            if (w % cand == 0) and ((w // cand) % 4 == 0):
                return cand

    return n_min


def _cast_weight(w: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    if w.device != target.device or w.dtype != target.dtype:
        return w.to(device=target.device, dtype=target.dtype)
    return w


def fused_w_chunked_attention(
    x: torch.Tensor,
    attn: torch.nn.Module,
    norm: torch.nn.Module | None,
    scale: torch.Tensor | None = None,
    shift: torch.Tensor | None = None,
    *,
    add_to: torch.Tensor | None = None,
    kernel_size_override: tuple[int, int, int] | None = None,
    w_chunks: int = 0,
) -> torch.Tensor:
    """Fused W-chunked attention for ComfyUI ``NeighborhoodAttention3D``.

    Uses exact global NATTEN slab boundaries (no chunk-seam replication error),
    vectorized RMSNorm+AdaLN, vectorized QK-RMSNorm+3D-RoPE, halo-skipped
    ``cube_na3d``, and halo-skipped ``proj``.
    """
    if not x.is_contiguous():
        x = x.contiguous()

    b, t, h, w, c = x.shape
    num_heads = attn.num_heads
    head_dim = attn.head_dim
    ks = tuple(kernel_size_override) if kernel_size_override is not None else tuple(attn.kernel_size)
    kt = min(ks[0], t)
    kh = min(ks[1], h)
    kw = min(ks[2], w)
    halo = kw // 2

    n_chunks = _choose_w_chunks(b, t, h, w, c, kw, x.element_size(), w_chunks, device=x.device)
    chunk_ranges = _balanced_chunks(w, n_chunks)

    has_adaln = (scale is not None) and (shift is not None)
    if has_adaln:
        scale_flat = scale.contiguous().reshape(b, c)
        shift_flat = shift.contiguous().reshape(b, c)
    else:
        scale_flat = x
        shift_flat = x

    if norm is not None:
        norm_w = _cast_weight(norm.weight, x).contiguous()
        eps = float(getattr(norm, "eps", 1e-6))
    else:
        norm_w = None
        eps = 1e-6

    q_norm_w = _cast_weight(attn.q_norm.weight, x).contiguous()
    k_norm_w = _cast_weight(attn.k_norm.weight, x).contiguous()
    q_eps = float(getattr(attn.q_norm, "eps", 1e-6))

    cos_t, sin_t, cos_h, sin_h, cos_w, sin_w = get_rope_tables_1d(
        t, h, w, tuple(attn.rope_split), float(attn.rope_base), x.device
    )
    d_t, d_h, d_w = attn.rope_split

    max_ext_w = 0
    for idx, (cs, ce) in enumerate(chunk_ranges):
        s_start = 0 if idx == 0 else cs - halo
        s_end = w if idx == n_chunks - 1 else ce + halo
        max_ext_w = max(max_ext_w, s_end - s_start)

    # Reuse q_flat as y_slab input before _qkv_norm_rope3d_kernel writes q_slab
    slab_elems_c = b * t * h * max_ext_w * c
    q_flat = torch.empty(slab_elems_c, device=x.device, dtype=x.dtype)
    k_flat = torch.empty(slab_elems_c, device=x.device, dtype=x.dtype)
    v_flat = torch.empty(slab_elems_c, device=x.device, dtype=x.dtype)

    in_place = add_to is x
    res = add_to if add_to is not None else torch.empty_like(x)
    left_halo: torch.Tensor | None = None

    block_tok_norm = 8 if c <= 512 else 4
    block_tok_rope = 16

    with torch.cuda.device(x.device):
        for idx, (cs, ce) in enumerate(chunk_ranges):
            cl = ce - cs
            s_start = 0 if idx == 0 else cs - halo
            s_end = w if idx == n_chunks - 1 else ce + halo
            ext_w = s_end - s_start
            q_w_start = cs - s_start
            q_w_end = ce - s_start

            next_lh = None
            if in_place and (idx + 1 < n_chunks) and halo > 0:
                next_lh = x[:, :, :, ce - halo : ce, :].contiguous()

            n_slab_toks = b * t * h * ext_w
            y_slab = q_flat[: n_slab_toks * c].view(b, t, h, ext_w, c)

            has_lh = (left_halo is not None) and (q_w_start > 0)
            lh_len = q_w_start if has_lh else 0
            lh_ptr = left_halo if has_lh else x

            if norm_w is not None:
                _wslab_rmsnorm_adaln_kernel[(triton.cdiv(n_slab_toks, block_tok_norm),)](
                    x,
                    lh_ptr,
                    norm_w,
                    scale_flat,
                    shift_flat,
                    y_slab,
                    n_slab_toks,
                    t,
                    h,
                    w,
                    ext_w,
                    s_start,
                    lh_len,
                    HAS_LH=has_lh,
                    HAS_ADALN=has_adaln,
                    BLOCK_TOK=block_tok_norm,
                    C=c,
                    EPS=eps,
                    num_warps=4,
                )
            else:
                if has_lh:
                    y_slab[:, :, :, :lh_len].copy_(left_halo)
                    y_slab[:, :, :, lh_len:].copy_(x[:, :, :, cs:s_end])
                else:
                    y_slab.copy_(x[:, :, :, s_start:s_end])

            left_halo = next_lh

            qkv = attn.qkv(y_slab)

            q_slab = q_flat[: n_slab_toks * c].view(b, t, h, ext_w, num_heads, head_dim)
            k_slab = k_flat[: n_slab_toks * c].view(b, t, h, ext_w, num_heads, head_dim)
            v_slab = v_flat[: n_slab_toks * c].view(b, t, h, ext_w, num_heads, head_dim)

            _qkv_norm_rope3d_kernel[(triton.cdiv(n_slab_toks, block_tok_rope),)](
                qkv,
                q_norm_w,
                k_norm_w,
                cos_t,
                sin_t,
                cos_h,
                sin_h,
                cos_w,
                sin_w,
                q_slab,
                k_slab,
                v_slab,
                n_slab_toks,
                t,
                h,
                ext_w,
                s_start,
                float(attn.scale),
                BLOCK_TOK=block_tok_rope,
                NUM_HEADS=num_heads,
                HEAD_DIM=head_dim,
                HALF_D=head_dim // 2,
                DT_HALF=d_t // 2,
                DH_HALF=d_h // 2,
                DW_HALF=d_w // 2,
                EPS=q_eps,
                num_warps=4,
            )
            del qkv

            out_core = torch.empty((b, t, h, cl, num_heads, head_dim), device=x.device, dtype=x.dtype)
            cube_na3d(
                q_slab,
                k_slab,
                v_slab,
                (kt, kh, kw),
                scale=1.0,
                q_w_start=q_w_start,
                q_w_end=q_w_end,
                out=out_core,
            )

            proj_out = attn.proj(out_core.view(b, t, h, cl, c))
            del out_core
            if add_to is not None:
                res[:, :, :, cs:ce, :].add_(proj_out)
            else:
                res[:, :, :, cs:ce, :].copy_(proj_out)
            del proj_out

    return res


def _pack_gate_up_weight(mlp: torch.nn.Module, ref: torch.Tensor) -> torch.Tensor | None:
    """Pack [w_gate; w_up] on the fly for plain small-channel Linear layers (~1 MB, ~2 us).

    Stateless (zero lingering GPU cache across runs or offloads) and automatically
    falls back if ComfyUI weight hooks, biases, casting, or quantized subclasses are present.
    """
    wg = getattr(mlp.w_gate, "weight", None)
    wu = getattr(mlp.w_up, "weight", None)
    if wg is None or wu is None:
        return None
    if getattr(mlp.w_gate, "bias", None) is not None or getattr(mlp.w_up, "bias", None) is not None:
        return None
    if getattr(mlp.w_gate, "weight_function", None) or getattr(mlp.w_up, "weight_function", None):
        return None
    if getattr(mlp.w_gate, "bias_function", None) or getattr(mlp.w_up, "bias_function", None):
        return None
    if wg.dtype != ref.dtype or wu.dtype != ref.dtype or wg.device != ref.device or wu.device != ref.device:
        return None
    if not (type(wg) in (torch.Tensor, torch.nn.Parameter) and type(wu) in (torch.Tensor, torch.nn.Parameter)):
        return None
    if wg.shape[1] > 512:
        return None
    return torch.cat([wg, wu], dim=0)


def fused_swiglu_mlp(
    x: torch.Tensor,
    mlp: torch.nn.Module,
    norm: torch.nn.Module | None,
    scale: torch.Tensor | None = None,
    shift: torch.Tensor | None = None,
    *,
    add_to: torch.Tensor | None = None,
    token_chunk: int = 131072,
) -> torch.Tensor:
    """Vectorized RMSNorm+AdaLN + packed [w_gate; w_up] GEMM + fused SiLU*up + w_down."""
    if not x.is_contiguous():
        x = x.contiguous()

    b, t, h, w, c = x.shape
    hw = h * w
    t_step = max(1, token_chunk // max(hw, 1))

    has_adaln = (scale is not None) and (shift is not None)
    if has_adaln:
        scale_flat = scale.contiguous().reshape(b, c)
        shift_flat = shift.contiguous().reshape(b, c)
    else:
        scale_flat = x
        shift_flat = x

    norm_w = _cast_weight(norm.weight, x).contiguous() if norm is not None else None
    eps = float(getattr(norm, "eps", 1e-6)) if norm is not None else 1e-6

    w_gu = _pack_gate_up_weight(mlp, x)
    hidden = mlp.w_gate.weight.shape[0]
    block_r_norm = 8 if c <= 512 else 4
    block_r_act = 8
    block_h = 512 if hidden >= 512 else triton.next_power_of_2(hidden)

    out = add_to if add_to is not None else torch.empty_like(x)

    max_rows = b * min(t, t_step) * hw
    sl_buf = torch.empty((max_rows, c), device=x.device, dtype=x.dtype)
    act_buf = torch.empty((max_rows, hidden), device=x.device, dtype=x.dtype) if w_gu is not None else None

    with torch.cuda.device(x.device):
        for t0 in range(0, t, t_step):
            t1 = min(t0 + t_step, t)
            ts = t1 - t0
            rows = b * ts * hw
            tokens_per_batch = ts * hw

            x_slice = x[:, t0:t1].contiguous()
            sl = sl_buf[:rows]

            if norm_w is not None:
                _rmsnorm_adaln_flat_kernel[(triton.cdiv(rows, block_r_norm),)](
                    x_slice,
                    norm_w,
                    scale_flat,
                    shift_flat,
                    sl,
                    rows,
                    tokens_per_batch,
                    HAS_ADALN=has_adaln,
                    BLOCK_R=block_r_norm,
                    C=c,
                    EPS=eps,
                    num_warps=4,
                )
            else:
                sl.copy_(x_slice.view(rows, c))

            if w_gu is not None:
                gu = F.linear(sl, w_gu)
                act = act_buf[:rows]
                grid_act = (triton.cdiv(rows, block_r_act), triton.cdiv(hidden, block_h))
                _silu_mul_packed_kernel[grid_act](
                    gu,
                    act,
                    rows,
                    HIDDEN=hidden,
                    BLOCK_R=block_r_act,
                    BLOCK_H=block_h,
                    num_warps=4,
                )
                del gu
                y = mlp.w_down(act).view(b, ts, h, w, c)
            else:
                y = mlp.w_down(F.silu(mlp.w_gate(sl)) * mlp.w_up(sl)).view(b, ts, h, w, c)

            if add_to is not None:
                out[:, t0:t1].add_(y)
            else:
                out[:, t0:t1].copy_(y)
            del y

    return out
