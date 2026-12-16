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

"""Clean-room 3D-cube-tiled Triton kernel for 3D Neighborhood Attention (NA3D).

Implements exact NATTEN ``na3d`` boundary semantics (non-causal, dilation 1,
window clamped inward to ``[0, size - k]``) using a 3D-cube query tile
(default ``4x4x4 = 64`` queries per CTA) for Tensor Core saturation and
minimized K/V bounding-box memory traffic.

Also supports a halo-skipped query range ``[q_w_start, q_w_end)`` along W so
W-chunked attention reads full K/V context while computing and writing outputs
only for the core width columns.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_LOG2E = 1.4426950408889634
_INIT_M = tl.constexpr(-1.0e10)
_MASK_S = tl.constexpr(-1.0e20)


@triton.jit
def _cube_na3d_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    out_ptr,
    # Input tensor dimensions (T, H, W of Q/K/V)
    T,
    H,
    W,
    # Core query W slice [q_w_start, q_w_end) -> output has width W_out = q_w_end - q_w_start
    q_w_start,
    W_out,
    num_heads,
    # Strides for Q, K/V (K and V share strides for contiguous/matched buffers)
    qs_b,
    qs_t,
    qs_h,
    qs_w,
    qs_n,
    kvs_b,
    kvs_t,
    kvs_h,
    kvs_w,
    kvs_n,
    # Output strides
    os_b,
    os_t,
    os_h,
    os_w,
    os_n,
    # Pre-multiplied attention scale * log2(e)
    sm_scale_log2,
    # Grid counts
    n_h_blks,
    n_w_blks,
    # Compile-time constants
    KT: tl.constexpr,
    KH: tl.constexpr,
    KW: tl.constexpr,
    QT: tl.constexpr,
    QH: tl.constexpr,
    QW: tl.constexpr,
    KH_STEP: tl.constexpr,
    KW_STEP: tl.constexpr,
    HD: tl.constexpr,
):
    # 3D launch grid:
    #   axis 0: w_blk + h_blk * n_w_blks  (spatial locality in L2 cache)
    #   axis 1: t_blk
    #   axis 2: b * num_heads + nh
    pid_hw = tl.program_id(0)
    t_blk = tl.program_id(1)
    pid_bn = tl.program_id(2)

    w_blk = pid_hw % n_w_blks
    h_blk = pid_hw // n_w_blks

    b = pid_bn // num_heads
    nh = pid_bn % num_heads

    # int64 base pointers prevent overflow on 720p/1080p volumes while keeping
    # intra-frame (H, W, D) offsets in fast 32-bit registers.
    b64 = b.to(tl.int64)
    nh64 = nh.to(tl.int64)
    q_base = q_ptr + b64 * qs_b + nh64 * qs_n
    k_base = k_ptr + b64 * kvs_b + nh64 * kvs_n
    v_base = v_ptr + b64 * kvs_b + nh64 * kvs_n
    o_base = out_ptr + b64 * os_b + nh64 * os_n

    # 3D query coordinates inside this (QT, QH, QW) cube
    BLOCK_M: tl.constexpr = QT * QH * QW
    m_idx = tl.arange(0, BLOCK_M)
    qm_w = m_idx % QW
    qm_th = m_idx // QW
    qm_h = qm_th % QH
    qm_t = qm_th // QH

    t0 = t_blk * QT
    h0 = h_blk * QH
    wo0 = w_blk * QW

    tq = t0 + qm_t
    hq = h0 + qm_h
    wo = wo0 + qm_w
    wq = q_w_start + wo

    q_valid = (tq < T) & (hq < H) & (wo < W_out)
    tq_safe = tl.minimum(tq, T - 1)
    hq_safe = tl.minimum(hq, H - 1)
    wq_safe = tl.minimum(wq, W - 1)

    d_off = tl.arange(0, HD)

    # Load Q tile [BLOCK_M, HD]
    q_offs = (
        tq_safe.to(tl.int64)[:, None] * qs_t
        + (hq_safe[:, None] * qs_h + wq_safe[:, None] * qs_w + d_off[None, :]).to(tl.int64)
    )
    q_blk = tl.load(q_base + q_offs, mask=q_valid[:, None], other=0.0)

    # Per-query NATTEN windows (exact inward clamping at boundaries)
    HALF_T: tl.constexpr = KT // 2
    HALF_H: tl.constexpr = KH // 2
    HALF_W: tl.constexpr = KW // 2

    t_lo_q = tl.minimum(tl.maximum(tq_safe - HALF_T, 0), T - KT)
    t_hi_q = t_lo_q + KT
    h_lo_q = tl.minimum(tl.maximum(hq_safe - HALF_H, 0), H - KH)
    h_hi_q = h_lo_q + KH
    w_lo_q = tl.minimum(tl.maximum(wq_safe - HALF_W, 0), W - KW)
    w_hi_q = w_lo_q + KW

    # Cube-wide union bounding box of keys: [kt_lo, kt_hi) x [kh_lo, kh_hi) x [kw_lo, kw_hi)
    t_last = tl.minimum(t0 + QT - 1, T - 1)
    h_last = tl.minimum(h0 + QH - 1, H - 1)
    w_first = q_w_start + wo0
    w_last = tl.minimum(q_w_start + wo0 + QW - 1, q_w_start + W_out - 1)

    kt_lo = tl.minimum(tl.maximum(t0 - HALF_T, 0), T - KT)
    kt_hi = tl.minimum(tl.maximum(t_last - HALF_T, 0), T - KT) + KT

    kh_lo = tl.minimum(tl.maximum(h0 - HALF_H, 0), H - KH)
    kh_hi = tl.minimum(tl.maximum(h_last - HALF_H, 0), H - KH) + KH

    kw_lo = tl.minimum(tl.maximum(w_first - HALF_W, 0), W - KW)
    kw_hi = tl.minimum(tl.maximum(w_last - HALF_W, 0), W - KW) + KW

    # Loop-invariant W offsets and visibility mask for BLOCK_N = KH_STEP * KW_STEP.
    # KW_STEP is power-of-2 >= QW + KW - 1 -> zero runtime integer div/mod.
    BLOCK_N: tl.constexpr = KH_STEP * KW_STEP
    n_idx = tl.arange(0, BLOCK_N)
    nh_off = n_idx // KW_STEP
    nw_off = n_idx % KW_STEP

    kw = kw_lo + nw_off
    kw_in = kw < kw_hi
    kw_safe = tl.minimum(kw, W - 1)

    # Note: w_hi_q <= kw_hi for all queries in the cube, so (kw < w_hi_q) implies kw_in.
    mask_w = (kw[None, :] >= w_lo_q[:, None]) & (kw[None, :] < w_hi_q[:, None])
    # Shared int32 intra-frame W+D offsets for both K and V
    kw_wd_offs = kw_safe[:, None] * kvs_w + d_off[None, :]

    # Online softmax accumulators in FP32.
    # Initializing m_i = -1e10 and setting masked logits to -1e20 ensures:
    #   - On all-masked rows: m_new == m_i -> alpha = exp2(0) = 1, and exp2(-1e20 - m_new) = 0.0
    #   - On first valid tile: alpha = exp2(-1e10 - m_new) = 0.0, masked exp2 = 0.0
    # Eliminating a second mask pass on p and cutting register pressure across the inner loop.
    m_i = tl.full((BLOCK_M,), _INIT_M, dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, HD), dtype=tl.float32)

    for tk in range(kt_lo, kt_hi):
        mask_t = (tk >= t_lo_q) & (tk < t_hi_q)
        mask_tw = mask_t[:, None] & mask_w

        t_off = tk.to(tl.int64) * kvs_t
        k_t_ptr = k_base + t_off
        v_t_ptr = v_base + t_off

        for hk0 in range(kh_lo, kh_hi, KH_STEP):
            hk = hk0 + nh_off
            hk_in = hk < kh_hi
            hk_safe = tl.minimum(hk, H - 1)
            kv_valid = hk_in & kw_in

            kv_offs = hk_safe[:, None] * kvs_h + kw_wd_offs
            k_blk = tl.load(k_t_ptr + kv_offs, mask=kv_valid[:, None], other=0.0)

            s = tl.dot(q_blk, tl.trans(k_blk)) * sm_scale_log2

            # Note: h_hi_q <= kh_hi for all queries in the cube, so (hk < h_hi_q) implies hk_in.
            vis = mask_tw & (hk[None, :] >= h_lo_q[:, None]) & (hk[None, :] < h_hi_q[:, None])
            s = tl.where(vis, s, _MASK_S)

            m_new = tl.maximum(m_i, tl.max(s, axis=1))
            alpha = tl.math.exp2(m_i - m_new)
            p = tl.math.exp2(s - m_new[:, None])

            l_i = l_i * alpha + tl.sum(p, axis=1)

            v_blk = tl.load(v_t_ptr + kv_offs, mask=kv_valid[:, None], other=0.0)
            acc = acc * alpha[:, None] + tl.dot(p.to(v_blk.dtype), v_blk)
            m_i = m_new

    out = acc / tl.maximum(l_i, 1.0e-30)[:, None]
    o_offs = (
        tq_safe.to(tl.int64)[:, None] * os_t
        + (hq_safe[:, None] * os_h + tl.minimum(wo, W_out - 1)[:, None] * os_w + d_off[None, :]).to(tl.int64)
    )
    tl.store(o_base + o_offs, out.to(out_ptr.dtype.element_ty), mask=q_valid[:, None])


def _choose_tile_config(kt: int, kh: int, kw: int, t: int, h: int, w_out: int):
    """Select 3D query cube shape and inner K/V tile sizes."""
    qt = 4 if t >= 4 else (2 if t >= 2 else 1)
    qh = 4
    qw = 4
    if qt == 2:
        qh, qw = 4, 8
    elif qt == 1:
        qh, qw = 8, 8

    kw_union = qw + kw - 1
    kw_step = triton.next_power_of_2(max(8, kw_union))
    if kw_step <= 8:
        kh_step = 4
    elif kw_step <= 16:
        kh_step = 2
    else:
        kh_step = 1
    return qt, qh, qw, kh_step, kw_step


def cube_na3d(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    kernel_size: tuple[int, int, int] | list[int],
    scale: float | None = None,
    *,
    q_w_start: int = 0,
    q_w_end: int | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """3D-cube-tiled Neighborhood Attention (NATTEN non-causal semantics, dilation=1).

    Args:
        q, k, v: 6D CUDA tensors of shape ``(B, T, H, W, NH, HD)`` in BF16 or FP16.
        kernel_size: ``(kt, kh, kw)`` neighborhood sizes.
        scale: Attention scale factor. Defaults to ``HD ** -0.5``.
        q_w_start, q_w_end: Optional core query W slice ``[q_w_start, q_w_end)``
            for halo-skipped W-chunked attention. Output width is
            ``W_out = q_w_end - q_w_start``.
        out: Optional pre-allocated output tensor of shape ``(B, T, H, W_out, NH, HD)``.
    """
    if q.stride(-1) != 1 or k.stride(-1) != 1 or v.stride(-1) != 1 or k.stride() != v.stride():
        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()

    B, T, H, W, NH, HD = q.shape
    qs_b, qs_t, qs_h, qs_w, qs_n = q.stride(0), q.stride(1), q.stride(2), q.stride(3), q.stride(4)
    kvs_b, kvs_t, kvs_h, kvs_w, kvs_n = k.stride(0), k.stride(1), k.stride(2), k.stride(3), k.stride(4)

    assert HD in (16, 32, 64, 128), f"cube_na3d requires power-of-2 HD in (16, 32, 64, 128), got {HD}"

    kt = min(int(kernel_size[0]), T)
    kh = min(int(kernel_size[1]), H)
    kw = min(int(kernel_size[2]), W)

    if q_w_end is None:
        q_w_end = W
    W_out = q_w_end - q_w_start
    assert 0 <= q_w_start < q_w_end <= W

    if scale is None:
        scale = HD ** -0.5

    if out is None:
        out = torch.empty((B, T, H, W_out, NH, HD), device=q.device, dtype=q.dtype)

    os_b, os_t, os_h, os_w, os_n = out.stride(0), out.stride(1), out.stride(2), out.stride(3), out.stride(4)

    qt, qh, qw, kh_step, kw_step = _choose_tile_config(kt, kh, kw, T, H, W_out)

    n_t_blks = triton.cdiv(T, qt)
    n_h_blks = triton.cdiv(H, qh)
    n_w_blks = triton.cdiv(W_out, qw)

    grid = (n_w_blks * n_h_blks, n_t_blks, B * NH)

    with torch.cuda.device(q.device):
        _cube_na3d_kernel[grid](
            q, k, v, out,
            T, H, W,
            q_w_start, W_out, NH,
            qs_b, qs_t, qs_h, qs_w, qs_n,
            kvs_b, kvs_t, kvs_h, kvs_w, kvs_n,
            os_b, os_t, os_h, os_w, os_n,
            float(scale * _LOG2E),
            n_h_blks, n_w_blks,
            KT=kt,
            KH=kh,
            KW=kw,
            QT=qt,
            QH=qh,
            QW=qw,
            KH_STEP=kh_step,
            KW_STEP=kw_step,
            HD=HD,
            num_warps=4,
            num_stages=2,
        )
    return out
