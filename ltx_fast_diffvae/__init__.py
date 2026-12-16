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

"""ComfyUI-LTX-Fast-DiffVAE core package (GPL-3.0)."""

from .comfy_patch import (
    PRESET_STAGE5_KERNELS,
    clone_and_patch_comfy_vae,
    patch_comfy_diffvae,
    unpatch_comfy_diffvae,
)
from .fused_ops import fused_swiglu_mlp, fused_w_chunked_attention, get_rope_tables_1d
from .na3d_triton import cube_na3d

__all__ = [
    "PRESET_STAGE5_KERNELS",
    "clone_and_patch_comfy_vae",
    "cube_na3d",
    "fused_swiglu_mlp",
    "fused_w_chunked_attention",
    "get_rope_tables_1d",
    "patch_comfy_diffvae",
    "unpatch_comfy_diffvae",
]
