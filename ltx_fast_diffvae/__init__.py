# Copyright 2026 WhatDreamsCost
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""ComfyUI-LTX-Fast-DiffVAE core package (Apache-2.0)."""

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
