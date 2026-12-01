"""ComfyUI-AppleDepthPro2: native ComfyUI implementation of Apple Depth Pro 2 (ml-depth-pro-2).

Sharp and temporally consistent metric monocular depth for single images and videos built
directly on ComfyUI's native ModelPatcher, comfy.ops.manual_cast, and optimized_attention
— with zero extra dependencies.
"""

from comfy_api.latest import ComfyExtension
from typing_extensions import override

from .apple_depth_pro_2.nodes import NODES


class AppleDepthPro2Extension(ComfyExtension):
    @override
    async def get_node_list(self):
        return list(NODES)


async def comfy_entrypoint() -> AppleDepthPro2Extension:
    return AppleDepthPro2Extension()


__all__ = ["AppleDepthPro2Extension", "comfy_entrypoint"]
