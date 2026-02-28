from __future__ import annotations

from typing_extensions import override
from comfy_api.latest import ComfyExtension, io

from .snaps_video_transition import SnapsVideoTransition


class SnapsVideoTransitionExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [SnapsVideoTransition]


async def comfy_entrypoint() -> SnapsVideoTransitionExtension:
    return SnapsVideoTransitionExtension()
