"""ComfyUI custom nodes for direct, in-process MiniMax-H3 inference.

This package deliberately does not import or communicate with SGLang.  The
large runtime dependencies are imported lazily by the individual loader nodes.
"""

import os

# ComfyUI normally sets this before loading custom nodes.  Keep direct plugin
# imports safe in RH's CPU container as well (for registration diagnostics).
if os.environ.get("COMFYUI_TARGET", "").upper() == "CPU":
    from comfy.cli_args import args as _comfy_args

    _comfy_args.cpu = True

from .minimax_h3_nodes.nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

# Frontend-only: hoists the loader-override slots above the media slots. They
# are optional inputs, which ComfyUI always renders after the required ones, so
# schema order alone cannot place them on top.
WEB_DIRECTORY = "./web"

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
