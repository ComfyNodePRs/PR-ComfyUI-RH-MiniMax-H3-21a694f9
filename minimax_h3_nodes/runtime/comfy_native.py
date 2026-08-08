# SPDX-License-Identifier: Apache-2.0
"""Late-bound access to ComfyUI's model lifecycle and checkpoint loader.

ComfyUI replaces ``CoreModelPatcher`` at runtime when DynamicVRAM/AIMDO is
enabled.  Imports in this module are deliberately lazy: the plugin remains
importable in plain PyTorch test environments, while a running ComfyUI process
always gets the currently selected native implementation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


def model_patcher_available() -> bool:
    try:
        import comfy.model_patcher as model_patcher
    except ImportError:
        return False
    return any(
        getattr(model_patcher, name, None) is not None
        for name in ("CoreModelPatcher", "ModelPatcher")
    )


def make_model_patcher(model: Any, *, load_device: Any, offload_device: Any, size: int):
    """Create ComfyUI's active core patcher, falling back for older builds."""

    try:
        import comfy.model_patcher as model_patcher
    except ImportError:
        return None
    cls = getattr(model_patcher, "CoreModelPatcher", None)
    if cls is None:
        cls = getattr(model_patcher, "ModelPatcher", None)
    if cls is None:
        return None
    return cls(
        model,
        load_device=load_device,
        offload_device=offload_device,
        size=int(size),
    )


def native_operations():
    """Comfy Linear constructor compatible with H3's meta streaming loader.

    AIMDO's base constructor may intentionally leave ``weight=None`` for a
    later ``load_state_dict`` call. H3 assigns each tensor itself, so this
    small subclass forces normal meta-parameter creation while retaining
    Comfy's cast hooks used by DynamicVRAM/VBAR.
    """

    try:
        import comfy.ops as comfy_ops
    except ImportError:
        return None
    operations = getattr(comfy_ops, "disable_weight_init", None)
    base = getattr(operations, "Linear", None)
    if base is None:
        return None

    class H3NativeLinear(base):
        def _load_from_state_dict(self, *args, **kwargs):
            return super()._load_from_state_dict(*args, **kwargs)

    class H3NativeOperations:
        Linear = H3NativeLinear

    return H3NativeOperations


def is_dynamic_patcher(patcher: Any) -> bool:
    """Whether ComfyUI owns fine-grained residency for this model."""

    if patcher is None:
        return False
    probe = getattr(patcher, "is_dynamic", None)
    if callable(probe):
        try:
            result = probe()
            # Mock/foreign patchers often synthesize arbitrary attributes;
            # only Comfy's explicit boolean contract enables native mode.
            if isinstance(result, bool):
                return result
        except (TypeError, RuntimeError):
            pass
    return type(patcher).__name__ == "ModelPatcherDynamic"


def module_nbytes(model: Any) -> int:
    """Physical parameter/buffer storage, de-duplicated by storage pointer."""

    total = 0
    seen: set[tuple[Any, ...]] = set()
    for tensor in (*model.parameters(), *model.buffers()):
        try:
            storage = tensor.untyped_storage()
            key = (tensor.device.type, tensor.device.index, storage.data_ptr())
            size = int(storage.nbytes())
        except (AttributeError, RuntimeError):
            key = (id(tensor),)
            size = int(tensor.numel() * tensor.element_size())
        if key not in seen:
            seen.add(key)
            total += size
    return total


def load_torch_file(path: str | Path) -> dict[str, Any]:
    """Load a shard through ComfyUI's mmap-aware loader when available."""

    try:
        import comfy.utils as comfy_utils
        import torch

        loader = getattr(comfy_utils, "load_torch_file", None)
        if callable(loader):
            return loader(
                str(path), safe_load=True, device=torch.device("cpu")
            )
    except ImportError:
        pass

    try:
        from safetensors.torch import load_file
    except ImportError as exc:
        raise RuntimeError("Loading H3 weights requires safetensors") from exc
    return load_file(str(path), device="cpu")
