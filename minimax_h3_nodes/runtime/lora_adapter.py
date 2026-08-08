# SPDX-License-Identifier: Apache-2.0
"""MiniMax H3 PEFT LoRA mapping for ComfyUI ModelPatcher.

The released Diffusers adapter stores separate Q/K/V projections while the
native H3 port keeps a contiguous fused QKV matrix.  Patches therefore target
three output slices of the same weight.  No base weight is fused eagerly: the
active Comfy ModelPatcher owns patch application and DynamicVRAM residency.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping

from .comfy_native import load_torch_file

LORA_A_SUFFIX = ".lora_A.default.weight"
LORA_B_SUFFIX = ".lora_B.default.weight"
DEFAULT_LORA_ALPHA = 8.0


def _target_for_source(prefix: str, *, qkv_width: int):
    if prefix.startswith("transformer_blocks."):
        rest = prefix[len("transformer_blocks.") :]
        block_prefix = "blocks."
    elif prefix.startswith("token_refiner.refiner_blocks."):
        rest = prefix[len("token_refiner.refiner_blocks.") :]
        block_prefix = "token_refiner.blocks."
    else:
        raise ValueError(f"Unsupported MiniMax H3 LoRA module: {prefix}")

    block, separator, tail = rest.partition(".")
    if not separator or not block.isdigit():
        raise ValueError(f"Invalid MiniMax H3 LoRA block name: {prefix}")
    base = f"{block_prefix}{int(block)}"
    if tail == "attn.to_q":
        return (f"{base}.attn.qkv_proj.weight", (0, 0, qkv_width))
    if tail == "attn.to_k":
        return (f"{base}.attn.qkv_proj.weight", (0, qkv_width, qkv_width))
    if tail == "attn.to_v":
        return (f"{base}.attn.qkv_proj.weight", (0, qkv_width * 2, qkv_width))
    if tail == "attn.to_out.0":
        return f"{base}.attn.out_proj.weight"
    if tail == "ff.net.0.proj":
        return f"{base}.mlp.fc1.weight"
    if tail == "ff.net.2":
        return f"{base}.mlp.fc2.weight"
    raise ValueError(f"Unsupported MiniMax H3 LoRA target: {prefix}")


def _paired_lora_tensors(state: Mapping[str, Any]) -> dict[str, tuple[Any, Any]]:
    pairs: dict[str, list[Any | None]] = {}
    unsupported: list[str] = []
    for key, tensor in state.items():
        if key.endswith(LORA_A_SUFFIX):
            prefix = key[: -len(LORA_A_SUFFIX)]
            pairs.setdefault(prefix, [None, None])[0] = tensor
        elif key.endswith(LORA_B_SUFFIX):
            prefix = key[: -len(LORA_B_SUFFIX)]
            pairs.setdefault(prefix, [None, None])[1] = tensor
        elif not key.endswith(".alpha"):
            unsupported.append(key)
    if unsupported:
        raise ValueError(
            "MiniMax H3 LoRA contains unsupported tensors: "
            + ", ".join(unsupported[:5])
        )
    if not pairs:
        raise ValueError("MiniMax H3 LoRA contains no PEFT adapter tensors")
    missing = [
        name for name, values in pairs.items()
        if any(value is None for value in values)
    ]
    if missing:
        raise ValueError(f"MiniMax H3 LoRA has unpaired tensors: {missing[:5]}")
    return {name: (values[0], values[1]) for name, values in pairs.items()}


def apply_h3_lora(
    handle: Any,
    lora_path: str | Path,
    *,
    strength: float = 1.0,
    default_alpha: float = DEFAULT_LORA_ALPHA,
) -> tuple[Any, dict[str, Any]]:
    """Return a handle with an independently cloned, LoRA-patched patcher."""

    import math
    import torch

    if not math.isfinite(float(strength)) or float(strength) < 0.0:
        raise ValueError("MiniMax H3 LoRA strength must be finite and >= 0")
    path = Path(lora_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"MiniMax H3 LoRA not found: {path}")

    patcher = getattr(handle, "model_patcher", None)
    if patcher is None or not callable(getattr(patcher, "clone", None)):
        raise RuntimeError("MiniMax H3 LoRA requires ComfyUI ModelPatcher")
    model = getattr(handle, "model", None)
    if model is None:
        raise RuntimeError("MiniMax H3 model handle has no transformer")

    state = dict(load_torch_file(path))
    pairs = _paired_lora_tensors(state)
    qkv_width = int(model.config.attention_inner_dim)
    model_state = model.state_dict()
    to_load: dict[str, Any] = {}
    ranks: set[int] = set()
    for prefix, (down, up) in pairs.items():
        if down.ndim != 2 or up.ndim != 2 or int(down.shape[0]) != int(up.shape[1]):
            raise ValueError(
                f"Invalid MiniMax H3 LoRA matrices for {prefix}: "
                f"A{tuple(down.shape)} B{tuple(up.shape)}"
            )
        target = _target_for_source(prefix, qkv_width=qkv_width)
        target_key = target[0] if isinstance(target, tuple) else target
        target_shape = tuple(model_state[target_key].shape)
        expected_out = int(target[1][2]) if isinstance(target, tuple) else target_shape[0]
        if int(down.shape[1]) != target_shape[1] or int(up.shape[0]) != expected_out:
            raise ValueError(
                f"MiniMax H3 LoRA shape mismatch for {prefix} -> {target_key}: "
                f"A{tuple(down.shape)} B{tuple(up.shape)} target={target_shape}"
            )
        ranks.add(int(down.shape[0]))
        to_load[prefix] = target
        state.setdefault(f"{prefix}.alpha", torch.tensor(float(default_alpha)))
    if len(ranks) != 1:
        raise ValueError(f"MiniMax H3 LoRA uses mixed ranks: {sorted(ranks)}")

    try:
        import comfy.lora as comfy_lora
    except ImportError as exc:
        raise RuntimeError("MiniMax H3 LoRA requires ComfyUI's LoRA runtime") from exc
    patches = comfy_lora.load_lora(state, to_load, log_missing=False)
    if len(patches) != len(to_load):
        raise RuntimeError(
            f"MiniMax H3 LoRA mapped {len(patches)}/{len(to_load)} adapter sites"
        )
    cloned = patcher.clone()
    applied = cloned.add_patches(patches, strength_patch=float(strength))
    if len(applied) != len(patches):
        raise RuntimeError(
            f"MiniMax H3 ModelPatcher accepted {len(applied)}/{len(patches)} sites"
        )

    patched_handle = replace(handle, model_patcher=cloned)
    metadata = {
        "path": str(path),
        "name": path.name,
        "strength": float(strength),
        "rank": ranks.pop(),
        "alpha": float(default_alpha),
        "sites": len(patches),
    }
    return patched_handle, metadata


__all__ = ["DEFAULT_LORA_ALPHA", "apply_h3_lora"]
