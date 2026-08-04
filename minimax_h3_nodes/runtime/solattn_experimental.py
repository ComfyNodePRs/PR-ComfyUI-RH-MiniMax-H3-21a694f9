"""Experimental Sol-Attn sparse attention (arXiv 2607.24027), off by default.

Enabled per sampling run through the Sampler Config node; the JSON file at
``MINIMAX_H3_SOLATTN_CONFIG`` is a fallback so headless benchmarks can toggle
the path without a graph.

Only the generated video rows are sparsified.  Text, condition frames,
reference blocks and audio rows always attend exactly: sparsifying them costs
lip-sync and first-frame fidelity for a few percent of runtime.
"""

from __future__ import annotations

import json
import logging
import math
import os
import sys
from collections.abc import Mapping
from typing import Any

LOGGER = logging.getLogger("MiniMaxH3")

_BLOCK = 64
_HEAD_DIM = 128

_state: dict[str, Any] = {
    "cfg": None,
    "kernel": None,
    "sage": None,
    "video_start": 0,
    "expected_rows": 0,
    "fraction": None,
    "session_error": None,
    "sparse_calls": 0,
    "dense_calls": 0,
    "sage_calls": 0,
}


def _config_path() -> str:
    return os.environ.get(
        "MINIMAX_H3_SOLATTN_CONFIG", "/workspace/solattn_config.json"
    )


def _load_kernel(kernel_path: str = "", int8_qk: bool = False):
    """Load the vendored kernel, or one from ``kernel_path`` for A/B testing.

    ``int8_qk`` picks the Sage-style INT8-QK variant of the exact branch;
    upstream measured it quality-free and profitable for tau <= 1.5.
    """

    if kernel_path:
        if kernel_path not in sys.path:
            sys.path.insert(0, kernel_path)
        from solattn import sol_attn, sol_attn_int8  # type: ignore[import-not-found]
    else:
        from ..vendor.solattn import sol_attn, sol_attn_int8

    _state["kernel"] = sol_attn_int8 if int8_qk else sol_attn
    return _state["kernel"]


def begin_sampling(branch: Any, config: Mapping[str, Any] | None = None) -> None:
    """Resolve config, load the kernel, derive the exact-attention prefix."""

    _state.update(
        cfg=None, video_start=0, expected_rows=0, fraction=None,
        session_error=None, sparse_calls=0, dense_calls=0, sage_calls=0,
    )
    raw = dict(config) if isinstance(config, Mapping) else None
    if raw is None:
        path = _config_path()
        try:
            if not os.path.isfile(path):
                return
            with open(path, encoding="utf-8") as fh:
                raw = json.load(fh)
        except Exception as exc:
            LOGGER.warning("solattn: unreadable config %s (%s)", path, exc)
            return
    if not isinstance(raw, dict) or not raw.get("enabled"):
        return

    cfg = {
        "tau": float(raw.get("tau", 1.2)),
        "start_percent": float(raw.get("start_percent", 0.2)),
        "end_percent": float(raw.get("end_percent", 0.9)),
        "min_tokens": int(raw.get("min_tokens", 4096)),
        "int8_qk": bool(raw.get("int8_qk", False)),
        "dense_sage": bool(raw.get("dense_sage", False)),
    }
    if cfg["dense_sage"] and _state["sage"] is None:
        try:
            # Only the auto entry point: it dispatches to the Triton kernels on
            # sm_120, where this build's CUDA fp8 path silently returns garbage.
            from sageattention import sageattn

            _state["sage"] = sageattn
        except Exception as exc:
            LOGGER.warning("solattn: sageattention unavailable (%s)", exc)
            cfg["dense_sage"] = False
    kernel_path = str(raw.get("kernel_path") or "").strip() or os.environ.get(
        "MINIMAX_H3_SOLATTN_KERNEL_PATH", ""
    )
    try:
        _load_kernel(kernel_path, int8_qk=cfg["int8_qk"])
    except Exception as exc:
        # Missing or incompatible Triton lands here.  Sparse attention is an
        # optional accelerator, so a load failure must not fail the sampling.
        LOGGER.warning("solattn: kernel unavailable (%s), staying dense", exc)
        return

    # The last contiguous run of video rows is the generation target; anything
    # before it becomes an exact-KV sink.  Video rows are not always contiguous
    # because the layout differs per task:
    #   t2va   [text][audio][video]
    #   fl2va  [text][cond][audio][video]  <- the audio block splits video rows
    img_pos = branch.img_pos
    if int(img_pos.numel()) == 0:
        return
    sorted_pos = img_pos.sort().values
    expected_rows = int(sorted_pos[-1]) + 1
    gaps = (sorted_pos[1:] - sorted_pos[:-1] != 1).nonzero()
    video_start = int(sorted_pos[int(gaps[-1]) + 1]) if int(gaps.numel()) else int(sorted_pos[0])
    if video_start <= 0:
        LOGGER.warning("solattn: no conditioning prefix to use as sink")
        return
    _state.update(cfg=cfg, video_start=video_start, expected_rows=expected_rows)
    LOGGER.info(
        "solattn: on tau=%.2f window=[%.2f,%.2f) int8_qk=%s sink_rows=%d rows=%d",
        cfg["tau"], cfg["start_percent"], cfg["end_percent"],
        cfg["int8_qk"], video_start, expected_rows,
    )


def set_step_fraction(fraction: float) -> None:
    _state["fraction"] = float(fraction)


def end_sampling() -> None:
    if _state["cfg"] is not None:
        summary = {
            "sparse_calls": _state["sparse_calls"],
            "dense_calls": _state["dense_calls"],
            "sage_calls": _state["sage_calls"],
            "session_error": _state["session_error"],
            "tau": _state["cfg"]["tau"],
            "int8_qk": _state["cfg"]["int8_qk"],
            "video_start": _state["video_start"],
            "rows": _state["expected_rows"],
        }
        LOGGER.info("solattn: %s", summary)
        # Host log levels can swallow INFO, and "it ran without erroring" is not
        # evidence the sparse path engaged.  The stats file is that evidence.
        try:
            stats_path = os.path.splitext(_config_path())[0] + "_stats.jsonl"
            with open(stats_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(summary, ensure_ascii=False) + "\n")
        except Exception:
            pass
    _state.update(cfg=None, fraction=None)


def maybe_attention(query: Any, key: Any, value: Any, scale: float) -> Any:
    """Sparse attention over ``[rows, heads, head_dim]``, or None to stay dense."""

    cfg = _state["cfg"]
    if cfg is None or _state["session_error"] is not None:
        return None
    rows = int(query.shape[0])
    # Row count must match the layout begin_sampling derived, or the sink range
    # would land on the wrong tokens.
    if (
        rows != _state["expected_rows"]
        or rows < cfg["min_tokens"]
        or int(query.shape[-1]) != _HEAD_DIM
        or query.device.type != "cuda"
        or str(query.dtype) != "torch.bfloat16"
    ):
        _state["dense_calls"] += 1
        return None
    fraction = _state["fraction"]
    if fraction is None or not (
        cfg["start_percent"] <= fraction < cfg["end_percent"]
    ):
        if cfg["dense_sage"] and _state["sage"] is not None:
            try:
                out = _state["sage"](
                    query.unsqueeze(0), key.unsqueeze(0), value.unsqueeze(0),
                    tensor_layout="NHD", is_causal=False, sm_scale=float(scale),
                )
                _state["sage_calls"] += 1
                return out.squeeze(0)
            except Exception as exc:
                LOGGER.warning("solattn: sage failed, dense SDPA (%s)", exc)
                _state["sage"] = None
        _state["dense_calls"] += 1
        return None
    sink_stop = math.ceil(_state["video_start"] / _BLOCK)
    try:
        out = _state["kernel"](
            query.unsqueeze(0), key.unsqueeze(0), value.unsqueeze(0),
            scale=float(scale), tau=cfg["tau"], sink_blocks=(0, sink_stop),
        )
    except Exception as exc:
        # One failure disables sparse for the rest of the run: a kernel that
        # broke once will keep breaking, and half-sparse output is not comparable.
        _state["session_error"] = f"{type(exc).__name__}: {exc}"
        LOGGER.error("solattn: kernel failed, falling back to dense (%s)", exc)
        return None
    _state["sparse_calls"] += 1
    return out.squeeze(0)
