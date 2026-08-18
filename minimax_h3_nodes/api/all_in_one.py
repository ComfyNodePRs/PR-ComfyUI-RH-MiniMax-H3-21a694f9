"""Consolidated entry nodes mirroring the product's two entrances.

Node A ``RHMiniMaxH3VideoGen`` covers the keyframe entrance (t2va / fl2va /
v2a — the mode is derived from which inputs are wired).  Node B
``RHMiniMaxH3RefGen`` covers the reference entrance (ref2va) with the product
limits from the official manual: <=9 images, <=3 videos, <=3 audios, <=12
files total, audio never alone.

Both are V3 ``io.ComfyNode`` classes registered directly in
``NODE_CLASS_MAPPINGS``: the V3 base class carries a full V1 compatibility
surface (``INPUT_TYPES`` / ``GET_NODE_INFO_V1``) and the executor detects V3
by class, so the RH loader's V1/V3 either/or at load time is not a problem.

``execute`` is an orchestrator: it instantiates the existing single-purpose
node classes and calls their methods, so every fingerprint check, preflight
and EncodeCache key stays exactly as on the granular path.  Component
selection is always canonical (the loaders' own defaults); non-canonical
weights go through the granular loaders plus the ``h3_model`` override input.

The pure helpers at the top are importable without ComfyUI so the local test
suite can cover mode inference and the validation rules.
"""

from __future__ import annotations

import hashlib
import itertools
import threading
import weakref
from collections.abc import Mapping
from typing import Any

from ..contracts import (
    H3_ASPECT_RATIOS,
    H3_MODEL_SCHEMA,
    H3_MODEL_SCHEMA_V2,
    H3_TASK_T2VA,
    validate_task_partition,
)
from ..runtime.h3_settings import (
    ACCEL_MODE_CHOICES,
    ACCEL_OFF,
    ATTENTION_BACKEND_CHOICES,
    CACHE_DIT_MC,
    CACHE_DIT_RDT_COOKBOOK,
    CACHE_DIT_WARMUP,
    CONVERTED_MODEL_NAME,
    AUDIO_VAE_FILENAME,
    INT8_TE_FILENAME,
    SAMPLER_MODE_CHOICES,
    SAMPLER_MODE_RES_MULTISTEP,
    VIDEO_VAE_FILENAME,
    VELOCITY_STRIDE,
    int8_dit_filename,
)

VIDEO_GEN_DEFAULT_DIT = int8_dit_filename("FL2VA")
REF_GEN_DEFAULT_DIT = int8_dit_filename("Ref2VA")
ALL_IN_ONE_DEFAULT_ADAPTER = "none"

# 官方手册「全能参考入口」的产品限制（使用手册 · 模型功能信息）
MAX_REF_IMAGES = 9
MAX_REF_VIDEOS = 3
MAX_REF_AUDIOS = 3
MAX_REF_TOTAL = 12

# 视频帧数档位：17n+5（最小 107 帧 ≈ 4.46s @24fps）
_FRAME_TIER_STEP = 17
_FRAME_TIER_OFFSET = 5
_FRAME_TIER_MIN = 107

MODE_T2VA = "t2va"
MODE_FL2VA = "fl2va"
MODE_V2A = "v2a"

_MEDIA_TOKEN_LOCK = threading.RLock()
_MEDIA_TOKENS: weakref.WeakKeyDictionary[Any, int] = weakref.WeakKeyDictionary()
_MEDIA_TOKEN_COUNTER = itertools.count(1)


def derive_video_gen_mode(
    *, first_frame: Any = None, last_frame: Any = None, source_video: Any = None
) -> str:
    """Which task the keyframe-entrance node runs, from what is wired."""

    has_keyframe = first_frame is not None or last_frame is not None
    if source_video is not None and has_keyframe:
        raise ValueError(
            "source_video 与 first/last_frame 不能同时连接："
            "配音（v2a）与首/尾帧生成（fl2va）是两种互斥的玩法"
        )
    if source_video is not None:
        return MODE_V2A
    if has_keyframe:
        return MODE_FL2VA
    return MODE_T2VA


def auto_v2a_duration_seconds(source_frame_count: int) -> float:
    """Largest 17n+5 frame tier that fits the source, as seconds at 24 fps.

    Requested durations align *up* to the next tier, so "the source's own
    length" always overshoots by a few frames; deriving the tier from the
    actual frame count removes that failure mode.
    """

    frames = int(source_frame_count)
    if frames < _FRAME_TIER_MIN:
        raise ValueError(
            f"源视频只有 {frames} 帧，不足最小档位 {_FRAME_TIER_MIN} 帧"
            "（约 4.46s @24fps）"
        )
    tier = frames - (frames - _FRAME_TIER_OFFSET) % _FRAME_TIER_STEP
    return tier / 24.0


def floor_dimension_to_32(value: int | None) -> int:
    """Keep 0 as auto; floor explicit dimensions to the nearest 32 multiple."""

    dimension = int(value or 0)
    if dimension <= 0:
        return 0
    return dimension - dimension % 32


def validate_reference_counts(
    *, image_count: int, video_count: int, audio_count: int,
    duration_seconds: float,
) -> None:
    """Mirror the official product limits for the reference entrance."""

    if image_count > MAX_REF_IMAGES:
        raise ValueError(f"参考图最多 {MAX_REF_IMAGES} 张，收到 {image_count}")
    if video_count > MAX_REF_VIDEOS:
        raise ValueError(f"参考视频最多 {MAX_REF_VIDEOS} 段，收到 {video_count}")
    if audio_count > MAX_REF_AUDIOS:
        raise ValueError(f"参考音频最多 {MAX_REF_AUDIOS} 段，收到 {audio_count}")
    total = image_count + video_count + audio_count
    if total > MAX_REF_TOTAL:
        raise ValueError(f"参考素材总数最多 {MAX_REF_TOTAL} 个，收到 {total}")
    if total == 0:
        raise ValueError("全能参考入口至少需要一个参考素材；纯文本请用 Video Gen 节点")
    if audio_count > 0 and image_count == 0 and video_count == 0:
        raise ValueError("音频不能单独作为参考，必须搭配图片或视频")
    # 上游同款规则：多个含音频的参考时无法从音频推导时长
    audio_bearing = audio_count + video_count  # 视频可能带音轨，保守计
    if float(duration_seconds) == 0.0 and audio_bearing > 1:
        raise ValueError(
            "存在多个可能含音频的参考时，duration_seconds 不能为 0（自动），请显式填时长"
        )


def _connected(values: Mapping[str, Any] | None) -> list[Any]:
    """Autogrow dict -> ordered list of connected slot values."""

    if not isinstance(values, Mapping):
        return []
    return [value for value in values.values() if value is not None]


def _runtime_fingerprint(value: Any) -> str:
    """Cheap process-local identity for static-stage cache admission.

    Upstream Comfy cache hits reuse the same tensor/media objects. Tensor
    storage identity plus its mutation version therefore avoids hashing entire
    videos while still invalidating an in-place edit.
    """
    if value is None or isinstance(value, (str, int, float, bool)):
        return repr(value)
    if isinstance(value, Mapping):
        for key in (
            "component_fingerprint", "text_encoder_fingerprint",
            "vae_fingerprint", "release_fingerprint", "target_fingerprint",
        ):
            if value.get(key):
                return f"{key}:{value[key]}"
        return "{" + ",".join(
            f"{key}:{_runtime_fingerprint(value[key])}"
            for key in sorted(value, key=str)
        ) + "}"
    if isinstance(value, (tuple, list)):
        return "[" + ",".join(_runtime_fingerprint(item) for item in value) + "]"
    if hasattr(value, "shape") and hasattr(value, "data_ptr"):
        try:
            tensor = value.detach().to(device="cpu").contiguous()
            raw = tensor.view(-1).view(dtype=getattr(__import__("torch"), "uint8"))
            digest = hashlib.sha256(raw.numpy().tobytes()).hexdigest()
            return "tensor:%s:%s:%s" % (
                tuple(int(x) for x in value.shape),
                value.dtype,
                digest,
            )
        except Exception:
            pass
    trim = getattr(value, "get_active_trim_window", None)
    try:
        trim_value = trim() if callable(trim) else None
    except Exception:
        trim_value = None
    try:
        with _MEDIA_TOKEN_LOCK:
            token = _MEDIA_TOKENS.get(value)
            if token is None:
                token = next(_MEDIA_TOKEN_COUNTER)
                _MEDIA_TOKENS[value] = token
    except (TypeError, ValueError):
        token = id(value)
    return f"object:{type(value).__module__}.{type(value).__qualname__}:{token}:{trim_value}"


def _static_conditioning_key(
    *, mode: str, prompt: str, model_root: str, dtype: str,
    target: Any, media: Any, text_encoder: Any, vae: Any,
) -> str:
    from ..runtime.encode_cache import workflow_cache_key

    return workflow_cache_key(
        "all-in-one-conditioning",
        mode,
        prompt.strip(),
        model_root,
        dtype,
        _runtime_fingerprint(target),
        _runtime_fingerprint(media),
        _runtime_fingerprint(text_encoder),
        _runtime_fingerprint(vae),
    )


def _select_linked_model_attention_backend(
    wrapper: Mapping[str, Any], backend: str
) -> dict[str, Any]:
    """Make the entry node's attention choice authoritative for linked DiTs."""

    normalized = str(backend or "auto").strip().lower()
    if normalized not in ATTENTION_BACKEND_CHOICES:
        raise ValueError(f"未知 attention_backend: {backend!r}")
    selected = dict(wrapper)
    handle = selected.get("handle")
    transformer = getattr(handle, "model", None)
    modules = getattr(transformer, "modules", None)
    if callable(modules):
        for module in modules():
            if hasattr(module, "attention_backend"):
                module.attention_backend = normalized
    selected["attention_backend"] = normalized
    return selected


try:  # ComfyUI runtime only; the local test environment has neither comfy nor torch
    from comfy_api.latest import io
except ImportError:  # pragma: no cover - exercised in-container
    io = None


if io is not None:
    from ._shared import (
        AV_LATENT_TYPE,
        CATEGORY,
        MODEL_TYPE,
        SAMPLER_CONFIG_TYPE,
        TEXT_ENCODER_TYPE,
        VAE_BUNDLE_TYPE,
        _require_wrapper_schema,
    )
    from .conditioning import (
        MiniMaxH3FL2VAEncode,
        MiniMaxH3FL2VAFirstFrameCondition,
        MiniMaxH3FL2VALastFrameCondition,
        MiniMaxH3Ref2VAAudioReference,
        MiniMaxH3Ref2VAEncode,
        MiniMaxH3Ref2VAImageReference,
        MiniMaxH3Ref2VAVideoReference,
        MiniMaxH3T2VATextEncode,
    )
    from .decode import MiniMaxH3DecodeAV
    from .loaders import (
        MiniMaxH3DirectModelLoader,
        MiniMaxH3DirectTextEncoderLoader,
        MiniMaxH3DirectVAELoader,
        MiniMaxH3ModelLoader,
        MiniMaxH3TextEncoderLoader,
        MiniMaxH3VAELoader,
    )
    from .sampling_nodes import (
        MiniMaxH3DualSigmaSampler,
        MiniMaxH3EmptyAVLatent,
        MiniMaxH3EncodeVideoAVLatent,
    )
    from .targets import (
        MiniMaxH3FL2VATarget,
        MiniMaxH3Ref2VATarget,
        MiniMaxH3T2VATarget,
    )

    _ModelIO = io.Custom(MODEL_TYPE)
    _AVLatentIO = io.Custom(AV_LATENT_TYPE)
    _SamplerConfigIO = io.Custom(SAMPLER_CONFIG_TYPE)
    _TextEncoderIO = io.Custom(TEXT_ENCODER_TYPE)
    _VaeBundleIO = io.Custom(VAE_BUNDLE_TYPE)

    def _common_widgets() -> list:
        return [
            io.String.Input("prompt", multiline=True, default="",
                            tooltip="提示词；引用素材用 图N/视频N/音频N（按各类型接入顺序编号）"),
            io.Combo.Input(
                "aspect_ratio", options=list(H3_ASPECT_RATIOS), default="16:9",
                tooltip="auto 仅在有图片/视频素材可参照时可用",
            ),
            io.Int.Input("width", default=0, min=0, step=32,
                         tooltip="0 = 按 aspect_ratio 自动解析；非 32 倍数向下取整"),
            io.Int.Input("height", default=0, min=0, step=32,
                         tooltip="0 = 按 aspect_ratio 自动解析；非 32 倍数向下取整"),
            io.Float.Input(
                "duration_seconds", default=5.0, min=0.0, max=15.0, step=0.1,
                tooltip="0 = 自动（配音模式取源视频最大档位；参考模式从唯一音频推导）",
            ),
            io.Int.Input(
                "seed", default=42, min=0, max=(1 << 63) - 1,
                control_after_generate=True,
                tooltip="随机种子；同参同种子可复现",
            ),
            io.Int.Input(
                "steps", default=21, min=2, max=1000,
                tooltip="采样 sigma 点数；res_multistep 推荐 21（20 次 DiT）≈ euler-50 质量",
            ),
            io.Float.Input("video_shift", default=12.0, min=0.01, max=100.0, step=0.01,
                           tooltip="视频流 flow shift；官方默认 12.0"),
            io.Float.Input("audio_shift", default=3.0, min=0.01, max=100.0, step=0.01,
                           tooltip="音频流 flow shift；官方默认 3.0"),
            io.Combo.Input(
                "sampler_mode", options=list(SAMPLER_MODE_CHOICES),
                default=SAMPLER_MODE_RES_MULTISTEP,
                tooltip="res_multistep=二阶多步（推荐，21 点）；euler=官方一阶（50 点）",
            ),
            io.DynamicCombo.Input(
                "accel",
                tooltip="近似加速档位；off=关闭。manual-* 档展开对应旋钮",
                options=[
                    *(
                        io.DynamicCombo.Option(choice, [])
                        for choice in ACCEL_MODE_CHOICES
                        if choice not in ("manual-velocity", "manual-cache-dit")
                    ),
                    io.DynamicCombo.Option(
                        "manual-velocity",
                        [io.Int.Input("velocity_stride", default=VELOCITY_STRIDE, min=1, max=32,
                                      tooltip="DiT 刷新步距；1=精确无缓存")],
                    ),
                    io.DynamicCombo.Option(
                        "manual-cache-dit",
                        [
                            io.Float.Input("cache_dit_rdt",
                                           default=CACHE_DIT_RDT_COOKBOOK,
                                           min=0.0, max=1.0, step=0.01,
                                           tooltip="残差阈值，越大越快越糙"),
                            io.Int.Input("cache_dit_mc", default=CACHE_DIT_MC, min=1, max=32,
                                         tooltip="最大连续缓存步数"),
                            io.Int.Input("cache_dit_warmup",
                                         default=CACHE_DIT_WARMUP, min=0, max=64,
                                         tooltip="warmup 步数"),
                        ],
                    ),
                ],
            ),
            io.Boolean.Input(
                "allow_accel_with_res_multistep", default=False, optional=True,
                advanced=True,
                tooltip="允许 res_multistep 叠加 accel；未标定组合，默认关闭",
            ),
            io.Combo.Input(
                "attention_backend",
                options=list(ATTENTION_BACKEND_CHOICES),
                default="auto",
                optional=True,
                advanced=True,
                tooltip=(
                    "DiT 注意力：auto=服从 ComfyUI 本体，sdpa=PyTorch SDPA，"
                    "sage=强制 SageAttention（未安装会明确报错），"
                    "ck=Comfy Kitchen INT8（同 --use-ck-attention，未就绪会报错）"
                ),
            ),
        ]

    def _model_links() -> list:
        """External loader overrides, rendered above the media slots.

        All three default to the converted model directory.  They are separate
        inputs because the components do not have to live in the same tree:
        int8_convrot weights are flat files under
        ``models/MiniMax-H3-INT8-CONVROT/`` (or legacy ``models/MiniMax-H3/``), while
        the original release is sharded under
        ``models/diffusers/MiniMax-H3/<partition>/``.  Binding the text encoder
        and VAE to whatever tree the DiT came from makes those combinations
        unreachable, so each one can be connected on its own.
        """
        return [
            _ModelIO.Input(
                "h3_model", optional=True,
                tooltip=(
                    "覆盖内部 DiT 加载（如 Loader→FrameRate 链）；留空自动加载转换模型。"
                    "接入后仍由本节点的 attention_backend 决定注意力实现"
                ),
            ),
            _TextEncoderIO.Input(
                "h3_text_encoder", optional=True,
                tooltip=(
                    "覆盖内部文本编码器加载；留空自动加载转换模型。"
                    "DiT 与文本编码器不在同一权重目录时（如 int8 DiT + 原始 TE）必须显式接入"
                ),
            ),
            _VaeBundleIO.Input(
                "h3_vae_bundle", optional=True,
                tooltip=(
                    "覆盖内部双 VAE 加载；留空自动加载转换模型。"
                    "需要混用不同目录的 VAE 权重时显式接入"
                ),
            ),
        ]

    def _common_links() -> list:
        return [
            _SamplerConfigIO.Input(
                "sampler_config", optional=True,
                tooltip="接 Sampler Config 节点填实验性旋钮；不接走默认",
            ),
        ]

    def _accel_values(accel: Mapping[str, Any] | str | None) -> dict[str, Any]:
        """DynamicCombo payload -> sampler kwargs with defaults."""

        if isinstance(accel, Mapping):
            value = str(accel.get("accel", ACCEL_OFF))
            get = accel.get
        else:  # plain string when submitted via API without sub-inputs
            value = str(accel or ACCEL_OFF)
            get = lambda _k, _d=None: _d  # noqa: E731
        return {
            "accel": value,
            "velocity_stride": int(get("velocity_stride", VELOCITY_STRIDE)
                                   or VELOCITY_STRIDE),
            "cache_dit_rdt": float(get("cache_dit_rdt", CACHE_DIT_RDT_COOKBOOK)
                                   or CACHE_DIT_RDT_COOKBOOK),
            "cache_dit_mc": int(get("cache_dit_mc", CACHE_DIT_MC) or CACHE_DIT_MC),
            "cache_dit_warmup": int(get("cache_dit_warmup", CACHE_DIT_WARMUP)
                                    if get("cache_dit_warmup", None) is not None
                                    else CACHE_DIT_WARMUP),
        }

    def _sample_and_decode(
        *, h3_model, conditioning, av_latent, vae_bundle, seed, sigma_points,
        video_shift, audio_shift, accel, sampler_mode,
        allow_accel_with_res_multistep, denoise_video, sampler_config,
        entry_telemetry=None, static_cache_hit=False,
    ):
        knobs = _accel_values(accel)
        sampled = MiniMaxH3DualSigmaSampler().sample(
            h3_model=h3_model,
            conditioning=conditioning,
            av_latent=av_latent,
            seed=int(seed),
            sigma_points=int(sigma_points),
            video_shift=float(video_shift),
            audio_shift=float(audio_shift),
            accel=knobs["accel"],
            denoise_video=bool(denoise_video),
            cache_dit_rdt=knobs["cache_dit_rdt"],
            cache_dit_mc=knobs["cache_dit_mc"],
            cache_dit_warmup=knobs["cache_dit_warmup"],
            velocity_stride=knobs["velocity_stride"],
            sampler_mode=str(sampler_mode),
            allow_accel_with_res_multistep=bool(allow_accel_with_res_multistep),
            sampler_config=sampler_config,
        )[0]
        if entry_telemetry is not None:
            sample_tel = sampled.get("telemetry")
            if not isinstance(sample_tel, dict):
                sample_tel = {}
            sample_tel["entry_stages_s"] = dict(entry_telemetry.stages)
            sample_tel["static_conditioning_cache_hit"] = bool(static_cache_hit)
            try:
                from ..runtime.component_cache import get_component_cache
                from ..runtime.encode_cache import get_encode_cache

                sample_tel["component_cache"] = get_component_cache().stats()
                sample_tel["encode_cache"] = get_encode_cache().stats()
            except Exception:
                pass
            sampled["telemetry"] = sample_tel
        frames, audio = MiniMaxH3DecodeAV().decode(vae_bundle, sampled)
        return frames, audio, sampled

    def _cached_component(kind: str, key: str, loader):
        from ..runtime.component_cache import get_component_cache

        return get_component_cache().get_or_load(kind, key, loader)[0]

    class MiniMaxH3VideoGen(io.ComfyNode):
        """Keyframe entrance: t2va / fl2va / v2a by wiring."""

        @classmethod
        def define_schema(cls):
            from ..contracts import H3_T2VA_PARTITION

            return io.Schema(
                node_id="RHMiniMaxH3VideoGen",
                display_name="RunningHub MiniMax H3 Video Gen (Text / Keyframes)",
                category=CATEGORY,
                description=(
                    "一体化生成节点（首/尾帧入口）。不连图 = 文生视频；连 "
                    "first/last_frame = 首尾帧生成；连 source_video = 给现有视频配音。"
                ),
                inputs=[
                    *_model_links(),
                    io.Image.Input(
                        "first_frame", optional=True,
                        tooltip="首帧（fl2va）；与 source_video 互斥",
                    ),
                    io.Image.Input(
                        "last_frame", optional=True,
                        tooltip="尾帧（fl2va），可单独使用；与 source_video 互斥",
                    ),
                    io.Video.Input(
                        "source_video", optional=True,
                        tooltip=(
                            "配音模式（v2a）：视频画面作为干净条件，仅生成音频。"
                            "素材应为 24fps；duration=0 自动取最大可用档位"
                        ),
                    ),
                    *_common_links(),
                    *_common_widgets(),
                ],
                outputs=[
                    io.Image.Output(display_name="frames"),
                    io.Audio.Output(display_name="audio"),
                    _AVLatentIO.Output(display_name="av_latent"),
                ],
            )

        @classmethod
        def execute(
            cls, prompt, aspect_ratio, duration_seconds,
            seed=42, steps=21, video_shift=12.0, audio_shift=3.0,
            sampler_mode=SAMPLER_MODE_RES_MULTISTEP, accel=ACCEL_OFF,
            width=0, height=0, allow_accel_with_res_multistep=False,
            dtype="auto", attention_backend="auto",
            first_frame=None, last_frame=None, source_video=None,
            sampler_config=None, h3_model=None,
            h3_text_encoder=None, h3_vae_bundle=None,
            model_root=CONVERTED_MODEL_NAME,
            sigma_points=None,
        ):
            from ..runtime.encode_cache import get_encode_cache
            from ..runtime.telemetry import H3Telemetry

            tel = H3Telemetry(enabled=True)
            dtype = "auto" if dtype is None else str(dtype)
            steps = steps if sigma_points is None else sigma_points
            width = floor_dimension_to_32(width)
            height = floor_dimension_to_32(height)
            attention_backend = str(attention_backend or "auto")
            frames_in = None
            keyframes = None
            with tel.stage("entry_target_prepare"):
                mode = derive_video_gen_mode(
                    first_frame=first_frame, last_frame=last_frame,
                    source_video=source_video,
                )
                if mode == MODE_FL2VA:
                    if first_frame is not None:
                        keyframes = MiniMaxH3FL2VAFirstFrameCondition().build(
                            first_frame, last_frame)[0]
                    else:
                        keyframes = MiniMaxH3FL2VALastFrameCondition().build(
                            last_frame)[0]
                    if float(duration_seconds) == 0.0:
                        raise ValueError("首尾帧模式必须显式填 duration_seconds")
                    target = MiniMaxH3FL2VATarget().build(
                        keyframes, str(aspect_ratio), float(duration_seconds),
                        int(width), int(height))[0]
                    static_media = (first_frame, last_frame)
                else:
                    if str(aspect_ratio) == "auto":
                        raise ValueError("纯文本/配音模式没有素材可参照，aspect_ratio 不能为 auto")
                    duration = float(duration_seconds)
                    if mode == MODE_V2A:
                        components = source_video.get_components()
                        frames_in = components.images
                        if duration == 0.0:
                            duration = auto_v2a_duration_seconds(
                                int(frames_in.shape[0]))
                    elif duration == 0.0:
                        raise ValueError("文生视频模式必须显式填 duration_seconds")
                    target = MiniMaxH3T2VATarget().build(
                        str(aspect_ratio), duration, int(width), int(height))[0]
                    # T2VA conditioning depends only on prompt/target. V2A's
                    # source frames belong to the seed-sensitive latent phase.
                    static_media = None

            static_key = _static_conditioning_key(
                mode=mode, prompt=prompt, model_root=str(model_root), dtype=dtype,
                target=target, media=static_media,
                text_encoder=h3_text_encoder, vae=h3_vae_bundle,
            )
            cached_conditioning = get_encode_cache().get(static_key)
            static_cache_hit = isinstance(cached_conditioning, Mapping)

            with tel.stage("entry_model_loader"):
                if h3_model is not None:
                    model = _select_linked_model_attention_backend(
                        h3_model, attention_backend
                    )
                elif mode == MODE_FL2VA:
                    model = _cached_component(
                        "dit", (
                            f"merged|fl2va|{VIDEO_GEN_DEFAULT_DIT}|"
                            f"lora={ALL_IN_ONE_DEFAULT_ADAPTER}|{model_root}|{dtype}|"
                            f"{attention_backend}"
                        ),
                        lambda: MiniMaxH3ModelLoader().load(
                            model_root, dtype,
                            transformer_path=VIDEO_GEN_DEFAULT_DIT,
                            attention_backend=attention_backend,
                            adapter=ALL_IN_ONE_DEFAULT_ADAPTER,
                        )[0],
                    )
                else:
                    model = _cached_component(
                        "dit", (
                            f"direct|fl2va|{VIDEO_GEN_DEFAULT_DIT}|{model_root}|"
                            f"{dtype}|{attention_backend}"
                        ),
                        lambda: MiniMaxH3DirectModelLoader().load(
                            model_root, dtype,
                            transformer_path=VIDEO_GEN_DEFAULT_DIT,
                            attention_backend=attention_backend,
                        )[0],
                    )

            if mode != MODE_FL2VA:
                model = _require_wrapper_schema(
                    model,
                    (H3_MODEL_SCHEMA, H3_MODEL_SCHEMA_V2),
                    "h3_model",
                )
                validate_task_partition(H3_TASK_T2VA, model.get("partition"))

            with tel.stage("entry_vae_loader"):
                if h3_vae_bundle is not None:
                    vae = h3_vae_bundle
                elif mode == MODE_FL2VA:
                    vae = _cached_component(
                        "vae", f"merged|fl2va|{model_root}",
                        lambda: MiniMaxH3VAELoader().load(
                            model_root,
                            video_vae_path=VIDEO_VAE_FILENAME,
                            audio_vae_path=AUDIO_VAE_FILENAME,
                            partition="FL2VA",
                        )[0],
                    )
                else:
                    vae = _cached_component(
                        "vae", f"direct|fl2va|{model_root}",
                        lambda: MiniMaxH3DirectVAELoader().load(
                            model_root,
                            video_vae_path=VIDEO_VAE_FILENAME,
                            audio_vae_path=AUDIO_VAE_FILENAME,
                        )[0],
                    )

            if static_cache_hit:
                conditioning = dict(cached_conditioning)
            else:
                with tel.stage("entry_text_encoder_loader"):
                    if h3_text_encoder is not None:
                        te = h3_text_encoder
                    elif mode == MODE_FL2VA:
                        te = _cached_component(
                            "text_encoder", f"merged|fl2va|{model_root}|{dtype}",
                            lambda: MiniMaxH3TextEncoderLoader().load(
                                model_root, dtype,
                                text_encoder_path=INT8_TE_FILENAME,
                                partition="FL2VA",
                            )[0],
                        )
                    else:
                        te = _cached_component(
                            "text_encoder", f"direct|fl2va|{model_root}|{dtype}",
                            lambda: MiniMaxH3DirectTextEncoderLoader().load(
                                model_root, dtype,
                                text_encoder_path=INT8_TE_FILENAME,
                            )[0],
                        )
                with tel.stage("entry_conditioning_encode"):
                    if mode == MODE_FL2VA:
                        conditioning = MiniMaxH3FL2VAEncode().encode(
                            te, vae, target, keyframes, prompt)[0]
                    else:
                        conditioning = MiniMaxH3T2VATextEncode().encode(
                            te, prompt)[0]
                get_encode_cache().put(static_key, conditioning)

            with tel.stage("entry_latent_prepare"):
                av_latent = MiniMaxH3EmptyAVLatent().generate(target)[0]
                denoise_video = True
                if mode == MODE_V2A:
                    import comfy.utils

                    # Encode 是裁剪不缩放，先缩放到 target 分辨率
                    scaled = comfy.utils.common_upscale(
                        frames_in.movedim(-1, 1),
                        int(target["width"]), int(target["height"]),
                        "lanczos", "center",
                    ).movedim(1, -1)
                    av_latent = MiniMaxH3EncodeVideoAVLatent().encode(
                        vae, av_latent, scaled, int(seed))[0]
                    denoise_video = False

            frames, audio, sampled = _sample_and_decode(
                h3_model=model, conditioning=conditioning, av_latent=av_latent,
                vae_bundle=vae, seed=seed, sigma_points=steps,
                video_shift=video_shift, audio_shift=audio_shift, accel=accel,
                sampler_mode=sampler_mode,
                allow_accel_with_res_multistep=allow_accel_with_res_multistep,
                denoise_video=denoise_video, sampler_config=sampler_config,
                entry_telemetry=tel, static_cache_hit=static_cache_hit,
            )
            return io.NodeOutput(frames, audio, sampled)

    class MiniMaxH3RefGen(io.ComfyNode):
        """Reference entrance: ref2va with the product's 9/3/3/12 limits."""

        @classmethod
        def define_schema(cls):
            from ..contracts import H3_REF2VA_PARTITION

            return io.Schema(
                node_id="RHMiniMaxH3RefGen",
                display_name="RunningHub MiniMax H3 Video Gen (References)",
                category=CATEGORY,
                description=(
                    "一体化生成节点（全能参考入口）。图片 ≤9、视频 ≤3、音频 ≤3"
                    "（不能单独）、总数 ≤12；顺序按 图片→视频→音频 进入序列。"
                ),
                inputs=[
                    *_model_links(),
                    io.Autogrow.Input(
                        "images",
                        template=io.Autogrow.TemplatePrefix(
                            input=io.Image.Input("image", tooltip="参考图；image_0 即提示词中的 图1，依此类推"),
                            prefix="image_", min=0, max=MAX_REF_IMAGES,
                        ),
                    ),
                    io.Autogrow.Input(
                        "videos",
                        template=io.Autogrow.TemplatePrefix(
                            input=io.Video.Input("video", tooltip="参考视频（video_0=视频1）；带音轨时自动兼作音频参考"),
                            prefix="video_", min=0, max=MAX_REF_VIDEOS,
                        ),
                    ),
                    io.Autogrow.Input(
                        "audios",
                        template=io.Autogrow.TemplatePrefix(
                            input=io.Audio.Input("audio", tooltip="参考音频（audio_0=音频1）；必须搭配图片或视频"),
                            prefix="audio_", min=0, max=MAX_REF_AUDIOS,
                        ),
                    ),
                    io.Combo.Input(
                        "ref_image_size", options=["match", "max"],
                        default="match", optional=True, advanced=True,
                        tooltip="参考图入序列的分辨率策略：match=贴合 target，max=上限",
                    ),
                    *_common_links(),
                    *_common_widgets(),
                ],
                outputs=[
                    io.Image.Output(display_name="frames"),
                    io.Audio.Output(display_name="audio"),
                    _AVLatentIO.Output(display_name="av_latent"),
                ],
            )

        @classmethod
        def execute(
            cls, prompt, aspect_ratio, duration_seconds,
            seed=42, steps=21, video_shift=12.0, audio_shift=3.0,
            sampler_mode=SAMPLER_MODE_RES_MULTISTEP, accel=ACCEL_OFF,
            width=0, height=0, allow_accel_with_res_multistep=False,
            dtype="auto", attention_backend="auto", ref_image_size="match",
            images=None, videos=None, audios=None,
            sampler_config=None, h3_model=None,
            h3_text_encoder=None, h3_vae_bundle=None,
            model_root=CONVERTED_MODEL_NAME,
            sigma_points=None,
        ):
            from ..runtime.encode_cache import get_encode_cache
            from ..runtime.telemetry import H3Telemetry

            tel = H3Telemetry(enabled=True)
            dtype = "auto" if dtype is None else str(dtype)
            steps = steps if sigma_points is None else sigma_points
            width = floor_dimension_to_32(width)
            height = floor_dimension_to_32(height)
            attention_backend = str(attention_backend or "auto")
            with tel.stage("entry_target_prepare"):
                image_list = _connected(images)
                video_list = _connected(videos)
                audio_list = _connected(audios)
                validate_reference_counts(
                    image_count=len(image_list), video_count=len(video_list),
                    audio_count=len(audio_list),
                    duration_seconds=float(duration_seconds),
                )
                references = None
                for image in image_list:
                    references = MiniMaxH3Ref2VAImageReference().append(
                        image, references)[0]
                for video in video_list:
                    references = MiniMaxH3Ref2VAVideoReference().append(
                        video, "video", references)[0]
                for audio in audio_list:
                    references = MiniMaxH3Ref2VAAudioReference().append(
                        audio, references)[0]
                target = MiniMaxH3Ref2VATarget().build(
                    references, str(aspect_ratio), float(duration_seconds),
                    int(width), int(height))[0]

            static_key = _static_conditioning_key(
                mode="ref2va", prompt=prompt, model_root=str(model_root),
                dtype=dtype, target=target,
                media=(image_list, video_list, audio_list, str(ref_image_size or "match")),
                text_encoder=h3_text_encoder, vae=h3_vae_bundle,
            )
            cached_conditioning = get_encode_cache().get(static_key)
            static_cache_hit = isinstance(cached_conditioning, Mapping)

            with tel.stage("entry_model_loader"):
                if h3_model is not None:
                    model = _select_linked_model_attention_backend(
                        h3_model, attention_backend
                    )
                else:
                    model = _cached_component(
                        "dit", (
                            f"merged|ref2va|{REF_GEN_DEFAULT_DIT}|"
                            f"lora={ALL_IN_ONE_DEFAULT_ADAPTER}|{model_root}|{dtype}|"
                            f"{attention_backend}"
                        ),
                        lambda: MiniMaxH3ModelLoader().load(
                            model_root, dtype,
                            transformer_path=REF_GEN_DEFAULT_DIT,
                            attention_backend=attention_backend,
                            adapter=ALL_IN_ONE_DEFAULT_ADAPTER,
                        )[0],
                    )
            with tel.stage("entry_vae_loader"):
                vae = h3_vae_bundle or _cached_component(
                    "vae", f"merged|ref2va|{model_root}",
                    lambda: MiniMaxH3VAELoader().load(
                        model_root,
                        video_vae_path=VIDEO_VAE_FILENAME,
                        audio_vae_path=AUDIO_VAE_FILENAME,
                        partition="Ref2VA",
                    )[0],
                )

            if static_cache_hit:
                conditioning = dict(cached_conditioning)
            else:
                with tel.stage("entry_text_encoder_loader"):
                    te = h3_text_encoder or _cached_component(
                        "text_encoder", f"merged|ref2va|{model_root}|{dtype}",
                        lambda: MiniMaxH3TextEncoderLoader().load(
                            model_root, dtype,
                            text_encoder_path=INT8_TE_FILENAME,
                            partition="Ref2VA",
                        )[0],
                    )
                with tel.stage("entry_conditioning_encode"):
                    conditioning = MiniMaxH3Ref2VAEncode().encode(
                        te, vae, target, references, prompt,
                        str(ref_image_size or "match"))[0]
                get_encode_cache().put(static_key, conditioning)

            with tel.stage("entry_latent_prepare"):
                av_latent = MiniMaxH3EmptyAVLatent().generate(target)[0]

            frames, audio, sampled = _sample_and_decode(
                h3_model=model, conditioning=conditioning, av_latent=av_latent,
                vae_bundle=vae, seed=seed, sigma_points=steps,
                video_shift=video_shift, audio_shift=audio_shift, accel=accel,
                sampler_mode=sampler_mode,
                allow_accel_with_res_multistep=allow_accel_with_res_multistep,
                denoise_video=True, sampler_config=sampler_config,
                entry_telemetry=tel, static_cache_hit=static_cache_hit,
            )
            return io.NodeOutput(frames, audio, sampled)

    ALL_IN_ONE_NODES = {
        "RHMiniMaxH3VideoGen": MiniMaxH3VideoGen,
        "RHMiniMaxH3RefGen": MiniMaxH3RefGen,
    }
    ALL_IN_ONE_DISPLAY_NAMES = {
        "RHMiniMaxH3VideoGen": "RunningHub MiniMax H3 Video Gen (Text / Keyframes)",
        "RHMiniMaxH3RefGen": "RunningHub MiniMax H3 Video Gen (References)",
    }
else:  # pragma: no cover - local test environment without ComfyUI
    ALL_IN_ONE_NODES = {}
    ALL_IN_ONE_DISPLAY_NAMES = {}
