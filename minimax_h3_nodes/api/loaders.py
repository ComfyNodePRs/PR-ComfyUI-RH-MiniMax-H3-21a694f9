"""Loader 节点。"""
from __future__ import annotations
from ._shared import *  # noqa: F403
from ..runtime.h3_settings import CONVERTED_MODEL_NAME


def _validate_dual_vae_inputs(video_vae_path, audio_vae_path):
    for value, label in (
        (video_vae_path, _COMPONENT_KIND_LABELS[VIDEO_VAE_DIRNAME]),
        (audio_vae_path, _COMPONENT_KIND_LABELS[AUDIO_VAE_DIRNAME]),
    ):
        if value is None:
            continue
        check = _validate_explicit_component_input(value, label)
        if check is not True:
            return check
    return True


def _load_dual_vae(
    model_root: str,
    video_vae_path: str,
    audio_vae_path: str,
    *,
    task: str,
    schema: str,
) -> dict:
    """Select and load the 24-channel video and 32-channel audio VAEs together.

    Both released weight sets stay FP32.  The video adapter independently
    applies FP16 autocast to decode operations where the source runtime does;
    exposing a generic weight dtype here would incorrectly suggest that BF16
    VAE weights are part of the H3 contract.
    """

    is_v2 = schema == H3_VAE_SCHEMA_V2
    normalized_task = normalize_task(task)
    video_selector = video_vae_path or _default_video_vae_model_name()
    audio_selector = audio_vae_path or _default_audio_vae_model_name()
    # 分区准入只需要一个组件作为 hint；audio 侧在 root 解析完成后单独校验。
    video_component = _selector_to_component_dirname(
        video_selector,
        VIDEO_VAE_DIRNAME,
        partition_for_task(normalized_task),
        model_root=model_root,
    )
    if is_v2:
        root, partition, release_info, sigma_scales = _resolve_release(
            model_root,
            task=normalized_task,
            required_component=video_component,
            required_files=("config.json",),
        )
    else:
        root, release_info, sigma_scales = _resolve_t2va_release(
            model_root,
            required_component=video_component,
            required_files=("config.json",),
        )
        partition = H3_T2VA_PARTITION
    selected_video, video_weights = _resolve_selected_vae_component(
        root, video_selector, kind=VIDEO_VAE_DIRNAME, partition=partition
    )
    selected_audio, audio_weights = _resolve_selected_vae_component(
        root, audio_selector, kind=AUDIO_VAE_DIRNAME, partition=partition
    )
    loader = _find_callable(
        _runtime_module("vae_adapter"),
        ("load_h3_vae_bundle",),
        "dual VAE",
    )
    # 两个组件路径都是正确性关键参数，不能走 _call_supported 的可丢弃调用路径：
    # 悄悄丢掉一个就会退回 model_root 下的另一份权重。
    bundle = loader(
        model_root=str(root),
        video_vae_path=str(selected_video),
        audio_vae_path=str(selected_audio),
        video_vae_weights=_optional_path(video_weights),
        audio_vae_weights=_optional_path(audio_weights),
        device="cpu",
        video_compute_dtype="float16",
        audio_compute_dtype="float32",
    )
    if bundle is None:
        raise RuntimeError("runtime.vae_adapter 返回了 None")
    wrapper = {
        "schema": schema,
        "bundle": bundle,
        "model_root": str(root),
        # vae_path 仍是 contracts 认定的主路径字段（video 侧）；audio 与两侧的
        # 单文件权重都作为 related path 折进同一个 component fingerprint。
        "vae_path": str(selected_video),
        "video_vae_path": str(selected_video),
        "audio_vae_path": str(selected_audio),
        **_weights_field("video_vae_weights_path", video_weights),
        **_weights_field("audio_vae_weights_path", audio_weights),
        "weight_dtype": "float32",
        "video_decode_compute": "float16_autocast",
        "partition": partition,
        "task": normalized_task,
        "release_metadata": release_info,
        "sigma_shift_scales": sigma_scales,
    }
    if is_v2:
        related_paths = {"audio_vae": selected_audio}
        if video_weights is not None:
            related_paths["video_vae_weights"] = video_weights
        if audio_weights is not None:
            related_paths["audio_vae_weights"] = audio_weights
        release_fingerprint = _release_fingerprint(root, partition, release_info)
        component_fingerprint = _component_fingerprint(
            release_fingerprint,
            "vae",
            selected_video,
            related_paths=related_paths,
        )
        wrapper.update(
            {
                "tasks": _supported_tasks_for_release(release_info, partition),
                "release_fingerprint": release_fingerprint,
                "component_fingerprint": component_fingerprint,
                "vae_fingerprint": component_fingerprint,
            }
        )
    return wrapper


def _attach_selected_lora(
    wrapper: dict,
    lora: str = "none",
    lora_strength: float = 1.0,
) -> dict:
    path = _resolve_h3_lora_selection(lora)
    if path is None:
        wrapper["lora"] = None
        return wrapper
    module = _runtime_module("lora_adapter")
    apply_lora = _find_callable(module, ("apply_h3_lora",), "H3 LoRA")
    patched_handle, metadata = apply_lora(
        wrapper["handle"], path, strength=float(lora_strength)
    )
    wrapper["handle"] = patched_handle
    wrapper["lora"] = metadata
    wrapper["lora_path"] = str(path)
    wrapper["lora_strength"] = float(lora_strength)
    return wrapper


def _validate_attention_backend(value: str) -> bool | str:
    normalized = str(value or "auto").strip().lower()
    if normalized not in ATTENTION_BACKEND_CHOICES:
        return f"未知 attention_backend: {value!r}"
    return True


class MiniMaxH3DirectModelLoader:
    """Load the native H3 DiT without a server or Diffusers pipeline."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model_root": _model_root_input(),
                "dtype": (
                    ["auto", "bfloat16", "float16"],
                    {
                        "default": "auto",
                        "tooltip": (
                            "auto/bfloat16 推荐；runtime 会保留 H3 指定的 fp32 层。"
                        ),
                    },
                ),
                "transformer_path": _component_dir_input("transformer", "DiT"),
            },
            "optional": {
                "attention_backend": (
                    list(ATTENTION_BACKEND_CHOICES),
                    {"default": "auto", "tooltip": "auto=服从 ComfyUI；sdpa=PyTorch；sage=SageAttention；ck=Comfy Kitchen INT8（同 --use-ck-attention）"},
                ),
            },
        }

    RETURN_TYPES = (MODEL_TYPE,)
    RETURN_NAMES = ("h3_model",)
    FUNCTION = "load"
    CATEGORY = f"{CATEGORY}/loaders"

    @classmethod
    def VALIDATE_INPUTS(
        cls,
        model_root="MiniMax-H3",
        transformer_path=None,
        attention_backend="auto",
        **kwargs,
    ):
        backend_check = _validate_attention_backend(attention_backend)
        if backend_check is not True:
            return backend_check
        if transformer_path is None:
            transformer_path = _default_dit_model_name(H3_T2VA_PARTITION)
        root_check = _validate_model_root_input(model_root=model_root, **kwargs)
        if root_check is not True:
            return root_check
        return _validate_explicit_component_input(transformer_path, "DiT")

    def load(
        self,
        model_root: str,
        dtype: str,
        transformer_path: str = "",
        attention_backend: str = "auto",
    ):
        selector = transformer_path or _default_dit_model_name(H3_T2VA_PARTITION)
        component_dir = _selector_to_component_dirname(
            selector, "transformer", H3_T2VA_PARTITION, model_root=model_root
        )
        root, release_info, sigma_scales = _resolve_t2va_release(
            model_root,
            required_component=component_dir,
            required_files=("config.json",),
        )
        selected_transformer, transformer_weights = _resolve_selected_component(
            root,
            selector,
            keys=("transformer", "dit"),
            label="DiT",
            partition=H3_T2VA_PARTITION,
            required_files=("config.json",),
        )
        module = _runtime_module("model_loader")
        loader = _find_callable(
            module,
            (
                "load_h3_model",
                "load_h3_transformer",
                "load_minimax_h3_model",
            ),
            "DiT",
        )
        if transformer_weights is not None:
            _require_parameter(loader, "transformer_weights", "DiT")
        handle = _call_supported(
            loader,
            model_root=str(root),
            root=str(root),
            partition=H3_T2VA_PARTITION,
            task=H3_TASK_T2VA,
            dtype=_runtime_dtype_name(dtype, allow_float32=False),
            dtype_name=_runtime_dtype_name(dtype, allow_float32=False),
            device="auto",
            offload_device="auto",
            transformer_path=str(selected_transformer),
            transformer_weights=_optional_path(transformer_weights),
            attention_backend=str(attention_backend or "auto"),
        )
        if handle is None:
            raise RuntimeError("runtime.model_loader 返回了 None")
        return (
            {
                "schema": H3_MODEL_SCHEMA,
                "handle": handle,
                "model_root": str(root),
                "partition": H3_T2VA_PARTITION,
                "task": H3_TASK_T2VA,
                "dtype": dtype,
                "attention_backend": str(attention_backend or "auto"),
                "transformer_path": str(selected_transformer),
                **_weights_field("transformer_weights_path", transformer_weights),
                "release_metadata": release_info,
                "sigma_shift_scales": sigma_scales,
            },
        )


class MiniMaxH3DirectTextEncoderLoader:
    """Load the Qwen3-VL-32B layer-50 conditioning encoder in process."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model_root": _model_root_input(),
                "dtype": (
                    ["auto", "bfloat16", "float16", "float32"],
                    {"default": "auto"},
                ),
                "text_encoder_path": _component_dir_input("text_encoder", "文本编码器"),
            },
        }

    RETURN_TYPES = (TEXT_ENCODER_TYPE,)
    RETURN_NAMES = ("h3_text_encoder",)
    FUNCTION = "load"
    CATEGORY = f"{CATEGORY}/loaders"

    @classmethod
    def VALIDATE_INPUTS(
        cls,
        model_root="MiniMax-H3",
        text_encoder_path=None,
        **kwargs,
    ):
        if text_encoder_path is None:
            text_encoder_path = _default_te_model_name()
        root_check = _validate_model_root_input(model_root=model_root, **kwargs)
        if root_check is not True:
            return root_check
        return _validate_explicit_component_input(
            text_encoder_path, "Text Encoder"
        )

    def load(
        self,
        model_root: str,
        dtype: str,
        text_encoder_path: str = "",
    ):
        selector = text_encoder_path or _default_te_model_name()
        component_dir = _selector_to_component_dirname(
            selector, "text_encoder", H3_T2VA_PARTITION, model_root=model_root
        )
        root, release_info, sigma_scales = _resolve_t2va_release(
            model_root,
            required_component=component_dir,
            required_files=("config.json",),
        )
        selected_text_encoder, text_encoder_weights = _resolve_selected_component(
            root,
            selector,
            keys=("text_encoder", "qwen3vl", "qwen"),
            label="Text Encoder",
            partition=H3_T2VA_PARTITION,
            required_files=("config.json",),
        )
        module = _runtime_module("qwen_encoder")
        loader = _find_callable(
            module,
            (
                "load_h3_text_encoder",
                "load_h3_qwen_encoder",
                "load_qwen_encoder",
            ),
            "Qwen3-VL",
        )
        if text_encoder_weights is not None:
            _require_parameter(loader, "text_encoder_weights", "Qwen3-VL")
        handle = _call_supported(
            loader,
            model_root=str(root),
            root=str(root),
            partition=H3_T2VA_PARTITION,
            dtype=_runtime_dtype_name(dtype),
            dtype_name=_runtime_dtype_name(dtype),
            device="auto",
            offload_device="cpu",
            text_encoder_path=str(selected_text_encoder),
            text_encoder_weights=_optional_path(text_encoder_weights),
        )
        if handle is None:
            raise RuntimeError("runtime.qwen_encoder 返回了 None")
        return (
            {
                "schema": H3_TEXT_ENCODER_SCHEMA,
                "handle": handle,
                "model_root": str(root),
                "dtype": dtype,
                "text_encoder_path": str(selected_text_encoder),
                **_weights_field("text_encoder_weights_path", text_encoder_weights),
                "partition": H3_T2VA_PARTITION,
                "task": H3_TASK_T2VA,
                "release_metadata": release_info,
                "sigma_shift_scales": sigma_scales,
            },
        )


class MiniMaxH3DirectVAELoader:
    """Load the native 24-channel video and 32-channel audio VAEs.

    Both released VAE weight sets stay FP32.  The video adapter independently
    applies FP16 autocast to decode operations where the source runtime does;
    exposing a generic weight dtype here would incorrectly suggest that BF16
    VAE weights are part of the H3 contract.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model_root": _model_root_input(),
                "video_vae_path": _video_vae_input(),
                "audio_vae_path": _audio_vae_input(),
            }
        }

    RETURN_TYPES = (VAE_BUNDLE_TYPE,)
    RETURN_NAMES = ("h3_vae_bundle",)
    FUNCTION = "load"
    CATEGORY = f"{CATEGORY}/loaders"

    @classmethod
    def VALIDATE_INPUTS(
        cls,
        model_root="MiniMax-H3",
        video_vae_path=None,
        audio_vae_path=None,
        **kwargs,
    ):
        root_check = _validate_model_root_input(model_root=model_root, **kwargs)
        if root_check is not True:
            return root_check
        return _validate_dual_vae_inputs(video_vae_path, audio_vae_path)

    def load(
        self,
        model_root: str,
        video_vae_path: str = "",
        audio_vae_path: str = "",
    ):
        return (
            _load_dual_vae(
                model_root,
                video_vae_path,
                audio_vae_path,
                task=H3_TASK_T2VA,
                schema=H3_VAE_SCHEMA,
            ),
        )


def _supported_tasks_for_release(
    metadata: Mapping[str, Any],
    partition: str,
) -> tuple[str, ...]:
    declared = metadata.get("tasks")
    if isinstance(declared, list) and declared and all(
        isinstance(item, str) and item for item in declared
    ):
        return tuple(str(item).strip().lower() for item in declared)
    return (
        (H3_TASK_T2VA, H3_TASK_FL2VA)
        if partition == H3_T2VA_PARTITION
        else (H3_TASK_REF2VA,)
    )


class _MiniMaxH3ExplicitModelLoader:
    """Partition-explicit v2 DiT loader shared by FL2VA and Ref2VA."""

    TASK = ""

    @classmethod
    def INPUT_TYPES(cls):
        partition = partition_for_task(cls.TASK)
        return {
            "required": {
                "model_root": _model_root_input(partition),
                "dtype": (
                    ["auto", "bfloat16", "float16"],
                    {
                        "default": "auto",
                        "tooltip": "auto/bfloat16 推荐；runtime 保留 H3 指定的 fp32 层。",
                    },
                ),
                "transformer_path": _component_dir_input(
                    "transformer", "DiT", partition
                ),
            },
            "optional": {
                "attention_backend": (
                    list(ATTENTION_BACKEND_CHOICES),
                    {"default": "auto", "tooltip": "auto=服从 ComfyUI；sdpa=PyTorch；sage=SageAttention；ck=Comfy Kitchen INT8（同 --use-ck-attention）"},
                ),
            }
        }

    RETURN_TYPES = (MODEL_TYPE,)
    RETURN_NAMES = ("h3_model",)
    FUNCTION = "load"
    CATEGORY = f"{CATEGORY}/loaders"

    @classmethod
    def VALIDATE_INPUTS(
        cls,
        model_root="MiniMax-H3",
        transformer_path=None,
        attention_backend="auto",
        **kwargs,
    ):
        backend_check = _validate_attention_backend(attention_backend)
        if backend_check is not True:
            return backend_check
        if transformer_path is None:
            transformer_path = _default_dit_model_name(partition_for_task(cls.TASK))
        root_check = _validate_model_root_input(model_root=model_root, **kwargs)
        if root_check is not True:
            return root_check
        return _validate_explicit_component_input(transformer_path, "DiT")

    def load(
        self,
        model_root: str,
        dtype: str,
        transformer_path: str = "",
        attention_backend: str = "auto",
    ):
        task = normalize_task(self.TASK)
        partition_hint = partition_for_task(task)
        selector = transformer_path or _default_dit_model_name(partition_hint)
        component_dir = _selector_to_component_dirname(
            selector, "transformer", partition_hint, model_root=model_root
        )
        root, partition, release_info, sigma_scales = _resolve_release(
            model_root,
            task=task,
            required_component=component_dir,
            required_files=("config.json",),
        )
        selected_transformer, transformer_weights = _resolve_selected_component(
            root,
            selector,
            keys=("transformer", "dit"),
            label="DiT",
            partition=partition,
            required_files=("config.json",),
        )
        loader = _find_callable(
            _runtime_module("model_loader"),
            ("load_h3_model",),
            "DiT",
        )
        # task/partition/explicit path are critical.  A runtime without this
        # exact contract must fail instead of silently loading FL weights.
        handle = loader(
            model_root=str(root),
            partition=partition,
            task=task,
            transformer_path=str(selected_transformer),
            transformer_weights=_optional_path(transformer_weights),
            dtype=_runtime_dtype_name(dtype, allow_float32=False),
            device="auto",
            offload_device="auto",
            attention_backend=str(attention_backend or "auto"),
        )
        if handle is None:
            raise RuntimeError("runtime.model_loader 返回了 None")
        release_fingerprint = _release_fingerprint(root, partition, release_info)
        component_fingerprint = _component_fingerprint(
            release_fingerprint,
            "transformer",
            selected_transformer,
            related_paths=(
                {"transformer_weights": transformer_weights}
                if transformer_weights is not None
                else None
            ),
        )
        return (
            {
                "schema": H3_MODEL_SCHEMA_V2,
                "handle": handle,
                "model_root": str(root),
                "partition": partition,
                "task": task,
                "tasks": _supported_tasks_for_release(release_info, partition),
                "dtype": dtype,
                "attention_backend": str(attention_backend or "auto"),
                "transformer_path": str(selected_transformer),
                **_weights_field("transformer_weights_path", transformer_weights),
                "release_metadata": release_info,
                "sigma_shift_scales": sigma_scales,
                "release_fingerprint": release_fingerprint,
                "component_fingerprint": component_fingerprint,
                "transformer_fingerprint": component_fingerprint,
            },
        )


class MiniMaxH3FL2VAModelLoader(_MiniMaxH3ExplicitModelLoader):
    TASK = H3_TASK_FL2VA
    DEPRECATED = True  # superseded by the merged partition loader


class MiniMaxH3Ref2VAModelLoader(_MiniMaxH3ExplicitModelLoader):
    TASK = H3_TASK_REF2VA
    DEPRECATED = True  # superseded by the merged partition loader


class _MiniMaxH3ExplicitTextEncoderLoader:
    """Partition-explicit v2 Qwen3-VL loader."""

    TASK = ""

    @classmethod
    def INPUT_TYPES(cls):
        partition = partition_for_task(cls.TASK)
        return {
            "required": {
                "model_root": _model_root_input(partition),
                "dtype": (
                    ["auto", "bfloat16", "float16", "float32"],
                    {"default": "auto"},
                ),
                "text_encoder_path": _component_dir_input(
                    "text_encoder", "文本编码器", partition
                ),
            }
        }

    RETURN_TYPES = (TEXT_ENCODER_TYPE,)
    RETURN_NAMES = ("h3_text_encoder",)
    FUNCTION = "load"
    CATEGORY = f"{CATEGORY}/loaders"

    @classmethod
    def VALIDATE_INPUTS(
        cls,
        model_root="MiniMax-H3",
        text_encoder_path=None,
        **kwargs,
    ):
        if text_encoder_path is None:
            text_encoder_path = _default_te_model_name()
        root_check = _validate_model_root_input(model_root=model_root, **kwargs)
        if root_check is not True:
            return root_check
        return _validate_explicit_component_input(
            text_encoder_path, "Text Encoder"
        )

    def load(
        self,
        model_root: str,
        dtype: str,
        text_encoder_path: str = "",
    ):
        task = normalize_task(self.TASK)
        partition_hint = partition_for_task(task)
        selector = text_encoder_path or _default_te_model_name()
        component_dir = _selector_to_component_dirname(
            selector, "text_encoder", partition_hint, model_root=model_root
        )
        root, partition, release_info, sigma_scales = _resolve_release(
            model_root,
            task=task,
            required_component=component_dir,
            required_files=("config.json",),
        )
        selected_text_encoder, text_encoder_weights = _resolve_selected_component(
            root,
            selector,
            keys=("text_encoder", "qwen3vl", "qwen"),
            label="Text Encoder",
            partition=partition,
            required_files=("config.json",),
        )
        loader = _find_callable(
            _runtime_module("qwen_encoder"),
            ("load_h3_text_encoder",),
            "Qwen3-VL",
        )
        handle = loader(
            model_root=str(root),
            partition=partition,
            require_multimodal_processor=True,
            text_encoder_path=str(selected_text_encoder),
            text_encoder_weights=_optional_path(text_encoder_weights),
            dtype=_runtime_dtype_name(dtype),
            device="auto",
            offload_device="cpu",
        )
        if handle is None:
            raise RuntimeError("runtime.qwen_encoder 返回了 None")
        tokenizer_component = Path(
            getattr(handle, "tokenizer_component_path", selected_text_encoder)
        ).resolve()
        processor_value = getattr(handle, "processor_component_path", None)
        processor_component = (
            Path(processor_value).resolve()
            if processor_value is not None
            else None
        )
        related_paths = {"tokenizer": tokenizer_component}
        if processor_component is not None:
            related_paths["processor"] = processor_component
        if text_encoder_weights is not None:
            related_paths["text_encoder_weights"] = text_encoder_weights
        release_fingerprint = _release_fingerprint(root, partition, release_info)
        component_fingerprint = _component_fingerprint(
            release_fingerprint,
            "text_encoder",
            selected_text_encoder,
            related_paths=related_paths,
        )
        return (
            {
                "schema": H3_TEXT_ENCODER_SCHEMA_V2,
                "handle": handle,
                "model_root": str(root),
                "partition": partition,
                "task": task,
                "tasks": _supported_tasks_for_release(release_info, partition),
                "dtype": dtype,
                "text_encoder_path": str(selected_text_encoder),
                **_weights_field("text_encoder_weights_path", text_encoder_weights),
                "tokenizer_path": str(tokenizer_component),
                **(
                    {"processor_path": str(processor_component)}
                    if processor_component is not None
                    else {}
                ),
                "release_metadata": release_info,
                "sigma_shift_scales": sigma_scales,
                "release_fingerprint": release_fingerprint,
                "component_fingerprint": component_fingerprint,
                "text_encoder_fingerprint": component_fingerprint,
            },
        )


class MiniMaxH3FL2VATextEncoderLoader(_MiniMaxH3ExplicitTextEncoderLoader):
    TASK = H3_TASK_FL2VA
    DEPRECATED = True  # superseded by the merged partition loader


class MiniMaxH3Ref2VATextEncoderLoader(_MiniMaxH3ExplicitTextEncoderLoader):
    TASK = H3_TASK_REF2VA
    DEPRECATED = True  # superseded by the merged partition loader


class _MiniMaxH3ExplicitVAELoader:
    """Partition-explicit v2 dual VAE loader."""

    TASK = ""

    @classmethod
    def INPUT_TYPES(cls):
        partition = partition_for_task(cls.TASK)
        return {
            "required": {
                "model_root": _model_root_input(partition),
                "video_vae_path": _video_vae_input(partition),
                "audio_vae_path": _audio_vae_input(partition),
            }
        }

    RETURN_TYPES = (VAE_BUNDLE_TYPE,)
    RETURN_NAMES = ("h3_vae_bundle",)
    FUNCTION = "load"
    CATEGORY = f"{CATEGORY}/loaders"

    @classmethod
    def VALIDATE_INPUTS(
        cls,
        model_root="MiniMax-H3",
        video_vae_path=None,
        audio_vae_path=None,
        **kwargs,
    ):
        root_check = _validate_model_root_input(model_root=model_root, **kwargs)
        if root_check is not True:
            return root_check
        return _validate_dual_vae_inputs(video_vae_path, audio_vae_path)

    def load(
        self,
        model_root: str,
        video_vae_path: str = "",
        audio_vae_path: str = "",
    ):
        return (
            _load_dual_vae(
                model_root,
                video_vae_path,
                audio_vae_path,
                task=normalize_task(self.TASK),
                schema=H3_VAE_SCHEMA_V2,
            ),
        )


class MiniMaxH3FL2VAVAELoader(_MiniMaxH3ExplicitVAELoader):
    TASK = H3_TASK_FL2VA
    DEPRECATED = True  # superseded by the merged partition loader


class MiniMaxH3Ref2VAVAELoader(_MiniMaxH3ExplicitVAELoader):
    TASK = H3_TASK_REF2VA
    DEPRECATED = True  # superseded by the merged partition loader




# --- Partition-selectable v2 loaders -----------------------------------------
# The FL2VA/Ref2VA pairs above differ only by a ``TASK`` constant, and for the
# text encoder and the dual VAE the two partitions ship byte-identical weights.
# These merged nodes take the partition as an input instead, so one node covers
# both.  The originals stay registered (deprecated) so saved graphs keep loading.

#: UI label -> task, in dropdown order.  FL2VA first: it also serves t2va/v2a.
_PARTITION_TASKS: dict[str, str] = {
    "FL2VA": H3_TASK_FL2VA,
    "Ref2VA": H3_TASK_REF2VA,
}
_PARTITION_DEFAULT = "FL2VA"


def _partition_input():
    return (
        list(_PARTITION_TASKS),
        {
            "default": _PARTITION_DEFAULT,
            "tooltip": (
                "权重分区。FL2VA 服务 t2va/fl2va/v2a，Ref2VA 服务 ref2va。"
                "文本编码器与双 VAE 在两个分区下是同一份权重，该选项只影响"
                "目录形式选择时的解析路径；DiT 则必须与任务匹配。"
            ),
        },
    )


def _merged_component_choices(prefix: str) -> list[str]:
    """Union of both partitions' candidates, FL2VA first, order preserved."""
    seen: set[str] = set()
    merged: list[str] = []
    for partition in (H3_T2VA_PARTITION, H3_REF2VA_PARTITION):
        for name in _component_model_choices(prefix, partition):
            if name not in seen:
                seen.add(name)
                merged.append(name)
    return merged


def _merged_component_input(prefix: str, label: str):
    choices = _merged_component_choices(prefix)
    _base_choices, spec = _component_dir_input(prefix, label, H3_T2VA_PARTITION)
    spec = dict(spec)
    spec["default"] = choices[0] if choices else ""
    return (choices, spec)


def _int8_dit_input():
    """The public DiT selector: exactly the two converted partition weights."""

    choices = [
        int8_dit_filename("FL2VA"),
        int8_dit_filename("Ref2VA"),
    ]
    return (
        choices,
        {
            "default": choices[0],
            "tooltip": "选择 FL2VA 或 Ref2VA 的 INT8 ConvRot DiT 权重。",
        },
    )


def _converted_component_input(filename: str, label: str):
    """A plain one-choice combo for a component in the converted bundle."""

    return (
        [filename],
        {
            "default": filename,
            "tooltip": f"使用转换模型包中的 {label} 权重。",
        },
    )


def _load_with_partition_fallback(loader, bound_load, *args, partition=None):
    """Run ``bound_load`` under ``partition``, or try each until one resolves.

    Only for components both partitions ship identically (text encoder, VAEs).

    The fallback exists because the standalone loader nodes have no partition
    widget — the weights are the same either way, so the knob would be noise.
    But the resolved partition is *also* stamped into the wrapper and later
    compared against the task (``validate_task_partition``), so "whichever
    resolves first" is only safe when the caller has no task in mind.  Callers
    that do know their task must pass ``partition`` explicitly; otherwise the
    FL2VA-first order would label a Ref2VA run as ``fl2va`` and fail encode.
    """
    if partition is not None:
        loader._apply_partition(partition)
        return bound_load(*args)
    failures = []
    for key in _PARTITION_TASKS:
        loader._apply_partition(key)
        try:
            return bound_load(*args)
        except Exception as exc:  # noqa: BLE001 - re-raised below with context
            failures.append(f"{key}: {type(exc).__name__}: {exc}")
    raise RuntimeError(
        "两个分区都无法解析该组件；" + " | ".join(failures)
    )


class _MergedPartitionLoaderMixin:
    """Turns the subclass' fixed ``TASK`` into a runtime input.

    ComfyUI builds a fresh node instance per execution, so assigning ``TASK``
    on the instance only shadows the class attribute for this one run.
    """

    def _apply_partition(self, partition: str) -> None:
        key = str(partition).strip()
        if key not in _PARTITION_TASKS:
            raise ValueError(
                f"未知分区 {partition!r}，可选：{', '.join(_PARTITION_TASKS)}"
            )
        self.TASK = _PARTITION_TASKS[key]


def _partition_from_selector(selector: str) -> str | None:
    """UI label of the partition a DiT selection names, or None if unreadable.

    Both weight forms carry it: the flat filename via the converter naming
    convention, the release directory via ``MiniMax-H3-<partition>``.
    """

    from ..runtime.h3_settings import classify_weight_filename

    text = str(selector or "").strip()
    if not text:
        return None
    classified = classify_weight_filename(text)
    if classified is not None and classified[1] is not None:
        return _partition_label(classified[1])
    lowered = text.lower()
    for label in _PARTITION_TASKS:
        if lowered == bf16_dit_model_name(label).lower():
            return label
    return None


class MiniMaxH3ModelLoader(_MergedPartitionLoaderMixin, _MiniMaxH3ExplicitModelLoader):
    """DiT loader for either partition; replaces the FL2VA/Ref2VA pair.

    No partition widget: every entry in the dropdown names its partition, so
    the knob could only ever restate the choice or contradict it.  A selection
    whose name carries no partition falls back to trying both.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "transformer_path": _int8_dit_input(),
                # RH's frontend treats a combo whose *internal* name contains
                # "lora" as a model-centre picker.  Keep the user-facing label
                # while using a neutral key so this stays a normal dropdown.
                "adapter": (
                    _h3_lora_choices(),
                    {
                        "default": "none",
                        "display_name": "lora",
                        "tooltip": (
                            "从 models/MiniMax-H3-INT8-CONVROT（兼容 "
                            "models/MiniMax-H3）选择 H3 PEFT LoRA；none=关闭"
                        ),
                    },
                ),
                "lora_strength": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.0,
                        "max": 4.0,
                        "step": 0.05,
                        "tooltip": "LoRA 运行时强度；Turbo 4-step 推荐 1.0",
                    },
                ),
            }
        }

    @classmethod
    def VALIDATE_INPUTS(
        cls,
        model_root=CONVERTED_MODEL_NAME,
        transformer_path=None,
        attention_backend="auto",
        adapter="none",
        lora_strength=1.0,
        lora=None,
        **kwargs,
    ):
        root_check = _validate_model_root_input(model_root=model_root, **kwargs)
        if root_check is not True:
            return root_check
        backend_check = _validate_attention_backend(attention_backend)
        if backend_check is not True:
            return backend_check
        try:
            strength = float(lora_strength)
        except (TypeError, ValueError):
            return "lora_strength 必须是数字"
        if not math.isfinite(strength) or strength < 0.0:
            return "lora_strength 必须是有限且不小于 0 的数字"
        selected_adapter = adapter if lora is None else lora
        if str(selected_adapter or "none").lower() != "none":
            try:
                _resolve_h3_lora_selection(str(selected_adapter))
            except Exception as exc:
                return str(exc)
        if transformer_path is None:
            return True
        return _validate_explicit_component_input(transformer_path, "DiT")

    def load(
        self,
        model_root: str = CONVERTED_MODEL_NAME,
        dtype: str = "auto",
        transformer_path: str = "",
        attention_backend: str = "auto",
        adapter: str = "none",
        lora_strength: float = 1.0,
        lora: str | None = None,
    ):
        partition = _partition_from_selector(transformer_path)
        result = _load_with_partition_fallback(
            self, super().load, model_root, dtype, transformer_path, attention_backend,
            partition=partition,
        )
        wrapper = dict(result[0])
        selected_adapter = adapter if lora is None else lora
        return (_attach_selected_lora(wrapper, selected_adapter, lora_strength),)


class MiniMaxH3TextEncoderLoader(
    _MergedPartitionLoaderMixin, _MiniMaxH3ExplicitTextEncoderLoader
):
    """Qwen3-VL loader; replaces the FL2VA/Ref2VA pair.

    No partition widget: both partitions ship the same text encoder (identical
    byte counts under diffusers/MiniMax-H3/{FL2VA,Ref2VA}/text_encoder), so the
    choice would be a knob with no effect.  The partition still matters
    internally for resolving a directory-form selection, which
    :func:`_load_with_partition_fallback` handles.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "text_encoder_path": _converted_component_input(
                    INT8_TE_FILENAME, "Qwen3-VL INT8 ConvRot"
                ),
            }
        }

    def load(self, model_root: str = CONVERTED_MODEL_NAME, dtype: str = "auto",
             text_encoder_path: str = "",
             partition: str | None = None):
        return _load_with_partition_fallback(
            self, super().load, model_root, dtype, text_encoder_path,
            partition=partition,
        )


class MiniMaxH3VAELoader(_MergedPartitionLoaderMixin, _MiniMaxH3ExplicitVAELoader):
    """Dual VAE loader; replaces the FL2VA/Ref2VA pair.

    No partition widget, same reason as the text encoder: both partitions ship
    byte-identical video and audio VAEs.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "video_vae_path": _converted_component_input(
                    VIDEO_VAE_FILENAME, _COMPONENT_KIND_LABELS[VIDEO_VAE_DIRNAME]
                ),
                "audio_vae_path": _converted_component_input(
                    AUDIO_VAE_FILENAME, _COMPONENT_KIND_LABELS[AUDIO_VAE_DIRNAME]
                ),
            }
        }

    def load(
        self,
        model_root: str = CONVERTED_MODEL_NAME,
        video_vae_path: str = "",
        audio_vae_path: str = "",
        partition: str | None = None,
    ):
        return _load_with_partition_fallback(
            self, super().load, model_root, video_vae_path, audio_vae_path,
            partition=partition,
        )
