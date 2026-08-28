import json
import unittest
from pathlib import Path

from minimax_h3_nodes.api.all_in_one import (
    ALL_IN_ONE_DEFAULT_ADAPTER,
    ALL_IN_ONE_NODES,
    MAX_REF_AUDIOS,
    MAX_REF_IMAGES,
    MAX_REF_TOTAL,
    MAX_REF_VIDEOS,
    MODE_FL2VA,
    MODE_T2VA,
    MODE_V2A,
    REF_GEN_DEFAULT_DIT,
    VIDEO_GEN_DEFAULT_DIT,
    auto_v2a_duration_seconds,
    derive_video_gen_mode,
    floor_dimension_to_32,
    _runtime_fingerprint,
    _static_conditioning_key,
    validate_reference_counts,
)

ROOT = Path(__file__).resolve().parents[1]


class VideoGenModeTests(unittest.TestCase):
    def test_nothing_wired_is_t2va(self):
        self.assertEqual(derive_video_gen_mode(), MODE_T2VA)

    def test_any_keyframe_is_fl2va(self):
        self.assertEqual(derive_video_gen_mode(first_frame=object()), MODE_FL2VA)
        self.assertEqual(derive_video_gen_mode(last_frame=object()), MODE_FL2VA)
        self.assertEqual(
            derive_video_gen_mode(first_frame=object(), last_frame=object()),
            MODE_FL2VA,
        )

    def test_source_video_is_v2a(self):
        self.assertEqual(derive_video_gen_mode(source_video=object()), MODE_V2A)

    def test_keyframes_and_source_video_conflict(self):
        with self.assertRaises(ValueError):
            derive_video_gen_mode(first_frame=object(), source_video=object())


class StaticStageFingerprintTests(unittest.TestCase):
    def test_tensor_version_invalidates_process_local_fingerprint(self):
        import torch

        value = torch.zeros(1, 2, 2, 3)
        before = _runtime_fingerprint(value)
        value.add_(1)
        self.assertNotEqual(before, _runtime_fingerprint(value))

    def test_seed_is_not_part_of_static_conditioning_key(self):
        target = {"width": 640, "height": 640, "frame_count": 124}
        first = _static_conditioning_key(
            mode="fl2va", prompt="p", model_root="m", dtype="auto",
            target=target, media=("image",), text_encoder=None, vae=None,
        )
        second = _static_conditioning_key(
            mode="fl2va", prompt="p", model_root="m", dtype="auto",
            target=dict(target), media=("image",), text_encoder=None, vae=None,
        )
        self.assertEqual(first, second)


class AutoV2ADurationTests(unittest.TestCase):
    def test_tier_is_largest_17n_plus_5_at_or_below_source(self):
        """The 241-frame clip that failed at duration=10 must land on 226."""

        self.assertAlmostEqual(auto_v2a_duration_seconds(241) * 24, 226.0)
        self.assertAlmostEqual(auto_v2a_duration_seconds(243) * 24, 243.0)
        self.assertAlmostEqual(auto_v2a_duration_seconds(362) * 24, 362.0)
        self.assertAlmostEqual(auto_v2a_duration_seconds(107) * 24, 107.0)

    def test_too_short_source_is_rejected(self):
        with self.assertRaises(ValueError):
            auto_v2a_duration_seconds(106)


class DimensionAlignmentTests(unittest.TestCase):
    def test_zero_keeps_auto_size(self):
        self.assertEqual(floor_dimension_to_32(0), 0)
        self.assertEqual(floor_dimension_to_32(None), 0)

    def test_explicit_dimensions_floor_to_32(self):
        cases = {
            31: 0,
            32: 32,
            33: 32,
            831: 800,
            832: 832,
            863: 832,
        }
        for value, expected in cases.items():
            with self.subTest(value=value):
                self.assertEqual(floor_dimension_to_32(value), expected)

    def test_both_public_nodes_normalize_before_target_build(self):
        source = (
            ROOT / "minimax_h3_nodes" / "api" / "all_in_one.py"
        ).read_text(encoding="utf-8")
        self.assertEqual(source.count("width = floor_dimension_to_32(width)"), 2)
        self.assertEqual(source.count("height = floor_dimension_to_32(height)"), 2)


class ReferenceCountTests(unittest.TestCase):
    def _ok(self, **kwargs):
        defaults = dict(image_count=1, video_count=0, audio_count=0,
                        duration_seconds=5.0)
        defaults.update(kwargs)
        validate_reference_counts(**defaults)

    def test_official_product_limits(self):
        self._ok(image_count=MAX_REF_IMAGES)
        self._ok(video_count=MAX_REF_VIDEOS)
        self._ok(audio_count=MAX_REF_AUDIOS)
        with self.assertRaises(ValueError):
            self._ok(image_count=MAX_REF_IMAGES + 1)
        with self.assertRaises(ValueError):
            self._ok(video_count=MAX_REF_VIDEOS + 1)
        with self.assertRaises(ValueError):
            self._ok(audio_count=MAX_REF_AUDIOS + 1)

    def test_total_cap_is_twelve(self):
        self._ok(image_count=9, video_count=3, audio_count=0)
        with self.assertRaises(ValueError):
            self._ok(image_count=9, video_count=3, audio_count=1)
        self.assertEqual(MAX_REF_TOTAL, 12)

    def test_at_least_one_reference(self):
        with self.assertRaises(ValueError):
            self._ok(image_count=0)

    def test_audio_alone_is_allowed(self):
        self._ok(image_count=0, audio_count=1)
        self._ok(image_count=0, audio_count=MAX_REF_AUDIOS)
        self._ok(image_count=1, audio_count=1)

    def test_auto_duration_needs_single_audio_bearing_reference(self):
        self._ok(image_count=1, audio_count=1, duration_seconds=0.0)
        self._ok(image_count=0, audio_count=1, duration_seconds=0.0)
        with self.assertRaises(ValueError):
            self._ok(image_count=1, audio_count=2, duration_seconds=0.0)
        with self.assertRaises(ValueError):
            # 视频可能带音轨，保守按含音频计
            self._ok(video_count=1, audio_count=1, duration_seconds=0.0)


class RegistrationTests(unittest.TestCase):
    def test_unconnected_model_inputs_use_fixed_partition_defaults(self):
        self.assertEqual(
            VIDEO_GEN_DEFAULT_DIT,
            "MiniMax-H3-FL2VA-int8_convrot.safetensors",
        )
        self.assertEqual(
            REF_GEN_DEFAULT_DIT,
            "MiniMax-H3-Ref2VA-int8_convrot.safetensors",
        )
        self.assertEqual(ALL_IN_ONE_DEFAULT_ADAPTER, "none")

        source = (
            ROOT / "minimax_h3_nodes" / "api" / "all_in_one.py"
        ).read_text(encoding="utf-8")
        self.assertIn("transformer_path=VIDEO_GEN_DEFAULT_DIT", source)
        self.assertIn("transformer_path=REF_GEN_DEFAULT_DIT", source)
        self.assertEqual(source.count("adapter=ALL_IN_ONE_DEFAULT_ADAPTER"), 2)
        self.assertGreaterEqual(source.count("text_encoder_path=INT8_TE_FILENAME"), 3)
        self.assertGreaterEqual(source.count("video_vae_path=VIDEO_VAE_FILENAME"), 3)
        self.assertGreaterEqual(source.count("audio_vae_path=AUDIO_VAE_FILENAME"), 3)

    def test_public_generation_widgets_are_compact(self):
        source = (
            ROOT / "minimax_h3_nodes" / "api" / "all_in_one.py"
        ).read_text(encoding="utf-8")
        widgets = source.partition("def _common_widgets")[2].partition(
            "def _model_links()"
        )[0]

        self.assertNotIn('"model_root"', widgets)
        self.assertNotIn('"dtype"', widgets)
        self.assertNotIn('"sigma_points"', widgets)
        self.assertIn('"steps"', widgets)
        order = [
            widgets.index(f'"{name}"')
            for name in ("aspect_ratio", "width", "height", "duration_seconds")
        ]
        self.assertEqual(order, sorted(order))

    def test_attention_backend_schema_dependency_is_imported(self):
        source = (
            ROOT / "minimax_h3_nodes" / "api" / "all_in_one.py"
        ).read_text(encoding="utf-8")
        import_block = source.partition("from ..runtime.h3_settings import (")[2].partition(")")[0]
        self.assertIn("ATTENTION_BACKEND_CHOICES", import_block)

    def test_linked_model_uses_entry_node_attention_backend(self):
        from minimax_h3_nodes.api.all_in_one import (
            _select_linked_model_attention_backend,
        )

        class Attention:
            attention_backend = "auto"

        attention = Attention()

        class Model:
            def modules(self):
                return [self, attention]

        handle = type("Handle", (), {"model": Model()})()
        original = {"handle": handle, "attention_backend": "auto"}
        selected = _select_linked_model_attention_backend(original, "sage")

        self.assertEqual(selected["attention_backend"], "sage")
        self.assertEqual(attention.attention_backend, "sage")
        self.assertEqual(original["attention_backend"], "auto")

        kitchen = _select_linked_model_attention_backend(original, "ck")
        self.assertEqual(kitchen["attention_backend"], "ck")
        self.assertEqual(attention.attention_backend, "ck")

    def test_registry_only_contains_nodes_when_comfy_present(self):
        """Locally (no ComfyUI) the V3 set is empty and nodes.py must not break."""

        from minimax_h3_nodes.nodes import (
            NODE_CLASS_MAPPINGS,
            NODE_DISPLAY_NAME_MAPPINGS,
        )

        if not ALL_IN_ONE_NODES:
            self.assertNotIn("RHMiniMaxH3VideoGen", NODE_CLASS_MAPPINGS)
            for node_id, name in NODE_DISPLAY_NAME_MAPPINGS.items():
                if node_id in {
                    "RHMiniMaxH3ModelLoader",
                    "RHMiniMaxH3TextEncoderLoader",
                    "RHMiniMaxH3VAELoader",
                }:
                    self.assertFalse(name.endswith("(Legacy)"), node_id)
                else:
                    self.assertTrue(name.endswith("(Legacy)"), node_id)
            return
        for node_id in ("RHMiniMaxH3VideoGen", "RHMiniMaxH3RefGen"):
            self.assertIn(node_id, NODE_CLASS_MAPPINGS)
            cls = NODE_CLASS_MAPPINGS[node_id]
            # V1 compatibility surface required by the RH loader
            self.assertTrue(callable(getattr(cls, "INPUT_TYPES", None)))
        # Only the two all-in-one nodes and three merged loaders are public.
        public = {
            "RHMiniMaxH3ModelLoader",
            "RHMiniMaxH3TextEncoderLoader",
            "RHMiniMaxH3VAELoader",
            "RHMiniMaxH3VideoGen",
            "RHMiniMaxH3RefGen",
        }
        for node_id, name in NODE_DISPLAY_NAME_MAPPINGS.items():
            if node_id in public:
                self.assertFalse(name.endswith("(Legacy)"), node_id)
            else:
                self.assertTrue(name.endswith("(Legacy)"), node_id)


class PartitionRoutingTests(unittest.TestCase):
    """The unified TE/VAE loaders must not pick the partition themselves.

    Their fallback tries FL2VA first; since both partitions ship identical
    weights it always succeeds, stamping partition="fl2va" on the wrapper.
    Ref2VAEncode then rejects it via validate_task_partition.  Callers that
    know their task must pass ``partition`` explicitly.
    """

    SOURCE = (ROOT / "minimax_h3_nodes" / "api" / "all_in_one.py").read_text(
        encoding="utf-8")

    def test_unified_loaders_are_always_called_with_a_partition(self):
        import re

        for match in re.finditer(
            r"MiniMaxH3(?:TextEncoder|VAE)Loader\(\)\.load\((.*?)\)\[0\]",
            self.SOURCE, re.S,
        ):
            with self.subTest(call=match.group(0)[:60]):
                self.assertIn("partition=", match.group(1))

    def test_refgen_uses_the_ref2va_partition(self):
        head, _, refgen = self.SOURCE.partition("class MiniMaxH3RefGen")
        self.assertTrue(refgen)
        self.assertIn('partition="Ref2VA"', refgen)
        self.assertNotIn('partition="FL2VA"', refgen)

    def test_loader_signature_accepts_an_explicit_partition(self):
        import inspect

        from minimax_h3_nodes.api import loaders

        for name in ("MiniMaxH3TextEncoderLoader", "MiniMaxH3VAELoader"):
            with self.subTest(loader=name):
                sig = inspect.signature(getattr(loaders, name).load)
                self.assertIn("partition", sig.parameters)
                self.assertIsNone(sig.parameters["partition"].default)


class UiExampleTests(unittest.TestCase):
    """UI-format graphs the user can drag onto the canvas directly."""

    EXPECTED = {
        "videogen_t2va.json": "RHMiniMaxH3VideoGen",
        "videogen_v2a.json": "RHMiniMaxH3VideoGen",
        "refgen_image_audio.json": "RHMiniMaxH3RefGen",
    }

    def _load(self, filename):
        path = ROOT / "examples" / "workflows" / filename
        return json.loads(path.read_text(encoding="utf-8"))

    def test_ui_examples_use_keyed_widget_values(self):
        """Dict-form widgets_values (frontend zWidgetValues union) keeps the
        examples immune to widget-order changes on the V3 nodes."""

        for filename, node_id in self.EXPECTED.items():
            with self.subTest(example=filename):
                doc = self._load(filename)
                target = next(node for node in doc["nodes"]
                              if node["type"] == node_id)
                self.assertIsInstance(target["widgets_values"], dict)
                self.assertIn("prompt", target["widgets_values"])
                self.assertEqual(target["widgets_values"]["accel"], "off")
                self.assertEqual(target["widgets_values"]["steps"], 21)
                self.assertNotIn("sigma_points", target["widgets_values"])
                self.assertNotIn("model_root", target["widgets_values"])
                self.assertNotIn("dtype", target["widgets_values"])

    def test_refgen_example_wires_zero_indexed_slots(self):
        doc = self._load("refgen_image_audio.json")
        ref = next(node for node in doc["nodes"]
                   if node["type"] == "RHMiniMaxH3RefGen")
        names = {slot["name"]: slot for slot in ref["inputs"]}
        self.assertIsNotNone(names["image_0"]["link"])
        self.assertIsNotNone(names["audio_0"]["link"])
        self.assertIsNone(names["video_0"]["link"])

    def test_v2a_example_uses_auto_duration(self):
        doc = self._load("videogen_v2a.json")
        gen = next(node for node in doc["nodes"]
                   if node["type"] == "RHMiniMaxH3VideoGen")
        self.assertEqual(gen["widgets_values"]["duration_seconds"], 0.0)
        names = {slot["name"]: slot for slot in gen["inputs"]}
        self.assertIsNotNone(names["source_video"]["link"])


if __name__ == "__main__":
    unittest.main()
