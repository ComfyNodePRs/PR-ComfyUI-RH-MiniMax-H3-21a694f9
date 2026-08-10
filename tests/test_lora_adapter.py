import sys
import tempfile
import types
import unittest
from dataclasses import dataclass
from pathlib import Path
from unittest import mock

import torch

from minimax_h3_nodes.runtime import lora_adapter
from minimax_h3_nodes.runtime.components import _impl as components


class _FakePatcher:
    def __init__(self):
        self.added = None

    def clone(self):
        return _FakePatcher()

    def add_patches(self, patches, strength_patch=1.0):
        self.added = (patches, strength_patch)
        return list(patches)


class _FakeModel:
    config = types.SimpleNamespace(attention_inner_dim=4)

    def state_dict(self):
        return {
            "blocks.0.attn.qkv_proj.weight": torch.empty(12, 3),
            "blocks.0.attn.out_proj.weight": torch.empty(3, 4),
            "blocks.0.mlp.fc1.weight": torch.empty(8, 3),
            "blocks.0.mlp.fc2.weight": torch.empty(3, 4),
        }


@dataclass
class _FakeHandle:
    model: object
    model_patcher: object


class H3LoraTests(unittest.TestCase):
    def test_unified_loader_uses_plain_adapter_combo_at_the_bottom(self):
        from minimax_h3_nodes.api.loaders import MiniMaxH3ModelLoader

        required = MiniMaxH3ModelLoader.INPUT_TYPES()["required"]
        self.assertNotIn("attention_backend", required)
        self.assertEqual(list(required)[-2:], ["adapter", "lora_strength"])
        self.assertEqual(required["adapter"][0][0], "none")
        self.assertEqual(required["adapter"][1]["display_name"], "lora")

    def test_qkv_sources_map_to_fused_output_slices(self):
        self.assertEqual(
            lora_adapter._target_for_source(
                "transformer_blocks.2.attn.to_q", qkv_width=7
            ),
            ("blocks.2.attn.qkv_proj.weight", (0, 0, 7)),
        )
        self.assertEqual(
            lora_adapter._target_for_source(
                "transformer_blocks.2.attn.to_k", qkv_width=7
            ),
            ("blocks.2.attn.qkv_proj.weight", (0, 7, 7)),
        )
        self.assertEqual(
            lora_adapter._target_for_source(
                "token_refiner.refiner_blocks.1.attn.to_v", qkv_width=7
            ),
            ("token_refiner.blocks.1.attn.qkv_proj.weight", (0, 14, 7)),
        )

    def test_apply_uses_cloned_comfy_patcher_and_training_alpha(self):
        prefix = "transformer_blocks.0.attn.to_q"
        state = {
            f"{prefix}.lora_A.default.weight": torch.empty(2, 3),
            f"{prefix}.lora_B.default.weight": torch.empty(4, 2),
        }
        observed = {}

        def load_lora(received, to_load, log_missing=True):
            observed["alpha"] = received[f"{prefix}.alpha"].item()
            observed["target"] = to_load[prefix]
            observed["log_missing"] = log_missing
            return {to_load[prefix]: object()}

        comfy_lora = types.ModuleType("comfy.lora")
        comfy_lora.load_lora = load_lora
        comfy = types.ModuleType("comfy")
        comfy.lora = comfy_lora
        handle = _FakeHandle(_FakeModel(), _FakePatcher())
        with tempfile.NamedTemporaryFile(suffix=".safetensors") as file_handle:
            with mock.patch.object(lora_adapter, "load_torch_file", return_value=state), \
                 mock.patch.dict(
                     sys.modules,
                     {"comfy": comfy, "comfy.lora": comfy_lora},
                 ):
                patched, metadata = lora_adapter.apply_h3_lora(
                    handle, file_handle.name, strength=0.75
                )

        self.assertIsNot(patched.model_patcher, handle.model_patcher)
        self.assertEqual(observed["alpha"], 8.0)
        self.assertEqual(
            observed["target"],
            ("blocks.0.attn.qkv_proj.weight", (0, 0, 4)),
        )
        self.assertFalse(observed["log_missing"])
        self.assertEqual(patched.model_patcher.added[1], 0.75)
        self.assertEqual(metadata["rank"], 2)
        self.assertEqual(metadata["sites"], 1)

    def test_lora_listing_excludes_known_base_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "MiniMax-H3-FL2VA-int8_convrot.safetensors").touch()
            adapter = root / "minimax_h3_fl2v_turbo_4step_v0.1.safetensors"
            adapter.touch()
            with mock.patch.object(components, "weights_root_paths", return_value=[root]):
                self.assertEqual(components.list_h3_lora_files(), [adapter.resolve()])
                self.assertEqual(
                    components.resolve_h3_lora_file(adapter.name), adapter.resolve()
                )


if __name__ == "__main__":
    unittest.main()
