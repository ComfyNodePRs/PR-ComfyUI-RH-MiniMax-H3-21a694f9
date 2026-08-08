import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import torch

from minimax_h3_nodes.runtime import comfy_native


class ComfyNativeTests(unittest.TestCase):
    def test_active_core_patcher_is_preferred(self):
        calls = []

        class Core:
            def __init__(self, model, **kwargs):
                calls.append((model, kwargs))

        class Legacy:
            def __init__(self, *_args, **_kwargs):
                raise AssertionError("legacy patcher must not be selected")

        patcher_module = types.ModuleType("comfy.model_patcher")
        patcher_module.CoreModelPatcher = Core
        patcher_module.ModelPatcher = Legacy
        comfy = types.ModuleType("comfy")
        comfy.model_patcher = patcher_module
        with mock.patch.dict(
            sys.modules,
            {"comfy": comfy, "comfy.model_patcher": patcher_module},
        ):
            result = comfy_native.make_model_patcher(
                "model", load_device="cuda", offload_device="cpu", size=7
            )
        self.assertIsInstance(result, Core)
        self.assertEqual(calls[0][1]["size"], 7)

    def test_comfy_checkpoint_loader_is_preferred(self):
        utils = types.ModuleType("comfy.utils")
        utils.load_torch_file = mock.Mock(return_value={"x": torch.ones(1)})
        comfy = types.ModuleType("comfy")
        comfy.utils = utils
        with mock.patch.dict(
            sys.modules, {"comfy": comfy, "comfy.utils": utils}
        ):
            state = comfy_native.load_torch_file(Path("weights.safetensors"))
        self.assertIn("x", state)
        utils.load_torch_file.assert_called_once_with(
            "weights.safetensors", safe_load=True, device=torch.device("cpu")
        )

    def test_dynamic_detection_requires_explicit_boolean(self):
        patcher = mock.Mock()
        patcher.is_dynamic.return_value = mock.Mock()
        self.assertFalse(comfy_native.is_dynamic_patcher(patcher))
        patcher.is_dynamic.return_value = True
        self.assertTrue(comfy_native.is_dynamic_patcher(patcher))

    def test_native_operations_uses_comfy_module_constructors(self):
        class MarkerLinear(torch.nn.Linear):
            comfy_cast_weights = False

            def __init__(self, *args, **kwargs):
                if type(self)._load_from_state_dict is MarkerLinear._load_from_state_dict:
                    torch.nn.Module.__init__(self)
                    self.weight = None
                    return
                super().__init__(*args, **kwargs)

            def _load_from_state_dict(self, *args, **kwargs):
                return super()._load_from_state_dict(*args, **kwargs)

        marker = types.SimpleNamespace(Linear=MarkerLinear)
        ops = types.ModuleType("comfy.ops")
        ops.disable_weight_init = marker
        comfy = types.ModuleType("comfy")
        comfy.ops = ops
        with mock.patch.dict(sys.modules, {"comfy": comfy, "comfy.ops": ops}):
            operations = comfy_native.native_operations()
        self.assertTrue(issubclass(operations.Linear, MarkerLinear))
        layer = operations.Linear(2, 3, device="meta")
        self.assertEqual(tuple(layer.weight.shape), (3, 2))
        self.assertEqual(layer.weight.device.type, "meta")

    def test_module_size_deduplicates_shared_registration(self):
        linear = torch.nn.Linear(4, 3)
        bank = torch.nn.ModuleList([linear, linear])
        expected = sum(
            tensor.untyped_storage().nbytes()
            for tensor in (linear.weight, linear.bias)
        )
        self.assertEqual(comfy_native.module_nbytes(bank), expected)


if __name__ == "__main__":
    unittest.main()
