import sys
import types
import unittest
from unittest import mock

import torch

from minimax_h3_nodes.runtime.attention import comfy_varlen_attention


def _comfy_attention_modules(attention_module):
    comfy = types.ModuleType("comfy")
    ldm = types.ModuleType("comfy.ldm")
    modules = types.ModuleType("comfy.ldm.modules")
    modules.attention = attention_module
    ldm.modules = modules
    comfy.ldm = ldm
    return {
        "comfy": comfy,
        "comfy.ldm": ldm,
        "comfy.ldm.modules": modules,
        "comfy.ldm.modules.attention": attention_module,
    }


class H3AttentionBackendTests(unittest.TestCase):
    def test_auto_uses_comfy_optimized_attention_per_packed_segment(self):
        calls = []
        attention = types.ModuleType("comfy.ldm.modules.attention")

        def optimized(q, k, v, heads, **kwargs):
            calls.append((tuple(q.shape), heads, kwargs))
            return q

        attention.optimized_attention = optimized
        attention.attention_sage = optimized
        attention.SAGE_ATTENTION_IS_AVAILABLE = True
        query = torch.randn(5, 2, 4)
        with mock.patch.dict(sys.modules, _comfy_attention_modules(attention)):
            output = comfy_varlen_attention(
                query,
                query,
                query,
                cu_seqlens=torch.tensor([0, 2, 5]),
                softmax_scale=0.5,
                backend="auto",
            )

        self.assertTrue(torch.equal(output, query))
        self.assertEqual([call[0] for call in calls], [(1, 2, 2, 4), (1, 2, 3, 4)])
        self.assertTrue(all(call[1] == 2 for call in calls))
        self.assertTrue(all(call[2]["skip_reshape"] for call in calls))
        self.assertTrue(all(call[2]["skip_output_reshape"] for call in calls))
        self.assertTrue(all(call[2]["scale"] == 0.5 for call in calls))

    def test_explicit_sage_fails_clearly_when_unavailable(self):
        attention = types.ModuleType("comfy.ldm.modules.attention")
        attention.SAGE_ATTENTION_IS_AVAILABLE = False
        with mock.patch.dict(sys.modules, _comfy_attention_modules(attention)):
            with self.assertRaisesRegex(RuntimeError, "sageattention is not installed"):
                comfy_varlen_attention(
                    torch.empty(1, 1, 2),
                    torch.empty(1, 1, 2),
                    torch.empty(1, 1, 2),
                    cu_seqlens=torch.tensor([0, 1]),
                    softmax_scale=1.0,
                    backend="sage",
                )

    def test_explicit_sage_uses_int64_nhd_fp8_path_on_supported_cuda(self):
        calls = []
        attention = types.ModuleType("comfy.ldm.modules.attention")

        def generic_sage(*args, **kwargs):
            raise AssertionError("generic ComfyUI Sage path must not be used")

        def h3_sage(q, k, v, *, softmax_scale):
            calls.append((tuple(q.shape), tuple(q.stride()), softmax_scale))
            return q

        attention.optimized_attention = generic_sage
        attention.attention_sage = generic_sage
        attention.SAGE_ATTENTION_IS_AVAILABLE = True
        query = torch.randn(5, 2, 128)
        module_name = "minimax_h3_nodes.runtime.sage_attention"
        sage_module = types.ModuleType(module_name)
        sage_module.sageattn_int64_nhd_fp8_v = h3_sage
        modules = _comfy_attention_modules(attention)
        modules[module_name] = sage_module
        with (
            mock.patch.dict(sys.modules, modules),
            mock.patch.object(torch.Tensor, "is_cuda", new_callable=mock.PropertyMock) as is_cuda,
            mock.patch("torch.cuda.get_device_capability", return_value=(8, 9)),
        ):
            is_cuda.return_value = True
            output = comfy_varlen_attention(
                query,
                query,
                query,
                cu_seqlens=torch.tensor([0, 2, 5]),
                softmax_scale=0.125,
                backend="sage",
            )

        self.assertTrue(torch.equal(output, query))
        self.assertEqual([call[0] for call in calls], [(1, 2, 2, 128), (1, 3, 2, 128)])
        self.assertTrue(all(call[2] == 0.125 for call in calls))

    def test_explicit_sage_falls_back_to_comfy_on_other_cuda_arch(self):
        calls = []
        attention = types.ModuleType("comfy.ldm.modules.attention")

        def generic_sage(q, k, v, heads, **kwargs):
            calls.append((tuple(q.shape), heads, kwargs))
            return q

        attention.optimized_attention = generic_sage
        attention.attention_sage = generic_sage
        attention.SAGE_ATTENTION_IS_AVAILABLE = True
        query = torch.randn(3, 2, 128)
        with (
            mock.patch.dict(sys.modules, _comfy_attention_modules(attention)),
            mock.patch.object(torch.Tensor, "is_cuda", new_callable=mock.PropertyMock) as is_cuda,
            mock.patch("torch.cuda.get_device_capability", return_value=(8, 6)),
        ):
            is_cuda.return_value = True
            output = comfy_varlen_attention(
                query,
                query,
                query,
                cu_seqlens=torch.tensor([0, 3]),
                softmax_scale=0.125,
                backend="sage",
            )

        self.assertTrue(torch.equal(output, query))
        self.assertEqual(calls[0][0], (1, 2, 3, 128))
        self.assertEqual(calls[0][1], 2)

    def test_explicit_ck_fails_clearly_when_unavailable(self):
        attention = types.ModuleType("comfy.ldm.modules.attention")
        attention.COMFY_KITCHEN_INT8_ATTENTION_IS_AVAILABLE = False
        with mock.patch.dict(sys.modules, _comfy_attention_modules(attention)):
            with self.assertRaisesRegex(RuntimeError, "comfy_kitchen INT8 attention is not available"):
                comfy_varlen_attention(
                    torch.empty(1, 1, 2),
                    torch.empty(1, 1, 2),
                    torch.empty(1, 1, 2),
                    cu_seqlens=torch.tensor([0, 1]),
                    softmax_scale=1.0,
                    backend="ck",
                )

    def test_explicit_ck_uses_comfy_kitchen_int8(self):
        calls = []
        attention = types.ModuleType("comfy.ldm.modules.attention")

        def kitchen(q, k, v, heads, **kwargs):
            calls.append((tuple(q.shape), heads, kwargs))
            return q

        def optimized(*args, **kwargs):
            raise AssertionError("global optimized_attention must not be used")

        attention.optimized_attention = optimized
        attention.attention_comfy_kitchen_int8 = kitchen
        attention.COMFY_KITCHEN_INT8_ATTENTION_IS_AVAILABLE = True
        query = torch.randn(5, 2, 128)
        with mock.patch.dict(sys.modules, _comfy_attention_modules(attention)):
            output = comfy_varlen_attention(
                query,
                query,
                query,
                cu_seqlens=torch.tensor([0, 2, 5]),
                softmax_scale=0.125,
                backend="ck",
            )

        self.assertTrue(torch.equal(output, query))
        self.assertEqual([call[0] for call in calls], [(1, 2, 2, 128), (1, 2, 3, 128)])
        self.assertTrue(all(call[1] == 2 for call in calls))
        self.assertTrue(all(call[2]["skip_reshape"] for call in calls))
        self.assertTrue(all(call[2]["skip_output_reshape"] for call in calls))
        self.assertTrue(all(call[2]["scale"] == 0.125 for call in calls))


if __name__ == "__main__":
    unittest.main()
