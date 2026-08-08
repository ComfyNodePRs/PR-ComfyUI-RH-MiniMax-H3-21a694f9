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


if __name__ == "__main__":
    unittest.main()
