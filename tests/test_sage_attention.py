import sys
import types
import unittest
from unittest import mock

import torch

from minimax_h3_nodes.runtime import sage_attention


class _Kernel:
    def __init__(self, calls):
        self.calls = calls

    def __call__(self, *args):
        self.calls.append(args)
        args[3].copy_(args[0].to(args[3].dtype))


def _fake_sage_core(calls, *, cuda_version=(12, 8)):
    plus = _Kernel(calls["plus"])
    fallback_inst = _Kernel(calls["fallback_inst"])
    fallback = _Kernel(calls["fallback"])
    kernels = types.SimpleNamespace(
        qk_int8_sv_f8_accum_f16_fuse_v_scale_attn_inst_buf=plus,
        qk_int8_sv_f8_accum_f32_fuse_v_scale_attn_inst_buf=fallback_inst,
        qk_int8_sv_f8_accum_f32_fuse_v_scale_attn=fallback,
    )
    core = types.SimpleNamespace(
        sm89_compile=kernels,
        get_cuda_version=lambda: cuda_version,
    )

    def per_warp(q, k, km, **kwargs):
        calls["per_warp"].append((q.shape, k.shape, km.shape, kwargs))
        scale = torch.ones(1, q.shape[2], 1)
        return q.to(torch.int8), scale, k.to(torch.int8), scale

    def per_channel(v, **kwargs):
        calls["per_channel"].append((v.shape, kwargs))
        scale = torch.ones(1, v.shape[2], v.shape[3])
        return v.to(torch.int8), scale, None

    core.per_warp_int8_cuda = per_warp
    core.per_channel_fp8 = per_channel
    package = types.ModuleType("sageattention")
    package.core = core
    return package


class H3SageAttentionTests(unittest.TestCase):
    def _calls(self):
        return {
            "plus": [],
            "fallback_inst": [],
            "fallback": [],
            "per_warp": [],
            "per_channel": [],
        }

    def test_sm89_uses_int64_per_thread_quantization_and_fp8_v(self):
        calls = self._calls()
        package = _fake_sage_core(calls)
        query = torch.randn(1, 3, 2, 128, dtype=torch.bfloat16)
        key = torch.randn_like(query)
        value = torch.randn_like(query)
        scale = torch.ones(1, 2, 1)

        def per_thread(q, k):
            calls["per_thread"] = [(q.shape, k.shape)]
            return q.to(torch.int8), scale, k.to(torch.int8), scale

        with (
            mock.patch.dict(sys.modules, {"sageattention": package}),
            mock.patch.object(sage_attention, "_validate_h3_qkv", return_value=(8, 9)),
            mock.patch.object(sage_attention, "_per_thread_int8_i64", side_effect=per_thread),
            mock.patch("torch.cuda.set_device"),
        ):
            output = sage_attention.sageattn_int64_nhd_fp8_v(
                query, key, value, softmax_scale=0.125
            )

        self.assertEqual(output.shape, query.shape)
        self.assertEqual(len(calls["per_thread"]), 1)
        self.assertEqual(len(calls["per_warp"]), 0)
        self.assertEqual(calls["per_channel"][0][1]["tensor_layout"], "NHD")
        self.assertEqual(calls["per_channel"][0][1]["scale_max"], 2.25)
        self.assertEqual(calls["plus"][0][9], 3)
        self.assertEqual(calls["plus"][0][10], 0.125)

    def test_sm120_uses_cuda_per_warp_quantization(self):
        calls = self._calls()
        package = _fake_sage_core(calls)
        query = torch.randn(1, 3, 2, 128, dtype=torch.bfloat16)
        key = torch.randn_like(query)
        value = torch.randn_like(query)

        with (
            mock.patch.dict(sys.modules, {"sageattention": package}),
            mock.patch.object(sage_attention, "_validate_h3_qkv", return_value=(12, 0)),
            mock.patch("torch.cuda.set_device"),
        ):
            sage_attention.sageattn_int64_nhd_fp8_v(
                query, key, value, softmax_scale=0.125
            )

        self.assertEqual(len(calls["per_warp"]), 1)
        self.assertEqual(calls["per_warp"][0][3]["tensor_layout"], "NHD")
        self.assertEqual(calls["plus"][0][9], 2)


if __name__ == "__main__":
    unittest.main()
