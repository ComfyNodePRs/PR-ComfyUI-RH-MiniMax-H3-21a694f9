"""VAE 微优化的数值等价性：新路径必须与原写法逐位相同。

对应 upstream 对齐的五处改动（QK norm 免 cast / FFN 就地 / 残差就地 /
conv 时间 pad / norm_silu 就地）。前两项与最后两项在 CPU 上即可验证，
QK norm 的 autocast 快路径只在 CUDA 上生效，无卡时跳过。
"""
import importlib.util
import unittest


HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_CUDA = False
if HAS_TORCH:
    import torch

    HAS_CUDA = torch.cuda.is_available()


@unittest.skipUnless(HAS_TORCH, "artifact container has no PyTorch")
class ScaledResidualAddTests(unittest.TestCase):
    def test_matches_out_of_place_bitwise(self):
        import torch

        from minimax_h3_nodes.vendor.minimax_h3_video_vae.base_module import (
            _scaled_residual_add,
        )

        for dtype in (torch.float32, torch.bfloat16):
            residual = torch.randn(4, 16, dtype=dtype)
            x = torch.randn(4, 16, dtype=dtype)
            scale = torch.randn(16, dtype=dtype)
            want = residual + x * scale
            got = _scaled_residual_add(residual, x.clone(), scale)
            self.assertTrue(
                torch.equal(got, want), f"dtype={dtype} 不逐位相同"
            )

    def test_does_not_clobber_residual(self):
        import torch

        from minimax_h3_nodes.vendor.minimax_h3_video_vae.base_module import (
            _scaled_residual_add,
        )

        residual = torch.randn(3, 8)
        before = residual.clone()
        _scaled_residual_add(residual, torch.randn(3, 8), torch.randn(8))
        self.assertTrue(torch.equal(residual, before), "residual 被就地改写了")

    def test_grad_mode_falls_back_to_out_of_place(self):
        """开梯度时必须走非就地路径，否则 autograd 图会断。"""
        import torch

        from minimax_h3_nodes.vendor.minimax_h3_video_vae.base_module import (
            _scaled_residual_add,
        )

        x = torch.randn(2, 4, requires_grad=True)
        with torch.enable_grad():
            out = _scaled_residual_add(torch.randn(2, 4), x, torch.ones(4))
        self.assertTrue(out.requires_grad)
        out.sum().backward()
        self.assertIsNotNone(x.grad)


@unittest.skipUnless(HAS_TORCH, "artifact container has no PyTorch")
class CausalTemporalPadTests(unittest.TestCase):
    def test_f_pad_matches_zeros_cat(self):
        """F.pad 与原 zeros_like+expand+cat 必须产生相同张量。"""
        import torch
        import torch.nn.functional as F

        for kernel_t in (2, 3, 5):
            x = torch.randn(1, 3, 4, 2, 2)
            zeros = torch.zeros_like(x[:, :, :1, :, :]).expand(
                -1, -1, kernel_t - 1, -1, -1
            )
            want = torch.cat([zeros, x], dim=2)
            got = F.pad(x, (0, 0, 0, 0, kernel_t - 1, 0), mode="constant")
            self.assertTrue(torch.equal(got, want), f"kernel_t={kernel_t}")


@unittest.skipUnless(HAS_TORCH, "artifact container has no PyTorch")
class NormSiluTests(unittest.TestCase):
    def test_inplace_silu_matches_out_of_place(self):
        import torch
        import torch.nn as nn
        import torch.nn.functional as F

        from minimax_h3_nodes.vendor.minimax_h3_video_vae.vae_cnn import norm_silu

        norm = nn.GroupNorm(2, 4)
        x = torch.randn(1, 4, 2, 3, 3)
        with torch.no_grad():
            want = F.silu(norm(x))
            got = norm_silu(x, norm)
        self.assertTrue(torch.equal(got, want))

    def test_input_is_not_clobbered(self):
        import torch
        import torch.nn as nn

        from minimax_h3_nodes.vendor.minimax_h3_video_vae.vae_cnn import norm_silu

        norm = nn.GroupNorm(2, 4)
        x = torch.randn(1, 4, 2, 3, 3)
        before = x.clone()
        with torch.no_grad():
            norm_silu(x, norm)
        self.assertTrue(torch.equal(x, before), "norm_silu 就地改写了输入")


@unittest.skipUnless(HAS_CUDA, "QK norm 快路径只在 CUDA 上生效")
class ApplyQKNormTests(unittest.TestCase):
    def test_affine_free_fast_path_is_bit_exact(self):
        """无仿射参数时，autocast 快路径必须与 fp32 往返逐位相同。"""
        import torch
        import torch.nn as nn

        from minimax_h3_nodes.vendor.minimax_h3_video_vae.attention import (
            _apply_qk_norm,
            _vit_norm_input,
        )

        for norm_cls in (nn.LayerNorm, nn.RMSNorm):
            for dtype in (torch.float16, torch.bfloat16):
                norm = norm_cls(64, eps=1e-6, elementwise_affine=False).cuda()
                self.assertIsNone(getattr(norm, "weight", None))
                x = torch.randn(2, 8, 16, 64, dtype=dtype, device="cuda")
                with torch.no_grad():
                    want = norm(_vit_norm_input(norm, x)).to(x.dtype)
                    got = _apply_qk_norm(norm, x)
                self.assertEqual(got.dtype, x.dtype)
                self.assertTrue(
                    torch.equal(got, want),
                    f"{norm_cls.__name__}/{dtype} 不逐位相同",
                )

    def test_affine_norm_uses_original_path(self):
        """有 weight 时不能走快路径（快路径的前提是无仿射参数）。"""
        import torch
        import torch.nn as nn

        from minimax_h3_nodes.vendor.minimax_h3_video_vae.attention import (
            _apply_qk_norm,
            _vit_norm_input,
        )

        norm = nn.LayerNorm(32, eps=1e-6, elementwise_affine=True).cuda()
        x = torch.randn(2, 4, 8, 32, dtype=torch.bfloat16, device="cuda")
        with torch.no_grad():
            want = norm(_vit_norm_input(norm, x)).to(x.dtype)
            got = _apply_qk_norm(norm, x)
        self.assertTrue(torch.equal(got, want))


if __name__ == "__main__":
    unittest.main()
