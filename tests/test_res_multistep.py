"""res_multistep 二阶采样：系数不变量、常量 denoiser 精确性、sample_h3 集成。"""
import importlib.util
import math
import unittest
from contextlib import contextmanager
from unittest import mock


HAS_TORCH = importlib.util.find_spec("torch") is not None


class ResMultistepCoeffTests(unittest.TestCase):
    def _schedule(self, points=8, shift=12.0):
        # 与 shifted_sigma_schedule 同形：linspace(1,0) 过 shift 再补 0 终点
        base = [1.0 - i / (points - 1) for i in range(points)]
        return [shift * b / (1.0 + (shift - 1.0) * b) for b in base]

    def test_boundary_steps_fall_back_to_euler(self):
        from minimax_h3_nodes.runtime.sampler_core import res_multistep_coeffs

        sigmas = self._schedule()
        coeffs = res_multistep_coeffs(sigmas)
        self.assertEqual(len(coeffs), len(sigmas) - 1)
        self.assertIsNone(coeffs[0])  # 首步无历史
        self.assertIsNone(coeffs[-1])  # 终步 sigma_next=0
        for c in coeffs[1:-1]:
            self.assertIsNotNone(c)

    def test_weights_sum_matches_euler_mass(self):
        """h*b1 + h*b2 == 1 - ratio：old==new 时严格退化为 euler。"""
        from minimax_h3_nodes.runtime.sampler_core import res_multistep_coeffs

        for shift in (12.0, 3.0):
            sigmas = self._schedule(points=11, shift=shift)
            coeffs = res_multistep_coeffs(sigmas)
            for i, c in enumerate(coeffs):
                if c is None:
                    continue
                hb1, hb2 = c
                ratio = sigmas[i + 1] / sigmas[i]
                self.assertAlmostEqual(hb1 + hb2, 1.0 - ratio, places=12,
                                       msg=f"step={i} shift={shift}")

    def test_negative_sigma_rejected(self):
        from minimax_h3_nodes.runtime.sampler_core import res_multistep_coeffs

        with self.assertRaises(ValueError):
            res_multistep_coeffs([1.0, -0.5, 0.0])


@unittest.skipUnless(HAS_TORCH, "artifact container has no PyTorch")
class ResMultistepStepTests(unittest.TestCase):
    def test_degrades_to_euler_when_history_equals_current(self):
        import torch

        from minimax_h3_nodes.runtime.sampler_core import (
            euler_eta0_step,
            res_multistep_coeffs,
            res_multistep_eta0_step,
        )

        sigmas = [1.0, 0.7, 0.4, 0.1, 0.0]
        coeffs = res_multistep_coeffs(sigmas)
        state = torch.randn(4, 96, dtype=torch.float32, generator=None)
        denoised = torch.randn_like(state)
        for i in (1, 2):
            hb1, hb2 = coeffs[i]
            got = res_multistep_eta0_step(
                state, denoised, denoised,
                sigma_curr=sigmas[i], sigma_next=sigmas[i + 1],
                hb1=hb1, hb2=hb2,
            )
            want = euler_eta0_step(
                state, denoised, sigma_curr=sigmas[i], sigma_next=sigmas[i + 1]
            )
            torch.testing.assert_close(got, want, rtol=1e-6, atol=1e-6)

    def test_exact_for_constant_denoiser(self):
        """常量 denoiser 下指数积分器应精确命中解析解 x(σ)=D+(x0-D)·σ/σ0。"""
        import torch

        from minimax_h3_nodes.runtime.sampler_core import (
            euler_eta0_step,
            res_multistep_coeffs,
            res_multistep_eta0_step,
        )

        sigmas = [1.0, 0.8, 0.55, 0.3, 0.12, 0.0]
        coeffs = res_multistep_coeffs(sigmas)
        d_const = torch.full((3, 8), 0.375, dtype=torch.float64)
        x0 = torch.randn(3, 8, dtype=torch.float64)
        x = x0.clone()
        old = None
        for i in range(len(sigmas) - 1):
            if coeffs[i] is not None and old is not None:
                hb1, hb2 = coeffs[i]
                x = res_multistep_eta0_step(
                    x, d_const, old,
                    sigma_curr=sigmas[i], sigma_next=sigmas[i + 1],
                    hb1=hb1, hb2=hb2,
                )
            else:
                x = euler_eta0_step(
                    x, d_const, sigma_curr=sigmas[i], sigma_next=sigmas[i + 1]
                )
            old = d_const
        # 终点 sigma=0：解析解就是 D 本身
        torch.testing.assert_close(x, d_const, rtol=1e-12, atol=1e-12)

    def test_second_order_beats_euler_on_linear_denoiser(self):
        """denoised 随 σ 线性变化时，二阶法的终点误差应显著小于一阶 Euler。"""
        import torch

        from minimax_h3_nodes.runtime.sampler_core import (
            euler_eta0_step,
            res_multistep_coeffs,
            res_multistep_eta0_step,
        )

        # dx/dσ = (x - D(σ))/σ，D(σ) = a + b·σ 有解析解：
        # x(σ) = a + b·σ·(C - log σ)，由初值定 C
        a, b = 0.2, 1.5
        sigma0, sigma_end = 1.0, 1e-4
        c0 = 3.0
        x_init = a + b * sigma0 * (c0 - math.log(sigma0))
        exact_end = a + b * sigma_end * (c0 - math.log(sigma_end))

        def run(n, use_res):
            sigmas = [
                sigma0 * (sigma_end / sigma0) ** (i / n) for i in range(n + 1)
            ]
            coeffs = res_multistep_coeffs(sigmas)
            x = torch.tensor([x_init], dtype=torch.float64)
            old = None
            for i in range(n):
                d = torch.tensor([a + b * sigmas[i]], dtype=torch.float64)
                if use_res and coeffs[i] is not None and old is not None:
                    hb1, hb2 = coeffs[i]
                    x = res_multistep_eta0_step(
                        x, d, old, sigma_curr=sigmas[i], sigma_next=sigmas[i + 1],
                        hb1=hb1, hb2=hb2,
                    )
                else:
                    x = euler_eta0_step(
                        x, d, sigma_curr=sigmas[i], sigma_next=sigmas[i + 1]
                    )
                old = d
            return abs(float(x[0]) - exact_end)

        # 同步数下二阶应明显占优
        self.assertLess(run(24, use_res=True), run(24, use_res=False) * 0.5)
        # 收敛阶：步数翻倍，二阶误差 ≈ 1/4（留裕量断 <0.35），一阶只有 ≈ 1/2
        self.assertLess(run(48, use_res=True), run(24, use_res=True) * 0.35)
        self.assertGreater(run(48, use_res=False), run(24, use_res=False) * 0.35)

    def test_shape_mismatch_rejected(self):
        import torch

        from minimax_h3_nodes.runtime.sampler_core import res_multistep_eta0_step

        with self.assertRaises(ValueError):
            res_multistep_eta0_step(
                torch.zeros(2, 4), torch.zeros(2, 4), torch.zeros(3, 4),
                sigma_curr=0.5, sigma_next=0.25, hb1=0.3, hb2=0.1,
            )


@unittest.skipUnless(HAS_TORCH, "artifact container has no PyTorch")
class ResMultistepSampleH3Tests(unittest.TestCase):
    @contextmanager
    def _tiny_runtime(self, sampling):
        # sample_h3 的全局命名空间在 runtime.sampler_core；patch facade 不生效
        from minimax_h3_nodes.runtime import sampler_core

        passthrough = lambda value, **_kwargs: dict(value)
        with (
            mock.patch.object(
                sampler_core, "_require_accelerated_sampler_device",
                return_value=None,
            ),
            mock.patch.object(
                sampler_core, "validate_conditioning_v2", side_effect=passthrough
            ),
            mock.patch.object(
                sampler_core, "validate_av_latent_v2", side_effect=passthrough
            ),
        ):
            yield

    def _fixture(self):
        import torch

        text_len = 2
        seq_len = 8
        visual_clean = torch.full((1, 96), 0.25, dtype=torch.float32)
        audio_clean = torch.full((2, 32), -0.5, dtype=torch.float32)
        packed = {
            "seq_len": torch.tensor(seq_len),
            "img_pos": torch.tensor([2, 7]),
            "audio_pos": torch.tensor([3, 4, 5, 6]),
            "text_pos": torch.tensor([0, 1]),
            "update_mask": torch.tensor([False, True]),
            "audio_update_mask": torch.tensor([False, False, True, True]),
            "img_position_ids": torch.zeros(seq_len, 3, dtype=torch.float64),
            "token_tags": torch.tensor([1, 1, 0, 2, 2, 2, 2, 0]),
            "cu_seqlens": torch.tensor([0, seq_len, seq_len], dtype=torch.int32),
            "visual_cond_rows": visual_clean,
            "audio_ref_rows": audio_clean,
            "visual_condition_shapes": [(1, 2, 2)],
            "audio_reference_t": [1],
            "latent_shape": (1, 2, 2, 24),
            "audio_shape": (2, 32, 1),
            "task": "ref2va",
            "partition": "ref2va",
            "condition_blocks": (
                {
                    "kind": "video_audio",
                    "condition_index": 0,
                    "latent_t": 1,
                    "latent_h": 2,
                    "latent_w": 2,
                    "ref_audio_t": 1,
                },
            ),
        }
        conditioning = {
            "schema": "minimax_h3_conditioning/v2",
            "task": "ref2va",
            "partition": "ref2va",
            "prompt_embeds": torch.zeros(text_len, 5120),
            "conditions": [{"type": "video_audio", "condition_index": 0}],
        }
        target = {
            "schema": "minimax_h3_target/v2",
            "task": "ref2va",
            "partition": "ref2va",
            "video_latent_t": 1,
            "video_latent_h": 2,
            "video_latent_w": 2,
            "audio_latent_t": 1,
        }
        av_latent = {
            "schema": "minimax_h3_av_latent/v2",
            "task": "ref2va",
            "partition": "ref2va",
            "target": target,
            "video": torch.zeros(1, 24, 1, 2, 2),
            "audio": torch.zeros(2, 32, 1),
            "sampled": False,
        }
        return packed, conditioning, av_latent

    class _ZeroVelocity:
        device = None

        def __init__(self):
            import torch

            self.device = torch.device("cpu")
            self.calls = 0

        def __call__(self, **kwargs):
            import torch

            self.calls += 1
            img_pos = kwargs["img_pos_info"]["position_ids"]
            audio_pos = kwargs["audio_pos_info"]["position_ids"]
            visual_rows = kwargs["x"][0].index_select(0, img_pos)
            audio_rows = kwargs["audio_x"][0].index_select(0, audio_pos)
            return torch.zeros_like(visual_rows), torch.zeros_like(audio_rows)

    def test_res_multistep_mode_runs_and_reports(self):
        import minimax_h3_nodes.sampling as sampling

        packed, conditioning, av_latent = self._fixture()
        model = self._ZeroVelocity()
        with self._tiny_runtime(sampling):
            output = sampling.sample_h3(
                transformer=model,
                conditioning=conditioning,
                av_latent=av_latent,
                packed=packed,
                seed=7,
                sigma_points=5,
                video_shift=12.0,
                audio_shift=3.0,
                sampler_mode="res_multistep",
            )
        self.assertEqual(model.calls, 4)  # 5 sigma 点 = 4 次 DiT
        self.assertTrue(output["sampled"])
        self.assertTrue(bool(output["video"].isfinite().all()))
        self.assertTrue(bool(output["audio"].isfinite().all()))
        tel = output.get("telemetry") or {}
        self.assertEqual(tel.get("sampler_mode"), "res_multistep")

    def test_res_multistep_forces_accel_off(self):
        import minimax_h3_nodes.sampling as sampling

        from minimax_h3_nodes.runtime import sampler_core

        packed, conditioning, av_latent = self._fixture()
        model = self._ZeroVelocity()
        with self._tiny_runtime(sampling):
            with mock.patch.object(
                sampler_core, "_prepare_accel_for_sample", wraps=None
            ) as prep:
                prep.return_value = None
                sampling.sample_h3(
                    transformer=model,
                    conditioning=conditioning,
                    av_latent=av_latent,
                    packed=packed,
                    seed=7,
                    sigma_points=4,
                    video_shift=12.0,
                    audio_shift=3.0,
                    sampler_mode="res_multistep",
                    accel="minimax-h3-velocity-cache-v1",
                )
        self.assertEqual(prep.call_args.kwargs.get("accel"), "off")

    def test_accel_honoured_when_explicitly_allowed(self):
        """allow_accel_with_res_multistep=True 时不再强制 off（用户自担风险）。"""
        from minimax_h3_nodes.runtime import sampler_core

        import minimax_h3_nodes.sampling as sampling

        packed, conditioning, av_latent = self._fixture()
        model = self._ZeroVelocity()
        with self._tiny_runtime(sampling):
            with mock.patch.object(
                sampler_core, "_prepare_accel_for_sample", wraps=None
            ) as prep:
                prep.return_value = None
                sampling.sample_h3(
                    transformer=model,
                    conditioning=conditioning,
                    av_latent=av_latent,
                    packed=packed,
                    seed=7,
                    sigma_points=4,
                    video_shift=12.0,
                    audio_shift=3.0,
                    sampler_mode="res_multistep",
                    accel="minimax-h3-velocity-cache-v1",
                    allow_accel_with_res_multistep=True,
                )
        self.assertEqual(
            prep.call_args.kwargs.get("accel"), "minimax-h3-velocity-cache-v1"
        )

    def test_unknown_sampler_mode_rejected(self):
        import minimax_h3_nodes.sampling as sampling

        packed, conditioning, av_latent = self._fixture()
        model = self._ZeroVelocity()
        with self._tiny_runtime(sampling):
            with self.assertRaises(ValueError):
                sampling.sample_h3(
                    transformer=model,
                    conditioning=conditioning,
                    av_latent=av_latent,
                    packed=packed,
                    seed=7,
                    sigma_points=4,
                    video_shift=12.0,
                    audio_shift=3.0,
                    sampler_mode="dpm++",
                )

    def test_euler_default_unchanged_by_new_param(self):
        """不传 sampler_mode 时输出必须与显式 euler 逐位一致（回归保护）。"""
        import torch

        import minimax_h3_nodes.sampling as sampling

        packed, conditioning, av_latent = self._fixture()
        outputs = []
        for kwargs in ({}, {"sampler_mode": "euler"}):
            model = self._ZeroVelocity()
            with self._tiny_runtime(sampling):
                out = sampling.sample_h3(
                    transformer=model,
                    conditioning=conditioning,
                    av_latent=av_latent,
                    packed=packed,
                    seed=11,
                    sigma_points=4,
                    video_shift=12.0,
                    audio_shift=3.0,
                    **kwargs,
                )
            outputs.append(out)
        torch.testing.assert_close(
            outputs[0]["video"], outputs[1]["video"], rtol=0, atol=0
        )
        torch.testing.assert_close(
            outputs[0]["audio"], outputs[1]["audio"], rtol=0, atol=0
        )


if __name__ == "__main__":
    unittest.main()
