"""telemetry / 矩阵汇总单测（无需 GPU）。"""
from __future__ import annotations
import json, tempfile, unittest
from pathlib import Path
from unittest import mock

class TestTelemetry(unittest.TestCase):
    def test_stage_and_summary_cpu(self):
        from minimax_h3_nodes.runtime.telemetry import H3Telemetry
        with mock.patch("minimax_h3_nodes.runtime.telemetry.OPT_TELEMETRY", True), \
             mock.patch("minimax_h3_nodes.runtime.telemetry.TELEMETRY_CUDA_EVENTS", False):
            tel = H3Telemetry(device="cpu", enabled=True)
            with tel.stage("packed_branch"):
                pass
            with tel.denoise_step(0):
                pass
            with tel.denoise_step(1):
                pass
            s = tel.summary()
            self.assertIn("packed_branch", s["stages_s"])
            self.assertEqual(s["step_count"], 2)
            self.assertIsNotNone(s["step_host_s"]["p50"])

    def test_abort_after_two_slow_steps(self):
        from minimax_h3_nodes.runtime.telemetry import H3Telemetry
        with mock.patch("minimax_h3_nodes.runtime.telemetry.OPT_TELEMETRY", True), \
             mock.patch("minimax_h3_nodes.runtime.telemetry.TELEMETRY_CUDA_EVENTS", False), \
             mock.patch("minimax_h3_nodes.runtime.telemetry.TELEMETRY_STEP_ABORT_SECONDS", 1e-9):
            tel = H3Telemetry(enabled=True)
            with tel.denoise_step(0): pass
            with tel.denoise_step(1): pass
            self.assertIsNotNone(tel.aborted_reason)

    def test_abort_exempt(self):
        from minimax_h3_nodes.runtime.telemetry import H3Telemetry
        with mock.patch("minimax_h3_nodes.runtime.telemetry.OPT_TELEMETRY", True), \
             mock.patch("minimax_h3_nodes.runtime.telemetry.TELEMETRY_CUDA_EVENTS", False), \
             mock.patch("minimax_h3_nodes.runtime.telemetry.TELEMETRY_STEP_ABORT_SECONDS", 1e-9):
            tel = H3Telemetry(enabled=True)
            with tel.denoise_step(0, abort_exempt=True): pass
            with tel.denoise_step(1, abort_exempt=True): pass
            self.assertIsNone(tel.aborted_reason)

    def test_step_abort_seconds_override(self):
        """Per-run override beats the global default (both directions)."""
        from minimax_h3_nodes.runtime.telemetry import H3Telemetry
        with mock.patch("minimax_h3_nodes.runtime.telemetry.OPT_TELEMETRY", True), \
             mock.patch("minimax_h3_nodes.runtime.telemetry.TELEMETRY_CUDA_EVENTS", False), \
             mock.patch("minimax_h3_nodes.runtime.telemetry.TELEMETRY_STEP_ABORT_SECONDS", 1e-9):
            # A generous override rescues a run the global default would kill.
            tel = H3Telemetry(enabled=True, step_abort_seconds=3600.0)
            with tel.denoise_step(0): pass
            with tel.denoise_step(1): pass
            self.assertIsNone(tel.aborted_reason)

        with mock.patch("minimax_h3_nodes.runtime.telemetry.OPT_TELEMETRY", True), \
             mock.patch("minimax_h3_nodes.runtime.telemetry.TELEMETRY_CUDA_EVENTS", False), \
             mock.patch("minimax_h3_nodes.runtime.telemetry.TELEMETRY_STEP_ABORT_SECONDS", 3600.0):
            # ...and a tight override still trips when asked to.
            tel = H3Telemetry(enabled=True, step_abort_seconds=1e-9)
            with tel.denoise_step(0): pass
            with tel.denoise_step(1): pass
            self.assertIsNotNone(tel.aborted_reason)

    def test_slow_step_exemption_keys_off_total_work(self):
        """The size exemption must track sequence length, not width.

        Regression: `width >= 1344 and frames >= 124` rejected a 1280x736
        15-second job whose sequence is 2.6x the validated baseline, so that
        workload aborted on every single run.
        """
        from minimax_h3_nodes.runtime.sampler_core import slow_step_abort_exempt

        # 1280x736 / 15s (362 frames) -- 2.6x the baseline's work
        self.assertTrue(slow_step_abort_exempt(
            "t2va", {"width": 1280, "height": 736, "frame_count": 362}))
        # the validated baseline itself stays exempt
        self.assertTrue(slow_step_abort_exempt(
            "t2va", {"width": 1344, "height": 768, "frame_count": 124}))
        # ref2va is exempt regardless of size
        self.assertTrue(slow_step_abort_exempt(
            "ref2va", {"width": 512, "height": 288, "frame_count": 5}))
        # small jobs keep the guard
        self.assertFalse(slow_step_abort_exempt(
            "t2va", {"width": 832, "height": 480, "frame_count": 124}))
        self.assertFalse(slow_step_abort_exempt("t2va", None))

    def test_zero_disables_step_abort(self):
        """0 turns the guard off -- the escape hatch for long/offloaded runs."""
        from minimax_h3_nodes.runtime.telemetry import H3Telemetry
        with mock.patch("minimax_h3_nodes.runtime.telemetry.OPT_TELEMETRY", True), \
             mock.patch("minimax_h3_nodes.runtime.telemetry.TELEMETRY_CUDA_EVENTS", False), \
             mock.patch("minimax_h3_nodes.runtime.telemetry.TELEMETRY_STEP_ABORT_SECONDS", 1e-9):
            tel = H3Telemetry(enabled=True, step_abort_seconds=0.0)
            for step in range(3):
                with tel.denoise_step(step): pass
            self.assertIsNone(tel.aborted_reason)

class TestMatrixRunner(unittest.TestCase):
    def test_summarize_sidecars(self):
        from benchmarks import run_matrix
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            meta = {
                "schema": "minimax_h3_sidecar/v1",
                "task": "t2va", "width": 832, "height": 480, "frame_count": 124,
                "seed": 42, "residency_mode": "partial",
                "telemetry": {
                    "step_host_s": {"p50": 1.0, "p95": 2.0},
                    "peak_vram": {"allocated": 1000},
                    "stages_s": {"denoise_loop": 10.0},
                    "accel": "off",
                },
            }
            (root / "h3_a.json").write_text(json.dumps(meta), encoding="utf-8")
            meta2 = json.loads(json.dumps(meta)); meta2["telemetry"]["step_host_s"]["p50"] = 3.0
            (root / "h3_b.json").write_text(json.dumps(meta2), encoding="utf-8")
            report = run_matrix.summarize(list(run_matrix.iter_sidecars(root)))
            self.assertEqual(len(report), 1)
            row = next(iter(report.values()))
            self.assertEqual(row["n"], 2)
            self.assertEqual(row["step_p50_median"], 2.0)

    def test_matrix_lists_24gb_primary(self):
        matrix = json.loads((Path(__file__).resolve().parents[1] / "benchmarks" / "matrix.json").read_text(encoding="utf-8"))
        self.assertEqual(matrix["baseline_vram_gb"], 24)
        ids = [c["id"] for c in matrix["cases"]]
        self.assertIn("t2va_832x480_5s_int8_cold", ids)
        self.assertTrue(any(c.get("vram_tier") == "24gb" for c in matrix["cases"]))

if __name__ == "__main__":
    unittest.main()
