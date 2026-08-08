import os
import ast
import unittest
from pathlib import Path
from unittest import mock

import torch

ROOT = Path(__file__).resolve().parents[1]
KLVAE_PATH = ROOT / "minimax_h3_nodes/vendor/minimax_h3_video_vae/klvae.py"
PROCESSOR_PATH = ROOT / "minimax_h3_nodes/vendor/minimax_h3_video_vae/vae_processor.py"
KLVAE_SOURCE = KLVAE_PATH.read_text(encoding="utf-8")
PROCESSOR_SOURCE = PROCESSOR_PATH.read_text(encoding="utf-8")


def _load_stream_device_resolver():
    tree = ast.parse(KLVAE_SOURCE)
    function = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "_resolve_temporal_stream_output_device"
    )
    namespace = {"os": os, "torch": torch}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(KLVAE_PATH), "exec"), namespace)
    return namespace[function.name]


class TemporalDecodeMemoryTests(unittest.TestCase):
    def test_completed_chunks_default_to_cpu(self):
        resolve = _load_stream_device_resolver()
        with mock.patch.dict(
            os.environ,
            {"MINIMAX_H3_VAE_DECODER_STREAM_OUTPUT_DEVICE": "cpu"},
        ):
            self.assertEqual(
                resolve(torch.device("cuda:0")),
                torch.device("cpu"),
            )

    def test_keep_escape_hatch_preserves_input_device(self):
        resolve = _load_stream_device_resolver()
        with mock.patch.dict(
            os.environ,
            {"MINIMAX_H3_VAE_DECODER_STREAM_OUTPUT_DEVICE": "keep"},
        ):
            self.assertEqual(
                resolve(torch.device("cuda:0")),
                torch.device("cuda:0"),
            )

    def test_reverse_normalization_uses_in_place_ops(self):
        self.assertIn("tensor_rev[:, channel].sub_", PROCESSOR_SOURCE)
        self.assertIn(".div_(", PROCESSOR_SOURCE)
        self.assertIn("tensor_rev.clamp_(0, 1)", PROCESSOR_SOURCE)

    def test_streaming_implementation_allocates_on_resolved_device(self):
        self.assertIn(
            "output_device = _resolve_temporal_stream_output_device(z.device)",
            KLVAE_SOURCE,
        )
        self.assertIn("device=output_device", KLVAE_SOURCE)


if __name__ == "__main__":
    unittest.main()
