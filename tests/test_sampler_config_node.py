import unittest
from pathlib import Path

from minimax_h3_nodes.api._shared import SAMPLER_CONFIG_TYPE
from minimax_h3_nodes.nodes import (
    MiniMaxH3DualSigmaSampler,
    MiniMaxH3SamplerConfig,
)


class SamplerConfigNodeTests(unittest.TestCase):
    def test_sampler_config_input_is_optional_link_not_widget(self):
        """A custom type renders as a link input and stays out of widgets_values."""

        schema = MiniMaxH3DualSigmaSampler.INPUT_TYPES()
        self.assertIn("sampler_config", schema["optional"])
        self.assertNotIn("sampler_config", schema["required"])
        input_type = schema["optional"]["sampler_config"][0]
        self.assertEqual(input_type, SAMPLER_CONFIG_TYPE)
        self.assertNotIn(
            input_type, {"INT", "FLOAT", "STRING", "BOOLEAN", "COMBO"}
        )
        self.assertNotIsInstance(input_type, (list, tuple))

    def test_sampler_signature_defaults_config_to_none(self):
        import inspect

        params = inspect.signature(MiniMaxH3DualSigmaSampler.sample).parameters
        self.assertIn("sampler_config", params)
        self.assertIsNone(params["sampler_config"].default)

    def test_kernel_ships_with_the_plugin(self):
        """The kernel ships with the plugin, so kernel_path is only an override."""

        schema = MiniMaxH3SamplerConfig.INPUT_TYPES()
        self.assertNotIn("sparse_kernel_path", schema["required"])
        self.assertIn("sparse_kernel_path", schema.get("optional", {}))
        self.assertEqual(schema["optional"]["sparse_kernel_path"][1]["default"], "")

        root = Path(__file__).resolve().parents[1]
        vendored = root / "minimax_h3_nodes" / "vendor" / "solattn"
        for name in ("__init__.py", "_tri_fwd.py", "_preprocess.py"):
            self.assertTrue((vendored / name).is_file(), f"missing {name}")

    def test_missing_triton_falls_back_to_dense_instead_of_raising(self):
        """A missing Triton must degrade to dense, not fail the sampling."""

        from unittest import mock

        from minimax_h3_nodes.runtime import solattn_experimental

        with mock.patch.object(
            solattn_experimental, "_load_kernel",
            side_effect=ImportError("No module named 'triton'"),
        ):
            solattn_experimental._state["kernel"] = None

            class Branch:
                img_pos = None

            solattn_experimental.begin_sampling(
                Branch(), config={"enabled": True, "tau": 1.2}
            )
        self.assertIsNone(solattn_experimental._state["cfg"])
        self.assertIsNone(
            solattn_experimental.maybe_attention(None, None, None, 1.0)
        )

    def test_optional_widgets_keep_their_shipped_order(self):
        """Knobs shipped after v1 must keep append order so saved graphs align.

        New knobs go at the END of this list, never in the middle.
        """

        from minimax_h3_nodes.runtime.h3_settings import TELEMETRY_STEP_ABORT_SECONDS

        schema = MiniMaxH3SamplerConfig.INPUT_TYPES()
        self.assertEqual(
            list(schema["optional"]),
            [
                "sparse_kernel_path",
                "sparse_int8_qk",
                "dense_sage_attention",
                "step_abort_seconds",
            ],
        )
        self.assertFalse(schema["optional"]["sparse_int8_qk"][1]["default"])
        self.assertFalse(schema["optional"]["dense_sage_attention"][1]["default"])
        # Defaults to the global guard, so connecting the node changes nothing
        # until the knob is actually touched.
        self.assertEqual(
            schema["optional"]["step_abort_seconds"][1]["default"],
            float(TELEMETRY_STEP_ABORT_SECONDS),
        )

    def test_int8_qk_selects_the_int8_kernel(self):
        from minimax_h3_nodes.runtime import solattn_experimental

        try:
            from minimax_h3_nodes.vendor import solattn as vendored

            solattn_experimental._state["kernel"] = None
            self.assertIs(
                solattn_experimental._load_kernel(int8_qk=True),
                vendored.sol_attn_int8,
            )
            self.assertIs(
                solattn_experimental._load_kernel(int8_qk=False),
                vendored.sol_attn,
            )
        except ImportError as exc:
            self.skipTest(f"triton unavailable: {exc}")
        finally:
            solattn_experimental._state["kernel"] = None

    def test_config_node_builds_disabled_payload_by_default(self):
        defaults = {
            name: spec[1]["default"]
            for name, spec in MiniMaxH3SamplerConfig.INPUT_TYPES()["required"].items()
        }
        self.assertFalse(defaults["sparse_attention"])
        (payload,) = MiniMaxH3SamplerConfig().build(**defaults)
        self.assertEqual(payload["schema"], SAMPLER_CONFIG_TYPE)
        self.assertFalse(payload["sparse_attention"]["enabled"])

    def test_config_node_rejects_inverted_window(self):
        with self.assertRaises(ValueError):
            MiniMaxH3SamplerConfig().build(
                sparse_attention=True,
                sparse_tau=1.2,
                sparse_start_percent=0.9,
                sparse_end_percent=0.2,
                sparse_min_tokens=4096,
                sparse_kernel_path="",
            )

    def test_disabled_config_keeps_sparse_path_off(self):
        from minimax_h3_nodes.runtime import solattn_experimental

        (payload,) = MiniMaxH3SamplerConfig().build(
            sparse_attention=False,
            sparse_tau=1.2,
            sparse_start_percent=0.2,
            sparse_end_percent=0.9,
            sparse_min_tokens=4096,
            sparse_kernel_path="",
        )

        class Branch:
            img_pos = None

        solattn_experimental.begin_sampling(
            Branch(), config=payload["sparse_attention"]
        )
        self.assertIsNone(solattn_experimental._state["cfg"])
        self.assertIsNone(
            solattn_experimental.maybe_attention(None, None, None, 1.0)
        )

    def test_explicit_config_beats_config_file(self):
        """An explicit config wins, so a stale file cannot switch sparse on."""

        import json
        import os
        import tempfile
        from unittest import mock

        from minimax_h3_nodes.runtime import solattn_experimental

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "solattn.json")
            with open(path, "w", encoding="utf-8") as fh:
                json.dump({"enabled": True, "tau": 2.0}, fh)
            with mock.patch.dict(
                os.environ, {"MINIMAX_H3_SOLATTN_CONFIG": path}
            ):

                class Branch:
                    img_pos = None

                solattn_experimental.begin_sampling(
                    Branch(), config={"enabled": False}
                )
                self.assertIsNone(solattn_experimental._state["cfg"])


if __name__ == "__main__":
    unittest.main()
