"""V1 execution paths must accept wrappers from the merged V2 loaders."""

import unittest

from minimax_h3_nodes.api._shared import (
    H3_MODEL_SCHEMA,
    H3_MODEL_SCHEMA_V2,
    H3_TEXT_ENCODER_SCHEMA,
    H3_TEXT_ENCODER_SCHEMA_V2,
    H3_VAE_SCHEMA,
    H3_VAE_SCHEMA_V2,
    _require_wrapper_schema,
    _unwrap_runtime_handle,
)


class UnifiedWrapperCompatibilityTests(unittest.TestCase):
    def test_text_encoder_handle_accepts_direct_and_merged_schemas(self):
        handle = object()
        for schema in (H3_TEXT_ENCODER_SCHEMA, H3_TEXT_ENCODER_SCHEMA_V2):
            with self.subTest(schema=schema):
                self.assertIs(
                    _unwrap_runtime_handle(
                        {"schema": schema, "handle": handle},
                        (H3_TEXT_ENCODER_SCHEMA, H3_TEXT_ENCODER_SCHEMA_V2),
                        "h3_text_encoder",
                    ),
                    handle,
                )

    def test_legacy_vae_paths_accept_direct_and_merged_schemas(self):
        for schema in (H3_VAE_SCHEMA, H3_VAE_SCHEMA_V2):
            wrapper = {"schema": schema, "bundle": object()}
            with self.subTest(schema=schema):
                self.assertIs(
                    _require_wrapper_schema(
                        wrapper,
                        (H3_VAE_SCHEMA, H3_VAE_SCHEMA_V2),
                        "h3_vae_bundle",
                    ),
                    wrapper,
                )

    def test_model_port_accepts_both_schemas_but_not_arbitrary_payloads(self):
        for schema in (H3_MODEL_SCHEMA, H3_MODEL_SCHEMA_V2):
            with self.subTest(schema=schema):
                wrapper = {"schema": schema}
                self.assertIs(
                    _require_wrapper_schema(
                        wrapper,
                        (H3_MODEL_SCHEMA, H3_MODEL_SCHEMA_V2),
                        "h3_model",
                    ),
                    wrapper,
                )
        with self.assertRaises(TypeError):
            _require_wrapper_schema(
                {"schema": "wrong"},
                (H3_MODEL_SCHEMA, H3_MODEL_SCHEMA_V2),
                "h3_model",
            )


if __name__ == "__main__":
    unittest.main()
