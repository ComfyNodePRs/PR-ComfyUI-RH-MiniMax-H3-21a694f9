import { app } from "../../scripts/app.js";

const MODEL_LOADER = "RHMiniMaxH3ModelLoader";
const TEXT_ENCODER_LOADER = "RHMiniMaxH3TextEncoderLoader";
const VAE_LOADER = "RHMiniMaxH3VAELoader";
const VIDEO_GEN = "RHMiniMaxH3VideoGen";
const REF_GEN = "RHMiniMaxH3RefGen";
const TARGET_NODES = new Set([
  MODEL_LOADER,
  TEXT_ENCODER_LOADER,
  VAE_LOADER,
  VIDEO_GEN,
  REF_GEN,
]);
const LEGACY_BACKENDS = new Set(["auto", "sdpa", "sage", "ck"]);

function migrateValues(nodeName, values) {
  if (
    (nodeName === VIDEO_GEN || nodeName === REF_GEN) &&
    values &&
    typeof values === "object" &&
    !Array.isArray(values)
  ) {
    const current = { ...values };
    if (current.steps === undefined && current.sigma_points !== undefined) {
      current.steps = current.sigma_points;
    }
    delete current.sigma_points;
    delete current.model_root;
    delete current.dtype;
    return current;
  }

  if (!Array.isArray(values)) return values;

  if (nodeName === MODEL_LOADER) {
    let current = values;
    // Oldest order: root, dtype, transformer, attention, lora, strength.
    if (
      current.length >= 6 &&
      LEGACY_BACKENDS.has(String(current[3] ?? "").toLowerCase())
    ) {
      current = [...current.slice(0, 3), ...current.slice(4)];
    }
    // Previous order: root, dtype, transformer, lora, strength.
    if (current.length >= 5) {
      return [current[2], current[3], current[4]];
    }
    // Short-lived order: transformer, dtype, lora, strength.
    if (current.length === 4) {
      return [current[0], current[2], current[3]];
    }
    return current;
  }

  // Previous text-encoder order: root, dtype, text_encoder.
  if (nodeName === TEXT_ENCODER_LOADER && values.length >= 3) {
    return [values[2]];
  }
  // Short-lived order: text_encoder, dtype.
  if (nodeName === TEXT_ENCODER_LOADER && values.length === 2) {
    return [values[0]];
  }

  // Previous dual-VAE order: root, video_vae, audio_vae.
  if (nodeName === VAE_LOADER && values.length >= 3) {
    return [values[1], values[2]];
  }

  return values;
}

app.registerExtension({
  name: "RH.MiniMaxH3.ModelLoaderWidgetMigration",

  rh: {
    type: "nodes",
    nodes: [...TARGET_NODES],
  },

  async beforeRegisterNodeDef(nodeType, nodeData) {
    const nodeName = nodeData?.name;
    if (!TARGET_NODES.has(nodeName)) return;

    const onConfigure = nodeType.prototype.onConfigure;
    nodeType.prototype.onConfigure = function (info) {
      if (info) {
        info.widgets_values = migrateValues(nodeName, info.widgets_values);
      }
      return onConfigure?.apply(this, arguments);
    };
  },
});
