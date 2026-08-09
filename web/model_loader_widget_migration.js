import { app } from "../../scripts/app.js";

const MODEL_LOADER = "RHMiniMaxH3ModelLoader";
const LEGACY_BACKENDS = new Set(["auto", "sdpa", "sage"]);

app.registerExtension({
  name: "RH.MiniMaxH3.ModelLoaderWidgetMigration",

  rh: {
    type: "nodes",
    nodes: [MODEL_LOADER],
  },

  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData?.name !== MODEL_LOADER) return;

    const onConfigure = nodeType.prototype.onConfigure;
    nodeType.prototype.onConfigure = function (info) {
      const values = info?.widgets_values;
      // Legacy order: root, dtype, transformer, attention, lora, strength.
      // New order:    root, dtype, transformer,            lora, strength.
      if (
        Array.isArray(values) &&
        values.length >= 6 &&
        LEGACY_BACKENDS.has(String(values[3] ?? "").toLowerCase())
      ) {
        info.widgets_values = [...values.slice(0, 3), ...values.slice(4)];
      }
      return onConfigure?.apply(this, arguments);
    };
  },
});
