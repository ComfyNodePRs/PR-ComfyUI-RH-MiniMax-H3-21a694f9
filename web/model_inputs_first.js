import { app } from "../../scripts/app.js";

const TARGET_NODE_IDS = ["RHMiniMaxH3RefGen", "RHMiniMaxH3VideoGen"];
const TARGET_NODES = new Set(TARGET_NODE_IDS);
// Declaration order here is the desired display order.
const MODEL_INPUTS = ["h3_model", "h3_text_encoder", "h3_vae_bundle"];

function getLink(graph, id) {
  if (!graph || id == null) return undefined;
  const links = graph.links;
  if (!links) return undefined;
  if (typeof links.get === "function") return links.get(id);
  return links[id];
}

/**
 * Move the loader-override slots to the top of node.inputs.
 *
 * They are declared first in the Python schema, but because they are optional
 * ComfyUI groups them after every required input, which drops them below the
 * media slots. Reordering the array fixes the display; the only thing that
 * must follow is re-syncing every link's target_slot, which is exactly what
 * the frontend's own dynamicWidgets.spliceInputs does when Autogrow shifts
 * slots around.
 */
function hoistModelInputs(node) {
  const inputs = node.inputs;
  if (!Array.isArray(inputs) || inputs.length === 0) return;

  const wanted = [];
  for (const name of MODEL_INPUTS) {
    const found = inputs.find((input) => input?.name === name);
    if (found) wanted.push(found);
  }
  if (wanted.length === 0) return;

  // Already hoisted: leave the links alone.
  if (wanted.every((input, i) => inputs[i] === input)) return;

  const rest = inputs.filter((input) => !wanted.includes(input));
  node.inputs = [...wanted, ...rest];

  for (let i = 0; i < node.inputs.length; i++) {
    const input = node.inputs[i];
    if (input?.link == null) continue;
    const link = getLink(node.graph, input.link);
    if (link) link.target_slot = i;
  }
  node.setDirtyCanvas?.(true, true);
}

app.registerExtension({
  name: "RH.MiniMaxH3.ModelInputsFirst",

  rh: {
    type: "nodes",
    nodes: ["RHMiniMaxH3RefGen", "RHMiniMaxH3VideoGen"],
  },

  async setup() {
    if (typeof app.ensureNodesRegistered !== "function") return;
    await app.ensureNodesRegistered(new Set(TARGET_NODE_IDS));
  },

  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (!TARGET_NODES.has(nodeData?.name)) return;

    const onNodeCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const result = onNodeCreated?.apply(this, arguments);
      hoistModelInputs(this);
      return result;
    };

    // Loading a saved workflow rebuilds the slots from the serialized order,
    // so the hoist has to run again once configure is done.
    const onConfigure = nodeType.prototype.onConfigure;
    nodeType.prototype.onConfigure = function () {
      const result = onConfigure?.apply(this, arguments);
      hoistModelInputs(this);
      return result;
    };
  },

  // Autogrow adds its rows after configure; re-assert the order once the whole
  // graph has settled.
  afterConfigureGraph() {
    for (const node of app.graph?._nodes ?? []) {
      if (TARGET_NODES.has(node?.comfyClass)) hoistModelInputs(node);
    }
  },
});
