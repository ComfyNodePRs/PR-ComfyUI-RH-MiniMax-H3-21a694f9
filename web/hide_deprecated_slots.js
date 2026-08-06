import { app } from "../../scripts/app.js";

const PREFIX = "RHMiniMaxH3";

/** Node ids this plugin marked deprecated, gathered as ComfyUI registers them. */
const deprecatedIds = new Set();

/**
 * Drop this plugin's deprecated nodes from the slot-drag suggestion menus.
 *
 * ComfyUI's `deprecated` flag only filters the search box and the node tree
 * (nodeDefStore.visibleNodeDefs). The menu you get by dragging off a port is
 * LiteGraph's own type-match list, fed by `LiteGraph.slot_types_default_in/out`
 * (and `registered_slot_in_types/out_types`) which the core slotDefaults
 * extension fills without consulting that flag -- so superseded loaders keep
 * showing up there.
 *
 * The flag is only reachable from the `nodeData` argument of
 * beforeRegisterNodeDef; it is not attached to the registered node class, so it
 * has to be captured during registration rather than looked up later.
 *
 * Scoped to this plugin's own node ids on purpose: globally pruning every
 * deprecated node would change behaviour for unrelated packs.
 */
function pruneSlotDefaults() {
  const lg = globalThis.LiteGraph;
  if (!lg || deprecatedIds.size === 0) return;

  for (const table of [lg.slot_types_default_in, lg.slot_types_default_out]) {
    if (!table) continue;
    for (const type of Object.keys(table)) {
      const list = table[type];
      if (!Array.isArray(list)) continue;
      const kept = list.filter((id) => !deprecatedIds.has(id));
      if (kept.length !== list.length) table[type] = kept;
    }
  }

  // LiteGraph's search box filters through these parallel tables, which store
  // comfyClass strings rather than node ids.
  for (const table of [lg.registered_slot_in_types, lg.registered_slot_out_types]) {
    if (!table) continue;
    for (const type of Object.keys(table)) {
      const entry = table[type];
      if (!Array.isArray(entry?.nodes)) continue;
      entry.nodes = entry.nodes.filter((node) => {
        const id = typeof node === "string" ? node : node?.comfyClass ?? node?.type;
        return !deprecatedIds.has(id);
      });
    }
  }
}

app.registerExtension({
  name: "RH.MiniMaxH3.HideDeprecatedFromSlotMenu",

  rh: {
    type: "nodes",
    nodes: [],
  },

  async beforeRegisterNodeDef(_nodeType, nodeData) {
    const name = nodeData?.name;
    if (typeof name === "string" && name.startsWith(PREFIX) && nodeData?.deprecated) {
      deprecatedIds.add(name);
    }
  },

  // Runs after every extension's beforeRegisterNodeDef, so the tables are built.
  setup() {
    pruneSlotDefaults();
  },

  // The core extension repopulates these tables when its suggestion-count
  // setting changes, and on graph load; re-assert afterwards.
  afterConfigureGraph() {
    pruneSlotDefaults();
  },
});
