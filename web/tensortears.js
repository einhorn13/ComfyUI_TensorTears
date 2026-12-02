import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { ComfyWidgets } from "../../scripts/widgets.js";

// After a run, a TensorTears node shows what it found and did on its own face.
// Failures are shown the same way: ComfyUI itself only shows the exception type in a thin bar.
// Once a setting or a link changes, the text is marked as belonging to the previous run.

const STATUS = "tensortears_status";
const STALE = "(previous run) ";
const NODES = new Set(["TensorTearsLoader", "TensorTearsInspect", "TensorTearsSave", "TensorTearsVerify"]);

const statusWidget = (node) => node.widgets?.find((x) => x.name === STATUS);

function showStatus(node, text) {
	let w = statusWidget(node);
	if (!w) {
		w = ComfyWidgets["STRING"](node, STATUS, ["STRING", { multiline: true }], app).widget;
		w.serialize = false; // display only: must not shift saved widget values
		w.options = { ...(w.options || {}), serialize: false };
		w.label = "result";
		if (w.inputEl) {
			w.inputEl.readOnly = true;
			w.inputEl.style.fontFamily = "monospace";
			w.inputEl.style.fontSize = "11px";
			w.inputEl.style.whiteSpace = "pre-wrap";
		}
	}
	w.value = text;
	if (w.inputEl) w.inputEl.style.opacity = 0.9;
	const lines = Math.min(Math.max(text.split("\n").length + Math.floor(text.length / 70), 4), 26);
	requestAnimationFrame(() => {
		const size = node.computeSize();
		size[0] = Math.max(node.size[0], 460);
		size[1] = Math.max(size[1], node.size[1], 150 + lines * 14);
		node.setSize?.(size);
		app.graph.setDirtyCanvas(true, true);
	});
}

function markStale(node) {
	const w = statusWidget(node);
	if (!w?.value || String(w.value).startsWith(STALE)) return;
	w.value = STALE + w.value;
	if (w.inputEl) w.inputEl.style.opacity = 0.45;
	app.graph?.setDirtyCanvas(true, true);
}

app.registerExtension({
	name: "TensorTears.UI",
	setup() {
		api.addEventListener("tensortears.status", (event) => {
			const id = event.detail?.node;
			const node = app.graph.getNodeById(Number(id)) ?? app.graph.getNodeById(id);
			if (node && event.detail?.text) showStatus(node, event.detail.text);
		});
	},
	async beforeRegisterNodeDef(nodeType, nodeData) {
		if (!NODES.has(nodeData.name)) return;
		const onExecuted = nodeType.prototype.onExecuted;
		nodeType.prototype.onExecuted = function (message) {
			onExecuted?.apply(this, arguments);
			const text = message?.text;
			if (text) showStatus(this, Array.isArray(text) ? text.join("\n") : String(text));
		};
		const onWidgetChanged = nodeType.prototype.onWidgetChanged;
		nodeType.prototype.onWidgetChanged = function (name) {
			onWidgetChanged?.apply(this, arguments);
			if (name !== STATUS) markStale(this);
		};
		const onConnectionsChange = nodeType.prototype.onConnectionsChange;
		nodeType.prototype.onConnectionsChange = function (side) {
			onConnectionsChange?.apply(this, arguments);
			// inputs only (LiteGraph.INPUT === 1), and not while a saved workflow is being restored
			if (side === 1 && !app.configuringGraph) markStale(this);
		};
	},
});
