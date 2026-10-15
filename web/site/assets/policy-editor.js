const MAX_STATE_BYTES = 64 * 1024;
const MAX_EDITOR_WEIGHTS = 100_000;
const WEIGHTS_PER_PAGE = 16;

const parseJson = (value) => (typeof value === "string" ? JSON.parse(value) : value);
const copyValues = (values) => Float32Array.from(values);
const finiteVector = (values, length, min, max) => ArrayBuffer.isView(values)
  && values.length === length
  && Array.from(values).every((value) => Number.isFinite(value) && value >= min && value <= max);
const sameVector = (a, b) => a?.length === b?.length && a.every((value, index) => value === b[index]);
const safeText = (element, value) => { element.textContent = String(value); return element; };

function float32Text(value) {
  const rounded = Math.fround(value);
  if (!Number.isFinite(rounded)) return String(value);
  for (let precision = 1; precision <= 9; precision += 1) {
    const candidate = Number(rounded.toPrecision(precision));
    if (Math.fround(candidate) === rounded) return String(candidate);
  }
  return String(rounded);
}

function htmlFloat32Bounds(value) {
  const exact = Math.fround(value);
  const display = Number(float32Text(exact));
  return [Math.min(display, exact), Math.max(display, exact)];
}

function encodeBase64Url(text) {
  const bytes = new TextEncoder().encode(text);
  let binary = "";
  for (let start = 0; start < bytes.length; start += 0x8000) {
    binary += String.fromCharCode(...bytes.subarray(start, start + 0x8000));
  }
  return btoa(binary).replaceAll("+", "-").replaceAll("/", "_").replace(/=+$/u, "");
}

function decodeBase64Url(value) {
  if (typeof value !== "string" || !/^pc1\.[A-Za-z0-9_-]*$/u.test(value)) throw new Error("Unsupported policy state format");
  if (value.length > 4 + Math.ceil(MAX_STATE_BYTES * 4 / 3)) throw new Error("Policy state exceeds the 64 KiB limit");
  const body = value.slice(4).replaceAll("-", "+").replaceAll("_", "/");
  const binary = atob(body + "=".repeat((4 - body.length % 4) % 4));
  if (binary.length > MAX_STATE_BYTES) throw new Error("Policy state exceeds the 64 KiB limit");
  const bytes = Uint8Array.from(binary, (character) => character.charCodeAt(0));
  return JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(bytes));
}

function sparse(values, defaults) {
  const pairs = [];
  for (let index = 0; index < values.length; index += 1) {
    if (values[index] !== defaults[index]) pairs.push([index, values[index]]);
  }
  return pairs;
}

function restoreSparse(pairs, defaults, min, max) {
  if (!Array.isArray(pairs) || pairs.length > defaults.length) throw new Error("Invalid sparse policy values");
  const candidate = copyValues(defaults);
  const seen = new Set();
  for (const pair of pairs) {
    if (!Array.isArray(pair) || pair.length !== 2) throw new Error("Invalid sparse policy entry");
    const [index, value] = pair;
    const rounded = Math.fround(value);
    if (!Number.isSafeInteger(index) || index < 0 || index >= candidate.length || seen.has(index)
        || !Number.isFinite(value) || !Number.isFinite(rounded) || rounded < min || rounded > max) throw new Error("Invalid sparse policy entry");
    seen.add(index);
    candidate[index] = rounded;
  }
  return candidate;
}

function make(tag, className, parent, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  parent.append(node);
  return node;
}

/** Per-view policy controls and bounded version-1 policy state codec. */
export class PolicyEditor {
  constructor(hostElement, { onApply = () => {}, onEditNetwork = () => {}, onNotice = () => {} } = {}) {
    if (!(hostElement instanceof Element)) throw new TypeError("PolicyEditor requires a host element");
    this.host = hostElement;
    this.onApply = onApply;
    this.onEditNetwork = onEditNetwork;
    this.onNotice = onNotice;
    this.cache = new Map();
    this.queued = new Map();
    this.epoch = 0;
    this.draftRevision = 0;
    this.swarm = null;
    this.env = null;
    this.policy = null;
    this.meta = null;
    this.defaults = null;
    this.applied = null;
    this.draft = null;
    this.page = 0;
    this.layerIndex = 0;
    this.neuronIndex = 0;
    this.buildShell();
  }

  buildShell() {
    this.host.replaceChildren();
    this.root = make("div", "policy-editor", this.host);
    this.summary = make("p", "policy-editor__summary", this.root);
    this.notice = make("p", "policy-editor__notice", this.root);
    this.notice.setAttribute("role", "status");
    this.notice.setAttribute("aria-live", "polite");
    this.fields = make("div", "policy-editor__fields", this.root);
    this.networkButton = make("button", "btn small ghost policy-editor__network", this.root, "Edit network");
    this.networkButton.type = "button";
    this.networkButton.addEventListener("click", () => this.onEditNetwork());
    this.actions = make("div", "btn-row policy-editor__actions", this.root);
    this.applyButton = make("button", "btn small primary", this.actions, "Apply changes");
    this.applyButton.classList.add("policy-editor__apply");
    this.applyButton.type = "button";
    this.applyButton.addEventListener("click", () => this.applyDraft());
    this.restoreButton = make("button", "btn small ghost", this.actions, "Restore defaults");
    this.restoreButton.classList.add("policy-editor__restore");
    this.restoreButton.type = "button";
    this.restoreButton.addEventListener("click", () => this.restoreDefaults());
    this.exportButton = make("button", "btn small ghost", this.actions, "Export JSON");
    this.exportButton.classList.add("policy-editor__export");
    this.exportButton.type = "button";
    this.exportButton.addEventListener("click", () => this.exportJson());
    this.importButton = make("button", "btn small ghost", this.actions, "Import JSON");
    this.importButton.classList.add("policy-editor__import");
    this.importButton.type = "button";
    this.importButton.addEventListener("click", () => this.fileInput.click());
    this.fileInput = make("input", "policy-editor__file", this.root);
    this.fileInput.type = "file";
    this.fileInput.accept = "application/json,.json";
    this.fileInput.hidden = true;
    this.fileInput.addEventListener("change", () => this.importFile(this.fileInput.files?.[0]));
  }

  setNotice(message) {
    this.notice.textContent = message || "";
    if (message) this.onNotice(message);
  }

  setPolicy(policy) {
    if (!["rl", "heuristic", "editable", "random", "manual", null].includes(policy)) throw new TypeError(`Unknown policy ${policy}`);
    if (this.policy !== policy) this.draftRevision += 1;
    this.policy = policy;
    this.render();
  }

  bind(swarm, env, policy) {
    this.epoch += 1;
    this.draftRevision += 1;
    this.swarm = null;
    this.env = env || null;
    this.policy = policy || null;
    this.meta = null;
    this.defaults = null;
    this.applied = null;
    this.draft = null;
    this.host.toggleAttribute("data-policy-editor-disabled", !swarm || !env);
    if (!swarm || !env) {
      this.swarm = null;
      this.lastSwarm = null;
      this.render();
      return;
    }
    if (!["rl", "heuristic", "editable", "random", "manual"].includes(policy)) throw new TypeError(`Unknown policy ${policy}`);
    const freshSwarm = swarm !== this.lastSwarm;
    this.lastSwarm = swarm;
    this.swarm = swarm;
    const priorCache = this.cache.get(env);
    try {
      if (freshSwarm) {
        swarm.resetHeuristic();
        swarm.resetEditablePolicy();
      }
      this.meta = {
        heuristic: parseJson(swarm.heuristicInfo()),
        network: parseJson(swarm.editablePolicyInfo()),
      };
      this.normalizeHeuristicMetadata();
      this.validateMetadata(env);
      this.defaults = {
        heuristic: copyValues(swarm.heuristicValues()),
        weights: copyValues(swarm.editableWeights()),
      };
      this.validateVectors(this.defaults);
      this.applied = { heuristic: copyValues(this.defaults.heuristic), weights: copyValues(this.defaults.weights) };
      this.draft = { heuristic: copyValues(this.applied.heuristic), weights: copyValues(this.applied.weights) };
      const queued = this.queued.get(env);
      const saved = queued?.reset ? null : (queued || (freshSwarm ? this.cache.get(env) : null));
      if (queued?.heuristicPairs || queued?.weightPairs) {
        this.swarm = swarm;
        this.applyQueuedState(queued);
      } else if (saved) {
        this.validateSnapshot(saved, env);
        // All fields validate before either setter can change the swarm.
        if (saved.heuristic) swarm.setHeuristicValues(saved.heuristic);
        if (saved.weights) swarm.setEditableWeights(saved.weights);
      }
      this.queued.delete(env);
      this.applied = {
        heuristic: copyValues(swarm.heuristicValues()),
        weights: copyValues(swarm.editableWeights()),
      };
      this.draft = { heuristic: copyValues(this.applied.heuristic), weights: copyValues(this.applied.weights) };
      this.saveCache();
      this.setNotice("");
    } catch (error) {
      if (this.meta && priorCache && priorCache.model === this.meta.network.model) {
        try {
          this.validateSnapshot(priorCache, env);
          swarm.setHeuristicValues(priorCache.heuristic);
          swarm.setEditableWeights(priorCache.weights);
          this.applied = { heuristic: copyValues(priorCache.heuristic), weights: copyValues(priorCache.weights) };
          this.draft = { heuristic: copyValues(this.applied.heuristic), weights: copyValues(this.applied.weights) };
        } catch { /* Keep the bridge's defaults when cached state no longer validates. */ }
      }
      this.queued.delete(env);
      this.swarm = this.meta && this.defaults ? swarm : null;
      this.setNotice(`Policy editor could not bind: ${error.message}`);
    }
    this.render();
  }

  validateMetadata(env) {
    const h = this.meta.heuristic;
    const n = this.meta.network;
    if (!h || h.version !== 1 || h.env !== env || !Array.isArray(h.parameters)) throw new Error("Unsupported heuristic metadata");
    for (const item of h.parameters) {
      if (typeof item.name !== "string" || typeof item.label !== "string" || typeof item.description !== "string"
          || ![item.default, item.min, item.max, item.step].every(Number.isFinite)
          || item.min > item.default || item.default > item.max || item.step <= 0) throw new Error("Invalid heuristic parameter metadata");
    }
    if (!n || n.version !== 1 || n.env !== env || typeof n.model !== "string" || !n.model
        || !Number.isSafeInteger(n.parameter_count) || n.parameter_count < 0 || n.parameter_count > MAX_EDITOR_WEIGHTS
        || !Number.isFinite(n.min) || !Number.isFinite(n.max) || n.min > n.max || !Array.isArray(n.layers)) throw new Error("Unsupported editable model metadata");
    let end = 0;
    for (const layer of n.layers) {
      if (!Number.isSafeInteger(layer.input) || !Number.isSafeInteger(layer.output) || layer.input < 1 || layer.output < 1
          || !Number.isSafeInteger(layer.weight_offset) || !Number.isSafeInteger(layer.bias_offset)
          || layer.weight_offset !== end || layer.bias_offset !== layer.weight_offset + layer.input * layer.output) throw new Error("Invalid editable layer layout");
      end = layer.bias_offset + layer.output;
    }
    if (end !== n.parameter_count) throw new Error("Editable model layout does not match its parameter count");
  }

  normalizeHeuristicMetadata() {
    const parameters = this.meta?.heuristic?.parameters;
    if (!Array.isArray(parameters)) return;
    for (const parameter of parameters) {
      for (const key of ["default", "min", "max", "step"]) {
        if (typeof parameter[key] !== "number" || !Number.isFinite(parameter[key])) throw new Error("Invalid heuristic parameter metadata");
        parameter[key] = Math.fround(parameter[key]);
        if (!Number.isFinite(parameter[key])) throw new Error("Heuristic parameter metadata exceeds Float32 bounds");
      }
    }
  }

  validateVectors(snapshot) {
    const hi = this.meta.heuristic.parameters;
    if (!finiteVector(snapshot.heuristic, hi.length, Math.min(0, ...hi.map((item) => item.min)), Math.max(0, ...hi.map((item) => item.max)))) throw new Error("Invalid heuristic values from bridge");
    if (!finiteVector(snapshot.weights, this.meta.network.parameter_count, this.meta.network.min, this.meta.network.max)) throw new Error("Invalid network weights from bridge");
    for (let index = 0; index < hi.length; index += 1) {
      if (snapshot.heuristic[index] < hi[index].min || snapshot.heuristic[index] > hi[index].max) throw new Error(`Invalid value for ${hi[index].label}`);
    }
  }

  validateSnapshot(snapshot, env) {
    if (!snapshot || snapshot.env !== env) throw new Error("Policy state environment does not match");
    if (snapshot.heuristic) {
      if (!finiteVector(snapshot.heuristic, this.meta.heuristic.parameters.length,
        Math.min(...this.meta.heuristic.parameters.map((item) => item.min)), Math.max(...this.meta.heuristic.parameters.map((item) => item.max)))) throw new Error("Invalid heuristic vector");
      this.meta.heuristic.parameters.forEach((item, index) => {
        const value = snapshot.heuristic[index];
        if (value < item.min || value > item.max || (Number.isInteger(item.step) && !Number.isInteger(value))) throw new Error(`Value outside bounds for ${item.label}`);
      });
    }
    if (snapshot.weights && (snapshot.model !== this.meta.network.model
      || !finiteVector(snapshot.weights, this.meta.network.parameter_count, this.meta.network.min, this.meta.network.max))) throw new Error("Invalid or incompatible network vector");
    return true;
  }

  saveCache() {
    if (!this.env || !this.applied || !this.defaults) return;
    this.cache.set(this.env, {
      env: this.env,
      model: this.meta.network.model,
      heuristic: copyValues(this.applied.heuristic),
      weights: copyValues(this.applied.weights),
    });
  }

  state() {
    if (!this.env || !this.defaults || !this.applied) return null;
    const snapshot = this.cache.get(this.env) || { env: this.env, model: this.meta.network.model, ...this.applied };
    const payload = { v: 1, env: this.env, model: snapshot.model };
    const h = sparse(snapshot.heuristic, this.defaults.heuristic);
    const w = sparse(snapshot.weights, this.defaults.weights);
    if (h.length) payload.h = h;
    if (w.length) payload.n = { model: snapshot.model, w };
    if (!payload.h && !payload.n) return null;
    const json = JSON.stringify(payload);
    if (new TextEncoder().encode(json).length > MAX_STATE_BYTES) throw new Error("Policy state exceeds the 64 KiB limit");
    return `pc1.${encodeBase64Url(json)}`;
  }

  loadState(encoded, env) {
    this.epoch += 1;
    this.draftRevision += 1;
    const epoch = this.epoch;
    try {
      if (typeof env !== "string" || !env) throw new Error("Policy state needs an environment");
      if (encoded === undefined || encoded === null || encoded === "") {
        this.cache.delete(env);
        this.queued.set(env, { env, reset: true });
        this.setNotice("");
        return true;
      }
      const payload = decodeBase64Url(encoded);
      if (payload.v !== 1 || payload.env !== env || typeof payload.model !== "string"
          || (payload.h === undefined && payload.n === undefined)
          || (payload.h !== undefined && !Array.isArray(payload.h))
          || (payload.n !== undefined && (!payload.n || typeof payload.n.model !== "string" || !Array.isArray(payload.n.w)))) throw new Error("Policy state version or environment mismatch");
      const queued = { env, heuristicPairs: payload.h, model: payload.model, weightModel: payload.n?.model || null, weightPairs: payload.n?.w };
      if (this.env === env && this.swarm && this.meta && epoch === this.epoch) {
        this.applyQueuedState(queued);
      } else {
        this.queued.set(env, queued);
      }
      this.setNotice("");
      return true;
    } catch (error) {
      this.setNotice(`Policy state rejected: ${error.message}`);
      return false;
    }
  }

  applyQueuedState(queued) {
    if (queued.model !== this.meta.network.model) throw new Error("Policy state model identity mismatch");
    const candidate = {
      env: queued.env,
      model: this.meta.network.model,
      heuristic: copyValues(this.defaults.heuristic),
      weights: copyValues(this.defaults.weights),
    };
    if (queued.heuristicPairs) candidate.heuristic = restoreSparse(queued.heuristicPairs, this.defaults.heuristic,
      Math.min(...this.meta.heuristic.parameters.map((item) => item.min)), Math.max(...this.meta.heuristic.parameters.map((item) => item.max)));
    if (queued.weightPairs) {
      if (queued.model !== this.meta.network.model || queued.weightModel !== queued.model) throw new Error("Policy state model identity mismatch");
      candidate.weights = restoreSparse(queued.weightPairs, this.defaults.weights, this.meta.network.min, this.meta.network.max);
    }
    this.validateSnapshot(candidate, this.env);
    this.swarm.setHeuristicValues(candidate.heuristic);
    this.swarm.setEditableWeights(candidate.weights);
    this.applied = { heuristic: copyValues(this.swarm.heuristicValues()), weights: copyValues(this.swarm.editableWeights()) };
    this.draft = { heuristic: copyValues(this.applied.heuristic), weights: copyValues(this.applied.weights) };
    this.cache.set(this.env, { ...candidate, heuristic: copyValues(this.applied.heuristic), weights: copyValues(this.applied.weights) });
    this.queued.delete(this.env);
  }

  valuesForPolicy() { return this.policy === "heuristic" ? "heuristic" : "weights"; }

  render() {
    const active = Boolean(this.swarm && this.env && this.defaults && this.draft);
    this.host.toggleAttribute("data-policy-editor-disabled", !active);
    this.root.hidden = !active || !["heuristic", "rl", "editable"].includes(this.policy);
    this.fields.replaceChildren();
    this.networkButton.hidden = this.policy !== "rl";
    this.actions.hidden = this.policy === "rl";
    if (!active || this.root.hidden) return;
    if (this.policy === "rl") {
      safeText(this.summary, "The shipped RL policy stays fixed. Edit a private network copy to explore weight changes.");
      return;
    }
    if (this.policy === "heuristic") this.renderHeuristic();
    else if (this.policy === "editable") this.renderNetwork();
    else return;
    this.renderApplyState();
  }

  renderHeuristic() {
    this.summary.textContent = "Heuristic settings · hand-written baseline";
    this.meta.heuristic.parameters.forEach((param, index) => {
      const field = make("label", "policy-editor__field", this.fields);
      field.dataset.policyParameter = param.name;
      make("span", "policy-editor__label", field, param.label);
      make("span", "policy-editor__description", field, param.description);
      const input = make("input", "policy-editor__number", field);
      input.type = "number";
      input.value = float32Text(this.draft.heuristic[index]);
      const [htmlMin] = htmlFloat32Bounds(param.min);
      const [, htmlMax] = htmlFloat32Bounds(param.max);
      input.min = String(htmlMin); input.max = String(htmlMax);
      input.step = "any";
      input.dataset.increment = String(param.step);
      input.setAttribute("aria-label", param.label);
      input.title = `Use the up and down arrows to change by ${float32Text(param.step)}; exact values are allowed.`;
      input.addEventListener("keydown", (event) => {
        if (event.key !== "ArrowUp" && event.key !== "ArrowDown") return;
        const current = input.valueAsNumber;
        const base = Number.isFinite(current) ? current : param.default;
        const direction = event.key === "ArrowUp" ? 1 : -1;
        const precision = 10 ** (float32Text(param.step).split(".")[1]?.length || 0);
        const stepped = Math.round((base + direction * param.step) * precision) / precision;
        input.value = float32Text(Math.min(param.max, Math.max(param.min, stepped)));
        input.dispatchEvent(new Event("input", { bubbles: true }));
        event.preventDefault();
      });
      input.addEventListener("input", () => {
        const value = input.valueAsNumber;
        this.draftRevision += 1;
        const rounded = Math.fround(value);
        const valid = Number.isFinite(value) && Number.isFinite(rounded) && rounded >= param.min && rounded <= param.max
          && (!Number.isInteger(param.step) || Number.isInteger(rounded));
        input.setCustomValidity(valid ? "" : `Enter a ${Number.isInteger(param.step) ? "whole number" : "number"} from ${float32Text(param.min)} to ${float32Text(param.max)}`);
        if (!valid || !input.validity.valid) { this.renderApplyState(); return; }
        this.draft.heuristic[index] = rounded;
        this.renderApplyState();
      });
    });
  }

  renderNetwork() {
    const info = this.meta.network;
    const edited = !sameVector(this.applied.weights, this.defaults.weights);
    this.summary.textContent = `${info.source === "trained" ? "Trained network copy" : "Untrained network"}${edited ? " · edited" : ""} · ${info.parameter_count.toLocaleString()} values`;
    const selectors = make("div", "policy-editor__selectors", this.fields);
    const layerLabel = make("label", "policy-editor__selector", selectors, "Layer");
    const layerSelect = make("select", "policy-editor__layer", layerLabel);
    layerSelect.setAttribute("aria-label", "Network layer");
    info.layers.forEach((layer, index) => {
      const option = make("option", "", layerSelect, `${layer.label} · ${layer.input} → ${layer.output} · ${layer.activation}`);
      option.value = String(index);
    });
    this.layerIndex = Math.min(this.layerIndex, Math.max(0, info.layers.length - 1));
    layerSelect.value = String(this.layerIndex);
    layerSelect.addEventListener("change", () => {
      if (!this.allowNetworkNavigation()) { layerSelect.value = String(this.layerIndex); return; }
      this.layerIndex = Number(layerSelect.value);
      this.page = 0;
      this.render();
    });
    const layer = info.layers[this.layerIndex];
    if (!layer) return;
    const neuronLabel = make("label", "policy-editor__selector", selectors, "Output neuron");
    const neuronSelect = make("select", "policy-editor__neuron", neuronLabel);
    neuronSelect.setAttribute("aria-label", "Output neuron");
    for (let index = 0; index < layer.output; index += 1) make("option", "", neuronSelect, `Neuron ${index + 1}`).value = String(index);
    this.neuronIndex = Math.min(this.neuronIndex, layer.output - 1);
    neuronSelect.value = String(this.neuronIndex);
    neuronSelect.addEventListener("change", () => {
      if (!this.allowNetworkNavigation()) { neuronSelect.value = String(this.neuronIndex); return; }
      this.neuronIndex = Number(neuronSelect.value);
      this.page = 0;
      this.render();
    });
    const start = this.page * WEIGHTS_PER_PAGE;
    const end = Math.min(layer.input, start + WEIGHTS_PER_PAGE);
    const pager = make("div", "policy-editor__pager", this.fields);
    const pageText = make("span", "policy-editor__page", pager, `Incoming weights ${start + 1}–${end} of ${layer.input}`);
    pageText.setAttribute("aria-live", "polite");
    const prev = make("button", "btn small ghost", pager, "Previous"); prev.type = "button"; prev.disabled = start === 0;
    prev.addEventListener("click", () => {
      if (!this.allowNetworkNavigation()) return;
      this.page -= 1;
      this.render();
    });
    const next = make("button", "btn small ghost", pager, "Next"); next.type = "button"; next.disabled = end >= layer.input;
    next.addEventListener("click", () => {
      if (!this.allowNetworkNavigation()) return;
      this.page += 1;
      this.render();
    });
    const list = make("div", "policy-editor__weights", this.fields);
    for (let inputIndex = start; inputIndex < end; inputIndex += 1) {
      const index = layer.weight_offset + inputIndex * layer.output + this.neuronIndex;
      this.weightInput(list, `Input ${inputIndex + 1} → neuron ${this.neuronIndex + 1}`, index, info.min, info.max);
    }
    this.weightInput(this.fields, `Neuron ${this.neuronIndex + 1} bias`, layer.bias_offset + this.neuronIndex, info.min, info.max);
  }

  weightInput(parent, label, index, min, max) {
    const field = make("label", "policy-editor__weight", parent);
    make("span", "policy-editor__label", field, label);
    const input = make("input", "policy-editor__number", field);
    const [htmlMin] = htmlFloat32Bounds(min);
    const [, htmlMax] = htmlFloat32Bounds(max);
    input.type = "number"; input.step = "any"; input.min = String(htmlMin); input.max = String(htmlMax);
    input.value = float32Text(this.draft.weights[index]); input.setAttribute("aria-label", label);
    input.addEventListener("input", () => {
      const value = input.valueAsNumber;
      this.draftRevision += 1;
      const rounded = Math.fround(value);
      const valid = Number.isFinite(value) && Number.isFinite(rounded) && rounded >= min && rounded <= max;
      input.setCustomValidity(valid ? "" : `Enter a finite value from ${float32Text(min)} to ${float32Text(max)}`);
      if (!valid || !input.validity.valid) { this.renderApplyState(); return; }
      this.draft.weights[index] = rounded;
      this.renderApplyState();
    });
  }

  renderApplyState() {
    const key = this.valuesForPolicy();
    const valid = this.visibleInputsValid();
    this.applyButton.disabled = !valid || sameVector(this.draft[key], this.applied[key]);
    this.restoreButton.disabled = valid && sameVector(this.draft[key], this.defaults[key]);
    this.exportButton.disabled = !valid;
  }

  allowNetworkNavigation() {
    if (this.visibleInputsValid(true)) return true;
    this.setNotice("Correct the invalid weight value before changing the network selection.");
    return false;
  }

  visibleInputsValid(report = false) {
    for (const input of this.fields.querySelectorAll(".policy-editor__number")) {
      if (input.validity.valid) continue;
      if (report) input.reportValidity();
      return false;
    }
    return true;
  }

  applyDraft() {
    if (!this.swarm || !this.draft) return;
    this.draftRevision += 1;
    const key = this.valuesForPolicy();
    try {
      if (!this.visibleInputsValid(true)) {
        this.setNotice("Correct the invalid value before applying changes.");
        this.renderApplyState();
        return;
      }
      this.validateSnapshot({ env: this.env, model: this.meta.network.model, ...this.draft }, this.env);
      if (key === "heuristic") this.swarm.setHeuristicValues(this.draft.heuristic);
      else this.swarm.setEditableWeights(this.draft.weights);
      this.applied[key] = copyValues(this.draft[key]);
      this.saveCache();
      this.setNotice("Policy changes applied.");
      try { this.onApply(); } catch (error) { this.setNotice(`Policy applied; view update failed: ${error.message}`); }
      this.render();
    } catch (error) {
      this.setNotice(`Policy changes rejected: ${error.message}`);
    }
  }

  restoreDefaults() {
    const key = this.valuesForPolicy();
    this.draft[key] = copyValues(this.defaults[key]);
    this.render();
    this.applyDraft();
  }

  exportJson() {
    if (!this.env || !this.meta || !this.draft) return;
    if (!this.visibleInputsValid(true)) {
      this.setNotice("Correct the invalid value before exporting.");
      this.renderApplyState();
      return;
    }
    try {
      this.validateSnapshot({ env: this.env, model: this.meta.network.model, ...this.draft }, this.env);
    } catch (error) {
      this.setNotice(`Export rejected: ${error.message}`);
      return;
    }
    const payload = {
      version: 1,
      env: this.env,
      heuristic: Array.from(this.draft.heuristic),
      network: { model: this.meta.network.model, weights: Array.from(this.draft.weights) },
    };
    const encoder = new TextEncoder();
    let json = JSON.stringify(payload, null, 2);
    if (encoder.encode(json).length > MAX_STATE_BYTES) json = JSON.stringify(payload);
    if (encoder.encode(json).length > MAX_STATE_BYTES) {
      this.setNotice("Export exceeds the 64 KiB JSON limit.");
      return;
    }
    const url = URL.createObjectURL(new Blob([json], { type: "application/json" }));
    const anchor = document.createElement("a"); anchor.href = url; anchor.download = `policy-${this.env}.json`; anchor.click();
    URL.revokeObjectURL(url);
    this.setNotice("Policy JSON exported.");
  }

  hasPendingChanges() {
    if (!this.draft || !this.applied || !this.policy) return false;
    const key = this.valuesForPolicy();
    return !sameVector(this.draft[key], this.applied[key]);
  }

  async importFile(file) {
    const epoch = ++this.epoch;
    const draftRevision = this.draftRevision;
    this.fileInput.value = "";
    if (!file) return;
    try {
      if (file.size > MAX_STATE_BYTES) throw new Error("JSON file exceeds the 64 KiB limit");
      const payload = JSON.parse(await file.text());
      if (epoch !== this.epoch || draftRevision !== this.draftRevision) return;
      this.validateImport(payload);
      this.draftRevision += 1;
      this.draft = { heuristic: copyValues(payload.heuristic), weights: copyValues(payload.network.weights) };
      this.setNotice("Import validated. Apply changes to update the active policy.");
      this.render();
    } catch (error) {
      if (epoch !== this.epoch || draftRevision !== this.draftRevision) return;
      this.setNotice(`Import rejected: ${error.message}`);
    }
  }

  validateImport(payload) {
    if (!this.meta || !this.env || !payload || payload.version !== 1 || payload.env !== this.env
        || !payload.network || payload.network.model !== this.meta.network.model) throw new Error("Version, environment, or model identity mismatch");
    if (!Array.isArray(payload.heuristic) || !Array.isArray(payload.network.weights)
        || [...payload.heuristic, ...payload.network.weights].some((value) => typeof value !== "number" || !Number.isFinite(value))) throw new Error("JSON parameters must be finite numbers");
    const heuristic = Float32Array.from(payload.heuristic);
    const weights = Float32Array.from(payload.network.weights);
    if (!finiteVector(heuristic, this.meta.heuristic.parameters.length, -Number.MAX_VALUE, Number.MAX_VALUE)) throw new Error("Invalid heuristic vector");
    this.meta.heuristic.parameters.forEach((param, index) => {
      if (heuristic[index] < param.min || heuristic[index] > param.max
          || (Number.isInteger(param.step) && !Number.isInteger(heuristic[index]))) throw new Error(`Value outside bounds for ${param.label}`);
    });
    if (!finiteVector(weights, this.meta.network.parameter_count, this.meta.network.min, this.meta.network.max)) throw new Error("Invalid network vector");
    return true;
  }
}
