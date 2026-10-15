/**
 * Small, framework-free visual editor for editable dense-network parameters.
 * The host owns inference, persistence, and policy validation. Layer weights
 * use the bridge's input-major layout: weight_offset + input * output + neuron.
 */
const PAGE_SIZE = 16;
const SVG = "http://www.w3.org/2000/svg";
const clamp = (value, min, max) => Math.min(max, Math.max(min, value));
const copy = (values) => Float32Array.from(values);
const f32 = (value) => Math.fround(value);
const numberText = (value) => {
  const rounded = f32(value);
  for (let precision = 1; precision <= 9; precision += 1) {
    const text = String(Number(rounded.toPrecision(precision)));
    if (f32(Number(text)) === rounded) return text;
  }
  return String(rounded);
};

function element(tag, className, parent, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  if (parent) parent.append(node);
  return node;
}

function normalizedInfo(info) {
  if (!info || typeof info.model !== "string" || !Array.isArray(info.layers) || info.layers.length < 1
      || !Number.isFinite(info.min) || !Number.isFinite(info.max) || info.min > info.max
      || !Number.isSafeInteger(info.parameter_count) || info.parameter_count < 0) {
    throw new TypeError("Invalid editable network metadata");
  }
  let offset = 0;
  const layers = info.layers.map((layer) => {
    const weightCount = layer.input * layer.output;
    if (!Number.isSafeInteger(layer.input) || layer.input < 1
        || !Number.isSafeInteger(layer.output) || layer.output < 1
        || !Number.isSafeInteger(weightCount)
        || !Number.isSafeInteger(layer.weight_offset) || layer.weight_offset !== offset
        || !Number.isSafeInteger(layer.bias_offset) || layer.bias_offset !== offset + weightCount) {
      throw new TypeError("Invalid editable network layer layout");
    }
    offset = layer.bias_offset + layer.output;
    return { ...layer };
  });
  if (offset !== info.parameter_count) throw new TypeError("Editable network parameter count does not match its layers");
  return { ...info, layers };
}

/**
 * Reusable bounded graph and selected-neuron parameter inspector.
 *
 * `bind(info, values, { contextKey })` starts or refreshes a model view;
 * changing its context key cancels a captured drag without writing to either
 * model. `updateValues(values, { resetInputs })` refreshes without replacing
 * active controls; resetInputs clears drafts on restore/import/load.
 * `onChange(index, f32Value)` returns false to reject a write;
 * `onInput` also runs for invalid number edits and gesture starts. Call
 * `validInputs(report)` before navigation or submission, then `destroy()`.
 */
export class NetworkGraphEditor {
  constructor(host, { onChange = () => true, onInput = () => {}, onValidityChange = () => {} } = {}) {
    if (!(host instanceof Element)) throw new TypeError("NetworkGraphEditor requires a host element");
    this.host = host;
    this.onChange = onChange;
    this.onInput = onInput;
    this.onValidityChange = onValidityChange;
    this.info = null;
    this.values = new Float32Array();
    this.contextKey = undefined;
    this.layerIndex = 0;
    this.neuronIndex = 0;
    this.page = 0;
    this.fields = [];
    this.gesture = null;
    this.frame = 0;
    this.pending = null;
    this.handleEscape = (event) => {
      if (event.key === "Escape" && this.gesture) {
        this.cancelGesture(true);
        event.preventDefault();
      }
    };
    document.addEventListener("keydown", this.handleEscape, true);
    this.build();
  }

  build() {
    this.root = element("section", "network-graph", this.host);
    this.root.setAttribute("aria-label", "Visual neural network editor");
    this.overview = element("div", "network-graph__overview", this.root);
    this.overview.setAttribute("role", "group");
    this.overview.setAttribute("aria-label", "Network layers");
    this.selectors = element("div", "policy-editor__selectors network-graph__selectors", this.root);
    const layerField = element("label", "policy-editor__selector", this.selectors, "Layer");
    this.layerSelect = element("select", "policy-editor__layer", layerField);
    this.layerSelect.setAttribute("aria-label", "Network layer");
    this.layerSelect.addEventListener("change", () => this.navigate(() => {
      this.layerIndex = Number(this.layerSelect.value);
      this.neuronIndex = 0;
      this.page = 0;
      this.renderInspector();
    }));
    const neuronField = element("label", "policy-editor__selector", this.selectors, "Output neuron");
    this.neuronSelect = element("select", "policy-editor__neuron", neuronField);
    this.neuronSelect.setAttribute("aria-label", "Output neuron");
    this.neuronSelect.addEventListener("change", () => this.navigate(() => {
      this.neuronIndex = Number(this.neuronSelect.value);
      this.page = 0;
      this.renderInspector();
    }));
    this.pager = element("div", "policy-editor__pager", this.root);
    this.pageText = element("span", "policy-editor__page", this.pager);
    this.pageText.setAttribute("aria-live", "polite");
    this.previous = element("button", "btn small ghost", this.pager, "Previous");
    this.previous.type = "button";
    this.previous.addEventListener("click", () => this.navigate(() => { this.page -= 1; this.renderInspector(); }));
    this.next = element("button", "btn small ghost", this.pager, "Next");
    this.next.type = "button";
    this.next.addEventListener("click", () => this.navigate(() => { this.page += 1; this.renderInspector(); }));
    this.instructions = element("p", "network-graph__instructions", this.root,
      "Drag a connection up or down to change its value. Thicker lines show larger magnitudes; signed labels and line patterns show direction, with negative edges dashed. Focus an edge and use arrow keys, or enter an exact value below.");
    this.instructions.setAttribute("role", "note");
    this.graph = document.createElementNS(SVG, "svg");
    this.graph.classList.add("network-graph__diagram");
    this.graph.setAttribute("role", "group");
    this.graph.setAttribute("aria-label", "Selected neuron's incoming connections");
    this.root.append(this.graph);
    this.weights = element("div", "policy-editor__weights network-graph__weights", this.root);
    this.bias = element("div", "network-graph__bias", this.root);
    this.root.hidden = true;
  }

  bind(info, values, { contextKey } = {}) {
    const nextInfo = normalizedInfo(info);
    const nextValues = this.copyValues(nextInfo, values);
    const sameContext = Boolean(this.info && this.contextKey === contextKey && this.info.model === nextInfo.model);
    const layoutChanged = !this.info || this.info.model !== nextInfo.model
      || this.info.min !== nextInfo.min || this.info.max !== nextInfo.max
      || this.info.layers.length !== nextInfo.layers.length
      || this.info.layers.some((layer, index) => {
        const next = nextInfo.layers[index];
        return !next || layer.input !== next.input || layer.output !== next.output
          || layer.weight_offset !== next.weight_offset || layer.bias_offset !== next.bias_offset
          || layer.label !== next.label || layer.activation !== next.activation;
      });
    if (!sameContext || layoutChanged) this.cancelGesture(false);
    this.contextKey = contextKey;
    this.info = nextInfo;
    this.values = nextValues;
    this.layerIndex = clamp(this.layerIndex, 0, Math.max(0, nextInfo.layers.length - 1));
    this.neuronIndex = clamp(this.neuronIndex, 0, Math.max(0, nextInfo.layers[this.layerIndex]?.output - 1));
    if (!sameContext) this.page = 0;
    this.root.hidden = false;
    if (layoutChanged) {
      this.buildOverview();
      this.renderInspector();
    } else if (sameContext) {
      this.refreshVisuals();
      for (const field of this.fields) this.syncField(field);
    } else {
      this.refreshVisuals();
      this.renderInspector();
    }
    this.reportValidityState();
    return this;
  }

  copyValues(info, values) {
    if (!values || values.length !== info.parameter_count) throw new TypeError("Network values do not match parameter_count");
    const result = copy(values);
    for (const value of result) {
      if (!Number.isFinite(value) || value < info.min || value > info.max) throw new TypeError("Network values are outside the declared bounds");
    }
    return result;
  }

  updateValues(values, { resetInputs = false } = {}) {
    if (!this.info) return false;
    this.values = this.copyValues(this.info, values);
    this.refreshVisuals();
    for (const field of this.fields) {
      if (resetInputs) {
        field.pending = undefined;
        field.valid = true;
        field.input.setCustomValidity("");
        field.input.value = numberText(this.values[field.index]);
      }
      this.syncField(field);
    }
    this.reportValidityState();
    return true;
  }

  buildOverview() {
    this.overview.replaceChildren();
    this.layerSelect.replaceChildren();
    this.info.layers.forEach((layer, index) => {
      const button = element("button", "network-graph__layer", this.overview);
      button.type = "button";
      button.dataset.layerIndex = String(index);
      button.setAttribute("aria-label", `${layer.label}, ${layer.input} inputs, ${layer.output} neurons, ${layer.activation}`);
      const heading = element("span", "network-graph__layer-title", button, layer.label || `Layer ${index + 1}`);
      heading.setAttribute("aria-hidden", "true");
      element("span", "network-graph__layer-detail", button, `${layer.input} → ${layer.output} · ${layer.activation}`);
      const meter = element("span", "network-graph__meter", button);
      meter.setAttribute("aria-hidden", "true");
      const mini = document.createElementNS(SVG, "svg");
      mini.classList.add("network-graph__mini");
      mini.setAttribute("viewBox", "0 0 100 34");
      mini.setAttribute("aria-hidden", "true");
      for (const y1 of [5, 17, 29]) for (const y2 of [5, 17, 29]) {
        const edge = document.createElementNS(SVG, "path");
        edge.setAttribute("d", `M 17 ${y1} C 42 ${y1}, 58 ${y2}, 83 ${y2}`);
        edge.classList.add("network-graph__mini-edge");
        mini.append(edge);
      }
      for (const x of [17, 83]) for (const y of [5, 17, 29]) {
        const node = document.createElementNS(SVG, "circle");
        node.setAttribute("cx", String(x)); node.setAttribute("cy", String(y)); node.setAttribute("r", "3");
        node.classList.add("network-graph__mini-node");
        mini.append(node);
      }
      button.insertBefore(mini, meter);
      button.addEventListener("click", () => this.navigate(() => {
        this.layerIndex = index;
        this.neuronIndex = 0;
        this.page = 0;
        this.renderInspector();
      }));
      element("option", "", this.layerSelect, `${layer.label || `Layer ${index + 1}`} · ${layer.input} → ${layer.output} · ${layer.activation}`).value = String(index);
    });
    this.layerSelect.value = String(this.layerIndex);
    this.refreshVisuals();
  }

  refreshVisuals() {
    if (!this.info) return;
    for (const button of this.overview.children) {
      const index = Number(button.dataset.layerIndex);
      button.classList.toggle("is-selected", index === this.layerIndex);
      button.setAttribute("aria-pressed", index === this.layerIndex ? "true" : "false");
      const meter = button.querySelector(".network-graph__meter");
      const layer = this.info.layers[index];
      let magnitude = 0;
      const count = Math.min(layer.input * layer.output, 512);
      for (let i = 0; i < count; i += 1) magnitude += Math.abs(this.values[layer.weight_offset + i]);
      meter.style.setProperty("--network-strength", `${(count ? clamp(magnitude / count / Math.max(Math.abs(this.info.min), Math.abs(this.info.max), 1e-9), 0, 1) : 0) * 100}%`);
    }
    this.layerSelect.value = String(this.layerIndex);
  }

  renderInspector() {
    if (!this.info) return;
    const layer = this.info.layers[this.layerIndex];
    if (!layer) return;
    this.neuronIndex = clamp(this.neuronIndex, 0, layer.output - 1);
    this.neuronSelect.replaceChildren();
    for (let index = 0; index < layer.output; index += 1) {
      element("option", "", this.neuronSelect, `Neuron ${index + 1}`).value = String(index);
    }
    this.neuronSelect.value = String(this.neuronIndex);
    const start = clamp(this.page, 0, Math.max(0, Math.ceil(layer.input / PAGE_SIZE) - 1)) * PAGE_SIZE;
    this.page = Math.floor(start / PAGE_SIZE);
    const end = Math.min(layer.input, start + PAGE_SIZE);
    this.pageText.textContent = `Incoming weights ${start + 1}–${end} of ${layer.input}`;
    this.previous.disabled = start === 0;
    this.next.disabled = end >= layer.input;
    this.drawConnections(layer, start, end);
    this.weights.replaceChildren();
    this.bias.replaceChildren();
    this.fields = [];
    for (let input = start; input < end; input += 1) {
      const index = layer.weight_offset + input * layer.output + this.neuronIndex;
      this.makeControl(this.weights, `Input ${input + 1} → neuron ${this.neuronIndex + 1}`, index, "weight");
    }
    this.makeControl(this.bias, `Neuron ${this.neuronIndex + 1} bias`, layer.bias_offset + this.neuronIndex, "bias");
  }

  drawConnections(layer, start, end) {
    this.graph.replaceChildren();
    this.edgeByIndex = new Map();
    const count = end - start;
    const height = Math.max(180, 80 + count * 25);
    const outputY = (height + 20) / 2;
    this.graph.setAttribute("viewBox", `0 0 420 ${height}`);
    this.graph.setAttribute("aria-label", `${layer.label}, neuron ${this.neuronIndex + 1}, incoming connections ${start + 1} through ${end}`);
    const nodes = [];
    const makeNode = (x, y, label, kind) => {
      const group = document.createElementNS(SVG, "g");
      group.classList.add("network-graph__node", `is-${kind}`);
      const circle = document.createElementNS(SVG, "circle");
      circle.setAttribute("cx", String(x)); circle.setAttribute("cy", String(y)); circle.setAttribute("r", "12");
      const text = document.createElementNS(SVG, "text");
      text.setAttribute("x", String(x)); text.setAttribute("y", String(y + 3.5)); text.textContent = label;
      group.append(circle, text);
      nodes.push(group);
    };
    const makeEdge = (index, d, label, valueY) => {
      const group = document.createElementNS(SVG, "g");
      group.dataset.weightIndex = String(index);
      group.classList.add("network-graph__connection");
      const hit = document.createElementNS(SVG, "path");
      hit.setAttribute("d", d);
      hit.classList.add("network-graph__edge-hit");
      hit.setAttribute("aria-hidden", "true");
      const line = document.createElementNS(SVG, "path");
      line.setAttribute("d", d);
      line.classList.add("network-graph__edge-line");
      line.setAttribute("aria-hidden", "true");
      const text = document.createElementNS(SVG, "text");
      text.setAttribute("x", "186"); text.setAttribute("y", String(valueY - 4));
      text.classList.add("network-graph__edge-value");
      text.setAttribute("aria-hidden", "true");
      const title = document.createElementNS(SVG, "title");
      title.textContent = label;
      group.append(hit, line, text, title);
      this.graph.append(group);
      this.edgeByIndex.set(index, group);
    };
    const biasIndex = layer.bias_offset + this.neuronIndex;
    makeNode(38, 20, "B", "bias");
    makeEdge(biasIndex, `M 52 20 C 145 20, 236 ${outputY}, 366 ${outputY}`, `Bias → neuron ${this.neuronIndex + 1}`, 38);
    for (let input = start; input < end; input += 1) {
      const row = input - start;
      const y = 58 + row * 25;
      const index = layer.weight_offset + input * layer.output + this.neuronIndex;
      makeNode(38, y, `I${input + 1}`, "input");
      makeEdge(index, `M 52 ${y} C 145 ${y}, 236 ${outputY}, 366 ${outputY}`, `Input ${input + 1} → neuron ${this.neuronIndex + 1}`, y);
    }
    makeNode(382, outputY, `N${this.neuronIndex + 1}`, "output");
    this.graph.append(...nodes);
  }

  makeControl(parent, label, index, kind) {
    const field = element("div", "policy-editor__weight network-graph__field", parent);
    element("span", "policy-editor__label", field, label);
    const slider = this.edgeByIndex.get(index);
    slider.dataset.weightIndex = String(index);
    slider.dataset.networkControl = kind;
    slider.classList.add("network-graph__connection", `is-${kind}`);
    slider.setAttribute("role", "slider");
    slider.setAttribute("tabindex", "0");
    slider.setAttribute("aria-label", `${label} draggable connection`);
    slider.setAttribute("aria-valuemin", String(this.info.min));
    slider.setAttribute("aria-valuemax", String(this.info.max));
    slider.setAttribute("aria-orientation", "vertical");
    const edgeLine = slider.querySelector(".network-graph__edge-line");
    const edgeText = slider.querySelector(".network-graph__edge-value");
    const input = element("input", "policy-editor__number", field);
    input.type = "number";
    input.step = "any";
    input.min = String(this.info.min);
    input.max = String(this.info.max);
    input.dataset.weightIndex = String(index);
    input.dataset.networkControl = kind;
    input.setAttribute("aria-label", `${label} exact value`);
    const fieldState = { index, label, kind, slider, edgeLine, edgeText, input, valid: true, pending: undefined };
    this.fields.push(fieldState);
    input.addEventListener("input", () => this.numberInput(fieldState));
    slider.addEventListener("keydown", (event) => this.sliderKey(fieldState, event));
    slider.addEventListener("touchstart", (event) => {
      if (this.isCurrentField(fieldState) && event.cancelable) event.preventDefault();
    }, { passive: false });
    slider.addEventListener("pointerdown", (event) => this.pointerDown(fieldState, event));
    slider.addEventListener("pointermove", (event) => this.pointerMove(fieldState, event));
    slider.addEventListener("pointerup", (event) => this.pointerUp(fieldState, event));
    slider.addEventListener("pointercancel", (event) => this.cancelPointer(fieldState, event));
    slider.addEventListener("lostpointercapture", (event) => this.cancelPointer(fieldState, event));
    this.syncField(fieldState);
  }

  syncField(field) {
    if (!this.isCurrentField(field)) return;
    const value = this.values[field.index];
    field.slider.setAttribute("aria-valuenow", numberText(value));
    field.slider.setAttribute("aria-valuetext", `${field.label}: ${numberText(value)}${value > 0 ? ", positive" : value < 0 ? ", negative" : ", zero"}`);
    const magnitude = clamp(Math.abs(value) / Math.max(Math.abs(this.info.min), Math.abs(this.info.max), 1e-9), 0, 1);
    field.edgeLine.setAttribute("stroke-width", String(1 + Math.sqrt(magnitude) * 7));
    field.slider.classList.toggle("is-positive", value > 0);
    field.slider.classList.toggle("is-negative", value < 0);
    field.slider.classList.toggle("is-zero", value === 0);
    field.edgeText.textContent = value > 0 ? `+${numberText(value)}` : numberText(value);
    if (document.activeElement !== field.input && !field.pending) field.input.value = numberText(value);
  }

  isCurrentField(field) { return Boolean(this.info && this.fields.includes(field)); }

  numberInput(field) {
    if (!this.isCurrentField(field)) return;
    this.onInput();
    if (!this.isCurrentField(field)) return;
    const raw = field.input.valueAsNumber;
    const value = f32(raw);
    field.input.setCustomValidity("");
    const valid = Number.isFinite(raw) && Number.isFinite(value) && value >= this.info.min && value <= this.info.max
      && field.input.validity.valid;
    field.valid = valid;
    field.input.setCustomValidity(valid ? "" : `Enter a finite value from ${numberText(this.info.min)} to ${numberText(this.info.max)}`);
    this.reportValidityState();
    if (!this.isCurrentField(field)) return;
    if (!valid) return;
    field.pending = value;
    if (this.commit(field.index, value)) {
      if (!this.isCurrentField(field)) return;
      field.pending = undefined;
      this.refreshVisuals();
      for (const item of this.fields) this.syncField(item);
    } else {
      if (!this.isCurrentField(field)) return;
      field.valid = false;
      field.input.setCustomValidity("The active policy rejected this value.");
      this.reportValidityState();
    }
  }

  commit(index, value) {
    const field = this.fields.find((item) => item.index === index);
    if (!this.info || !field) return false;
    const contextKey = this.contextKey;
    const accepted = this.onChange(index, f32(value));
    if (!this.isCurrentField(field) || this.contextKey !== contextKey) return false;
    if (accepted === false) {
      if (field) {
        field.valid = false;
        field.input.setCustomValidity("The active policy rejected this value.");
      }
      this.reportValidityState();
      return false;
    }
    this.values[index] = f32(value);
    if (field) {
      field.valid = true;
      field.pending = undefined;
      field.input.setCustomValidity("");
    }
    this.reportValidityState();
    return true;
  }

  reportValidityState() { this.onValidityChange(this.validInputs(false)); }

  validInputs(report = false) {
    for (const field of this.fields) {
      if (field.valid && field.input.validity.valid) continue;
      if (report) field.input.reportValidity();
      return false;
    }
    return true;
  }

  navigate(action) {
    if (!this.validInputs(true)) {
      this.layerSelect.value = String(this.layerIndex);
      this.neuronSelect.value = String(this.neuronIndex);
      return;
    }
    this.cancelGesture(true);
    action();
    this.refreshVisuals();
  }

  sliderKey(field, event) {
    if (!this.isCurrentField(field)) return;
    if (event.key === "Escape") {
      if (this.gesture) { this.cancelGesture(true); event.preventDefault(); }
      return;
    }
    const fine = this.dragStep();
    const coarse = fine * 10;
    const current = this.values[field.index];
    let next;
    if (event.key === "ArrowUp" || event.key === "ArrowRight") next = current + (event.shiftKey ? coarse : fine);
    else if (event.key === "ArrowDown" || event.key === "ArrowLeft") next = current - (event.shiftKey ? coarse : fine);
    else if (event.key === "PageUp") next = current + coarse * 10;
    else if (event.key === "PageDown") next = current - coarse * 10;
    else if (event.key === "Home") next = this.info.min;
    else if (event.key === "End") next = this.info.max;
    else return;
    event.preventDefault();
    this.onInput();
    if (!this.isCurrentField(field)) return;
    const value = f32(clamp(next, this.info.min, this.info.max));
    if (this.commit(field.index, value)) {
      this.refreshVisuals();
      for (const item of this.fields) this.syncField(item);
    }
  }

  pointerDown(field, event) {
    if (!this.isCurrentField(field)) return;
    if (event.button !== 0 || this.gesture) return;
    this.cancelGesture(false);
    this.gesture = { field, pointerId: event.pointerId, start: this.values[field.index], anchorY: event.clientY, contextKey: this.contextKey, changed: false };
    field.slider.setPointerCapture(event.pointerId);
    field.slider.focus({ preventScroll: true });
    this.onInput();
    event.preventDefault();
  }

  pointerMove(field, event) {
    if (!this.isCurrentField(field) || !this.gesture || this.gesture.field !== field || this.gesture.pointerId !== event.pointerId) return;
    this.setSliderFromPointer(field, event.clientY, event.shiftKey);
  }

  pointerUp(field, event) {
    if (!this.isCurrentField(field) || !this.gesture || this.gesture.field !== field || this.gesture.pointerId !== event.pointerId) return;
    if (this.gesture.changed) {
      this.setSliderFromPointer(field, event.clientY, event.shiftKey);
      this.flushPending();
    }
    this.gesture = null;
  }

  dragStep() {
    const range = this.info.max - this.info.min;
    return Math.min(0.02, range / 100 || 0.001);
  }

  setSliderFromPointer(field, clientY, shiftKey = false) {
    if (!this.isCurrentField(field) || !this.gesture || this.gesture.field !== field) return;
    const gesture = this.gesture;
    this.onInput();
    if (!this.isCurrentField(field) || this.gesture !== gesture) return;
    const step = this.dragStep() * (shiftKey ? 10 : 1);
    const value = f32(clamp(gesture.start + (gesture.anchorY - clientY) * step, this.info.min, this.info.max));
    gesture.changed = gesture.changed || value !== gesture.start;
    this.pending = { index: field.index, value, gesture };
    this.previewField(field, value);
    if (!this.frame) this.frame = requestAnimationFrame(() => this.flushPending());
  }

  previewField(field, value) {
    if (!this.isCurrentField(field)) return;
    field.slider.setAttribute("aria-valuenow", numberText(value));
    field.slider.setAttribute("aria-valuetext", `${field.label}: ${numberText(value)}, ${value > 0 ? "positive" : value < 0 ? "negative" : "zero"}`);
    const magnitude = clamp(Math.abs(value) / Math.max(Math.abs(this.info.min), Math.abs(this.info.max), 1e-9), 0, 1);
    field.edgeLine.setAttribute("stroke-width", String(1 + Math.sqrt(magnitude) * 7));
    field.slider.classList.toggle("is-positive", value > 0);
    field.slider.classList.toggle("is-negative", value < 0);
    field.slider.classList.toggle("is-zero", value === 0);
    field.edgeText.textContent = value > 0 ? `+${numberText(value)}` : numberText(value);
  }

  flushPending() {
    if (this.frame) cancelAnimationFrame(this.frame);
    this.frame = 0;
    const pending = this.pending;
    this.pending = null;
    if (!pending || pending.gesture.contextKey !== this.contextKey || !this.isCurrentField(pending.gesture.field)) return;
    if (!this.commit(pending.index, pending.value)) {
      this.cancelGesture(true);
      return;
    }
    this.refreshVisuals();
    for (const field of this.fields) this.syncField(field);
  }

  cancelPointer(field, event) {
    if (!this.isCurrentField(field) || !this.gesture || this.gesture.field !== field || event.pointerId !== this.gesture.pointerId) return;
    this.cancelGesture(true);
  }

  cancelGesture(rollback) {
    const gesture = this.gesture;
    if (!gesture) return;
    if (this.frame) cancelAnimationFrame(this.frame);
    this.frame = 0;
    this.pending = null;
    this.gesture = null;
    try { if (gesture.field.slider.hasPointerCapture(gesture.pointerId)) gesture.field.slider.releasePointerCapture(gesture.pointerId); } catch {}
    if (rollback && gesture.contextKey === this.contextKey && this.isCurrentField(gesture.field)) {
      this.onInput();
      if (this.commit(gesture.field.index, gesture.start)) this.refreshVisuals();
    }
    for (const field of this.fields) this.syncField(field);
  }

  destroy() {
    this.cancelGesture(false);
    if (this.frame) cancelAnimationFrame(this.frame);
    this.frame = 0;
    this.pending = null;
    this.fields = [];
    this.info = null;
    document.removeEventListener("keydown", this.handleEscape, true);
    this.root.remove();
  }
}
