// gymnasium_rs demo site: drives the WebAssembly bridge (src/lib.rs) and paints its scenes.
//
// Every environment frame comes from `Swarm.scenes()`, a flat Float32Array documented on
// `pack_scene` in src/lib.rs. Coordinates are normalized to [-1, 1] with +y up.

const ENV_INFO = {
  cartpole: { title: "CartPole", action: "Discrete(2)", obs: 4, blurb: "Balance a pole on a cart by pushing left or right." },
  mountaincar: { title: "MountainCar", action: "Discrete(3)", obs: 2, blurb: "An underpowered car must rock itself out of a valley." },
  acrobot: { title: "Acrobot", action: "Discrete(3)", obs: 6, blurb: "Swing a two-link arm above the bar using only the elbow." },
  pendulum: { title: "Pendulum", action: "Box(-2, 2, (1,))", obs: 3, blurb: "Swing a pendulum upright and hold it there." },
  mountaincarcontinuous: { title: "MountainCarContinuous", action: "Box(-1, 1, (1,))", obs: 2, blurb: "Mountain car with a continuous throttle and an energy cost." },
  pointmass: { title: "PointMass", action: "Box(2,)", obs: 4, blurb: "Thrust a drifting point mass to the origin in two dimensions." },
};
const LANE_CHOICES = [1, 16, 64, 256, 1024];
const GRID_MAX = 64;
const GHOST_DRAW_MAX = 512;
// Lab speeds above this are "max": time-budgeted stepping instead of a real-time multiple.
const SPEED_REALTIME_MAX = 16;
const TURBO_BUDGET_MS = 10;
const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

let wasm = null;
let paused = false;
const counters = { steps: 0, lastSteps: 0, lastTime: performance.now(), sps: 0 };

// ---------------------------------------------------------------- painting

// Lift the scene palette for a dark page: greys become slate, hues gain a little brightness.
const colorCache = new Map();
function neon(r, g, b, a) {
  const key = (r << 24) | (g << 16) | (b << 8) | a;
  let css = colorCache.get(key);
  if (css) return css;
  const max = Math.max(r, g, b);
  const min = Math.min(r, g, b);
  let out;
  if (max - min < 14) {
    const t = Math.min(1, max / 150);
    out = [28 + 142 * t, 38 + 152 * t, 64 + 166 * t];
  } else {
    out = [r * 1.18, g * 1.18, b * 1.18];
  }
  css = `rgba(${out.map((v) => Math.min(255, Math.round(v))).join(",")},${(a / 255).toFixed(3)})`;
  colorCache.set(key, css);
  return css;
}

function letterbox(x, y, w, h, aspect, pad) {
  const iw = w - 2 * pad;
  const ih = h - 2 * pad;
  let dw = iw;
  let dh = iw / aspect;
  if (dh > ih) {
    dh = ih;
    dw = ih * aspect;
  }
  return { cx: x + w / 2, cy: y + h / 2, hw: dw / 2, hh: dh / 2 };
}

// Paint one packed scene starting at `off`; returns the offset after it.
function paintScene(ctx, buf, off, box, alpha) {
  const count = buf[off++];
  const { cx, cy, hw, hh } = box;
  ctx.globalAlpha = alpha;
  for (let p = 0; p < count; p++) {
    const tag = buf[off++];
    if (tag === 0) {
      const x1 = buf[off], y1 = buf[off + 1], x2 = buf[off + 2], y2 = buf[off + 3], w = buf[off + 4];
      off += 5;
      ctx.strokeStyle = neon(buf[off], buf[off + 1], buf[off + 2], buf[off + 3]);
      off += 4;
      ctx.lineWidth = Math.max(w * hw, 1.2);
      ctx.lineCap = "round";
      ctx.beginPath();
      ctx.moveTo(cx + x1 * hw, cy - y1 * hh);
      ctx.lineTo(cx + x2 * hw, cy - y2 * hh);
      ctx.stroke();
    } else if (tag === 1) {
      const x = buf[off], y = buf[off + 1], r = buf[off + 2];
      off += 3;
      ctx.fillStyle = neon(buf[off], buf[off + 1], buf[off + 2], buf[off + 3]);
      off += 4;
      ctx.beginPath();
      ctx.arc(cx + x * hw, cy - y * hh, Math.max(r * hw, 1), 0, Math.PI * 2);
      ctx.fill();
    } else if (tag === 2) {
      const x = buf[off], y = buf[off + 1], w = buf[off + 2], h = buf[off + 3];
      off += 4;
      ctx.fillStyle = neon(buf[off], buf[off + 1], buf[off + 2], buf[off + 3]);
      off += 4;
      ctx.fillRect(cx + (x - w / 2) * hw, cy - (y + h / 2) * hh, w * hw, h * hh);
    } else if (tag === 3) {
      const n = buf[off++];
      ctx.beginPath();
      for (let i = 0; i < n; i++) {
        const px = cx + buf[off + 2 * i] * hw;
        const py = cy - buf[off + 2 * i + 1] * hh;
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      off += 2 * n;
      ctx.closePath();
      ctx.fillStyle = neon(buf[off], buf[off + 1], buf[off + 2], buf[off + 3]);
      off += 4;
      ctx.fill("nonzero");
    } else {
      throw new Error(`unknown primitive tag ${tag}`);
    }
  }
  ctx.globalAlpha = 1;
  return off;
}

// Size a canvas to its CSS box at a capped device-pixel ratio; returns [width, height] in CSS px.
function fitCanvas(canvas, maxDpr = 2) {
  const dpr = Math.min(window.devicePixelRatio || 1, maxDpr);
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(1, Math.round(rect.width * dpr));
  const h = Math.max(1, Math.round(rect.height * dpr));
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return [rect.width, rect.height, ctx];
}

function mirrorGlow(source, glow) {
  if (glow.width !== source.width || glow.height !== source.height) {
    glow.width = source.width;
    glow.height = source.height;
  }
  const g = glow.getContext("2d");
  g.clearRect(0, 0, glow.width, glow.height);
  g.drawImage(source, 0, 0);
}

function stepSwarm(swarm, policy, action, repeat) {
  const before = swarm.totalSteps();
  swarm.step(policy, action, repeat);
  const after = swarm.totalSteps();
  counters.steps += after >= before ? after - before : after;
}

function formatCount(n) {
  if (n >= 1e9) return (n / 1e9).toFixed(2) + "B";
  if (n >= 1e6) return (n / 1e6).toFixed(2) + "M";
  if (n >= 1e4) return (n / 1e3).toFixed(1) + "k";
  return Math.round(n).toLocaleString("en-US");
}

// ---------------------------------------------------------------- hero wall

function makeWall() {
  const canvas = document.getElementById("wall");
  const glow = document.getElementById("wall-glow");
  const ids = wasm.environmentIds();
  let layout = null;
  let visible = true;
  new IntersectionObserver((entries) => {
    visible = entries.some((e) => e.isIntersecting);
  }).observe(canvas);

  function build() {
    const rect = canvas.getBoundingClientRect();
    const cols = Math.max(4, Math.min(14, Math.round(rect.width / 150)));
    const cellW = rect.width / cols;
    const rows = Math.max(3, Math.ceil(rect.height / (cellW * 0.62)));
    const cells = [];
    const perEnv = ids.map(() => 0);
    // A fixed hash mixes environments across the wall; no cell repeats its left or upper neighbor.
    const grid = [];
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        let h = Math.imul(r * 73856093 ^ c * 19349663, 0x9e3779b1) >>> 0;
        let env = (h >>> 16) % ids.length;
        const left = c > 0 ? grid[r * cols + c - 1] : -1;
        const up = r > 0 ? grid[(r - 1) * cols + c] : -1;
        while (env === left || env === up) env = (env + 1 + (h++ % (ids.length - 1))) % ids.length;
        grid.push(env);
        cells.push({ r, c, env, lane: perEnv[env]++ });
      }
    }
    if (layout) layout.swarms.forEach((s) => s && s.free());
    const swarms = ids.map((id, i) => {
      if (perEnv[i] === 0) return null;
      const swarm = new wasm.Swarm(id, perEnv[i], 1000 + i * 97);
      swarm.randomize(0.55);
      return swarm;
    });
    const aspects = swarms.map((swarm) => (swarm ? swarm.aspectRatio() : 1));
    layout = { cols, rows, cells, swarms, aspects, width: rect.width };
    document.getElementById("stat-envs").textContent = cells.length.toLocaleString("en-US");
  }

  build();
  let resizeTimer = 0;
  window.addEventListener("resize", () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => {
      if (Math.abs(canvas.getBoundingClientRect().width - layout.width) > 40) build();
    }, 250);
  });

  let frame = 0;
  return function tick() {
    if (!visible || paused) return;
    frame++;
    if (reducedMotion && frame % 6 !== 0) return;
    const [w, h, ctx] = fitCanvas(canvas, 1.5);
    ctx.clearRect(0, 0, w, h);
    const cellW = w / layout.cols;
    const cellH = h / layout.rows;
    const packed = layout.swarms.map((swarm, index) => {
      if (!swarm) return null;
      stepSwarm(swarm, "controller", new Float32Array(0), 1);
      const buf = swarm.scenes(swarm.lanes());
      // Offsets of each lane's scene in the packed buffer.
      const offsets = [];
      let off = 1;
      for (let lane = 0; lane < buf[0]; lane++) {
        offsets.push(off);
        off = skipScene(buf, off);
      }
      return { buf, offsets, aspect: layout.aspects[index] };
    });
    for (const cell of layout.cells) {
      const scene = packed[cell.env];
      if (!scene) continue;
      const box = letterbox(cell.c * cellW, cell.r * cellH, cellW, cellH, scene.aspect, 10);
      paintScene(ctx, scene.buf, scene.offsets[cell.lane], box, 0.9);
    }
    mirrorGlow(canvas, glow);
  };
}

function skipScene(buf, off) {
  const count = buf[off++];
  for (let p = 0; p < count; p++) {
    const tag = buf[off++];
    if (tag === 0) off += 9;
    else if (tag === 1) off += 7;
    else if (tag === 2) off += 8;
    else if (tag === 3) off += 1 + 2 * buf[off] + 4;
    else throw new Error(`unknown primitive tag ${tag}`);
  }
  return off;
}

// ---------------------------------------------------------------- catalog cards

function makeCards() {
  const host = document.getElementById("cards");
  const cards = wasm.environmentIds().map((id, i) => {
    const info = ENV_INFO[id];
    const el = document.createElement("article");
    el.className = "card";
    el.innerHTML = `
      <div class="card-stage"><canvas aria-label="${info.title} live view"></canvas>
        <span class="card-return" title="Current episode return">0</span></div>
      <div class="card-body">
        <div class="row-between"><h3>${info.title}</h3>
          <button class="toggle" type="button" aria-pressed="false" title="Switch between the controller and random actions">controller</button></div>
        <code class="id"></code>
        <p>${info.blurb}</p>
        <div class="tags"><span>${info.action}</span><span>obs ${info.obs}</span><span class="fps"></span></div>
        <button class="btn small ghost open" type="button">Open in the lab &rarr;</button>
      </div>`;
    host.appendChild(el);
    const swarm = new wasm.Swarm(id, 1, 7 + i);
    el.querySelector(".id").textContent = swarm.envId();
    el.querySelector(".fps").textContent = `${swarm.renderFps()} Hz`;
    const state = {
      id,
      el,
      swarm,
      canvas: el.querySelector("canvas"),
      aspect: swarm.aspectRatio(),
      fps: swarm.renderFps() || 50,
      policy: "controller",
      visible: false,
      acc: 0,
    };
    const toggle = el.querySelector(".toggle");
    toggle.addEventListener("click", () => {
      state.policy = state.policy === "controller" ? "random" : "controller";
      toggle.textContent = state.policy;
      toggle.setAttribute("aria-pressed", String(state.policy === "random"));
      swarm.reset();
    });
    el.querySelector(".open").addEventListener("click", () => {
      lab.select(id);
      document.getElementById("lab").scrollIntoView({ behavior: reducedMotion ? "auto" : "smooth" });
    });
    new IntersectionObserver((entries) => {
      state.visible = entries.some((e) => e.isIntersecting);
    }).observe(el);
    return state;
  });

  return function tick(dt) {
    if (paused) return;
    for (const card of cards) {
      if (!card.visible) continue;
      card.acc += dt * card.fps;
      const steps = Math.min(8, Math.floor(card.acc));
      card.acc -= steps;
      if (steps > 0) stepSwarm(card.swarm, card.policy, new Float32Array(0), steps);
      const [w, h, ctx] = fitCanvas(card.canvas);
      ctx.clearRect(0, 0, w, h);
      const buf = card.swarm.scenes(1);
      paintScene(ctx, buf, 1, letterbox(0, 0, w, h, card.aspect, 8), 1);
      card.el.querySelector(".card-return").textContent = card.swarm.episodeReturn(0).toFixed(1);
    }
  };
}

// ---------------------------------------------------------------- swarm lab

const KEYMAP = {
  cartpole: { discrete: { ArrowLeft: 0, ArrowRight: 1 }, idle: "alternate", hint: "← / → push the cart" },
  mountaincar: { discrete: { ArrowLeft: 0, ArrowRight: 2 }, idle: 1, hint: "← / → accelerate" },
  acrobot: { discrete: { ArrowLeft: 0, ArrowRight: 2 }, idle: 1, hint: "← / → torque the elbow" },
  pendulum: { axes: [["ArrowLeft", "ArrowRight"]], hint: "← / → apply torque" },
  mountaincarcontinuous: { axes: [["ArrowLeft", "ArrowRight"]], hint: "← / → throttle" },
  pointmass: { axes: [["ArrowLeft", "ArrowRight"], ["ArrowDown", "ArrowUp"]], hint: "arrow keys thrust in 2D" },
};

const lab = {
  swarm: null,
  env: "cartpole",
  lanes: 64,
  policy: "controller",
  view: "grid",
  speed: 1,
  spread: 1,
  acc: 0,
  keys: new Set(),
  flip: 0,
  visible: false,
  error: null,

  init() {
    const envSel = document.getElementById("lab-env");
    for (const id of wasm.environmentIds()) {
      const opt = document.createElement("option");
      opt.value = id;
      opt.textContent = ENV_INFO[id].title;
      envSel.appendChild(opt);
    }
    envSel.addEventListener("change", () => this.select(envSel.value));
    segmented("lab-lanes", LANE_CHOICES.map((n) => [String(n), n.toLocaleString("en-US")]), String(this.lanes), (v) => {
      this.lanes = Number(v);
      this.rebuild();
    });
    segmented("lab-policy", [["controller", "Controller"], ["random", "Random"], ["manual", "You"]], this.policy, (v) => {
      this.policy = v;
      this.showKeys();
      if (v === "manual") document.getElementById("lab-canvas").focus({ preventScroll: true });
    });
    segmented("lab-view", [["grid", "Grid"], ["ghost", "Ghost overlay"]], this.view, (v) => {
      this.view = v;
    });
    const speed = document.getElementById("lab-speed");
    speed.addEventListener("input", () => {
      this.speed = Number(speed.value);
      this.turboRate = 0;
      document.getElementById("lab-speed-out").textContent = this.speed > SPEED_REALTIME_MAX ? "max" : `${this.speed}×`;
    });
    const spread = document.getElementById("lab-spread");
    spread.addEventListener("input", () => {
      this.spread = Number(spread.value) / 100;
      document.getElementById("lab-spread-out").textContent = `${spread.value}%`;
    });
    document.getElementById("lab-randomize").addEventListener("click", () => {
      this.guard(() => this.swarm.randomize(this.spread));
      this.renderParams(true);
    });
    document.getElementById("lab-defaults").addEventListener("click", () => {
      this.guard(() => this.swarm.randomize(0));
      this.renderParams(false);
    });
    const canvas = document.getElementById("lab-canvas");
    const keyTarget = (e) => this.policy === "manual" && this.visible && e.key.startsWith("Arrow");
    window.addEventListener("keydown", (e) => {
      if (!keyTarget(e)) return;
      e.preventDefault();
      this.keys.add(e.key);
    });
    window.addEventListener("keyup", (e) => this.keys.delete(e.key));
    window.addEventListener("blur", () => this.keys.clear());
    new IntersectionObserver((entries) => {
      this.visible = entries.some((e) => e.isIntersecting);
    }).observe(canvas);
    this.rebuild();
  },

  select(id) {
    this.env = id;
    document.getElementById("lab-env").value = id;
    this.rebuild();
  },

  rebuild() {
    if (this.swarm) this.swarm.free();
    this.swarm = new wasm.Swarm(this.env, this.lanes, 42);
    this.swarm.randomize(this.lanes > 1 ? this.spread : 0);
    this.aspect = this.swarm.aspectRatio();
    this.fps = this.swarm.renderFps() || 50;
    this.error = null;
    this.acc = 0;
    document.getElementById("lab-id").textContent = `${this.swarm.envId()} × ${this.lanes.toLocaleString("en-US")}`;
    this.renderParams(this.lanes > 1);
    this.showKeys();
  },

  guard(fn) {
    try {
      fn();
      this.error = null;
    } catch (err) {
      this.error = String(err && err.message ? err.message : err);
    }
  },

  showKeys() {
    const host = document.getElementById("lab-keys");
    host.hidden = this.policy !== "manual";
    if (host.hidden) return;
    const map = KEYMAP[this.env];
    host.innerHTML = "";
    const hint = document.createElement("span");
    hint.textContent = map.hint;
    host.appendChild(hint);
    const keys = map.axes ? map.axes.flat() : Object.keys(map.discrete);
    const glyph = { ArrowLeft: "◀", ArrowRight: "▶", ArrowUp: "▲", ArrowDown: "▼" };
    for (const key of keys) {
      const b = document.createElement("button");
      b.type = "button";
      b.textContent = glyph[key];
      b.setAttribute("aria-label", key);
      const down = (e) => {
        e.preventDefault();
        this.keys.add(key);
      };
      const up = () => this.keys.delete(key);
      b.addEventListener("pointerdown", down);
      b.addEventListener("pointerup", up);
      b.addEventListener("pointerleave", up);
      b.addEventListener("pointercancel", up);
      host.appendChild(b);
    }
  },

  manualAction() {
    const map = KEYMAP[this.env];
    if (map.discrete) {
      for (const [key, value] of Object.entries(map.discrete)) {
        if (this.keys.has(key)) return new Float32Array([value]);
      }
      if (map.idle === "alternate") return new Float32Array([(this.flip ^= 1)]);
      return new Float32Array([map.idle]);
    }
    const bounds = this.swarm.actionBounds();
    return new Float32Array(
      map.axes.map(([neg, pos], i) => {
        const low = bounds[2 * i];
        const high = bounds[2 * i + 1];
        if (this.keys.has(pos) && !this.keys.has(neg)) return high;
        if (this.keys.has(neg) && !this.keys.has(pos)) return low;
        return Math.min(high, Math.max(low, 0));
      }),
    );
  },

  renderParams(randomized) {
    const host = document.getElementById("lab-params");
    host.innerHTML = "";
    let fields;
    try {
      fields = JSON.parse(this.swarm.schemaJson());
    } catch (err) {
      host.textContent = `schema unavailable: ${err}`;
      return;
    }
    for (const f of fields) {
      const row = document.createElement("div");
      row.className = "param";
      const current = this.swarm.param(f.name);
      const dynamic = f.mutability === "dynamic";
      const title = document.createElement("div");
      title.className = "row-between";
      title.innerHTML = `<span class="pname"></span><output></output>`;
      title.querySelector(".pname").textContent = f.name;
      const out = title.querySelector("output");
      row.title = f.doc || f.name;
      row.appendChild(title);
      const show = (v) => {
        out.textContent = f.kind === "bool" ? (v >= 0.5 ? "on" : "off") : formatParam(v);
        if (randomized && dynamic && f.kind === "f64") out.textContent += " · varies";
      };
      if (!dynamic) {
        row.classList.add("static");
        out.textContent = `${formatParam(current)} · static`;
      } else if (f.kind === "bool") {
        const input = document.createElement("input");
        input.type = "checkbox";
        input.checked = current >= 0.5;
        input.addEventListener("change", () => {
          this.guard(() => this.swarm.setParam(f.name, input.checked ? 1 : 0));
          show(this.swarm.param(f.name));
        });
        row.appendChild(input);
        show(current);
      } else {
        const input = document.createElement("input");
        input.type = "range";
        const low = Math.max(f.domain_low, f.range_low);
        const high = Math.min(f.domain_high, f.range_high);
        input.min = String(low);
        input.max = String(high);
        input.step = f.kind === "i64" ? "1" : String((high - low) / 200 || 0.01);
        input.value = String(current);
        input.setAttribute("aria-label", f.name);
        input.addEventListener("input", () => {
          randomized = false;
          this.guard(() => this.swarm.setParam(f.name, Number(input.value)));
          show(this.swarm.param(f.name));
        });
        row.appendChild(input);
        show(current);
      }
      host.appendChild(row);
    }
  },

  tick(dt) {
    if (paused || !this.visible || !this.swarm) return;
    const action = this.policy === "manual" ? this.manualAction() : new Float32Array(0);
    if (this.speed > SPEED_REALTIME_MAX) {
      // Max speed: step in batches for about TURBO_BUDGET_MS of each frame.
      this.acc = 0;
      const start = performance.now();
      const before = counters.steps;
      while (!this.error && performance.now() - start < TURBO_BUDGET_MS) {
        this.guard(() => stepSwarm(this.swarm, this.policy, action, Math.max(1, Math.ceil(256 / this.swarm.lanes()))));
      }
      this.turboRate = 0.9 * (this.turboRate || 0) + 0.1 * ((counters.steps - before) / Math.max(dt, 1e-3));
    } else {
      this.acc += dt * this.fps * this.speed;
      const steps = Math.min(64, Math.floor(this.acc));
      this.acc -= steps;
      if (steps > 0 && !this.error) this.guard(() => stepSwarm(this.swarm, this.policy, action, steps));
    }
    const canvas = document.getElementById("lab-canvas");
    const [w, h, ctx] = fitCanvas(canvas, 1.5);
    ctx.clearRect(0, 0, w, h);
    const aspect = this.aspect;
    const lanes = this.swarm.lanes();
    if (this.view === "grid" || lanes === 1) {
      const shown = Math.min(lanes, GRID_MAX);
      const cols = Math.ceil(Math.sqrt((shown * w) / (h * aspect)));
      const rows = Math.ceil(shown / cols);
      const buf = this.swarm.scenes(shown);
      let off = 1;
      for (let i = 0; i < shown; i++) {
        const c = i % cols;
        const r = Math.floor(i / cols);
        const box = letterbox((c * w) / cols, (r * h) / rows, w / cols, h / rows, aspect, shown > 1 ? 4 : 16);
        off = paintScene(ctx, buf, off, box, 1);
      }
      document.getElementById("lab-rate").textContent =
        lanes > shown ? `showing ${shown} of ${lanes.toLocaleString("en-US")} lanes` : `${lanes} lane${lanes > 1 ? "s" : ""}`;
    } else {
      const shown = Math.min(lanes, GHOST_DRAW_MAX);
      const buf = this.swarm.scenes(shown);
      const box = letterbox(0, 0, w, h, aspect, 16);
      // Plain alpha blending: dense regions saturate toward the palette color, never to white.
      const alpha = Math.max(0.04, Math.min(1, 1.5 / Math.sqrt(shown)));
      let off = 1;
      for (let i = 0; i < shown; i++) off = paintScene(ctx, buf, off, box, alpha);
      document.getElementById("lab-rate").textContent =
        lanes > shown ? `overlaying ${shown} of ${lanes.toLocaleString("en-US")} lanes` : `overlaying ${lanes} lanes`;
    }
    if (this.speed > SPEED_REALTIME_MAX && this.turboRate) {
      document.getElementById("lab-rate").textContent += ` · ${formatCount(this.turboRate)} steps/s here`;
    }
    if (this.error) {
      ctx.fillStyle = "rgba(255,120,120,0.95)";
      ctx.font = "14px ui-monospace, monospace";
      ctx.fillText(this.error, 16, h - 16);
    }
    mirrorGlow(canvas, document.getElementById("lab-glow"));
    this.renderStats();
  },

  renderStats() {
    document.getElementById("lab-episodes").textContent = formatCount(this.swarm.episodes());
    const returns = this.swarm.recentReturns();
    document.getElementById("lab-mean").textContent = returns.length
      ? (returns.reduce((a, b) => a + b, 0) / returns.length).toFixed(1)
      : "–";
    drawSpark(document.getElementById("lab-spark"), returns);
    const obs = this.swarm.observation(0);
    const host = document.getElementById("lab-obs");
    if (host.childElementCount !== obs.length) {
      host.innerHTML = "";
      for (let i = 0; i < obs.length; i++) {
        const bar = document.createElement("div");
        bar.className = "bar";
        bar.innerHTML = `<span class="label">obs[${i}]</span><span class="track"><span class="fill"></span></span><span class="val"></span>`;
        host.appendChild(bar);
      }
    }
    obs.forEach((v, i) => {
      const bar = host.children[i];
      const t = Math.tanh(v / 2);
      const fill = bar.querySelector(".fill");
      fill.style.left = t >= 0 ? "50%" : `${50 + 50 * t}%`;
      fill.style.width = `${Math.abs(50 * t)}%`;
      bar.querySelector(".val").textContent = v.toFixed(3);
    });
  },
};

function formatParam(v) {
  if (!Number.isFinite(v)) return "–";
  const a = Math.abs(v);
  if (a !== 0 && (a < 0.01 || a >= 1e4)) return v.toExponential(2);
  return String(Number(v.toFixed(a < 1 ? 4 : 3)));
}

function segmented(id, options, initial, onChange) {
  const host = document.getElementById(id);
  for (const [value, label] of options) {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = label;
    b.setAttribute("role", "radio");
    b.setAttribute("aria-checked", String(value === initial));
    b.addEventListener("click", () => {
      for (const other of host.children) other.setAttribute("aria-checked", String(other === b));
      onChange(value);
    });
    host.appendChild(b);
  }
}

function drawSpark(canvas, values) {
  const [w, h, ctx] = fitCanvas(canvas);
  ctx.clearRect(0, 0, w, h);
  if (values.length < 2) {
    ctx.fillStyle = "rgba(160,175,210,0.5)";
    ctx.font = "12px ui-monospace, monospace";
    ctx.fillText("episode returns appear here", 8, h / 2 + 4);
    return;
  }
  let lo = Infinity;
  let hi = -Infinity;
  for (const v of values) {
    lo = Math.min(lo, v);
    hi = Math.max(hi, v);
  }
  if (hi - lo < 1e-6) {
    hi += 1;
    lo -= 1;
  }
  const grad = ctx.createLinearGradient(0, 0, w, 0);
  grad.addColorStop(0, "#5b8cff");
  grad.addColorStop(1, "#ff8a3d");
  ctx.strokeStyle = grad;
  ctx.lineWidth = 2;
  ctx.beginPath();
  values.forEach((v, i) => {
    const x = 4 + ((w - 8) * i) / (values.length - 1);
    const y = h - 4 - ((h - 8) * (v - lo)) / (hi - lo);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();
  ctx.fillStyle = "rgba(160,175,210,0.7)";
  ctx.font = "11px ui-monospace, monospace";
  ctx.fillText(hi.toFixed(0), 6, 12);
  ctx.fillText(lo.toFixed(0), 6, h - 6);
}

// ---------------------------------------------------------------- Oniro

const CPU_PRESETS = [
  ["ppo", "cartpole", "PPO · CartPole"],
  ["sac", "pendulum", "SAC · Pendulum"],
  ["reinforce", "cartpole", "REINFORCE · CartPole"],
  ["tdmpc2", "pendulum", "TD-MPC2 · Pendulum"],
  ["dreamer", "cartpole", "Dreamer · CartPole"],
];

function makeOniro() {
  const frame = document.getElementById("oniro-frame");
  const iframe = document.getElementById("oniro-iframe");
  const open = (src, title) => {
    iframe.src = src;
    document.getElementById("oniro-title").textContent = title;
    document.getElementById("oniro-open").href = src;
    frame.hidden = false;
    paused = true;
    document.body.classList.add("paused");
    frame.scrollIntoView({ behavior: reducedMotion ? "auto" : "smooth", block: "center" });
  };
  const host = document.getElementById("cpu-presets");
  for (const [algo, env, label] of CPU_PRESETS) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "btn small ghost";
    b.textContent = label;
    b.addEventListener("click", () => open(`oniro/?algo=${algo}&env=${env}&seed=1&go=1`, `Oniro CPU playground — ${label}`));
    host.appendChild(b);
  }
  document.getElementById("gpu-launch").addEventListener("click", () => open("oniro-gpu/", "Oniro WebGPU playground"));
  document.getElementById("oniro-close").addEventListener("click", () => {
    iframe.src = "about:blank";
    frame.hidden = true;
    paused = false;
    document.body.classList.remove("paused");
  });
  const state = document.getElementById("gpu-state");
  if (!("gpu" in navigator)) {
    state.textContent = "WebGPU unavailable in this browser";
    return;
  }
  navigator.gpu
    .requestAdapter()
    .then((adapter) => {
      if (!adapter) {
        state.textContent = "no WebGPU adapter";
        return;
      }
      const info = adapter.info || {};
      const name = [info.vendor, info.architecture].filter(Boolean).join(" ");
      state.textContent = info.isFallbackAdapter ? "software adapter only" : `adapter ready${name ? ` · ${name}` : ""}`;
      state.classList.add(info.isFallbackAdapter ? "warn" : "ok");
    })
    .catch(() => {
      state.textContent = "WebGPU adapter request failed";
    });
}

// ---------------------------------------------------------------- misc

function makeTabs() {
  const tabs = document.querySelectorAll("[data-tab]");
  tabs.forEach((tab) =>
    tab.addEventListener("click", () => {
      tabs.forEach((t) => t.setAttribute("aria-selected", String(t === tab)));
      document.querySelectorAll("[data-panel]").forEach((p) => {
        p.hidden = p.dataset.panel !== tab.dataset.tab;
      });
    }),
  );
}

async function showBuildInfo() {
  try {
    const info = await (await fetch("build-info.json", { cache: "no-store" })).json();
    const parts = [];
    if (info.gymnasium_rs) parts.push(`gymnasium_rs ${info.gymnasium_rs.slice(0, 7)}`);
    if (info.oniro) parts.push(`Oniro ${info.oniro.slice(0, 7)}`);
    if (info.built) parts.push(`built ${info.built}`);
    document.getElementById("build-info").textContent = parts.length ? `Built from ${parts.join(" · ")}` : "Local build";
  } catch {
    document.getElementById("build-info").textContent = "Local build";
  }
}

function updateCounters(now) {
  if (now - counters.lastTime >= 500) {
    counters.sps = ((counters.steps - counters.lastSteps) * 1000) / (now - counters.lastTime);
    counters.lastSteps = counters.steps;
    counters.lastTime = now;
    document.getElementById("stat-sps").textContent = paused ? "paused" : formatCount(counters.sps);
  }
  document.getElementById("stat-steps").textContent = formatCount(counters.steps);
}

async function main() {
  wasm =
    window.wasmBindings ||
    (await new Promise((resolve) => {
      window.addEventListener("TrunkApplicationStarted", () => resolve(window.wasmBindings), { once: true });
    }));
  makeTabs();
  showBuildInfo();
  const wall = makeWall();
  const cards = makeCards();
  lab.init();
  makeOniro();
  document.getElementById("boot").hidden = true;
  document.body.classList.add("ready");
  let last = performance.now();
  const loop = (now) => {
    const dt = Math.min(0.1, (now - last) / 1000);
    last = now;
    try {
      wall();
      cards(dt);
      lab.tick(dt);
      updateCounters(now);
    } catch (err) {
      console.error(err);
      document.getElementById("boot").hidden = false;
      document.getElementById("boot").textContent = `Demo stopped: ${err}`;
      return;
    }
    requestAnimationFrame(loop);
  };
  requestAnimationFrame(loop);
  window.__demoReady = true;
}

main().catch((err) => {
  console.error(err);
  const boot = document.getElementById("boot");
  boot.hidden = false;
  boot.textContent = `Could not start the WebAssembly demo: ${err}`;
});
