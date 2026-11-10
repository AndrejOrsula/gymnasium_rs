// gymnasium_rs demo site: drives the WebAssembly bridge (src/lib.rs) and paints its scenes.
import { PolicyEditor } from "./policy-editor.js";
//
// Every environment frame comes from `Swarm.scenes()`, a flat Float32Array documented on
// `pack_scene` in src/lib.rs, or from `Swarm.scenesInto()`, which writes the same into a reused
// buffer. Coordinates are normalized to [-1, 1] with +y up.

// `map` holds the robustness map's default axes; `labels` name the observation entries in the
// order the Rust environments write them.
const CURATED_ENVIRONMENTS = [
  "cartpole", "mountaincar", "acrobot", "pendulum", "flappy", "pointmass", "taxi", "lander", "pusher",
];
const FEATURED_ENVIRONMENTS = [
  ...CURATED_ENVIRONMENTS,
  "cartpolebalance", "cartpolebalancesparse", "suiteswingup", "suiteswingupsparse",
  "pendulumswingup", "acrobotswingup", "acrobotswingupsparse", "pointmasseasy", "reachereasy", "reacherhard", "invertedpendulum",
];
const RAPIER_ENVIRONMENTS = new Set(["lander", "pusher", "pendulumswingup", "acrobotswingup", "acrobotswingupsparse", "pointmasseasy", "reachereasy", "reacherhard", "invertedpendulum"]);
const defaultLabLanes = (id) => RAPIER_ENVIRONMENTS.has(id) ? 64 : 256;
const DEFAULT_FEATURED_ENVIRONMENT = "cartpole";
const LEGACY_ENVIRONMENT_ALIASES = { mountaincarcontinuous: "mountaincar", landercontinuous: "lander" };
const featuredEnv = (id) => FEATURED_ENVIRONMENTS.includes(id);
function recoverEnvironment(id) {
  if (featuredEnv(id)) return { id, migrated: false };
  const alias = Object.hasOwn(LEGACY_ENVIRONMENT_ALIASES, id) ? LEGACY_ENVIRONMENT_ALIASES[id] : null;
  if (alias) return { id: alias, migrated: true, message: `Legacy ${ENV_INFO[id].title} link opened as ${ENV_INFO[alias].title}; environment-specific settings were reset.` };
  if (typeof id === "string" && id) return {
    id: DEFAULT_FEATURED_ENVIRONMENT,
    migrated: true,
    message: `${ENV_INFO[id]?.title || id} is unavailable in this featured demo; showing ${ENV_INFO[DEFAULT_FEATURED_ENVIRONMENT].title}. Environment-specific settings were reset.`,
  };
  return { id: DEFAULT_FEATURED_ENVIRONMENT, migrated: false };
}
const ENV_INFO = {
  cartpole: { title: "CartPole", action: "Discrete(2)", obs: 4, blurb: "Balance a pole on a cart by pushing left or right.", labels: ["cart pos", "cart vel", "pole ang", "pole vel"], map: ["gravity", "force_mag"] },
  mountaincar: { title: "MountainCar", action: "Discrete(3)", obs: 2, blurb: "An underpowered car must rock itself out of a valley.", labels: ["position", "velocity"], map: ["force", "gravity"] },
  acrobot: { title: "Acrobot", action: "Discrete(3)", obs: 6, blurb: "Swing a two-link arm above the bar using only the elbow.", labels: ["cos θ1", "sin θ1", "cos θ2", "sin θ2", "ω1", "ω2"], map: ["link_length_1", "link_mass_2"] },
  pendulum: { title: "Pendulum", action: "Box(-2, 2, (1,))", obs: 3, blurb: "Swing a pendulum upright and hold it there.", labels: ["cos θ", "sin θ", "ω"], map: ["mass", "length"], keys: { axes: [["ArrowRight", "ArrowLeft"]], hint: "← / → apply torque" } },
  flappy: { title: "Flappy", action: "Discrete(2)", obs: "1\u00d716\u00d716", frame: 16, blurb: "Flap through the gap in each pipe. The agent sees one 16 \u00d7 16 pixel frame.", map: ["gravity", "gap_half_height"], keys: { discrete: { ArrowUp: 1 }, idle: 0, hint: "↑ flaps" } },
  pointmass: { title: "PointMass", action: "Box(2,)", obs: 4, blurb: "Thrust a drifting point mass to the origin in two dimensions.", labels: ["x", "y", "vx", "vy"], map: ["drag", "reset_radius_high"], keys: { axes: [["ArrowLeft", "ArrowRight"], ["ArrowDown", "ArrowUp"]], hint: "arrow keys thrust in 2D" } },
  mountaincarcontinuous: { title: "MountainCarContinuous", action: "Box(-1, 1, (1,))", obs: 2, blurb: "Build momentum across the valley with continuous throttle.", labels: ["position", "velocity"], keys: { axes: [["ArrowLeft", "ArrowRight"]], hint: "← / → apply throttle" } },
  frozenlake: { title: "FrozenLake", action: "Discrete(4)", obs: 16, blurb: "Cross a slippery frozen lake and reach the goal without falling in a hole.", labels: Array.from({ length: 16 }, (_, i) => `tile ${i + 1}`), keys: { stepMode: true, discrete: { ArrowLeft: 0, ArrowDown: 1, ArrowRight: 2, ArrowUp: 3 }, idle: 0, hint: "arrows move once per press: ← / ↓ / → / ↑" } },
  cliffwalking: { title: "CliffWalking", action: "Discrete(4)", obs: 1, blurb: "Reach the goal along the cliff edge without falling.", labels: ["tile index"], map: ["step_reward", "cliff_reward"], keys: { stepMode: true, discrete: { ArrowUp: 0, ArrowRight: 1, ArrowDown: 2, ArrowLeft: 3 }, idle: 0, hint: "arrows move once per press: ↑ / → / ↓ / ←" } },
  taxi: { title: "Taxi", action: "Discrete(6)", obs: 4, blurb: "Navigate the taxi, pick up the passenger, and deliver them to the destination.", labels: ["row", "column", "passenger (4 aboard)", "destination"], map: ["step_reward", "illegal_reward"], keys: { stepMode: true, discrete: { ArrowDown: 0, ArrowUp: 1, ArrowRight: 2, ArrowLeft: 3, KeyP: 4, KeyD: 5 }, idle: 0, hint: "arrows drive · P pick up · D drop off (one action per press)" } },
  blackjack: { title: "Blackjack", action: "Discrete(2)", obs: 3, blurb: "Choose whether to stick or hit against the dealer.", labels: ["player sum", "dealer upcard", "usable ace"], keys: { stepMode: true, discrete: { Enter: 0, Space: 1 }, idle: 0, hint: "Enter sticks · Space hits (one action per press)" } },
  gridworld: { title: "GridWorld", action: "Discrete(4)", obs: "5 planes × 5 × 5", labels: Array.from({ length: 125 }, (_, i) => `${["wall", "hazard", "goal", "start", "agent"][Math.floor(i / 25)]} tile ${i % 25 + 1}`), blurb: "Navigate a small grid with walls, hazards, a goal, and a start tile.", map: ["slipperiness", "step_cost"], keys: { stepMode: true, discrete: { ArrowUp: 0, ArrowRight: 1, ArrowDown: 2, ArrowLeft: 3 }, idle: 0, hint: "arrows move once per press: ↑ / → / ↓ / ←" } },
  cartpoleswingup: { title: "CartPoleSwingUp", action: "Box(-1, 1, (1,))", obs: 5, blurb: "Swing a pole from hanging to upright with continuous cart force.", labels: ["cart pos", "cart vel", "cos θ", "sin θ", "pole vel"], keys: { axes: [["ArrowLeft", "ArrowRight"]], hint: "← / → apply cart force" } },
  cartpolebalance: { title: "Balance", action: "Box(-1, 1, (1,))", obs: 5, blurb: "Control Suite cartpole: balance with continuous force and a smooth reward.", labels: ["cart pos", "cos θ", "sin θ", "cart vel", "pole vel"], map: ["gravity", "gear"], keys: { axes: [["ArrowLeft", "ArrowRight"]], hint: "← / → apply cart force" } },
  cartpolebalancesparse: { title: "Balance Sparse", action: "Box(-1, 1, (1,))", obs: 5, blurb: "Control Suite cartpole: keep the pole upright and the cart centered for the sparse reward.", labels: ["cart pos", "cos θ", "sin θ", "cart vel", "pole vel"], map: ["gravity", "gear"], keys: { axes: [["ArrowLeft", "ArrowRight"]], hint: "← / → apply cart force" } },
  suiteswingup: { title: "Swingup", action: "Box(-1, 1, (1,))", obs: 5, blurb: "Control Suite cartpole: swing a hanging pole upright with continuous force and a smooth reward.", labels: ["cart pos", "cos θ", "sin θ", "cart vel", "pole vel"], map: ["gravity", "gear"], keys: { axes: [["ArrowLeft", "ArrowRight"]], hint: "← / → apply cart force" } },
  suiteswingupsparse: { title: "Swingup Sparse", action: "Box(-1, 1, (1,))", obs: 5, blurb: "Control Suite cartpole: swing the pole upright and center the cart for the sparse reward.", labels: ["cart pos", "cos θ", "sin θ", "cart vel", "pole vel"], map: ["gravity", "gear"], keys: { axes: [["ArrowLeft", "ArrowRight"]], hint: "← / → apply cart force" } },
  pendulumswingup: { title: "Pendulum Swingup", action: "Box(-1, 1, (1,))", obs: 3, blurb: "Swing the Control Suite pendulum upright with limited torque.", labels: ["cos θ", "sin θ", "ω"], keys: { axes: [["ArrowLeft", "ArrowRight"]], hint: "← / → apply torque" } },
  acrobotswingup: { title: "Acrobot Swingup", action: "Box(-1, 1, (1,))", obs: 6, blurb: "Pump the elbow to swing both Control Suite links toward the overhead target.", labels: ["sin upper", "sin lower", "cos upper", "cos lower", "shoulder ω", "elbow ω"], keys: { axes: [["ArrowLeft", "ArrowRight"]], hint: "← / → apply torque" } },
  acrobotswingupsparse: { title: "Acrobot Swingup Sparse", action: "Box(-1, 1, (1,))", obs: 6, blurb: "Swing both Control Suite links into the target for a sparse reward.", labels: ["sin upper", "sin lower", "cos upper", "cos lower", "shoulder ω", "elbow ω"], keys: { axes: [["ArrowLeft", "ArrowRight"]], hint: "← / → apply torque" } },
  pointmasseasy: { title: "Point Mass Easy", action: "Box(-1, 1, (2,))", obs: 4, blurb: "Bring the Control Suite point mass to rest at the origin.", labels: ["x", "y", "vx", "vy"], keys: { axes: [["ArrowLeft", "ArrowRight"], ["ArrowDown", "ArrowUp"]], hint: "arrows apply force in 2D" } },
  reachereasy: { title: "Reacher Easy", action: "Box(-1, 1, (2,))", obs: 6, blurb: "Move the Control Suite arm tip onto the large target.", labels: ["shoulder angle", "wrist angle", "target dx", "target dy", "shoulder ω", "wrist ω"], keys: { axes: [["ArrowLeft", "ArrowRight"], ["ArrowDown", "ArrowUp"]], hint: "arrows control shoulder and wrist" } },
  reacherhard: { title: "Reacher Hard", action: "Box(-1, 1, (2,))", obs: 6, blurb: "Hold the Control Suite arm tip on the smaller target.", labels: ["shoulder angle", "wrist angle", "target dx", "target dy", "shoulder ω", "wrist ω"], keys: { axes: [["ArrowLeft", "ArrowRight"], ["ArrowDown", "ArrowUp"]], hint: "arrows control shoulder and wrist" } },
  invertedpendulum: { title: "Inverted Pendulum", action: "Box(-3, 3, (1,))", obs: 4, blurb: "Keep the pole upright using continuous cart force.", labels: ["cart pos", "pole angle", "cart vel", "pole vel"], map: ["reset_noise_scale", "healthy_angle_bound"], keys: { axes: [["ArrowLeft", "ArrowRight"]], hint: "← / → apply cart force" } },
  lander: { title: "Lander", action: "Discrete(4)", obs: 9, blurb: "Land upright between the flags using the side thrusters and main engine.", labels: ["x", "height", "vx", "vy", "sin angle", "cos angle", "angular velocity", "left contact", "right contact"], keys: { discrete: { ArrowLeft: 1, ArrowUp: 2, ArrowRight: 3 }, idle: 0, hint: "← / → side thrusters · ↑ main engine" } },
  landercontinuous: { title: "LanderContinuous", action: "Box([0, 1] × [-1, 1], (2,))", obs: 9, blurb: "Land upright with continuous main throttle and torque.", labels: ["x", "height", "vx", "vy", "sin angle", "cos angle", "angular velocity", "left contact", "right contact"], keys: { axes: [["ArrowDown", "ArrowUp"], ["ArrowLeft", "ArrowRight"]], hint: "↑ / ↓ throttle · ← / → torque" } },
  reacher: { title: "Reacher", action: "Box(-1, 1, (2,))", obs: 14, blurb: "Move a two-joint arm tip to its target.", labels: ["link1 x", "link1 y", "link1 angle", "link1 vx", "link1 vy", "link1 omega", "link2 x", "link2 y", "link2 angle", "link2 vx", "link2 vy", "link2 omega", "target x", "target y"], keys: { axes: [["ArrowLeft", "ArrowRight"], ["ArrowDown", "ArrowUp"]], hint: "arrows control shoulder and elbow" } },
  pusher: { title: "Pusher", action: "Box(-1, 1, (2,))", obs: 10, blurb: "Push the puck toward the target using two-dimensional force.", labels: ["pusher x", "pusher y", "pusher vx", "pusher vy", "puck x", "puck y", "puck vx", "puck vy", "target x", "target y"], keys: { axes: [["ArrowLeft", "ArrowRight"], ["ArrowDown", "ArrowUp"]], hint: "arrows apply force in 2D" } },
};
// Parallel environments in the lab: a power of two from 1 to 2 ** LANE_EXP_MAX, the bridge's
// 16,384-lane swarm limit.
const LANE_EXP_MAX = 14;
const maxLanes = (id) => Number(wasm.maxLanes(id));
const isLanes = (n, id) => Number.isInteger(n) && n >= 1 && n <= maxLanes(id) && Number.isInteger(Math.log2(n));
// Overlay views draw at most this many copies; the grid always draws every copy.
const GHOST_DRAW_MAX = 1024;
// Real-time lab stepping stops after this much of a frame and falls behind real time instead.
const REALTIME_BUDGET_MS = 12;
const SHARE_URL_MAX_LENGTH = 24 * 1024;
// Who acts: wire values (share links, the bridge's `step`) and the labels shown for them.
const POLICY_LABELS = { heuristic: "Heuristic", rl: "RL policy", editable: "Editable network", random: "Random", manual: "You" };
const POLICY_HINTS = {
  heuristic: "A small hand-written control law for each environment, not a learned policy.",
  rl: "A neural-network policy. For environments without a shipped actor, this starts untrained.",
  editable: "A visitor-editable neural network. Its score does not represent the shipped RL policy.",
  random: "Uniformly random actions: a baseline for how hard the task is.",
  manual: "Arrow keys (or the buttons on the stage) drive every environment at once.",
};
// Share links from before the rename name the heuristic `controller` and the RL policy `pretrained`.
const LEGACY_POLICIES = { controller: "heuristic", pretrained: "rl", editable: "rl" };
const policyFromLink = (value) => (Object.hasOwn(LEGACY_POLICIES, value) ? LEGACY_POLICIES[value] : value);
// Oniro's algorithm family as the manifest names it, e.g. `ppo`.
const FAMILY_LABELS = { ppo: "PPO", reinforce: "REINFORCE", sac: "SAC", dqn: "DQN", q_learning: "Q-learning" };

// The bridge returns JSON only for environments with a shipped policy. Invalid metadata stays
// unavailable until the artifact can be described completely.
const PRETRAINED = new Map();
function readPretrainedInfo(id) {
  if (typeof wasm.pretrainedInfo !== "function") return null;
  try {
    const raw = wasm.pretrainedInfo(id);
    if (raw == null) return null;
    const info = typeof raw === "string" ? JSON.parse(raw) : raw;
    const provenance = info.provenance || info;
    const cost = info.cost || info;
    const get = (source, ...keys) => keys.map((key) => source[key]).find((value) => value !== undefined && value !== null);
    const heldOutReturn = get(provenance, "held_out_return", "heldOutReturn");
    const parameters = get(cost, "parameters", "parameter_count", "parameterCount");
    const bytes = get(cost, "bytes", "file_bytes", "fileBytes");
    const commit = get(provenance, "oniro_commit", "oniroCommit");
    if (heldOutReturn === undefined || parameters === undefined || bytes === undefined) return null;
    const family = typeof info.family === "string" ? info.family : null;
    return { heldOutReturn, parameters, bytes, family, commit: commit == null ? null : String(commit), manifest: info };
  } catch (err) {
    console.warn(`Ignoring RL policy metadata for ${id}:`, err);
    return null;
  }
}

// Who can act on `id`, in the order the page offers them: its shipped RL policy, its hand-written
// heuristic, then random actions. The curated nine retain their untrained network choices;
// newly bridged rows offer RL only when a shipped actor is available.
function policiesFor(id) {
  return [...(PRETRAINED.has(id) || CURATED_ENVIRONMENTS.includes(id) ? ["rl"] : []), ...(wasm.hasHeuristic(id) ? ["heuristic"] : []), "random"];
}
const defaultPolicy = (id) => PRETRAINED.has(id) ? "rl" : wasm.hasHeuristic(id) ? "heuristic" : "random";
// A choice someone made (a button, a share link) stands while `offered` includes it; otherwise the
// environment's default acts.
const choosePolicy = (choice, offered, fallback) => (offered.includes(choice) ? choice : fallback);
const runtimePolicy = (editor, id, choice) => {
  if (choice === "rl") return editor?.runtimePolicy() || (PRETRAINED.has(id) ? "rl" : "editable");
  return choice;
};

function formatPretrainedInfo(info) {
  const heldOut = Number(info.heldOutReturn);
  const params = Number(info.parameters);
  const bytes = Number(info.bytes);
  const returnText = Number.isFinite(heldOut) ? formatReturn(heldOut) : String(info.heldOutReturn);
  const paramsText = Number.isFinite(params) ? Math.trunc(params).toLocaleString("en-US") : String(info.parameters);
  const bytesText = Number.isFinite(bytes) ? Math.trunc(bytes).toLocaleString("en-US") : String(info.bytes);
  const commitText = info.commit ? info.commit.slice(0, 7) : "commit not recorded";
  const family = info.family ? `${FAMILY_LABELS[info.family] ?? info.family.toUpperCase()}, ` : "";
  return `RL policy (${family}trained with Oniro) · held-out return ${returnText} · ${paramsText} parameters · ${bytesText} bytes · Oniro ${commitText}.`;
}
const VIEW_HINTS = {
  grid: "Every environment in its own tile.",
  ghost: "All environments drawn on top of each other in one frame.",
  trails: "The overlay with fading trails of the past second.",
};
// Who steps the lab: the native Rust environments compiled into this page, or their CubeCL
// kernels on a WebGPU adapter. CubeCL's own CPU runtime compiles through LLVM and cannot run in a
// browser, so "CubeCL CPU" runs the same kernels on WebGPU's fallback adapter, a software
// implementation on the CPU. Both step slower than Rust in the browser, so the page offers only
// Rust for now; set CUBECL_OFFERED to bring back the simulator choice, its share links and its
// page checks.
const CUBECL_OFFERED = false;
const CUBECL_SIMULATORS = [
  ["cubecl-cpu", "CubeCL CPU"],
  ["cubecl-gpu", "CubeCL GPU"],
];
const SIMULATORS = [["rust", "Rust"], ...(CUBECL_OFFERED ? CUBECL_SIMULATORS : [])];
const SIM_LABEL = Object.fromEntries(SIMULATORS);
const SIM_HINTS = {
  rust: "The native Rust environments, compiled to WebAssembly and stepped on this page's main thread.",
  "cubecl-cpu": "The CubeCL kernels on WebGPU's fallback adapter, a software device on your CPU (CubeCL's own CPU runtime cannot run in a browser).",
  "cubecl-gpu": "The CubeCL kernels on your GPU through WebGPU, with every step read back to draw it.",
};
// Resident steps chained into one device operation (a round trip each): per frame at real time,
// per launch at max.
const RESIDENT_REPEAT_MAX = 8;
const RESIDENT_TURBO_REPEAT = 4;
// Lab speeds above this are "max": time-budgeted stepping instead of a real-time multiple.
const SPEED_REALTIME_MAX = 16;
// Below this many steps per second, frames are drawn between the last two steps, so a 5 Hz Acrobot
// moves at the display's rate instead of in visible jumps.
const SMOOTH_MAX_RATE = 30;
const TURBO_BUDGET_MS = 10;
// How long a refused parameter write stays reported on the lab stage.
const NOTICE_MS = 4000;
const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
// Phone widths (the CSS breakpoint that drops the nav links) open the map flat: a finger then
// scrolls past it and a tap pins a cell. Share links name their view, so they open as shared.
const PHONE = window.matchMedia("(max-width: 720px)").matches;
// `?still=N`: step the hero wall N frames (at most STILL_MAX), paint once and stop (deterministic
// captures).
const STILL_MAX = 2000;
const STILL_FRAMES = Math.min(STILL_MAX, Math.max(0, Math.floor(Number(new URLSearchParams(location.search).get("still")) || 0)));
// Each visit draws its own hero wall (layout, seeds and physics); a still capture keeps seed 0.
const WALL_SEED = STILL_FRAMES ? 0 : crypto.getRandomValues(new Uint32Array(1))[0];
// Cells per map axis, the same on both; the largest map, 128 x 128, is the bridge's 16,384-lane
// swarm limit.
const MAP_MIN_CELLS = 2;
const MAP_MAX_CELLS = 128;
const MAP_DEFAULT_CELLS = 64;
// Map links from before the resolution was configurable carry no `cells`; they were 32 x 32.
const MAP_LEGACY_CELLS = 32;
const defaultMapCells = (id) => RAPIER_ENVIRONMENTS.has(id) ? 8 : MAP_DEFAULT_CELLS;
// A map counts as scored once every cell has completed this many episodes; it then keeps
// refining at a quarter of the step budget.
const MAP_EPISODES = 3;
const MAP_BUDGET_MS = 8;
// Parameter sliders (the map's range ends and the lab's physics) reach this many default spans
// past either end of a field's randomization range, in this many positions.
const SLIDER_SPANS = 2;
const SLIDER_STEPS = 1000;

// Positions along a real-valued parameter's slider: linear, or geometric for log-scale fields.
const paramSlider = {
  // A field's randomization range widened by SLIDER_SPANS spans past either end (by factors of
  // high / low for log-scale fields), clamped to the field's domain.
  reach(field) {
    const [low, high] = [field.range_low, field.range_high];
    if (field.scale === "log") {
      const factor = (high / low) ** SLIDER_SPANS;
      return this.clamp(field, low / factor, high * factor);
    }
    return this.clamp(field, low - SLIDER_SPANS * (high - low), high + SLIDER_SPANS * (high - low));
  },

  clamp(field, low, high) {
    low = Math.max(low, field.domain_low);
    high = Math.min(high, field.domain_high);
    if (field.scale === "log" && low <= 0) low = Math.min(field.range_low, high / 100);
    return [low, high];
  },

  // Slider position (0 to SLIDER_STEPS) nearest `value`, and the value at a position. Inner
  // positions round to four significant digits; the two ends are exact.
  toPos(field, value) {
    const t = this.axisT(field, this.reach(field), value);
    return Math.round(Math.min(1, Math.max(0, t)) * SLIDER_STEPS);
  },

  fromPos(field, pos) {
    const [low, high] = this.reach(field);
    if (pos <= 0) return low;
    if (pos >= SLIDER_STEPS) return high;
    const t = pos / SLIDER_STEPS;
    return Number((field.scale === "log" ? low * (high / low) ** t : low + (high - low) * t).toPrecision(4));
  },

  // Position of `value` between `low` and `high` in [0, 1].
  axisT(field, [low, high], value) {
    return field.scale === "log" ? Math.log(value / low) / Math.log(high / low) : (value - low) / (high - low);
  },
};

// Whether `id` names one of the page's environments (not an inherited key such as `constructor`).
const isEnv = (id) => typeof id === "string" && Object.hasOwn(ENV_INFO, id);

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

// Index just past the end of the scene that starts at `off` in a `Swarm.scenes()` buffer.
function sceneEnd(buf, off) {
  const count = buf[off++];
  for (let p = 0; p < count; p++) {
    const tag = buf[off++];
    if (tag === 0) off += 9;
    else if (tag === 1) off += 7;
    else if (tag === 2) off += 8;
    else if (tag === 3) off += 5 + 2 * buf[off];
    else throw new Error(`unknown primitive tag ${tag}`);
  }
  return off;
}

// Whether two scenes hold the same primitives in the same order.
function sameShape(a, aOff, b, bOff) {
  const count = a[aOff++];
  if (count !== b[bOff++]) return false;
  for (let p = 0; p < count; p++) {
    const tag = a[aOff++];
    if (tag !== b[bOff++]) return false;
    if (tag === 3 && a[aOff] !== b[bOff]) return false;
    const len = tag === 0 ? 9 : tag === 1 ? 7 : tag === 2 ? 8 : 5 + 2 * a[aOff];
    aOff += len;
    bOff += len;
  }
  return true;
}

// Write into `out` the frame `t` of the way from `prev` to `cur`, two `Swarm.scenes()` buffers with
// the same lane count. A lane whose episode restarted (`fresh`) or whose primitives changed shows
// `cur`. A line turns about its start at a blended length, and a line start or circle that sits on
// an earlier line's end in both frames follows that end, so a jointed arm swings instead of
// shrinking through its chord. A rect whose centre jumps further than `RECT_JUMP` in one step (a
// Flappy pipe respawning on the right) shows `cur` instead of sweeping back across the frame.
const RECT_JUMP = 0.5;

function blendScenes(prev, cur, t, fresh, out) {
  const lanes = cur[0];
  out[0] = lanes;
  let p = 1;
  let c = 1;
  const ends = [];
  const lerp = (a, b) => a + (b - a) * t;
  // `follow` writes the blended point into `at`, a plain array so it keeps full precision.
  const at = [0, 0];
  const follow = (px, py, cx, cy) => {
    for (let i = 0; i < ends.length; i += 6) {
      if (ends[i] === px && ends[i + 1] === py && ends[i + 2] === cx && ends[i + 3] === cy) {
        at[0] = ends[i + 4];
        at[1] = ends[i + 5];
        return;
      }
    }
    at[0] = lerp(px, cx);
    at[1] = lerp(py, cy);
  };
  for (let lane = 0; lane < lanes; lane++) {
    const pEnd = sceneEnd(prev, p);
    const cEnd = sceneEnd(cur, c);
    if (!fresh || fresh[lane] !== 0 || !sameShape(prev, p, cur, c)) {
      out.set(cur.subarray(c, cEnd), c);
      p = pEnd;
      c = cEnd;
      continue;
    }
    ends.length = 0;
    const count = cur[c];
    out[c++] = count;
    p++;
    for (let k = 0; k < count; k++) {
      const tag = cur[c];
      out[c++] = tag;
      p++;
      let n = 0;
      if (tag === 0) {
        follow(prev[p], prev[p + 1], cur[c], cur[c + 1]);
        const x1 = at[0], y1 = at[1];
        const pdx = prev[p + 2] - prev[p], pdy = prev[p + 3] - prev[p + 1];
        const cdx = cur[c + 2] - cur[c], cdy = cur[c + 3] - cur[c + 1];
        const from = Math.atan2(pdy, pdx);
        let turn = Math.atan2(cdy, cdx) - from;
        turn -= 2 * Math.PI * Math.round(turn / (2 * Math.PI));
        const angle = from + turn * t;
        const len = lerp(Math.hypot(pdx, pdy), Math.hypot(cdx, cdy));
        const x2 = x1 + len * Math.cos(angle), y2 = y1 + len * Math.sin(angle);
        ends.push(prev[p + 2], prev[p + 3], cur[c + 2], cur[c + 3], x2, y2);
        out[c] = x1;
        out[c + 1] = y1;
        out[c + 2] = x2;
        out[c + 3] = y2;
        out[c + 4] = lerp(prev[p + 4], cur[c + 4]);
        n = 5;
      } else if (tag === 1) {
        follow(prev[p], prev[p + 1], cur[c], cur[c + 1]);
        out[c] = at[0];
        out[c + 1] = at[1];
        out[c + 2] = lerp(prev[p + 2], cur[c + 2]);
        n = 3;
      } else {
        const fields = tag === 2 ? 4 : 1 + 2 * cur[c];
        const jumped = tag === 2 && Math.max(Math.abs(cur[c] - prev[p]), Math.abs(cur[c + 1] - prev[p + 1])) > RECT_JUMP;
        out[c] = cur[c];
        for (let i = tag === 2 ? 0 : 1; i < fields; i++) out[c + i] = jumped ? cur[c + i] : lerp(prev[p + i], cur[c + i]);
        n = fields;
      }
      for (let i = n; i < n + 4; i++) out[c + i] = cur[c + i];
      p += n + 4;
      c += n + 4;
    }
  }
}

// Draws a slow swarm between its last two frames. Call `frame` once per display frame with the
// steps taken and the fraction of the next step already due; it returns the buffer to paint.
class Smoother {
  constructor() {
    this.buffers = [null, null];
    this.clear();
  }

  clear() {
    this.prev = null;
    this.last = null;
  }

  frame(swarm, lanes, steps, t, smooth) {
    if (!smooth || steps > 1) this.prev = null;
    else if (steps === 1) {
      this.prev = this.last;
      this.fresh = swarm.freshLanes(lanes);
    }
    // Frames alternate between two reused buffers, never overwriting the one `prev` holds.
    const slot = this.buffers[0] === this.prev ? 1 : 0;
    const cur = (this.buffers[slot] = swarm.scenesInto(lanes, this.buffers[slot]));
    this.last = cur;
    if (!this.prev || this.prev[0] !== cur[0]) return cur;
    if (!this.out || this.out.length < cur.length) this.out = new Float32Array(cur.length);
    blendScenes(this.prev, cur, Math.min(1, t), this.fresh, this.out);
    return this.out;
  }
}

// Canvas CSS sizes kept by a ResizeObserver: reading layout each frame, after the readouts were
// written, would force a synchronous layout per canvas.
const canvasSizes = new WeakMap();
const sizeObserver =
  typeof ResizeObserver === "function"
    ? new ResizeObserver((entries) => {
        for (const e of entries) {
          const box = e.borderBoxSize && e.borderBoxSize[0];
          canvasSizes.set(e.target, box ? [box.inlineSize, box.blockSize] : [e.contentRect.width, e.contentRect.height]);
        }
      })
    : null;

// Size a canvas to its CSS box at a capped device-pixel ratio; returns [width, height] in CSS px.
function fitCanvas(canvas, maxDpr = 2) {
  const dpr = Math.min(window.devicePixelRatio || 1, maxDpr);
  let size = sizeObserver && canvasSizes.get(canvas);
  if (!size) {
    const rect = canvas.getBoundingClientRect();
    size = [rect.width, rect.height];
    if (sizeObserver) {
      canvasSizes.set(canvas, size);
      sizeObserver.observe(canvas);
    }
  }
  const rect = { width: size[0], height: size[1] };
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

// The action argument of a step no manual policy takes.
const NO_ACTION = new Float32Array(0);

function stepSwarm(swarm, policy, action, repeat) {
  const before = swarm.totalSteps();
  swarm.step(policy, action, repeat);
  const after = swarm.totalSteps();
  counters.steps += after >= before ? after - before : after;
}

// Per-frame readouts write only text that changed, sparing the page a mutation per frame.
function setText(el, text) {
  if (el.textContent !== text) el.textContent = text;
}

function showPolicyNotice(section, message) {
  const node = document.getElementById(`${section}-policy-notice`);
  if (node) setText(node, message);
}

function formatCount(n) {
  if (n >= 1e9) return (n / 1e9).toFixed(2) + "B";
  if (n >= 1e6) return (n / 1e6).toFixed(2) + "M";
  if (n >= 1e4) return (n / 1e3).toFixed(1) + "k";
  return Math.round(n).toLocaleString("en-US");
}

// ---------------------------------------------------------------- hero wall

function makeWall() {
  const hero = document.querySelector(".hero");
  const canvas = document.getElementById("wall");
  const glow = document.getElementById("wall-glow");
  const fx = document.getElementById("wall-fx");
  const hint = document.getElementById("hero-hint");
  const ids = FEATURED_ENVIRONMENTS;
  let layout = null;
  let visible = true;
  // A mouse pointing at a cell outlines it and reads that copy's physics into the hint line.
  let hovered = -1;
  if (window.matchMedia("(hover: hover)").matches) hint.textContent += " Point at one to read it.";
  const idleHint = hint.textContent;
  hero.addEventListener("pointermove", (e) => {
    if (e.pointerType !== "mouse") return;
    // Both boxes are read before any style write, which would make the second read lay out again.
    const rect = hero.getBoundingClientRect();
    const box = canvas.getBoundingClientRect();
    hero.style.setProperty("--mx", `${e.clientX - rect.left}px`);
    hero.style.setProperty("--my", `${e.clientY - rect.top}px`);
    hero.classList.add("lit");
    // The text and its links sit over the wall; pointing at them reads nothing.
    point(e.target.closest(".hero-copy") ? -1 : cellAt(e.clientX - box.left, e.clientY - box.top, box));
  });
  hero.addEventListener("pointerleave", () => {
    hero.classList.remove("lit");
    point(-1);
  });
  new IntersectionObserver((entries) => {
    visible = entries.some((e) => e.isIntersecting);
  }).observe(canvas);

  function cellAt(x, y, box) {
    const c = Math.floor((x / box.width) * layout.cols);
    const r = Math.floor((y / box.height) * layout.rows);
    return c >= 0 && r >= 0 && c < layout.cols && r < layout.rows ? r * layout.cols + c : -1;
  }

  function point(index) {
    if (index === hovered) return;
    hovered = index;
    const [w, h, ctx] = fitCanvas(fx, 1.5);
    ctx.clearRect(0, 0, w, h);
    if (index < 0) {
      hint.textContent = idleHint;
      return;
    }
    const cell = layout.cells[index];
    const cellW = w / layout.cols;
    const cellH = h / layout.rows;
    ctx.strokeStyle = "rgba(69,214,255,0.75)";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.roundRect(cell.c * cellW + 4, cell.r * cellH + 4, cellW - 8, cellH - 8, 8);
    ctx.stroke();
    const id = ids[cell.env];
    const swarm = layout.swarms[cell.env];
    const info = ENV_INFO[id] || { title: id };
    const names = Array.isArray(info.map) && info.map.length === 2 ? info.map : [];
    const params = names.map((name) => swarm.laneParam(cell.lane, name));
    const values = params.every(Number.isFinite) ? names.map((name, i) => `${name} ${formatParam(params[i])}`) : [];
    hint.textContent = [`${info.title || id}, environment ${cell.lane + 1} of ${swarm.lanes()}`, ...values].join(" · ");
  }

  function build() {
    const rect = canvas.getBoundingClientRect();
    const cols = Math.max(4, Math.min(14, Math.round(rect.width / 150)));
    const cellW = rect.width / cols;
    const rows = Math.max(3, Math.ceil(rect.height / (cellW * 0.62)));
    const cells = [];
    const perEnv = ids.map(() => 0);
    // A hash of the visit's seed mixes environments across the wall; no cell repeats its left or
    // upper neighbor.
    const grid = [];
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        let h = Math.imul((r * 73856093) ^ (c * 19349663) ^ WALL_SEED, 0x9e3779b1) >>> 0;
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
      const swarm = new wasm.Swarm(id, perEnv[i], (WALL_SEED + 1000 + i * 97) >>> 0);
      swarm.randomize(0.55, 0);
      return swarm;
    });
    const aspects = swarms.map((swarm) => (swarm ? swarm.aspectRatio() : 1));
    // Each swarm's frames are written into the same buffer every tick.
    layout = { cols, rows, cells, swarms, aspects, scenes: swarms.map(() => null), width: rect.width };
    // A rebuilt wall drops its outline and readout (-2 forces the redraw).
    hovered = -2;
    point(-1);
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
  function tick() {
    if (!visible || paused) return;
    frame++;
    if (reducedMotion && frame % 6 !== 0) return;
    const [w, h, ctx] = fitCanvas(canvas, 1.5);
    ctx.clearRect(0, 0, w, h);
    const cellW = w / layout.cols;
    const cellH = h / layout.rows;
    const packed = layout.swarms.map((swarm, index) => {
      if (!swarm) return null;
      stepSwarm(swarm, defaultPolicy(ids[index]), NO_ACTION, 1);
      const buf = (layout.scenes[index] = swarm.scenesInto(swarm.lanes(), layout.scenes[index]));
      // Offsets of each lane's scene in the packed buffer.
      const offsets = [];
      let off = 1;
      for (let lane = 0; lane < buf[0]; lane++) {
        offsets.push(off);
        off = sceneEnd(buf, off);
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
  }

  // Read-only handle for the headless site check.
  window.__wall = {
    seed: WALL_SEED,
    layout: () => layout.cells.map((cell) => cell.env).join(""),
    grid: () => ({ cols: layout.cols, rows: layout.rows }),
  };
  return tick;
}

// ---------------------------------------------------------------- catalog cards

function makeCards() {
  const host = document.getElementById("cards");
  const cards = FEATURED_ENVIRONMENTS.map((id, i) => {
    const info = ENV_INFO[id];
    const el = document.createElement("article");
    el.className = "card";
    el.innerHTML = `
      <div class="card-stage"><canvas role="img" aria-label="${info.title} live view"></canvas>
        <span class="card-return" title="Current episode return">0</span></div>
      <div class="card-body">
        <div class="row-between"><h3>${info.title}</h3>
          <button class="toggle" type="button" aria-pressed="false"></button></div>
        <code class="id"></code>
        <p>${info.blurb}</p>
        <div class="tags"><span>${info.action}</span><span>obs ${info.obs}</span><span class="fps"></span></div>
        <button class="btn small ghost open" type="button">Open in the lab &rarr;</button>
      </div>`;
    host.appendChild(el);
    const swarm = new wasm.Swarm(id, 1, 7 + i);
    const pretrained = PRETRAINED.get(id) || null;
    const policies = policiesFor(id);
    el.querySelector(".id").textContent = swarm.envId();
    el.querySelector(".fps").textContent = `${swarm.renderFps()} Hz`;
    const state = {
      id,
      el,
      swarm,
      canvas: el.querySelector("canvas"),
      returnEl: el.querySelector(".card-return"),
      aspect: swarm.aspectRatio(),
      fps: swarm.renderFps() || 50,
      policy: defaultPolicy(id),
      visible: false,
      acc: 0,
      smoother: new Smoother(),
      policies,
    };
    const toggle = el.querySelector(".toggle");
    const named = { rl: "the RL policy", heuristic: "the heuristic", random: "random actions" };
    const choices = new Intl.ListFormat("en", { type: "conjunction" }).format(policies.map((v) => named[v]));
    const showPolicy = () => {
      toggle.dataset.policy = state.policy;
      toggle.textContent = POLICY_LABELS[state.policy] || state.policy;
      toggle.setAttribute("aria-pressed", String(state.policy !== defaultPolicy(id)));
      toggle.title = state.policy === "rl"
        ? (pretrained ? formatPretrainedInfo(pretrained) : "Untrained editable network; no trained-policy score is available.")
        : policies.length > 1 ? `Switch between ${choices}` : "Random actions";
    };
    showPolicy();
    toggle.addEventListener("click", () => {
      state.policy = policies[(policies.indexOf(state.policy) + 1) % policies.length];
      showPolicy();
      swarm.clearPolicyReturns();
      state.smoother.clear();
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
      if (steps > 0) stepSwarm(card.swarm, runtimePolicy(null, card.id, card.policy), NO_ACTION, steps);
      const [w, h, ctx] = fitCanvas(card.canvas);
      ctx.clearRect(0, 0, w, h);
      const buf = card.smoother.frame(card.swarm, 1, steps, card.acc, card.fps <= SMOOTH_MAX_RATE);
      paintScene(ctx, buf, 1, letterbox(0, 0, w, h, card.aspect, 8), 1);
      setText(card.returnEl, card.swarm.episodeReturn(0).toFixed(1));
    }
  };
}

// ---------------------------------------------------------------- vector lab

const KEYMAP = {
  cartpole: { discrete: { ArrowLeft: 0, ArrowRight: 1 }, idle: "alternate", hint: "← / → push the cart" },
  mountaincar: { discrete: { ArrowLeft: 0, ArrowRight: 2 }, idle: 1, hint: "← / → accelerate" },
  acrobot: { discrete: { ArrowLeft: 0, ArrowRight: 2 }, idle: 1, hint: "← / → torque the elbow" },
  ...Object.fromEntries(Object.entries(ENV_INFO).filter(([, info]) => info.keys).map(([id, info]) => [id, info.keys])),
};

// Accessible names describe the action the user chooses, including the particular Box axis.
const KEY_ACTION_LABELS = {
  cartpole: { ArrowLeft: "Push cart left", ArrowRight: "Push cart right" },
  mountaincar: { ArrowLeft: "Accelerate left", ArrowRight: "Accelerate right" },
  acrobot: { ArrowLeft: "Apply negative elbow torque", ArrowRight: "Apply positive elbow torque" },
  pendulum: { ArrowRight: "Apply negative pendulum torque", ArrowLeft: "Apply positive pendulum torque" },
  flappy: { ArrowUp: "Flap" },
  pointmass: { ArrowLeft: "Thrust left", ArrowRight: "Thrust right", ArrowDown: "Thrust down", ArrowUp: "Thrust up" },
  mountaincarcontinuous: { ArrowLeft: "Apply negative throttle", ArrowRight: "Apply positive throttle" },
  frozenlake: { ArrowLeft: "Move left (action 0)", ArrowDown: "Move down (action 1)", ArrowRight: "Move right (action 2)", ArrowUp: "Move up (action 3)" },
  cliffwalking: { ArrowUp: "Move up (action 0)", ArrowRight: "Move right (action 1)", ArrowDown: "Move down (action 2)", ArrowLeft: "Move left (action 3)" },
  taxi: { ArrowDown: "Drive south (action 0)", ArrowUp: "Drive north (action 1)", ArrowRight: "Drive east (action 2)", ArrowLeft: "Drive west (action 3)", KeyP: "Pick up passenger (action 4)", KeyD: "Drop off passenger (action 5)" },
  blackjack: { Enter: "Stick (action 0)", Space: "Hit (action 1)" },
  gridworld: { ArrowUp: "Move up (action 0)", ArrowRight: "Move right (action 1)", ArrowDown: "Move down (action 2)", ArrowLeft: "Move left (action 3)" },
  cartpolebalance: { ArrowLeft: "Apply negative cart force", ArrowRight: "Apply positive cart force" },
  cartpolebalancesparse: { ArrowLeft: "Apply negative cart force", ArrowRight: "Apply positive cart force" },
  suiteswingup: { ArrowLeft: "Apply negative cart force", ArrowRight: "Apply positive cart force" },
  suiteswingupsparse: { ArrowLeft: "Apply negative cart force", ArrowRight: "Apply positive cart force" },
  cartpoleswingup: { ArrowLeft: "Apply negative cart force", ArrowRight: "Apply positive cart force" },
  lander: { ArrowLeft: "Fire left torque engine (action 1)", ArrowUp: "Fire main engine (action 2)", ArrowRight: "Fire right torque engine (action 3)" },
  landercontinuous: { ArrowDown: "Set throttle to zero", ArrowUp: "Set throttle to one", ArrowLeft: "Apply negative torque", ArrowRight: "Apply positive torque" },
  reacher: { ArrowLeft: "Apply negative shoulder control", ArrowRight: "Apply positive shoulder control", ArrowDown: "Apply negative elbow control", ArrowUp: "Apply positive elbow control" },
  pusher: { ArrowLeft: "Apply negative x force", ArrowRight: "Apply positive x force", ArrowDown: "Apply negative y force", ArrowUp: "Apply positive y force" },
};

const errorText = (err) => String(err && err.message ? err.message : err);

// The WebGPU adapters this browser offers, kept by no one: `{ gpu, cpu }`, each `{ label }` or
// `{ reason }` saying why that simulator is off. Never rejects.
async function probeAdapters() {
  if (!navigator.gpu) {
    const reason = window.isSecureContext ? "this browser offers no WebGPU" : "WebGPU needs a secure (https) page";
    return { gpu: { reason }, cpu: { reason } };
  }
  // Chromium can answer a request made while its GPU process is still starting with null,
  // so one null is asked again before the adapter is declared missing.
  const request = async (options) => (await navigator.gpu.requestAdapter(options)) || navigator.gpu.requestAdapter(options);
  const describe = async (options) => {
    try {
      const adapter = await request(options);
      if (!adapter) return null;
      const info = adapter.info || {};
      const label = [info.vendor, info.architecture, info.device, info.description].filter(Boolean).join(" ");
      // The resident simulator's own test (src/software_adapter.rs): the fallback flag or a software name.
      return { label, software: wasm.isSoftwareAdapter(label, Boolean(info.isFallbackAdapter ?? adapter.isFallbackAdapter)) };
    } catch {
      return null;
    }
  };
  const [gpu, cpu] = await Promise.all([describe({ powerPreference: "high-performance" }), describe({ forceFallbackAdapter: true })]);
  return {
    gpu: !gpu ? { reason: "the browser offers no WebGPU adapter" } : gpu.software ? { reason: "the browser's only WebGPU adapter is software; choose CubeCL CPU" } : gpu,
    cpu: cpu || { reason: "the browser offers no WebGPU fallback (software) adapter" },
  };
}

const lab = {
  swarm: null,
  // 256 Pendulums fill a square 16 x 16 grid; at 50% variation each copy's physics is drawn from
  // half the randomization range around the defaults.
  env: "pendulum",
  lanes: 256,
  // Who acts: `policyChoice` is the visitor's choice (null for none) and `policy` the one in effect.
  policy: null,
  policyChoice: null,
  policyEditor: null,
  view: "grid",
  sim: "rust",
  speed: 1,
  spread: 0.5,
  acc: 0,
  smoother: new Smoother(),
  keys: new Set(),
  keyboardKeys: new Set(),
  pointerKeys: new Map(),
  buttonKeys: new Map(),
  manualQueue: [],
  flip: 0,
  visible: false,
  // Paused, the lab takes only the steps "Step once" asks for.
  held: false,
  pending: 0,
  // A failed step stops the lab until the next rebuild; a refused parameter write is only
  // reported, for NOTICE_MS, and the lab keeps running on its previous value.
  error: null,
  notice: null,
  noticeUntil: 0,
  recoveryNotice: null,
  // Share-link state: the (spread, roll) pair that drew the lanes, then explicit writes.
  appliedSpread: 0.5,
  roll: 0,
  overrides: {},
  // A CubeCL swarm takes one device operation at a time. While one is in flight (or the swarm is
  // still being created) later operations wait in `queue`, and parameter writes waiting there
  // read back from `queuedParams`. `generation` changes with every rebuild, so work started for
  // an earlier swarm lands nowhere.
  resident: false,
  busy: false,
  queue: [],
  queuedParams: {},
  generation: 0,
  // Steps landed since the last frame: per lane, for the smoother, and in total, for the rate.
  landed: 0,
  stepsLanded: 0,
  adapters: null,
  probing: null,

  // Headless site checks read the same manifest metadata that controls policy availability.
  pretrainedPolicies() {
    return Object.fromEntries([...PRETRAINED].map(([id, info]) => [id, info.manifest]));
  },

  init() {
    this.policyEditor = new PolicyEditor(document.getElementById("lab-policy-editor"), {
      onChange: () => {
        this.policyChanged();
        share.touch("lab");
      },
      onNotice: (message) => setText(document.getElementById("lab-policy-notice"), message),
    });
    const envSel = document.getElementById("lab-env");
    for (const id of FEATURED_ENVIRONMENTS) {
      const opt = document.createElement("option");
      opt.value = id;
      opt.textContent = ENV_INFO[id].title;
      envSel.appendChild(opt);
    }
    envSel.value = this.env;
    envSel.addEventListener("change", () => this.select(envSel.value));
    // Dragging only relabels the slider; the lab rebuilds once it is released.
    const lanesInput = document.getElementById("lab-lanes");
    this.syncLaneLimit();
    lanesInput.addEventListener("input", () => this.showLanes(2 ** Number(lanesInput.value)));
    lanesInput.addEventListener("change", () => {
      this.lanes = Math.min(maxLanes(this.env), 2 ** Number(lanesInput.value));
      this.rebuild();
      share.touch("lab");
    });
    this.updatePolicyChoices();
    this.simSeg = segmented("lab-sim", SIMULATORS, this.sim, (v) => {
      // The new simulator keeps the copies' physics: the same draw and the same explicit writes.
      const state = Object.fromEntries(Object.entries(this.state()).map(([key, value]) => [key, String(value)]));
      this.apply({ ...state, sim: v });
      share.touch("lab");
    });
    // With Rust alone there is nothing to choose and no adapter to look for.
    document.getElementById("lab-sim").closest(".field").hidden = SIMULATORS.length === 1;
    for (const [value] of SIMULATORS.slice(1)) this.simSeg.enable(value, false, "Checking for WebGPU\u2026");
    this.probing = SIMULATORS.length === 1 ? null : probeAdapters().then((adapters) => {
      this.adapters = adapters;
      for (const [value] of SIMULATORS.slice(1)) {
        const reason = this.unavailable(value);
        this.simSeg.enable(value, !reason, reason ? `Unavailable: ${reason}` : SIM_HINTS[value]);
      }
      this.showSim();
    });
    this.viewSeg = segmented("lab-view", [["grid", "Grid"], ["ghost", "Overlay"], ["trails", "Long exposure"]], this.view, (v) => {
      this.view = v;
      this.showHints();
      share.touch("lab");
    });
    const speed = document.getElementById("lab-speed");
    speed.addEventListener("input", () => {
      this.setSpeed(Number(speed.value));
      share.touch("lab");
    });
    // Moving the variation redraws the copies from the current roll, so the slider, the copies
    // and a share link always agree.
    const spread = document.getElementById("lab-spread");
    this.setSpread(this.spread);
    spread.addEventListener("input", () => {
      this.setSpread(Number(spread.value) / 100);
      this.draw(this.spread, this.roll);
      this.renderParams(this.appliedSpread > 0);
      share.touch("lab");
    });
    document.getElementById("lab-randomize").addEventListener("click", () => {
      this.draw(this.spread, this.roll + 1);
      this.renderParams(this.appliedSpread > 0);
      share.touch("lab");
    });
    const pause = document.getElementById("lab-pause");
    const once = document.getElementById("lab-once");
    pause.addEventListener("click", () => {
      this.held = !this.held;
      this.pending = 0;
      this.acc = 0;
      pause.textContent = this.held ? "Resume" : "Pause";
      pause.setAttribute("aria-pressed", String(this.held));
      this.syncStepButton();
    });
    once.addEventListener("click", () => {
      if (!this.held) return;
      if (this.policy === "manual" && KEYMAP[this.env].stepMode && this.manualQueue.length === 0) return;
      this.pending++;
      this.syncStepButton();
    });
    document.getElementById("lab-defaults").addEventListener("click", () => {
      this.draw(0, 0);
      this.renderParams(false);
      share.touch("lab");
    });
    const canvas = document.getElementById("lab-canvas");
    // Arrow keys drive the copies unless a control that uses them (a slider, a menu, a radio group,
    // the code tabs, the map) has focus.
    // Only the keys this environment uses are taken, so the others still scroll the page.
    const keyTarget = (e) => {
      if (this.policy !== "manual" || !this.visible || e.altKey || e.ctrlKey || e.metaKey || !this.uses(e.code) || !(e.target instanceof Element)) return false;
      const target = e.target;
      const activation = ["Enter", "Space"].includes(e.code) && target.closest("button, a, [role=button]");
      return !activation && !target.closest("input, select, textarea, [contenteditable], [role=radio], [role=tab], #map-canvas");
    };
    window.addEventListener("keydown", (e) => {
      if (this.policy === "manual" && e.code === "Enter" && e.repeat && e.target instanceof Element && e.target.closest("#lab-keys button[data-action]")) {
        e.preventDefault();
        return;
      }
      if (!keyTarget(e)) return;
      if (KEYMAP[this.env].stepMode) {
        e.preventDefault();
        if (e.repeat) return;
        this.manualQueue.push(e.code);
        this.syncStepButton();
        return;
      }
      e.preventDefault();
      this.keyboardKeys.add(e.code);
      this.syncManualKeys();
    });
    window.addEventListener("keyup", (e) => {
      this.keyboardKeys.delete(e.code);
      this.syncManualKeys();
    });
    window.addEventListener("blur", () => this.clearManualKeys());
    new IntersectionObserver((entries) => {
      this.visible = entries.some((e) => e.isIntersecting);
    }).observe(canvas);
    this.rebuild();
  },

  uses(key) {
    const keys = KEYMAP[this.env];
    return keys.axes ? keys.axes.some((axis) => axis.includes(key)) : Object.hasOwn(keys.discrete, key);
  },

  syncManualKeys() {
    this.keys.clear();
    for (const key of this.keyboardKeys) this.keys.add(key);
    for (const key of this.pointerKeys.values()) this.keys.add(key);
    for (const owner of this.buttonKeys.values()) this.keys.add(owner.key);
  },

  clearManualKeys() {
    this.keyboardKeys.clear();
    this.pointerKeys.clear();
    this.buttonKeys.clear();
    this.keys.clear();
  },

  select(id) {
    const previousEnv = this.env;
    this.env = id;
    if (this.lanes === defaultLabLanes(previousEnv)) this.lanes = defaultLabLanes(id);
    this.recoveryNotice = null;
    this.manualQueue.length = 0;
    document.getElementById("lab-env").value = id;
    this.syncLaneLimit();
    this.updatePolicyChoices();
    this.rebuild();
    share.touch("lab");
  },

  runtimePolicy() {
    return runtimePolicy(this.policyEditor, this.env, this.policy);
  },

  policyChanged() {
    this.showHints();
    if (!this.swarm) return;
    const generation = this.generation;
    this.device(() => {
      if (generation !== this.generation || !this.swarm) return;
      this.swarm.clearPolicyReturns();
      this.renderStats();
    });
  },

  switchPolicy(policy) {
    if (policy === this.policy) return;
    this.policy = this.policyChoice = policy;
    this.policyEditor?.setPolicy(policy);
    document.getElementById("lab-policy-details").hidden = !["rl", "heuristic"].includes(policy);
    this.policyChanged();
    this.manualQueue.length = 0;
    this.pending = 0;
    this.showKeys();
    this.showHints();
    this.syncStepButton();
    if (policy === "manual") document.getElementById("lab-canvas").focus({ preventScroll: true });
    share.touch("lab");
  },

  setSpeed(value) {
    this.speed = Math.min(SPEED_REALTIME_MAX + 1, Math.max(1, Math.round(value) || 1));
    this.turboRate = 0;
    this.asked = 0;
    this.done = 0;
    document.getElementById("lab-speed").value = String(this.speed);
    document.getElementById("lab-speed-out").textContent = this.speed > SPEED_REALTIME_MAX ? "max, as fast as the simulator allows" : `${this.speed}× real time`;
  },

  showLanes(n) {
    const input = document.getElementById("lab-lanes");
    input.value = String(Math.log2(n));
    input.setAttribute("aria-valuetext", `${n.toLocaleString("en-US")} ${n > 1 ? "environments" : "environment"}`);
    document.getElementById("lab-lanes-out").textContent = n.toLocaleString("en-US");
  },

  syncLaneLimit() {
    const input = document.getElementById("lab-lanes");
    const exponent = Math.floor(Math.log2(maxLanes(this.env)));
    input.max = String(Math.min(LANE_EXP_MAX, exponent));
    const allowed = 2 ** Number(input.max);
    this.lanes = Math.min(this.lanes, allowed);
    this.showLanes(this.lanes);
  },

  syncStepButton() {
    const needsAction = this.policy === "manual" && KEYMAP[this.env].stepMode;
    document.getElementById("lab-once").disabled = !this.held || this.pending > 0 || (needsAction && this.manualQueue.length === 0);
  },

  setSpread(value) {
    this.spread = Math.min(1, Math.max(0, Number.isFinite(value) ? value : 0.5));
    const percent = Math.round(this.spread * 100);
    document.getElementById("lab-spread").value = String(percent);
    document.getElementById("lab-spread-out").textContent = `${percent}%`;
  },

  // Draw every lane's parameters from `(spread, roll)`; explicit writes are discarded. A single
  // copy always runs the defaults, so the page and its share link agree. A failed draw stops the
  // lab like a failed step, and a successful one does not restart a stopped lab.
  // A draw waiting for a CubeCL swarm records itself when it runs, after the writes queued before
  // it, and then redraws the parameter panel.
  draw(spread, roll) {
    const applied = this.lanes > 1 ? spread : 0;
    this.manualQueue.length = 0;
    this.pending = 0;
    this.syncStepButton();
    this.device((late) => {
      this.appliedSpread = applied;
      this.roll = roll;
      this.overrides = {};
      try {
        this.swarm.randomize(applied, roll);
      } catch (err) {
        this.error = errorText(err);
      }
      this.showHints();
      if (late) this.renderParams(this.appliedSpread > 0);
    });
  },

  // Everything needed to rebuild this exact setup: lane seeds are fixed and draws are indexed.
  state() {
    const state = { env: this.env, lanes: this.lanes, policy: this.policy, view: this.view, speed: this.speed };
    const policyState = this.policyEditor?.state();
    if (policyState) state.pc = policyState;
    if (this.sim !== "rust") state.sim = this.sim;
    state.spread = Math.round(this.appliedSpread * 100);
    if (this.roll) state.roll = this.roll;
    for (const [name, value] of Object.entries(this.overrides)) state[`p.${name}`] = value;
    return state;
  },

  apply(state) {
    const recovered = state.env === undefined ? { id: this.env, migrated: false } : recoverEnvironment(state.env);
    this.env = recovered.id;
    showPolicyNotice("lab", "");
    this.policyEditor?.loadState(recovered.migrated ? undefined : state.pc, this.env);
    this.recoveryNotice = recovered.message || null;
    if (recovered.migrated) showPolicyNotice("lab", `${recovered.message} Policy settings were reset.`);
    if (recovered.migrated) this.notice = null;
    const lanes = state.lanes === undefined ? defaultLabLanes(this.env) : Number(state.lanes);
    if (isLanes(lanes, this.env)) this.lanes = lanes;
    else this.lanes = Math.min(this.lanes, maxLanes(this.env));
    this.syncLaneLimit();
    const policy = policyFromLink(state.policy);
    this.policyChoice = ["rl", "heuristic", "random", "manual"].includes(policy) ? policy : null;
    this.updatePolicyChoices();
    if (["grid", "ghost", "trails"].includes(state.view)) this.view = state.view;
    // A link without `sim` is a Rust one: `state()` names only the CubeCL simulators. A link
    // naming a CubeCL simulator the page does not offer opens on Rust and says so below.
    this.sim = Object.hasOwn(SIM_LABEL, state.sim) ? state.sim : "rust";
    if (state.speed !== undefined) this.setSpeed(Number(state.speed));
    if (state.spread !== undefined) this.setSpread(Number(state.spread) / 100);
    document.getElementById("lab-env").value = this.env;
    this.policySeg.set(this.policy);
    this.viewSeg.set(this.view);
    this.simSeg.set(this.sim);
    this.rebuild();
    const hidden = CUBECL_SIMULATORS.find(([value]) => value === state.sim && !Object.hasOwn(SIM_LABEL, value));
    if (hidden) this.refuse(hidden[1], "not offered on this page; running Rust instead");
    const roll = Math.floor(Number(state.roll) || 0);
    if (roll > 0 && roll < 2 ** 32) this.draw(this.spread, roll);
    // A value the environment refuses is skipped and reported; the rest of the link still applies.
    // A blank value (`p.drag=`) is refused, not read as 0.
    for (const [key, value] of Object.entries(state)) {
      if (!key.startsWith("p.")) continue;
      if (recovered.migrated) continue;
      if (value.trim() === "") this.refuse(key.slice(2), "no value given");
      else this.writeParam(key.slice(2), Number(value));
    }
    this.renderParams(this.appliedSpread > 0);
    this.showKeys();
    this.showHints();
  },

  // The Rust swarm is built at once; a CubeCL swarm connects to its adapter first, and the work
  // asked of it meanwhile (this draw, a share link's writes) waits in the queue. A CubeCL swarm
  // that cannot start is reported and replaced by the Rust one, which then runs that work.
  rebuild() {
    const generation = ++this.generation;
    this.policyEditor?.bind(null, this.env, this.policy);
    if (this.swarm) this.swarm.free();
    this.swarm = null;
    this.resident = false;
    this.busy = true;
    this.queue = [];
    this.queuedParams = {};
    this.showLanes(this.lanes);
    this.error = null;
    this.acc = 0;
    this.pending = 0;
    this.asked = 0;
    this.done = 0;
    this.landed = 0;
    this.stepsLanded = 0;
    this.smoother.clear();
    this.manualQueue.length = 0;
    this.clearManualKeys();
    this.showId();
    this.draw(this.spread, 0);
    this.renderParams(this.appliedSpread > 0);
    this.showKeys();
    this.showHints();
    this.syncStepButton();
    if (this.sim === "rust") {
      try {
        this.adopt(new wasm.Swarm(this.env, this.lanes, 42));
      } catch (err) {
        this.buildFailed(err);
      }
      return;
    }
    const sim = this.sim;
    setText(document.getElementById("lab-rate"), `connecting to ${SIM_LABEL[sim]}\u2026`);
    this.showSim();
    Promise.resolve(this.probing)
      .then(() => {
        // A newer rebuild owns the lab now; connecting for this one would only race it.
        if (generation !== this.generation) return null;
        const reason = this.unavailable(sim);
        if (reason) throw new Error(reason);
        return wasm.Swarm.create(this.env, this.lanes, 42, sim);
      })
      .then(
        (swarm) => {
          if (generation === this.generation) this.adopt(swarm);
          else if (swarm) swarm.free();
        },
        (err) => {
          if (generation !== this.generation) return;
          this.refuse(SIM_LABEL[sim], `${errorText(err)}; running Rust instead`);
          this.sim = "rust";
          this.simSeg.set(this.sim);
          this.showId();
          try {
            this.adopt(new wasm.Swarm(this.env, this.lanes, 42));
          } catch (fallbackError) {
            this.buildFailed(fallbackError);
          }
          share.touch("lab");
        },
      );
  },

  buildFailed(err) {
    this.swarm = null;
    this.busy = false;
    this.resident = false;
    this.error = errorText(err);
    this.queue = [];
    this.queuedParams = {};
    const message = `Could not create ${this.lanes.toLocaleString("en-US")} ${this.env} environments: ${this.error}. Change environment or lane count to retry.`;
    setText(document.getElementById("lab-rate"), "stopped · environment creation failed");
    setText(document.getElementById("lab-status"), message);
    setText(document.getElementById("lab-id"), `${ENV_INFO[this.env].title} · ${this.lanes.toLocaleString("en-US")} environments · stopped`);
  },

  // Start running `swarm`, then the work that waited for it.
  adopt(swarm) {
    this.swarm = swarm;
    this.policyEditor?.bind(swarm, this.env, this.policy);
    this.resident = swarm.simulator() !== "rust";
    this.aspect = swarm.aspectRatio();
    this.fps = swarm.renderFps() || 50;
    this.busy = false;
    this.drain();
    this.renderParams(this.appliedSpread > 0);
    this.showSim();
  },

  // Why `sim` cannot run here, or null when it can (or the WebGPU check has not finished).
  unavailable(sim) {
    if (sim === "rust" || !this.adapters) return null;
    return this.adapters[sim === "cubecl-gpu" ? "gpu" : "cpu"].reason || null;
  },

  showId() {
    const count = `${this.lanes.toLocaleString("en-US")} ${this.lanes > 1 ? "environments" : "environment"}`;
    const sim = SIMULATORS.length > 1 ? ` · ${SIM_LABEL[this.sim]}` : "";
    document.getElementById("lab-id").textContent = `${ENV_INFO[this.env].title} · ${count}${sim}`;
  },

  // The simulator's description and, for CubeCL, the adapter it runs on. A software adapter is
  // named as such: its speed says nothing about a GPU.
  showSim() {
    let text = SIM_HINTS[this.sim];
    if (this.sim !== "rust") {
      const probed = this.adapters && this.adapters[this.sim === "cubecl-gpu" ? "gpu" : "cpu"];
      const label = (this.resident && this.swarm.adapterLabel()) || (probed && probed.label) || "";
      const software = this.sim === "cubecl-cpu" || wasm.isSoftwareAdapter(label, false);
      if (label) text += ` Adapter: ${label}${software ? " (software)" : ""}.`;
    }
    setText(document.getElementById("lab-sim-hint"), text);
  },

  // Run `op(late)` on the swarm now, or queue it while a CubeCL operation is in flight; `late`
  // says it waited. The Rust swarm runs every operation at once. On a CubeCL swarm, an operation
  // that returns no promise is followed by a read of any lanes it reset, so the next frame draws
  // them where they now are.
  device(op) {
    if (this.busy) this.queue.push(op);
    else this.launch(op, false);
  },

  launch(op, late) {
    const generation = this.generation;
    let result;
    try {
      result = op(late);
    } catch (err) {
      this.error = errorText(err);
    }
    if (!this.resident) return;
    this.busy = true;
    Promise.resolve(result instanceof Promise ? result : this.swarm.refresh())
      .catch((err) => {
        if (generation === this.generation) this.error = errorText(err);
      })
      .finally(() => {
        if (generation !== this.generation) return;
        this.busy = false;
        this.drain();
      });
  },

  drain() {
    while (!this.busy && this.queue.length) this.launch(this.queue.shift(), true);
  },

  // A parameter as the copies will run it: a write still waiting in the queue, else copy 1's.
  param(name) {
    return Object.hasOwn(this.queuedParams, name) ? this.queuedParams[name] : this.swarm.param(name);
  },

  // Step a CubeCL swarm `repeat` times as one device operation, each step one round trip; the frame
  // after it lands draws it.
  stepResident(action, repeat) {
    const swarm = this.swarm;
    const generation = this.generation;
    const before = swarm.totalSteps();
    this.device(() =>
      swarm.stepAsync(this.runtimePolicy(), action, repeat).finally(() => {
        if (generation !== this.generation) return;
        const after = swarm.totalSteps();
        const steps = after >= before ? after - before : after;
        counters.steps += steps;
        this.landed += repeat;
        this.stepsLanded += steps;
      }),
    );
  },

  guard(fn) {
    try {
      fn();
      this.error = null;
    } catch (err) {
      this.error = String(err && err.message ? err.message : err);
    }
  },

  // Write one parameter on every copy and record it for share links; returns whether it applied.
  // A refusal changes no copy (the bridge rolls back) and does not stop the lab.
  writeParam(name, value) {
    if (this.busy) {
      // Applied when the device is free; a refusal then is reported and the panel redrawn.
      this.queuedParams[name] = value;
      this.device(() => {
        if (this.queuedParams[name] === value) delete this.queuedParams[name];
        if (!this.applyParam(name, value)) this.renderParams(this.appliedSpread > 0);
      });
      return true;
    }
    // Through `launch`, so a write that redrew a CubeCL swarm's lanes is read back.
    let applied = false;
    this.launch(() => {
      applied = this.applyParam(name, value);
    }, false);
    return applied;
  },

  applyParam(name, value) {
    try {
      // Recorded under the canonical name, so an alias and its field share one link entry.
      this.overrides[this.swarm.setParam(name, value)] = value;
      this.showHints();
      return true;
    } catch (err) {
      this.refuse(name, err && err.message ? err.message : err);
      return false;
    }
  },

  // Every refusal of one share link is reported together, and screen readers hear it too.
  refuse(name, reason) {
    const text = `${name}: ${reason}`;
    const live = this.notice && performance.now() <= this.noticeUntil;
    this.notice = live ? `${this.notice}; ${text}` : text;
    this.noticeUntil = performance.now() + NOTICE_MS;
    document.getElementById("lab-status").textContent = `Not applied: ${this.notice}`;
  },

  showHints() {
    let policyHint = POLICY_HINTS[this.policy];
    if (this.policy === "rl") {
      const info = PRETRAINED.get(this.env);
      const edited = this.policyEditor?.isNetworkEdited() || false;
      if (info && !edited) {
        policyHint = formatPretrainedInfo(info);
        if (this.physicsDiffersFromDefaults()) policyHint += " Trained at default physics.";
      } else if (info) {
        policyHint = "Edited copy of the trained RL network. Shipped-policy score and provenance are unchanged.";
      } else {
        policyHint = "Untrained editable network. It has no trained-policy score.";
      }
    } else if (PRETRAINED.size && !PRETRAINED.has(this.env)) {
      // Say why the choice is missing rather than leaving a visitor to look for it.
      const titles = [...PRETRAINED.keys()].map((id) => ENV_INFO[id].title);
      const list = new Intl.ListFormat("en", { type: "conjunction" }).format(titles);
      policyHint += ` An RL policy ships for ${list}, not this environment.`;
    }
    if (this.policy === "manual" && KEYMAP[this.env].stepMode) policyHint += " While paused, choose an on-screen action before Step once.";
    document.getElementById("lab-policy-hint").textContent = policyHint;
    document.getElementById("lab-view-hint").textContent = VIEW_HINTS[this.view];
  },

  updatePolicyChoices() {
    const offered = [...policiesFor(this.env), "manual"];
    this.policy = choosePolicy(this.policyChoice, offered, defaultPolicy(this.env));
    if (this.policyEditor) this.policyEditor.setPolicy(this.policy);
    document.getElementById("lab-policy-details").hidden = !["rl", "heuristic"].includes(this.policy);
    this.manualQueue.length = 0;
    this.pending = 0;
    this.clearManualKeys();
    this.syncStepButton();
    // `segmented` appends buttons, so rebuild only when the choices change, from an empty host.
    if (this.policySeg && this.policyOffered === offered.join()) {
      this.policySeg.set(this.policy);
      return;
    }
    this.policyOffered = offered.join();
    document.getElementById("lab-policy").replaceChildren();
    const options = offered.map((v) => [v, POLICY_LABELS[v]]);
    this.policySeg = segmented("lab-policy", options, this.policy, (v) => {
      this.switchPolicy(v);
    });
  },

  physicsDiffersFromDefaults() {
    if (this.appliedSpread > 0) return true;
    if (!Object.keys(this.overrides).length || !this.swarm) return false;
    try {
      const fields = JSON.parse(this.swarm.schemaJson());
      return Object.entries(this.overrides).some(([name, value]) => {
        const field = fields.find((candidate) => candidate.name === name);
        return !field || field.default === undefined || Number(value) !== Number(field.default);
      });
    } catch {
      return true;
    }
  },

  showKeys() {
    const host = document.getElementById("lab-keys");
    // A removed button never sees its pointerup, so drop whatever it was holding.
    this.clearManualKeys();
    host.hidden = this.policy !== "manual";
    if (host.hidden) return;
    const map = KEYMAP[this.env];
    host.dataset.stepMode = String(Boolean(map.stepMode));
    host.innerHTML = "";
    const hint = document.createElement("span");
    hint.textContent = map.hint;
    host.appendChild(hint);
    const keys = map.axes ? map.axes.flat() : Object.keys(map.discrete);
    const labels = { ArrowLeft: "◀", ArrowRight: "▶", ArrowUp: "▲", ArrowDown: "▼", KeyP: "P · pick up", KeyD: "D · drop off", Enter: "Enter · stick", Space: "Space · hit" };
    for (const key of keys) {
      const b = document.createElement("button");
      b.type = "button";
      b.textContent = labels[key] || key;
      b.setAttribute("aria-label", KEY_ACTION_LABELS[this.env]?.[key] || labels[key] || key);
      if (map.stepMode) {
        b.dataset.action = String(map.discrete[key]);
        b.dataset.key = key;
        b.addEventListener("click", () => {
          this.manualQueue.push(key);
          this.syncStepButton();
        });
        host.appendChild(b);
        continue;
      }
      const pointerDown = (e) => {
        e.preventDefault();
        this.pointerKeys.set(e.pointerId, key);
        this.syncManualKeys();
      };
      const pointerUp = (e) => {
        this.pointerKeys.delete(e.pointerId);
        this.syncManualKeys();
      };
      const pressKey = (e) => e.key === "Enter" || e.key === " ";
      b.addEventListener("pointerdown", pointerDown);
      b.addEventListener("pointerup", pointerUp);
      b.addEventListener("pointerleave", pointerUp);
      b.addEventListener("pointercancel", pointerUp);
      b.addEventListener("keydown", (e) => {
        if (!pressKey(e)) return;
        e.preventDefault();
        const owner = this.buttonKeys.get(b) ?? { key, codes: new Set() };
        owner.codes.add(e.code);
        this.buttonKeys.set(b, owner);
        this.syncManualKeys();
      });
      b.addEventListener("keyup", (e) => {
        if (!pressKey(e)) return;
        const owner = this.buttonKeys.get(b);
        owner?.codes.delete(e.code);
        if (owner?.codes.size === 0) this.buttonKeys.delete(b);
        this.syncManualKeys();
      });
      b.addEventListener("blur", () => {
        this.buttonKeys.delete(b);
        this.syncManualKeys();
      });
      host.appendChild(b);
    }
  },

  manualAction() {
    const map = KEYMAP[this.env];
    if (map.discrete) {
      if (map.stepMode) {
        const key = this.manualQueue.shift();
        if (key === undefined) throw new Error("Choose a manual action before stepping this environment.");
        this.syncStepButton();
        return new Float32Array([map.discrete[key]]);
      }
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
    if (!this.swarm) return;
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
      // A link or the map can write a value the slider cannot reach; say so instead of showing
      // the slider pinned at its end as if clamped.
      const [low, high] = paramSlider.reach(f);
      const reach = f.kind === "i64" ? [Math.ceil(low), Math.floor(high)] : [low, high];
      const show = (v) => {
        out.textContent = f.kind === "bool" ? (v >= 0.5 ? "on" : "off") : formatParam(v);
        if (f.kind !== "bool" && dynamic && (v < reach[0] || v > reach[1])) out.textContent += " · beyond slider";
        // A field written explicitly is uniform again; the others still vary per copy.
        if (randomized && dynamic && f.kind === "f64" && !Object.hasOwn(this.overrides, f.name)) out.textContent += " · environment 1, varies";
      };
      if (!dynamic) {
        row.classList.add("static");
        out.textContent = `${formatParam(current)} · static`;
      } else if (f.kind === "bool") {
        const input = document.createElement("input");
        input.type = "checkbox";
        input.checked = current >= 0.5;
        input.setAttribute("aria-label", f.name);
        input.addEventListener("change", () => {
          if (!this.writeParam(f.name, input.checked ? 1 : 0)) input.checked = !input.checked;
          show(this.param(f.name));
          share.touch("lab");
        });
        row.appendChild(input);
        show(current);
      } else {
        // Real-valued fields slide over positions (geometric for log-scale fields), integer fields
        // over whole values.
        const input = document.createElement("input");
        input.type = "range";
        const integer = f.kind === "i64";
        const toSlider = (v) => String(integer ? v : paramSlider.toPos(f, v));
        input.min = String(integer ? reach[0] : 0);
        input.max = String(integer ? reach[1] : SLIDER_STEPS);
        input.step = "1";
        input.value = toSlider(current);
        input.setAttribute("aria-label", f.name);
        input.addEventListener("input", () => {
          const value = integer ? Number(input.value) : paramSlider.fromPos(f, Number(input.value));
          if (!this.writeParam(f.name, value)) input.value = toSlider(this.param(f.name));
          const now = this.param(f.name);
          input.setAttribute("aria-valuetext", formatParam(now));
          show(now);
          share.touch("lab");
        });
        input.setAttribute("aria-valuetext", formatParam(current));
        row.appendChild(input);
        show(current);
      }
      host.appendChild(row);
    }
  },

  tick(dt) {
    if (paused || !this.visible || !this.swarm) return;
    // A paused lab reads the keys only for a step it takes (CartPole's idle action alternates).
    const stepping = !this.held || this.pending > 0;
    const stepMode = this.policy === "manual" && KEYMAP[this.env].stepMode;
    const action = this.policy === "manual" && stepping && !stepMode ? this.manualAction() : NO_ACTION;
    let done = 0;
    if (stepMode) {
      const start = performance.now();
      if (this.held) {
        while (this.pending > 0 && this.manualQueue.length > 0 && !this.error) {
          this.guard(() => stepSwarm(this.swarm, "manual", this.manualAction(), 1));
          this.pending--;
          done++;
        }
        this.pending = 0;
      } else {
        // Each queued key or control click is exactly one discrete action. No frame adds idle moves.
        while (this.manualQueue.length && done < 16 && !this.error && performance.now() - start < REALTIME_BUDGET_MS) {
          this.guard(() => stepSwarm(this.swarm, "manual", this.manualAction(), 1));
          done++;
        }
      }
      this.acc = 0;
    } else if (this.resident) {
      done = this.tickResident(dt, action);
    } else if (this.held) {
      // Paused: only the requested single steps, drawn as they land.
      while (this.pending > 0 && !this.error) {
        this.guard(() => stepSwarm(this.swarm, this.runtimePolicy(), action, 1));
        this.pending--;
        done++;
      }
      this.pending = 0;
      this.acc = 0;
    } else if (this.speed > SPEED_REALTIME_MAX) {
      // Max speed: step in batches for about TURBO_BUDGET_MS of each frame.
      this.acc = 0;
      const start = performance.now();
      const before = counters.steps;
      while (!this.error && performance.now() - start < TURBO_BUDGET_MS) {
        this.guard(() => stepSwarm(this.swarm, this.runtimePolicy(), action, Math.max(1, Math.ceil(256 / this.swarm.lanes()))));
      }
      this.turboRate = 0.9 * (this.turboRate || 0) + 0.1 * ((counters.steps - before) / Math.max(dt, 1e-3));
    } else {
      // Real time: step what the clock asks for, but never more than REALTIME_BUDGET_MS of a frame.
      // A large batch on a slow machine then runs slower than real time instead of freezing the page.
      this.acc += this.error ? 0 : dt * this.fps * this.speed;
      const steps = Math.floor(this.acc);
      this.acc -= steps;
      const start = performance.now();
      while (done < Math.min(64, steps) && !this.error && performance.now() - start < REALTIME_BUDGET_MS) {
        this.guard(() => stepSwarm(this.swarm, this.runtimePolicy(), action, 1));
        done++;
      }
      if (done < steps) this.acc = 0;
      // Steps the clock asked for against steps taken, decayed per frame: the ratio is exactly 1
      // while stepping keeps up, however rarely a slow environment steps.
      this.asked = 0.95 * this.asked + steps;
      this.done = 0.95 * this.done + done;
    }
    const canvas = document.getElementById("lab-canvas");
    const [w, h, ctx] = fitCanvas(canvas, 1.5);
    const aspect = this.aspect;
    const lanes = this.swarm.lanes();
    const trails = this.view === "trails" && lanes > 1;
    const smooth = !this.held && this.speed <= SPEED_REALTIME_MAX && this.fps * this.speed <= SMOOTH_MAX_RATE;
    if (trails) {
      // Long exposure: fade the previous frames instead of clearing them.
      ctx.save();
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.globalCompositeOperation = "destination-out";
      ctx.fillStyle = "rgba(0,0,0,0.2)";
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.restore();
    } else {
      ctx.clearRect(0, 0, w, h);
    }
    let rate;
    if (this.view === "grid" || lanes === 1) {
      // Every copy gets a tile, and the tiles fill the stage exactly: cols x rows == lanes.
      const [cols, rows] = gridShape(lanes, w, h, aspect);
      const tileW = w / cols;
      const tileH = h / rows;
      const gap = lanes > 1 ? Math.min(3, tileW * 0.06) : 0;
      if (lanes > 1) {
        ctx.fillStyle = "rgba(120,140,200,0.06)";
        for (let i = 0; i < lanes; i++) {
          ctx.fillRect((i % cols) * tileW + gap / 2, Math.floor(i / cols) * tileH + gap / 2, tileW - gap, tileH - gap);
        }
      }
      const buf = this.smoother.frame(this.swarm, lanes, done, this.acc, smooth);
      let off = 1;
      for (let i = 0; i < lanes; i++) {
        const box = letterbox((i % cols) * tileW, Math.floor(i / cols) * tileH, tileW, tileH, aspect, lanes > 1 ? gap + tileW * 0.04 : 16);
        off = paintScene(ctx, buf, off, box, 1);
      }
      rate = lanes > 1 ? `${cols} × ${rows} grid` : "one environment";
    } else {
      const shown = Math.min(lanes, GHOST_DRAW_MAX);
      const buf = this.smoother.frame(this.swarm, shown, done, this.acc, smooth);
      const box = letterbox(0, 0, w, h, aspect, 16);
      // Ghost overlay uses plain alpha blending, so dense regions saturate toward the palette
      // colour, never to white. Long exposure adds light instead: busy paths burn in white-hot.
      const alpha = Math.max(0.04, Math.min(1, 1.5 / Math.sqrt(shown))) * (trails ? 0.1 : 1);
      if (trails) ctx.globalCompositeOperation = "lighter";
      let off = 1;
      for (let i = 0; i < shown; i++) off = paintScene(ctx, buf, off, box, alpha);
      ctx.globalCompositeOperation = "source-over";
      const verb = trails ? "exposing" : "overlaying";
      rate = lanes > shown ? `${verb} ${shown.toLocaleString("en-US")} of ${lanes.toLocaleString("en-US")} environments` : `${verb} ${lanes.toLocaleString("en-US")} environments`;
    }
    if (this.error) {
      rate += " · stopped";
    } else if (this.held) {
      rate += " · paused";
    } else if (this.speed > SPEED_REALTIME_MAX) {
      if (this.turboRate) rate += ` · ${formatCount(this.turboRate)} steps/s here`;
    } else if (this.asked > 0 && this.done < this.asked * 0.9) {
      rate += ` · ${((this.speed * this.done) / this.asked).toFixed(1)}× real time (${this.resident ? "device" : "CPU"}-bound)`;
    }
    setText(document.getElementById("lab-rate"), rate);
    if (this.notice && performance.now() > this.noticeUntil) this.notice = null;
    const message = this.error || this.notice || this.recoveryNotice;
    const status = document.getElementById("lab-status");
    const spoken = this.error ? `Lab stopped: ${this.error}` : this.notice ? `Not applied: ${this.notice}` : this.recoveryNotice ? `Environment recovered: ${this.recoveryNotice}` : "";
    if (status.textContent !== spoken) status.textContent = spoken;
    if (message) {
      ctx.fillStyle = "rgba(255,120,120,0.95)";
      ctx.font = "14px ui-monospace, monospace";
      ctx.fillText(message, 16, h - 16);
    }
    mirrorGlow(canvas, document.getElementById("lab-glow"));
    this.renderStats();
    this.syncStepButton();
  },

  // A CubeCL swarm's share of `tick`: start the steps this frame asks for unless a device operation
  // is still in flight (each costs a round trip to the adapter), and return the steps that landed
  // since the last frame.
  tickResident(dt, action) {
    const { landed, stepsLanded } = this;
    this.landed = 0;
    this.stepsLanded = 0;
    const free = !this.busy && !this.error;
    if (this.held) {
      if (free && this.pending > 0) this.stepResident(action, Math.min(this.pending, RESIDENT_REPEAT_MAX));
      if (free) this.pending = 0;
      this.acc = 0;
    } else if (this.speed > SPEED_REALTIME_MAX) {
      this.acc = 0;
      if (free) this.stepResident(action, RESIDENT_TURBO_REPEAT);
      this.turboRate = 0.9 * (this.turboRate || 0) + 0.1 * (stepsLanded / Math.max(dt, 1e-3));
    } else {
      this.acc += this.error ? 0 : dt * this.fps * this.speed;
      const steps = Math.floor(this.acc);
      this.acc -= steps;
      const repeat = free ? Math.min(steps, RESIDENT_REPEAT_MAX) : 0;
      if (repeat > 0) this.stepResident(action, repeat);
      if (repeat < steps) this.acc = 0;
      this.asked = 0.95 * this.asked + steps;
      this.done = 0.95 * this.done + repeat;
    }
    return landed;
  },

  // Copy 1's last step, in the terms of Gymnasium's `step`: the action taken, the reward and the
  // two end flags. The Rust swarm restarts an ended episode at once, so the next observation is a
  // reset's; a CubeCL swarm shows the final one and restarts on the next step.
  renderTransition() {
    const t = this.swarm.lastTransition(0);
    let text = "Environment 1 has not stepped yet.";
    if (t.length) {
      const [reward, terminated, truncated, step] = t;
      const action = Array.from(t.slice(4), (v) => (this.swarm.discreteActions() ? String(v) : v.toFixed(2)));
      const restart = this.resident ? "episode restarts next step" : "episode restarted";
      const ended = terminated ? `terminated, ${restart}` : truncated ? `truncated at the time limit, ${restart}` : "episode continues";
      text = `step ${step} · action ${action.length > 1 ? `[${action.join(", ")}]` : action[0]} · reward ${reward.toFixed(3)} · ${ended}`;
    }
    const host = document.getElementById("lab-transition");
    if (host.textContent !== text) host.textContent = text;
  },

  renderStats() {
    setText(document.getElementById("lab-episodes"), formatCount(this.swarm.episodes()));
    const returns = this.swarm.recentReturns();
    setText(document.getElementById("lab-mean"), returns.length ? (returns.reduce((a, b) => a + b, 0) / returns.length).toFixed(1) : "–");
    drawSpark(document.getElementById("lab-spark"), returns);
    this.renderTransition();
    const obs = this.swarm.observation(0);
    const host = document.getElementById("lab-obs");
    // A pixel observation draws as its frame; a vector draws one bar per value.
    const side = ENV_INFO[this.env].frame;
    const kind = side ? "frame" : "bars";
    if (host.childElementCount !== obs.length || host.dataset.kind !== kind || host.dataset.env !== this.env) {
      host.innerHTML = "";
      host.dataset.kind = kind;
      host.dataset.env = this.env;
      host.classList.toggle("frame", Boolean(side));
      host.style.setProperty("--side", side || 1);
      // Each value's elements and the styles last written to them, so a frame writes only changes.
      this.obsCells = [];
      for (let i = 0; i < obs.length; i++) {
        if (side) {
          this.obsCells.push({ pixel: host.appendChild(document.createElement("i")), opacity: "" });
          continue;
        }
        const bar = document.createElement("div");
        bar.className = "bar";
        bar.innerHTML = `<span class="label"></span><span class="track"><span class="fill"></span></span><span class="val"></span>`;
        bar.querySelector(".label").textContent = ENV_INFO[this.env].labels?.[i] ?? `obs[${i}]`;
        host.appendChild(bar);
        this.obsCells.push({ fill: bar.querySelector(".fill"), val: bar.querySelector(".val"), left: "", width: "" });
      }
    }
    if (side) {
      obs.forEach((v, i) => {
        const cell = this.obsCells[i];
        const opacity = (0.08 + 0.92 * Math.min(1, Math.max(0, v))).toFixed(2);
        if (cell.opacity !== opacity) {
          cell.opacity = opacity;
          cell.pixel.style.opacity = opacity;
        }
      });
      return;
    }
    obs.forEach((v, i) => {
      const cell = this.obsCells[i];
      const t = Math.tanh(v / 2);
      const left = t >= 0 ? "50%" : `${50 + 50 * t}%`;
      const width = `${Math.abs(50 * t)}%`;
      if (cell.left !== left) {
        cell.left = left;
        cell.fill.style.left = left;
      }
      if (cell.width !== width) {
        cell.width = width;
        cell.fill.style.width = width;
      }
      setText(cell.val, v.toFixed(3));
    });
  },
};

// Columns and rows with cols * rows == n whose tiles best match `aspect` (width / height) in a
// w x h stage.
function gridShape(n, w, h, aspect) {
  let best = [n, 1];
  let bestScore = Infinity;
  for (let cols = 1; cols <= n; cols++) {
    if (n % cols) continue;
    const rows = n / cols;
    const score = Math.abs(Math.log(w / cols / (h / rows) / aspect));
    if (score < bestScore) {
      best = [cols, rows];
      bestScore = score;
    }
  }
  return best;
}

function formatReturn(v) {
  return Math.abs(v) >= 100 ? v.toFixed(0) : v.toFixed(1);
}

function formatParam(v) {
  if (!Number.isFinite(v)) return "–";
  const a = Math.abs(v);
  if (a !== 0 && (a < 0.01 || a >= 1e4)) return v.toExponential(2);
  return String(Number(v.toFixed(a < 1 ? 4 : 3)));
}

// Build a segmented radio control; returns `{ set(value) }` to select without firing `onChange`.
// Like a native radio group it is one Tab stop, the checked button, and the arrow keys move the
// choice. An option's optional third entry is a note shown under its label.
function segmented(id, options, initial, onChange) {
  const host = document.getElementById(id);
  const mark = (value) => {
    const checked = buttons.find((b) => b.dataset.value === value) || buttons[0];
    for (const b of buttons) {
      b.setAttribute("aria-checked", String(b.dataset.value === value));
      b.tabIndex = b === checked ? 0 : -1;
    }
  };
  const buttons = options.map(([value, label, note]) => {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = label;
    if (note) {
      const small = document.createElement("small");
      small.textContent = note;
      // The space keeps the label and note apart in the button's accessible name.
      b.append(" ", small);
    }
    b.dataset.value = value;
    b.setAttribute("role", "radio");
    b.addEventListener("click", () => {
      mark(value);
      onChange(value);
    });
    b.addEventListener("keydown", (e) => {
      const move = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[e.key];
      if (!move) return;
      e.preventDefault();
      const enabled = buttons.filter((x) => !x.disabled);
      const next = enabled[(enabled.indexOf(b) + move + enabled.length) % enabled.length];
      next.focus();
      next.click();
    });
    host.appendChild(b);
    return b;
  });
  mark(initial);
  // `enable(value, on, title)` turns one choice on or off and says why in its tooltip.
  const enable = (value, on, title) => {
    const b = buttons.find((x) => x.dataset.value === value);
    b.disabled = !on;
    b.title = title;
  };
  return { set: mark, enable };
}

function drawSpark(canvas, values) {
  const [w, h, ctx] = fitCanvas(canvas);
  ctx.clearRect(0, 0, w, h);
  if (values.length < 2) {
    ctx.fillStyle = "#bec8e6";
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
  ctx.fillStyle = "#bec8e6";
  ctx.font = "11px ui-monospace, monospace";
  ctx.fillText(hi.toFixed(0), 6, 12);
  ctx.fillText(lo.toFixed(0), 6, h - 6);
}

// ---------------------------------------------------------------- robustness map

// Fail-to-succeed colour ramp for the map, in the page palette.
const MAP_RAMP = [
  [0, [34, 18, 58]],
  [0.3, [122, 48, 170]],
  [0.55, [255, 107, 97]],
  [0.8, [255, 196, 87]],
  [1, [140, 255, 214]],
];
// The ramp's colour at `t`, written into `out` and returned.
function rampRgb(t, out) {
  t = Math.min(1, Math.max(0, t));
  for (let i = 1; i < MAP_RAMP.length; i++) {
    const [t1, c1] = MAP_RAMP[i];
    if (t <= t1) {
      const [t0, c0] = MAP_RAMP[i - 1];
      const u = (t - t0) / (t1 - t0);
      for (let k = 0; k < 3; k++) out[k] = c0[k] + (c1[k] - c0[k]) * u;
      return out;
    }
  }
  for (let k = 0; k < 3; k++) out[k] = MAP_RAMP[MAP_RAMP.length - 1][1][k];
  return out;
}
// CSS colour of `rgb` scaled by `shade`.
function shadedRgb(rgb, shade) {
  const channel = (v) => Math.min(255, Math.round(v * shade));
  return `rgb(${channel(rgb[0])},${channel(rgb[1])},${channel(rgb[2])})`;
}
// The flat map colours every cell every frame, so its ramp lookups share one scratch colour.
const RAMP_SCRATCH = [0, 0, 0];
function rampColor(t, shade = 1) {
  return shadedRgb(rampRgb(t, RAMP_SCRATCH), shade);
}
// Terrain view: height of a fully successful cell, and the camera's pitch limits (radians above
// the horizon).
const TERRAIN_HEIGHT = 0.5;
const TERRAIN_PITCH = [0.3, 1.45];

function inConvex(pts, x, y) {
  let sign = 0;
  for (let i = 0; i < pts.length; i += 2) {
    const j = (i + 2) % pts.length;
    const cross = (pts[j] - pts[i]) * (y - pts[i + 1]) - (pts[j + 1] - pts[i + 1]) * (x - pts[i]);
    if (cross !== 0) {
      if (sign && Math.sign(cross) !== sign) return false;
      sign = Math.sign(cross);
    }
  }
  return true;
}

const map = {
  swarm: null,
  env: "mountaincar",
  x: null,
  y: null,
  range: "default",
  // As in the lab: the visitor's choice (null for none) and the policy in effect.
  policy: null,
  policyChoice: null,
  policyEditor: null,
  cells: MAP_DEFAULT_CELLS,
  // Custom sweep ends by field name, used while the range is "custom".
  limits: {},
  view: PHONE ? "flat" : "terrain",
  yaw: -0.62,
  pitch: 0.78,
  drag: null,
  pointer: null,
  faces: [],
  // The terrain's cells in paint order and their view depths, kept between frames.
  paintOrder: null,
  paintDepth: null,
  visible: false,
  done: false,
  hover: -1,
  pinned: -1,
  fields: [],
  error: null,
  recoveryNotice: null,

  init() {
    this.policyEditor = new PolicyEditor(document.getElementById("map-policy-editor"), {
      onChange: () => { this.policyChanged(); share.touch("map"); },
      onNotice: (message) => setText(document.getElementById("map-policy-notice"), message),
    });
    const envSel = document.getElementById("map-env");
    for (const id of FEATURED_ENVIRONMENTS) {
      const opt = document.createElement("option");
      opt.value = id;
      opt.textContent = ENV_INFO[id].title;
      envSel.appendChild(opt);
    }
    envSel.value = this.env;
    envSel.addEventListener("change", () => {
      const previousEnv = this.env;
      this.env = envSel.value;
      if (this.cells === defaultMapCells(previousEnv)) this.cells = defaultMapCells(this.env);
      this.recoveryNotice = null;
      showPolicyNotice("map", "");
      this.x = null;
      this.y = null;
      // Custom ends belong to the old environment's fields.
      this.limits = {};
      if (this.range === "custom") this.range = "default";
      this.rebuild();
      share.touch("map");
    });
    for (const axis of ["x", "y"]) {
      document.getElementById(`map-${axis}`).addEventListener("change", (e) => {
        const previous = this[axis];
        this[axis] = e.target.value;
        const other = axis === "x" ? "y" : "x";
        // Picking the other axis's field swaps the two.
        if (this[other] === this[axis]) this[other] = previous;
        this.rebuild();
        share.touch("map");
      });
    }
    this.rangeSeg = segmented("map-range", [["default", "Default"], ["custom", "Custom"]], this.range, (v) => {
      if (v === "custom") {
        // Custom starts from the ends on screen, so the map keeps its scores.
        if (this.range !== "custom" && !this.error) {
          this.range = v;
          this.limits = { [this.x]: [...this.xb], [this.y]: [...this.yb] };
          share.touch("map");
        }
        // A stopped map has no ends to start from, so its range stays as it was.
        this.rangeSeg.set(this.range);
        return;
      }
      this.range = v;
      this.limits = {};
      this.rebuild();
      share.touch("map");
    });
    // Moving either end of an axis makes the range custom. Dragging only relabels the axis; the
    // map rebuilds once the slider is released. The ends cannot cross: each stops one position
    // short of the other, and the end not moved keeps its exact value.
    for (const axis of ["x", "y"]) {
      const inputs = ["lo", "hi"].map((end) => document.getElementById(`map-${axis}-${end}`));
      const ends = (k) => {
        const [lo, hi] = inputs.map((input) => Number(input.value));
        if (lo >= hi) inputs[k].value = String(k === 0 ? hi - 1 : lo + 1);
        const out = [...this[`${axis}b`]];
        out[k] = paramSlider.fromPos(this[`${axis}f`], Number(inputs[k].value));
        return out;
      };
      inputs.forEach((input, k) => {
        input.max = String(SLIDER_STEPS);
        input.addEventListener("input", () => this.showSpan(axis, ends(k)));
        input.addEventListener("change", () => {
          const next = ends(k);
          // Releasing a slider where it started keeps the map's scores.
          if (this.range === "custom" && !this.error && next.join() === this[`${axis}b`].join()) return;
          const other = axis === "x" ? "y" : "x";
          if (this.range !== "custom") this.limits = { [this[other]]: [...this[`${other}b`]] };
          this.limits[this[axis]] = next;
          this.range = "custom";
          this.rebuild();
          share.touch("map");
        });
      });
    }
    this.viewSeg = segmented("map-view", [["terrain", "3D terrain"], ["flat", "Flat"]], this.view, (v) => {
      this.setView(v);
      share.touch("map");
    });
    // Dragging only relabels the slider; the map rebuilds once it is released.
    const cellsInput = document.getElementById("map-cells");
    cellsInput.min = String(MAP_MIN_CELLS);
    cellsInput.max = String(Math.floor(Math.sqrt(maxLanes(this.env))));
    cellsInput.addEventListener("input", () => this.showCells(Number(cellsInput.value)));
    cellsInput.addEventListener("change", () => {
      this.cells = Number(cellsInput.value);
      this.rebuild();
      share.touch("map");
    });
    document.getElementById("map-watch").addEventListener("click", () => this.watch());
    const canvas = document.getElementById("map-canvas");
    const local = (e) => {
      const rect = canvas.getBoundingClientRect();
      return { x: e.clientX - rect.left, y: e.clientY - rect.top };
    };
    const cellAt = (e) => {
      const { x, y } = local(e);
      return this.pick(x, y);
    };
    // Dragging orbits the terrain; a press that barely moves still counts as a click. On touch
    // screens (`touch-action: pan-y`) any vertical drag scrolls the page, so a sideways drag
    // orbits and a pinch tilts: two fingers then orbit about their midpoint, and spreading them
    // apart looks down from higher up.
    const touches = new Map();
    const at = (e) => {
      if (e.pointerType === "touch" && touches.size > 1) {
        const [a, b] = touches.values();
        return { clientX: (a.x + b.x) / 2, clientY: (a.y + b.y) / 2, spread: Math.hypot(a.x - b.x, a.y - b.y) };
      }
      return e;
    };
    canvas.addEventListener("pointerdown", (e) => {
      if (this.view !== "terrain" || e.button !== 0) return;
      if (e.pointerType === "touch") touches.set(e.pointerId, { x: e.clientX, y: e.clientY });
      const { clientX, clientY, spread } = at(e);
      this.drag = { x: clientX, y: clientY, spread, yaw: this.yaw, pitch: this.pitch, moved: touches.size > 1 };
      if (touches.size > 1) canvas.classList.add("dragging");
    });
    canvas.addEventListener("pointermove", (e) => {
      if (touches.has(e.pointerId)) touches.set(e.pointerId, { x: e.clientX, y: e.clientY });
      // A press released outside the canvas sends it no pointerup; no button held ends the drag.
      if (this.drag && !this.drag.spent && e.pointerType === "mouse" && e.buttons === 0) {
        this.drag = null;
        canvas.classList.remove("dragging");
      }
      const drag = this.drag;
      if (drag && drag.spent) return;
      if (drag) {
        const { clientX, clientY, spread } = at(e);
        const dx = clientX - drag.x;
        // One finger only orbits: its vertical travel belongs to the page scroll that follows.
        const dy = drag.spread !== undefined ? spread - drag.spread : e.pointerType === "touch" ? 0 : clientY - drag.y;
        if (!drag.moved && Math.hypot(dx, dy) > 4) {
          drag.moved = true;
          canvas.setPointerCapture(e.pointerId);
          canvas.classList.add("dragging");
        }
        if (drag.moved) {
          this.yaw = drag.yaw + dx * 0.008;
          this.pitch = Math.min(TERRAIN_PITCH[1], Math.max(TERRAIN_PITCH[0], drag.pitch + dy * 0.005));
          this.hover = -1;
          return;
        }
      }
      // Remembered so the hover follows the view as the terrain turns or the geometry changes.
      this.pointer = local(e);
      this.hover = cellAt(e);
    });
    const endDrag = (e) => {
      const multi = touches.size > 1;
      touches.delete(e.pointerId);
      const drag = this.drag;
      // Lifting one of two fingers ends the gesture, and the other finger's lift is no click.
      if (multi) {
        this.drag = { spent: true, moved: true };
        canvas.classList.remove("dragging");
        return this.drag;
      }
      this.drag = null;
      canvas.classList.remove("dragging");
      if (drag && drag.moved && canvas.hasPointerCapture(e.pointerId)) canvas.releasePointerCapture(e.pointerId);
      return drag;
    };
    canvas.addEventListener("pointerup", (e) => {
      if (e.pointerType === "mouse" && e.button !== 0) return;
      const drag = endDrag(e);
      if (drag && drag.moved) return;
      const cell = cellAt(e);
      this.pinned = cell === this.pinned ? -1 : cell;
    });
    // A cancel means the browser took the gesture (a page scroll), so the view goes back.
    canvas.addEventListener("pointercancel", (e) => {
      const drag = endDrag(e);
      if (drag && drag.yaw !== undefined) [this.yaw, this.pitch] = [drag.yaw, drag.pitch];
    });
    canvas.addEventListener("pointerleave", () => {
      this.pointer = null;
      if (!this.drag) this.hover = -1;
    });
    // Arrow keys move the pinned cell while the map has focus.
    const moves = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] };
    canvas.addEventListener("keydown", (e) => {
      const move = moves[e.key];
      if (!move) return;
      e.preventDefault();
      const at = this.pinned >= 0 ? this.pinned : this.centre();
      const cx = Math.min(this.cells - 1, Math.max(0, (at % this.cells) + move[0]));
      const cy = Math.min(this.cells - 1, Math.max(0, Math.floor(at / this.cells) + move[1]));
      this.pinned = cy * this.cells + cx;
      this.announce = true;
    });
    new IntersectionObserver((entries) => {
      this.visible = entries.some((e) => e.isIntersecting);
    }).observe(canvas);
    this.setView(this.view);
    this.rebuild();
  },

  // The cell the inset shows when none is hovered or pinned.
  centre() {
    return Math.floor(this.cells / 2) * this.cells + Math.floor(this.cells / 2);
  },

  // The cell the inset and readout show: hovered, else pinned, else the centre.
  shown() {
    if (this.hover >= 0) return this.hover;
    return this.pinned >= 0 ? this.pinned : this.centre();
  },

  // Open the shown cell in the lab: the same environment and policy, every copy on that cell's
  // physics (its two values, the defaults elsewhere, as the sweep set them).
  watch() {
    if (!this.swarm || this.error) return;
    const lane = this.shown();
    const state = { env: this.env, policy: this.policy, view: "grid", spread: "0" };
    let policyState;
    try {
      policyState = this.policyEditor?.state();
    } catch {
      showPolicyNotice("map", "Policy settings exceed the transfer limit. Export policy JSON instead.");
      return;
    }
    if (policyState) state.pc = policyState;
    for (const name of [this.x, this.y]) state[`p.${name}`] = String(this.swarm.laneParam(lane, name));
    lab.apply(state);
    share.touch("lab");
    document.getElementById("lab").scrollIntoView({ behavior: reducedMotion ? "auto" : "smooth" });
  },

  // Cell under a canvas point (CSS px) in the current view, or -1.
  pick(x, y) {
    if (this.view === "terrain") {
      // Front-most face under the point; faces are stored back to front.
      for (let i = this.faces.length - 1; i >= 0; i--) if (inConvex(this.faces[i].pts, x, y)) return this.faces[i].lane;
      return -1;
    }
    const g = this.geometry;
    if (!g) return -1;
    const cx = Math.floor((x - g.x0) / g.cell);
    const cy = Math.floor((g.y0 + g.size - y) / g.cell);
    return cx >= 0 && cy >= 0 && cx < this.cells && cy < this.cells ? cy * this.cells + cx : -1;
  },

  setView(view) {
    this.view = view === "flat" ? "flat" : "terrain";
    this.viewSeg.set(this.view);
    this.hover = -1;
    this.faces = [];
    document.getElementById("map-canvas").classList.toggle("terrain", this.view === "terrain");
  },

  // Sweep bounds for a field: its randomization range clamped to the field's domain, or for
  // "custom", the ends chosen for it.
  bounds(field) {
    if (this.range === "custom" && this.limits[field.name]) return [...this.limits[field.name]];
    return paramSlider.clamp(field, field.range_low, field.range_high);
  },

  updatePolicyChoices() {
    const offered = policiesFor(this.env);
    this.policy = choosePolicy(this.policyChoice, offered, defaultPolicy(this.env));
    if (this.policyEditor) this.policyEditor.setPolicy(this.policy);
    document.getElementById("map-policy-details").hidden = !["rl", "heuristic"].includes(this.policy);
    // `segmented` appends buttons, so rebuild only when the choices change, from an empty host.
    if (this.policySeg && this.policyOffered === offered.join()) {
      this.policySeg.set(this.policy);
      return;
    }
    this.policyOffered = offered.join();
    document.getElementById("map-policy").replaceChildren();
    this.policySeg = segmented("map-policy", offered.map((v) => [v, POLICY_LABELS[v]]), this.policy, (v) => {
      if (v === this.policy) return;
      this.policy = this.policyChoice = v;
      this.policyEditor?.setPolicy(v);
      document.getElementById("map-policy-details").hidden = !["rl", "heuristic"].includes(v);
      this.policyChanged();
      share.touch("map");
    });
  },

  runtimePolicy() {
    return runtimePolicy(this.policyEditor, this.env, this.policy);
  },

  policyChanged() {
    if (!this.swarm || this.unavailable) return;
    this.swarm.clearPolicyReturns();
    this.done = false;
    this.scale = [0, 1];
    this.started = performance.now();
    document.getElementById("map-lo").textContent = "–";
    document.getElementById("map-hi").textContent = "–";
    setText(document.getElementById("map-progress"), "Policy changed; scoring future complete episodes.");
    setText(document.getElementById("map-status"), "Map scoring restarted after a policy change.");
    this.draw(this.swarm.laneMeanReturns(), this.swarm.laneEpisodes());
  },

  rebuild() {
    this.policyEditor?.bind(null, this.env, this.policy);
    if (this.swarm) this.swarm.free();
    const maxCells = Math.floor(Math.sqrt(maxLanes(this.env)));
    this.cells = Math.min(this.cells, maxCells);
    try {
      this.swarm = new wasm.Swarm(this.env, this.cells * this.cells, 7);
    } catch (err) {
      this.swarm = null;
      this.error = errorText(err);
      this.done = false;
      this.unavailable = false;
      this.showCells(this.cells);
      this.setMapAvailability();
      setText(document.getElementById("map-progress"), `Could not create ${this.cells} × ${this.cells} ${this.env} environments: ${this.error}. Change environment or map size to retry.`);
      setText(document.getElementById("map-status"), `Robustness stopped: ${this.error}. Change environment or map size to retry.`);
      setText(document.getElementById("map-readout"), "Robustness stopped during environment creation.");
      return;
    }
    this.showCells(this.cells);
    const all = JSON.parse(this.swarm.schemaJson());
    this.fields = all.filter((f) => f.mutability === "dynamic" && f.kind === "f64" && [f.default, f.domain_low, f.domain_high, f.range_low, f.range_high].every(Number.isFinite));
    const names = this.fields.map((f) => f.name);
    this.unavailable = names.length < 2;
    const defaults = ENV_INFO[this.env].map || [];
    const validDefaults = defaults.length === 2 && defaults.every((name) => names.includes(name)) && defaults[0] !== defaults[1];
    if (!names.includes(this.x)) this.x = validDefaults ? defaults[0] : names[0] || null;
    if (!names.includes(this.y) || this.y === this.x) this.y = validDefaults && defaults[1] !== this.x ? defaults[1] : names.find((n) => n !== this.x) || null;
    document.getElementById("map-env").value = this.env;
    this.updatePolicyChoices();
    this.policyEditor?.bind(this.swarm, this.env, this.policy);
    for (const axis of ["x", "y"]) {
      const sel = document.getElementById(`map-${axis}`);
      sel.innerHTML = "";
      for (const f of this.fields) {
        const opt = document.createElement("option");
        opt.value = f.name;
        opt.textContent = f.name;
        opt.title = f.doc || f.name;
        sel.appendChild(opt);
      }
      sel.value = this[axis] || "";
    }
    this.setMapAvailability();
    if (this.unavailable) {
      this.range = "default";
      this.limits = {};
      this.xf = this.yf = null;
      this.error = null;
      this.note = null;
      this.done = false;
      this.rangeSeg.set(this.range);
      this.showLimits();
      this.aspect = this.swarm.aspectRatio();
      this.hover = -1;
      this.pinned = -1;
      this.faces = [];
      document.getElementById("map-lo").textContent = "–";
      document.getElementById("map-hi").textContent = "–";
      document.getElementById("map-progress").textContent = "Unavailable: this environment has fewer than two dynamic finite-range f64 parameters.";
      document.getElementById("map-status").textContent = "Robustness unavailable: this environment has fewer than two dynamic finite-range f64 parameters.";
      document.getElementById("map-readout").textContent = "Robustness unavailable for this environment.";
      const [iw, ih, insetCtx] = fitCanvas(document.getElementById("map-inset"));
      insetCtx.clearRect(0, 0, iw, ih);
      return;
    }
    this.scale = [0, 1];
    this.setMapAvailability();
    this.xf = this.fields.find((f) => f.name === this.x);
    this.yf = this.fields.find((f) => f.name === this.y);
    this.error = null;
    this.note = null;
    const sweep = () => {
      this.xb = this.bounds(this.xf);
      this.yb = this.bounds(this.yf);
      this.swarm.sweep(this.x, this.xb[0], this.xb[1], this.y, this.yb[0], this.yb[1], this.cells);
    };
    const reason = (err) => String(err && err.message ? err.message : err);
    try {
      sweep();
    } catch (err) {
      if (this.range === "custom") {
        // Two parameters can limit each other (Flappy's gap must stay inside the frame), so a
        // custom range may be refused as a whole while the default range still maps the pair; a
        // link's range may also be empty, reversed or outside a domain.
        this.range = "default";
        this.limits = {};
        try {
          sweep();
          this.note = `Custom range refused (${reason(err)}); showing the default range`;
        } catch (again) {
          this.error = reason(again);
        }
      } else {
        this.error = reason(err);
      }
    }
    this.rangeSeg.set(this.range);
    this.showLimits();
    this.aspect = this.swarm.aspectRatio();
    this.done = false;
    this.started = performance.now();
    this.hover = -1;
    this.pinned = -1;
    // The last frame's faces belong to the old grid; a finer one would return its cell numbers.
    this.faces = [];
    document.getElementById("map-lo").textContent = "–";
    document.getElementById("map-hi").textContent = "–";
  },

  // The colour and height scale spans the worst to the best mean return among scored cells, so it
  // adapts to every environment, axis pair and policy instead of assuming a return range.
  rescale(means, episodes) {
    let lo = Infinity;
    let hi = -Infinity;
    for (let i = 0; i < means.length; i++) {
      if (episodes[i] === 0) continue;
      lo = Math.min(lo, means[i]);
      hi = Math.max(hi, means[i]);
    }
    if (lo > hi) return;
    document.getElementById("map-lo").textContent = formatReturn(lo);
    document.getElementById("map-hi").textContent = formatReturn(hi);
    // A flat map (every cell equal) paints mid-scale rather than dividing by zero.
    const pad = hi - lo < 1e-6 ? 1 : 0;
    this.scale = [lo - pad, hi + pad];
  },

  state() {
    const state = { env: this.env, x: this.x, y: this.y, range: this.range, policy: this.policy, view: this.view, cells: this.cells };
    const policyState = this.policyEditor?.state();
    if (policyState) state.pc = policyState;
    if (this.range === "custom") Object.assign(state, { xlo: this.xb[0], xhi: this.xb[1], ylo: this.yb[0], yhi: this.yb[1] });
    return state;
  },

  // The swept ends of both axes on their sliders, or a dash when the sweep failed.
  showLimits() {
    if (this.unavailable) {
      for (const axis of ["x", "y"]) document.getElementById(`map-${axis}-out`).textContent = "unavailable";
      return;
    }
    for (const axis of ["x", "y"]) {
      const field = this[`${axis}f`];
      const ends = this[`${axis}b`];
      ["lo", "hi"].forEach((end, k) => {
        const input = document.getElementById(`map-${axis}-${end}`);
        input.disabled = Boolean(this.error);
        if (!this.error) input.value = String(paramSlider.toPos(field, ends[k]));
      });
      if (this.error) {
        document.getElementById(`map-${axis}-out`).textContent = "–";
        continue;
      }
      // A link can name ends the sliders cannot reach; say so instead of showing a slider pinned
      // at its end as if clamped.
      const [low, high] = paramSlider.reach(field);
      this.showSpan(axis, ends, ends[0] < low || ends[1] > high);
    }
  },

  showSpan(axis, ends, beyond = false) {
    const text = ends.map((v) => String(Number(v.toPrecision(4))));
    ["lo", "hi"].forEach((end, k) => document.getElementById(`map-${axis}-${end}`).setAttribute("aria-valuetext", text[k]));
    document.getElementById(`map-${axis}-out`).textContent = `${text[0]} to ${text[1]}${beyond ? " · beyond slider" : ""}`;
  },

  showCells(n) {
    const input = document.getElementById("map-cells");
    input.max = String(Math.floor(Math.sqrt(maxLanes(this.env))));
    input.value = String(n);
    document.getElementById("map-cells-out").textContent = `${n} × ${n}`;
  },

  setMapAvailability() {
    const disabled = Boolean(this.unavailable);
    for (const id of ["map-x", "map-y", "map-x-lo", "map-x-hi", "map-y-lo", "map-y-hi", "map-cells", "map-watch"]) {
      document.getElementById(id).disabled = disabled;
    }
    for (const group of ["map-range", "map-policy", "map-view"]) {
      document.querySelectorAll(`#${group} button`).forEach((button) => (button.disabled = disabled));
    }
  },

  apply(state) {
    const recovered = state.env === undefined ? { id: this.env, migrated: false } : recoverEnvironment(state.env);
    this.env = recovered.id;
    showPolicyNotice("map", "");
    this.policyEditor?.loadState(recovered.migrated ? undefined : state.pc, this.env);
    this.recoveryNotice = recovered.message || null;
    if (recovered.migrated) setText(document.getElementById("map-policy-notice"), `${recovered.message} Policy settings were reset.`);
    if (recovered.migrated) this.range = "default";
    else if (["default", "custom"].includes(state.range)) this.range = state.range;
    const policy = policyFromLink(state.policy);
    this.policyChoice = ["rl", "heuristic", "random"].includes(policy) ? policy : null;
    if (["terrain", "flat"].includes(state.view)) this.setView(state.view);
    const maxCells = Math.floor(Math.sqrt(maxLanes(this.env)));
    const n = state.cells === undefined
      ? (RAPIER_ENVIRONMENTS.has(this.env) ? 8 : MAP_LEGACY_CELLS)
      : Number(state.cells);
    const requestedCells = Number.isInteger(n) && n >= MAP_MIN_CELLS && n <= MAP_MAX_CELLS ? n : defaultMapCells(this.env);
    this.cells = Math.min(requestedCells, maxCells);
    this.x = recovered.migrated ? null : state.x || null;
    this.y = recovered.migrated ? null : state.y || null;
    // A custom link names both axes' ends; a missing end is NaN, which the sweep refuses, so the
    // map falls back to the default range and says why.
    this.limits = {};
    if (!recovered.migrated && this.range === "custom") {
      const end = (key) => (state[key] === undefined || state[key] === "" ? NaN : Number(state[key]));
      if (this.x) this.limits[this.x] = [end("xlo"), end("xhi")];
      if (this.y) this.limits[this.y] = [end("ylo"), end("yhi")];
    }
    this.rebuild();
  },

  tick() {
    if (paused || !this.visible || !this.swarm) return;
    if (this.unavailable) {
      this.drawUnavailable();
      return;
    }
    if (!this.error) {
      // Once every cell is scored, keep refining at a quarter of the budget so the inset stays live.
      const budget = this.done ? MAP_BUDGET_MS / 4 : MAP_BUDGET_MS;
      // Small maps step in batches of about 256 lane steps per call, as the lab's max speed does.
      const repeat = Math.max(1, Math.ceil(256 / this.swarm.lanes()));
      const start = performance.now();
      try {
        while (performance.now() - start < budget) stepSwarm(this.swarm, this.runtimePolicy(), NO_ACTION, repeat);
      } catch (err) {
        // A failed step stops this map, as it stops the lab; choosing another map starts afresh.
        this.error = String(err && err.message ? err.message : err);
      }
    }
    const means = this.swarm.laneMeanReturns();
    const episodes = this.swarm.laneEpisodes();
    let minEpisodes = Infinity;
    let filled = 0;
    for (const n of episodes) {
      minEpisodes = Math.min(minEpisodes, n);
      if (n > 0) filled++;
    }
    if (minEpisodes >= MAP_EPISODES) this.done = true;
    this.rescale(means, episodes);
    this.draw(means, episodes);
    const progress = document.getElementById("map-progress");
    const recovery = this.recoveryNotice ? `${this.recoveryNotice} · ` : "";
    const note = `${recovery}${this.note ? `${this.note} · ` : ""}`;
    if (this.error) setText(progress, this.error);
    else if (this.done) setText(progress, `${note}every cell scored (${minEpisodes}+ episodes each) · still refining · ${formatCount(this.swarm.totalSteps())} steps simulated`);
    else setText(progress, `${note}simulating · ${filled.toLocaleString("en-US")} of ${episodes.length.toLocaleString("en-US")} cells scored · ${formatCount(this.swarm.totalSteps())} steps simulated`);
    // The progress line changes every frame; screen readers hear only when the map's phase does.
    const phase = this.error
      ? `Map stopped: ${this.error}`
      : `${this.recoveryNotice ? `Environment recovered: ${this.recoveryNotice}. ` : ""}${this.note ? `${this.note}. ` : ""}${this.done ? "Every cell of the map is scored." : "Simulating the map."}`;
    const status = document.getElementById("map-status");
    if (status.textContent !== phase) status.textContent = phase;
  },

  draw(means, episodes) {
    const canvas = document.getElementById("map-canvas");
    const [w, h, ctx] = fitCanvas(canvas);
    ctx.clearRect(0, 0, w, h);
    if (this.pointer && !this.drag) this.hover = this.pick(this.pointer.x, this.pointer.y);
    if (this.view === "terrain") {
      this.drawTerrain(ctx, w, h, means, episodes);
      return;
    }
    const padL = 76;
    const padB = 46;
    const size = Math.max(64, Math.min(w - padL - 12, h - padB - 12));
    const x0 = padL + Math.max(0, (w - padL - 12 - size) / 2);
    const y0 = 12;
    const cell = size / this.cells;
    this.geometry = { x0, y0, size, cell };
    const [lo, hi] = this.scale;
    // Unscored cells keep a hairline gap, thinner where a fine map leaves only a pixel or two.
    const gap = Math.min(1, cell / 8);
    for (let i = 0; i < means.length; i++) {
      const cx = i % this.cells;
      const cy = Math.floor(i / this.cells);
      const px = x0 + cx * cell;
      const py = y0 + size - (cy + 1) * cell;
      if (episodes[i] > 0) {
        ctx.fillStyle = rampColor((means[i] - lo) / (hi - lo));
        ctx.fillRect(px, py, cell + 0.5, cell + 0.5);
      } else {
        ctx.fillStyle = "rgba(120,140,200,0.07)";
        ctx.fillRect(px + gap, py + gap, cell - 2 * gap, cell - 2 * gap);
      }
    }
    // Defaults marker: where the heuristic was tuned.
    const tx = paramSlider.axisT(this.xf, this.xb, this.xf.default);
    const ty = paramSlider.axisT(this.yf, this.yb, this.yf.default);
    if (tx >= 0 && tx <= 1 && ty >= 0 && ty <= 1) {
      ctx.strokeStyle = "rgba(255,255,255,0.9)";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(x0 + tx * size, y0 + size - ty * size, Math.max(6, cell * 0.8), 0, Math.PI * 2);
      ctx.stroke();
    }
    const focus = this.hover >= 0 ? this.hover : this.pinned;
    if (focus >= 0) {
      ctx.strokeStyle = "#fff";
      ctx.lineWidth = 1.5;
      ctx.strokeRect(x0 + (focus % this.cells) * cell, y0 + size - (Math.floor(focus / this.cells) + 1) * cell, cell, cell);
    }
    // Axes.
    ctx.fillStyle = "rgba(190,200,230,0.85)";
    ctx.font = "12px ui-monospace, monospace";
    ctx.textAlign = "center";
    ctx.fillText(this.x, x0 + size / 2, y0 + size + 34);
    ctx.fillText(formatParam(this.xb[0]), x0 + 12, y0 + size + 16);
    ctx.fillText(formatParam(this.xb[1]), x0 + size - 12, y0 + size + 16);
    ctx.save();
    ctx.translate(padL - 58, y0 + size / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText(this.y, 0, 0);
    ctx.restore();
    ctx.textAlign = "right";
    ctx.fillText(formatParam(this.yb[1]), padL - 8, y0 + 12);
    ctx.fillText(formatParam(this.yb[0]), padL - 8, y0 + size);
    ctx.textAlign = "left";
    this.drawInset(focus >= 0 ? focus : this.centre(), means, episodes);
  },

  drawUnavailable() {
    const canvas = document.getElementById("map-canvas");
    const [w, h, ctx] = fitCanvas(canvas);
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = "rgba(190,200,230,0.85)";
    ctx.font = "14px ui-monospace, monospace";
    ctx.textAlign = "center";
    ctx.fillText("Map unavailable: need two dynamic finite-range f64 parameters", w / 2, h / 2);
  },

  // The map as a lit height field: one prism per cell, painted back to front.
  drawTerrain(ctx, w, h, means, episodes) {
    const focus = this.hover >= 0 ? this.hover : this.pinned;
    if (!this.drag && focus < 0 && !reducedMotion) this.yaw += 0.0022;
    const cos = Math.cos(this.yaw);
    const sin = Math.sin(this.yaw);
    const up = Math.cos(this.pitch);
    const flat = Math.sin(this.pitch);
    const scale = Math.min(w / 3.1, (h - 30) / (2.9 * flat + TERRAIN_HEIGHT * 1.7 * up));
    const cx0 = w / 2;
    const cy0 = h / 2 + (TERRAIN_HEIGHT * up * scale) / 2;
    // Grid coordinates u, v in [-1, 1] and height z to screen x, y, written into `out` at `k` and
    // `k + 1`. View depth (larger is farther) is u * sin + v * cos.
    const put = (out, k, u, v, z) => {
      const depth = u * sin + v * cos;
      out[k] = cx0 + (u * cos - v * sin) * scale;
      out[k + 1] = cy0 - depth * flat * scale - z * up * scale;
      return out;
    };
    const project = (u, v, z) => put([0, 0], 0, u, v, z);
    const [lo, hi] = this.scale;
    // Cell centres in grid coordinates.
    const cellU = (i) => (((i % this.cells) + 0.5) / this.cells) * 2 - 1;
    const cellV = (i) => ((Math.floor(i / this.cells) + 0.5) / this.cells) * 2 - 1;
    // Cells in paint order, back to front: farther first, then by index. Ties break by index, so
    // sorting the order the last frame left gives the same order as sorting afresh.
    const n = means.length;
    if (!this.paintOrder || this.paintOrder.length !== n) {
      this.paintOrder = Uint32Array.from({ length: n }, (_, i) => i);
      this.paintDepth = new Float64Array(n);
    }
    const order = this.paintOrder;
    const depthOf = this.paintDepth;
    for (let i = 0; i < n; i++) depthOf[i] = cellU(i) * sin + cellV(i) * cos;
    order.sort((a, b) => depthOf[b] - depthOf[a] || a - b);
    // The ground plate, then the prisms.
    const plate = [project(-1, -1, 0), project(1, -1, 0), project(1, 1, 0), project(-1, 1, 0)];
    ctx.fillStyle = "rgba(120,140,200,0.06)";
    ctx.strokeStyle = "rgba(140,160,220,0.28)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    plate.forEach(([x, y], k) => (k ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
    // Side faces facing the camera, with their shade: outward normals +u, -u, +v, -v have view
    // depth sin, -sin, cos, -cos.
    const faces = [
      [1, 0, sin],
      [-1, 0, -sin],
      [0, 1, cos],
      [0, -1, -cos],
    ]
      .filter((f) => f[2] < 0)
      .map(([nu, nv, depth]) => [nu, nv, 0.34 + 0.3 * -depth]);
    // Half a cell of the [-1, 1] plate.
    const half = 1 / this.cells;
    const quad = (pts) => {
      ctx.beginPath();
      ctx.moveTo(pts[0], pts[1]);
      for (let k = 2; k < pts.length; k += 2) ctx.lineTo(pts[k], pts[k + 1]);
      ctx.closePath();
      ctx.fill();
    };
    // Every painted face in paint order, for picking; its records are reused from frame to frame.
    const painted = this.faces;
    let count = 0;
    const face = (lane) => {
      const record = painted[count] || (painted[count] = { lane, pts: new Float64Array(8) });
      record.lane = lane;
      count++;
      return record.pts;
    };
    const rgb = [0, 0, 0];
    // The focused cell's top face.
    let top = null;
    for (const i of order) {
      const t = episodes[i] > 0 ? Math.min(1, Math.max(0, (means[i] - lo) / (hi - lo))) : -1;
      const z = t >= 0 ? 0.012 + t * TERRAIN_HEIGHT : 0.004;
      const u = cellU(i);
      const v = cellV(i);
      const u0 = u - half;
      const u1 = u + half;
      const v0 = v - half;
      const v1 = v + half;
      if (t >= 0) {
        rampRgb(t, rgb);
        for (const [nu, nv, shade] of faces) {
          // The two top corners a and b of this face, then down to the ground. A u face's top edge
          // runs along v at its u side, a v face's along u at its v side.
          const au = nu > 0 ? u1 : u0;
          const av = nv > 0 ? v1 : v0;
          const bu = nu ? au : u1;
          const bv = nu ? v1 : av;
          const side = face(i);
          put(side, 0, au, av, z);
          put(side, 2, bu, bv, z);
          put(side, 4, bu, bv, 0);
          put(side, 6, au, av, 0);
          ctx.fillStyle = shadedRgb(rgb, shade);
          quad(side);
        }
      }
      const pts = face(i);
      put(pts, 0, u0, v0, z);
      put(pts, 2, u1, v0, z);
      put(pts, 4, u1, v1, z);
      put(pts, 6, u0, v1, z);
      ctx.fillStyle = t >= 0 ? shadedRgb(rgb, 1.08) : "rgba(120,140,200,0.10)";
      quad(pts);
      if (i === focus) top = pts;
    }
    painted.length = count;
    this.faces = painted;
    if (focus >= 0) {
      if (top) {
        ctx.strokeStyle = "#fff";
        ctx.lineWidth = 2;
        ctx.beginPath();
        for (let k = 0; k < 8; k += 2) (k ? ctx.lineTo : ctx.moveTo).call(ctx, top[k], top[k + 1]);
        ctx.closePath();
        ctx.stroke();
      }
    }
    // Defaults beacon.
    const tx = paramSlider.axisT(this.xf, this.xb, this.xf.default);
    const ty = paramSlider.axisT(this.yf, this.yb, this.yf.default);
    if (tx >= 0 && tx <= 1 && ty >= 0 && ty <= 1) {
      const [bx, by] = project(tx * 2 - 1, ty * 2 - 1, 0);
      const [, topY] = project(tx * 2 - 1, ty * 2 - 1, TERRAIN_HEIGHT * 1.45);
      const beam = ctx.createLinearGradient(bx, by, bx, topY);
      beam.addColorStop(0, "rgba(255,255,255,0.95)");
      beam.addColorStop(1, "rgba(255,255,255,0.1)");
      ctx.strokeStyle = beam;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(bx, by);
      ctx.lineTo(bx, topY);
      ctx.stroke();
      ctx.fillStyle = "#fff";
      ctx.beginPath();
      ctx.arc(bx, topY, 4, 0, Math.PI * 2);
      ctx.fill();
      ctx.font = "11px ui-monospace, monospace";
      ctx.textAlign = "center";
      ctx.fillText("defaults", bx, topY - 10);
    }
    // Axis labels along two ground edges.
    ctx.fillStyle = "rgba(190,200,230,0.85)";
    ctx.font = "12px ui-monospace, monospace";
    ctx.textAlign = "center";
    const label = (text, u, v) => {
      const [x, y] = project(u, v, 0);
      ctx.fillText(text, x, y + 4);
    };
    label(`${this.x} →`, 0, -1.2);
    label(formatParam(this.xb[0]), -0.92, -1.12);
    label(formatParam(this.xb[1]), 0.92, -1.12);
    label(`${this.y} →`, -1.2, 0);
    label(formatParam(this.yb[0]), -1.12, -0.92);
    label(formatParam(this.yb[1]), -1.12, 0.92);
    ctx.textAlign = "left";
    this.drawInset(focus >= 0 ? focus : this.centre(), means, episodes);
  },

  drawInset(lane, means, episodes) {
    const canvas = document.getElementById("map-inset");
    const [w, h, ctx] = fitCanvas(canvas);
    ctx.clearRect(0, 0, w, h);
    const buf = this.swarm.sceneOf(lane);
    paintScene(ctx, buf, 1, letterbox(0, 0, w, h, this.aspect, 8), 1);
    const x = this.swarm.laneParam(lane, this.x);
    const y = this.swarm.laneParam(lane, this.y);
    const score = episodes[lane] > 0 ? `mean return ${means[lane].toFixed(1)} over ${episodes[lane]} episode${episodes[lane] > 1 ? "s" : ""}` : "no episode finished yet";
    const readout = `${this.x} = ${formatParam(x)} · ${this.y} = ${formatParam(y)} · ${score}`;
    setText(document.getElementById("map-readout"), readout);
    // The readout changes every frame; screen readers hear it once per keyboard move of the pin.
    if (this.announce && lane === this.pinned) {
      document.getElementById("map-pin").textContent = readout;
      this.announce = false;
    }
  },
};

// ---------------------------------------------------------------- share links

// The address bar mirrors the section the visitor last changed, as `#lab?...` or `#map?...`;
// opening such a link restores that setup and scrolls to it.
const share = {
  sections: { lab: () => lab, map: () => map },
  timer: 0,

  url(section) {
    this.lastError = "Setup link exceeds 24 KiB. Export policy JSON instead.";
    try {
      const params = new URLSearchParams();
      for (const [key, value] of Object.entries(this.sections[section]().state())) params.set(key, String(value));
      const url = `${location.origin}${location.pathname}#${section}?${params}`;
      if (url.length > SHARE_URL_MAX_LENGTH) return null;
      this.lastError = null;
      return url;
    } catch {
      this.lastError = "Policy settings exceed the setup-link limit. Export policy JSON instead.";
      return null;
    }
  },

  touch(section) {
    clearTimeout(this.timer);
    this.timer = setTimeout(() => {
      const url = this.url(section);
      if (!url) {
        showPolicyNotice(section, this.lastError);
        return;
      }
      history.replaceState(null, "", url);
    }, 150);
  },

  init() {
    for (const button of document.querySelectorAll("[data-share]")) {
      const label = button.textContent;
      button.addEventListener("click", async () => {
        const url = this.url(button.dataset.share);
        clearTimeout(this.timer);
        if (!url) {
          showPolicyNotice(button.dataset.share, this.lastError);
          return;
        }
        history.replaceState(null, "", url);
        try {
          await navigator.clipboard.writeText(url);
          button.textContent = "Link copied";
        } catch {
          button.textContent = "Link is in the address bar";
        }
        setTimeout(() => (button.textContent = label), 1800);
      });
    }
    // The page writes its own links with replaceState, which fires no hashchange; this one comes
    // from a pasted or followed link.
    window.addEventListener("hashchange", () => this.restore());
    this.restore();
  },

  restore() {
    clearTimeout(this.timer);
    const match = /^#(lab|map)\?(.*)$/.exec(location.hash);
    if (!match) return;
    if (location.hash.length + location.origin.length + location.pathname.length > SHARE_URL_MAX_LENGTH) {
      showPolicyNotice(match[1], "Setup link exceeds 24 KiB. Export policy JSON instead.");
      return;
    }
    const state = Object.fromEntries(new URLSearchParams(match[2]));
    this.sections[match[1]]().apply(state);
    document.getElementById(match[1]).scrollIntoView();
  },
};

// ---------------------------------------------------------------- Oniro

// One-click CPU runs. Each reaches Oniro's SOLVED bar with seed 1 and keeps the playground
// responsive (headless check, October 1). SAC, TD-MPC2 and Dreamer are left to the full playground
// because they need a minute or more per update on a browser CPU; REINFORCE on CartPole stalls
// frames for seconds while training, and PPO on Acrobot shows four lanes because its 16-lane
// display slows down after the run ends.
const CPU_PRESETS = [
  {
    id: "ppo-cartpole",
    label: "PPO · CartPole",
    query: "algo=ppo&env=cartpole&seed=1&iters=400&envs=16&lanes=16&go=1",
    note: "Balance 16 poles at once. 400 updates, solved in about a minute.",
  },
  {
    id: "ppo-acrobot",
    label: "PPO · Acrobot",
    query: "algo=ppo&env=acrobot&seed=1&iters=400&envs=16&lanes=4&go=1",
    note: "Swing a two-link arm above the bar. 16 environments, 4 shown.",
  },
  {
    id: "reinforce-acrobot",
    label: "REINFORCE · Acrobot",
    query: "algo=reinforce&env=acrobot&seed=1&envs=16&lanes=16&go=1",
    note: "The simplest policy gradient on the same task. 200 updates.",
  },
];
// The trainer never starts by itself: it loads only when a button (Train, a preset or Restart) is
// pressed.

function makeOniro() {
  const frame = document.getElementById("oniro-frame");
  const iframe = document.getElementById("oniro-iframe");
  const poster = document.getElementById("oniro-poster");
  const restart = document.getElementById("oniro-restart");
  let preset = CPU_PRESETS[0];
  let running = false;
  // An idle stage shows only the poster, which phones draw compact.
  frame.classList.add("idle");
  let onScreen = false;
  // The page's own simulations pause only while a running trainer is on screen.
  const syncPause = () => {
    paused = running && onScreen;
    document.body.classList.toggle("paused", paused);
  };
  let last = null;
  // The title says the trainer is loading until its document has (a 10 MB download on a slow link).
  iframe.addEventListener("load", () => {
    if (last && iframe.getAttribute("src")) document.getElementById("oniro-title").textContent = last.title;
    hold(iframe.contentWindow);
  });
  // Off screen, the trainer stops: the same-origin playground shares this page's main thread. Its
  // eframe loop keeps one animation frame requested at a time and trains inside it, so parking that
  // request while no part of the stage shows pauses drawing and CPU training, without a hook in
  // Oniro. This reach into the frame is one reason its sandbox keeps allow-same-origin; see the
  // trust boundary noted at the iframe in index.html.
  let shown = false;
  let parked = new Map();
  let forwarded = 0;
  let wake = () => {};
  function hold(win) {
    parked = new Map();
    const request = win.requestAnimationFrame.bind(win);
    const cancel = win.cancelAnimationFrame.bind(win);
    // A parked request is released under a new browser id; cancelling the old id must still work.
    const released = new Map();
    let next = -1;
    const forward = (callback) => {
      forwarded++;
      return request(callback);
    };
    win.requestAnimationFrame = (callback) => {
      if (shown) return forward(callback);
      parked.set(next, callback);
      return next--;
    };
    win.cancelAnimationFrame = (id) => {
      if (parked.delete(id)) return;
      cancel(released.has(id) ? released.get(id) : id);
      released.delete(id);
    };
    wake = () => {
      // eframe keeps one request in flight, so an older release has already run.
      released.clear();
      for (const [id, callback] of parked) released.set(id, forward(callback));
      parked.clear();
    };
  }
  new IntersectionObserver((entries) => {
    shown = entries.some((e) => e.isIntersecting);
    if (shown) wake();
  }).observe(frame);
  const open = (src, title) => {
    last = { src, title };
    iframe.src = src;
    iframe.hidden = false;
    poster.hidden = true;
    restart.hidden = false;
    document.getElementById("oniro-title").textContent = `${title} · loading…`;
    document.getElementById("oniro-open").href = src;
    running = true;
    frame.classList.remove("idle");
    syncPause();
  };
  const startPreset = () => open(`oniro/?${preset.query}`, `Oniro CPU playground — ${preset.label}`);
  const showPreset = () => {
    document.getElementById("oniro-start-label").textContent = `Train ${preset.label}`;
    if (!running) {
      document.getElementById("oniro-title").textContent = `Oniro CPU playground — ${preset.label}`;
      document.getElementById("oniro-open").href = `oniro/?${preset.query}`;
    }
  };
  segmented(
    "train-preset",
    CPU_PRESETS.map((p) => [p.id, p.label, p.note]),
    preset.id,
    (id) => {
      preset = CPU_PRESETS.find((p) => p.id === id);
      showPreset();
      startPreset();
    },
  );
  showPreset();
  document.getElementById("oniro-start").addEventListener("click", startPreset);
  restart.addEventListener("click", () => open(last.src, last.title));
  new IntersectionObserver((entries) => {
    onScreen = entries[entries.length - 1].isIntersecting;
    syncPause();
  }).observe(frame);
  // Read-only handle for the headless site check.
  window.__oniro = {
    running: () => running,
    src: () => iframe.getAttribute("src"),
    presets: CPU_PRESETS.map((p) => p.query),
    frames: () => ({ forwarded, parked: parked.size }),
  };
}

// ---------------------------------------------------------------- misc

// The code tabs: one Tab stop, the selected tab, and the arrow keys move between them.
function makeTabs() {
  const tabs = [...document.querySelectorAll("[data-tab]")];
  const select = (tab) => {
    for (const t of tabs) {
      t.setAttribute("aria-selected", String(t === tab));
      t.tabIndex = t === tab ? 0 : -1;
    }
    document.querySelectorAll("[data-panel]").forEach((p) => {
      p.hidden = p.dataset.panel !== tab.dataset.tab;
    });
  };
  for (const tab of tabs) {
    tab.addEventListener("click", () => select(tab));
    tab.addEventListener("keydown", (e) => {
      const move = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
      if (!move) return;
      e.preventDefault();
      const next = tabs[(tabs.indexOf(tab) + move + tabs.length) % tabs.length];
      next.focus();
      select(next);
    });
  }
  select(tabs.find((t) => t.getAttribute("aria-selected") === "true") || tabs[0]);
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
    setText(document.getElementById("stat-sps"), paused ? "paused" : formatCount(counters.sps));
  }
  setText(document.getElementById("stat-steps"), formatCount(counters.steps));
}

async function main() {
  wasm =
    window.wasmBindings ||
    (await new Promise((resolve, reject) => {
      window.addEventListener("TrunkApplicationStarted", () => resolve(window.wasmBindings), { once: true });
      // A failed download, integrity check or compile never sends that event.
      window.addEventListener("unhandledrejection", (e) => reject(e.reason), { once: true });
      window.addEventListener(
        "error",
        (e) => {
          if (e instanceof ErrorEvent) reject(e.error || new Error(e.message));
          else if (e.target instanceof HTMLScriptElement) reject(new Error(`could not load ${e.target.src || "the WebAssembly loader"}`));
        },
        true,
      );
    }));
  for (const id of wasm.environmentIds()) {
    const info = readPretrainedInfo(id);
    if (info) PRETRAINED.set(id, info);
  }
  makeTabs();
  showBuildInfo();
  const wall = makeWall();
  const cards = makeCards();
  lab.init();
  map.init();
  makeOniro();
  share.init();
  // Read-only handle for the headless site check.
  window.__lab = lab;
  window.__map = map;
  window.__slider = paramSlider;
  document.getElementById("boot").hidden = true;
  document.body.classList.add("ready");
  if (STILL_FRAMES > 0) {
    // Deterministic capture: fixed seeds and a fixed number of frames, then no animation.
    for (let i = 0; i < STILL_FRAMES; i++) wall();
    updateCounters(performance.now());
    document.body.classList.add("still");
    window.__demoReady = true;
    return;
  }
  // A section that throws stops alone and says so; the others keep running.
  const parts = [
    ["The hero wall", () => wall()],
    ["The catalog", (dt) => cards(dt)],
    ["The lab", (dt) => lab.tick(dt)],
    ["Robustness", () => map.tick()],
    ["The step counters", (dt, now) => updateCounters(now)],
  ];
  const stopped = new Set();
  let last = performance.now();
  const loop = (now) => {
    // The first frame's timestamp can precede `last`, which was read after the frame began.
    const dt = Math.min(0.1, Math.max(0, (now - last) / 1000));
    last = now;
    for (const [name, run] of parts) {
      if (stopped.has(name)) continue;
      try {
        run(dt, now);
      } catch (err) {
        console.error(err);
        stopped.add(name);
        fault(`${name} stopped: ${err && err.message ? err.message : err}`);
      }
    }
    requestAnimationFrame(loop);
  };
  requestAnimationFrame(loop);
  window.__demoReady = true;
}

// Failures show in a fixed banner that is announced, wherever the visitor has scrolled.
function fault(message) {
  const banner = document.getElementById("demo-fault");
  banner.textContent = banner.hidden ? message : `${banner.textContent} · ${message}`;
  banner.hidden = false;
}

main().catch((err) => {
  console.error(err);
  const message = `Could not start the WebAssembly demo: ${err && err.message ? err.message : err}`;
  const boot = document.getElementById("boot");
  boot.hidden = false;
  boot.textContent = message;
  fault(message);
});
