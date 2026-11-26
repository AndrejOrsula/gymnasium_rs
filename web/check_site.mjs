// Headless browser check for a built demo site (web/build_site.sh output).
//
//   node web/check_site.mjs SITE_DIR [--evidence DIR] [--playwright MODULE] [--browser PATH]
//                                    [--social-card OUT.png] [--hardware-webgpu]
//
// Serves SITE_DIR under /gymnasium_rs/ (the Pages project path, so absolute-path
// mistakes fail here), then drives Chromium through the landing page, the swarm
// lab, the robustness map and the Oniro CPU playground. It asserts on page state
// and painted pixels, not merely on load events, and writes screenshots plus
// report.json to the evidence directory. Software rendering in CI proves page
// behavior only; it is not GPU evidence.
// When app.js offers them (CUBECL_OFFERED), the lab's CubeCL simulators run where Chromium
// offers a WebGPU adapter; a second browser enables SwiftShader's software one. A simulator
// without an adapter is reported as unavailable, never as passed. --hardware-webgpu gives that
// second browser the machine's Vulkan GPU instead (a local run on a GPU host, for
// physical-adapter evidence; the fallback adapter stays SwiftShader). Without them the check
// confirms the page offers only Rust.
//
// --social-card captures the hero at 1200x630 in the page's deterministic `?still=` mode and
// writes OUT.png (web/site/assets/social-card.png is produced this way); no checks run.

import { createServer } from "node:http";
import { mkdir, readdir, readFile, stat, writeFile } from "node:fs/promises";
import { extname, join, normalize, relative, resolve, sep } from "node:path";
import { openPolicyDetails, runPolicyEditorGate } from "./check_policy_editor.mjs";
import { runResidentFailureGate } from "./check_resident_failure.mjs";
import { frameRatioVerdict, needsAnotherRound } from "./frame_ratio.mjs";

const args = process.argv.slice(2);
const opt = (name, fallback) => {
  const i = args.indexOf(name);
  return i >= 0 ? args[i + 1] : fallback;
};
const siteDir = resolve(args.find((a, i) => !a.startsWith("--") && !(i > 0 && args[i - 1].startsWith("--"))) ?? "");
const evidence = resolve(opt("--evidence", "site-evidence"));
const playwrightModule = opt("--playwright", "playwright-core");
const browserPath = opt("--browser", undefined);
const socialCard = opt("--social-card", undefined);
const hardwareWebgpu = args.includes("--hardware-webgpu");
const BASE = "/gymnasium_rs/";
const CURATED_ENVS = [
  "cartpole", "mountaincar", "acrobot", "pendulum", "flappy", "pointmass", "taxi", "lander", "pusher",
];
// Each merged family keeps one public row, in its continuous form.
const ADDED_ENVS = ["maze", "wildfire", "shepherd", "fourinarow", "tsp", "volleyball"];
const EXPECTED_ENVS = [...CURATED_ENVS, ...ADDED_ENVS];
const PUBLIC_ENV_IDS = {
  cartpole: "rs/classic_control/cart_pole", mountaincar: "rs/classic_control/mountain_car",
  acrobot: "rs/classic_control/acrobot", pendulum: "rs/classic_control/pendulum",
  flappy: "rs/classic_control/flappy", pointmass: "rs/classic_control/point_mass",
  taxi: "rs/toy_text/taxi", lander: "rs/physics/lander", pusher: "rs/physics/pusher",
  maze: "rs/maze/maze", wildfire: "rs/fields/wildfire", shepherd: "rs/swarm/shepherd",
  fourinarow: "rs/board_games/four_in_a_row", tsp: "rs/combinatorial/tsp", volleyball: "rs/arcade/volleyball",
};
const NATIVE_ENVS = [
  "cartpole", "mountaincar", "acrobot", "pendulum", "flappy", "pointmass",
  "taxi", "blackjack", "gridworld", "lander", "reacher", "pusher", ...ADDED_ENVS,
];
const NATIVE_RAPIER_ENVS = new Set(["acrobot", "lander", "reacher", "pusher"]);
const FEATURED_RAPIER_ENVS = new Set(["acrobot", "lander", "pusher"]);
const MAX_LANES = (env) => (["maze", "wildfire"].includes(env) ? 256 : NATIVE_RAPIER_ENVS.has(env) || env === "shepherd" ? 1024 : 16384);
const OBS_LENGTHS = {
  cartpole: 5, mountaincar: 2, acrobot: 6, pendulum: 3, flappy: 256, pointmass: 4,
  taxi: 4, blackjack: 3, gridworld: 125, lander: 9, reacher: 14, pusher: 10,
  maze: 3072, wildfire: 3072, shepherd: 103, fourinarow: 91, tsp: 100, volleyball: 12,
};
const DISCRETE_ACTIONS = {
  flappy: 2, taxi: 6, blackjack: 2, gridworld: 4, maze: 3, wildfire: 5, fourinarow: 7, tsp: 20, volleyball: 6,
};
const CONTINUOUS_ACTION_WIDTHS = {
  cartpole: 1, mountaincar: 1, acrobot: 1, pendulum: 1, pointmass: 2,
  lander: 2, reacher: 2, pusher: 2, shepherd: 2,
};
const actionWidth = (env) => (DISCRETE_ACTIONS[env] ? 1 : CONTINUOUS_ACTION_WIDTHS[env]);
const TOY_ACTION_KEYS = {
  taxi: { ArrowDown: 0, ArrowUp: 1, ArrowRight: 2, ArrowLeft: 3, KeyP: 4, KeyD: 5 },
  blackjack: { Enter: 0, Space: 1 },
  gridworld: { ArrowUp: 0, ArrowRight: 1, ArrowDown: 2, ArrowLeft: 3 },
};
const MANUAL_DISCRETE_KEYS = {
  flappy: [["ArrowUp", 1], [null, 0]],
  volleyball: [["ArrowLeft", 1], ["q", 2], ["Space", 3], ["e", 4], ["ArrowRight", 5], [null, 0]],
};
const MANUAL_CONTINUOUS_POSITIVE = {
  cartpole: ["ArrowRight"], mountaincar: ["ArrowRight"], acrobot: ["ArrowRight"],
  pendulum: ["ArrowLeft"], pointmass: ["ArrowRight", "ArrowUp"],
  lander: ["ArrowUp", "ArrowRight"], pusher: ["ArrowRight", "ArrowUp"],
};
const HERO_TITLES = {
  cartpole: "CartPole", mountaincar: "MountainCar", acrobot: "Acrobot", pendulum: "Pendulum", flappy: "Flappy",
  pointmass: "PointMass", taxi: "Taxi", blackjack: "Blackjack", gridworld: "GridWorld", lander: "Lander",
  reacher: "Reacher", pusher: "Pusher", maze: "Maze Beacon", wildfire: "Wildfire",
  shepherd: "Shepherd", fourinarow: "Four in a Row", tsp: "Travelling Salesperson", volleyball: "Volleyball",
};
const HERO_HOVER_FIELDS = {
  cartpole: ["gravity", "gear"], mountaincar: ["power", "gravity"],
  pendulum: ["mass", "length"], flappy: ["gravity", "gap_half_height"], pointmass: ["drag", "reset_radius_high"],
  taxi: ["step_reward", "illegal_reward"], gridworld: ["slipperiness", "step_cost"],
  maze: ["forward_speed", "turn_angle"], wildfire: ["spread_rate", "wind_strength"],
  shepherd: ["dog_speed", "flee_radius"], volleyball: ["opponent_noise", "survival_bonus"],
};
const MAP_UNAVAILABLE = new Set(["blackjack", "acrobot", "tsp"]);
const RL_ENVS = new Set(["pendulum", "pointmass", "pusher", "taxi"]);
const HEURISTIC_ENVS = new Set(NATIVE_ENVS);
// The full 16,384-environment grid must render each frame in under 500 ms; this checks
// responsiveness, not benchmark performance.
const LAB_MAX_FRAME_MS = 500;
// Keep the shipped-policy comparison at the pre-expansion 64-lane physics workload.
const PRETRAINED_MAX_FRAME_RATIO = 1.25;
// RL samples per shipped policy, each between two Heuristic samples (frame_ratio.mjs).
const PRETRAINED_TIMING_ROUNDS = 3;
// A failed ratio after those rounds earns more, up to this many (frame_ratio.mjs).
const PRETRAINED_TIMING_MAX_ROUNDS = 5;
// Large software-rendered labs need this operational timeout for startup and capture work;
// their frames can take several seconds on a loaded shared runner.
const BIG_LAB_OPERATIONAL_TIMEOUT_MS = 120000;

function parseNetworkWeightLabel(label, layer, parameterCount) {
  const match = typeof label === "string" && label.match(/^Input (\d+) → neuron (\d+) exact value$/u);
  const input = match ? Number(match[1]) : NaN;
  const neuron = match ? Number(match[2]) : NaN;
  if (!layer || !Number.isSafeInteger(layer.input) || layer.input < 1 ||
      !Number.isSafeInteger(layer.output) || layer.output < 1 ||
      !Number.isSafeInteger(layer.weight_offset) || layer.weight_offset < 0 ||
      !Number.isSafeInteger(input) || input < 1 || input > layer.input ||
      !Number.isSafeInteger(neuron) || neuron < 1 || neuron > layer.output) {
    throw new Error(`Invalid network weight label: ${JSON.stringify(label)} for the selected layer`);
  }
  const index = layer.weight_offset + (input - 1) * layer.output + (neuron - 1);
  const layerWeightEnd = layer.weight_offset + layer.input * layer.output;
  if (!Number.isSafeInteger(parameterCount) || !Number.isSafeInteger(layerWeightEnd) ||
      !Number.isSafeInteger(index) || index < layer.weight_offset || index >= layerWeightEnd || index >= parameterCount) {
    throw new Error(`Network weight label resolves outside ${parameterCount} parameters: ${JSON.stringify(label)} → ${index}`);
  }
  return { input, neuron, index };
}

const TYPES = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".mjs": "text/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".wasm": "application/wasm",
  ".json": "application/json",
  ".svg": "image/svg+xml",
  ".png": "image/png",
  ".ico": "image/x-icon",
  ".woff2": "font/woff2",
};

const failures = [];
const report = { site: siteDir, checks: [], unavailable: [], console: {}, failures };
function phase(name) {
  console.log(`[${new Date().toISOString()}] PHASE ${name}`);
}

const check = (name, ok, detail = "") => {
  report.checks.push({ name, ok, detail });
  console.log(`${ok ? "PASS" : "FAIL"} ${name}${detail ? ` — ${detail}` : ""}`);
  if (!ok) failures.push(name);
};
function installMapPolicyChangeObserver(field) {
  const editor = window.__map.policyEditor;
  const original = editor.onChange;
  const initialSwarm = window.__map.swarm;
  const initialRoot = editor.root;
  const observer = { editor, original, initialSwarm, initialRoot, field, inputEvents: 0, beforeInput: null, calls: [] };
  const capture = () => {
    try {
      const swarm = window.__map.swarm;
      observer.calls.push({
        sameSwarm: swarm === observer.initialSwarm,
        sameEditorRoot: editor.root === observer.initialRoot,
        swarm,
        heuristic: Array.from(swarm.heuristicValues()),
        weights: Array.from(swarm.editableWeights()),
        state: window.__map.state().pc,
        steps: swarm.totalSteps(),
        returns: Array.from(swarm.laneMeanReturns()),
        episodes: Array.from(swarm.laneEpisodes()),
        observation: Array.from(swarm.observation(0)),
        fieldValue: field.value,
      });
    } catch (captureError) {
      observer.calls.push({ captureError: String(captureError?.stack ?? captureError) });
    }
  };
  observer.wrapper = function (...args) {
    const result = Reflect.apply(original, this, args);
    capture();
    return result;
  };
  observer.inputListener = (event) => {
    if (event.target !== field) return;
    observer.inputEvents += 1;
    try {
      const swarm = window.__map.swarm;
      observer.beforeInput = {
        sameSwarm: swarm === observer.initialSwarm,
        sameEditorRoot: editor.root === observer.initialRoot,
        swarm,
        fieldValue: field.value,
        heuristic: Array.from(swarm.heuristicValues()),
        state: window.__map.state().pc,
        steps: swarm.totalSteps(),
        returns: Array.from(swarm.laneMeanReturns()),
        episodes: Array.from(swarm.laneEpisodes()),
        observation: Array.from(swarm.observation(0)),
      };
    } catch (captureError) {
      observer.beforeInput = { captureError: String(captureError?.stack ?? captureError) };
    }
    document.removeEventListener("input", observer.inputListener, true);
  };
  window.__mapResetObserver = observer;
  document.addEventListener("input", observer.inputListener, true);
  editor.onChange = observer.wrapper;
}
function restoreMapPolicyChangeObserver() {
  const observer = window.__mapResetObserver;
  if (observer) {
    document.removeEventListener("input", observer.inputListener, true);
    observer.editor.onChange = observer.original;
  }
  delete window.__mapResetObserver;
}
// A check this browser cannot run (no adapter for it): reported, neither passed nor failed.
const unavailable = (name, reason) => {
  report.unavailable.push({ name, reason });
  console.log(`UNAVAILABLE ${name} — ${reason}`);
};

const server = createServer(async (req, res) => {
  try {
    const url = new URL(req.url, "http://localhost");
    if (!url.pathname.startsWith(BASE)) {
      res.writeHead(404).end("outside the Pages base path");
      return;
    }
    let path = normalize(join(siteDir, decodeURIComponent(url.pathname.slice(BASE.length))));
    if (path !== siteDir && !path.startsWith(siteDir + sep)) {
      res.writeHead(403).end();
      return;
    }
    if ((await stat(path).catch(() => null))?.isDirectory()) path = join(path, "index.html");
    const body = await readFile(path);
    res.writeHead(200, { "content-type": TYPES[extname(path)] ?? "application/octet-stream" }).end(body);
  } catch {
    res.writeHead(404).end("not found");
  }
});
await new Promise((ok) => server.listen(0, "127.0.0.1", ok));
const origin = `http://127.0.0.1:${server.address().port}`;
if (!socialCard) await mkdir(evidence, { recursive: true });

const { chromium } = await import(playwrightModule);
const BROWSER_ARGS = ["--enable-unsafe-swiftshader", "--ignore-gpu-blocklist", "--use-angle=swiftshader"];
// WebGPU on SwiftShader, Vulkan's software device, for the lab's CubeCL simulators.
const HARDWARE_WEBGPU_ARGS = ["--enable-unsafe-webgpu", "--enable-features=Vulkan", "--use-angle=vulkan", "--use-vulkan=native", "--disable-vulkan-surface", "--ignore-gpu-blocklist"];
const WEBGPU_ARGS = ["--enable-unsafe-webgpu", "--enable-features=Vulkan", "--use-vulkan=swiftshader", "--use-webgpu-adapter=swiftshader"];
const browser = await chromium.launch({
  executablePath: browserPath,
  args: socialCard ? BROWSER_ARGS : [...BROWSER_ARGS, "--disable-accelerated-2d-canvas"],
});

function watch(page, label) {
  const log = [];
  report.console[label] = log;
  page.on("console", (m) => log.push(`${m.type()}: ${m.text()}`));
  page.on("pageerror", (e) => log.push(`pageerror: ${e.stack ?? e.message}`));
  page.on("requestfailed", (r) => log.push(`requestfailed: ${r.url()} ${r.failure()?.errorText}`));
  page.on("response", (r) => {
    if (r.status() >= 400) log.push(`http ${r.status()}: ${r.url()}`);
  });
  return log;
}
// Scrolls a section into view at once. The page scrolls smoothly, and a locator's own scroll waits
// for the element to stop moving, which a main thread shared with a training run can delay past
// the timeout.
async function reveal(page, selector) {
  await page.evaluate(async (sel) => {
    document.querySelector(sel).scrollIntoView({ block: "center", behavior: "instant" });
    await new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done)));
  }, selector);
}
// Moves a slider as a release would: one input, then one change.
async function setSlider(page, id, value) {
  await page.evaluate(([id, value]) => {
    const input = document.getElementById(id);
    input.value = String(value);
    input.dispatchEvent(new Event("input", { bubbles: true }));
    input.dispatchEvent(new Event("change", { bubbles: true }));
  }, [id, value]);
}
const setCells = (page, n) => setSlider(page, "map-cells", n);
// The lab's lanes slider moves in powers of two.
const setLanes = (page, n) => setSlider(page, "lab-lanes", Math.log2(n));
async function waitPolicyVectors(page, expected) {
  await page.waitForFunction(({ heuristic, weights }) =>
    window.__lab.swarm.heuristicValues().length === heuristic.length &&
    window.__lab.swarm.heuristicValues().every((value, index) => value === heuristic[index]) &&
    window.__lab.swarm.editableWeights().length === weights.length &&
    window.__lab.swarm.editableWeights().every((value, index) => value === weights[index]), expected, { timeout: 10000 });
}
async function assertImmediateHeuristicValue(page, expected, locator) {
  // The input handler commits synchronously. Check the completed fill action,
  // independently of animation-frame scheduling in other open browser pages.
  const actual = await page.evaluate(() => window.__lab.swarm.heuristicValues()[0]);
  if (actual === expected) return;
  let diagnostic;
  try {
    diagnostic = await locator.evaluate((field) => {
      const lab = window.__lab;
      const editor = lab.policyEditor;
      const vector = (values) => values == null ? null : ({
        length: values.length,
        finite: Array.from(values).filter(Number.isFinite).length,
        first: Array.from(values).slice(0, 8),
      });
      return {
        field: {
          value: field.value, valid: field.validity.valid, message: field.validationMessage,
          min: field.min, max: field.max, focused: document.activeElement === field,
        },
        lab: { env: lab.env, policy: lab.policy, busy: lab.busy, error: lab.error == null ? null : String(lab.error).slice(0, 300) },
        editor: {
          env: editor?.env, policy: editor?.policy, sameSwarm: editor?.swarm === lab.swarm,
          epoch: editor?.epoch, draftRevision: editor?.draftRevision,
          draftHeuristic: vector(editor?.draft?.heuristic), appliedHeuristic: vector(editor?.applied?.heuristic),
          draftWeights: vector(editor?.draft?.weights), appliedWeights: vector(editor?.applied?.weights),
        },
        heuristic: vector(lab.swarm.heuristicValues()), weights: vector(lab.swarm.editableWeights()),
        notice: document.querySelector("#lab-policy-notice")?.textContent?.trim().slice(0, 300),
        visibility: document.visibilityState,
      };
    });
  } catch (captureError) {
    throw new Error(`Immediate heuristic edit expected ${expected}, observed ${actual}; diagnostic capture failed`, { cause: captureError });
  }
  throw new Error(`Immediate heuristic edit expected ${expected}, observed ${actual}; state: ${JSON.stringify(diagnostic)}`);
}
async function labLayout(page) {
  await page.evaluate(() => new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve))));
  return page.evaluate(() => {
    const box = (element) => {
      const { left, right, top, bottom, width, height } = element.getBoundingClientRect();
      return { left, right, top, bottom, width, height };
    };
    const stage = box(document.querySelector(".lab-stage"));
    const canvas = box(document.getElementById("lab-canvas"));
    const glow = box(document.getElementById("lab-glow"));
    const hudElement = document.querySelector(".lab-hud");
    const keysElement = document.getElementById("lab-keys");
    const hud = box(hudElement);
    const labels = [...hudElement.querySelectorAll("span")].map((element) => ({
      box: box(element),
      text: element.textContent.trim(),
      scrollWidth: element.scrollWidth,
      clientWidth: element.clientWidth,
    }));
    const keys = box(keysElement);
    const visible = (element, rect) => !element.hidden && getComputedStyle(element).display !== "none" &&
      getComputedStyle(element).visibility === "visible" && rect.width > 0 && rect.height > 0;
    return {
      stage, canvas, glow, hud, labels, keys,
      hudVisible: visible(hudElement, hud),
      keysVisible: visible(keysElement, keys),
      bitmap: [document.getElementById("lab-canvas").width, document.getElementById("lab-canvas").height],
    };
  });
}
function labLayoutIsValid(layout, controlsVisible) {
  const contains = (outer, inner) => inner.left >= outer.left - 1 && inner.top >= outer.top - 1 &&
    inner.right <= outer.right + 1 && inner.bottom <= outer.bottom + 1;
  const sameBox = (a, b) => Math.abs(a.left - b.left) <= 0.5 && Math.abs(a.top - b.top) <= 0.5 &&
    Math.abs(a.width - b.width) <= 0.5 && Math.abs(a.height - b.height) <= 0.5;
  return layout.canvas.width >= 200 && layout.canvas.height >= 200 && layout.bitmap.every((size) => size > 0) &&
    layout.hudVisible && layout.labels.length > 0 && layout.labels.every((label) => label.text && contains(layout.hud, label.box) &&
      label.scrollWidth <= label.clientWidth + 1) && layout.keysVisible === controlsVisible && contains(layout.stage, layout.canvas) &&
    contains(layout.stage, layout.hud) && (!controlsVisible || contains(layout.stage, layout.keys)) &&
    sameBox(layout.canvas, layout.glow) && layout.hud.bottom <= layout.canvas.top + 1 &&
    (controlsVisible ? layout.canvas.bottom <= layout.keys.top + 1 : layout.canvas.bottom <= layout.stage.bottom - 1);
}
async function labSnapshot(page) {
  return page.evaluate(() => {
    const swarm = window.__lab.swarm;
    return {
      env: window.__lab.env,
      lanes: swarm.lanes(),
      steps: swarm.totalSteps(),
      obs: Array.from(swarm.observation(0) ?? []),
      transition: Array.from(swarm.lastTransition(0) ?? []),
      error: window.__lab.error,
    };
  });
}
async function stepLabOnce(page) {
  const before = await page.evaluate(() => window.__lab.swarm.totalSteps());
  await page.click("#lab-once");
  await page.waitForFunction((steps) => window.__lab.swarm.totalSteps() > steps, before, { timeout: 15000 });
  return labSnapshot(page);
}
// Predicate waits, not fixed sleeps: each resolves once the state its caller reads next holds. A
// timeout (or a predicate that throws) resolves false, so the caller's check still runs and
// reports what it observed. The few remaining fixed waits are commented where they stand: each
// measures that something does not happen during an interval, or is a timing window by design.
const waitState = (page, predicate, arg = null, timeout = 10000) =>
  page.waitForFunction(predicate, arg, { timeout, polling: 50 }).then(() => true, () => false);
// The same for a Node-side condition (painted pixels, the console log).
async function until(condition, timeout, interval = 100) {
  const deadline = Date.now() + timeout;
  while (!(await condition())) {
    if (Date.now() >= deadline) return false;
    await new Promise((resolve) => setTimeout(resolve, interval));
  }
  return true;
}
// Two animation frames, so the page has drawn the state just reached; bounded if frames stall
// (the caller's pixel or layout check then fails).
const drawn = (page) =>
  page.evaluate(() => new Promise((resolve) => {
    requestAnimationFrame(() => requestAnimationFrame(resolve));
    setTimeout(resolve, 15000);
  }));
// A resized viewport has been laid out: the window reports the new width and a frame has passed.
async function resized(page, width) {
  await waitState(page, (w) => window.innerWidth === w, width, 15000);
  await drawn(page);
}
// No CSS transition is still running (the page's infinite decorative animations are not transitions).
const transitionsSettled = (page) =>
  waitState(page, () => document.getAnimations().every((a) => !(a instanceof CSSTransition) || a.playState !== "running"), null, 15000);
async function expectedLabShareHash(page) {
  return page.evaluate(() => {
    const params = new URLSearchParams();
    for (const [key, value] of Object.entries(window.__lab.state())) params.set(key, String(value));
    return `#lab?${params}`;
  });
}
// HTTP failures are recorded with their URL by the response listener, so the browser's URL-less
// "Failed to load resource" console duplicate is skipped; the root /favicon.ico lookup and the
// portfolio's /img/favicon.svg (the demo kit's favicon on both pages, fetched by full Chrome but not
// the headless shell) lie outside the Pages project path by design. Nothing else is excused.
const ROOT_FAVICONS = ["/favicon.ico", "/img/favicon.svg"];
const isRootFavicon = (url) => ROOT_FAVICONS.some((path) => url === `${origin}${path}`);
const rootFavicon = (l) => {
  const url = /^http 404: (\S+)$/.exec(l)?.[1] ?? /^requestfailed: (\S+) /.exec(l)?.[1];
  return url !== undefined && isRootFavicon(url);
};
const faults = (log) =>
  log.filter((l) => /^(pageerror|error|requestfailed|http [45])/.test(l) && !rootFavicon(l) && !/^error: Failed to load resource/.test(l));

// The GitHub repositories a published file or link may name; naming any other one fails the
// check, so the site never points at an unpublished source.
const PUBLIC_SOURCES = new Set(["andrejorsula/gymnasium_rs", "rsms/inter"]);
const GITHUB_REPOSITORY = /github\.com[/:]([\w.-]+)\/([\w.-]+)/gi;
const unlistedSource = (text) =>
  [...text.matchAll(GITHUB_REPOSITORY)].find(([, owner, name]) =>
    !PUBLIC_SOURCES.has(`${owner}/${name.replace(/\.+$/, "").replace(/\.git$/i, "")}`.toLowerCase()))?.[0];
async function* files(dir) {
  for (const entry of await readdir(dir, { withFileTypes: true })) {
    const path = join(dir, entry.name);
    if (entry.isDirectory()) yield* files(path);
    else yield path;
  }
}

// Counts WebGPU adapter requests in `window.__adapterRequests` (an init script).
function countAdapterRequests() {
  window.__adapterRequests = 0;
  const gpu = navigator.gpu;
  if (!gpu) return;
  const request = gpu.requestAdapter.bind(gpu);
  gpu.requestAdapter = (...args) => {
    window.__adapterRequests++;
    return request(...args);
  };
}
// Each visible h1, h2 and h3 must lay out as one line inside its box: `[ok, detail]` for check().
async function oneLineHeadings(page) {
  const wrapped = await page.evaluate(() =>
    [...document.querySelectorAll("h1, h2, h3")]
      .filter((h) => h.offsetParent)
      .map((h) => {
        const range = document.createRange();
        range.selectNodeContents(h);
        const lines = new Set([...range.getClientRects()].map((r) => Math.round(r.top))).size;
        return { text: h.textContent.trim(), lines, overflow: Math.round(range.getBoundingClientRect().right - h.getBoundingClientRect().right) };
      })
      .filter((h) => h.lines !== 1 || h.overflow > 1),
  );
  return [wrapped.length === 0, wrapped.map((h) => `${h.text} (${h.lines} lines, ${h.overflow} px over)`).join(" | ")];
}

// Count painted (non-transparent) pixels in a canvas.
const painted = (page, selector) =>
  page.evaluate((sel) => {
    const c = document.querySelector(sel);
    if (!c || !c.width || !c.height) return 0;
    const data = c.getContext("2d").getImageData(0, 0, c.width, c.height).data;
    let n = 0;
    for (let i = 3; i < data.length; i += 4) if (data[i] > 16) n++;
    return n;
  }, selector);
const paintedFrames = (page, selector, count) =>
  page.evaluate(([sel, count]) => new Promise((resolve) => {
    const samples = [];
    const sample = () => requestAnimationFrame(() => {
      const c = document.querySelector(sel);
      if (!c || !c.width || !c.height) samples.push(0);
      else {
        const data = c.getContext("2d").getImageData(0, 0, c.width, c.height).data;
        let n = 0;
        for (let i = 3; i < data.length; i += 4) if (data[i] > 16) n++;
        samples.push(n);
      }
      if (samples.length === count) resolve(samples);
      else sample();
    });
    sample();
  }), [selector, count]);

// The CubeCL half of the lab check, run when the page offers those simulators.
async function checkCubeclSimulators(page, log) {
  await checkSimulators(page, log, "default");
  // A second Chromium offers WebGPU on SwiftShader, so the CubeCL simulators have an adapter even
  // without a GPU. A share link names its simulator; one this browser cannot run falls back to
  // Rust and says so.
  const webgpu = await chromium.launch({ executablePath: browserPath, args: hardwareWebgpu ? HARDWARE_WEBGPU_ARGS : [...BROWSER_ARGS, ...WEBGPU_ARGS] });
  try {
    const wpage = await webgpu.newPage({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 1 });
    const wlog = watch(wpage, "lab-webgpu");
    await wpage.goto(origin + BASE + "#lab?env=pendulum&lanes=64&policy=heuristic&spread=50&sim=cubecl-cpu", { waitUntil: "load" });
    await wpage.waitForFunction(() => window.__demoReady === true, null, { timeout: 30000 });
    await wpage.waitForFunction(() => window.__lab.resident || (window.__lab.adapters && window.__lab.swarm), null, { timeout: 30000 }).catch(() => {});
    const linked = await wpage.evaluate(() => ({ sim: window.__lab.sim, resident: window.__lab.resident, adapters: window.__lab.adapters, status: document.getElementById("lab-status").textContent }));
    if (linked.adapters && !linked.adapters.cpu.reason) {
      check("a share link opens the lab on its CubeCL simulator", linked.sim === "cubecl-cpu" && linked.resident, JSON.stringify(linked));
    } else {
      check("a share link naming a simulator without an adapter falls back to Rust and says so", linked.sim === "rust" && /CubeCL CPU/.test(linked.status), JSON.stringify(linked));
    }
    await checkSimulators(wpage, wlog, hardwareWebgpu ? "webgpu-hardware" : "webgpu");
    await wpage.close();
  } finally {
    await webgpu.close();
  }
}

// Switches the lab through every simulator the page offers and back to Rust. Each CubeCL option
// must be on exactly when its adapter exists, then step and draw the lab with the same physics.
// Headless Chromium has SwiftShader at most, so a CubeCL run here shows that the page drives the
// CubeCL kernels; it is never GPU evidence.
async function checkSimulators(page, log, label) {
  await reveal(page, "#lab");
  const probe = await page.evaluate(async () => {
    await window.__lab.probing;
    const buttons = [...document.querySelectorAll("#lab-sim button")].map((b) => ({ value: b.dataset.value, disabled: b.disabled, title: b.title }));
    return { adapters: window.__lab.adapters, buttons };
  });
  const reasons = { rust: null, "cubecl-cpu": probe.adapters.cpu.reason || null, "cubecl-gpu": probe.adapters.gpu.reason || null };
  check(
    `${label}: Rust is always offered and each CubeCL simulator exactly when its adapter exists`,
    probe.buttons.length === 3 && probe.buttons.every((b) => b.disabled === Boolean(reasons[b.value])),
    JSON.stringify(probe),
  );
  const physics = () =>
    page.evaluate(() => {
      const { sim, ...rest } = window.__lab.state();
      return JSON.stringify(rest);
    });
  const start = await physics();
  for (const sim of ["cubecl-cpu", "cubecl-gpu"]) {
    const name = `${label}: ${sim} steps and draws the lab with the same physics`;
    if (reasons[sim]) {
      unavailable(name, reasons[sim]);
      continue;
    }
    await page.click(`#lab-sim button[data-value="${sim}"]`);
    const settled = await page
      .waitForFunction(() => window.__lab.resident || window.__lab.sim === "rust", null, { timeout: 30000 })
      .then(() => true, () => false);
    // Predicate waits, not fixed sleeps: the resident swarm must advance past `from` within the
    // timeout, then two animation frames let the canvas draw that state before it is sampled.
    const from = await page.evaluate(() => window.__lab.swarm?.totalSteps() ?? 0);
    const advanceStarted = Date.now();
    const advanced = await page
      .waitForFunction((steps) => (window.__lab.swarm?.totalSteps() ?? 0) > steps, from, { timeout: 15000 })
      .then(() => true, () => false);
    const advanceMs = Date.now() - advanceStarted;
    await page.evaluate(
      () =>
        new Promise((resolve) => {
          requestAnimationFrame(() => requestAnimationFrame(resolve));
          setTimeout(resolve, 5000); // upper bound if frames stall; px then fails the check
        }),
    );
    const run = await page.evaluate(() => ({
      sim: window.__lab.sim,
      resident: window.__lab.resident,
      steps: window.__lab.swarm?.totalSteps() ?? 0,
      error: window.__lab.error,
      notice: window.__lab.notice,
      adapter: window.__lab.swarm?.adapterLabel() ?? "",
      id: document.getElementById("lab-id").textContent,
      hint: document.getElementById("lab-sim-hint").textContent,
    }));
    const px = await painted(page, "#lab-canvas");
    const evidenceKind = sim === "cubecl-cpu" || /\(software\)/.test(run.hint) ? "software adapter: page behavior only, not GPU evidence" : "hardware adapter";
    const kept = (await physics()) === start;
    await page.locator(".lab").screenshot({ path: join(evidence, `03-lab-${label}-${sim}.png`) });
    check(
      name,
      settled && advanced && run.sim === sim && run.resident && run.error === null && run.steps > from && px > 2000 && kept && faults(log).length === 0,
      `${JSON.stringify(run)}; ${run.steps - from} steps, first advance after ${advanceMs} ms; ${px} px; physics kept ${kept}; ${evidenceKind}; ${faults(log).join(" | ")}`,
    );
  }
  await page.click('#lab-sim button[data-value="rust"]');
  await waitState(page, () => window.__lab.sim === "rust" && !window.__lab.resident && window.__lab.swarm != null, null, 30000);
  const back = await page.evaluate(() => ({ sim: window.__lab.sim, resident: window.__lab.resident, error: window.__lab.error, id: document.getElementById("lab-id").textContent }));
  const kept = (await physics()) === start;
  check(
    `${label}: switching back to Rust keeps the physics`,
    back.sim === "rust" && !back.resident && back.error === null && / · Rust$/.test(back.id) && kept && faults(log).length === 0,
    `${JSON.stringify(back)}; physics kept ${kept}; ${faults(log).join(" | ")}`,
  );
  // Every environment steps on a CubeCL simulator: discrete, box and pixel rows each take their
  // own action upload. One available simulator suffices; the Rust lab runs them all above.
  const sweep = ["cubecl-gpu", "cubecl-cpu"].find((sim) => !reasons[sim]);
  if (!sweep) return;
  await page.click(`#lab-sim button[data-value="${sweep}"]`);
  // Only these rows have resident twins; CartPole and Acrobot run Control Suite forms without one.
  for (const env of ["mountaincar", "pendulum", "flappy", "pointmass"]) {
    await page.selectOption("#lab-env", env);
    await page
      .waitForFunction((env) => window.__lab.env === env && (window.__lab.resident || window.__lab.error !== null || window.__lab.sim === "rust"), env, { timeout: 30000 })
      .catch(() => {});
    const from = await page.evaluate(() => window.__lab.swarm?.totalSteps() ?? 0);
    const advanceStarted = Date.now();
    await waitState(page, (steps) => (window.__lab.swarm?.totalSteps() ?? 0) > steps, from, 15000);
    await until(async () => (await painted(page, "#lab-canvas")) > 2000, 10000);
    const advanceMs = Date.now() - advanceStarted;
    const run = await page.evaluate(() => ({
      env: window.__lab.env,
      sim: window.__lab.sim,
      resident: window.__lab.resident,
      steps: window.__lab.swarm?.totalSteps() ?? 0,
      error: window.__lab.error,
      notice: window.__lab.notice,
    }));
    const px = await painted(page, "#lab-canvas");
    check(
      `${label}: ${sweep} steps ${env}`,
      run.env === env && run.sim === sweep && run.resident && run.error === null && run.steps > from && px > 2000 && faults(log).length === 0,
      `${JSON.stringify(run)}; ${run.steps - from} steps, drawn within ${advanceMs} ms; ${px} px; ${faults(log).join(" | ")}`,
    );
  }
  await page.selectOption("#lab-env", "cartpole");
  await page.click('#lab-sim button[data-value="rust"]');
  await waitState(page, () => window.__lab.env === "cartpole" && window.__lab.sim === "rust" && !window.__lab.resident && window.__lab.swarm != null, null, 30000);
}

if (socialCard) {
  const card = await browser.newPage({ viewport: { width: 1200, height: 630 }, deviceScaleFactor: 1 });
  // Social cards keep the kit's light scheme.
  await card.goto(origin + BASE + "?still=240#light", { waitUntil: "load" });
  await card.waitForFunction(() => window.__demoReady === true, null, { timeout: 30000 });
  await card.evaluate(() => document.fonts.ready);
  await card.screenshot({ path: resolve(socialCard), animations: "disabled", caret: "hide" });
  await browser.close();
  server.close();
  console.log(`wrote ${resolve(socialCard)}`);
  process.exit(0);
}

let browserCdp;
try {
  browserCdp = await browser.newBrowserCDPSession();
  const browserVersion = await browserCdp.send("Browser.getVersion");
  const systemInfo = await browserCdp.send("SystemInfo.getInfo");
  const backend = {
    product: browserVersion.product,
    revision: browserVersion.revision,
    canvas2d: systemInfo.gpu.featureStatus?.["2d_canvas"],
    gpuCompositing: systemInfo.gpu.featureStatus?.gpu_compositing,
    glRenderer: systemInfo.gpu.auxAttributes?.glRenderer,
  };
  report.browserBackend = backend;
  await writeFile(join(evidence, "browser-backend.json"), JSON.stringify({ browserVersion, systemInfo }, null, 2));
  // CI's headless shell renders GL on SwiftShader. A host browser under --hardware-webgpu keeps
  // software Canvas2D but composites on the host GPU, so only its renderer is recorded.
  check(
    hardwareWebgpu
      ? "primary browser uses software Canvas2D (host GL renderer recorded)"
      : "primary browser uses the recorded software Canvas2D backend",
    backend.canvas2d === "disabled_software" && backend.gpuCompositing === "enabled" &&
      typeof backend.glRenderer === "string" && (hardwareWebgpu || backend.glRenderer.includes("SwiftShader")),
    JSON.stringify(backend),
  );

  // ------------------------------------------------------------ landing page
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 1 });
  const log = watch(page, "landing");
  await page.addInitScript(countAdapterRequests);
  const response = await page.goto(origin + BASE, { waitUntil: "load" });
  check("landing page responds 200", response?.status() === 200, String(response?.status()));
  await page.waitForFunction(() => window.__demoReady === true, null, { timeout: 30000 });
  // The lists and catalog cards the next checks read are built, and the wall has drawn.
  await waitState(page, () => document.querySelectorAll(".card .toggle").length > 0 &&
    document.querySelectorAll("#lab-env option").length > 0 && document.querySelectorAll("#map-env option").length > 0 &&
    window.__lab?.swarm != null && window.__map?.swarm != null, null, 30000);
  await drawn(page);
  const policyDetailsInitiallyClosed = await page.evaluate(() =>
    ["lab-policy-details", "map-policy-details"].every((id) => document.getElementById(id)?.open === false));
  check("Lab and map policy controls start collapsed on a fresh page", policyDetailsInitiallyClosed,
    JSON.stringify(await page.evaluate(() => Object.fromEntries(["lab-policy-details", "map-policy-details"].map((id) => [id, document.getElementById(id)?.open ?? null])))));
  const mapDefault = await page.evaluate(() => [window.__map.env, window.__map.x]);
  const bridgeIds = await page.evaluate(() => [...window.wasmBindings.environmentIds()]);
  check("the browser bridge retains the explicit 18-environment native set", bridgeIds.length === NATIVE_ENVS.length && NATIVE_ENVS.every((id) => bridgeIds.includes(id)), JSON.stringify(bridgeIds));
  const publicIds = await page.evaluate((canonicalIds) => ({
    lab: [...document.querySelectorAll("#lab-env option")].map((option) => option.value),
    map: [...document.querySelectorAll("#map-env option")].map((option) => option.value),
    cards: [...document.querySelectorAll(".card .id")].map((el) => Object.keys(canonicalIds).find((id) => canonicalIds[id] === el.textContent)),
  }), PUBLIC_ENV_IDS);
  const publicOrder = Object.values(publicIds).every((ids) => JSON.stringify(ids) === JSON.stringify(EXPECTED_ENVS));
  check("lab, map, and cards expose the curated nine followed by six added catalog rows, in order", publicOrder, JSON.stringify(publicIds));
  const catalogHeading = await page.locator("#arcade h2").textContent();
  check("the environment catalog uses its requested heading", catalogHeading?.trim() === "Environment Catalog", catalogHeading?.trim() ?? "missing heading");
  const cardPolicies = await page.evaluate((curatedCount) => [...document.querySelectorAll(".card .toggle")].map((button, cardIndex) => {
    const start = button.dataset.policy;
    const cycle = [];
    for (let index = 0; index < (cardIndex < curatedCount ? 3 : 2); index += 1) {
      button.click();
      cycle.push(button.dataset.policy);
    }
    return { start, end: button.dataset.policy, cycle, label: button.textContent.trim() };
  }), CURATED_ENVS.length);
  check("curated cards cycle RL policy, Heuristic, Random; added cards cycle Heuristic, Random", cardPolicies.length === EXPECTED_ENVS.length && cardPolicies.every(({ start, end, cycle, label }, index) => {
    const expected = index < CURATED_ENVS.length ? ["rl", "heuristic", "random"] : ["heuristic", "random"];
    const startIndex = expected.indexOf(start);
    return startIndex >= 0 && start === end && cycle.length === expected.length &&
      cycle.every((policy, turn) => policy === expected[(startIndex + turn + 1) % expected.length]) &&
      ({ rl: "RL policy", heuristic: "Heuristic", random: "Random" })[end] === label;
  }), JSON.stringify(cardPolicies));
  check("excluded native environments stay out of every public environment list", Object.values(publicIds).every((ids) => ids.every((id) => !["blackjack", "gridworld", "reacher", "mountaincarcontinuous", "landercontinuous", "cartpolebalance", "suiteswingup", "acrobotswingup", "frozenlake", "cliffwalking"].includes(id))), JSON.stringify(publicIds));
  // The portfolio's demo kit (v1) asks a full-page demo for a header link to / and a footer link
  // to /demos/, both with class demo-home (hidden when embedded), and for /img/favicon.svg.
  const headerNavigation = await page.evaluate(() => {
    const hrefs = (selector) => [...document.querySelectorAll(selector)].map((link) => link.getAttribute("href"));
    const shown = (selector) => [...document.querySelectorAll(selector)].every((link) => link.getClientRects().length > 0);
    const sectionLinks = hrefs("header.nav nav a:not(.demo-home)");
    return {
      sectionLinks,
      validSections: sectionLinks.every((href) => href?.startsWith("#") && document.querySelector(href)),
      headerHome: hrefs("header.nav a.demo-home"),
      footerHome: hrefs("footer a.demo-home"),
      homeShown: shown("a.demo-home"),
      icons: [...document.querySelectorAll('link[rel~="icon"]')].map((link) => `${link.getAttribute("type")} ${link.getAttribute("href")}`),
    };
  });
  check("header keeps valid section navigation", headerNavigation.validSections && headerNavigation.sectionLinks.join() === "#arcade,#lab,#map,#train,#code", JSON.stringify(headerNavigation));
  check("the kit's way back is shown: a header demo-home link to / and a footer one to /demos/", headerNavigation.headerHome.join() === "/" && headerNavigation.footerHome.join() === "/demos/" && headerNavigation.homeShown, JSON.stringify(headerNavigation));
  check("the favicon is the portfolio's /img/favicon.svg", headerNavigation.icons.join() === "image/svg+xml /img/favicon.svg", JSON.stringify(headerNavigation.icons));
  const bridgeCaps = await page.evaluate((ids) => Object.fromEntries(ids.map((id) => [id, window.wasmBindings.maxLanes(id)])), NATIVE_ENVS);
  check("native WASM lane ceilings retain existing caps; RGB rows cap at 256 and Shepherd at 1,024", NATIVE_ENVS.every((id) => bridgeCaps[id] === MAX_LANES(id)), JSON.stringify(bridgeCaps));
  const rapierCapacity = await page.evaluate(({ ids, obsLengths, discreteActions, actionWidths }) => ids.map((id) => {
    let swarm;
    let summary;
    try {
      swarm = new window.wasmBindings.Swarm(id, 1024, 42);
      const initial = Array.from({ length: 1024 }, (_, lane) => Array.from(swarm.observation(lane) ?? []));
      const initialScene = Array.from(swarm.scenes(1024));
      swarm.step("random", new Float32Array(0), 1);
      const observations = Array.from({ length: 1024 }, (_, lane) => Array.from(swarm.observation(lane) ?? []));
      const transitions = Array.from({ length: 1024 }, (_, lane) => Array.from(swarm.lastTransition(lane) ?? []));
      const scene = Array.from(swarm.scenes(1024));
      const bounds = Array.from(swarm.actionBounds());
      const width = actionWidths[id];
      const actionsValid = transitions.every((transition) => transition.length === 4 + width && transition.every(Number.isFinite) &&
        (transition[1] === 0 || transition[1] === 1) && (transition[2] === 0 || transition[2] === 1) &&
        (discreteActions[id]
          ? Number.isInteger(transition[4]) && transition[4] >= 0 && transition[4] < discreteActions[id]
          : transition.slice(4).every((value, axis) => value >= bounds[2 * axis] && value <= bounds[2 * axis + 1])));
      summary = {
        id,
        cap: window.wasmBindings.maxLanes(id),
        lanes: swarm.lanes(),
        steps: swarm.totalSteps(),
        initialValid: initial.length === 1024 && initial.every((obs) => obs.length === obsLengths[id] && obs.every(Number.isFinite)),
        observationsValid: observations.length === 1024 && observations.every((obs) => obs.length === obsLengths[id] && obs.every(Number.isFinite)),
        transitionsValid: actionsValid,
        scenesValid: initialScene.length > 0 && scene.length > 0 && initialScene.every(Number.isFinite) && scene.every(Number.isFinite),
      };
    } catch (error) {
      summary = { id, error: String(error?.stack ?? error) };
    } finally {
      if (swarm) {
        swarm.free();
        summary.freed = true;
      }
    }
    return summary;
  }), {
    ids: [...NATIVE_RAPIER_ENVS], obsLengths: OBS_LENGTHS, discreteActions: DISCRETE_ACTIONS,
    actionWidths: CONTINUOUS_ACTION_WIDTHS,
  });
  check("Rapier bridges construct and step 1,024 lanes with finite observations, scenes, and cleanup", rapierCapacity.length === 4 && rapierCapacity.every((row) =>
    row.cap === 1024 && row.lanes === 1024 && row.steps === 1024 && row.initialValid && row.observationsValid && row.transitionsValid && row.scenesValid && row.freed), JSON.stringify(rapierCapacity));
  const bridgeWidths = Object.fromEntries(NATIVE_ENVS.map((id) => [id, actionWidth(id)]));
  const nativeSmoke = await page.evaluate(({ ids, discreteActions, actionWidths }) => ids.map((id) => {
    let swarm;
    let row;
    try {
      swarm = new window.wasmBindings.Swarm(id, 1, 42);
      const initial = Array.from(swarm.observation(0));
      const initialScene = Array.from(swarm.scenes(1));
      const action = new Float32Array(0);
      swarm.step("random", action, 1);
      const observation = Array.from(swarm.observation(0));
      const transition = Array.from(swarm.lastTransition(0));
      const scene = Array.from(swarm.scenes(1));
      const bounds = Array.from(swarm.actionBounds());
      const discrete = discreteActions[id] ?? 0;
      const maskedActions = id === "tsp" ? 20 : id === "fourinarow" ? 7 : 0;
      const legalAction = !maskedActions || initial.slice(-maskedActions)[transition[4]] === 1;
      const validAction = legalAction && (discrete
        ? Number.isInteger(transition[4]) && transition[4] >= 0 && transition[4] < discrete
        : transition.slice(4).every((value, axis) => value >= bounds[2 * axis] && value <= bounds[2 * axis + 1]));
      row = {
        id,
        envId: swarm.envId(),
        steps: swarm.totalSteps(),
        initialLength: initial.length,
        observationLength: observation.length,
        observationFinite: observation.every(Number.isFinite) && initial.every(Number.isFinite),
        discreteActions: swarm.discreteActions(),
        transitionLength: transition.length,
        transitionFinite: transition.every(Number.isFinite),
        reward: transition[0],
        flags: transition.slice(1, 3),
        episodeStep: transition[3],
        actionWidth: actionWidths[id],
        validAction,
        boundsValid: discrete > 0 || (bounds.length === 2 * actionWidths[id] && bounds.every(Number.isFinite)),
        scenesValid: [initialScene, scene].every((packed) => packed.length > 2 && packed[0] === 1 && packed[1] > 0 && packed.every(Number.isFinite)),
      };
    } catch (error) {
      row = { id, error: String(error) };
    } finally {
      if (swarm) {
        swarm.free();
        if (row) row.freed = true;
      }
    }
    return row;
  }), { ids: NATIVE_ENVS, discreteActions: DISCRETE_ACTIONS, actionWidths: bridgeWidths });
  const nativeSmokeValid = nativeSmoke.length === NATIVE_ENVS.length && nativeSmoke.every((row) =>
    row.steps === 1 && row.initialLength === OBS_LENGTHS[row.id] && row.observationLength === OBS_LENGTHS[row.id] && row.observationFinite &&
    row.discreteActions === (DISCRETE_ACTIONS[row.id] ?? 0) &&
    row.transitionLength === 4 + bridgeWidths[row.id] && row.transitionFinite && Number.isFinite(row.reward) &&
    row.flags?.length === 2 && row.flags.every((flag) => flag === 0 || flag === 1) && Number.isFinite(row.episodeStep) && row.episodeStep >= 1 &&
    row.actionWidth === bridgeWidths[row.id] && row.validAction && row.boundsValid && row.scenesValid && row.freed);
  check("12 native WASM bridges construct, take one random step, return finite state and scenes, then free", nativeSmokeValid, JSON.stringify(nativeSmoke));
  const nativeSuccessProbe = await page.evaluate(() => {
    const swarm = new window.wasmBindings.Swarm("pusher", 1, 812);
    swarm.step("manual", new Float32Array([0, 0]), 1);
    return {
      success: swarm.lastSuccess(0),
      transition: Array.from(swarm.lastTransition(0)),
    };
  });
  check(
    "WASM lastSuccess exposes Pusher native info without changing packed lastTransition",
    typeof nativeSuccessProbe.success === "boolean" && nativeSuccessProbe.transition.length === 6,
    JSON.stringify(nativeSuccessProbe),
  );
  const seed64Check = await page.evaluate(() => {
    const rejected = ["01", "+1", "-1", "18446744073709551616"].map((seed) => {
      try {
        window.wasmBindings.Swarm.withSeed64("taxi", 1, seed);
        return false;
      } catch {
        return true;
      }
    });
    const highBitSeed = "9223372036854775808";
    let first;
    let second;
    let highBitAccepted;
    try {
      first = window.wasmBindings.Swarm.withSeed64("taxi", 1, highBitSeed);
      second = window.wasmBindings.Swarm.withSeed64("taxi", 1, highBitSeed);
      first.step("random", new Float32Array(0), 1);
      second.step("random", new Float32Array(0), 1);
      highBitAccepted = Array.from(first.lastTransition(0)).every(Number.isFinite) &&
        JSON.stringify(Array.from(first.lastTransition(0))) === JSON.stringify(Array.from(second.lastTransition(0)));
    } finally { first?.free(); second?.free(); }
    return { rejected, highBitAccepted };
  });
  check(
    "WASM withSeed64 rejects noncanonical and out-of-range seed strings",
    seed64Check.rejected.length === 4 && seed64Check.rejected.every(Boolean),
    JSON.stringify(seed64Check.rejected),
  );
  check(
    "WASM Taxi constructor accepts the exact u64 high-bit seed string deterministically",
    seed64Check.highBitAccepted,
    JSON.stringify(seed64Check),
  );
  const policySmoke = await page.evaluate(({ ids, obsLengths, discreteActions, actionWidths, trainedIds }) => ids.map((id) => {
    let swarm;
    let rl;
    let clone;
    let row;
    try {
      swarm = new window.wasmBindings.Swarm(id, 1, 617);
      const heuristicInfo = JSON.parse(swarm.heuristicInfo());
      const heuristicDefaults = Array.from(swarm.heuristicValues());
      const heuristicSchema = heuristicInfo.version === 1 && heuristicInfo.env === id &&
        Array.isArray(heuristicInfo.parameters) && heuristicInfo.parameters.length === heuristicDefaults.length &&
        heuristicInfo.parameters.length > 0 && heuristicInfo.parameters.every((parameter, index) =>
          parameter.name && parameter.label && parameter.description && Number.isFinite(parameter.min) && Number.isFinite(parameter.max) &&
          Number.isFinite(parameter.step) && parameter.step > 0 && Math.fround(parameter.min) <= Math.fround(parameter.max) && Math.fround(parameter.min) <= heuristicDefaults[index] && heuristicDefaults[index] <= Math.fround(parameter.max) &&
          Number.isFinite(parameter.default) && Math.fround(parameter.default) === heuristicDefaults[index]);
      const heuristicEdit = heuristicDefaults.slice();
      const firstParameter = heuristicInfo.parameters[0];
      heuristicEdit[0] = heuristicEdit[0] < Math.fround(firstParameter.max) ? Math.fround(firstParameter.max) : Math.fround(firstParameter.min);
      swarm.setHeuristicValues(new Float32Array(heuristicEdit));
      const heuristicAccepted = Array.from(swarm.heuristicValues()).every((value, i) => value === heuristicEdit[i]);
      let heuristicRejected = false;
      try { swarm.setHeuristicValues(new Float32Array([Number.NaN])); } catch { heuristicRejected = true; }
      let heuristicRangeRejected = false;
      const badHeuristic = heuristicEdit.slice();
      badHeuristic[0] = Math.fround(Math.fround(firstParameter.max) + Math.max(Math.fround(firstParameter.step), 1));
      try { swarm.setHeuristicValues(new Float32Array(badHeuristic)); } catch { heuristicRangeRejected = true; }
      const heuristicAtomic = heuristicRejected && heuristicRangeRejected && Array.from(swarm.heuristicValues()).every((value, i) => value === heuristicEdit[i]);
      const integerParameter = heuristicInfo.parameters.find((parameter) => Number.isInteger(parameter.step));
      let integerRejected = true;
      if (integerParameter) {
        const integerIndex = heuristicInfo.parameters.indexOf(integerParameter);
        const fractional = heuristicDefaults.slice();
        fractional[integerIndex] = heuristicDefaults[integerIndex] + 0.5;
        try { swarm.setHeuristicValues(new Float32Array(fractional)); integerRejected = false; } catch { /* expected */ }
        integerRejected = integerRejected && Array.from(swarm.heuristicValues()).every((value, i) => value === heuristicEdit[i]);
      }
      const maskedActions = id === "tsp" ? 20 : id === "fourinarow" ? 7 : 0;
      const heuristicMask = Array.from(swarm.observation(0)).slice(-maskedActions);
      swarm.step("heuristic", new Float32Array(0), 1);
      const heuristicTransition = Array.from(swarm.lastTransition(0));
      const heuristicAction = heuristicTransition.slice(4);
      const bounds = Array.from(swarm.actionBounds());
      const actionValid = discreteActions[id]
        ? heuristicAction.length === 1 && Number.isInteger(heuristicAction[0]) && heuristicAction[0] >= 0 && heuristicAction[0] < discreteActions[id]
        : heuristicAction.length === actionWidths[id] && heuristicAction.every((value, axis) => Number.isFinite(value) && value >= bounds[axis * 2] && value <= bounds[axis * 2 + 1]);
      const heuristicStepped = (!maskedActions || heuristicMask[heuristicAction[0]] === 1) && swarm.totalSteps() === 1 && heuristicTransition.every(Number.isFinite) && actionValid;
      swarm.resetHeuristic();
      const heuristicReset = Array.from(swarm.heuristicValues()).every((value, i) => value === heuristicDefaults[i]);

      const editableInfo = JSON.parse(swarm.editablePolicyInfo());
      const editableDefaults = Array.from(swarm.editableWeights());
      const layers = editableInfo.layers;
      const inputContract = editableInfo.raw_input_dim === obsLengths[id] && editableInfo.feature_input_dim === layers[0]?.input &&
        (id === "taxi"
          ? editableInfo.preprocessing === "gymnasium.taxi_one_hot_v1" && editableInfo.feature_input_dim === 500 &&
            layers.length === 2 && layers[0].input === 500 && layers[0].output === 6 &&
            layers[1].input === 6 && layers[1].output === 6
          : id === "flappy"
            ? (trainedIds.includes(id)
              ? editableInfo.source === "trained" && editableInfo.preprocessing === "gymnasium.flappy_pixels_v1" &&
                editableInfo.model.endsWith(":gymnasium.flappy_pixels_v1") && editableInfo.feature_input_dim === 6 && layers[0].input === 6
              : editableInfo.source === "untrained" && editableInfo.preprocessing === "identity" &&
                editableInfo.model === "deterministic-tiny8-tanh-v1" && editableInfo.feature_input_dim === 256 && layers[0].input === 256)
            : editableInfo.preprocessing === "identity" && editableInfo.feature_input_dim === obsLengths[id] && layers[0].input === obsLengths[id]);
      const editableSchema = editableInfo.version === 1 && editableInfo.env === id && typeof editableInfo.model === "string" && editableInfo.model.length > 0 &&
        ["trained", "untrained"].includes(editableInfo.source) && editableInfo.parameter_count === editableDefaults.length &&
        editableDefaults.length > 0 && editableInfo.min === -100 && editableInfo.max === 100 &&
        Array.isArray(layers) && layers.length > 0 && inputContract &&
        layers.every((layer, index) => Number.isInteger(layer.input) && Number.isInteger(layer.output) && layer.input > 0 && layer.output > 0 &&
          layer.label === `layer ${index + 1}` && (index === 0 || layers[index - 1].output === layer.input) &&
          Number.isInteger(layer.weight_offset) && Number.isInteger(layer.bias_offset) &&
          layer.weight_offset + layer.input * layer.output <= editableDefaults.length && layer.bias_offset + layer.output <= editableDefaults.length) &&
        layers.at(-1).output === (discreteActions[id] ?? actionWidths[id]) &&
        editableDefaults.every((value) => Number.isFinite(value) && value >= editableInfo.min && value <= editableInfo.max) &&
        (trainedIds.includes(id) ? editableInfo.source === "trained" : editableInfo.source === "untrained");
      const editableEdit = editableDefaults.slice();
      const lastLayer = layers.at(-1);
      const biasIndex = lastLayer.bias_offset;
      editableEdit[biasIndex] = Math.min(editableInfo.max, editableEdit[biasIndex] + 0.5);
      if (editableEdit[biasIndex] === editableDefaults[biasIndex]) editableEdit[biasIndex] = Math.max(editableInfo.min, editableEdit[biasIndex] - 0.5);
      swarm.setEditableWeights(new Float32Array(editableEdit));
      // The bridge stores f32 values. Compare with the exact JS-visible result of that typed
      // conversion; editableEdit can retain extra f64 bits after its arithmetic above.
      const editableExpected = Array.from(new Float32Array(editableEdit));
      const editableAccepted = Array.from(swarm.editableWeights()).every((value, i) => value === editableExpected[i]);
      let editableRejected = false;
      try { swarm.setEditableWeights(new Float32Array([...editableEdit, 0])); } catch { editableRejected = true; }
      let editableRangeRejected = false;
      const badEditable = editableEdit.slice();
      badEditable[0] = editableInfo.max + 1;
      try { swarm.setEditableWeights(new Float32Array(badEditable)); } catch { editableRangeRejected = true; }
      const editableAtomic = editableRejected && editableRangeRejected && Array.from(swarm.editableWeights()).every((value, i) => value === editableExpected[i]);
      const editableBefore = swarm.totalSteps();
      const editableMask = Array.from(swarm.observation(0)).slice(-maskedActions);
      swarm.step("editable", new Float32Array(0), 1);
      const editableTransition = Array.from(swarm.lastTransition(0));
      const editableAction = editableTransition.slice(4);
      const editableActionValid = discreteActions[id]
        ? editableAction.length === 1 && Number.isInteger(editableAction[0]) && editableAction[0] >= 0 && editableAction[0] < discreteActions[id]
        : editableAction.length === actionWidths[id] && editableAction.every((value, axis) => Number.isFinite(value) && value >= bounds[axis * 2] && value <= bounds[axis * 2 + 1]);
      const editableStepped = (!maskedActions || editableMask[editableAction[0]] === 1) && swarm.totalSteps() === editableBefore + 1 && editableTransition.every(Number.isFinite) && editableActionValid;
      swarm.resetEditablePolicy();
      const editableReset = Array.from(swarm.editableWeights()).every((value, i) => value === editableDefaults[i]);

      let rlParity = true;
      if (trainedIds.includes(id)) {
        rl = new window.wasmBindings.Swarm(id, 1, 617);
        clone = new window.wasmBindings.Swarm(id, 1, 617);
        rl.step("rl", new Float32Array(0), 1);
        clone.step("editable", new Float32Array(0), 1);
        const rlAction = Array.from(rl.lastTransition(0)).slice(4);
        const cloneAction = Array.from(clone.lastTransition(0)).slice(4);
        rlParity = rlAction.length === cloneAction.length && rlAction.every((value, i) => Math.abs(value - cloneAction[i]) <= 1e-6);
      }
      row = { id, heuristicSchema, heuristicAccepted, heuristicAtomic, integerRejected, heuristicStepped, heuristicReset,
        editableSchema, editableAccepted, editableAtomic, editableStepped, editableReset, rlParity,
        heuristicCount: heuristicDefaults.length, editableCount: editableDefaults.length, source: editableInfo.source };
    } catch (error) {
      row = { id, error: String(error) };
    } finally {
      swarm?.free();
      rl?.free();
      clone?.free();
    }
    return row;
  }), { ids: NATIVE_ENVS, obsLengths: OBS_LENGTHS, discreteActions: DISCRETE_ACTIONS, actionWidths: bridgeWidths,
    trainedIds: Object.keys(await page.evaluate(() => window.__lab.pretrainedPolicies() ?? {})) });
  const policySmokeValid = policySmoke.length === NATIVE_ENVS.length && policySmoke.every((row) =>
    row.heuristicSchema && row.heuristicAccepted && row.heuristicAtomic && row.integerRejected && row.heuristicStepped && row.heuristicReset &&
    row.editableSchema && row.editableAccepted && row.editableAtomic && row.editableStepped && row.editableReset && row.rlParity);
  check("18 WASM policies validate defaults, edits, resets, and bounded actions; shipped clones match RL", policySmokeValid, JSON.stringify(policySmoke));
  const envs = Number((await page.textContent("#stat-envs")).replace(/,/g, ""));
  check("hero wall hosts live environments", envs >= 12, `${envs} cells`);
  const steps1 = await page.textContent("#stat-steps");
  await waitState(page, (before) => document.getElementById("stat-steps").textContent !== before, steps1, 15000);
  const steps2 = await page.textContent("#stat-steps");
  check("step counter advances", steps1 !== steps2, `${steps1} -> ${steps2}`);
  const wallPixels = await painted(page, "#wall");
  check("hero wall paints scenes", wallPixels > 20000, `${wallPixels} px`);
  const info = await page.textContent("#build-info");
  check("build info is shown", /Built from|Local build/.test(info), info.trim());
  const pretrainedPolicies = await page.evaluate(() => window.__lab.pretrainedPolicies());
  const pretrainedEntries = Object.entries(pretrainedPolicies ?? {});
  const taxiPolicy = pretrainedPolicies?.taxi ?? null;
  const taxiPreprocessing = taxiPolicy?.preprocessing;
  const taxiLayers = taxiPolicy?.layers;
  const taxiArtifactContract = Boolean(taxiPolicy) && (
    taxiPolicy.schema === "oniro.policy/2-draft" && taxiPolicy.env_id === "rs/toy_text/taxi" &&
    taxiPolicy.family === "q_learning" && taxiPreprocessing?.id === "gymnasium.taxi_one_hot_v1" &&
    taxiPreprocessing.raw_input === 4 && taxiPreprocessing.model_input === 500 &&
    Array.isArray(taxiLayers) && taxiLayers.length === 2 &&
    taxiLayers[0]?.activation === "none" && taxiLayers[1]?.activation === "none" &&
    taxiPolicy.cost?.parameters === 3048 && taxiPolicy.cost?.bytes === 12192
  );
  const taxiAvailabilityMatchesExpected = Boolean(taxiPolicy) === RL_ENVS.has("taxi");
  check(
    "Taxi RL availability matches the qualified expected set; any installed artifact must use v2 preprocessing",
    taxiAvailabilityMatchesExpected && (!taxiPolicy || taxiArtifactContract),
    JSON.stringify({ expected: RL_ENVS.has("taxi"), installed: Boolean(taxiPolicy), contract: taxiArtifactContract,
      schema: taxiPolicy?.schema, env_id: taxiPolicy?.env_id, family: taxiPolicy?.family, preprocessing: taxiPreprocessing,
      layers: taxiLayers, cost: taxiPolicy?.cost,
      pending: !taxiPolicy && !RL_ENVS.has("taxi") ? "copy qualified q_learning actor into web/site/policies/ before adding Taxi to RL_ENVS" : null }),
  );
  const taxiTerminalProbe = await page.evaluate(() => {
    const swarm = window.wasmBindings.Swarm.withSeed64("taxi", 1, "2030101504");
    try {
      let transition = [];
      let postResetObservation = [];
      let steps = 0;
      while (steps < 200) {
        swarm.step("heuristic", new Float32Array(0), 1);
        steps += 1;
        transition = Array.from(swarm.lastTransition(0));
        postResetObservation = Array.from(swarm.observation(0));
        if (transition[1] === 1 || transition[2] === 1) break;
      }
      const delivered = transition[1] === 1 && transition[2] === 0 && transition[0] === 20 &&
        transition[4] === 5 && transition[3] <= 200;
      // A successful terminal observation has passenger === destination. Same-step autoreset
      // replaces it with a fresh state, so this naive predicate cannot identify that delivery.
      const naiveObservationSuccess = postResetObservation[2] === postResetObservation[3];
      return {
        delivered,
        steps,
        transition,
        postResetObservation,
        autoreset: Array.from(swarm.freshLanes(1))[0] === 1,
        naiveObservationSuccess,
      };
    } finally {
      swarm.free();
    }
  });
  check(
    "Taxi delivery uses the terminal transition across same-step autoreset",
    taxiTerminalProbe.delivered && taxiTerminalProbe.autoreset && taxiTerminalProbe.steps <= 200 &&
      taxiTerminalProbe.postResetObservation.length === 4 && taxiTerminalProbe.postResetObservation.every(Number.isFinite) &&
      !taxiTerminalProbe.naiveObservationSuccess,
    JSON.stringify(taxiTerminalProbe),
  );
  const newTaskRules = {
    taxi: { mean: 0, completion: 0.95 },
    pusher: { mean: -469.3, completion: 0.90 },
    flappy: { mean: 450, completion: 0.90 },
  };
  const newTaskPolicyEntries = pretrainedEntries.filter(([env]) => env in newTaskRules);
  const newTaskQualification = await page.evaluate(async ({ policies, rules }) => {
    const episode = async (env, seed) => {
      const swarm = window.wasmBindings.Swarm.withSeed64(env, 1, seed);
      try {
        let totalReturn = 0;
        const horizon = env === "taxi" ? 200 : 10000;
        for (let step = 1; step <= horizon; step += 1) {
          await swarm.step("rl", new Float32Array(0), 1);
          const transition = Array.from(swarm.lastTransition(0));
          totalReturn += transition[0];
          if (transition[1] === 1 || transition[2] === 1) {
            const success = env === "taxi"
              ? transition[1] === 1 && transition[2] === 0 && transition[0] === 20 &&
                transition[4] === 5 && transition[3] <= horizon
              : env === "flappy"
                ? transition[2] === 1 && transition[3] === 500
                : swarm.lastSuccess(0) === true;
            return { seed, totalReturn, success, steps: transition[3] };
          }
        }
        throw new Error(`${env} seed ${seed} did not finish within its ${horizon}-step episode horizon`);
      } finally {
        swarm.free();
      }
    };
    const output = {};
    for (const [env, manifest] of policies) {
      const rule = rules[env];
      if (!window.wasmBindings?.Swarm?.withSeed64) {
        throw new Error("WASM Swarm.withSeed64 is unavailable");
      }
      const gate = [];
      for (let seed = 0; seed < 10; seed += 1) gate.push(await episode(env, String(seed)));
      const heldSeeds = manifest.evaluation_seed_strings;
      if (!Array.isArray(heldSeeds) || heldSeeds.length !== 5 || heldSeeds.some((seed) => typeof seed !== "string" || !/^(0|[1-9][0-9]*)$/.test(seed)) || new Set(heldSeeds).size !== 5) {
        throw new Error(`${env} must declare five validation seeds`);
      }
      if (heldSeeds.some((seed) => {
        const exact = BigInt(seed);
        return exact <= 9n || exact >= 1000n && exact < 1200n;
      })) {
        throw new Error(`${env} validation seeds overlap seeds used to accept the policy (0–9) or reserved audit seeds (1,000–1,199)`);
      }
      const heldOut = [];
      for (const seed of heldSeeds) heldOut.push(await episode(env, seed));
      const assess = (rows) => ({
        mean: rows.reduce((sum, row) => sum + row.totalReturn, 0) / rows.length,
        completed: rows.filter((row) => row.success).length,
        required: Math.ceil(rule.completion * rows.length),
      });
      output[env] = {
        gate: assess(gate),
        heldOut: assess(heldOut),
        bar: rule.mean,
        declaredBar: manifest.provenance.solve_bar,
        producerHeldOutReturn: manifest.provenance.held_out_return,
      };
    }
    return output;
  }, { policies: newTaskPolicyEntries, rules: newTaskRules });
  for (const [env, result] of Object.entries(newTaskQualification)) {
    const passes = [result.gate, result.heldOut].every((set) =>
      set.mean >= result.bar && set.completed >= set.required);
    check(
      `${env} policy: gate mean episode return ≥${result.bar}, completions ≥${result.gate.required}/10; validation mean episode return ≥${result.bar}, completions ≥${result.heldOut.required}/5; declared bar matches and producer return ≥${result.bar}`,
      passes && result.declaredBar === result.bar && result.producerHeldOutReturn >= result.bar,
      JSON.stringify(result),
    );
  }
  const pretrainedCosts = pretrainedEntries.map(([env, record]) => ({ env, bytes: Number(record?.cost?.bytes) }));
  const pretrainedTotalBytes = pretrainedCosts.reduce((sum, item) => sum + item.bytes, 0);
  // Budgets bind only shipped policies; with none shipped they are reported as not applicable.
  const budgetNote = pretrainedCosts.length === 0 ? " (n/a: none shipped)" : "";
  check(
    "RL policy artifacts stay within 16 KiB each" + budgetNote,
    pretrainedCosts.every(({ bytes }) => Number.isSafeInteger(bytes) && bytes >= 0 && bytes <= 16 * 1024),
    JSON.stringify(pretrainedCosts),
  );
  check(
    "RL policy artifacts stay within 64 KiB total" + budgetNote,
    Number.isSafeInteger(pretrainedTotalBytes) && pretrainedTotalBytes <= 64 * 1024,
    `${pretrainedTotalBytes} bytes across ${pretrainedCosts.length} policies`,
  );
  const labEnv = await page.evaluate(() => window.__lab.env);
  // Trained actors default to RL; untrained rows (CartPole, MountainCar, Acrobot, Flappy, Lander) default to Heuristic.
  const shippedFor = (env) => env in (pretrainedPolicies ?? {});
  const labWho = await page.evaluate(() => ({
    policy: window.__lab.policy,
    offered: [...document.querySelectorAll("#lab-policy [role=radio]")].map((b) => b.dataset.value),
  }));
  const labExpected = shippedFor(labEnv) ? "rl" : "heuristic";
  check(
    "the lab defaults trained rows to RL and untrained rows to Heuristic, with four unified choices",
    labWho.policy === labExpected && labWho.offered.join() === "rl,heuristic,random,manual",
    JSON.stringify({ labEnv, ...labWho }),
  );
  const pretrainedOption = await page.locator('#lab-policy button[data-value="rl"]').count();
  check(
    "the lab exposes one RL policy choice for every featured environment",
    pretrainedOption === 1,
    `${labEnv}: ${pretrainedEntries.length} policies shipped; ${pretrainedOption} option(s)`,
  );
  // This availability probe switches through lander, which clamps each page's lane/cell count.
  // Keep it on an isolated page so the startup-default assertion below measures a fresh lab.
  const availabilityPage = await browser.newPage({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 1 });
  const availabilityLog = watch(availabilityPage, "featured-policy-availability");
  await availabilityPage.goto(origin + BASE, { waitUntil: "load" });
  await availabilityPage.waitForFunction(() => window.__demoReady && window.__lab?.swarm && window.__map?.swarm, null, { timeout: 30000 });
  const featuredPolicyAvailability = await availabilityPage.evaluate(({ featured, shipped }) => {
    const priorLab = document.querySelector("#lab-env").value;
    const priorMap = document.querySelector("#map-env").value;
    const available = (selector, env) => {
      document.querySelector(selector).value = env;
      document.querySelector(selector).dispatchEvent(new Event("change", { bubbles: true }));
      const group = selector === "#lab-env" ? "#lab-policy" : "#map-policy";
      return Object.fromEntries(["rl", "heuristic", "random", "editable"].map((policy) =>
        [policy, document.querySelectorAll(`${group} [data-value="${policy}"]`).length]));
    };
    const result = Object.fromEntries(featured.map((env) => {
      // Clear the prior row's user choice so each environment exercises its startup default.
      window.__lab.policyChoice = null;
      const lab = available("#lab-env", env);
      const defaultPolicy = window.__lab.policy;
      const rlButton = document.querySelector('#lab-policy button[data-value="rl"]');
      if (rlButton) rlButton.click();
      const rlRuntime = rlButton ? window.__lab.runtimePolicy() : null;
      document.querySelector(`#lab-policy button[data-value="${defaultPolicy}"]`).click();
      const labLabels = [...document.querySelectorAll("#lab-policy [role=radio]")].map((button) => button.textContent.trim());
      const map = available("#map-env", env);
      const mapLabels = [...document.querySelectorAll("#map-policy [role=radio]")].map((button) => button.dataset.value);
      return [env, { lab, map, labLabels, mapLabels, shipped: shipped.includes(env), defaultPolicy, rlRuntime }];
    }));
    for (const [selector, value] of [["#lab-env", priorLab], ["#map-env", priorMap]]) {
      document.querySelector(selector).value = value;
      document.querySelector(selector).dispatchEvent(new Event("change", { bubbles: true }));
    }
    return { rows: result };
  }, { featured: EXPECTED_ENVS, shipped: Object.keys(pretrainedPolicies ?? {}) });
  const featuredPolicyAvailabilityValid = EXPECTED_ENVS.every((env) => {
    const actual = featuredPolicyAvailability.rows[env];
    const offersRl = CURATED_ENVS.includes(env);
    const expectedLabLabels = offersRl ? "RL policy,Heuristic,Random,You" : env === "tsp" ? "Heuristic,Random" : "Heuristic,Random,You";
    const expectedMapLabels = offersRl ? "rl,heuristic,random" : "heuristic,random";
    return actual && actual.labLabels.join() === expectedLabLabels && actual.mapLabels.join() === expectedMapLabels &&
      actual.shipped === RL_ENVS.has(env) && actual.defaultPolicy === (actual.shipped ? "rl" : "heuristic") &&
      actual.rlRuntime === (offersRl ? actual.shipped ? "rl" : "editable" : null) && [actual.lab, actual.map].every((choices) =>
      choices.rl === Number(offersRl) && choices.heuristic === 1 && choices.random === 1 && choices.editable === 0);
  });
  check("curated RL choices preserve trained and untrained actors; added rows offer only Heuristic and Random", featuredPolicyAvailabilityValid,
    JSON.stringify(featuredPolicyAvailability));
  check("featured policy availability probe has no browser errors", faults(availabilityLog).length === 0, faults(availabilityLog).join(" | "));
  await availabilityPage.close();
  // web/build_site.sh publishes the build date only with SHOW_BUILD_DATE=1.
  const built = (await (await page.request.get(origin + BASE + "build-info.json")).json()).built;
  check(
    "the build date appears only when enabled",
    built === null ? !/\d{4}-\d{2}-\d{2}/.test(info) : info.includes(built),
    `built=${JSON.stringify(built)}: ${info.trim()}`,
  );
  await page.screenshot({ path: join(evidence, "01-hero.png") });
  // A mouse pointing at the wall, clear of the text, outlines that cell and reads its physics.
  const idleHint = await page.textContent("#hero-hint");
  await page.mouse.move(40, 450);
  const pointed = { hint: await page.textContent("#hero-hint"), outline: await painted(page, "#wall-fx") };
  await page.screenshot({ path: join(evidence, "01b-hero-point.png") });
  await page.mouse.move(720, 450);
  const cleared = { hint: await page.textContent("#hero-hint"), outline: await painted(page, "#wall-fx") };
  const pointedParts = pointed.hint.split(" · ");
  const pointedValues = pointedParts.slice(1);
  const pointedReadout = pointedValues.length === 0 || (pointedValues.length === 2 && pointedValues.every((value) => {
    const separator = value.lastIndexOf(" ");
    return separator > 0 && Number.isFinite(Number(value.slice(separator + 1)));
  }));
  const mouseHelp = " Point at one to read it.";
  const idleHintBase = idleHint.endsWith(mouseHelp) ? idleHint.slice(0, -mouseHelp.length) : idleHint;
  const describesHero = (hint) => /\bvisit\b/i.test(hint) && /\benvironments?\b/i.test(hint) && /\bphysics\b/i.test(hint);
  check(
    "pointing at a wall cell reads its identity and any configured physics fields",
    describesHero(idleHintBase) && idleHint.endsWith(mouseHelp) &&
      /^[^,]+, environment \d+ of \d+$/.test(pointedParts[0]) && pointedReadout &&
      pointed.outline > 200 &&
      cleared.hint === idleHint &&
      cleared.outline === 0,
    JSON.stringify({ idleHint, pointed, cleared }),
  );
  // A pinned wall seed and real pointer movement exercise the identity readout for every row.
  const hoverPage = await browser.newPage({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 1 });
  const hlog = watch(hoverPage, "hero-hover-18");
  await hoverPage.goto(origin + BASE + "?still=1", { waitUntil: "load" });
  await hoverPage.waitForFunction(() => window.__demoReady === true && window.__wall.grid().cols > 0, null, { timeout: 30000 });
  // Keep the deterministic seed, but restore the normal hint and outline layer hidden for still captures.
  await hoverPage.evaluate(() => document.body.classList.remove("still"));
  await hoverPage.evaluate(() => new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done))));
  await hoverPage.waitForFunction(() => {
    const hint = document.getElementById("hero-hint");
    const fx = document.getElementById("wall-fx");
    const hintStyle = getComputedStyle(hint);
    const fxStyle = getComputedStyle(fx);
    const hintBox = hint.getBoundingClientRect();
    const fxBox = fx.getBoundingClientRect();
    return hintStyle.display !== "none" && hintStyle.visibility === "visible" && hintBox.width > 0 && hintBox.height > 0 &&
      fxStyle.display !== "none" && fxStyle.visibility === "visible" && fxBox.width > 0 && fxBox.height > 0 && fx.width > 0 && fx.height > 0;
  }, null, { timeout: 5000 });
  const hoverChrome = await hoverPage.evaluate(() => {
    const hint = document.getElementById("hero-hint");
    const fx = document.getElementById("wall-fx");
    const visible = (el) => {
      const style = getComputedStyle(el);
      const rect = el.getBoundingClientRect();
      return style.display !== "none" && style.visibility === "visible" && rect.width > 0 && rect.height > 0;
    };
    return { hint: visible(hint), fx: visible(fx), fxSize: [fx.width, fx.height] };
  });
  check("the deterministic hero keeps its hint and outline visible", hoverChrome.hint && hoverChrome.fx && hoverChrome.fxSize.every((size) => size > 0), JSON.stringify(hoverChrome));
  const hoverSetup = await hoverPage.evaluate(() => ({
    ids: [...document.querySelectorAll("#lab-env option")].map((option) => option.value),
    seed: window.__wall.seed,
    grid: window.__wall.grid(),
    layout: window.__wall.layout(),
  }));
  const wallBox = await hoverPage.locator("#wall").boundingBox();
  const hoverCells = [];
  const perEnv = Array(hoverSetup.ids.length).fill(0);
  for (let r = 0; r < hoverSetup.grid.rows; r++) {
    for (let c = 0; c < hoverSetup.grid.cols; c++) {
      let h = Math.imul((r * 73856093) ^ (c * 19349663) ^ hoverSetup.seed, 0x9e3779b1) >>> 0;
      let envIndex = (h >>> 16) % hoverSetup.ids.length;
      const left = c > 0 ? hoverCells.at(-1).envIndex : -1;
      const up = r > 0 ? hoverCells[(r - 1) * hoverSetup.grid.cols + c].envIndex : -1;
      while (envIndex === left || envIndex === up) envIndex = (envIndex + 1 + (h++ % (hoverSetup.ids.length - 1))) % hoverSetup.ids.length;
      hoverCells.push({ r, c, envIndex, lane: perEnv[envIndex]++ });
    }
  }
  const reproducedLayout = hoverCells.map((cell) => cell.envIndex).join("");
  check(
    "the fixed hero wall reproduces its 15-environment seed and grid",
    hoverSetup.seed === 0 && reproducedLayout === hoverSetup.layout && hoverSetup.ids.length === EXPECTED_ENVS.length && EXPECTED_ENVS.every((id) => hoverSetup.ids.includes(id)),
    JSON.stringify({ seed: hoverSetup.seed, grid: hoverSetup.grid, ids: hoverSetup.ids, reproduced: reproducedLayout === hoverSetup.layout }),
  );
  // Some rows' only still-wall cells can sit under the copy; hide it so every
  // row's hover readout is checked (the copy's own layering is checked above).
  await hoverPage.evaluate(() => { document.querySelector(".hero-copy").style.visibility = "hidden"; });
  for (const env of EXPECTED_ENVS) {
    const envIndex = hoverSetup.ids.indexOf(env);
    const candidates = hoverCells.filter((cell) => cell.envIndex === envIndex);
    let target = null;
    for (const cell of candidates) {
      const x = wallBox.x + (cell.c + 0.5) * wallBox.width / hoverSetup.grid.cols;
      const y = wallBox.y + (cell.r + 0.5) * wallBox.height / hoverSetup.grid.rows;
      const validHeroTarget = await hoverPage.evaluate(([x, y]) => {
        const hit = document.elementFromPoint(x, y);
        return Boolean(hit?.closest(".hero") && !hit.closest(".hero-copy"));
      }, [x, y]);
      if (validHeroTarget) {
        target = { ...cell, x, y };
        break;
      }
    }
    if (target) await hoverPage.mouse.move(target.x, target.y);
    const title = HERO_TITLES[env];
    const want = `${title}, environment ${target ? target.lane + 1 : 0} of ${target ? perEnv[envIndex] : 0}`;
    await hoverPage.waitForFunction((prefix) => document.getElementById("hero-hint").textContent.startsWith(prefix), want, { timeout: 5000 }).catch(() => {});
    const hint = await hoverPage.textContent("#hero-hint");
    const values = hint.split(" · ").slice(1);
    const fields = HERO_HOVER_FIELDS[env] ?? [];
    const readout = fields.length
      ? fields.length === 2 && fields.every((field, i) => values[i]?.startsWith(`${field} `) && Number.isFinite(Number(values[i].slice(field.length + 1))))
      : values.length === 0;
    const outline = target ? await painted(hoverPage, "#wall-fx") : 0;
    check(
      `hero hover identifies ${env} and reads available physics fields`,
      Boolean(target) && hint.startsWith(want) && readout && outline > 200,
      `${JSON.stringify({ cell: target ? [target.r, target.c, target.lane] : null, hint, expectedFields: fields, outline })}`,
    );
  }
  check("all 15 hero hover readouts have no errors", faults(hlog).length === 0, faults(hlog).join(" | "));
  await hoverPage.close();
  // Each visit draws its own wall; a still capture draws the same one every time.
  const walls = [];
  for (const query of ["", "", "?still=1", "?still=1"]) {
    const visit = await browser.newPage({ viewport: { width: 1200, height: 630 }, deviceScaleFactor: 1 });
    await visit.goto(origin + BASE + query, { waitUntil: "load" });
    await visit.waitForFunction(() => window.__demoReady === true, null, { timeout: 30000 });
    walls.push(await visit.evaluate(() => ({ seed: window.__wall.seed, layout: window.__wall.layout() })));
    await visit.close();
  }
  check(
    "each visit draws a new wall and a still capture a fixed one",
    walls[0].layout !== walls[1].layout && walls[2].seed === 0 && walls[3].seed === 0 && walls[2].layout === walls[3].layout,
    walls.map((w) => `${w.seed}:${w.layout.slice(0, 16)}`).join(" "),
  );

  await reveal(page, "#arcade");
  // The catalog starts drawing once on screen; the per-card sampling below takes peaks.
  await waitState(page, () => [...document.querySelectorAll(".card canvas")].some((c) => {
    if (!c.width || !c.height) return false;
    const data = c.getContext("2d").getImageData(0, 0, c.width, c.height).data;
    for (let i = 3; i < data.length; i += 4) if (data[i] > 16) return true;
    return false;
  }), null, 15000);
  const cards = page.locator(".card");
  const cardPixels = [];
  const CARD_PAINT_SAMPLES = 24;
  for (let i = 0; i < await cards.count(); i++) {
    await cards.nth(i).scrollIntoViewIfNeeded();
    await page.evaluate(() => new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done))));
    cardPixels.push(await paintedFrames(page, `.card:nth-child(${i + 1}) canvas`, CARD_PAINT_SAMPLES));
  }
  const cardPixelPeaks = cardPixels.map((samples) => Math.max(...samples));
  const cardPixelEvidence = cardPixels.map((samples, i) => {
    const min = Math.min(...samples);
    const max = cardPixelPeaks[i];
    const visible = samples.filter((n) => n > 500).length;
    return `${EXPECTED_ENVS[i]} ${min}..${max}px (${visible}/${samples.length} above 500; ${samples.join(",")})`;
  });
  check(
    "all 9 catalog cards paint above 500 pixels within 24 visible frames",
    cardPixels.length === EXPECTED_ENVS.length && cardPixels.every((samples) => samples.length === CARD_PAINT_SAMPLES) && cardPixelPeaks.every((n) => n > 500),
    cardPixelEvidence.join("; "),
  );
  await reveal(page, "#arcade");
  const ids = await page.$$eval(".card .id", (els) => els.map((e) => e.textContent));
  check("cards show the exact 15 canonical environment ids in order", ids.length === EXPECTED_ENVS.length && EXPECTED_ENVS.every((env, index) => ids[index] === PUBLIC_ENV_IDS[env]), ids.join(" "));
  const cardLayout = async (width) => {
    await page.setViewportSize({ width, height: 900 });
    // A hovered card lifts visually; clear hover before counting grid rows from card rectangles.
    await page.mouse.move(0, 0);
    await page.waitForFunction(() => [...document.querySelectorAll(".card")].every((card) => getComputedStyle(card).transform === "none"), null, { timeout: 5000 });
    await page.evaluate(() => new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done))));
    return page.evaluate(() => {
      const cards = [...document.querySelectorAll(".card")];
      const rects = cards.map((card) => card.getBoundingClientRect());
      const positions = (values) => values.reduce((unique, value) => {
        if (!unique.some((other) => Math.abs(other - value) < 1)) unique.push(value);
        return unique;
      }, []);
      return {
        count: cards.length,
        columns: positions(rects.map((rect) => rect.left)).length,
        rows: positions(rects.map((rect) => rect.top)).length,
        overflow: document.documentElement.scrollWidth - window.innerWidth,
      };
    });
  };
  const desktopCards = await cardLayout(1440);
  check("15 cards form five rows and three columns on desktop", desktopCards.count === 15 && desktopCards.rows === 5 && desktopCards.columns === 3 && desktopCards.overflow <= 1, JSON.stringify(desktopCards));
  const tabletCards = await cardLayout(900);
  check("15 cards form eight rows and two columns without tablet overflow", tabletCards.count === 15 && tabletCards.columns === 2 && tabletCards.rows === 8 && tabletCards.overflow <= 1, JSON.stringify(tabletCards));
  const phoneCards = await cardLayout(390);
  check("15 cards form one column without phone overflow", phoneCards.count === 15 && phoneCards.columns === 1 && phoneCards.rows === 15 && phoneCards.overflow <= 1, JSON.stringify(phoneCards));
  await page.setViewportSize({ width: 1440, height: 900 });
  // Each card opens on its environment's default and names it; cards follow the lab's order.
  const envOrder = await page.$$eval("#lab-env option", (options) => options.map((o) => o.value));
  const cardDefaults = await page.$$eval(".card .toggle", (els) => els.map((e) => e.textContent));
  const expectedDefaults = envOrder.map((env) => (shippedFor(env) ? "RL policy" : HEURISTIC_ENVS.has(env) ? "Heuristic" : "Random"));
  check("every card opens on its available RL policy, heuristic, or Random choice", cardDefaults.join() === expectedDefaults.join(), `${envOrder.join()}: ${cardDefaults.join()}`);
  // A card's button names who acts and cycles through the policies its environment offers.
  const cartpoleToggle = page.locator(".card", { has: page.locator("h3", { hasText: /^CartPole$/ }) }).locator(".toggle");
  const toggleLabels = [await cartpoleToggle.textContent()];
  for (let i = 0; i < 3; i++) {
    await cartpoleToggle.click();
    toggleLabels.push(await cartpoleToggle.textContent());
  }
  const cycle = shippedFor("cartpole") ? "RL policy,Heuristic,Random,RL policy" : "Heuristic,Random,RL policy,Heuristic";
  check("a card's button cycles through the named policies", toggleLabels.join() === cycle, toggleLabels.join());
  await page.screenshot({ path: join(evidence, "02-arcade.png") });

  // ------------------------------------------------------------ vector lab
  await reveal(page, "#lab");
  // The lab's title and grid readout are written by its on-screen tick.
  await waitState(page, () => window.__lab.swarm != null && /environments/.test(document.getElementById("lab-id").textContent) &&
    / grid/.test(document.getElementById("lab-rate").textContent), null, 15000);
  const labDefault = await page.evaluate(() => [
    document.getElementById("lab-env").value,
    document.getElementById("lab-id").textContent,
    document.getElementById("lab-rate").textContent,
  ]);
  const lanesSlider = await page.evaluate(() => {
    const input = document.getElementById("lab-lanes");
    return [input.type, input.min, input.max, input.value, document.getElementById("lab-lanes-out").textContent, input.getAttribute("aria-valuetext")];
  });
  const variation = await page.evaluate(() => [window.__lab.appliedSpread, document.getElementById("lab-spread").value, document.getElementById("lab-spread-out").textContent]);
  check(
    "the lab opens on 256 Pendulums at 50% variation in a full 16 × 16 grid, set by a 1 to 16,384 slider",
    labDefault[0] === "pendulum" && /Pendulum · 256 environments/.test(labDefault[1]) && /^16 × 16 grid/.test(labDefault[2]) && lanesSlider.join() === "range,0,14,8,256,256 environments" &&
      variation.join() === "0.5,50,50%",
    `${labDefault.join(" | ")}; ${lanesSlider.join()}; variation ${variation.join()}`,
  );
  await page.locator(".lab").screenshot({ path: join(evidence, "03a-lab-default.png") });
  // The picture must change on nearly every display frame, and the readout must not flicker
  // between frames. A policy that holds every environment still (a solved Pendulum) leaves nothing
  // to redraw, so random actions drive this probe; the lab then returns to its default.
  await page.click('#lab-policy button[data-value="random"]');
  const motion = await page.evaluate(() => new Promise((resolve) => {
    const canvas = document.getElementById("lab-canvas");
    const ctx = canvas.getContext("2d");
    const texts = new Set();
    let last = -1;
    let changed = 0;
    let frames = 0;
    const probe = () => {
      const data = ctx.getImageData(0, 0, canvas.width, canvas.height).data;
      let hash = 0;
      for (let i = 0; i < data.length; i += 7) hash = (Math.imul(hash, 31) + data[i]) | 0;
      if (frames > 0 && hash !== last) changed++;
      last = hash;
      texts.add(document.getElementById("lab-rate").textContent);
      if (++frames < 60) requestAnimationFrame(probe);
      else resolve({ changed, frames: frames - 1, texts: [...texts] });
    };
    requestAnimationFrame(probe);
  }));
  check("the default lab moves on every frame under a steady readout", motion.changed >= motion.frames * 0.8 && motion.texts.length === 1, `${motion.changed}/${motion.frames} frames changed; ${motion.texts.join(" | ")}`);
  await page.click(`#lab-policy button[data-value="${labExpected}"]`);
  for (const env of ["cartpole", "mountaincar", "acrobot", "pendulum", "flappy", "pointmass"]) {
    // The observation panel is rebuilt for the new environment on its next stats render, which
    // stamps the panel with that environment's id (Flappy's pixel frame has no bars).
    await page.selectOption("#lab-env", env);
    await waitState(page, (id) => window.__lab.env === id && window.__lab.swarm?.lanes() > 0 &&
      document.querySelectorAll("#lab-params .param").length > 0 &&
      document.getElementById("lab-obs").dataset.env === id, env, 15000);
    await until(async () => (await painted(page, "#lab-canvas")) > 2000, 10000);
    const px = await painted(page, "#lab-canvas");
    const params = await page.$$eval("#lab-params .param", (els) => els.length);
    const shown = await page.evaluate(() => [window.__lab.env, window.__lab.swarm.lanes(), window.__lab.error]);
    check(`lab runs ${env}`, shown[0] === env && shown[2] === null && px > 2000 && params > 0, `${shown.join(", ")}; ${px} px, ${params} params`);
    // Vector observations are named; Flappy's pixel frame has no bars.
    const labels = await page.$$eval("#lab-obs .label", (els) => els.map((e) => e.textContent));
    check(
      `the lab names ${env}'s observation entries`,
      ["flappy", "maze", "wildfire"].includes(env) ? labels.length === 0 : labels.length > 0 && labels.every((l) => l && !l.startsWith("obs[")) && (env !== "cartpole" || labels[0] === "cart pos"),
      labels.join(", "),
    );
  }
  // Exercise every row through the lab controls. At one lane, Random + Step once gives one
  // bounded, deterministic transition even for the slower Rapier rows. Replaying the generated
  // share link rebuilds the lab through its public UI state path.
  await page.click("#lab-pause");
  await page.waitForFunction(() => / · paused$/.test(document.getElementById("lab-rate").textContent), null, { timeout: 10000 });
  for (const env of EXPECTED_ENVS) {
    await page.selectOption("#lab-env", env);
    await setLanes(page, 1);
    await page.click('#lab-policy button[data-value="heuristic"]');
    await page.waitForFunction((id) => window.__lab.env === id && window.__lab.swarm?.heuristicValues().length > 0, env, { timeout: 10000 });
    const editorOpenedForFirstEdit = env === EXPECTED_ENVS[0] ? await openPolicyDetails(page, "lab") : null;
    const edit = await page.evaluate(() => {
      const info = JSON.parse(window.__lab.swarm.heuristicInfo());
      const values = Array.from(window.__lab.swarm.heuristicValues());
      return { info, values, next: Math.fround(values[0] < Math.fround(info.parameters[0].max) ? info.parameters[0].max : info.parameters[0].min) };
    });
    const input = page.locator(`#lab-policy-editor [data-policy-parameter="${edit.info.parameters[0].name}"] .policy-editor__number`);
    await input.fill(String(edit.next));
    await page.waitForFunction((value) => window.__lab.swarm.heuristicValues()[0] === value, edit.next, { timeout: 5000 });
    const edited = await page.evaluate(() => Array.from(window.__lab.swarm.heuristicValues()));
    await page.selectOption("#lab-env", EXPECTED_ENVS[(EXPECTED_ENVS.indexOf(env) + 1) % EXPECTED_ENVS.length]);
    await page.selectOption("#lab-env", env);
    await page.click('#lab-policy button[data-value="heuristic"]');
    await page.waitForFunction((value) => window.__lab.swarm.heuristicValues()[0] === value, edit.next, { timeout: 10000 });
    const restored = await page.evaluate(() => Array.from(window.__lab.swarm.heuristicValues()));
    await page.locator("#lab-policy-editor .policy-editor__restore").click();
    const detailsStayedOpen = await page.locator("#lab-policy-details").evaluate((element) => element.open);
    if (env === EXPECTED_ENVS[0]) check("Lab summary opens controls for an immediate heuristic edit",
      editorOpenedForFirstEdit && detailsStayedOpen && edited[0] === edit.next,
      `opened=${editorOpenedForFirstEdit}; remained open through env/controller changes=${detailsStayedOpen}; applied=${edited[0]}`);
    await page.waitForFunction((defaults) => window.__lab.swarm.heuristicValues().every((value, i) => value === defaults[i]), edit.values, { timeout: 5000 });
    check(
      `Lab heuristic settings edit, persist, and restore defaults for ${env}`,
      edited[0] === edit.next && edited.length === edit.values.length && restored.length === edited.length && restored[0] === edit.next &&
        await page.evaluate(() => JSON.parse(window.__lab.swarm.heuristicInfo()).parameters.every((parameter, i) => window.__lab.swarm.heuristicValues()[i] === Math.fround(parameter.default))) && detailsStayedOpen,
      JSON.stringify({ env, defaults: edit.values.length, edited: edited[0], restored: restored[0] }),
    );
  }
  await page.selectOption("#lab-env", "pendulum");
  await page.click('#lab-policy button[data-value="heuristic"]');
  const pendulumCapture = await page.evaluate(() => JSON.parse(window.__lab.swarm.heuristicInfo()).parameters.find((parameter) => parameter.name === "capture_cosine"));
  const pendulumMaxInput = page.locator('#lab-policy-editor [data-policy-parameter="capture_cosine"] .policy-editor__number');
  await pendulumMaxInput.fill("0.99");
  await page.waitForFunction(() => window.__lab.swarm.heuristicValues()[0] === Math.fround(0.99), null, { timeout: 5000 });
  const pendulumMaxDownloadReady = page.waitForEvent("download");
  await page.locator("#lab-policy-editor .policy-editor__export").click();
  const pendulumMaxDownload = await pendulumMaxDownloadReady;
  const pendulumMaxPath = await pendulumMaxDownload.path();
  const pendulumMaxJson = await readFile(pendulumMaxPath);
  const pendulumMaxExport = JSON.parse(pendulumMaxJson.toString("utf8"));
  await page.locator("#lab-policy-editor .policy-editor__restore").click();
  await page.locator("#lab-policy-editor .policy-editor__file").setInputFiles({ name: "pendulum-max.json", mimeType: "application/json", buffer: pendulumMaxJson });
  await waitPolicyVectors(page, { heuristic: pendulumMaxExport.heuristic, weights: pendulumMaxExport.network.weights });
  await page.selectOption("#lab-env", "cartpole");
  await page.selectOption("#lab-env", "pendulum");
  await page.waitForFunction(() => window.__lab.env === "pendulum" && window.__lab.swarm.heuristicValues()[0] === Math.fround(0.99), null, { timeout: 10000 });
  const pendulumRestoredValue = await page.evaluate(() => ({ env: window.__lab.env, value: window.__lab.swarm.heuristicValues()[0] }));
  check("Pendulum accepts exact 0.99 at the advertised maximum through immediate edit, export, import, and rebuild", Math.fround(pendulumCapture.max) === Math.fround(0.99) && pendulumMaxExport.heuristic[0] === Math.fround(0.99) && pendulumRestoredValue.env === "pendulum" && pendulumRestoredValue.value === Math.fround(0.99), JSON.stringify({ schemaMax: pendulumCapture.max, exported: pendulumMaxExport.heuristic[0], ...pendulumRestoredValue }));
  const policyPage = await browser.newPage({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 1 });
  const policyLog = watch(policyPage, "policy-editor");
  await policyPage.goto(origin + BASE + "#lab?env=pointmass&lanes=1&policy=heuristic", { waitUntil: "load" });
  await policyPage.waitForFunction(() => window.__demoReady && window.__lab.env === "pointmass" && window.__lab.swarm, null, { timeout: 30000 });
  if (!(await policyPage.evaluate(() => window.__lab.held))) await policyPage.click("#lab-pause");
  await policyPage.waitForFunction(() => window.__lab.held, null, { timeout: 10000 });
  const policyStart = await policyPage.evaluate(() => ({
    heuristic: Array.from(window.__lab.swarm.heuristicValues()),
    info: JSON.parse(window.__lab.swarm.heuristicInfo()),
    network: Array.from(window.__lab.swarm.editableWeights()),
    networkInfo: JSON.parse(window.__lab.swarm.editablePolicyInfo()),
  }));
  const policyDetailsOpened = await openPolicyDetails(policyPage, "lab");
  const policyField = policyPage.locator(`#lab-policy-editor [data-policy-parameter="${policyStart.info.parameters[0].name}"] .policy-editor__number`);
  const policyChanged = Math.fround(policyStart.heuristic[0] < Math.fround(policyStart.info.parameters[0].max) ? policyStart.info.parameters[0].max : policyStart.info.parameters[0].min);
  await policyField.fill(String(policyChanged));
  await policyPage.waitForFunction((value) => window.__lab.swarm.heuristicValues()[0] === value, policyChanged, { timeout: 5000 });
  const invalidHeuristicCases = [];
  for (const invalidValue of [String(Math.fround(policyStart.info.parameters[0].max) + 1), ""]) {
    await policyField.fill(invalidValue);
    const invalidState = await policyPage.evaluate(() => ({
      valid: document.querySelector("#lab-policy-editor .policy-editor__number").validity.valid,
      heuristic: Array.from(window.__lab.swarm.heuristicValues()),
      weights: Array.from(window.__lab.swarm.editableWeights()),
      link: location.hash,
    }));
    await policyPage.evaluate(() => {
      window.__lab.policyEditor.exportJson();
    });
    invalidHeuristicCases.push(await policyPage.evaluate((before) => ({
      valid: document.querySelector("#lab-policy-editor .policy-editor__number").validity.valid,
      unchanged: JSON.stringify(Array.from(window.__lab.swarm.heuristicValues())) === JSON.stringify(before.heuristic) &&
        JSON.stringify(Array.from(window.__lab.swarm.editableWeights())) === JSON.stringify(before.weights) && location.hash === before.link,
      notice: document.querySelector("#lab-policy-notice").textContent,
    }), invalidState));
  }
  await policyPage.locator("#lab-policy-editor .policy-editor__restore").click();
  const restoredFromInvalid = await policyPage.evaluate(() => ({
    valid: document.querySelector("#lab-policy-editor .policy-editor__number").validity.valid,
    values: Array.from(window.__lab.swarm.heuristicValues()),
    defaults: JSON.parse(window.__lab.swarm.heuristicInfo()).parameters.map((parameter) => Math.fround(parameter.default)),
  }));
  check("Restore defaults recovers an invalid heuristic field and immediately applies the complete default vector", restoredFromInvalid.valid &&
    JSON.stringify(restoredFromInvalid.values) === JSON.stringify(restoredFromInvalid.defaults), JSON.stringify(restoredFromInvalid));
  await policyField.fill(String(policyChanged));
  await assertImmediateHeuristicValue(policyPage, policyChanged, policyField);
  check("invalid heuristic input preserves applied WASM vectors and share state", policyDetailsOpened && invalidHeuristicCases.length === 2 && invalidHeuristicCases.every((result) => !result.valid && result.unchanged), `${JSON.stringify(invalidHeuristicCases)}; policy details opened=${policyDetailsOpened}`);
  const policyLink = await policyPage.evaluate(() => {
    const values = Object.entries(window.__lab.state()).map(([key, value]) => [key, String(value)]);
    return `#lab?${new URLSearchParams(values)}`;
  });
  const policyLinkPage = await browser.newPage({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 1 });
  const policyLinkLog = watch(policyLinkPage, "policy-editor-link");
  await policyLinkPage.goto(origin + BASE + policyLink, { waitUntil: "load" });
  await policyLinkPage.waitForFunction((value) => window.__demoReady && window.__lab.env === "pointmass" && window.__lab.swarm?.heuristicValues()[0] === value, policyChanged, { timeout: 30000 });
  check("a custom policy link round-trips the applied settings", await policyLinkPage.evaluate((value) =>
    window.__lab.policy === "heuristic" && window.__lab.swarm.heuristicValues()[0] === value && window.__lab.state().pc?.startsWith("pc1."), policyChanged),
  JSON.stringify({ hash: policyLink, value: policyChanged }));
  await policyLinkPage.close();

  const validPolicyJson = {
    version: 1,
    env: "pointmass",
    heuristic: [policyChanged, ...policyStart.heuristic.slice(1)],
    network: { model: policyStart.networkInfo.model, weights: policyStart.network },
  };
  const validJsonText = JSON.stringify(validPolicyJson);
  const downloadReady = policyPage.waitForEvent("download");
  await policyPage.locator("#lab-policy-editor .policy-editor__export").click();
  const download = await downloadReady;
  const exportedPath = await download.path();
  const exported = JSON.parse(await readFile(exportedPath, "utf8"));
  const exportRoundTrip = exported.version === 1 && exported.env === "pointmass" && exported.network.model === policyStart.networkInfo.model &&
    JSON.stringify(exported.heuristic) === JSON.stringify(validPolicyJson.heuristic) && JSON.stringify(exported.network.weights) === JSON.stringify(validPolicyJson.network.weights);
  const importInput = policyPage.locator("#lab-policy-editor .policy-editor__file");
  await policyPage.locator("#lab-policy-editor .policy-editor__restore").click();
  await importInput.setInputFiles({ name: "valid-policy.json", mimeType: "application/json", buffer: Buffer.from(validJsonText) });
  await waitPolicyVectors(policyPage, { heuristic: validPolicyJson.heuristic, weights: validPolicyJson.network.weights });
  const importedVector = await policyPage.evaluate(() => Array.from(window.__lab.swarm.heuristicValues()));
  check("policy JSON export and import preserve the full applied configuration", exportRoundTrip && importedVector[0] === policyChanged && importedVector.length === validPolicyJson.heuristic.length, JSON.stringify({ exportRoundTrip, imported: importedVector }));

  const beforeRejectedImport = await policyPage.evaluate(() => ({
    state: window.__lab.state().pc,
    heuristic: Array.from(window.__lab.swarm.heuristicValues()),
    weights: Array.from(window.__lab.swarm.editableWeights()),
  }));
  const rejectedFiles = [
    ["malformed-policy.json", "{bad json"],
    ["oversized-policy.json", " ".repeat(65537)],
    ["wrong-model-policy.json", JSON.stringify({ ...validPolicyJson, network: { ...validPolicyJson.network, model: "wrong-model" } })],
    ["invalid-vector-policy.json", JSON.stringify({ ...validPolicyJson, heuristic: [Number.NaN] })],
  ];
  const rejectedImports = [];
  for (const [name, content] of rejectedFiles) {
    const previousNotice = await policyPage.textContent("#lab-policy-notice");
    await importInput.setInputFiles({ name, mimeType: "application/json", buffer: Buffer.from(content) });
    await policyPage.waitForFunction((previous) => {
      const notice = document.querySelector("#lab-policy-notice").textContent;
      return notice !== previous && /Import rejected/.test(notice);
    }, previousNotice, { timeout: 5000 });
    rejectedImports.push(await policyPage.evaluate((state) => ({
      unchanged: window.__lab.state().pc === state.state &&
        JSON.stringify(Array.from(window.__lab.swarm.heuristicValues())) === JSON.stringify(state.heuristic) &&
        JSON.stringify(Array.from(window.__lab.swarm.editableWeights())) === JSON.stringify(state.weights),
      notice: document.querySelector("#lab-policy-notice").textContent,
    }), beforeRejectedImport));
  }
  check("malformed, oversized, wrong-model, and invalid policy imports preserve applied settings", rejectedImports.length === rejectedFiles.length && rejectedImports.every(({ unchanged, notice }) => unchanged && /Import rejected/.test(notice)), JSON.stringify(rejectedImports));
  const preservedHeuristic = await policyPage.evaluate(() => Array.from(window.__lab.swarm.heuristicValues()));
  await policyPage.click('#lab-policy button[data-value="rl"]');
  await policyPage.waitForFunction(() => window.__lab.policy === "rl", null, { timeout: 5000 });
  const rlToEditable = await policyPage.evaluate((values) => ({
    policy: window.__lab.policy,
    heuristic: Array.from(window.__lab.swarm.heuristicValues()),
    source: JSON.parse(window.__lab.swarm.editablePolicyInfo()).source,
    visibleChoices: [...document.querySelectorAll("#lab-policy button")].map((button) => button.textContent.trim()),
    editorVisible: !document.querySelector("#lab-policy-editor .policy-editor").hidden,
    preserved: JSON.stringify(Array.from(window.__lab.swarm.heuristicValues())) === JSON.stringify(values),
  }), preservedHeuristic);
  check("one RL choice keeps the full-width editor open and preserves trained policy and heuristic state", rlToEditable.policy === "rl" && rlToEditable.source === "trained" && rlToEditable.editorVisible && rlToEditable.visibleChoices.includes("RL policy") && !rlToEditable.visibleChoices.includes("Editable network") && rlToEditable.preserved, JSON.stringify(rlToEditable));
  const invalidNetworkField = policyPage.locator("#lab-policy-editor .policy-editor__number").first();
  const invalidNetworkOriginal = Number(await invalidNetworkField.inputValue());
  const invalidNetworkMax = Number(await invalidNetworkField.getAttribute("max"));
  await invalidNetworkField.fill(String(invalidNetworkOriginal + 0.5));
  await invalidNetworkField.fill(String(invalidNetworkMax + 1));
  const invalidNetworkBefore = await policyPage.evaluate(() => ({
    valid: document.querySelector("#lab-policy-editor .policy-editor__number").validity.valid,
    weights: Array.from(window.__lab.swarm.editableWeights()),
    link: location.hash,
  }));
  await policyPage.evaluate(() => {
    window.__lab.policyEditor.exportJson();
  });
  const invalidNetworkAfter = await policyPage.evaluate((before) => ({
    unchanged: JSON.stringify(Array.from(window.__lab.swarm.editableWeights())) === JSON.stringify(before.weights) && location.hash === before.link,
  }), invalidNetworkBefore);
  check("invalid network input preserves applied WASM weights and share state", !invalidNetworkBefore.valid && invalidNetworkAfter.unchanged, JSON.stringify({ ...invalidNetworkBefore, ...invalidNetworkAfter }));
  await policyPage.locator("#lab-policy-editor .policy-editor__restore").click();
  await policyPage.waitForFunction((defaults) => window.__lab.swarm.editableWeights().every((value, i) => value === defaults[i]), policyStart.network, { timeout: 5000 });

  // A validated import commits both vectors atomically to the active WASM swarm.
  const networkJsonStart = await policyPage.evaluate(() => ({
    heuristic: Array.from(window.__lab.swarm.heuristicValues()),
    weights: Array.from(window.__lab.swarm.editableWeights()),
    info: JSON.parse(window.__lab.swarm.editablePolicyInfo()),
  }));
  const networkJsonWeights = networkJsonStart.weights.slice();
  const networkJsonIndex = networkJsonStart.info.layers.at(-1).bias_offset;
  networkJsonWeights[networkJsonIndex] = Math.fround(networkJsonWeights[networkJsonIndex] < 98 ? networkJsonWeights[networkJsonIndex] + 2 : networkJsonWeights[networkJsonIndex] - 2);
  const networkJsonExpected = Array.from(new Float32Array(networkJsonWeights));
  const networkJsonPayload = {
    version: 1,
    env: "pointmass",
    heuristic: networkJsonStart.heuristic,
    network: { model: networkJsonStart.info.model, weights: networkJsonWeights },
  };
  await importInput.setInputFiles({ name: "edited-network.json", mimeType: "application/json", buffer: Buffer.from(JSON.stringify(networkJsonPayload)) });
  await waitPolicyVectors(policyPage, { heuristic: networkJsonStart.heuristic, weights: networkJsonExpected });
  const networkJsonApplied = await policyPage.evaluate((expected) => ({
    policy: window.__lab.policy,
    exact: Array.from(window.__lab.swarm.editableWeights()).every((value, i) => value === expected[i]),
    heuristic: Array.from(window.__lab.swarm.heuristicValues()),
  }), networkJsonExpected);
  const networkExportReady = policyPage.waitForEvent("download");
  await policyPage.locator("#lab-policy-editor .policy-editor__export").click();
  const networkExport = await networkExportReady;
  const networkExportPath = await networkExport.path();
  const networkExportJson = JSON.parse(await readFile(networkExportPath, "utf8"));
  const networkExportExact = networkExportJson.network.model === networkJsonStart.info.model &&
    JSON.stringify(networkExportJson.network.weights) === JSON.stringify(networkJsonExpected);
  await policyPage.selectOption("#lab-env", "pendulum");
  await policyPage.selectOption("#lab-env", "pointmass");
  await policyPage.waitForFunction((expected) => window.__lab.env === "pointmass" && window.__lab.policy === "rl" &&
    window.__lab.swarm.editableWeights().length === expected.length && window.__lab.swarm.editableWeights().every((value, i) => value === expected[i]), networkJsonExpected, { timeout: 10000 });
  const editedNetworkLink = await policyPage.evaluate(() => {
    const values = Object.entries(window.__lab.state()).map(([key, value]) => [key, String(value)]);
    return `#lab?${new URLSearchParams(values)}`;
  });
  const editedNetworkLinkPage = await browser.newPage({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 1 });
  const editedNetworkLinkLog = watch(editedNetworkLinkPage, "edited-network-link");
  await editedNetworkLinkPage.goto(origin + BASE + editedNetworkLink, { waitUntil: "load" });
  await editedNetworkLinkPage.waitForFunction((expected) => window.__demoReady && window.__lab.env === "pointmass" &&
    window.__lab.policy === "rl" && window.__lab.swarm?.editableWeights().length === expected.length &&
    window.__lab.swarm.editableWeights().every((value, i) => value === expected[i]), networkJsonExpected, { timeout: 30000 });
  const editedNetworkLinkState = await editedNetworkLinkPage.evaluate(() => ({
    state: window.__lab.state().pc,
    policy: window.__lab.policy,
    weights: Array.from(window.__lab.swarm.editableWeights()),
  }));
  check("edited network JSON import, rebuild, and custom link preserve the full WASM vector", networkJsonApplied.policy === "rl" && networkJsonApplied.exact &&
    JSON.stringify(networkJsonApplied.heuristic) === JSON.stringify(networkJsonStart.heuristic) && networkExportExact && editedNetworkLinkState.policy === "rl" &&
    editedNetworkLinkState.state?.startsWith("pc1.") && JSON.stringify(editedNetworkLinkState.weights) === JSON.stringify(networkJsonExpected),
  JSON.stringify({ model: networkJsonStart.info.model, count: networkJsonExpected.length, index: networkJsonIndex, rebuild: true, link: editedNetworkLinkState.state?.slice(0, 12), export: networkExportExact }));
  const fullSameEnvState = await policyPage.evaluate(() => window.__lab.state());
  const fullPolicyPayload = JSON.parse(Buffer.from(fullSameEnvState.pc.slice(4), "base64url").toString("utf8"));
  const encodePolicyPayload = (payload) => `pc1.${Buffer.from(JSON.stringify(payload), "utf8").toString("base64url")}`;
  const networkOnlyPayload = { ...fullPolicyPayload };
  delete networkOnlyPayload.h;
  const networkOnlyState = { ...fullSameEnvState, pc: encodePolicyPayload(networkOnlyPayload) };
  await policyPage.evaluate((state) => window.__lab.apply(state), networkOnlyState);
  await policyPage.waitForFunction(({ heuristic, weights }) => window.__lab.env === "pointmass" && !window.__lab.busy &&
    window.__lab.swarm?.heuristicValues().length === heuristic.length && window.__lab.swarm.heuristicValues().every((value, i) => value === heuristic[i]) &&
    window.__lab.swarm.editableWeights().length === weights.length && window.__lab.swarm.editableWeights().every((value, i) => value === weights[i]),
  { heuristic: policyStart.heuristic, weights: networkJsonExpected }, { timeout: 10000 });
  const networkOnlyStateExact = await policyPage.evaluate(({ heuristic, weights }) =>
    window.__lab.swarm.heuristicValues().every((value, i) => value === heuristic[i]) &&
    window.__lab.swarm.editableWeights().every((value, i) => value === weights[i]),
  { heuristic: policyStart.heuristic, weights: networkJsonExpected });
  const heuristicOnlyPayload = JSON.parse(Buffer.from(fullSameEnvState.pc.slice(4), "base64url").toString("utf8"));
  delete heuristicOnlyPayload.n;
  const heuristicOnlyState = { ...fullSameEnvState, pc: encodePolicyPayload(heuristicOnlyPayload) };
  await policyPage.evaluate((state) => window.__lab.apply(state), heuristicOnlyState);
  await policyPage.waitForFunction(({ heuristic, weights }) => window.__lab.env === "pointmass" && !window.__lab.busy &&
    window.__lab.swarm?.heuristicValues().length === heuristic.length && window.__lab.swarm.heuristicValues().every((value, i) => value === heuristic[i]) &&
    window.__lab.swarm.editableWeights().length === weights.length && window.__lab.swarm.editableWeights().every((value, i) => value === weights[i]),
  { heuristic: networkJsonStart.heuristic, weights: policyStart.network }, { timeout: 10000 });
  const heuristicOnlyStateExact = await policyPage.evaluate(({ heuristic, weights }) =>
    window.__lab.swarm.heuristicValues().every((value, i) => value === heuristic[i]) &&
    window.__lab.swarm.editableWeights().every((value, i) => value === weights[i]),
  { heuristic: networkJsonStart.heuristic, weights: policyStart.network });
  check("same-environment Lab reload applies partial policy states as complete vectors", networkOnlyStateExact && heuristicOnlyStateExact,
    JSON.stringify({ networkOnlyDefaultsHeuristic: networkOnlyStateExact, heuristicOnlyDefaultsNetwork: heuristicOnlyStateExact }));
  await policyPage.locator("#lab-policy-editor .policy-editor__number").first().focus();
  const keyboardEditor = await policyPage.evaluate(() => ({
    focused: document.activeElement?.classList.contains("policy-editor__number"),
    label: document.activeElement?.getAttribute("aria-label"),
    valid: document.activeElement?.validity.valid,
  }));
  check("network controls receive keyboard focus with an accessible numeric label", keyboardEditor.focused && Boolean(keyboardEditor.label) && keyboardEditor.valid, JSON.stringify(keyboardEditor));
  await policyPage.selectOption("#lab-env", "pendulum");
  await policyPage.click('#lab-policy button[data-value="rl"]');
  await policyPage.waitForFunction(() => window.__lab.env === "pendulum" && window.__lab.swarm && window.__lab.policy === "rl", null, { timeout: 10000 });
  const pendulumModel = await policyPage.evaluate(() => ({
    info: JSON.parse(window.__lab.swarm.editablePolicyInfo()),
    heuristic: Array.from(window.__lab.swarm.heuristicValues()),
  }));
  const craftedWeights = Array(pendulumModel.info.parameter_count).fill(0);
  const firstLayer = pendulumModel.info.layers[0];
  const lastLayer = pendulumModel.info.layers.at(-1);
  craftedWeights[firstLayer.weight_offset] = 1;
  craftedWeights[lastLayer.weight_offset] = 1;
  const craftedPolicy = {
    version: 1, env: "pendulum", heuristic: pendulumModel.heuristic,
    network: { model: pendulumModel.info.model, weights: craftedWeights },
  };
  await policyPage.locator("#lab-policy-editor .policy-editor__file").setInputFiles({ name: "inference-baseline.json", mimeType: "application/json", buffer: Buffer.from(JSON.stringify(craftedPolicy)) });
  await waitPolicyVectors(policyPage, { heuristic: craftedPolicy.heuristic, weights: craftedWeights });
  const incomingWeight = policyPage.locator('#lab-policy-editor input[aria-label="Input 1 → neuron 1 exact value"]');
  const neuronBias = policyPage.locator('#lab-policy-editor input[aria-label="Neuron 1 bias exact value"]');
  await incomingWeight.fill("2");
  await neuronBias.fill("1");
  const changedInference = await policyPage.evaluate((baseline) => {
    const weights = Array.from(window.__lab.swarm.editableWeights());
    const model = JSON.parse(window.__lab.swarm.editablePolicyInfo());
    const incomingIndex = model.layers[0].weight_offset;
    const biasIndex = model.layers[0].bias_offset;
    const before = new window.wasmBindings.Swarm("pendulum", 1, 617);
    const after = new window.wasmBindings.Swarm("pendulum", 1, 617);
    let result;
    try {
      before.setEditableWeights(new Float32Array(baseline));
      after.setEditableWeights(new Float32Array(weights));
      before.step("editable", new Float32Array(0), 1);
      after.step("editable", new Float32Array(0), 1);
      const a = Array.from(before.lastTransition(0)).slice(4);
      const b = Array.from(after.lastTransition(0)).slice(4);
      result = { incoming: weights[incomingIndex], bias: weights[biasIndex], a, b, changed: a.length === b.length && a.some((value, i) => Math.abs(value - b[i]) > 1e-6) };
    } finally { before.free(); after.free(); }
    return result;
  }, craftedWeights);
  check("editing a network incoming weight and bias changes real WASM inference", changedInference.incoming === 2 && changedInference.bias === 1 && changedInference.changed && changedInference.a.every(Number.isFinite) && changedInference.b.every(Number.isFinite), JSON.stringify(changedInference));
  await policyPage.selectOption("#lab-env", "cartpole");
  await policyPage.click('#lab-policy button[data-value="heuristic"]');
  await policyPage.waitForFunction(() => window.__lab.env === "cartpole" && window.__lab.policy === "heuristic", null, { timeout: 10000 });
  const startLateImport = async () => policyPage.evaluate(() => {
    const swarm = window.__lab.swarm;
    const payload = {
      version: 1,
      env: window.__lab.env,
      heuristic: Array.from(swarm.heuristicValues()),
      network: { model: JSON.parse(swarm.editablePolicyInfo()).model, weights: Array.from(swarm.editableWeights()) },
    };
    const file = new File([""], "late-policy.json", { type: "application/json" });
    file.text = () => new Promise((resolve) => { window.__resolveLatePolicy = () => resolve(JSON.stringify(payload)); });
    const transfer = new DataTransfer();
    transfer.items.add(file);
    const input = document.querySelector("#lab-policy-editor .policy-editor__file");
    input.files = transfer.files;
    input.dispatchEvent(new Event("change", { bubbles: true }));
  });
  await startLateImport();
  const lateMeta = await policyPage.evaluate(() => JSON.parse(window.__lab.swarm.heuristicInfo()));
  const lateInput = policyPage.locator(`#lab-policy-editor [data-policy-parameter="${lateMeta.parameters[0].name}"] .policy-editor__number`);
  const lateAppliedBefore = await policyPage.evaluate(() => ({
    heuristic: Array.from(window.__lab.swarm.heuristicValues()),
    weights: Array.from(window.__lab.swarm.editableWeights()),
  }));
  const lateDraft = Math.fround(lateAppliedBefore.heuristic[0] < Math.fround(lateMeta.parameters[0].max) ? lateMeta.parameters[0].max : lateMeta.parameters[0].min);
  await lateInput.fill(String(lateDraft));
  await assertImmediateHeuristicValue(policyPage, lateDraft, lateInput);
  const lateDraftReady = await policyPage.evaluate(({ value, before }) => ({
    value: Number(document.querySelector("#lab-policy-editor .policy-editor__number").value),
    applied: window.__lab.swarm.heuristicValues()[0],
    state: window.__lab.state().pc,
    weightsUnchanged: JSON.stringify(Array.from(window.__lab.swarm.editableWeights())) === JSON.stringify(before.weights),
  }), { value: lateDraft, before: lateAppliedBefore });
  await policyPage.evaluate(() => window.__resolveLatePolicy());
  // Fixed: the stale import must NOT land, and dropping it leaves no signal to wait on.
  await policyPage.waitForTimeout(50);
  const lateDraftPreserved = await policyPage.evaluate(({ value, before }) => ({
    value: Number(document.querySelector("#lab-policy-editor .policy-editor__number").value),
    applied: window.__lab.swarm.heuristicValues()[0],
    state: window.__lab.state().pc,
    weightsUnchanged: JSON.stringify(Array.from(window.__lab.swarm.editableWeights())) === JSON.stringify(before.weights),
  }), { value: lateDraft, before: lateAppliedBefore });
  check("a late policy import cannot overwrite a newer immediate heuristic edit", lateDraftReady.value === lateDraft && lateDraftReady.applied === lateDraft && lateDraftReady.state && lateDraftReady.weightsUnchanged &&
    lateDraftPreserved.value === lateDraft && lateDraftPreserved.applied === lateDraft && lateDraftPreserved.state === lateDraftReady.state && lateDraftPreserved.weightsUnchanged, JSON.stringify({ beforeResolve: lateDraftReady, afterResolve: lateDraftPreserved }));
  await policyPage.locator("#lab-policy-editor .policy-editor__restore").click();
  await startLateImport();
  const beforePolicySwitch = await policyPage.evaluate(() => ({
    value: Array.from(window.__lab.swarm.heuristicValues()),
    weights: Array.from(window.__lab.swarm.editableWeights()),
    state: window.__lab.state().pc,
  }));
  await policyPage.click('#lab-policy button[data-value="random"]');
  await policyPage.evaluate(() => window.__resolveLatePolicy());
  await policyPage.click('#lab-policy button[data-value="heuristic"]');
  await policyPage.waitForFunction(() => window.__lab.policy === "heuristic", null, { timeout: 5000 });
  const latePolicySwitch = await policyPage.evaluate((before) => ({
    unchanged: window.__lab.state().pc === before.state &&
      JSON.stringify(Array.from(window.__lab.swarm.heuristicValues())) === JSON.stringify(before.value) &&
      JSON.stringify(Array.from(window.__lab.swarm.editableWeights())) === JSON.stringify(before.weights),
  }), beforePolicySwitch);
  check("a late policy import cannot overwrite settings after a policy switch", latePolicySwitch.unchanged, JSON.stringify(latePolicySwitch));
  await policyPage.click('#lab-policy button[data-value="random"]');
  const randomEditorHidden = await policyPage.locator("#lab-policy-editor .policy-editor").evaluate((editor) => editor.hidden);
  await policyPage.click('#lab-policy button[data-value="manual"]');
  const manualEditorHidden = await policyPage.locator("#lab-policy-editor .policy-editor").evaluate((editor) => editor.hidden);
  await policyPage.click('#lab-policy button[data-value="heuristic"]');
  check("random and manual policy changes keep the policy editor safely hidden", randomEditorHidden && manualEditorHidden && await policyPage.evaluate(() => window.__lab.policy === "heuristic" && window.__lab.error === null), JSON.stringify({ randomEditorHidden, manualEditorHidden }));
  for (const theme of ["dark", "light"]) {
    await policyPage.evaluate((value) => { location.hash = `#${value}`; }, theme);
    await policyPage.waitForFunction((value) => window.demoTheme?.() === value, theme, { timeout: 5000 });
    if (await policyPage.evaluate(() => window.__lab.policy !== "rl")) await policyPage.click('#lab-policy button[data-value="rl"]');
    await policyPage.locator("#lab").screenshot({ path: join(evidence, `13-policy-editor-${theme}-desktop.png`), animations: "disabled" });
  }
  await runPolicyEditorGate({
    page: policyPage,
    check,
    capture: async (name, capturePage) => capturePage.screenshot({ path: join(evidence, `${name}.png`), animations: "disabled" }),
  });
  check("policy editor desktop pages have no browser errors", faults(policyLog).length === 0 && faults(policyLinkLog).length === 0 && faults(editedNetworkLinkLog).length === 0, faults(policyLog).concat(faults(policyLinkLog), faults(editedNetworkLinkLog)).join(" | "));
  await editedNetworkLinkPage.close();
  await policyLinkPage.close();
  await policyPage.close();

  if (taxiPolicy) {
    const taxiPolicyPage = await browser.newPage({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 1 });
    const taxiPolicyLog = watch(taxiPolicyPage, "taxi-policy-controls");
    await taxiPolicyPage.goto(origin + BASE + "#lab?env=taxi&lanes=1&policy=editable", { waitUntil: "load" });
    await taxiPolicyPage.waitForFunction(() => window.__demoReady && window.__lab.env === "taxi" &&
      window.__lab.swarm && JSON.parse(window.__lab.swarm.editablePolicyInfo()).source === "trained", null, { timeout: 30000 });
    if (!(await taxiPolicyPage.evaluate(() => window.__lab.held))) await taxiPolicyPage.click("#lab-pause");
    await taxiPolicyPage.waitForFunction(() => window.__lab.held, null, { timeout: 10000 });
    const taxiModel = await taxiPolicyPage.evaluate(() => ({
      info: JSON.parse(window.__lab.swarm.editablePolicyInfo()),
      weights: Array.from(window.__lab.swarm.editableWeights()),
      heuristic: Array.from(window.__lab.swarm.heuristicValues()),
    }));
    const taxiShapeValid = taxiModel.info.preprocessing === "gymnasium.taxi_one_hot_v1" &&
      taxiModel.info.raw_input_dim === 4 && taxiModel.info.feature_input_dim === 500 &&
      taxiModel.info.layers.length === 2 && taxiModel.info.layers[0].input === 500 && taxiModel.info.layers[0].output === 6 &&
      taxiModel.info.layers[1].input === 6 && taxiModel.info.layers[1].output === 6 && taxiModel.weights.length === 3048;
    check("installed Taxi editable clone preserves raw-4 to one-hot-500 and 500→6→6 layers", taxiShapeValid, JSON.stringify(taxiModel.info));

    const taxiDetailsOpened = await openPolicyDetails(taxiPolicyPage, "lab");
    const layerSelect = taxiPolicyPage.locator("#lab-policy-editor .policy-editor__layer");
    const neuronSelect = taxiPolicyPage.locator("#lab-policy-editor .policy-editor__neuron");
    if (await layerSelect.inputValue() !== "0") await layerSelect.selectOption("0");
    if (await neuronSelect.inputValue() !== "0") await neuronSelect.selectOption("0");
    const nextPage = taxiPolicyPage.locator("#lab-policy-editor .policy-editor__pager button").nth(1);
    for (let pageIndex = 0; pageIndex < 40; pageIndex += 1) {
      const pageText = await taxiPolicyPage.locator("#lab-policy-editor .policy-editor__page").textContent();
      if (pageText.startsWith("Incoming weights 497–500") || !(await nextPage.isEnabled())) break;
      await nextPage.click();
    }
    const lastPageText = await taxiPolicyPage.locator("#lab-policy-editor .policy-editor__page").textContent();
    const taxiWeightField = taxiPolicyPage.locator("#lab-policy-editor .policy-editor__number").first();
    const taxiWeightLabel = await taxiWeightField.getAttribute("aria-label");
    const taxiLayer = taxiModel.info.layers[0];
    const taxiWeight = parseNetworkWeightLabel(taxiWeightLabel, taxiLayer, taxiModel.weights.length);
    const taxiLastIndex = taxiWeight.index;
    const taxiIncoming = taxiWeight.input;
    const taxiLastEdit = Number(await taxiWeightField.inputValue());
    const taxiLastValue = Math.fround(taxiLastEdit + (taxiLastEdit <= 99.5 ? 0.5 : -0.5));
    await taxiWeightField.fill(String(taxiLastValue));
    const taxiAfterFirst = taxiModel.weights.slice();
    taxiAfterFirst[taxiLastIndex] = taxiLastValue;
    await taxiPolicyPage.waitForFunction((weights) => window.__lab.swarm.editableWeights().length === weights.length &&
      window.__lab.swarm.editableWeights().every((value, i) => value === weights[i]), taxiAfterFirst, { timeout: 5000 });

    await layerSelect.selectOption("1");
    const secondLayerField = taxiPolicyPage.locator("#lab-policy-editor .policy-editor__number").first();
    const secondLayerLabel = await secondLayerField.getAttribute("aria-label");
    const secondLayer = taxiModel.info.layers[1];
    const secondLayerIndex = parseNetworkWeightLabel(secondLayerLabel, secondLayer, taxiModel.weights.length).index;
    const secondLayerEdit = Number(await secondLayerField.inputValue());
    const secondLayerValue = Math.fround(secondLayerEdit + (secondLayerEdit <= 99.5 ? 0.5 : -0.5));
    await secondLayerField.fill(String(secondLayerValue));
    const taxiEditedWeights = taxiAfterFirst.slice();
    taxiEditedWeights[secondLayerIndex] = secondLayerValue;
    await taxiPolicyPage.waitForFunction((weights) => window.__lab.swarm.editableWeights().length === weights.length &&
      window.__lab.swarm.editableWeights().every((value, i) => value === weights[i]), taxiEditedWeights, { timeout: 5000 });
    const legacyEditableReplay = await taxiPolicyPage.evaluate(() => {
      const state = window.__lab.state();
      const params = new URLSearchParams(Object.entries(state).map(([key, value]) => [key, String(value)]));
      params.set("policy", "editable");
      return { hash: `#lab?${params}`, pc: state.pc };
    });
    await taxiPolicyPage.goto(origin + BASE + legacyEditableReplay.hash, { waitUntil: "load" });
    await taxiPolicyPage.waitForFunction((pc) => window.__demoReady && window.__lab.env === "taxi" && window.__lab.policy === "rl" && window.__lab.state().pc === pc, legacyEditableReplay.pc, { timeout: 30000 });
    const migratedEditableReplay = await taxiPolicyPage.evaluate(() => ({
      policy: window.__lab.policy,
      runtime: window.__lab.runtimePolicy(),
      pc: window.__lab.state().pc,
      weights: Array.from(window.__lab.swarm.editableWeights()),
    }));
    check("legacy editable links migrate to RL and retain bounded custom network state", legacyEditableReplay.pc?.startsWith("pc1.") && migratedEditableReplay.policy === "rl" && migratedEditableReplay.runtime === "editable" && migratedEditableReplay.pc === legacyEditableReplay.pc && JSON.stringify(migratedEditableReplay.weights) === JSON.stringify(taxiEditedWeights), JSON.stringify({ expectedPc: legacyEditableReplay.pc?.slice(0, 16), migrated: { ...migratedEditableReplay, weights: migratedEditableReplay.weights.length } }));
    check("Taxi final incoming page edits weights 497–500 and second-layer edit retains the full vector",
      taxiDetailsOpened && lastPageText.startsWith("Incoming weights 497–500") && taxiIncoming >= 497 && taxiIncoming <= 500 &&
      taxiEditedWeights[taxiLastIndex] === taxiLastValue && taxiEditedWeights[secondLayerIndex] === secondLayerValue,
      JSON.stringify({ page: lastPageText, firstIndex: taxiLastIndex, secondIndex: secondLayerIndex, count: taxiEditedWeights.length }));

    const taxiExportReady = taxiPolicyPage.waitForEvent("download");
    await taxiPolicyPage.locator("#lab-policy-editor .policy-editor__export").click();
    const taxiDownload = await taxiExportReady;
    const taxiExportPath = await taxiDownload.path();
    const taxiExportText = await readFile(taxiExportPath, "utf8");
    const taxiExport = JSON.parse(taxiExportText);
    const taxiExportValid = Buffer.byteLength(taxiExportText) <= 64 * 1024 && taxiExport.env === "taxi" &&
      taxiExport.network.weights.length === 3048 && taxiExport.network.weights.every((value, i) => value === taxiEditedWeights[i]);

    await layerSelect.selectOption("1");
    const interveningField = taxiPolicyPage.locator("#lab-policy-editor .policy-editor__number").first();
    const interveningEdit = Number(await interveningField.inputValue());
    const interveningValue = Math.fround(interveningEdit + (interveningEdit <= 99.5 ? 0.5 : -0.5));
    await interveningField.fill(String(interveningValue));
    const taxiInterveningWeights = taxiEditedWeights.slice();
    taxiInterveningWeights[secondLayerIndex] = interveningValue;
    await taxiPolicyPage.waitForFunction((weights) => window.__lab.swarm.editableWeights().length === weights.length &&
      window.__lab.swarm.editableWeights().every((value, i) => value === weights[i]), taxiInterveningWeights, { timeout: 5000 });
    check("Taxi UI edit after export applies before import", interveningValue !== secondLayerValue &&
      taxiInterveningWeights[secondLayerIndex] === interveningValue,
      JSON.stringify({ index: secondLayerIndex, before: secondLayerValue, applied: interveningValue }));

    await taxiPolicyPage.locator("#lab-policy-editor .policy-editor__file").setInputFiles({
      name: "taxi-policy.json", mimeType: "application/json", buffer: Buffer.from(taxiExportText),
    });
    await waitPolicyVectors(taxiPolicyPage, { heuristic: taxiModel.heuristic, weights: taxiEditedWeights });
    check("Taxi 64 KiB JSON export/import round-trips the complete edited 3,048-parameter actor",
      taxiExportValid, JSON.stringify({ bytes: Buffer.byteLength(taxiExportText), parameters: taxiExport.network.weights.length }));

    const taxiPartialShareWeights = taxiEditedWeights.map((value, index) => index < Math.ceil(taxiEditedWeights.length / 2)
      ? Math.fround(value + (value <= 99.75 ? 0.25 : -0.25))
      : value);
    const taxiPartialSharePayload = await taxiPolicyPage.evaluate((weights) => ({
      version: 1,
      env: "taxi",
      heuristic: Array.from(window.__lab.swarm.heuristicValues()),
      network: { model: JSON.parse(window.__lab.swarm.editablePolicyInfo()).model, weights },
    }), taxiPartialShareWeights);
    await taxiPolicyPage.locator("#lab-policy-editor .policy-editor__file").setInputFiles({
      name: "taxi-share-partial.json", mimeType: "application/json", buffer: Buffer.from(JSON.stringify(taxiPartialSharePayload)),
    });
    await waitPolicyVectors(taxiPolicyPage, { heuristic: taxiPartialSharePayload.heuristic, weights: taxiPartialShareWeights });

    const taxiPartialShare = await taxiPolicyPage.evaluate(() => {
      let state;
      try {
        state = window.__lab.state();
      } catch (error) {
        return { error: String(error), url: location.href, length: null, stateBytes: null };
      }
      const token = state.pc.slice(4).replace(/-/g, "+").replace(/_/g, "/");
      const decoded = atob(token + "=".repeat((4 - token.length % 4) % 4));
      const stateBytes = new TextEncoder().encode(decoded).length;
      const params = new URLSearchParams(Object.entries(state).map(([key, value]) => [key, String(value)]));
      const url = `${location.origin}${location.pathname}#lab?${params}`;
      return { error: null, url, length: url.length, stateBytes };
    });
    const taxiPartialShareUrlBefore = await taxiPolicyPage.evaluate(() => location.href);
    await taxiPolicyPage.locator('[data-share="lab"]').click();
    await taxiPolicyPage.waitForFunction(() => document.querySelector("#lab-policy-notice").textContent ===
      "Setup link exceeds 24 KiB. Export policy JSON instead.", null, { timeout: 5000 });
    const taxiPartialShareOutcome = await taxiPolicyPage.evaluate((weights) => ({
      url: location.href,
      notice: document.querySelector("#lab-policy-notice").textContent,
      weightsMatch: window.__lab.swarm.editableWeights().length === weights.length &&
        window.__lab.swarm.editableWeights().every((value, i) => value === weights[i]),
    }), taxiPartialShareWeights);
    check("Taxi partial edit state fits 64 KiB while its setup URL exceeds 24 KiB",
      taxiPartialShare.error === null && taxiPartialShare.stateBytes <= 64 * 1024 && taxiPartialShare.length > 24 * 1024,
      JSON.stringify(taxiPartialShare));
    check("Taxi Share gives exact 24 KiB guidance without changing URL or weights",
      taxiPartialShareOutcome.url === taxiPartialShareUrlBefore &&
        taxiPartialShareOutcome.notice === "Setup link exceeds 24 KiB. Export policy JSON instead." && taxiPartialShareOutcome.weightsMatch,
      JSON.stringify({ urlUnchanged: taxiPartialShareOutcome.url === taxiPartialShareUrlBefore, candidateLength: taxiPartialShare.length, notice: taxiPartialShareOutcome.notice,
        weightsUnchanged: taxiPartialShareOutcome.weightsMatch }));

    const taxiShareWeights = taxiEditedWeights.map((value) => Math.fround(value + (value <= 99.75 ? 0.25 : -0.25)));
    const taxiSharePayload = await taxiPolicyPage.evaluate((weights) => ({
      version: 1,
      env: "taxi",
      heuristic: Array.from(window.__lab.swarm.heuristicValues()),
      network: { model: JSON.parse(window.__lab.swarm.editablePolicyInfo()).model, weights },
    }), taxiShareWeights);
    await taxiPolicyPage.locator("#lab-policy-editor .policy-editor__file").setInputFiles({
      name: "taxi-share-full.json", mimeType: "application/json", buffer: Buffer.from(JSON.stringify(taxiSharePayload)),
    });
    await waitPolicyVectors(taxiPolicyPage, { heuristic: taxiSharePayload.heuristic, weights: taxiShareWeights });
    const taxiFullState = await taxiPolicyPage.evaluate(() => {
      try {
        window.__lab.state();
        return { error: null };
      } catch (error) {
        return { error: String(error) };
      }
    });
    const taxiFullUrlBeforeShare = await taxiPolicyPage.evaluate(() => location.href);
    await taxiPolicyPage.locator('[data-share="lab"]').click();
    await taxiPolicyPage.waitForFunction(() => document.querySelector("#lab-policy-notice").textContent ===
      "Policy settings exceed the setup-link limit. Export policy JSON instead.", null, { timeout: 5000 });
    const taxiFullShareOutcome = await taxiPolicyPage.evaluate((weights) => ({
      url: location.href,
      notice: document.querySelector("#lab-policy-notice").textContent,
      weightsMatch: window.__lab.swarm.editableWeights().length === weights.length &&
        window.__lab.swarm.editableWeights().every((value, i) => value === weights[i]),
    }), taxiShareWeights);
    check("Taxi full edit state throws only the exact 64 KiB policy-state error",
      taxiFullState.error === "Error: Policy state exceeds the 64 KiB limit", JSON.stringify(taxiFullState));
    check("Taxi Share gives state-limit guidance without changing URL or weights",
      taxiFullShareOutcome.url === taxiFullUrlBeforeShare &&
        taxiFullShareOutcome.notice === "Policy settings exceed the setup-link limit. Export policy JSON instead." && taxiFullShareOutcome.weightsMatch,
      JSON.stringify({ urlUnchanged: taxiFullShareOutcome.url === taxiFullUrlBeforeShare, notice: taxiFullShareOutcome.notice,
        weightsUnchanged: taxiFullShareOutcome.weightsMatch }));
    check("Taxi actor controls have no browser errors", faults(taxiPolicyLog).length === 0, faults(taxiPolicyLog).join(" | "));
    await taxiPolicyPage.close();
    phase("desktop-taxi-controls-complete");
  }

  const navigationPage = await browser.newPage({ viewport: { width: 1280, height: 900 }, deviceScaleFactor: 1 });
  const navigationLog = watch(navigationPage, "policy-navigation-guard");
  await navigationPage.goto(origin + BASE + "#lab?env=flappy&lanes=1&policy=editable", { waitUntil: "load" });
  await navigationPage.waitForFunction(() => window.__demoReady && window.__lab?.swarm && window.__lab.policy === "rl", null, { timeout: 30000 });
  if (!(await navigationPage.evaluate(() => window.__lab.held))) await navigationPage.click("#lab-pause");
  await navigationPage.waitForFunction(() => window.__lab.held, null, { timeout: 10000 });
  const navigationDetailsOpened = await openPolicyDetails(navigationPage, "lab");
  const navigationDefaults = await navigationPage.evaluate(() => Array.from(window.__lab.swarm.editableWeights()));
  const resetNavigationEditor = async () => {
    const restore = navigationPage.locator("#lab-policy-editor .policy-editor__restore");
    if (await restore.isEnabled()) await restore.click();
    await navigationPage.waitForFunction((defaults) => window.__lab.swarm.editableWeights().length === defaults.length &&
      window.__lab.swarm.editableWeights().every((value, index) => value === defaults[index]), navigationDefaults, { timeout: 5000 });
    const layer = navigationPage.locator("#lab-policy-editor .policy-editor__layer");
    if (await layer.inputValue() !== "0") await layer.selectOption("0");
    const neuron = navigationPage.locator("#lab-policy-editor .policy-editor__neuron");
    if (await neuron.inputValue() !== "0") await neuron.selectOption("0");
    const previous = navigationPage.locator("#lab-policy-editor .policy-editor__pager button").first();
    while (await previous.isEnabled()) await previous.click();
  };
  const navigateNetwork = async (kind) => {
    await resetNavigationEditor();
    if (kind === "previous") await navigationPage.locator("#lab-policy-editor .policy-editor__pager button").nth(1).click();
    const baseline = await navigationPage.evaluate(() => Array.from(window.__lab.swarm.editableWeights()));
    const input = navigationPage.locator("#lab-policy-editor .policy-editor__number").first();
    const label = await input.getAttribute("aria-label");
    const layer = JSON.parse(await navigationPage.evaluate(() => window.__lab.swarm.editablePolicyInfo())).layers[Number(await navigationPage.locator("#lab-policy-editor .policy-editor__layer").inputValue())];
    const weightIndex = parseNetworkWeightLabel(label, layer, baseline.length).index;
    const current = Number(await input.inputValue());
    const candidate = Math.fround(current + 0.5 <= 100 ? current + 0.5 : current - 0.5);
    const expected = baseline.slice();
    expected[weightIndex] = candidate;
    await input.fill(String(candidate));
    await input.fill("101");
    const beforeNavigation = await navigationPage.evaluate(() => ({
      value: document.querySelector("#lab-policy-editor .policy-editor__number").value,
      valid: document.querySelector("#lab-policy-editor .policy-editor__number").validity.valid,
      focused: document.activeElement?.classList.contains("policy-editor__number"),
      layer: document.querySelector("#lab-policy-editor .policy-editor__layer").value,
      neuron: document.querySelector("#lab-policy-editor .policy-editor__neuron").value,
      page: document.querySelector("#lab-policy-editor .policy-editor__page").textContent,
      weights: Array.from(window.__lab.swarm.editableWeights()),
    }));
    if (kind === "layer") await navigationPage.locator("#lab-policy-editor .policy-editor__layer").selectOption("1");
    if (kind === "neuron") await navigationPage.locator("#lab-policy-editor .policy-editor__neuron").selectOption("1");
    if (kind === "next") await navigationPage.locator("#lab-policy-editor .policy-editor__pager button").nth(1).click();
    if (kind === "previous") await navigationPage.locator("#lab-policy-editor .policy-editor__pager button").first().click();
    const afterInvalidNavigation = await navigationPage.evaluate(() => ({
      value: document.querySelector("#lab-policy-editor .policy-editor__number").value,
      valid: document.querySelector("#lab-policy-editor .policy-editor__number").validity.valid,
      focused: document.activeElement?.classList.contains("policy-editor__number"),
      layer: document.querySelector("#lab-policy-editor .policy-editor__layer").value,
      neuron: document.querySelector("#lab-policy-editor .policy-editor__neuron").value,
      page: document.querySelector("#lab-policy-editor .policy-editor__page").textContent,
      notice: document.querySelector("#lab-policy-notice").textContent,
      weights: Array.from(window.__lab.swarm.editableWeights()),
    }));
    const blocked = navigationDetailsOpened && beforeNavigation.value === "101" && !beforeNavigation.valid && beforeNavigation.focused &&
      afterInvalidNavigation.value === "101" && !afterInvalidNavigation.valid && afterInvalidNavigation.focused &&
      afterInvalidNavigation.layer === beforeNavigation.layer && afterInvalidNavigation.neuron === beforeNavigation.neuron &&
      afterInvalidNavigation.page === beforeNavigation.page &&
      JSON.stringify(beforeNavigation.weights) === JSON.stringify(expected) &&
      JSON.stringify(afterInvalidNavigation.weights) === JSON.stringify(expected);
    check(`invalid network input blocks ${kind} navigation and preserves the full WASM vector`, blocked,
      JSON.stringify({ beforeNavigation, afterInvalidNavigation }));

    const stillInvalid = navigationPage.locator("#lab-policy-editor .policy-editor__number").first();
    await stillInvalid.fill(String(candidate));
    const corrected = await navigationPage.evaluate(() => ({
      valid: document.querySelector("#lab-policy-editor .policy-editor__number").validity.valid,
      value: Number(document.querySelector("#lab-policy-editor .policy-editor__number").value),
    }));
    if (kind === "layer") await navigationPage.locator("#lab-policy-editor .policy-editor__layer").selectOption("1");
    if (kind === "neuron") await navigationPage.locator("#lab-policy-editor .policy-editor__neuron").selectOption("1");
    if (kind === "next") await navigationPage.locator("#lab-policy-editor .policy-editor__pager button").nth(1).click();
    if (kind === "previous") await navigationPage.locator("#lab-policy-editor .policy-editor__pager button").first().click();
    const movedAfterCorrection = await navigationPage.evaluate((action) => {
      if (action === "layer") return document.querySelector("#lab-policy-editor .policy-editor__layer").value === "1";
      if (action === "neuron") return document.querySelector("#lab-policy-editor .policy-editor__neuron").value === "1";
      return action === "next"
        ? document.querySelector("#lab-policy-editor .policy-editor__page").textContent.startsWith("Incoming weights 17–32")
        : document.querySelector("#lab-policy-editor .policy-editor__page").textContent.startsWith("Incoming weights 1–16");
    }, kind);
    await navigationPage.waitForFunction((weights) => window.__lab.swarm.editableWeights().length === weights.length &&
      window.__lab.swarm.editableWeights().every((value, index) => value === weights[index]), expected, { timeout: 5000 });
    check(`valid input recovery enables ${kind} navigation and applies the edited WASM weight`, corrected.valid && corrected.value === candidate &&
      movedAfterCorrection && JSON.stringify(await navigationPage.evaluate(() => Array.from(window.__lab.swarm.editableWeights()))) === JSON.stringify(expected),
    JSON.stringify({ corrected, movedAfterCorrection, weightIndex, candidate }));
  };
  for (const kind of ["layer", "neuron", "next", "previous"]) await navigateNetwork(kind);
  check("network navigation guard page has no browser errors", faults(navigationLog).length === 0, faults(navigationLog).join(" | "));
  await navigationPage.close();
  phase("desktop-policy-navigation-complete");

  for (const env of EXPECTED_ENVS) {
    await page.selectOption("#lab-env", env);
    await setLanes(page, 1);
    await page.click('#lab-policy button[data-value="random"]');
    const setup = await page.evaluate(() => ({
      env: window.__lab.env,
      lanes: window.__lab.swarm.lanes(),
      error: window.__lab.error,
      sliderMax: Number(document.getElementById("lab-lanes").max),
    }));
    check(
      `lab admits ${env}, applies its lane cap, and resets cleanly`,
      setup.env === env && setup.lanes === 1 && setup.error === null && setup.sliderMax === Math.log2(MAX_LANES(env)),
      JSON.stringify(setup),
    );
    const first = await stepLabOnce(page);
    const expectedActionWidth = actionWidth(env);
    const transitionOk = first.transition.length === 4 + expectedActionWidth && first.transition.every(Number.isFinite) &&
      (first.transition[1] === 0 || first.transition[1] === 1) && (first.transition[2] === 0 || first.transition[2] === 1) &&
      first.obs.length === OBS_LENGTHS[env] && first.obs.every(Number.isFinite) && Number.isFinite(first.transition[0]);
    const pixels = await painted(page, "#lab-canvas");
    check(
      `Random action gives ${env} a finite shaped observation, reward, transition, and scene`,
      first.env === env && first.lanes === 1 && first.error === null && transitionOk && pixels > 300,
      `${first.obs.length} obs; transition ${first.transition.join(",")}; ${pixels} px`,
    );
    if (env === EXPECTED_ENVS[0]) {
      const hiddenLayout = await labLayout(page);
      check("random policy keeps manual controls hidden below the scene", labLayoutIsValid(hiddenLayout, false), JSON.stringify(hiddenLayout));
    }
    if (env === "tsp") {
      check("TSP offers automated policies without manual controls", await page.locator('#lab-policy button[data-value="manual"]').count() === 0);
    } else {
      await page.click('#lab-policy button[data-value="manual"]');
      const manualLayout = await labLayout(page);
      check(`${env} desktop manual controls occupy a separate row`, labLayoutIsValid(manualLayout, true), JSON.stringify(manualLayout));
    }
    await page.click('#lab-policy button[data-value="random"]');
    await page.locator(".lab").screenshot({ path: join(evidence, `10-env-${env}.png`) });

    const expectedHash = await expectedLabShareHash(page);
    await page.waitForFunction((hash) => location.hash === hash, expectedHash, { timeout: 5000 });
    const shareHash = await page.evaluate(() => location.hash);
    const other = env === EXPECTED_ENVS[0] ? EXPECTED_ENVS[1] : EXPECTED_ENVS[0];
    await page.selectOption("#lab-env", other);
    const otherHash = await expectedLabShareHash(page);
    await page.waitForFunction((hash) => location.hash === hash, otherHash, { timeout: 5000 });
    await page.evaluate((hash) => (location.hash = hash), shareHash);
    await page.waitForFunction((id) => window.__lab.env === id && window.__lab.swarm.lanes() === 1 && window.__lab.policy === "random", env, { timeout: 10000 });
    const replay = await stepLabOnce(page);
    check(
      `${env} share link restores state and replays the seeded transition`,
      replay.obs.join() === first.obs.join() && replay.transition.join() === first.transition.join(),
      `${shareHash}; first ${first.transition.join(",")}; replay ${replay.transition.join(",")}`,
    );
  }
  // Rapier has a 1,024-lane cap while ordinary environments retain 16,384.
  await page.selectOption("#lab-env", "cartpole");
  await setLanes(page, 16384);
  await page.selectOption("#lab-env", "lander");
  const rapierCap = await page.evaluate(() => [window.__lab.lanes, Number(document.getElementById("lab-lanes").max)]);
  await page.selectOption("#lab-env", "cartpole");
  const ordinaryCap = await page.evaluate(() => [window.__lab.lanes, Number(document.getElementById("lab-lanes").max)]);
  check("environment switches enforce and restore the 1,024 / 16,384 lane caps", rapierCap.join() === "1024,10" && ordinaryCap.join() === "1024,14", `${rapierCap.join("/")} then ${ordinaryCap.join("/")}`);
  // The advertised Rapier ceiling must construct and step for all three rows. Performance remains
  // qualified at the previous 64-lane Rapier workload below.
  for (const env of FEATURED_RAPIER_ENVS) {
    await page.selectOption("#lab-env", env);
    await setLanes(page, 1024);
    await page.click('#lab-policy button[data-value="random"]');
    const before = await page.evaluate(() => window.__lab.swarm.totalSteps());
    await page.click("#lab-once");
    await page.waitForFunction((steps) => window.__lab.swarm.totalSteps() === steps + 1024, before, { timeout: 30000 });
    const batch = await page.evaluate(() => {
      const swarm = window.__lab.swarm;
      return {
        env: window.__lab.env,
        lanes: swarm.lanes(),
        steps: swarm.totalSteps(),
        error: window.__lab.error,
        bounds: Array.from(swarm.actionBounds()),
        rows: Array.from({ length: swarm.lanes() }, (_, i) => ({
          obs: Array.from(swarm.observation(i) ?? []),
          transition: Array.from(swarm.lastTransition(i) ?? []),
        })),
      };
    });
    const width = actionWidth(env);
    const rowsValid = batch.rows.length === 1024 && batch.rows.every(({ obs, transition }) =>
      obs.length === OBS_LENGTHS[env] && obs.every(Number.isFinite) &&
      transition.length === 4 + width && transition.every(Number.isFinite) &&
      (transition[1] === 0 || transition[1] === 1) && (transition[2] === 0 || transition[2] === 1) &&
      (DISCRETE_ACTIONS[env]
        ? Number.isInteger(transition[4]) && transition[4] >= 0 && transition[4] < DISCRETE_ACTIONS[env]
        : transition.slice(4).every((action, axis) => action >= batch.bounds[2 * axis] && action <= batch.bounds[2 * axis + 1])));
    const tiles = await page.textContent("#lab-rate");
    const pixels = await painted(page, "#lab-canvas");
    check(
      `${env} steps all 1,024 Rapier lanes with valid finite transitions`,
      batch.env === env && batch.lanes === 1024 && batch.steps === before + 1024 && batch.error === null && rowsValid &&
        pixels > 500,
      `${JSON.stringify({ lanes: batch.lanes, stepDelta: batch.steps - before, rows: batch.rows.length, validRows: batch.rows.filter(({ obs, transition }) => obs.length === OBS_LENGTHS[env] && obs.every(Number.isFinite) && transition.length === 4 + width && transition.every(Number.isFinite)).length, tiles, pixels, error: batch.error })}`,
    );
  }
  await page.click("#lab-pause");
  // The lab constructs its Rust WASM swarm with seed 42. Reset while paused so the scene starts
  // from that exact state with zero steps, independent of frames consumed during page startup.
  const sceneDecode = (data) => {
    let i = 0;
    if (data[i++] !== 1) throw new Error("Expected one packed scene");
    const count = data[i++];
    const primitives = [];
    for (let p = 0; p < count; p++) {
      const tag = data[i++];
      if (tag === 0) {
        const fields = data.slice(i, i + 5);
        i += 5;
        primitives.push({ tag, fields, color: data.slice(i, i + 4) });
        i += 4;
      } else if (tag === 1 || tag === 2) {
        const width = tag === 1 ? 3 : 4;
        const fields = data.slice(i, i + width);
        i += width;
        primitives.push({ tag, fields, color: data.slice(i, i + 4) });
        i += 4;
      } else if (tag === 3) {
        const points = data[i++];
        const fields = data.slice(i, i + 2 * points);
        i += 2 * points;
        primitives.push({ tag, fields, color: data.slice(i, i + 4) });
        i += 4;
      } else {
        throw new Error(`Unknown packed scene primitive ${tag}`);
      }
    }
    return primitives;
  };
  const selectSceneLab = async (env) => {
    await page.selectOption("#lab-env", env);
    await setLanes(page, 1);
    await page.click('#lab-policy button[data-value="manual"]');
    await page.waitForFunction((id) => window.__lab.env === id && window.__lab.policy === "manual" && window.__lab.swarm?.lanes() === 1 && !window.__lab.busy, env, { timeout: 10000 });
    if (!(await page.evaluate(() => window.__lab.held))) await page.click("#lab-pause");
    await page.waitForFunction(() => window.__lab.held, null, { timeout: 10000 });
    return page.evaluate(() => {
      const swarm = window.__lab.swarm;
      swarm.reset();
      return { env: window.__lab.env, simulator: swarm.simulator(), held: window.__lab.held, steps: swarm.totalSteps(), error: window.__lab.error };
    });
  };
  const sceneErrorsBefore = faults(log).length;
  const reacher = await page.evaluate(() => {
    let swarm;
    try {
      swarm = new window.wasmBindings.Swarm("reacher", 1, 42);
      swarm.reset();
      return {
        envId: swarm.envId(),
        lanes: swarm.lanes(),
        observation: Array.from(swarm.observation(0)),
        scene: Array.from(swarm.scenes(1)),
        steps: swarm.totalSteps(),
        error: null,
      };
    } catch (error) {
      return { error: String(error) };
    } finally {
      swarm?.free();
    }
  });
  const reacherLines = reacher.scene ? sceneDecode(reacher.scene).filter((primitive) => primitive.tag === 0) : [];
  const reacherExpected = [0, 6].map((offset) => {
    const [x, y, angle] = (reacher.observation ?? []).slice(offset, offset + 3);
    const halfLink = 0.5 / 2;
    const sceneScale = 0.9 / (2 * 0.5);
    return [
      (x - halfLink * Math.cos(angle)) * sceneScale,
      (y - halfLink * Math.sin(angle)) * sceneScale,
      (x + halfLink * Math.cos(angle)) * sceneScale,
      (y + halfLink * Math.sin(angle)) * sceneScale,
    ];
  });
  const reacherEndpoints = reacherLines.map(({ fields }) => Array.from(fields.slice(0, 4)));
  const reacherLengths = reacherEndpoints.map(([x1, y1, x2, y2]) => Math.hypot(x2 - x1, y2 - y1));
  const reacherEndpointErrors = reacherEndpoints.map((actual, i) => Math.max(...actual.map((value, j) => Math.abs(value - reacherExpected[i][j]))));
  check(
    "native Reacher reset link endpoints match independent 0.5 m geometry at scene scale 0.9",
    reacher.envId === "rs/physics/reacher" && reacher.lanes === 1 && reacher.steps === 0 && reacher.error === null &&
      reacher.observation.length === 14 && reacher.observation.every(Number.isFinite) &&
      reacherLines.length === 2 && reacherEndpointErrors.every((error) => error < 1e-6) && reacherLengths.every((length) => Math.abs(length - 0.45) < 1e-6) && sceneErrorsBefore === faults(log).length,
    JSON.stringify({ envId: reacher.envId, lanes: reacher.lanes, steps: reacher.steps, endpoints: reacherEndpoints, expected: reacherExpected, lengths: reacherLengths, endpointErrors: reacherEndpointErrors, error: reacher.error }),
  );

  const ascentScene = async (env, action) => {
    const setup = await selectSceneLab(env);
    const ascent = await page.evaluate((action) => {
      const swarm = window.__lab.swarm;
      for (let n = 1; n <= 300; n++) {
        const before = swarm.totalSteps();
        swarm.step("manual", action, 1);
        const steps = swarm.totalSteps();
        const observation = Array.from(swarm.observation(0));
        const transition = Array.from(swarm.lastTransition(0) ?? []);
        if (steps !== before + 1) return { fault: `step count ${before} -> ${steps}`, n, steps, observation, transition };
        if (transition[1] || transition[2]) return { ended: true, n, steps, observation, transition };
        if (observation[1] > 12) return { n, steps, observation, transition, scene: Array.from(swarm.scenes(1)) };
      }
      return { fault: "did not pass height 12 within 300 steps", steps: swarm.totalSteps(), observation: Array.from(swarm.observation(0)) };
    }, action);
    if (!ascent.scene) {
      check(`${env} ascent reaches valid height above the old camera ceiling`, false, JSON.stringify({ setup, ascent }));
      return;
    }
    const primitives = sceneDecode(ascent.scene);
    const hull = primitives.find((primitive) => primitive.tag === 3);
    const pad = primitives.find((primitive) => primitive.tag === 2 && primitive.color[1] > 100);
    const hullColorValid = Boolean(hull && hull.color[2] > hull.color[1] && hull.color[2] > hull.color[0]);
    const padColorValid = Boolean(pad && pad.color[1] > pad.color[0] && pad.color[1] > pad.color[2]);
    const geometryValid = hull?.fields.length === 8 && pad?.fields.length === 4 && hullColorValid && padColorValid &&
      hull.fields.every(Number.isFinite) && pad.fields.every(Number.isFinite);
    await page.evaluate(() => new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done))));
    const pixels = geometryValid ? await page.evaluate(([hullColor, padColor]) => {
      const canvas = document.querySelector("#lab-canvas");
      if (!canvas || !canvas.width || !canvas.height) return { width: 0, height: 0, hull: 0, pad: 0 };
      const data = canvas.getContext("2d").getImageData(0, 0, canvas.width, canvas.height).data;
      const count = (color) => {
        let n = 0;
        for (let i = 0; i < data.length; i += 4) {
          const [r, g, b, a] = data.slice(i, i + 4);
          if (a > 240 && (color[2] > color[1]
            ? b > 150 && b > g * 1.2 && g > r * 1.3
            : g > 120 && g > r * 1.5 && g > b * 1.1)) n++;
        }
        return n;
      };
      return { width: canvas.width, height: canvas.height, hull: count(hullColor), pad: count(padColor) };
    }, [hull.color, pad.color]) : { width: 0, height: 0, hull: 0, pad: 0 };
    const current = await page.evaluate(() => ({
      steps: window.__lab.swarm.totalSteps(),
      error: window.__lab.error,
      transition: Array.from(window.__lab.swarm.lastTransition(0) ?? []),
    }));
    check(
      `${env} ascent keeps hull and landing pad visible above height 12`,
      setup.env === env && setup.simulator === "rust" && setup.held && setup.steps === 0 && setup.error === null &&
        ascent.steps === ascent.n && ascent.observation[1] > 12 && ascent.transition.length >= 5 &&
        ascent.transition.every(Number.isFinite) && ascent.transition[1] === 0 && ascent.transition[2] === 0 &&
        geometryValid && pixels.width > 0 && pixels.height > 0 && pixels.hull > 0 && pixels.pad > 0 &&
        current.steps === ascent.steps && current.error === null && current.transition[1] === 0 && current.transition[2] === 0 && sceneErrorsBefore === faults(log).length,
      JSON.stringify({ height: ascent.observation[1], steps: `${setup.steps} -> ${ascent.steps} (${ascent.n} actual steps)`, transition: ascent.transition, geometryValid, pixels, error: current.error }),
    );
    await page.locator(".lab").screenshot({ path: join(evidence, `11-scene-${env}-ascent.png`), animations: "disabled" });
  };
  await ascentScene("lander", Float32Array.of(1, 0));

  // Toy text controls are actions, not held directions: each visible button or key press takes
  // exactly one step, including Taxi's pickup/drop-off and Blackjack's stick/hit, while idle stays still.
  const toyActions = { taxi: 6 };
  if (await page.evaluate(() => window.__lab.held)) await page.click("#lab-pause");
  await page.waitForFunction(() => !window.__lab.held, null, { timeout: 10000 });
  for (const [env, count] of Object.entries(toyActions)) {
    await page.selectOption("#lab-env", env);
    await setLanes(page, 1);
    await page.click('#lab-policy button[data-value="manual"]');
    await page.waitForFunction((id) => window.__lab.env === id && window.__lab.policy === "manual" && window.__lab.swarm.lanes() === 1, env, { timeout: 10000 });
    let idleBefore = await page.evaluate(() => window.__lab.swarm.totalSteps());
    // Fixed: an idle manual toy must NOT step during this interval.
    await page.waitForTimeout(300);
    const idleAfter = await page.evaluate(() => window.__lab.swarm.totalSteps());
    const controls = await page.$$eval("#lab-keys button[data-action]", (buttons) => buttons.map((button) => ({ action: Number(button.dataset.action), key: button.dataset.key, label: button.getAttribute("aria-label") })));
    const expectedKeys = TOY_ACTION_KEYS[env];
    const keyMapOk = controls.length === Object.keys(expectedKeys).length && controls.every((control) => expectedKeys[control.key] === control.action);
    const requested = [];
    const actionResults = [];
    for (const control of controls) {
      const before = await page.evaluate(() => window.__lab.swarm.totalSteps());
      await page.locator(`#lab-keys button[data-action="${control.action}"]`).click();
      await page.waitForFunction((steps) => window.__lab.swarm.totalSteps() > steps, before, { timeout: 10000 });
      const state = await labSnapshot(page);
      requested.push(control.action);
      actionResults.push({ action: state.transition[4], reward: state.transition[0], label: control.label });
      // Fixed: no further step may follow during this interval (exactly one action, no idle move).
      await page.waitForTimeout(100);
      const afterIdle = await page.evaluate(() => window.__lab.swarm.totalSteps());
      actionResults.at(-1).exactlyOne = state.steps === before + 1 && afterIdle === state.steps;
    }
    const actionsOk = requested.length === count && [...new Set(requested)].sort((a, b) => a - b).join() === Array.from({ length: count }, (_, i) => i).join() &&
      actionResults.every((result, index) => result.action === requested[index] && Number.isFinite(result.reward) && result.exactlyOne);
    check(`${env} manual mode stays idle and each control performs its named action once`, idleAfter === idleBefore && keyMapOk && actionsOk, JSON.stringify({ controls, keyMapOk, actionResults, idle: `${idleBefore} -> ${idleAfter}` }));

    if (env === "blackjack") await page.locator("#lab-canvas").click();
    let stickTransition = null;
    for (const control of controls) {
      if (env !== "blackjack") {
        const keyName = ({ KeyP: "p", KeyD: "d", Space: "Space" })[control.key] ?? control.key;
        await page.locator("#lab-canvas").click();
        const beforeCanvasKey = await page.evaluate(() => window.__lab.swarm.totalSteps());
        await page.keyboard.press(keyName);
        await page.waitForFunction((steps) => window.__lab.swarm.totalSteps() > steps, beforeCanvasKey, { timeout: 10000 });
        const canvasKeyState = await labSnapshot(page);
        // Fixed: no further step may follow during this interval (exactly one action, no idle move).
        await page.waitForTimeout(100);
        const afterCanvasKey = await page.evaluate(() => window.__lab.swarm.totalSteps());
        const canvasKeyOnce = canvasKeyState.steps === beforeCanvasKey + 1 && afterCanvasKey === canvasKeyState.steps && canvasKeyState.transition[4] === control.action;
        check(`${env} canvas ${control.key} takes one matching action`, canvasKeyOnce, `${canvasKeyState.transition.join(",")}; ${beforeCanvasKey} -> ${canvasKeyState.steps} -> ${afterCanvasKey}`);

        const button = page.locator(`#lab-keys button[data-action="${control.action}"]`);
        const beforeClick = await page.evaluate(() => window.__lab.swarm.totalSteps());
        await button.click();
        await page.waitForFunction((steps) => window.__lab.swarm.totalSteps() > steps, beforeClick, { timeout: 10000 });
        const clickState = await labSnapshot(page);
        // Fixed: no further step may follow during this interval (exactly one action, no idle move).
        await page.waitForTimeout(100);
        const afterClickIdle = await page.evaluate(() => window.__lab.swarm.totalSteps());
        const clickOnce = clickState.steps === beforeClick + 1 && afterClickIdle === clickState.steps && clickState.transition[4] === control.action;
        const beforeKey = clickState.steps;
        await page.keyboard.press(keyName);
        await page.waitForFunction((steps) => window.__lab.swarm.totalSteps() > steps, beforeKey, { timeout: 10000 });
        const keyState = await labSnapshot(page);
        // Fixed: no further step may follow during this interval (exactly one action, no idle move).
        await page.waitForTimeout(100);
        const afterKeyIdle = await page.evaluate(() => ({ steps: window.__lab.swarm.totalSteps(), queued: window.__lab.manualQueue.length }));
        const buttonKeepsFocus = await button.evaluate((element) => document.activeElement === element);
        const keyOnce = buttonKeepsFocus && keyState.steps === beforeKey + 1 && afterKeyIdle.steps === keyState.steps && afterKeyIdle.queued === 0 && keyState.transition[4] === control.action && Number.isFinite(keyState.transition[0]);
        check(`${env} click then focused ${control.key} performs one matching action each`, clickOnce && keyOnce, JSON.stringify({ action: control.action, focus: await page.evaluate(() => document.activeElement.outerHTML), click: { before: beforeClick, transition: clickState.transition, steps: afterClickIdle }, key: { before: beforeKey, transition: keyState.transition, steps: afterKeyIdle } }));
        continue;
      }
      const beforeKey = await page.evaluate(() => window.__lab.swarm.totalSteps());
      const keyName = ({ KeyP: "p", KeyD: "d", Space: "Space" })[control.key] ?? control.key;
      await page.keyboard.press(keyName);
      await page.waitForFunction((steps) => window.__lab.swarm.totalSteps() > steps, beforeKey, { timeout: 10000 });
      const keyState = await labSnapshot(page);
      // Fixed: no further step may follow during this interval (exactly one action, no idle move).
      await page.waitForTimeout(100);
      const afterKeyIdle = await page.evaluate(() => window.__lab.swarm.totalSteps());
      const matched = keyState.steps === beforeKey + 1 && afterKeyIdle === keyState.steps && keyState.transition[4] === control.action && Number.isFinite(keyState.transition[0]);
      check(`${env} keyboard ${control.key} takes exactly one matching action`, matched, `${keyState.transition.join(",")}; ${beforeKey} -> ${keyState.steps} -> ${afterKeyIdle}`);
      if (env === "blackjack" && control.action === 0) stickTransition = keyState.transition;
    }
    if (env === "blackjack") {
      check("Blackjack Stick produces a terminal transition", stickTransition?.[1] === 1 && stickTransition?.[2] === 0, stickTransition?.join(",") ?? "missing Stick transition");
    }

    // While paused, a toy step requires one selected action; an empty queue cannot trigger an
    // implicit idle move. This covers the explicit Step once path as well as live key handling.
    await page.click("#lab-pause");
    await page.waitForFunction(() => / · paused$/.test(document.getElementById("lab-rate").textContent), null, { timeout: 10000 });
    const beforeQueue = await page.evaluate(() => window.__lab.swarm.totalSteps());
    const emptyQueueDisabled = await page.locator("#lab-once").isDisabled();
    // Fixed: no further step may follow during this interval (exactly one action, no idle move).
    await page.waitForTimeout(100);
    const emptyQueueSteps = await page.evaluate(() => window.__lab.swarm.totalSteps());
    const chosen = controls.at(-1);
    await page.locator(`#lab-keys button[data-action="${chosen.action}"]`).click();
    const queuedButtonEnabled = !(await page.locator("#lab-once").isDisabled());
    await page.click("#lab-once");
    await page.waitForFunction((steps) => window.__lab.swarm.totalSteps() === steps + 1, beforeQueue, { timeout: 10000 });
    const queuedState = await labSnapshot(page);
    // Fixed: no further step may follow during this interval (exactly one action, no idle move).
    await page.waitForTimeout(100);
    const queueIdleSteps = await page.evaluate(() => window.__lab.swarm.totalSteps());
    check(`${env} paused Step once requires and consumes the selected action`, emptyQueueDisabled && emptyQueueSteps === beforeQueue && queuedButtonEnabled && queuedState.transition[4] === chosen.action && queueIdleSteps === beforeQueue + 1 && await page.locator("#lab-once").isDisabled(), JSON.stringify({ chosen, emptyQueueDisabled, emptyQueueSteps, queuedButtonEnabled, transition: queuedState.transition, steps: queueIdleSteps }));
    if (env === "blackjack") {
      await page.evaluate(() => {
        window.__activationProbe = { events: [], clicks: 0 };
        if (!window.__activationProbeInstalled) {
          window.__activationProbeInstalled = true;
          window.addEventListener("keydown", (event) => {
            if (event.target instanceof Element && event.target.closest("#lab-keys button[data-action]")) window.__activationProbe?.events.push({ code: event.code, repeat: event.repeat });
          }, true);
          window.addEventListener("click", (event) => {
            if (event.target instanceof Element && event.target.closest("#lab-keys button[data-action]")) window.__activationProbe && window.__activationProbe.clicks++;
          }, true);
        }
      });
      for (const [action, keyName, code] of [[0, "Enter", "Enter"], [1, "Space", "Space"]]) {
        await page.evaluate(() => { window.__activationProbe.events = []; window.__activationProbe.clicks = 0; });
        const button = page.locator(`#lab-keys button[data-action="${action}"]`);
        await button.focus();
        const beforeActivation = await page.evaluate(() => window.__lab.swarm.totalSteps());
        await page.keyboard.down(keyName);
        const afterFirstDown = await page.evaluate(() => ({ queued: window.__lab.manualQueue.length, clicks: window.__activationProbe.clicks }));
        await page.keyboard.down(keyName);
        const afterRepeatDown = await page.evaluate(() => ({ queued: window.__lab.manualQueue.length, clicks: window.__activationProbe.clicks }));
        await page.keyboard.up(keyName);
        // Fixed: releasing the key must NOT activate the button a second time during this interval.
        await page.waitForTimeout(50);
        const afterRelease = await page.evaluate(() => ({ queued: window.__lab.manualQueue.length, clicks: window.__activationProbe.clicks, events: [...window.__activationProbe.events], steps: window.__lab.swarm.totalSteps() }));
        const keyEvents = afterRelease.events.slice(-2);
        const firstPhaseCorrect = keyName === "Enter" ? afterFirstDown.queued === 1 && afterFirstDown.clicks === 1 : afterFirstDown.queued === 0 && afterFirstDown.clicks === 0;
        const repeatIgnored = afterRepeatDown.queued === (keyName === "Enter" ? 1 : 0) && afterRepeatDown.clicks === (keyName === "Enter" ? 1 : 0);
        const releasedOnce = afterRelease.queued === 1 && afterRelease.clicks === 1 && afterRelease.steps === beforeActivation && keyEvents.length === 2 && keyEvents.every((event, index) => event.code === code && event.repeat === (index === 1));
        check(`focused Blackjack ${keyName} repeats once and activates natively once`, firstPhaseCorrect && repeatIgnored && releasedOnce, JSON.stringify({ action, beforeActivation, afterFirstDown, afterRepeatDown, afterRelease }));
        await page.click("#lab-once");
        await page.waitForFunction((steps) => window.__lab.swarm.totalSteps() === steps + 1, beforeActivation, { timeout: 10000 });
        const activationState = await labSnapshot(page);
        const activationQueue = await page.evaluate(() => window.__lab.manualQueue.length);
        check(`focused Blackjack ${keyName} consumes one matching action`, activationState.steps === beforeActivation + 1 && activationState.transition[4] === action && activationQueue === 0 && await page.locator("#lab-once").isDisabled(), JSON.stringify({ action, transition: activationState.transition, steps: activationState.steps, queued: activationQueue }));
      }

      const beforeEnter = await page.evaluate(() => window.__lab.swarm.totalSteps());
      await page.locator('#lab-keys button[data-action="1"]').click();
      await page.locator("#lab-once").focus();
      await page.keyboard.press("Enter");
      await page.waitForFunction((steps) => window.__lab.swarm.totalSteps() === steps + 1, beforeEnter, { timeout: 10000 });
      const enterState = await labSnapshot(page);
      // Fixed: no further step may follow during this interval (exactly one action, no idle move).
      await page.waitForTimeout(100);
      const enterIdle = await page.evaluate(() => ({ steps: window.__lab.swarm.totalSteps(), queued: window.__lab.manualQueue.length, held: window.__lab.held }));
      check("focused Enter activates Blackjack Step once for queued Hit only", enterState.transition[4] === 1 && enterState.steps === beforeEnter + 1 && enterIdle.steps === enterState.steps && enterIdle.queued === 0 && enterIdle.held && await page.locator("#lab-once").isDisabled(), JSON.stringify({ transition: enterState.transition, beforeEnter, enterIdle }));

      await page.locator("#lab-pause").focus();
      await page.keyboard.press("Space");
      await page.waitForFunction(() => !window.__lab.held, null, { timeout: 10000 });
      // Fixed: no further step may follow during this interval (exactly one action, no idle move).
      await page.waitForTimeout(100);
      const afterSpace = await page.evaluate(() => ({ steps: window.__lab.swarm.totalSteps(), queued: window.__lab.manualQueue.length, held: window.__lab.held }));
      await page.keyboard.press("Enter");
      await page.waitForFunction(() => window.__lab.held, null, { timeout: 10000 });
      const afterPauseEnter = await page.evaluate(() => ({ steps: window.__lab.swarm.totalSteps(), queued: window.__lab.manualQueue.length, held: window.__lab.held }));
      check("focused Space and Enter toggle Pause without queueing Blackjack actions", afterSpace.held === false && afterPauseEnter.held && afterSpace.queued === 0 && afterPauseEnter.queued === 0 && afterPauseEnter.steps === afterSpace.steps && await page.locator("#lab-once").isDisabled(), JSON.stringify({ afterSpace, afterPauseEnter }));
    }
    await page.click("#lab-pause");
  }
  // Drive every non-toy manual mapping with browser key events. Discrete bindings reach every
  // action index; continuous positive-axis bindings reach each axis's declared upper bound.
  for (const env of Object.keys(MANUAL_DISCRETE_KEYS).concat(Object.keys(MANUAL_CONTINUOUS_POSITIVE))) {
    await page.selectOption("#lab-env", env);
    await setLanes(page, 1);
    await page.click('#lab-policy button[data-value="manual"]');
    await page.locator("#lab-canvas").click();
    const expected = MANUAL_DISCRETE_KEYS[env];
    if (expected) {
      await page.click("#lab-pause");
      await page.waitForFunction(() => / · paused$/.test(document.getElementById("lab-rate").textContent), null, { timeout: 10000 });
      for (const [key, action] of expected) {
        // Space drives the court only when the canvas owns focus; on a button it activates UI.
        await page.locator("#lab-canvas").focus();
        if (key) await page.keyboard.down(key);
        const state = await stepLabOnce(page);
        if (key) await page.keyboard.up(key);
        check(`${env} manual ${key ?? "idle"} action reaches ${action}`, state.transition[4] === action && Number.isFinite(state.transition[0]), `${state.transition.join(",")}`);
      }
      await page.click("#lab-pause");
    } else {
      await page.click("#lab-pause");
      await page.waitForFunction(() => / · paused$/.test(document.getElementById("lab-rate").textContent), null, { timeout: 10000 });
      const bounds = await page.evaluate(() => Array.from(window.__lab.swarm.actionBounds()));
      if (env === "pendulum") {
        const button = page.locator('#lab-keys button[aria-label="Apply positive pendulum torque"]');
        const pointerOwners = () => page.evaluate(() => {
          const button = document.querySelector('#lab-keys button[aria-label="Apply positive pendulum torque"]');
          const canvas = document.getElementById("lab-canvas");
          const rect = button.getBoundingClientRect();
          const point = { x: rect.left + rect.width / 2, y: rect.top + rect.height / 2 };
          const describe = (element) => element && `${element.tagName.toLowerCase()}${element.id ? `#${element.id}` : ""}${element.getAttribute("aria-label") ? `[aria-label="${element.getAttribute("aria-label")}"]` : ""}`;
          const box = (element) => {
            const { x, y, width, height } = element.getBoundingClientRect();
            return { x, y, width, height };
          };
          return {
            keys: [...window.__lab.keys],
            keyboardKeys: [...window.__lab.keyboardKeys],
            pointerKeys: [...window.__lab.pointerKeys].map(([id, key]) => [id, key]),
            buttonKeys: [...window.__lab.buttonKeys].map(([element, owner]) => [describe(element), owner.key, [...owner.codes]]),
            action: Array.from(window.__lab.manualAction()),
            focus: describe(document.activeElement),
            hit: describe(document.elementFromPoint(point.x, point.y)),
            buttonBounds: box(button),
            canvasBounds: box(canvas),
          };
        });
        await button.focus();
        const focused = await button.evaluate((element) => document.activeElement === element);
        await page.keyboard.down("ArrowLeft");
        const held = await page.evaluate(() => window.__lab.keys.has("ArrowLeft"));
        const state = await stepLabOnce(page);
        await page.keyboard.up("ArrowLeft");
        check("Pendulum ArrowLeft works while its continuous control has focus through Step once blur", focused && held && state.transition[4] === bounds[1] && Number.isFinite(state.transition[0]), `${state.transition.slice(4).join(",")} vs ${bounds.join(",")}; focused ${focused}; held ${held}`);

        await button.focus();
        await button.hover();
        await page.mouse.down();
        const pointerDownOwners = await pointerOwners();
        await page.keyboard.down("ArrowLeft");
        await page.locator("#lab-canvas").hover();
        const pointerExitState = await page.evaluate(() => ({ held: window.__lab.keys.has("ArrowLeft"), action: Array.from(window.__lab.manualAction()) }));
        await page.mouse.up();
        const pointerExitStep = await stepLabOnce(page);
        await page.keyboard.up("ArrowLeft");
        const afterKeyboardRelease = await page.evaluate(() => ({ held: window.__lab.keys.has("ArrowLeft"), action: Array.from(window.__lab.manualAction()) }));
        check("Pendulum keyboard hold survives pointer exit until keyboard release", pointerDownOwners.pointerKeys.some(([, key]) => key === "ArrowLeft") && pointerExitState.held && pointerExitState.action[0] === bounds[1] && pointerExitStep.transition[4] === bounds[1] && !afterKeyboardRelease.held && afterKeyboardRelease.action[0] === 0 && Number.isFinite(pointerExitStep.transition[0]), JSON.stringify({ pointerDownOwners, pointerExitState, transition: pointerExitStep.transition, afterKeyboardRelease }));

        await button.focus();
        await page.keyboard.down("ArrowLeft");
        await button.hover();
        await page.mouse.down();
        const overlapOwners = await pointerOwners();
        await page.keyboard.up("ArrowLeft");
        const afterKeyboardFirstRelease = await page.evaluate(() => ({ held: window.__lab.keys.has("ArrowLeft"), action: Array.from(window.__lab.manualAction()) }));
        await page.mouse.up();
        const afterPointerRelease = await page.evaluate(() => ({ held: window.__lab.keys.has("ArrowLeft"), action: Array.from(window.__lab.manualAction()) }));
        check("Pendulum pointer hold survives keyboard release until pointer release", overlapOwners.keyboardKeys.includes("ArrowLeft") && overlapOwners.pointerKeys.some(([, key]) => key === "ArrowLeft") && afterKeyboardFirstRelease.held && afterKeyboardFirstRelease.action[0] === bounds[1] && !afterPointerRelease.held && afterPointerRelease.action[0] === 0, JSON.stringify({ overlapOwners, afterKeyboardFirstRelease, afterPointerRelease }));

        for (const activationKey of ["Enter", "Space"]) {
          await button.focus();
          await page.keyboard.down(activationKey);
          await button.hover();
          await page.mouse.down();
          const activationOwners = await pointerOwners();
          await page.keyboard.up(activationKey);
          const afterActivationRelease = await page.evaluate(() => ({ held: window.__lab.keys.has("ArrowLeft"), action: Array.from(window.__lab.manualAction()) }));
          await page.mouse.up();
          const afterPointerRelease = await page.evaluate(() => ({ held: window.__lab.keys.has("ArrowLeft"), action: Array.from(window.__lab.manualAction()) }));
          const hasActivationOwner = activationOwners.buttonKeys.some(([ownerButton, key, codes]) => ownerButton?.includes("Apply positive pendulum torque") && key === "ArrowLeft" && codes.includes(activationKey));
          check(`Pendulum ${activationKey} hold does not release its overlapping pointer hold`, hasActivationOwner && activationOwners.pointerKeys.some(([, key]) => key === "ArrowLeft") && afterActivationRelease.held && afterActivationRelease.action[0] === bounds[1] && !afterPointerRelease.held && afterPointerRelease.action[0] === 0, JSON.stringify({ activationOwners, afterActivationRelease, afterPointerRelease }));
        }
      }
      for (const [axis, key] of MANUAL_CONTINUOUS_POSITIVE[env].entries()) {
        await page.keyboard.down(key);
        const state = await stepLabOnce(page);
        await page.keyboard.up(key);
        check(`${env} manual ${key} reaches continuous axis ${axis} upper bound`, state.transition[4 + axis] === bounds[2 * axis + 1] && Number.isFinite(state.transition[0]), `${state.transition.slice(4).join(",")} vs ${bounds.join(",")}`);
      }
      await page.click("#lab-pause");
    }
  }
  // Pendulum has no terminal state; its registered 200-step limit must surface as truncation.
  await page.selectOption("#lab-env", "pendulum");
  await setLanes(page, 1);
  await page.click('#lab-policy button[data-value="random"]');
  await page.waitForFunction(() => {
    const transition = Array.from(window.__lab.swarm.lastTransition(0) ?? []);
    return transition[2] === 1;
  }, null, { timeout: 30000 });
  const truncated = await labSnapshot(page);
  check("Pendulum reports time-limit truncation at its registered episode limit", truncated.transition[1] === 0 && truncated.transition[2] === 1 && truncated.transition[3] === 200, truncated.transition.join(","));
  await page.selectOption("#lab-env", "cartpole");
  await page.click('#lab-policy button[data-value="random"]');
  await page.selectOption("#lab-env", "cartpole");
  await setLanes(page, 64);
  await page.click("#lab-randomize");
  // The readout's grid matches the 64 copies once the lab has redrawn them.
  const gridMatches = (lanes) => {
    const m = /(\d+) × (\d+) grid/.exec(document.getElementById("lab-rate").textContent);
    return window.__lab.swarm?.lanes() === lanes && Boolean(m) && Number(m[1]) * Number(m[2]) === lanes;
  };
  await waitState(page, gridMatches, 64, 15000);
  await drawn(page);
  await page.locator(".lab").screenshot({ path: join(evidence, "03-lab-grid.png") });
  // The grid is full: its tiles are exactly the copies, laid out as cols x rows.
  const gridOf = async () => {
    const text = await page.textContent("#lab-rate");
    const m = /(\d+) × (\d+) grid/.exec(text);
    return { text, tiles: m ? Number(m[1]) * Number(m[2]) : 0 };
  };
  const grid64 = await gridOf();
  check("the grid shows every environment in a full grid", grid64.tiles === 64, grid64.text);
  await setLanes(page, 1024);
  await page.click("#lab-view >> text=Overlay");
  await page.selectOption("#lab-env", "acrobot");
  await waitState(page, () => window.__lab.env === "acrobot" && window.__lab.swarm?.lanes() === 1024 &&
    /overlaying/.test(document.getElementById("lab-rate").textContent), null, 30000);
  await until(async () => (await painted(page, "#lab-canvas")) > 10000, 30000);
  const rate = await page.textContent("#lab-rate");
  const overlayPixels = await painted(page, "#lab-canvas");
  check("overlay draws 1,024 environments", /overlaying 1,024 environments/.test(rate) && overlayPixels > 10000, `${rate}; ${overlayPixels} px`);
  await page.locator(".lab").screenshot({ path: join(evidence, "04-lab-ghost.png") });
  await page.click("#lab-view >> text=Long exposure");
  await waitState(page, () => /exposing/.test(document.getElementById("lab-rate").textContent), null, 15000);
  // Trails accumulate frame by frame; wait until they cover the area the check asks for.
  await until(async () => (await painted(page, "#lab-canvas")) > 40000, 30000);
  const exposure = await page.textContent("#lab-rate");
  const exposurePixels = await painted(page, "#lab-canvas");
  check("long exposure accumulates the swarm's trails", /exposing/.test(exposure) && exposurePixels > 40000, `${exposure}; ${exposurePixels} px`);
  await page.locator(".lab").screenshot({ path: join(evidence, "04b-lab-exposure.png") });
  await page.locator("#lab-speed").fill("17");
  await waitState(page, () => {
    const m = /· ([\d.]+)[kMB]? steps\/s/.exec(document.getElementById("lab-rate").textContent);
    return Boolean(m) && Number(m[1]) > 0;
  }, null, 15000);
  const turbo = await page.textContent("#lab-rate");
  const turboRate = /· ([\d.]+)[kMB]? steps\/s/.exec(turbo);
  check("max speed reports a live step rate", Boolean(turboRate) && Number(turboRate[1]) > 0, turbo);
  await page.locator("#lab-speed").fill("1");
  // Acrobot is a Rapier row (1,024-lane cap); the 16,384-copy grid needs a native host row.
  await page.selectOption("#lab-env", "cartpole");
  await waitState(page, () => window.__lab.env === "cartpole", null, 30000);
  await page.click("#lab-view >> text=Grid");
  await setLanes(page, 16384);
  await waitState(page, gridMatches, 16384, BIG_LAB_OPERATIONAL_TIMEOUT_MS);
  await until(async () => (await painted(page, "#lab-canvas")) > 20000, BIG_LAB_OPERATIONAL_TIMEOUT_MS, 500);
  const gridMax = await gridOf();
  const bigPixels = await painted(page, "#lab-canvas");
  // Frame interval with 16,384 copies stepping and drawing (CPU WebAssembly and software canvas
  // here).
  const frameMs = await page.evaluate(
    () =>
      new Promise((done) => {
        const stamps = [];
        const tick = (t) => {
          stamps.push(t);
          if (stamps.length < 31) requestAnimationFrame(tick);
          else done((stamps[30] - stamps[0]) / 30);
        };
        requestAnimationFrame(tick);
      }),
  );
  check("16,384 environments run in a full grid", gridMax.tiles === 16384 && bigPixels > 20000 && frameMs < LAB_MAX_FRAME_MS, `${gridMax.text}; ${bigPixels} px; ${frameMs.toFixed(0)} ms/frame`);
  await page.locator(".lab").screenshot({ path: join(evidence, "04c-lab-16384.png"), timeout: BIG_LAB_OPERATIONAL_TIMEOUT_MS });
  await setLanes(page, 16);
  await page.click("#lab-view >> text=Grid");
  await page.selectOption("#lab-env", "pendulum");
  await page.click("#lab-policy >> text=You");
  const manualBefore = await page.evaluate(() => Array.from(window.__lab.swarm.observation(0)).join());
  await page.keyboard.down("ArrowRight");
  // Keys act on the next frame, and one software-rendered frame after the 16,384-copy grid can
  // outlast a fixed wait; keep the key held until the copies move.
  await page
    .waitForFunction((before) => Array.from(window.__lab.swarm.observation(0)).join() !== before, manualBefore, { timeout: 10000 })
    .catch(() => {});
  const manualHeld = await page.evaluate(() => window.__lab.keys.has("ArrowRight"));
  await page.keyboard.up("ArrowRight");
  const manualAfter = await page.evaluate(() => Array.from(window.__lab.swarm.observation(0)).join());
  check("manual policy steps the environments without errors", manualHeld && manualAfter !== manualBefore && faults(log).length === 0, `held ${manualHeld}; ${faults(log).join(" | ")}`);
  // Keys the environment does not use stay with the page (Pendulum uses only left and right).
  const claimed = await page.evaluate(() =>
    ["ArrowUp", "ArrowRight"].map((key) => {
      const e = new KeyboardEvent("keydown", { key, code: key, bubbles: true, cancelable: true });
      document.body.dispatchEvent(e);
      window.dispatchEvent(new KeyboardEvent("keyup", { key, code: key }));
      return e.defaultPrevented;
    }),
  );
  check("manual control takes only the keys the environment uses", claimed[0] === false && claimed[1] === true, `ArrowUp taken ${claimed[0]}, ArrowRight taken ${claimed[1]}`);
  await page.click("#lab .params summary");
  const slider = page.locator("#lab-params input[type=range]").first();
  await slider.focus();
  const sliderStart = await slider.inputValue();
  await page.keyboard.press("End");
  await waitState(page, () => Object.keys(window.__lab.overrides).length > 0, null, 15000);
  const sliderEnd = await slider.inputValue();
  const written = await page.evaluate(() => Object.keys(window.__lab.overrides));
  // The slider's end is the field's reach, two default spans past its randomization range.
  const atEnd = await page.evaluate((name) => {
    const field = JSON.parse(window.__lab.swarm.schemaJson()).find((f) => f.name === name);
    return { value: window.__lab.swarm.param(name), reach: window.__slider.reach(field), range: [field.range_low, field.range_high], max: document.querySelector("#lab-params input[type=range]").max };
  }, written[0]);
  check(
    "parameter slider writes are accepted up to two spans past the randomization range",
    sliderEnd !== sliderStart && written.length === 1 && atEnd.value === atEnd.reach[1] && atEnd.reach[1] > atEnd.range[1] && atEnd.max === "1000" && faults(log).length === 0,
    `${sliderStart} -> ${sliderEnd}, overrides ${written}, ${JSON.stringify(atEnd)}; ${faults(log).join(" | ")}`,
  );
  // Arrow keys on a focused slider move the slider, not the copies.
  await page.keyboard.down("ArrowLeft");
  const held = await page.evaluate(() => window.__lab.keys.size);
  await page.keyboard.up("ArrowLeft");
  const sliderBack = await slider.inputValue();
  check("arrow keys on a focused slider stay with the slider", held === 0 && Number(sliderBack) < Number(sliderEnd), `${held} keys held; ${sliderEnd} -> ${sliderBack}`);

  // The address bar follows the lab; a fresh page opened on that link restores it.
  await waitState(page, () => {
    const params = new URLSearchParams();
    for (const [key, value] of Object.entries(window.__lab.state())) params.set(key, String(value));
    return location.hash === `#lab?${params}`;
  }, null, 15000);
  const labLink = await page.evaluate(() => location.href);
  check("lab changes are mirrored into a share link", /#lab\?env=pendulum&lanes=16&policy=manual/.test(labLink), labLink);
  // Moving the variation slider redraws the copies at once.
  const lengths = () => page.evaluate(() => new Set(Array.from({ length: 16 }, (_, i) => window.__lab.swarm.laneParam(i, "length"))).size);
  await page.locator("#lab-spread").fill("0");
  const flat = await lengths();
  await page.locator("#lab-spread").fill("60");
  const varied = await lengths();
  check("the variation slider redraws the environments", flat === 1 && varied > 1, `${flat} distinct lengths at 0%, ${varied} at 60%`);
  // Paused, the lab holds still; "Step once" advances every copy by exactly one step and copy 1's
  // last transition says what that step was. Pause and Step once act on the next frame, which
  // software rendering can delay past any fixed wait, so each waits for its effect.
  const frameEffect = (fn, arg) => page.waitForFunction(fn, arg, { timeout: 10000 }).catch(() => {});
  await page.click("#lab-pause");
  await frameEffect(() => / · paused$/.test(document.getElementById("lab-rate").textContent));
  const pausedFrom = await page.evaluate(() => ({ steps: window.__lab.swarm.totalSteps(), t: Array.from(window.__lab.swarm.lastTransition(0)) }));
  // Fixed: a paused lab must NOT step during this interval.
  await page.waitForTimeout(600);
  const pausedTo = await page.evaluate(() => ({ steps: window.__lab.swarm.totalSteps(), rate: document.getElementById("lab-rate").textContent }));
  await page.click("#lab-once");
  await frameEffect((from) => window.__lab.swarm.totalSteps() > from, pausedTo.steps);
  // Fixed: Step once must NOT take a second step during this interval.
  await page.waitForTimeout(200);
  const stepped = await page.evaluate(() => ({
    steps: window.__lab.swarm.totalSteps(),
    lanes: window.__lab.swarm.lanes(),
    t: Array.from(window.__lab.swarm.lastTransition(0)),
    text: document.getElementById("lab-transition").textContent,
  }));
  await page.click("#lab-pause");
  await frameEffect((from) => window.__lab.swarm.totalSteps() > from, stepped.steps);
  const unpaused = await page.evaluate(() => ({ steps: window.__lab.swarm.totalSteps(), once: document.getElementById("lab-once").disabled, rate: document.getElementById("lab-rate").textContent }));
  const nextStep = pausedFrom.t[1] || pausedFrom.t[2] ? 1 : pausedFrom.t[3] + 1;
  check(
    "pause holds the lab and Step once takes exactly one step",
    pausedTo.steps === pausedFrom.steps && /· paused$/.test(pausedTo.rate) && stepped.steps === pausedFrom.steps + stepped.lanes && stepped.t[3] === nextStep &&
      new RegExp(`^step ${nextStep} · action -?[\\d.]+ · reward -?[\\d.]+ · `).test(stepped.text) && unpaused.steps > stepped.steps && unpaused.once && !/paused/.test(unpaused.rate),
    JSON.stringify({ pausedFrom, pausedTo, stepped, unpaused }),
  );

  // ------------------------------------------------------------ lab simulators
  await page.click("#lab-policy >> text=Heuristic");
  // app.js's CUBECL_OFFERED decides whether the page offers the CubeCL simulators. Without them
  // the choice is hidden, no adapter is probed, and a share link naming one opens on Rust and
  // says so.
  const simOffer = await page.evaluate(() => ({
    sims: [...document.querySelectorAll("#lab-sim button")].map((b) => b.dataset.value),
    hidden: document.getElementById("lab-sim").closest(".field").hidden,
    probing: window.__lab.probing,
  }));
  // The public build may hide CubeCL controls while retaining the real WASM resident bridge.
  // The physical failure-ownership probe addresses that bridge directly in either case.
  if (hardwareWebgpu) {
    const residentBrowser = await chromium.launch({ executablePath: browserPath, args: HARDWARE_WEBGPU_ARGS });
    try {
      await runResidentFailureGate({
        browser: residentBrowser,
        baseUrl: origin + BASE,
        check: (name, ok, detail) => check(`resident failure: ${name}`, ok, typeof detail === "string" ? detail : JSON.stringify(detail)),
        unavailable: (name, reason) => unavailable(`resident failure: ${name}`, reason),
        excusedUrl: isRootFavicon,
      });
    } finally {
      await residentBrowser.close();
    }
  }
  if (simOffer.sims.length === 1) {
    check("the lab offers only the Rust simulator and hides the choice", simOffer.sims[0] === "rust" && simOffer.hidden && simOffer.probing === null, JSON.stringify(simOffer));
    const rpage = await browser.newPage({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 1 });
    const rlog = watch(rpage, "lab-cubecl-link");
    await rpage.goto(origin + BASE + "#lab?env=cartpole&lanes=64&policy=heuristic&spread=50&sim=cubecl-cpu", { waitUntil: "load" });
    await rpage.waitForFunction(() => window.__demoReady === true && window.__lab.swarm, null, { timeout: 30000 });
    const linked = await rpage.evaluate(() => ({ sim: window.__lab.sim, resident: window.__lab.resident, env: window.__lab.env, lanes: window.__lab.lanes, id: document.getElementById("lab-id").textContent, status: document.getElementById("lab-status").textContent }));
    check(
      "a share link naming a CubeCL simulator opens the lab on Rust and says so",
      linked.sim === "rust" && !linked.resident && linked.env === "cartpole" && linked.lanes === 64 && linked.id === "CartPole · 64 environments" &&
        /CubeCL CPU: not offered on this page; running Rust instead/.test(linked.status) && faults(rlog).length === 0,
      JSON.stringify(linked),
    );
    await rpage.close();
  } else {
    await checkCubeclSimulators(page, log);
  }

  // ------------------------------------------------------------ robustness map
  await reveal(page, "#map");
  await page.evaluate(() => {
    const status = document.getElementById("map-status");
    window.__statusLog = [status.textContent];
    new MutationObserver(() => window.__statusLog.push(status.textContent)).observe(status, { childList: true, characterData: true, subtree: true });
  });
  for (const env of EXPECTED_ENVS) {
    await page.selectOption("#map-env", env);
    const state = await page.evaluate(() => ({
      env: window.__map.env,
      fields: window.__map.fields.map((field) => field.name),
      axes: [document.getElementById("map-x").value, document.getElementById("map-y").value],
      disabled: [document.getElementById("map-x").disabled, document.getElementById("map-y").disabled,
        document.getElementById("map-x-lo").disabled, document.getElementById("map-x-hi").disabled,
        document.getElementById("map-y-lo").disabled, document.getElementById("map-y-hi").disabled,
        document.getElementById("map-cells").disabled, document.getElementById("map-watch").disabled,
        ...["map-range", "map-policy", "map-view"].flatMap((id) => [...document.querySelectorAll(`#${id} button`)].map((button) => button.disabled))],
      progress: document.getElementById("map-progress").textContent,
      cellsMax: Number(document.getElementById("map-cells").max),
      error: window.__map.error,
    }));
    const unavailableRow = MAP_UNAVAILABLE.has(env);
    const mapControls = state.fields.length < 2 ? state.disabled.every(Boolean) && /unavailable/i.test(state.progress) &&
      /\b(?:two|2)\b/i.test(state.progress) && /\bparameters?\b/i.test(state.progress) && /finite[- ]range/i.test(state.progress) :
      state.disabled.every((disabled) => !disabled) && state.axes[0] && state.axes[1] && state.axes[0] !== state.axes[1] && state.error === null &&
      state.cellsMax <= Math.sqrt(MAX_LANES(env));
    check(
      unavailableRow ? `map explains why ${env} is unavailable` : `map accepts two valid axes for ${env}`,
      state.env === env && (state.fields.length < 2) === unavailableRow && mapControls,
      JSON.stringify(state),
    );
    if (!unavailableRow) {
      await setCells(page, 2);
      await page.waitForFunction((id) => window.__map.env === id && window.__map.done === true, env, { timeout: 60000 });
      const pixels = await painted(page, "#map-canvas");
      check(`the ${env} map scores its smallest grid`, pixels > 500 && /every cell scored/.test(await page.textContent("#map-progress")), `${state.axes.join(" x ")}; ${pixels} px`);
    }
  }
  await page.selectOption("#map-env", "mountaincar");
  await setCells(page, 64);
  await page.evaluate(() => {
    window.__statusLog = [document.getElementById("map-status").textContent];
  });
  // The switch rebuilds the map at once, but the progress line keeps the previous environment's
  // text until the next frame; `done` is reset by the rebuild and set by the frame that writes it.
  await page.waitForFunction(
    () => window.__map.env === "mountaincar" && window.__map.done === true && /every cell scored/.test(document.getElementById("map-progress").textContent),
    null,
    { timeout: 60000 },
  );
  const box = await page.locator("#map-canvas").boundingBox();
  check("mountain car map scores every cell", /episodes each\)/.test(await page.textContent("#map-progress")), await page.textContent("#map-progress"));
  // Screen readers hear the map's phase, not its per-frame progress.
  const statusLog = await page.evaluate(() => window.__statusLog);
  check(
    "the map announces phase changes only",
    statusLog.at(-1) === "Every cell of the map is scored." && statusLog.length <= 16 && statusLog.every((t, i) => i === 0 || t !== statusLog[i - 1]),
    statusLog.join(" / "),
  );
  // The terrain view is the desktop default: it paints, picks the cell under the pointer and orbits on drag.
  const terrainPixels = await painted(page, "#map-canvas");
  await page.mouse.move(box.x + box.width * 0.5, box.y + box.height * 0.5);
  await waitState(page, () => window.__map.hover >= 0 && /over \d+ episodes?$/.test(document.getElementById("map-readout").textContent), null, 10000);
  const terrainPick = await page.evaluate(() => [window.__map.view, window.__map.hover, document.getElementById("map-readout").textContent]);
  check(
    "terrain view paints and picks the hovered cell",
    terrainPick[0] === "terrain" && terrainPixels > 50000 && terrainPick[1] >= 0 && /over \d+ episodes?$/.test(terrainPick[2]),
    `${terrainPixels} px, cell ${terrainPick[1]}: ${terrainPick[2]}`,
  );
  await page.locator(".map").screenshot({ path: join(evidence, "05-map-terrain.png") });
  const yaw0 = await page.evaluate(() => window.__map.yaw);
  await page.mouse.down();
  await page.mouse.move(box.x + box.width * 0.5 + 160, box.y + box.height * 0.5 + 40, { steps: 8 });
  await page.mouse.up();
  const orbit = await page.evaluate(() => [window.__map.yaw, window.__map.pinned]);
  check("dragging orbits the terrain without pinning a cell", Math.abs(orbit[0] - yaw0) > 1 && orbit[1] === -1, `yaw ${yaw0.toFixed(2)} -> ${orbit[0].toFixed(2)}, pinned ${orbit[1]}`);
  // On touch screens a pinch tilts and two fingers orbit; lifting them pins nothing.
  const pinch = await page.evaluate(() => {
    const canvas = document.getElementById("map-canvas");
    const r = canvas.getBoundingClientRect();
    const [x, y] = [r.left + r.width / 2, r.top + r.height / 2];
    const send = (type, pointerId, clientX) =>
      canvas.dispatchEvent(new PointerEvent(type, { pointerId, pointerType: "touch", isPrimary: pointerId === 11, clientX, clientY: y, button: 0, bubbles: true }));
    const before = [window.__map.yaw, window.__map.pitch];
    send("pointerdown", 11, x - 20);
    send("pointerdown", 12, x + 20);
    send("pointermove", 12, x + 100);
    const after = [window.__map.yaw, window.__map.pitch];
    send("pointerup", 12, x + 100);
    send("pointerup", 11, x - 20);
    return { before, after, pinned: window.__map.pinned };
  });
  check(
    "a two-finger pinch tilts and orbits the terrain without pinning a cell",
    pinch.after[1] - pinch.before[1] > 0.3 && Math.abs(pinch.after[0] - pinch.before[0]) > 0.2 && pinch.pinned === -1,
    JSON.stringify(pinch),
  );
  await page.click("#map-view >> text=Flat");
  await page.mouse.move(box.x + box.width * 0.8, box.y + box.height * 0.3);
  await waitState(page, () => window.__map.view === "flat" && window.__map.hover >= 0 &&
    /mean return -?[\d.]+ over \d+ episodes?$/.test(document.getElementById("map-readout").textContent), null, 10000);
  const readout = await page.textContent("#map-readout");
  check("hovering a cell reports its parameters and return", /power = .* gravity = .* mean return -?[\d.]+ over \d+ episodes?$/.test(readout), readout);
  // The legend spans the scored cells' actual worst and best mean returns.
  const legend = await page.evaluate(() => {
    const means = window.__map.swarm.laneMeanReturns().filter((v) => Number.isFinite(v));
    const fmt = (v) => (Math.abs(v) >= 100 ? v.toFixed(0) : v.toFixed(1));
    return {
      shown: [document.getElementById("map-lo").textContent, document.getElementById("map-hi").textContent],
      data: [fmt(Math.min(...means)), fmt(Math.max(...means))],
    };
  });
  check(
    "the map's colour scale follows the data",
    legend.shown.join() === legend.data.join() && Number(legend.shown[0]) < Number(legend.shown[1]),
    `legend ${legend.shown.join(" .. ")}, cells ${legend.data.join(" .. ")}`,
  );
  const mapPixels = await painted(page, "#map-canvas");
  const insetPixels = await painted(page, "#map-inset");
  check("map and inset paint", mapPixels > 50000 && insetPixels > 500, `${mapPixels} / ${insetPixels} px`);
  await page.locator(".map").screenshot({ path: join(evidence, "05-map.png") });
  await page.selectOption("#map-y", "goal_position");
  await page.waitForFunction(() => /y=goal_position/.test(location.hash), null, { timeout: 5000 }).catch(() => {});
  const mapLink = await page.evaluate(() => location.href);
  check("map changes are mirrored into a share link", /#map\?env=mountaincar&x=power&y=goal_position&range=default&policy=heuristic&view=flat&cells=64$/.test(mapLink), mapLink);
  // "Watch in the lab" puts every lab copy on the shown cell's physics.
  const shown = await page.evaluate(() => (window.__map.pinned = 3 * window.__map.cells + 27));
  // Pinning is a plain assignment; one drawn frame lets the map show the pinned cell.
  await drawn(page);
  const cell = await page.evaluate((lane) => ({ power: window.__map.swarm.laneParam(lane, "power"), goal: window.__map.swarm.laneParam(lane, "goal_position") }), shown);
  await page.click("#map-watch");
  await waitState(page, () => window.__lab.env === "mountaincar" && window.__lab.swarm != null && window.__lab.appliedSpread === 0 &&
    /^#lab\?/.test(location.hash), null, 15000);
  const watched = await page.evaluate(() => {
    const s = window.__lab.swarm;
    const lanes = s.lanes();
    const same = (name) => new Set(Array.from({ length: lanes }, (_, i) => s.laneParam(i, name))).size === 1;
    return {
      env: window.__lab.env,
      policy: window.__lab.policy,
      spread: window.__lab.appliedSpread,
      overrides: window.__lab.overrides,
      uniform: same("power") && same("goal_position") && same("gravity"),
      error: window.__lab.error,
      notice: window.__lab.notice,
      link: location.hash,
    };
  });
  check(
    "Watch in the lab puts every environment on the shown cell's physics",
    watched.env === "mountaincar" && watched.policy === "heuristic" && watched.spread === 0 && watched.overrides.power === cell.power && watched.overrides.goal_position === cell.goal &&
      watched.uniform && watched.error === null && watched.notice === null && /^#lab\?env=mountaincar&/.test(watched.link),
    JSON.stringify({ cell, watched }),
  );
  await page.waitForFunction(() => window.__map.swarm?.heuristicValues().length > 0, null, { timeout: 10000 });
  const mapPolicyBefore = await page.evaluate(() => ({
    info: JSON.parse(window.__map.swarm.heuristicInfo()),
    values: Array.from(window.__map.swarm.heuristicValues()),
  }));
  const mapPolicyValue = Math.fround(mapPolicyBefore.values[0] < Math.fround(mapPolicyBefore.info.parameters[0].max) ? mapPolicyBefore.info.parameters[0].max : mapPolicyBefore.info.parameters[0].min);
  const mapDetailsOpened = await openPolicyDetails(page, "map");
  const mapPolicyInput = page.locator(`#map-policy-editor [data-policy-parameter="${mapPolicyBefore.info.parameters[0].name}"] .policy-editor__number`);
  await mapPolicyInput.evaluate(installMapPolicyChangeObserver);
  let mapPolicyChanged;
  try {
    await mapPolicyInput.fill(String(mapPolicyValue));
    await page.waitForFunction((value) => window.__map.swarm.heuristicValues()[0] === value, mapPolicyValue, { timeout: 5000 });
    mapPolicyChanged = await page.evaluate(() => {
      const observer = window.__mapResetObserver;
      const { swarm: _inputSwarm, ...beforeInput } = observer?.beforeInput ?? {};
      return {
        inputEvents: observer?.inputEvents,
        beforeInput,
        calls: observer?.calls.map(({ swarm: _swarm, ...call }) => call),
      };
    });
  } finally {
    await page.evaluate(restoreMapPolicyChangeObserver);
  }
  await page.selectOption("#map-env", "cartpole");
  await page.selectOption("#map-env", "mountaincar");
  try {
    await page.waitForFunction((value) => window.__map.env === "mountaincar" && window.__map.swarm.heuristicValues()[0] === value, mapPolicyValue, { timeout: 10000 });
  } catch (error) {
    const mapPolicyDiagnostic = await page.evaluate((expected) => ({
      expected,
      env: window.__map.env,
      value: window.__map.swarm?.heuristicValues()[0],
      cacheValue: window.__map.policyEditor.cache.get("mountaincar")?.heuristic?.[0],
      metadataEnv: window.__map.policyEditor.meta?.heuristic?.env,
      mapError: window.__map.error,
      notice: document.getElementById("map-policy-notice").textContent,
    }), mapPolicyValue).catch((diagnosticError) => ({ captureError: String(diagnosticError) }));
    throw new Error(`${error?.stack ?? error}\nMap policy switchback diagnostics: ${JSON.stringify({ ...mapPolicyDiagnostic, faults: faults(log) })}`, { cause: error });
  }
  const mapPolicyState = await page.evaluate(() => ({
    custom: window.__map.state().pc,
    value: window.__map.swarm.heuristicValues()[0],
    steps: window.__map.swarm.totalSteps(),
  }));
  await page.evaluate(() => { window.__map.pinned = 3 * window.__map.cells + 27; });
  await page.click("#map-watch");
  await page.waitForFunction((state) => window.__lab.env === "mountaincar" && window.__lab.state().pc === state, mapPolicyState.custom, { timeout: 10000 });
  await page.locator("#map-policy-editor .policy-editor__restore").click();
  await page.waitForFunction((defaults) => window.__map.swarm.heuristicValues().every((value, i) => value === defaults[i]), mapPolicyBefore.values, { timeout: 5000 });
  const mapPolicyInputBefore = mapPolicyChanged.beforeInput;
  const mapPolicyCallback = mapPolicyChanged.calls[0];
  const mapPolicyChangeValid = mapPolicyChanged.inputEvents === 1 && mapPolicyChanged.calls.length === 1 && mapPolicyInputBefore && !mapPolicyInputBefore.captureError && mapPolicyInputBefore.sameSwarm && mapPolicyInputBefore.sameEditorRoot &&
    mapPolicyInputBefore.returns.some(Number.isFinite) && mapPolicyInputBefore.fieldValue === String(mapPolicyValue) &&
    mapPolicyCallback.sameSwarm && mapPolicyCallback.sameEditorRoot && mapPolicyCallback.steps === mapPolicyInputBefore.steps && mapPolicyCallback.fieldValue === String(mapPolicyValue) && mapPolicyCallback.heuristic[0] === mapPolicyValue &&
    mapPolicyCallback.episodes.every((count) => count === 0) && mapPolicyCallback.returns.every((value) => !Number.isFinite(value)) &&
    JSON.stringify(mapPolicyCallback.observation) === JSON.stringify(mapPolicyInputBefore.observation) && mapPolicyCallback.state?.startsWith("pc1.");
  check("Robustness edits clear completed scores without rebuilding or resetting physics, then persist across environments and Lab watch", mapDetailsOpened && mapPolicyChangeValid && mapPolicyState.value === mapPolicyValue && Boolean(mapPolicyState.custom?.startsWith("pc1.")) && await page.evaluate((defaults) => window.__map.swarm.heuristicValues().every((value, i) => value === defaults[i]), mapPolicyBefore.values) && (await page.evaluate(() => window.__lab.state().pc)) === mapPolicyState.custom, JSON.stringify({ changed: mapPolicyChanged, state: mapPolicyState, detailsOpened: mapDetailsOpened }));
  await page.click('#map-policy button[data-value="rl"]');
  await page.waitForFunction(() => window.__map.policy === "rl" && window.__map.swarm?.editableWeights().length > 0, null, { timeout: 10000 });
  const mapNetworkBefore = await page.evaluate(() => ({
    values: Array.from(window.__map.swarm.editableWeights()),
    info: JSON.parse(window.__map.swarm.editablePolicyInfo()),
  }));
  const mapNetworkInput = page.locator("#map-policy-editor .policy-editor__number").first();
  const mapNetworkOriginal = Number(await mapNetworkInput.inputValue());
  const mapNetworkValue = Math.fround(mapNetworkOriginal < 98 ? mapNetworkOriginal + 1.25 : mapNetworkOriginal - 1.25);
  await mapNetworkInput.fill(String(mapNetworkValue));
  await page.waitForFunction((value) => window.__map.swarm.editableWeights()[0] === value, mapNetworkValue, { timeout: 5000 });
  const mapNetworkExpected = await page.evaluate(() => Array.from(window.__map.swarm.editableWeights()));
  const mapNetworkCustom = await page.evaluate(() => window.__map.state().pc);
  await page.evaluate(() => { window.__map.pinned = 3 * window.__map.cells + 27; });
  await page.click("#map-watch");
  await page.waitForFunction((payload) => window.__lab.env === "mountaincar" && window.__lab.state().pc === payload.state && window.__lab.policy === "rl" &&
    window.__lab.swarm.editableWeights().length === payload.expected.length && window.__lab.swarm.editableWeights().every((value, i) => value === payload.expected[i]),
  { state: mapNetworkCustom, expected: mapNetworkExpected }, { timeout: 10000 });
  const mapNetworkTransfer = await page.evaluate(() => ({
    state: window.__lab.state().pc,
    policy: window.__lab.policy,
    weights: Array.from(window.__lab.swarm.editableWeights()),
  }));
  check("map edited network transfers through Watch into Lab state and the actual WASM vector", mapNetworkCustom?.startsWith("pc1.") && mapNetworkTransfer.policy === "rl" &&
    JSON.stringify(mapNetworkTransfer.weights) === JSON.stringify(mapNetworkExpected) && mapNetworkTransfer.weights.some((value, index) => value !== mapNetworkBefore.values[index]),
  JSON.stringify({ model: mapNetworkBefore.info.model, count: mapNetworkExpected.length, state: mapNetworkCustom?.slice(0, 12), transferred: mapNetworkTransfer.weights.length }));
  await page.locator("#map-policy-editor .policy-editor__restore").click();
  await page.waitForFunction((defaults) => window.__map.swarm.editableWeights().every((value, i) => value === defaults[i]), mapNetworkBefore.values, { timeout: 5000 });
  await page.click('#map-policy button[data-value="heuristic"]');
  // One slider sets the cells along both axes, from 2 to 128 for ordinary environments; the map rebuilds when it is released.
  await reveal(page, "#map");
  const cellsSlider = await page.evaluate(() => {
    const input = document.getElementById("map-cells");
    return [input.type, input.min, input.max, input.value, document.getElementById("map-cells-out").textContent];
  });
  check("ordinary map resolution is one 2 to 128 slider, 64 by default", cellsSlider.join() === "range,2,128,64,64 × 64" && (await page.locator("#map-cols, #map-rows").count()) === 0, cellsSlider.join());
  // Lowered from the keyboard while the pointer rests on the terrain, the map must not pick a
  // cell of the old, finer grid. The map only ticks on screen, and a hover needs a drawn terrain
  // frame to pick from, so wait for both rather than for a fixed time.
  await page.click("#map-view >> text=3D terrain");
  await reveal(page, "#map-canvas");
  await page.waitForFunction(() => window.__map.faces.length > 0, null, { timeout: 10000 }).catch(() => {});
  const restBox = await page.locator("#map-canvas").boundingBox();
  await page.mouse.move(restBox.x + restBox.width * 0.6, restBox.y + restBox.height * 0.5);
  await page.waitForFunction(() => window.__map.hover >= 4, null, { timeout: 5000 }).catch(() => {});
  const restHover = await page.evaluate(() => window.__map.hover);
  await page.focus("#map-cells");
  await page.keyboard.press("Home");
  // The coarse grid is in place and the map has ticked on it under the resting pointer.
  await waitState(page, () => window.__map.cells === 2 && window.__map.swarm?.lanes() === 4 && (window.__map.hover < 4 || window.__map.error !== null), null, 10000);
  await drawn(page);
  const coarse = await page.evaluate(() => ({
    cells: window.__map.cells,
    hover: window.__map.hover,
    error: window.__map.error,
    fault: document.getElementById("demo-fault").textContent,
  }));
  check(
    "lowering the resolution under a resting pointer keeps the map running",
    restHover >= 4 && coarse.cells === 2 && coarse.hover < 4 && coarse.error === null && coarse.fault === "",
    JSON.stringify({ restHover, ...coarse }),
  );
  await page.mouse.move(0, 0);
  await setCells(page, 2);
  await waitState(page, () => window.__map.cells === 2 && window.__map.swarm?.lanes() === 4 &&
    document.getElementById("map-cells-out").textContent === "2 × 2", null, 10000);
  const tiny = await page.evaluate(() => {
    const m = window.__map;
    const s = m.swarm;
    return {
      lanes: s.lanes(),
      cells: m.cells,
      out: document.getElementById("map-cells-out").textContent,
      rowStep: s.laneParam(1, m.x) > s.laneParam(0, m.x) && s.laneParam(2, m.x) === s.laneParam(0, m.x),
      colStep: s.laneParam(2, m.y) > s.laneParam(0, m.y) && s.laneParam(1, m.y) === s.laneParam(0, m.y),
    };
  });
  await page.waitForFunction(() => /cells=2$/.test(location.hash), null, { timeout: 5000 }).catch(() => {});
  const tinyLink = await page.evaluate(() => location.hash);
  check(
    "a 2 × 2 map sweeps both axes",
    tiny.lanes === 4 && tiny.cells === 2 && tiny.out === "2 × 2" && tiny.rowStep && tiny.colStep && /cells=2$/.test(tinyLink),
    JSON.stringify({ ...tiny, tinyLink }),
  );
  // The largest ordinary map, 16,384 cells, still draws as 3D terrain here (CPU WebAssembly and software
  // canvas).
  await setCells(page, 128);
  await page.click("#map-view >> text=3D terrain");
  // The 128 × 128 terrain has been built and drawn before its frame interval is measured.
  await waitState(page, () => window.__map.cells === 128 && window.__map.swarm?.lanes() === 16384 && window.__map.view === "terrain" &&
    window.__map.faces.length >= 16384, null, BIG_LAB_OPERATIONAL_TIMEOUT_MS);
  await drawn(page);
  const terrainMs = await page.evaluate(
    () =>
      new Promise((done) => {
        const stamps = [];
        const tick = (t) => {
          stamps.push(t);
          if (stamps.length < 21) requestAnimationFrame(tick);
          else done((stamps[20] - stamps[0]) / 20);
        };
        requestAnimationFrame(tick);
      }),
  );
  const bigMap = await page.evaluate(() => ({ lanes: window.__map.swarm.lanes(), faces: window.__map.faces.length, error: window.__map.error }));
  await page.locator(".map").screenshot({ path: join(evidence, "05b-map-128x128.png") });
  check("a 128 × 128 terrain map runs", bigMap.lanes === 16384 && bigMap.faces >= 16384 && bigMap.error === null && terrainMs < LAB_MAX_FRAME_MS, `${JSON.stringify(bigMap)}; ${terrainMs.toFixed(0)} ms/frame`);
  await page.click("#map-view >> text=Flat");
  await setCells(page, 32);
  // Each axis's range is two sliders, from and to, over two default spans past either end.
  const spans = await page.evaluate(() =>
    ["x-lo", "x-hi", "y-lo", "y-hi"].map((id) => {
      const input = document.getElementById(`map-${id}`);
      return `${input.type}:${input.min}:${input.max}`;
    }),
  );
  const defaultSpan = await page.evaluate(() => ({
    out: document.getElementById("map-x-out").textContent,
    reach: window.__slider.reach(window.__map.xf),
    xb: [...window.__map.xb],
    pos: [document.getElementById("map-x-lo").value, document.getElementById("map-x-hi").value],
    choices: [...document.querySelectorAll("#map-range button")].map((b) => b.textContent),
  }));
  // MountainCar's power is log-scale, so two spans past either end is a factor of (high / low)^2.
  const [lo, hi] = defaultSpan.xb;
  check(
    "the map's ranges are sliders reaching two spans past the default, with no Wide range",
    spans.every((t) => t === "range:0:1000") && defaultSpan.choices.join() === "Default,Custom" && Math.abs(defaultSpan.reach[0] / (lo / (hi / lo) ** 2) - 1) < 1e-12 &&
      Math.abs(defaultSpan.reach[1] / (hi * (hi / lo) ** 2) - 1) < 1e-12 && defaultSpan.pos.join() === "400,600" && defaultSpan.out === defaultSpan.xb.map((v) => String(Number(v.toPrecision(4)))).join(" to "),
    JSON.stringify({ spans, defaultSpan }),
  );
  // Moving one end makes the range custom: the sweep spans the slider's value and the end not
  // moved, the other axis keeps its ends, and the link carries all four.
  const before = await page.evaluate(() => ({ xb: [...window.__map.xb], yb: [...window.__map.yb] }));
  await setSlider(page, "map-x-lo", 375);
  await waitState(page, (lo) => window.__map.range === "custom" && window.__map.xb[0] !== lo && window.__map.swarm != null, before.xb[0], 10000);
  const custom = await page.evaluate(() => {
    const m = window.__map;
    const s = m.swarm;
    const xs = Array.from({ length: m.cells }, (_, i) => s.laneParam(i, m.x));
    return {
      range: m.range,
      checked: document.querySelector("#map-range [aria-checked=true]").textContent,
      want: window.__slider.fromPos(m.xf, 375),
      xb: m.xb,
      yb: m.yb,
      lo: document.getElementById("map-x-lo").value,
      out: document.getElementById("map-x-out").textContent,
      inside: xs.every((v) => v > m.xb[0] && v < m.xb[1]) && xs.every((v, i) => i === 0 || v > xs[i - 1]),
      error: m.error,
      note: m.note,
    };
  });
  await page.waitForFunction(() => /range=custom&.*xlo=.*&xhi=.*&ylo=.*&yhi=/.test(location.hash), null, { timeout: 5000 }).catch(() => {});
  const customLink = await page.evaluate(() => location.hash);
  check(
    "moving a range slider makes a custom range",
    custom.range === "custom" && custom.checked === "Custom" && custom.xb.join() === [custom.want, before.xb[1]].join() && custom.yb.join() === before.yb.join() && custom.lo === "375" &&
      custom.out.startsWith(`${custom.want} to `) && custom.inside && custom.error === null && custom.note === null && new URLSearchParams(customLink.split("?")[1]).get("xlo") === String(custom.want),
    JSON.stringify({ before, custom, customLink }),
  );
  // The ends cannot cross: dragging "from" past "to" stops it one position short.
  const hiPos = Number(await page.inputValue("#map-x-hi"));
  await setSlider(page, "map-x-lo", 1000);
  await waitState(page, () => Number(document.getElementById("map-x-lo").value) < Number(document.getElementById("map-x-hi").value) &&
    window.__map.xb[0] < window.__map.xb[1], null, 10000);
  const crossed = await page.evaluate(() => ({ range: window.__map.range, error: window.__map.error, note: window.__map.note, xb: window.__map.xb, lo: document.getElementById("map-x-lo").value }));
  check(
    "a range's ends cannot cross",
    crossed.range === "custom" && crossed.error === null && crossed.note === null && crossed.lo === String(hiPos - 1) && crossed.xb[0] < crossed.xb[1],
    JSON.stringify({ hiPos, crossed }),
  );
  // "Custom" alone keeps the ends on screen and the scores already gathered.
  await page.click("#map-range >> text=Default");
  await waitState(page, () => window.__map.range === "default" && window.__map.swarm != null, null, 10000);
  const kept = await page.evaluate(() => [window.__map.range, window.__map.swarm.episodes(), [...window.__map.xb]]);
  await page.click("#map-range >> text=Custom");
  await waitState(page, () => window.__map.range === "custom", null, 10000);
  const pinned = await page.evaluate(() => [window.__map.range, window.__map.swarm.episodes(), window.__map.limits[window.__map.x]]);
  check(
    "Default restores the default span and Custom alone keeps it",
    kept[0] === "default" && kept[2].join() === before.xb.join() && pinned[0] === "custom" && pinned[1] >= kept[1] && pinned[2].join() === kept[2].join(),
    JSON.stringify({ kept, pinned }),
  );
  // Flappy's gap must stay inside the frame, so a custom gap range reaching the slider's top can be
  // refused as a whole; the map falls back to the default range and says why instead of stopping.
  await page.selectOption("#map-env", "flappy");
  await page.selectOption("#map-x", "gap_draw_low");
  await page.selectOption("#map-y", "gap_draw_span");
  await waitState(page, () => window.__map.env === "flappy" && window.__map.x === "gap_draw_low" && window.__map.y === "gap_draw_span" &&
    window.__map.swarm != null, null, 10000);
  await setSlider(page, "map-x-hi", 1000);
  await setSlider(page, "map-y-hi", 1000);
  // The progress line and status are written by the map's tick, which runs only on screen.
  await reveal(page, "#map-canvas");
  await page.waitForFunction(() => /^Custom range refused/.test(document.getElementById("map-status").textContent), null, { timeout: 5000 }).catch(() => {});
  const fallback = await page.evaluate(() => ({
    range: window.__map.range,
    note: window.__map.note,
    error: window.__map.error,
    fault: document.getElementById("demo-fault").textContent,
    progress: document.getElementById("map-progress").textContent,
    status: document.getElementById("map-status").textContent,
  }));
  check(
    "a refused custom range falls back to the default range and says why",
    fallback.range === "default" && fallback.error === null && /^Custom range refused \(.+\); showing the default range · /.test(fallback.progress) && /^Custom range refused/.test(fallback.status),
    JSON.stringify(fallback),
  );

  // The trainer stage never starts by itself, even fully on screen at desktop widths; Start runs
  // the first preset, and the page's own simulations pause only while it is visible.
  await reveal(page, "#oniro-frame");
  // Fixed: the trainer must NOT start by itself while on screen during this interval.
  await page.waitForTimeout(1500);
  const idle = await page.evaluate(() => ({
    running: window.__oniro.running(),
    src: window.__oniro.src(),
    poster: !document.getElementById("oniro-poster").hidden,
    paused: document.body.classList.contains("paused"),
  }));
  check("the trainer waits for the Start button on screen", !idle.running && idle.src === null && idle.poster && !idle.paused, JSON.stringify(idle));
  await page.click("#oniro-start");
  await page.waitForFunction(() => window.__oniro.running(), null, { timeout: 10000 }).catch(() => {});
  const trainState = await page.evaluate(() => ({ src: window.__oniro.src(), paused: document.body.classList.contains("paused") }));
  check(
    "Start runs PPO on CartPole and pauses the page",
    /oniro\/\?algo=ppo&env=cartpole&seed=1&iters=400&envs=16&lanes=16&go=1$/.test(trainState.src ?? "") && trainState.paused,
    JSON.stringify(trainState),
  );
  await page.waitForFunction(() => document.getElementById("oniro-iframe").contentDocument?.readyState === "complete", null, { timeout: 30000 });
  // The same-origin trainer shares this page's main thread, so wait for its run to finish before
  // driving the page again (slow CI runners are still training after 20 s).
  const trainStart = Date.now();
  const complete = () => log.find((l) => /run complete: iterations=400/.test(l));
  await until(() => Boolean(complete()), 180000, 1000);
  // The capture shows a frame the trainer drew after its run finished.
  await waitState(page, (from) => window.__oniro.frames().forwarded > from, (await page.evaluate(() => window.__oniro.frames().forwarded)), 15000);
  await page.screenshot({ path: join(evidence, "06-train.png") });
  const started = log.find((l) => /run started: algo=ppo env=cartpole seed=1 iterations=400 envs=16/.test(l));
  check("the embedded trainer accepted the PPO preset", Boolean(started), started ?? log.filter((l) => /oniro/i.test(l)).slice(-3).join(" | "));
  check("the embedded PPO run completes its 400 updates", Boolean(complete()), `${((Date.now() - trainStart) / 1000).toFixed(0)} s`);
  // Off screen the trainer's frames are held: a finished run that kept drawing on this page's main
  // thread starved it past screenshot timeouts under CI's software rendering (runs 36770353623,
  // 36799088766, 36891500689, 36900514596).
  const drawing = await page.evaluate(() => window.__oniro.frames());
  // Too little page follows the trainer stage to scroll it off the top of a 900 px viewport, so
  // the stage leaves through the bottom: its top goes just below the viewport.
  await page.evaluate(() => {
    const top = document.getElementById("oniro-frame").getBoundingClientRect().top;
    window.scrollTo({ top: window.scrollY + top - window.innerHeight - 20, behavior: "instant" });
  });
  // The frame in flight when the stage leaves the screen can take a software-rendered frame time
  // to finish and request the next one, which is the one that gets parked; wait for it.
  await page.waitForFunction(() => window.__oniro.frames().parked === 1, null, { timeout: 5000 }).catch(() => {});
  const heldFrom = await page.evaluate(() => ({ ...window.__oniro.frames(), below: Math.round(document.getElementById("oniro-frame").getBoundingClientRect().top - window.innerHeight) }));
  // Fixed: an off-screen trainer must NOT forward a frame during this interval.
  await page.waitForTimeout(1500);
  const heldTo = await page.evaluate(() => window.__oniro.frames());
  const resumed = await page.evaluate(() => !document.body.classList.contains("paused"));
  check("the page resumes once the trainer scrolls out of view", resumed);
  check(
    "the trainer stops drawing while it is off screen",
    drawing.forwarded > 100 && heldFrom.below > 0 && heldFrom.parked === 1 && heldTo.parked === 1 && heldTo.forwarded === heldFrom.forwarded,
    JSON.stringify({ drawing, heldFrom, heldTo }),
  );
  // CI's software rendering draws a trainer frame in anywhere from 30 to 250 ms, so poll. The run
  // has finished by now, and a finished trainer on a loaded runner has drawn only one frame every
  // 1.5 to 2.5 s, so the poll allows 30 s.
  await reveal(page, "#oniro-frame");
  await page
    .waitForFunction((from) => window.__oniro.frames().forwarded > from + 5, heldTo.forwarded, { timeout: 30000 })
    .catch(() => {});
  const woken = await page.evaluate(() => window.__oniro.frames());
  check("the trainer draws again once it is back on screen", woken.parked === 0 && woken.forwarded > heldTo.forwarded + 5, JSON.stringify(woken));
  await reveal(page, "#code");
  await drawn(page);
  await page.screenshot({ path: join(evidence, "07-code.png") });
  // The code tabs and each radio group are one Tab stop whose choice the arrow keys move.
  const keyed = async (selector, key) => {
    await page.focus(selector);
    await page.keyboard.press(key);
  };
  await keyed('[data-tab="rust"]', "ArrowRight");
  const tabKeys = await page.evaluate(() => ({
    selected: document.querySelector('[role="tab"][aria-selected="true"]').dataset.tab,
    focused: document.activeElement.dataset.tab,
    stops: [...document.querySelectorAll('[role="tab"]')].map((t) => t.tabIndex).join(),
    shown: [...document.querySelectorAll("[data-panel]")].filter((p) => !p.hidden).map((p) => p.dataset.panel).join(),
  }));
  await keyed('[data-tab="python"]', "ArrowLeft");
  const tabNames = await page.$$eval('[role="tab"]', (tabs) => tabs.map((t) => t.dataset.tab).join());
  check("the code section shows Rust and Python only", tabNames === "rust,python", tabNames);
  check(
    "the arrow keys move between the code tabs",
    tabKeys.selected === "python" && tabKeys.focused === "python" && tabKeys.stops === "-1,0" && tabKeys.shown === "python",
    JSON.stringify(tabKeys),
  );
  const viewBefore = await page.evaluate(() => window.__map.view);
  await keyed('#map-view [aria-checked="true"]', "ArrowRight");
  const radioKeys = await page.evaluate(() => ({
    view: window.__map.view,
    focused: document.activeElement.dataset.value,
    stops: [...document.querySelectorAll("#map-view [role=radio]")].map((b) => `${b.dataset.value}:${b.tabIndex}:${b.getAttribute("aria-checked")}`).join(),
  }));
  await keyed('#map-view [aria-checked="true"]', "ArrowLeft");
  const viewAfter = await page.evaluate(() => window.__map.view);
  const other = viewBefore === "terrain" ? "flat" : "terrain";
  check(
    "the arrow keys move a radio group's choice and its one Tab stop",
    radioKeys.view === other && radioKeys.focused === other && radioKeys.stops === `terrain:${other === "terrain" ? 0 : -1}:${other === "terrain"},flat:${other === "flat" ? 0 : -1}:${other === "flat"}` && viewAfter === viewBefore,
    JSON.stringify({ viewBefore, radioKeys, viewAfter }),
  );
  const landingFaults = faults(log);
  check("landing page has no console errors or failed requests", landingFaults.length === 0, landingFaults.join(" | "));
  const banner = await page.evaluate(() => ({ hidden: document.getElementById("demo-fault").hidden, text: document.getElementById("demo-fault").textContent }));
  check("no page section stopped", banner.hidden && banner.text === "", banner.text);
  // The page offers no WebGPU playground. With only the Rust simulator offered it also never
  // mentions WebGPU or asks for an adapter.
  const noGpu = await page.evaluate(() => ({
    elements: document.querySelectorAll("#gpu-launch, #gpu-state, [href*='oniro-gpu']").length,
    text: /WebGPU/.test(document.body.innerText),
    requests: window.__adapterRequests,
    rustOnly: document.querySelectorAll("#lab-sim button").length === 1,
  }));
  check(
    "the page offers no WebGPU playground and names no WebGPU",
    noGpu.elements === 0 && (!noGpu.rustOnly || (!noGpu.text && noGpu.requests === 0)),
    JSON.stringify(noGpu),
  );
  const gpuBundle = await page.request.get(origin + BASE + "oniro-gpu/");
  check("the site ships no Oniro WebGPU bundle", gpuBundle.status() === 404, String(gpuBundle.status()));
  check("every heading fits on one line at 1440 px", ...(await oneLineHeadings(page)));
  const axes = await page.evaluate(() =>
    ["x", "y"].map((a) => {
      const field = document.getElementById(`map-${a}`).closest(".field");
      return ["lo", "hi", "out"].every((end) => field.contains(document.getElementById(`map-${a}-${end}`)));
    }),
  );
  check("each map axis shows its range under its parameter", axes.every(Boolean), JSON.stringify(axes));
  const picks = await page.evaluate(() => ({
    cards: [...document.querySelectorAll("#train-preset [role=radio]")].map((b) => [b.firstChild.textContent, b.querySelector("small")?.textContent ?? ""]),
    presets: window.__oniro.presets.length,
    checked: document.querySelector("#train-preset [aria-checked=true]")?.firstChild.textContent,
  }));
  check(
    "each training experiment is a card with its task described",
    picks.cards.length === picks.presets && picks.cards.every(([label, note]) => / · /.test(label) && note.length > 20) && picks.checked === "PPO · CartPole",
    JSON.stringify(picks),
  );
  const leftovers = await page.evaluate(() => ({
    stack: document.querySelectorAll(".stack, .layer").length,
    hints: [...document.querySelectorAll("#lab-policy-hint, #lab-view-hint")].map((e) => e.textContent.trim().length),
  }));
  check("the architecture list is gone and the lab explains its controls", leftovers.stack === 0 && leftovers.hints.every((n) => n > 10), JSON.stringify(leftovers));
  const links = await page.$$eval("a[href]", (as) => as.map((a) => a.href));
  const leaks = [];
  let scanned = 0;
  for await (const path of files(siteDir)) {
    scanned++;
    const match = unlistedSource((await readFile(path)).toString("latin1"));
    if (match) leaks.push(`${relative(siteDir, path)}: ${match}`);
  }
  for (const href of links) if (unlistedSource(href)) leaks.push(`link ${href}`);
  check("no published file or link names an unlisted GitHub repository", scanned > 10 && links.length > 0 && leaks.length === 0, leaks.join(" | ") || `${scanned} files, ${links.length} links`);
  const meta = await page.evaluate(() =>
    Object.fromEntries(
      ["og:image", "og:url", "twitter:card"].map((k) => [k, document.querySelector(`meta[property="${k}"],meta[name="${k}"]`)?.content]),
    ),
  );
  const cardResponse = await page.request.get(origin + BASE + "social-card.png");
  const cardBytes = await cardResponse.body();
  const isPng = cardBytes.length > 24 && cardBytes.subarray(0, 8).equals(Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]));
  const cardSize = isPng ? [cardBytes.readUInt32BE(16), cardBytes.readUInt32BE(20)] : [0, 0];
  check(
    "social preview metadata points at a 1200x630 card",
    meta["og:image"] === "https://andrejorsula.github.io/gymnasium_rs/social-card.png" && meta["twitter:card"] === "summary_large_image" &&
      cardResponse.ok() && cardSize[0] === 1200 && cardSize[1] === 630,
    `${JSON.stringify(meta)} card ${cardResponse.status()} ${cardSize.join("x")}`,
  );
  const presets = await page.evaluate(() => window.__oniro.presets);
  await page.close();

  // ------------------------------------------------------------ share links restore state
  const restored = await browser.newPage({ viewport: { width: 1440, height: 900 } });
  const rlog = watch(restored, "share-links");
  await restored.goto(origin + BASE + "?visit=1#lab?env=cartpole&lanes=256&policy=random&view=ghost&speed=4&spread=50&roll=3&p.gravity=12", { waitUntil: "load" });
  await restored.waitForFunction(() => window.__demoReady === true, null, { timeout: 30000 });
  // The linked lab is built and its parameter rows are drawn.
  await waitState(restored, () => window.__lab.env === "cartpole" && window.__lab.swarm?.lanes() === 256 &&
    document.querySelectorAll("#lab-params .param output").length > 0, null, 15000);
  const labState = await restored.evaluate(() => ({
    id: document.getElementById("lab-id").textContent,
    env: document.getElementById("lab-env").value,
    speed: document.getElementById("lab-speed-out").textContent,
    spread: document.getElementById("lab-spread-out").textContent,
    view: document.querySelector("#lab-view [aria-checked=true]").textContent,
    policy: document.querySelector("#lab-policy [aria-checked=true]").textContent,
    gravity: [...document.querySelectorAll("#lab-params .param")].find((p) => p.querySelector(".pname").textContent === "gravity")?.querySelector("output").textContent,
  }));
  check(
    "a lab link restores its setup",
    labState.env === "cartpole" && /256 environments/.test(labState.id) && labState.speed === "4× real time" && labState.spread === "50%" &&
      labState.view === "Overlay" && labState.policy === "Random" && labState.gravity === "12",
    JSON.stringify(labState),
  );
  // The same (spread, roll) pair must reproduce the same lanes.
  const lanesA = await restored.evaluate(() => [0, 1, 2].map((i) => window.__lab.swarm.laneParam(i, "pole_length")));
  await restored.goto(origin + BASE + "?visit=2#lab?env=cartpole&lanes=256&spread=50&roll=3", { waitUntil: "load" });
  await restored.waitForFunction(() => window.__demoReady === true, null, { timeout: 30000 });
  const lanesB = await restored.evaluate(() => [0, 1, 2].map((i) => window.__lab.swarm.laneParam(i, "pole_length")));
  check("a lab link reproduces its randomized lanes", JSON.stringify(lanesA) === JSON.stringify(lanesB) && new Set(lanesA).size === 3, `${lanesA} / ${lanesB}`);
  await restored.goto(origin + BASE + "?visit=3#map?env=pendulum&x=length&y=gravity&range=default&policy=random&view=flat", { waitUntil: "load" });
  await restored.waitForFunction(() => window.__demoReady === true, null, { timeout: 30000 });
  await waitState(restored, () => window.__map.env === "pendulum" && window.__map.swarm?.lanes() === window.__map.cells ** 2, null, 15000);
  const mapState = await restored.evaluate(() => [
    document.getElementById("map-env").value,
    document.getElementById("map-x").value,
    document.getElementById("map-y").value,
    document.querySelector("#map-range [aria-checked=true]").textContent,
    document.querySelector("#map-policy [aria-checked=true]").textContent,
    document.querySelector("#map-view [aria-checked=true]").textContent,
  ]);
  const oldGrid = await restored.evaluate(() => [window.__map.cells, window.__map.swarm.lanes()]);
  check("a map link restores its setup", mapState.join("|") === "pendulum|length|gravity|Default|Random|Flat" && oldGrid.join() === "32,1024", `${mapState.join("|")}; grid ${oldGrid}`);
  // A map link that names no policy opens on the environment's default.
  await restored.goto(origin + BASE + "?visit=19#map?env=pendulum&x=length&y=gravity&cells=8&view=flat", { waitUntil: "load" });
  await restored.waitForFunction(() => window.__demoReady === true && window.__map.swarm, null, { timeout: 30000 });
  const mapWho = await restored.evaluate(() => ({
    policy: window.__map.policy,
    offered: [...document.querySelectorAll("#map-policy [role=radio]")].map((b) => b.dataset.value),
    error: window.__map.error,
  }));
  check(
    "a map link without a policy opens on the environment's RL policy, else its heuristic",
    mapWho.policy === (shippedFor("pendulum") ? "rl" : "heuristic") && mapWho.offered.join() === "rl,heuristic,random" && mapWho.error === null,
    JSON.stringify(mapWho),
  );
  await restored.goto(origin + BASE + "?visit=8#map?env=pendulum&x=length&y=gravity&range=custom&xlo=0.5&xhi=1.5&ylo=5&yhi=15&cells=7&view=flat", { waitUntil: "load" });
  await restored.waitForFunction(() => window.__demoReady === true, null, { timeout: 30000 });
  const linked = await restored.evaluate(() => ({
    grid: [window.__map.cells, window.__map.swarm.lanes(), document.getElementById("map-cells").value],
    range: window.__map.range,
    ends: ["x", "y"].map((axis) => document.getElementById(`map-${axis}-out`).textContent),
    pos: ["x-lo", "x-hi", "y-lo", "y-hi"].map((id) => document.getElementById(`map-${id}`).value),
    first: [window.__map.swarm.laneParam(0, "length"), window.__map.swarm.laneParam(0, "gravity")],
  }));
  // Length is log-scale, so its first cell sits a fourteenth of the way up 0.5 to 1.5 geometrically.
  // Its sliders reach 0.5 / 16 to 2 x 16 (geometrically) and gravity's 0 (its domain's end) to 35.
  check(
    "a map link restores its resolution and custom range",
    linked.grid.join() === "7,49,7" && linked.range === "custom" && linked.ends.join() === "0.5 to 1.5,5 to 15" && linked.pos.join() === "400,558,143,429" && Math.abs(linked.first[0] - 0.5 * 3 ** (1 / 14)) < 1e-9 && Math.abs(linked.first[1] - (5 + 10 / 14)) < 1e-9,
    JSON.stringify(linked),
  );
  // A link may name ends beyond the sliders' reach: they apply, and the axis says so.
  await restored.goto(origin + BASE + "?visit=13#map?env=pendulum&x=length&y=gravity&range=custom&xlo=0.02&xhi=1.5&ylo=5&yhi=15&view=flat", { waitUntil: "load" });
  await restored.waitForFunction(() => window.__demoReady === true, null, { timeout: 30000 });
  const beyond = await restored.evaluate(() => ({ range: window.__map.range, xb: window.__map.xb, out: document.getElementById("map-x-out").textContent, lo: document.getElementById("map-x-lo").value }));
  check("a link's range beyond the sliders applies and says so", beyond.range === "custom" && beyond.xb.join() === "0.02,1.5" && beyond.out === "0.02 to 1.5 · beyond slider" && beyond.lo === "0", JSON.stringify(beyond));
  // A reversed span is refused by the bridge, and the map falls back to the default range; a link
  // from the release with a Wide range opens at the default range.
  for (const [visit, query, note] of [
    ["14", "range=custom&xlo=1.5&xhi=0.5&ylo=5&yhi=15", /^Custom range refused \(.*invalid sweep range .+\); showing the default range$/],
    ["15", "range=wide", null],
  ]) {
    await restored.goto(origin + BASE + `?visit=${visit}#map?env=pendulum&x=length&y=gravity&${query}&view=flat`, { waitUntil: "load" });
    await restored.waitForFunction(() => window.__demoReady === true, null, { timeout: 30000 });
    const refused = await restored.evaluate(() => ({ range: window.__map.range, error: window.__map.error, note: window.__map.note, checked: document.querySelector("#map-range [aria-checked=true]").textContent }));
    check(
      `a map link with ${query} opens at the default range`,
      refused.range === "default" && refused.checked === "Default" && refused.error === null && (note ? note.test(refused.note ?? "") : refused.note === null),
      JSON.stringify(refused),
    );
  }
  // Older per-axis links still resolve to a square grid; invalid counts use the environment's default.
  for (const [visit, query, grid] of [["9", "cols=16&rows=64", "32,1024,"], ["10", "cells=1", "64,4096,"], ["11", "cells=129", "64,4096,"], ["12", "cells=2.5", "64,4096,"]]) {
    await restored.goto(origin + BASE + `?visit=${visit}#map?env=cartpole&${query}`, { waitUntil: "load" });
    await restored.waitForFunction(() => window.__demoReady === true, null, { timeout: 30000 });
    const badGrid = await restored.evaluate(() => [window.__map.cells, window.__map.swarm.lanes(), window.__map.error]);
    check(`a map link with ${query} opens at ${grid.split(",")[0]} × ${grid.split(",")[0]}`, badGrid.join() === grid, badGrid.join());
  }
  await restored.goto(origin + BASE + "?visit=16#map?env=lander&cells=8", { waitUntil: "load" });
  await restored.waitForFunction(() => window.__demoReady === true && window.__map.env === "lander" && window.__map.cells === 8, null, { timeout: 30000 });
  const rapierMapValid = await restored.evaluate(() => ({
    cells: window.__map.cells,
    lanes: window.__map.swarm.lanes(),
    max: Number(document.getElementById("map-cells").max),
    error: window.__map.error,
  }));
  check("a valid 8 × 8 Rapier map link restores all 64 lanes and keeps the 32 × 32 maximum", rapierMapValid.cells === 8 && rapierMapValid.lanes === 64 && rapierMapValid.max === 32 && rapierMapValid.error === null, JSON.stringify(rapierMapValid));
  await restored.goto(origin + BASE + "?visit=21#map?env=lander", { waitUntil: "load" });
  await restored.waitForFunction(() => window.__demoReady === true && window.__map.env === "lander" && window.__map.cells === 8, null, { timeout: 30000 });
  const rapierMapDefault = await restored.evaluate(() => ({ cells: window.__map.cells, max: Number(document.getElementById("map-cells").max) }));
  check("Rapier map resolution defaults to 8 × 8 and allows 32 × 32", rapierMapDefault.cells === 8 && rapierMapDefault.max === 32, JSON.stringify(rapierMapDefault));
  await restored.goto(origin + BASE + "?visit=20#map?env=lander&cells=32&view=flat", { waitUntil: "load" });
  await restored.waitForFunction(() => window.__demoReady === true && window.__map.env === "lander" && window.__map.cells === 32 && window.__map.swarm?.lanes() === 1024, null, { timeout: BIG_LAB_OPERATIONAL_TIMEOUT_MS });
  const rapierMapMax = await restored.evaluate(() => ({
    cells: window.__map.cells,
    lanes: window.__map.swarm.lanes(),
    max: Number(document.getElementById("map-cells").max),
    error: window.__map.error,
  }));
  check("the Rapier map permits 32 × 32 at its 8 × 8 default and constructs 1,024 lanes", rapierMapMax.cells === 32 && rapierMapMax.lanes === 1024 && rapierMapMax.max === 32 && rapierMapMax.error === null, JSON.stringify(rapierMapMax));
  await restored.goto(origin + BASE + "?visit=17#map?env=lander&cells=129", { waitUntil: "load" });
  await restored.waitForFunction(() => window.__demoReady === true && window.__map.env === "lander", null, { timeout: 30000 });
  const rapierMapInvalid = await restored.evaluate(() => ({
    cells: window.__map.cells,
    lanes: window.__map.swarm.lanes(),
    max: Number(document.getElementById("map-cells").max),
    error: window.__map.error,
  }));
  check("an invalid 129-cell Rapier map link clamps to the 8 × 8 default", rapierMapInvalid.cells === 8 && rapierMapInvalid.lanes === 64 && rapierMapInvalid.max === 32 && rapierMapInvalid.error === null, JSON.stringify(rapierMapInvalid));
  // Editing the address bar by hand restores that state without a reload.
  await restored.evaluate(() => (location.hash = "#lab?env=cartpole&lanes=64&policy=random"));
  await waitState(restored, () => window.__lab.env === "cartpole" && window.__lab.lanes === 64 && window.__lab.policy === "random", null, 10000);
  const rehashed = await restored.evaluate(() => [window.__lab.env, window.__lab.lanes, window.__lab.policy]);
  check("a hand-edited link is restored in place", rehashed.join("|") === "cartpole|64|random", rehashed.join("|"));
  // Without a shipped CartPole actor, an explicit RL choice uses its untrained network.
  if (!("cartpole" in (pretrainedPolicies ?? {}))) {
    await restored.goto(origin + BASE + "?visit=8#lab?env=cartpole&lanes=64&policy=rl", { waitUntil: "load" });
    await restored.waitForFunction(() => window.__demoReady === true, null, { timeout: 30000 });
    await waitState(restored, () => window.__lab.policy === "rl" && window.__lab.swarm != null &&
      document.querySelector("#lab-policy [aria-checked=true]")?.dataset.value === "rl", null, 10000);
    const unavailablePretrained = await restored.evaluate(() => ({
      policy: window.__lab.policy,
      selected: document.querySelector("#lab-policy [aria-checked=true]")?.dataset.value,
      runtime: window.__lab.runtimePolicy(),
    }));
    check(
      "an RL link without a shipped actor opens on its untrained network",
      unavailablePretrained.policy === "rl" && unavailablePretrained.selected === "rl" && unavailablePretrained.runtime === "editable",
      JSON.stringify(unavailablePretrained),
    );
  }
  // Lane counts the slider cannot show (not a power of two, or past 16,384) are ignored.
  const oddLanes = [];
  for (const lanes of ["100", "32768", "0"]) {
    await restored.evaluate((n) => (location.hash = `#lab?env=cartpole&lanes=${n}&policy=random`), lanes);
    // Fixed: an unusable lane count must NOT change the lab during this interval.
    await restored.waitForTimeout(300);
    oddLanes.push(await restored.evaluate(() => [window.__lab.lanes, document.getElementById("lab-lanes").value].join("/")));
  }
  check("a link's unusable lane count keeps the current one", oddLanes.every((v) => v === "64/6"), oddLanes.join(" "));
  // Each shipped policy is offered for its environment and drives the lab's largest batch about as
  // fast as the Heuristic does on the same freshly linked page. The earlier accelerated-Canvas2D
  // run took about a second per frame in CI (2026-10-11); this qualification pins a different
  // Canvas2D backend, so keep the policy bound relative. The warmed full-grid check above keeps
  // LAB_MAX_FRAME_MS. Two Heuristic runs bracket the RL policy to account for drift.
  let timingDocumentSequence = 0;
  let previousTimingTimeOrigin = await restored.evaluate(() => performance.timeOrigin);
  const timingEvidence = [];
  const linkedSwarm = async (env, policy, visit, lanes = MAX_LANES(env)) => {
    const token = `${visit}-${++timingDocumentSequence}`;
    const faultCountBefore = faults(rlog).length;
    await restored.goto(origin + BASE + `?visit=${visit}&frame_timing=${token}#lab?env=${env}&lanes=${lanes}&policy=${policy}&view=grid`, { waitUntil: "load" });
    await restored.waitForFunction(() => window.__demoReady === true, null, { timeout: 30000 });
    const startupTimeout = lanes === 16384 ? BIG_LAB_OPERATIONAL_TIMEOUT_MS : 30000;
    await restored.waitForFunction(() => window.__lab?.swarm?.totalSteps() > 0, null, { timeout: startupTimeout });
    // Fixed by design: a warm-up interval before the frame-timing window, the same for every run.
    await restored.waitForTimeout(1500);
    const timing = await restored.evaluate(
      () =>
        new Promise((done) => {
          const snapshot = (timestamp = null) => {
            const lab = window.__lab;
            const canvas = document.getElementById("lab-canvas");
            const section = document.querySelector(".lab");
            const intersects = (rect) => rect && rect.width > 0 && rect.height > 0 && rect.right > 0 && rect.bottom > 0 && rect.left < innerWidth && rect.top < innerHeight;
            const sectionRect = section?.getBoundingClientRect();
            const canvasRect = canvas?.getBoundingClientRect();
            return {
              timestamp,
              env: lab.env,
              lanes: lab.lanes,
              actualLanes: lab.swarm?.lanes(),
              policy: lab.policy,
              selected: document.querySelector("#lab-policy [aria-checked=true]")?.dataset.value,
              simulator: lab.swarm?.simulator(),
              view: lab.view,
              held: lab.held,
              labVisible: lab.visible,
              bodyPaused: document.body.classList.contains("paused"),
              documentVisibility: document.visibilityState,
              pausePressed: document.getElementById("lab-pause")?.getAttribute("aria-pressed"),
              error: lab.error,
              rateText: document.getElementById("lab-rate")?.textContent ?? "",
              steps: lab.swarm?.totalSteps(),
              labIntersectsViewport: intersects(sectionRect),
              canvasIntersectsViewport: intersects(canvasRect),
              canvasWidth: canvas?.width ?? 0,
              canvasHeight: canvas?.height ?? 0,
              href: location.href,
              queryToken: new URL(location.href).searchParams.get("frame_timing"),
              timeOrigin: performance.timeOrigin,
              navigationEntryCount: performance.getEntriesByType("navigation").length,
            };
          };
          const before = snapshot();
          const frames = [];
          const tick = (timestamp) => {
            frames.push(snapshot(timestamp));
            if (frames.length < 31) requestAnimationFrame(tick);
            else done({ before, frames, after: snapshot() });
          };
          requestAnimationFrame(tick);
        }),
    );
    const stateValid = (sample) => sample.env === env && sample.lanes === lanes && sample.actualLanes === lanes &&
      sample.policy === policy && sample.selected === policy && sample.simulator === "rust" && sample.view === "grid" &&
      sample.held === false && sample.labVisible === true && sample.bodyPaused === false &&
      sample.documentVisibility === "visible" && sample.pausePressed === "false" &&
      !/paused|stopped/i.test(sample.rateText) && sample.error === null &&
      sample.labIntersectsViewport === true && sample.canvasIntersectsViewport === true &&
      sample.canvasWidth > 0 && sample.canvasHeight > 0 && sample.queryToken === token &&
      sample.navigationEntryCount === 1 && Number.isFinite(sample.timeOrigin) && sample.timeOrigin !== previousTimingTimeOrigin;
    const before = { ...timing.before, valid: stateValid(timing.before) };
    const after = { ...timing.after, valid: stateValid(timing.after) };
    const intervalsMs = timing.frames.slice(1).map((frame, index) => frame.timestamp - timing.frames[index].timestamp);
    const frameMs = (timing.frames[30].timestamp - timing.frames[0].timestamp) / 30;
    const framesValid = timing.frames.length === 31 && timing.frames.every(stateValid) &&
      timing.frames.at(-1).steps > timing.frames[0].steps &&
      timing.frames.every((frame, index) => index === 0 || frame.steps >= timing.frames[index - 1].steps) &&
      intervalsMs.length === 30 && intervalsMs.every((interval) => Number.isFinite(interval) && interval >= 0);
    const noNewFaults = faults(rlog).length === faultCountBefore;
    const valid = before.valid && after.valid && framesValid && noNewFaults;
    previousTimingTimeOrigin = before.timeOrigin;
    const sample = { env, policy, token, before, frames: timing.frames, intervalsMs, frameMs, after, framesValid, noNewFaults, valid };
    timingEvidence.push(sample);
    await writeFile(join(evidence, "pretrained-policy-frame-timing.json"), JSON.stringify(timingEvidence, null, 2));
    console.log(JSON.stringify({
      evidence: "pretrained-policy-frame-timing",
      env,
      policy,
      token,
      frameMs,
      intervalsMs,
      valid,
      state: {
        before: before.valid,
        framesValid,
        after: after.valid,
        noNewFaults,
        frameCount: timing.frames.length,
      },
    }));
    return { state: { ...before, valid }, frameMs, valid, timeOrigin: before.timeOrigin };
  };
  const livePages = browser.contexts().flatMap((context) => context.pages());
  check(
    "only the share-link page remains before shipped RL timing",
    livePages.length === 1 && livePages[0] === restored,
    livePages.map((live) => live.url()).join(" | "),
  );
  for (const env of Object.keys(pretrainedPolicies ?? {}).filter((id) => EXPECTED_ENVS.includes(id))) {
    const cap = NATIVE_RAPIER_ENVS.has(env) ? 64 : MAX_LANES(env);
    // Alternate H R H R H R H so one sample that meets a shared-host load spike cannot
    // decide the ratio (frame_ratio.mjs).
    const heuristicRuns = [await linkedSwarm(env, "heuristic", 16, cap)];
    const rlRuns = [];
    const judge = () => frameRatioVerdict(
      { heuristicMs: heuristicRuns.map((run) => run.frameMs), rlMs: rlRuns.map((run) => run.frameMs) },
      PRETRAINED_MAX_FRAME_RATIO,
    );
    let verdict;
    while (rlRuns.length < PRETRAINED_TIMING_ROUNDS ||
      needsAnotherRound(verdict, rlRuns.length, PRETRAINED_TIMING_MAX_ROUNDS)) {
      rlRuns.push(await linkedSwarm(env, "rl", 16, cap));
      if (rlRuns.length === 1) {
        await restored.locator(".lab").screenshot({ path: join(evidence, `04d-lab-pretrained-${env}.png`), timeout: BIG_LAB_OPERATIONAL_TIMEOUT_MS });
      }
      heuristicRuns.push(await linkedSwarm(env, "heuristic", 16, cap));
      verdict = judge();
    }
    const shipped = rlRuns[0].state;
    const ms = (runs) => runs.map((run) => run.frameMs.toFixed(0)).join(", ");
    check(
      `${cap.toLocaleString()} ${env} environments run the shipped RL policy`,
      rlRuns.every(({ state }) =>
        state.env === env &&
        state.lanes === cap &&
        state.policy === "rl" &&
        state.selected === "rl" &&
        state.steps > 0) &&
        heuristicRuns.every(({ state }) => state.policy === "heuristic") &&
        [...heuristicRuns, ...rlRuns].every((run) => run.valid) &&
        verdict.pass,
      `${JSON.stringify({ ...shipped, valid: [...heuristicRuns, ...rlRuns].map((run) => run.valid), timeOrigins: [...heuristicRuns, ...rlRuns].map((run) => run.timeOrigin) })}; RL median ${verdict.rlMs.toFixed(0)} ms/frame (${ms(rlRuns)}), Heuristic median ${verdict.heuristicMs.toFixed(0)} (${ms(heuristicRuns)}), ratio ${verdict.ratio.toFixed(2)}`,
    );
  }
  // A link from before the rename names the RL policy `pretrained`.
  const firstShipped = Object.keys(pretrainedPolicies ?? {}).find((id) => EXPECTED_ENVS.includes(id));
  if (firstShipped) {
    await restored.goto(origin + BASE + `?visit=18#lab?env=${firstShipped}&lanes=16&policy=pretrained`, { waitUntil: "load" });
    await restored.waitForFunction(() => window.__demoReady === true, null, { timeout: 30000 });
    const legacy = await restored.evaluate(() => ({
      policy: window.__lab.policy,
      selected: document.querySelector("#lab-policy [aria-checked=true]")?.textContent,
    }));
    check("a link naming the old pretrained policy opens on RL policy", legacy.policy === "rl" && legacy.selected === "RL policy", JSON.stringify(legacy));
  }
  // Legacy controller links still select Heuristic; curated rows retain all four policy choices.
  const unshipped = CURATED_ENVS.find((env) => !(env in (pretrainedPolicies ?? {})));
  if (Object.keys(pretrainedPolicies ?? {}).length && unshipped) {
    // A link from before the rename names the heuristic `controller`.
    await restored.goto(origin + BASE + `?visit=17#lab?env=${unshipped}&lanes=16&policy=controller`, { waitUntil: "load" });
    await restored.waitForFunction(() => window.__demoReady === true, null, { timeout: 30000 });
    const missing = await restored.evaluate(() => ({
      env: window.__lab.env,
      policy: window.__lab.policy,
      offered: [...document.querySelectorAll("#lab-policy [role=radio]")].map((b) => b.textContent.trim()),
    }));
    check(
      "a legacy controller link selects Heuristic while curated rows keep all four unified choices",
      missing.env === unshipped && missing.policy === "heuristic" && missing.offered.join() === "RL policy,Heuristic,Random,You",
      JSON.stringify(missing),
    );
    await restored.locator(".lab").screenshot({ path: join(evidence, `04e-lab-no-pretrained-${unshipped}.png`) });
  }
  // An unfeatured prototype-shaped environment recovers to CartPole and discards its settings.
  await restored.goto(origin + BASE + "?visit=4#lab?env=constructor&lanes=16&policy=random&p.gravity=abc&p.nope=1&p.reset_theta_bound=1.5", { waitUntil: "load" });
  await restored.waitForFunction(() => window.__demoReady === true, null, { timeout: 30000 });
  await restored.waitForFunction(() => window.__lab.env === "cartpole" && !window.__lab.busy && window.__lab.swarm && Boolean(window.__lab.recoveryNotice), null, { timeout: 10000 });
  if (!(await restored.evaluate(() => window.__lab.held))) await restored.click("#lab-pause");
  await restored.waitForFunction(() => window.__lab.held, null, { timeout: 5000 });
  const recoveredStart = await restored.evaluate(() => ({
    env: window.__lab.env,
    lanes: window.__lab.lanes,
    policy: window.__lab.policy,
    error: window.__lab.error,
    notice: window.__lab.recoveryNotice,
    spoken: document.getElementById("lab-status").textContent,
    overrides: window.__lab.overrides,
    steps: window.__lab.swarm.totalSteps(),
    obs: Array.from(window.__lab.swarm.observation(0)),
  }));
  check(
    "an unknown lab link recovers to CartPole, speaks the recovery, and drops all environment settings",
    recoveredStart.env === "cartpole" && recoveredStart.lanes === 16 && recoveredStart.policy === "random" && recoveredStart.error === null &&
      /constructor.*CartPole/.test(recoveredStart.notice ?? "") && recoveredStart.spoken === `Environment recovered: ${recoveredStart.notice}` &&
      Object.keys(recoveredStart.overrides).length === 0 && recoveredStart.obs.length === OBS_LENGTHS.cartpole && recoveredStart.obs.every(Number.isFinite),
    JSON.stringify(recoveredStart),
  );
  await restored.click("#lab-once");
  await restored.waitForFunction((steps) => window.__lab.swarm.totalSteps() > steps, recoveredStart.steps, { timeout: 10000 });
  const recoveredStep = await restored.evaluate(() => ({ steps: window.__lab.swarm.totalSteps(), obs: Array.from(window.__lab.swarm.observation(0)) }));
  check("the recovered CartPole lab makes a real random step", recoveredStep.steps === recoveredStart.steps + 16 && recoveredStep.obs.length === OBS_LENGTHS.cartpole && recoveredStep.obs.every(Number.isFinite) && recoveredStep.obs.join() !== recoveredStart.obs.join(), JSON.stringify(recoveredStep));

  // On a recognized environment, invalid fields are reported while a valid field still applies.
  await restored.goto(origin + BASE + "?visit=4#lab?env=pendulum&lanes=16&policy=random&p.gravity=abc&p.nope=1&p.reset_theta_bound=1.5", { waitUntil: "load" });
  await restored.waitForFunction(() => window.__demoReady === true && window.__lab.env === "pendulum" && !window.__lab.busy && window.__lab.swarm &&
    /gravity: .*; nope: /.test(window.__lab.notice ?? "") && window.__lab.overrides.reset_theta_bound === 1.5, null, { timeout: 30000 });
  if (!(await restored.evaluate(() => window.__lab.held))) await restored.click("#lab-pause");
  await restored.waitForFunction(() => window.__lab.held, null, { timeout: 5000 });
  const refusedStart = await restored.evaluate(() => ({
    env: window.__lab.env,
    lanes: window.__lab.lanes,
    policy: window.__lab.policy,
    error: window.__lab.error,
    notice: window.__lab.notice,
    spoken: document.getElementById("lab-status").textContent,
    overrides: window.__lab.overrides,
    gravity: window.__lab.swarm.param("gravity"),
    resetThetaBound: window.__lab.swarm.param("reset_theta_bound"),
    steps: window.__lab.swarm.totalSteps(),
    obs: Array.from(window.__lab.swarm.observation(0)),
  }));
  check(
    "a recognized Pendulum link reports refused fields and applies its valid override",
    refusedStart.env === "pendulum" && refusedStart.lanes === 16 && refusedStart.policy === "random" && refusedStart.error === null &&
      /gravity: /.test(refusedStart.notice ?? "") && /nope: /.test(refusedStart.notice ?? "") && refusedStart.spoken === `Not applied: ${refusedStart.notice}` &&
      Number.isFinite(refusedStart.gravity) && JSON.stringify(refusedStart.overrides) === '{"reset_theta_bound":1.5}' && refusedStart.resetThetaBound === 1.5 &&
      refusedStart.obs.length === OBS_LENGTHS.pendulum && refusedStart.obs.every(Number.isFinite),
    JSON.stringify(refusedStart),
  );
  await restored.click("#lab-once");
  await restored.waitForFunction((steps) => window.__lab.swarm.totalSteps() > steps, refusedStart.steps, { timeout: 10000 });
  const refusedStep = await restored.evaluate(() => ({ steps: window.__lab.swarm.totalSteps(), obs: Array.from(window.__lab.swarm.observation(0)) }));
  check("the Pendulum still steps after refused link fields", refusedStep.steps === refusedStart.steps + 16 && refusedStep.obs.length === OBS_LENGTHS.pendulum && refusedStep.obs.every(Number.isFinite) && refusedStep.obs.join() !== refusedStart.obs.join(), JSON.stringify(refusedStep));
  await restored.goto(origin + BASE + "?visit=6#lab?env=flappy&lanes=16&policy=random&p.gravity=0.7&p.g=0.6&p.flap_velocity=", { waitUntil: "load" });
  await restored.waitForFunction(() => window.__demoReady === true, null, { timeout: 30000 });
  const alias = await restored.evaluate(() => ({ overrides: window.__lab.overrides, notice: window.__lab.notice, error: window.__lab.error, gravity: window.__lab.swarm.param("gravity") }));
  check(
    "a link's alias writes its field once and a blank value is refused",
    JSON.stringify(alias.overrides) === '{"gravity":0.6}' && alias.gravity === 0.6 && alias.notice === "flap_velocity: no value given" && alias.error === null,
    JSON.stringify(alias),
  );
  await restored.goto(origin + BASE + "?visit=7#lab?env=cartpole&lanes=256&policy=random&spread=100&p.gravity=12", { waitUntil: "load" });
  await restored.waitForFunction(() => window.__demoReady === true, null, { timeout: 30000 });
  const rows = await restored.evaluate(() =>
    Object.fromEntries([...document.querySelectorAll("#lab-params .param")].map((row) => [row.querySelector(".pname").textContent, row.querySelector("output").textContent])),
  );
  check(
    "a written field reads as uniform while the others still vary",
    !/varies/.test(rows.gravity ?? "varies") && /environment 1, varies$/.test(rows.gear ?? ""),
    JSON.stringify({ gravity: rows.gravity, gear: rows.gear }),
  );
  await restored.goto(origin + BASE + "?visit=5#map?env=__proto__&x=constructor&y=__proto__&range=custom&xlo=-7&xhi=9&ylo=-4&yhi=8", { waitUntil: "load" });
  await restored.waitForFunction(() => window.__demoReady === true && window.__map.env === "cartpole" && Boolean(window.__map.recoveryNotice) && window.__map.swarm &&
    document.getElementById("map-status").textContent.includes("Environment recovered:"), null, { timeout: 30000 });
  const mapBad = await restored.evaluate(() => {
    const state = window.__map.state();
    return {
      state,
      notice: window.__map.recoveryNotice,
      status: document.getElementById("map-status").textContent,
      lanes: window.__map.swarm.lanes(),
      envId: window.__map.swarm.envId(),
      error: window.__map.error,
      xValue: window.__map.swarm.param(window.__map.x),
      yValue: window.__map.swarm.param(window.__map.y),
      plainState: Object.getPrototypeOf(state) === Object.prototype,
      noPrototypeKeys: !Object.hasOwn(state, "__proto__") && !Object.hasOwn(state, "constructor"),
    };
  });
  const prototypeMapState = mapBad.state;
  check(
    "prototype-shaped map link names recover to a real CartPole map with safe default axes",
    prototypeMapState.env === "cartpole" && prototypeMapState.x === "gravity" && prototypeMapState.y === "gear" && prototypeMapState.x !== prototypeMapState.y &&
      prototypeMapState.range === "default" && !["xlo", "xhi", "ylo", "yhi"].some((key) => Object.hasOwn(prototypeMapState, key)) &&
      mapBad.lanes === prototypeMapState.cells ** 2 && mapBad.envId === "rs/classic_control/cart_pole" && mapBad.error === null &&
      Number.isFinite(mapBad.xValue) && Number.isFinite(mapBad.yValue) && mapBad.plainState && mapBad.noPrototypeKeys &&
      /__proto__.*CartPole/.test(mapBad.notice ?? "") && mapBad.status.includes("Environment recovered:") && mapBad.status.includes("CartPole"),
    JSON.stringify(mapBad),
  );
  await restored.goto(origin + BASE + "#lab?env=mountaincarcontinuous&lanes=64&policy=random&p.gravity=1.75&p.force=0.009", { waitUntil: "load" });
  await restored.waitForFunction(() => window.__demoReady === true && window.__lab.env === "mountaincar" && Boolean(window.__lab.recoveryNotice) && /Environment recovered:/.test(document.getElementById("lab-status").textContent), null, { timeout: 30000 });
  const legacyLab = await restored.evaluate(() => ({
    env: window.__lab.env,
    overrides: window.__lab.overrides,
    notice: window.__lab.recoveryNotice,
    spoken: document.getElementById("lab-status").textContent,
  }));
  check("legacy continuous lab links migrate to the shorter featured name and drop stale parameters", legacyLab.env === "mountaincar" && Object.keys(legacyLab.overrides).length === 0 && /MountainCarContinuous.*MountainCar/.test(legacyLab.notice ?? "") && /Environment recovered:/.test(legacyLab.spoken), JSON.stringify(legacyLab));
  await restored.goto(origin + BASE + "#lab?env=landercontinuous&lanes=64&p.gravity=0.7", { waitUntil: "load" });
  await restored.waitForFunction(() => window.__demoReady === true && window.__lab.env === "lander" && Boolean(window.__lab.recoveryNotice), null, { timeout: 30000 });
  const legacyLander = await restored.evaluate(() => ({ env: window.__lab.env, overrides: window.__lab.overrides, notice: window.__lab.recoveryNotice }));
  check("legacy LanderContinuous lab links migrate to Lander and discard stale parameters", legacyLander.env === "lander" && Object.keys(legacyLander.overrides).length === 0 && /LanderContinuous.*Lander/.test(legacyLander.notice ?? ""), JSON.stringify(legacyLander));
  // Retired rows of the merged families open their continuous row under its public name.
  for (const [legacy, env, from, to, param] of [["cartpolebalance", "cartpole", "Balance", "CartPole", "gear"], ["acrobotswingup", "acrobot", "Acrobot Swingup", "Acrobot", "reward_margin"]]) {
    await restored.goto(origin + BASE + `#lab?env=${legacy}&lanes=16&p.${param}=0.6`, { waitUntil: "load" });
    await restored.waitForFunction((id) => window.__demoReady === true && window.__lab.env === id && Boolean(window.__lab.recoveryNotice) && window.__lab.swarm, env, { timeout: 30000 });
    const merged = await restored.evaluate(() => ({ env: window.__lab.env, overrides: window.__lab.overrides, notice: window.__lab.recoveryNotice, envId: window.__lab.swarm.envId() }));
    check(
      `legacy ${from} lab links open ${to} and discard stale parameters`,
      merged.env === env && merged.envId === PUBLIC_ENV_IDS[env] && Object.keys(merged.overrides).length === 0 && merged.notice?.includes(`${from} links now open ${to}`) && /settings reset/i.test(merged.notice),
      JSON.stringify(merged),
    );
  }
  await restored.goto(origin + BASE + "#lab?env=blackjack&lanes=16&p.step_reward=-2", { waitUntil: "load" });
  await restored.waitForFunction(() => window.__demoReady === true && window.__lab.env === "cartpole" && Boolean(window.__lab.recoveryNotice) && /Environment recovered:/.test(document.getElementById("lab-status").textContent), null, { timeout: 30000 });
  const omittedLab = await restored.evaluate(() => ({ env: window.__lab.env, overrides: window.__lab.overrides, notice: window.__lab.recoveryNotice }));
  check("other omitted lab links recover to CartPole with a spoken notice", omittedLab.env === "cartpole" && Object.keys(omittedLab.overrides).length === 0 && /Blackjack.*CartPole/.test(omittedLab.notice ?? ""), JSON.stringify(omittedLab));
  await restored.goto(origin + BASE + "#lab?env=reacher&lanes=16&policy=manual&spread=0&p.goal_radius=0.4&p.max_torque=3", { waitUntil: "load" });
  await restored.waitForFunction(() => window.__demoReady === true && window.__lab.env === "cartpole" && Boolean(window.__lab.recoveryNotice) &&
    document.getElementById("lab-status").textContent.includes("Environment recovered:") && document.getElementById("lab-status").textContent.includes("CartPole"), null, { timeout: 30000 });
  const legacyReacherLab = await restored.evaluate(() => ({
    env: window.__lab.env,
    overrides: window.__lab.overrides,
    notice: window.__lab.recoveryNotice,
    status: document.getElementById("lab-status").textContent,
  }));
  check(
    "legacy Reacher lab links recover to CartPole and discard Reacher parameters with a spoken notice",
    legacyReacherLab.env === "cartpole" && Object.keys(legacyReacherLab.overrides).length === 0 && !("goal_radius" in legacyReacherLab.overrides) && !("max_torque" in legacyReacherLab.overrides) &&
      /Reacher.*CartPole/.test(legacyReacherLab.notice ?? "") && legacyReacherLab.status.includes("CartPole"),
    JSON.stringify(legacyReacherLab),
  );
  await restored.goto(origin + BASE + "#map?env=frozenlake&x=ice&y=slipperiness&range=custom&xlo=-7&xhi=9&ylo=-4&yhi=8", { waitUntil: "load" });
  await restored.waitForFunction(() => window.__demoReady === true && window.__map.env === "cartpole" && Boolean(window.__map.recoveryNotice) && document.getElementById("map-status").textContent.includes("Environment recovered:"), null, { timeout: 30000 });
  const legacyMap = await restored.evaluate(() => ({
    state: window.__map.state(),
    notice: window.__map.recoveryNotice,
    status: document.getElementById("map-status").textContent,
  }));
  check("omitted map links recover to CartPole and discard old axes and custom bounds", legacyMap.state.env === "cartpole" && legacyMap.state.range === "default" && legacyMap.state.x !== "ice" && legacyMap.state.y !== "slipperiness" && !["xlo", "xhi", "ylo", "yhi"].some((key) => key in legacyMap.state) && /frozenlake.*CartPole/.test(legacyMap.notice ?? "") && legacyMap.status.includes("CartPole"), JSON.stringify(legacyMap));
  await restored.goto(origin + BASE + "#map?env=reacher&x=goal_radius&y=max_torque&range=custom&xlo=0.1&xhi=0.5&ylo=0.5&yhi=5&cells=8", { waitUntil: "load" });
  await restored.waitForFunction(() => window.__demoReady === true && window.__map.env === "cartpole" && Boolean(window.__map.recoveryNotice) &&
    document.getElementById("map-status").textContent.includes("Environment recovered:") && document.getElementById("map-status").textContent.includes("CartPole"), null, { timeout: 30000 });
  const legacyReacherMap = await restored.evaluate(() => ({
    state: window.__map.state(),
    notice: window.__map.recoveryNotice,
    status: document.getElementById("map-status").textContent,
  }));
  check(
    "legacy Reacher map links recover to CartPole and discard Reacher axes and bounds with a spoken notice",
    legacyReacherMap.state.env === "cartpole" && legacyReacherMap.state.x === "gravity" && legacyReacherMap.state.y === "gear" &&
      legacyReacherMap.state.range === "default" && !["xlo", "xhi", "ylo", "yhi"].some((key) => key in legacyReacherMap.state) &&
      /Reacher.*CartPole/.test(legacyReacherMap.notice ?? "") && legacyReacherMap.status.includes("CartPole"),
    JSON.stringify(legacyReacherMap),
  );
  check("share-link pages have no errors", faults(rlog).length === 0, faults(rlog).join(" | "));
  await restored.close();

  // ------------------------------------------------------------ portfolio demo-kit theme
  const themePage = await browser.newPage({ viewport: { width: 1280, height: 800 } });
  const thlog = watch(themePage, "theme");
  await themePage.emulateMedia({ colorScheme: "light" });
  await themePage.goto(origin + BASE, { waitUntil: "load" });
  await themePage.waitForFunction(() => window.__demoReady === true && typeof window.demoTheme === "function", null, { timeout: 30000 });
  const kitAssets = await themePage.evaluate(async () => {
    const hex = (buffer) => [...new Uint8Array(buffer)].map((byte) => byte.toString(16).padStart(2, "0")).join("");
    const assets = await Promise.all([
      ["demo-kit/theme.js", "f4fbec7f0ac721f498451ed395ae8d8d553711e0731e99313b750146879bbc3f", "text/javascript"],
      ["demo-kit/tokens.css", "ce241c3377d7c6803a9489c1c2b035af7e855caabfdb69a70b0d5bae2688d5d2", "text/css"],
      ["demo-kit/fonts/Inter4.woff2", "90db58a72bb3f1db0fa52b78ea9db30932153807159b78453e664e99f1ded8d8", "font/woff2"],
    ].map(async ([path, expected, mime]) => {
      const response = await fetch(`/gymnasium_rs/${path}`);
      const actual = hex(await crypto.subtle.digest("SHA-256", await response.arrayBuffer()));
      return { path, status: response.status, mime: response.headers.get("content-type"), expectedMime: mime, expected, actual };
    }));
    await document.fonts.load('16px "Inter Site"');
    await document.fonts.ready;
    const font = {
      family: getComputedStyle(document.body).fontFamily,
      faceLoaded: [...document.fonts].some((face) => face.family.replaceAll('"', "") === "Inter Site" && face.status === "loaded"),
      check: document.fonts.check('16px "Inter Site"'),
    };
    return { assets, font };
  });
  const kitAssetsValid = kitAssets.assets.every((asset) => asset.status === 200 && asset.mime.startsWith(asset.expectedMime) && asset.actual === asset.expected);
  check("demo-kit v1 script, tokens, and bundled font load with pinned byte hashes and MIME types", kitAssetsValid, JSON.stringify(kitAssets.assets));
  check("the shipped Inter Site font face loads and is the resolved page font", kitAssets.font.faceLoaded && kitAssets.font.check && /^['"]?Inter Site['"]?(?:,|$)/.test(kitAssets.font.family), JSON.stringify(kitAssets.font));
  const systemTheme = await themePage.evaluate(() => ({
    theme: window.demoTheme(),
    attr: document.documentElement.dataset.theme,
    background: getComputedStyle(document.body).backgroundColor,
    scheme: getComputedStyle(document.documentElement).colorScheme,
    kit: ["--demo-bg", "--demo-text", "--demo-accent"].map((name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim()),
    font: getComputedStyle(document.body).fontFamily,
  }));
  check("demo-kit defaults to dark under a light system preference, with dark tokens and background", systemTheme.theme === "dark" && systemTheme.attr === "dark" && systemTheme.scheme === "dark" && systemTheme.kit.join() === "#1f1f1f,#d4d4d4,#7c91d9" && systemTheme.background === "rgb(31, 31, 31)" && /^['"]?Inter Site['"]?(?:,|$)/.test(systemTheme.font), JSON.stringify(systemTheme));
  await themePage.evaluate(() => { location.hash = "#dark"; });
  await themePage.waitForFunction(() => window.demoTheme?.() === "dark", null, { timeout: 5000 });
  const fragmentDark = await themePage.evaluate(() => ({ theme: window.demoTheme(), attr: document.documentElement.dataset.theme, scheme: getComputedStyle(document.documentElement).colorScheme, kit: ["--demo-bg", "--demo-text", "--demo-accent"].map((name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim()), background: getComputedStyle(document.body).backgroundColor }));
  check("the #dark fragment applies dark tokens", fragmentDark.theme === "dark" && fragmentDark.attr === "dark" && fragmentDark.scheme === "dark" && fragmentDark.kit.join() === "#1f1f1f,#d4d4d4,#7c91d9" && fragmentDark.background === "rgb(31, 31, 31)", JSON.stringify(fragmentDark));
  await themePage.evaluate(() => { location.hash = "#light"; });
  await themePage.waitForFunction(() => window.demoTheme?.() === "light", null, { timeout: 5000 });
  const fragmentLight = await themePage.evaluate(() => ({ theme: window.demoTheme(), attr: document.documentElement.dataset.theme, scheme: getComputedStyle(document.documentElement).colorScheme, kit: ["--demo-bg", "--demo-text", "--demo-accent"].map((name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim()) }));
  check("the #light fragment selects light tokens", fragmentLight.theme === "light" && fragmentLight.attr === "light" && fragmentLight.scheme === "light" && fragmentLight.kit.join() === "#ffffff,#222226,#5369c1", JSON.stringify(fragmentLight));
  await themePage.evaluate(() => { location.hash = ""; });
  await themePage.waitForFunction(() => window.demoTheme?.() === "dark", null, { timeout: 5000 });
  check("without a fragment or saved choice the demo-kit returns to dark", await themePage.evaluate(() => window.demoTheme()) === "dark");
  // The header toggle flips the scheme, saves it as the portfolio's switcher does, and drops a fragment.
  const toggle = themePage.locator(".nav [data-demo-theme-toggle]");
  const toggleShown = await toggle.isVisible();
  await toggle.click();
  await themePage.waitForFunction(() => window.demoTheme?.() === "light", null, { timeout: 5000 });
  const toggled = await themePage.evaluate(() => ({ theme: window.demoTheme(), saved: localStorage.getItem("theme"), pressed: document.querySelector("[data-demo-theme-toggle]").getAttribute("aria-pressed"), background: getComputedStyle(document.body).backgroundColor }));
  check("the header toggle switches to light and saves the choice", toggleShown && toggled.theme === "light" && toggled.saved === "light" && toggled.pressed === "false" && toggled.background === "rgb(255, 255, 255)", JSON.stringify({ toggleShown, ...toggled }));
  await themePage.reload({ waitUntil: "load" });
  await themePage.waitForFunction(() => window.__demoReady === true, null, { timeout: 30000 });
  check("a saved light choice survives a reload", await themePage.evaluate(() => window.demoTheme()) === "light");
  await themePage.evaluate(() => { location.hash = "#dark"; });
  await themePage.waitForFunction(() => window.demoTheme?.() === "dark", null, { timeout: 5000 });
  await toggle.click();
  await themePage.waitForFunction(() => window.demoTheme?.() === "light", null, { timeout: 5000 });
  const fragmentToggled = await themePage.evaluate(() => ({ theme: window.demoTheme(), hash: location.hash, saved: localStorage.getItem("theme") }));
  check("a #dark fragment overrides the saved choice, and the toggle then drops it", fragmentToggled.theme === "light" && fragmentToggled.hash === "" && fragmentToggled.saved === "light", JSON.stringify(fragmentToggled));
  await themePage.evaluate(() => localStorage.removeItem("theme"));
  await themePage.evaluate(() => {
    document.documentElement.dataset.theme = "dark";
    const frame = document.createElement("iframe");
    frame.id = "theme-child";
    frame.src = "/gymnasium_rs/#light";
    document.body.append(frame);
  });
  await themePage.waitForFunction(() => {
    const frame = document.getElementById("theme-child");
    return frame?.contentWindow?.__demoReady === true && frame.contentWindow.demoTheme?.() === "dark";
  }, null, { timeout: 30000 });
  const embeddedDark = await themePage.evaluate(() => document.getElementById("theme-child").contentWindow.demoTheme());
  check("same-origin host theme overrides the embedded #light fragment", embeddedDark === "dark", embeddedDark);
  await themePage.evaluate(() => { document.documentElement.dataset.theme = "light"; });
  await themePage.waitForFunction(() => document.getElementById("theme-child")?.contentWindow?.demoTheme?.() === "light", null, { timeout: 5000 });
  const embeddedLight = await themePage.evaluate(() => document.getElementById("theme-child").contentWindow.demoTheme());
  check("an embedded page follows host theme changes", embeddedLight === "light", embeddedLight);
  const embeddedToggle = await themePage.evaluate(() => {
    const child = document.getElementById("theme-child").contentDocument;
    return getComputedStyle(child.querySelector("[data-demo-theme-toggle]")).display;
  });
  check("an embedded page hides its theme toggle", embeddedToggle === "none", embeddedToggle);
  check("theme pages have no browser errors", faults(thlog).length === 0, faults(thlog).join(" | "));
  await themePage.close();

  // A cold Pages-subpath load must select the bundled face before the app stylesheet arrives.
  // Routing this stylesheet also disables Chromium's HTTP cache for the fresh page/context.
  const fontDelayPage = await browser.newPage({ viewport: { width: 1280, height: 800 } });
  const fdlog = watch(fontDelayPage, "font-delay");
  const fontRequests = [];
  fontDelayPage.on("request", (request) => {
    if (request.resourceType() === "font") fontRequests.push(request.url());
  });
  let delayedStyleCount = 0;
  await fontDelayPage.route(/\/style-[^/]+\.css(?:\?.*)?$/, async (route) => {
    delayedStyleCount += 1;
    await new Promise((resolve) => setTimeout(resolve, 1200));
    await route.continue();
  });
  await fontDelayPage.emulateMedia({ colorScheme: "dark" });
  await fontDelayPage.goto(origin + BASE, { waitUntil: "load" });
  await fontDelayPage.waitForFunction(() => window.__demoReady === true, null, { timeout: 30000 });
  await fontDelayPage.evaluate(async () => {
    await document.fonts.load('16px "Inter Site"');
    await document.fonts.ready;
  });
  const delayedFont = await fontDelayPage.evaluate(() => ({
    theme: window.demoTheme(),
    background: getComputedStyle(document.body).backgroundColor,
    family: getComputedStyle(document.body).fontFamily,
    localLoaded: [...document.fonts].some((face) => face.family.replaceAll('"', "") === "Inter Site" && face.status === "loaded"),
    loaded: document.fonts.check('16px "Inter Site"'),
  }));
  const rootFontRequests = fontRequests.filter((url) => new URL(url).origin === origin && new URL(url).pathname.startsWith("/fonts/"));
  const localFontRequests = fontRequests.filter((url) => new URL(url).pathname === `${BASE}demo-kit/fonts/Inter4.woff2`);
  check("cold Pages-subpath load delays only the app stylesheet by 1.2s", delayedStyleCount === 1, `delayed ${delayedStyleCount} app stylesheets`);
  check("cold delayed stylesheet loads local Inter Site without any origin-root font request", delayedFont.theme === "dark" && delayedFont.background === "rgb(31, 31, 31)" && delayedFont.localLoaded && delayedFont.loaded && /^['"]?Inter Site['"]?(?:,|$)/.test(delayedFont.family) && localFontRequests.length === 1 && rootFontRequests.length === 0, JSON.stringify({ delayedFont, fontRequests, rootFontRequests }));
  check("cold delayed font page has no browser errors", faults(fdlog).length === 0, faults(fdlog).join(" | "));
  await fontDelayPage.close();

  // A WebAssembly module that never arrives must leave the kit's failure words and one thing to try.
  const startupFailurePage = await browser.newPage({ viewport: { width: 1280, height: 800 } });
  await startupFailurePage.route(/\.wasm(?:\?.*)?$/, (route) => route.abort());
  await startupFailurePage.goto(origin + BASE, { waitUntil: "load" });
  await startupFailurePage.waitForFunction(() => !document.getElementById("demo-fault").hidden, null, { timeout: 30000 });
  const startupFailure = await startupFailurePage.evaluate(() => ({
    fault: document.getElementById("demo-fault").textContent,
    boot: document.getElementById("boot").textContent,
    bootHidden: document.getElementById("boot").hidden,
    ready: window.__demoReady === true,
  }));
  check(
    "failed WebAssembly start explains how to recover",
    startupFailure.fault.startsWith("Demo unavailable. Reload") && startupFailure.boot === startupFailure.fault && !startupFailure.bootHidden && !startupFailure.ready,
    JSON.stringify(startupFailure),
  );
  await startupFailurePage.close();
  const servedPage = await (await fetch(origin + BASE)).text();
  check("loading line is present", /id="boot">Loading the gymnasium_rs demo(…|&hellip;)<\/p>/.test(servedPage), servedPage.match(/id="boot">[^<]*/)?.[0] ?? "no boot line");

  // Deterministic desktop captures use the built-in fixed-seed still mode for the hero, then
  // invoke the app's own paused lab renderer and map draw method with seed-42 state.
  const capturePage = await browser.newPage({ viewport: { width: 1440, height: 1000 }, deviceScaleFactor: 1 });
  const caplog = watch(capturePage, "theme-captures");
  await capturePage.emulateMedia({ colorScheme: "light" });
  await capturePage.goto(origin + BASE + "?still=240#light", { waitUntil: "load" });
  await capturePage.waitForFunction(() => window.__demoReady === true && window.__wall.seed === 0, null, { timeout: 30000 });
  await capturePage.evaluate(async () => {
    await document.fonts.load('16px "Inter Site"');
    await document.fonts.ready;
  });
  await capturePage.evaluate(() => document.body.classList.remove("still"));
  await drawn(capturePage);
  const heroLight = await capturePage.evaluate(() => ({
    theme: window.demoTheme(),
    seed: window.__wall.seed,
    still: document.body.classList.contains("still"),
    font: getComputedStyle(document.body).fontFamily,
    title: document.querySelector(".hero h1")?.textContent.trim(),
  }));
  const heroLightPixels = await painted(capturePage, "#wall");
  check("fixed light desktop hero is ready for capture", heroLight.theme === "light" && heroLight.seed === 0 && !heroLight.still && /^['"]?Inter Site['"]?(?:,|$)/.test(heroLight.font) && heroLightPixels > 20000 && Boolean(heroLight.title), `${JSON.stringify(heroLight)}; ${heroLightPixels} painted pixels`);
  await capturePage.locator(".hero").screenshot({ path: join(evidence, "12-theme-light-hero.png"), animations: "disabled" });
  await capturePage.evaluate(() => { location.hash = "#dark"; });
  await capturePage.waitForFunction(() => window.demoTheme?.() === "dark", null, { timeout: 5000 });
  await drawn(capturePage);
  const heroDark = await capturePage.evaluate(() => ({ theme: window.demoTheme(), seed: window.__wall.seed, still: document.body.classList.contains("still"), font: getComputedStyle(document.body).fontFamily, title: document.querySelector(".hero h1")?.textContent.trim() }));
  const heroDarkPixels = await painted(capturePage, "#wall");
  check("fixed dark desktop hero is ready for capture", heroDark.theme === "dark" && heroDark.seed === 0 && !heroDark.still && /^['"]?Inter Site['"]?(?:,|$)/.test(heroDark.font) && heroDarkPixels > 20000 && Boolean(heroDark.title), `${JSON.stringify(heroDark)}; ${heroDarkPixels} painted pixels`);
  await capturePage.locator(".hero").screenshot({ path: join(evidence, "12-theme-dark-hero.png"), animations: "disabled" });

  await reveal(capturePage, "#lab");
  await capturePage.selectOption("#lab-env", "cartpole");
  await setLanes(capturePage, 1);
  await capturePage.click('#lab-policy button[data-value="manual"]');
  await capturePage.waitForFunction(() => window.__lab.env === "cartpole" && window.__lab.swarm?.lanes() === 1 && !window.__lab.busy, null, { timeout: 10000 });
  if (!(await capturePage.evaluate(() => window.__lab.held))) await capturePage.click("#lab-pause");
  await capturePage.waitForFunction(() => window.__lab.held && window.__lab.visible, null, { timeout: 10000 });
  await capturePage.evaluate(() => { window.__lab.swarm.reset(); window.__lab.tick(0); });
  await capturePage.evaluate(() => new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done))));
  for (const theme of ["light", "dark"]) {
    await transitionsSettled(capturePage);
    await capturePage.evaluate((value) => { location.hash = `#${value}`; }, theme);
    await capturePage.waitForFunction((value) => window.demoTheme?.() === value, theme, { timeout: 5000 });
    await capturePage.evaluate(() => window.__lab.tick(0));
    await capturePage.evaluate(() => new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done))));
    const layout = await labLayout(capturePage);
    const labState = await capturePage.evaluate(() => ({
      theme: window.demoTheme(),
      env: window.__lab.env,
      lanes: window.__lab.swarm.lanes(),
      steps: window.__lab.swarm.totalSteps(),
      rate: document.getElementById("lab-rate").textContent,
      title: document.getElementById("lab-id").textContent,
    }));
    const pixels = await painted(capturePage, "#lab-canvas");
    const layoutValid = labLayoutIsValid(layout, true);
    check(`${theme} desktop CartPole lab capture is seeded, paused, labeled, and painted`, labState.theme === theme && labState.env === "cartpole" && labState.lanes === 1 && labState.steps === 0 && /paused/.test(labState.rate) && /CartPole/.test(labState.title) && pixels > 2000 && layoutValid, `${JSON.stringify(labState)}; ${pixels} painted pixels; layout ${JSON.stringify(layout)}`);
    await capturePage.locator(".lab").screenshot({ path: join(evidence, `12-theme-${theme}-lab.png`), animations: "disabled" });
  }

  await reveal(capturePage, "#map");
  await capturePage.selectOption("#map-env", "cartpole");
  await setCells(capturePage, 2);
  await capturePage.click('#map-view button[data-value="flat"]');
  await capturePage.waitForFunction(() => window.__map.env === "cartpole" && window.__map.cells === 2 && window.__map.swarm?.lanes() === 4, null, { timeout: 10000 });
  await capturePage.waitForFunction(() => window.__map.visible, null, { timeout: 10000 });
  const seededMap = await capturePage.evaluate(() => {
    const map = window.__map;
    map.swarm.free();
    map.swarm = new window.wasmBindings.Swarm("cartpole", 4, 42);
    map.swarm.sweep(map.x, map.xb[0], map.xb[1], map.y, map.yb[0], map.yb[1], 2);
    map.aspect = map.swarm.aspectRatio();
    map.policy = "random";
    map.policySeg.set("random");
    map.swarm.step(map.policy, new Float32Array(0), 128);
    const means = map.swarm.laneMeanReturns();
    const episodes = map.swarm.laneEpisodes();
    map.rescale(means, episodes);
    map.draw(means, episodes);
    return { env: map.env, cells: map.cells, lanes: map.swarm.lanes(), steps: map.swarm.totalSteps(), axes: [map.x, map.y], view: map.view, error: map.error };
  });
  for (const theme of ["light", "dark"]) {
    await capturePage.evaluate((value) => { location.hash = `#${value}`; }, theme);
    await capturePage.waitForFunction((value) => window.demoTheme?.() === value, theme, { timeout: 5000 });
    const mapLayout = await capturePage.evaluate(() => {
      const stage = document.querySelector(".map-stage").getBoundingClientRect();
      const canvas = document.getElementById("map-canvas").getBoundingClientRect();
      const legend = document.querySelector(".map-legend").getBoundingClientRect();
      const labels = [...document.querySelectorAll(".map-legend span:not(.ramp)")].map((el) => {
        const rect = el.getBoundingClientRect();
        return {
          text: el.textContent.trim(),
          left: rect.left,
          right: rect.right,
          top: rect.top,
          bottom: rect.bottom,
          width: rect.width,
          height: rect.height,
          scrollWidth: el.scrollWidth,
          clientWidth: el.clientWidth,
          visible: getComputedStyle(el).visibility === "visible" && getComputedStyle(el).display !== "none",
        };
      });
      const pixels = document.getElementById("map-canvas").getContext("2d").getImageData(0, 0, document.getElementById("map-canvas").width, document.getElementById("map-canvas").height).data;
      let painted = 0;
      for (let i = 3; i < pixels.length; i += 4) if (pixels[i] > 16) painted++;
      return { theme: window.demoTheme(), canvas: { left: canvas.left, right: canvas.right, top: canvas.top, bottom: canvas.bottom, width: canvas.width, height: canvas.height }, stage: { left: stage.left, right: stage.right, top: stage.top, bottom: stage.bottom }, legend: { left: legend.left, right: legend.right, top: legend.top, bottom: legend.bottom, width: legend.width, height: legend.height }, labels, painted };
    });
    const inside = (inner, outer) => inner.left >= outer.left - 1 && inner.right <= outer.right + 1 && inner.top >= outer.top - 1 && inner.bottom <= outer.bottom + 1;
    const labelsFit = mapLayout.labels.length === 3 && mapLayout.labels.every((label) => label.text && label.visible && label.width > 0 && label.height > 0 &&
      label.left >= mapLayout.stage.left - 1 && label.right <= mapLayout.stage.right + 1 && label.top >= mapLayout.stage.top - 1 && label.bottom <= mapLayout.stage.bottom + 1 &&
      label.scrollWidth <= label.clientWidth + 1);
    const mapCaptureValid = mapLayout.theme === theme && mapLayout.canvas.width > 200 && mapLayout.canvas.height > 200 && inside(mapLayout.canvas, mapLayout.stage) && inside(mapLayout.legend, mapLayout.stage) && labelsFit && mapLayout.painted > 500;
    check(`${theme} desktop CartPole map capture has seeded data, legend, and painted cells`, seededMap.env === "cartpole" && seededMap.cells === 2 && seededMap.lanes === 4 && seededMap.steps === 512 && seededMap.axes.every(Boolean) && seededMap.view === "flat" && seededMap.error === null && mapCaptureValid, `${JSON.stringify(seededMap)}; ${JSON.stringify(mapLayout)}`);
    await capturePage.locator(".map").screenshot({ path: join(evidence, `12-theme-${theme}-map.png`), animations: "disabled" });
  }
  check("desktop theme capture pages have no browser errors", faults(caplog).length === 0, faults(caplog).join(" | "));
  await capturePage.close();

  // ------------------------------------------------------------ mobile layout
  const mobile = await browser.newPage({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 2 });
  const mlog = watch(mobile, "mobile");
  // This page also stands in for a browser without WebGPU.
  await mobile.addInitScript(() => delete Navigator.prototype.gpu);
  await mobile.goto(origin + BASE, { waitUntil: "load" });
  await mobile.waitForFunction(() => window.__demoReady === true, null, { timeout: 30000 });
  // Layout is final once the web font has loaded and a frame has been laid out with it.
  await mobile.evaluate(() => document.fonts.ready);
  await drawn(mobile);
  const overflow = await mobile.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
  check("mobile layout has no horizontal overflow", overflow <= 1, `${overflow}px`);
  await mobile.setViewportSize({ width: 320, height: 640 });
  await resized(mobile, 320);
  const narrow = await mobile.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
  check("a 320 px screen has no horizontal overflow", narrow <= 1, `${narrow}px`);
  check("every heading fits on one line at 320 px", ...(await oneLineHeadings(mobile)));
  await mobile.setViewportSize({ width: 390, height: 844 });
  await resized(mobile, 390);
  const phoneMap = await mobile.evaluate(() => ({ view: window.__map.view, terrain: document.getElementById("map-canvas").classList.contains("terrain") }));
  check("a phone opens the map flat", phoneMap.view === "flat" && !phoneMap.terrain, JSON.stringify(phoneMap));
  await mobile.screenshot({ path: join(evidence, "08-mobile.png") });
  await reveal(mobile, "#lab");
  await mobile.click("#lab-pause");
  // The HUD updates only while its stage is visible, independently of the pause button.
  await reveal(mobile, ".lab-stage");
  await mobile.waitForFunction(() => / · paused$/.test(document.getElementById("lab-rate").textContent), null, { timeout: 10000 });
  for (const env of EXPECTED_ENVS) {
    await mobile.selectOption("#lab-env", env);
    await setLanes(mobile, 1);
    await mobile.click('#lab-policy button[data-value="random"]');
    await reveal(mobile, ".lab-stage");
    const mobileState = await mobile.evaluate(() => ({
      env: window.__lab.env,
      lanes: window.__lab.swarm.lanes(),
      width: document.documentElement.scrollWidth - window.innerWidth,
      canvas: document.getElementById("lab-canvas").getBoundingClientRect().width,
    }));
    const mobilePixels = await painted(mobile, "#lab-canvas");
    check(`mobile lab lays out and paints ${env}`, mobileState.env === env && mobileState.lanes === 1 && mobileState.width <= 1 && mobileState.canvas > 200 && mobilePixels > 200, `${JSON.stringify(mobileState)}; ${mobilePixels} px`);
  }
  for (const theme of ["light", "dark"]) {
    await mobile.evaluate((value) => { location.hash = `#${value}`; }, theme);
    await mobile.waitForFunction((value) => window.demoTheme?.() === value, theme, { timeout: 5000 });
    for (const width of [320, 390]) {
      await mobile.setViewportSize({ width, height: width === 320 ? 640 : 844 });
      await resized(mobile, width);
      const pageLayout = await mobile.evaluate(() => ({
        theme: window.demoTheme?.(),
        overflow: document.documentElement.scrollWidth - window.innerWidth,
      }));
      check(`${theme} theme has no horizontal overflow at ${width}px`, pageLayout.theme === theme && pageLayout.overflow <= 1, JSON.stringify(pageLayout));
      await reveal(mobile, "#lab");
      if (!(await mobile.evaluate(() => window.__lab.held))) await mobile.click("#lab-pause");
      await mobile.waitForFunction(() => window.__lab.held, null, { timeout: 10000 });
      for (const env of EXPECTED_ENVS) {
        await mobile.selectOption("#lab-env", env);
        await setLanes(mobile, 1);
        const manual = env !== "tsp";
        await mobile.click(`#lab-policy button[data-value="${manual ? "manual" : "random"}"]`);
        await mobile.waitForFunction(({ id, policy }) => window.__lab.env === id && window.__lab.policy === policy && window.__lab.swarm?.lanes() === 1, { id: env, policy: manual ? "manual" : "random" }, { timeout: 10000 });
        await transitionsSettled(mobile);
        await mobile.evaluate((value) => { location.hash = `#${value}`; }, theme);
        await mobile.waitForFunction((value) => window.demoTheme?.() === value, theme, { timeout: 5000 });
        await reveal(mobile, ".lab-stage");
        const layout = await labLayout(mobile);
        const state = await mobile.evaluate(() => ({
          theme: window.demoTheme?.(),
          env: window.__lab.env,
          overflow: document.documentElement.scrollWidth - window.innerWidth,
          width: document.getElementById("lab-canvas").getBoundingClientRect().width,
        }));
        const pixels = await painted(mobile, "#lab-canvas");
        const valid = state.theme === theme && state.env === env && state.overflow <= 1 && state.width > 200 && labLayoutIsValid(layout, manual) && pixels > 200;
        check(`${theme} theme ${width}px ${env} scene and manual controls fit and paint`, valid, `${JSON.stringify(state)}; ${pixels} px; ${JSON.stringify(layout)}`);
        if (env === "wildfire") {
          const label = await mobile.evaluate(() => {
            const button = [...document.querySelectorAll("#lab-keys button")].find((el) => el.textContent === "Space · stay");
            if (!button) return { fits: false };
            const bounds = button.getBoundingClientRect();
            const range = document.createRange();
            range.selectNodeContents(button);
            const lines = [...range.getClientRects()];
            return { text: button.textContent, fits: lines.length > 0 && lines.every((r) =>
              r.left >= bounds.left && r.right <= bounds.right && r.top >= bounds.top && r.bottom <= bounds.bottom) };
          });
          check(`${theme} ${width}px Wildfire keeps the complete Space · stay label inside its button`, label.text === "Space · stay" && label.fits, JSON.stringify(label));
        }
        if (env === "fourinarow") {
          await mobile.waitForFunction(() => document.getElementById("lab-obs").dataset.env === "fourinarow", null, { timeout: 10000 });
          const observation = await mobile.evaluate(() => {
            const panel = document.getElementById("lab-obs");
            panel.scrollTop = panel.scrollHeight;
            const bounds = panel.getBoundingClientRect();
            const last = panel.lastElementChild.getBoundingClientRect();
            const result = { count: panel.querySelectorAll(".bar").length, height: bounds.height,
              overflow: getComputedStyle(panel).overflowY, scrolls: panel.scrollHeight > panel.clientHeight,
              focusable: panel.tabIndex === 0, lastVisible: last.top >= bounds.top && last.bottom <= bounds.bottom + 1 };
            panel.scrollTop = 0;
            return result;
          });
          check(`${theme} ${width}px Four in a Row keeps all 91 observations in a bounded, scrollable panel`,
            observation.count === 91 && observation.height > 0 && observation.height <= 321 && observation.overflow === "auto" && observation.scrolls && observation.focusable && observation.lastVisible, JSON.stringify(observation));
        }
        await mobile.locator(".lab").screenshot({ path: join(evidence, `08d-mobile-${theme}-${width}-${env}.png`), animations: "disabled" });
      }
    }
  }
  // Real touch input checks that the five toy controls remain reachable on phone layouts.
  // Each button queues one explicit action; Step once consumes it without an idle move.
  const mobileToyContext = await browser.newContext({
    viewport: { width: 390, height: 844 },
    deviceScaleFactor: 2,
    isMobile: true,
    hasTouch: true,
    reducedMotion: "reduce",
  });
  const mobileToy = await mobileToyContext.newPage();
  const mtlog = watch(mobileToy, "mobile-toy-controls");
  await mobileToy.addInitScript(() => delete Navigator.prototype.gpu);
  await mobileToy.goto(origin + BASE, { waitUntil: "load" });
  await mobileToy.waitForFunction(() => window.__demoReady === true, null, { timeout: 30000 });
  await reveal(mobileToy, "#lab");
  await mobileToy.click("#lab-pause");
  await reveal(mobileToy, ".lab-stage");
  await mobileToy.waitForFunction(() => / · paused$/.test(document.getElementById("lab-rate").textContent), null, { timeout: 10000 });
  const mobileToyActions = [["taxi", [0, 1, 2, 3, 4, 5]]];
  for (const width of [390, 320]) {
    await mobileToy.setViewportSize({ width, height: width === 320 ? 640 : 844 });
    for (const [env, actions] of mobileToyActions) {
      await mobileToy.selectOption("#lab-env", env);
      await setLanes(mobileToy, 1);
      await mobileToy.click('#lab-policy button[data-value="manual"]');
      await mobileToy.waitForFunction(
        ([id, count]) => window.__lab.env === id && window.__lab.swarm.lanes() === count && window.__lab.policy === "manual" && window.__lab.held,
        [env, 1],
        { timeout: 10000 },
      );
      await reveal(mobileToy, ".lab-stage");
      const controlsLayout = await labLayout(mobileToy);
      check(
        `${width}px ${env} scene, labels, and controls have separate rows`,
        labLayoutIsValid(controlsLayout, true),
        JSON.stringify(controlsLayout),
      );
      const before = await mobileToy.evaluate(() => window.__lab.swarm.totalSteps());
      // Fixed: a paused manual toy must NOT step during this interval.
      await mobileToy.waitForTimeout(120);
      const idleSteps = await mobileToy.evaluate(() => window.__lab.swarm.totalSteps());
      const mobileLayout = await mobileToy.evaluate(() => {
        const rect = (selector) => {
          const { left, right, top, bottom, width, height } = document.querySelector(selector).getBoundingClientRect();
          return { left, right, top, bottom, width, height };
        };
        const stage = rect(".lab-stage");
        const panel = rect(".lab-panel");
        const buttons = [...document.querySelectorAll("#lab-keys button[data-action]")].map((button) => {
          const { left, right, top, bottom } = button.getBoundingClientRect();
          const hit = document.elementFromPoint((left + right) / 2, (top + bottom) / 2);
          return {
            action: Number(button.dataset.action),
            key: button.dataset.key,
            label: button.getAttribute("aria-label"),
            viewport: left >= 0 && top >= 0 && right <= window.innerWidth && bottom <= window.innerHeight,
            stage: left >= stage.left && top >= stage.top && right <= stage.right && bottom <= stage.bottom,
            hit: hit === button || button.contains(hit),
          };
        });
        return {
          overflow: document.documentElement.scrollWidth - window.innerWidth,
          stage,
          panel,
          overlap: !(stage.right <= panel.left || panel.right <= stage.left || stage.bottom <= panel.top || panel.bottom <= stage.top),
          buttons,
        };
      });
      const buttonsValid = mobileLayout.buttons.length === actions.length && mobileLayout.buttons.every((button, i) =>
        button.action === actions[i] && button.label && button.viewport && button.stage && button.hit);
      const mobileToyPixels = await painted(mobileToy, "#lab-canvas");
      check(
        `${width}px touch lab exposes all ${env} action controls`,
        mobileLayout.overflow <= 1 && !mobileLayout.overlap && buttonsValid && mobileToyPixels > 200 && idleSteps === before,
        `${JSON.stringify(mobileLayout)}; buttons valid ${buttonsValid}; ${mobileToyPixels} px; idle ${idleSteps - before}`,
      );
      for (const action of actions) {
        const actionButton = mobileToy.locator(`#lab-keys button[data-action="${action}"]`);
        const actionKey = await actionButton.getAttribute("data-key");
        const actionBefore = await mobileToy.evaluate(() => window.__lab.swarm.totalSteps());
        let tapError = null;
        try {
          await actionButton.tap({ timeout: 5000 });
        } catch (error) {
          tapError = error.message;
        }
        const queued = await mobileToy.evaluate(() => ({
          key: window.__lab.manualQueue[0] ?? null,
          length: window.__lab.manualQueue.length,
          onceDisabled: document.getElementById("lab-once").disabled,
        }));
        const queueOk = tapError === null && queued.length === 1 && queued.key === actionKey && !queued.onceDisabled;
        check(
          `${width}px physical tap queues exactly ${env} action ${action}`,
          queueOk,
          JSON.stringify({ actionKey, queued, tapError }),
        );
        if (queued.length !== 1 || queued.key === null) continue;
        await mobileToy.locator("#lab-once").tap();
        await reveal(mobileToy, ".lab-stage");
        await mobileToy.waitForFunction((steps) => window.__lab.swarm.totalSteps() === steps + 1, actionBefore, { timeout: 10000 });
        const stepped = await mobileToy.evaluate(() => ({
          steps: window.__lab.swarm.totalSteps(),
          transition: Array.from(window.__lab.swarm.lastTransition(0) ?? []),
          queue: window.__lab.manualQueue.length,
          onceDisabled: document.getElementById("lab-once").disabled,
          error: window.__lab.error,
        }));
        // Fixed: Step once must NOT take a second step during this interval.
        await mobileToy.waitForTimeout(120);
        const stableSteps = await mobileToy.evaluate(() => window.__lab.swarm.totalSteps());
        check(
          `${width}px Step once consumes one selected ${env} action ${action} and stays idle`,
          stepped.steps === actionBefore + 1 && stepped.transition[4] === action && stepped.queue === 0 && stepped.onceDisabled && stepped.error === null && stableSteps === stepped.steps,
          `${JSON.stringify({ action, steps: stepped.steps - actionBefore, actual: stepped.transition[4], queue: stepped.queue, stable: stableSteps === stepped.steps, error: stepped.error })}`,
        );
      }
    }
  }
  check("phone toy controls have no errors", faults(mtlog).length === 0, faults(mtlog).join(" | "));
  await mobileToyContext.close();
  phase("mobile-taxi-controls-error-check-and-context-close-complete");
  await mobile.locator(".lab").screenshot({ path: join(evidence, "08c-mobile-envs.png") });
  await reveal(mobile, "#oniro-frame");
  // Fixed: the trainer must NOT start by itself on a small screen during this interval.
  await mobile.waitForTimeout(500);
  const mobileTrainer = await mobile.evaluate(() => ({
    running: window.__oniro.running(),
    poster: !document.getElementById("oniro-poster").hidden,
    height: Math.round(document.querySelector("#oniro-frame .frame-body").getBoundingClientRect().height),
  }));
  check("small screens wait for the Start button instead of loading the trainer", !mobileTrainer.running && mobileTrainer.poster, JSON.stringify(mobileTrainer));
  check("an idle trainer stage is compact on a phone", mobileTrainer.height > 200 && mobileTrainer.height <= 340, `${mobileTrainer.height} px`);
  check("every heading fits on one line at 390 px", ...(await oneLineHeadings(mobile)));
  await mobile.screenshot({ path: join(evidence, "08b-mobile-train.png") });
  check("mobile page has no errors", faults(mlog).length === 0, faults(mlog).join(" | "));
  await mobile.close();

  const mobilePolicy = await browser.newPage({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 2, isMobile: true, hasTouch: true, reducedMotion: "reduce" });
  const mobilePolicyLog = watch(mobilePolicy, "mobile-policy-editor");
  await mobilePolicy.addInitScript(() => delete Navigator.prototype.gpu);
  await mobilePolicy.goto(origin + BASE + "#lab?env=cartpole&lanes=1&policy=heuristic", { waitUntil: "load" });
  await mobilePolicy.waitForFunction(() => window.__demoReady && window.__lab.swarm, null, { timeout: 30000 });
  if (!(await mobilePolicy.evaluate(() => window.__lab.held))) await mobilePolicy.click("#lab-pause");
  await mobilePolicy.waitForFunction(() => window.__lab.held, null, { timeout: 10000 });
  const mobileDetailsOpened = await openPolicyDetails(mobilePolicy, "lab");
  await reveal(mobilePolicy, "#lab-policy-editor");
  for (const theme of ["dark", "light"]) {
    await mobilePolicy.evaluate((value) => { location.hash = `#${value}`; }, theme);
    await mobilePolicy.waitForFunction((value) => window.demoTheme?.() === value, theme, { timeout: 5000 });
    for (const width of [320, 390]) {
      await mobilePolicy.setViewportSize({ width, height: width === 320 ? 640 : 844 });
      await resized(mobilePolicy, width);
      const mobileEditorLayout = await mobilePolicy.evaluate(() => {
        const inputs = [...document.querySelectorAll("#lab-policy-editor .policy-editor__number")];
        const rects = inputs.map((input) => {
          const rect = input.getBoundingClientRect();
          return { left: rect.left, right: rect.right, width: rect.width, visible: getComputedStyle(input).visibility === "visible" };
        });
        return { overflow: document.documentElement.scrollWidth - window.innerWidth, count: inputs.length, rects };
      });
      check(`${theme} policy editor fits ${width}px phone without horizontal overflow`, mobileDetailsOpened && mobileEditorLayout.overflow <= 1 && mobileEditorLayout.count > 0 && mobileEditorLayout.rects.every((rect) => rect.visible && rect.width > 40 && rect.left >= 0 && rect.right <= width + 1), JSON.stringify({ ...mobileEditorLayout, detailsOpened: mobileDetailsOpened }));
      await mobilePolicy.locator("#lab-policy-editor .policy-editor__number").first().focus();
      const phoneFocus = await mobilePolicy.evaluate(() => document.activeElement?.getAttribute("aria-label"));
      check(`${width}px phone policy input remains keyboard reachable`, Boolean(phoneFocus), String(phoneFocus));
      await mobilePolicy.locator("#lab").screenshot({ path: join(evidence, `13-policy-editor-${theme}-${width}.png`), animations: "disabled" });
      await mobilePolicy.click('#lab-policy button[data-value="rl"]');
      await mobilePolicy.waitForFunction(() => window.__lab.policy === "rl", null, { timeout: 5000 });
      const mobileNetworkLayout = await mobilePolicy.evaluate(() => {
        const inputs = [...document.querySelectorAll("#lab-policy-editor .policy-editor__number")];
        const rects = inputs.map((input) => {
          const rect = input.getBoundingClientRect();
          return { left: rect.left, right: rect.right, width: rect.width, visible: getComputedStyle(input).visibility === "visible", label: input.getAttribute("aria-label") };
        });
        return { overflow: document.documentElement.scrollWidth - window.innerWidth, count: inputs.length, rects };
      });
      check(`${theme} editable network controls fit ${width}px phone with readable labels`, mobileNetworkLayout.overflow <= 1 && mobileNetworkLayout.count > 1 &&
        mobileNetworkLayout.rects.every((rect) => rect.visible && rect.width > 40 && rect.left >= 0 && rect.right <= width + 1 && Boolean(rect.label)) &&
        mobileNetworkLayout.rects.some((rect) => rect.label === "Input 1 → neuron 1 exact value") && mobileNetworkLayout.rects.some((rect) => rect.label === "Neuron 1 bias exact value"), JSON.stringify(mobileNetworkLayout));
      await mobilePolicy.locator('#lab-policy-editor input[aria-label="Input 1 → neuron 1 exact value"]').focus();
      const networkPhoneFocus = await mobilePolicy.evaluate(() => document.activeElement?.getAttribute("aria-label"));
      check(`${theme} ${width}px phone exposes keyboard focus on a network weight`, networkPhoneFocus === "Input 1 → neuron 1 exact value", String(networkPhoneFocus));
      await mobilePolicy.locator("#lab").screenshot({ path: join(evidence, `13-policy-network-${theme}-${width}.png`), animations: "disabled" });
      await mobilePolicy.click('#lab-policy button[data-value="heuristic"]');
      await mobilePolicy.waitForFunction(() => window.__lab.policy === "heuristic", null, { timeout: 5000 });
    }
  }
  check("phone policy editor has no browser errors", faults(mobilePolicyLog).length === 0, faults(mobilePolicyLog).join(" | "));
  await mobilePolicy.close();

  // ------------------------------------------------------------ touch gestures
  // Real touch input through the browser's gesture handling (CDP), so `touch-action: pan-y`
  // decides what scrolls the page; synthetic PointerEvents skip that step. Reduced motion stops
  // the idle spin, so a restored view reads back exactly.
  const touchContext = await browser.newContext({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 2, isMobile: true, hasTouch: true, reducedMotion: "reduce" });
  const touchPage = await touchContext.newPage();
  const tlog = watch(touchPage, "touch");
  await touchPage.goto(origin + BASE + "#map", { waitUntil: "load" });
  await touchPage.waitForFunction(() => window.__demoReady === true && window.__map.view === "flat", null, { timeout: 30000 });
  const touchHint = await touchPage.textContent("#hero-hint");
  check("a touch screen gets the environment physics hint without mouse-only directions",
    describesHero(touchHint) && !/\bpoint at one to read it\./i.test(touchHint), touchHint);
  const cdp = await touchContext.newCDPSession(touchPage);
  const touchAt = (type, points) =>
    cdp.send("Input.dispatchTouchEvent", { type, touchPoints: points.map(([x, y], id) => ({ x, y, id, radiusX: 4, radiusY: 4, force: 1 })) });
  const gesture = async (from, to) => {
    const centre = await touchPage.evaluate(async () => {
      const canvas = document.getElementById("map-canvas");
      canvas.scrollIntoView({ block: "center", behavior: "instant" });
      await new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done)));
      const r = canvas.getBoundingClientRect();
      window.__map.pinned = -1;
      return [r.left + r.width / 2, r.top + r.height / 2];
    });
    const place = (points, t) => points.map(([dx, dy], k) => [centre[0] + dx + (to[k][0] - dx) * t, centre[1] + dy + (to[k][1] - dy) * t]);
    const before = await touchPage.evaluate(() => ({ yaw: __map.yaw, pitch: __map.pitch, scroll: scrollY }));
    await touchAt("touchStart", place(from, 0).slice(0, 1));
    if (from.length > 1) await touchAt("touchStart", place(from, 0));
    for (let i = 1; i <= 12; i++) {
      await touchAt("touchMove", place(from, i / 12));
      // Fixed by design: paces the gesture at about one move per 60 Hz frame.
      await touchPage.waitForTimeout(16);
    }
    await touchAt("touchEnd", []);
    // Fixed: the gesture's scroll (fling included) is measured over a set interval, and a tap
    // must NOT scroll during it.
    await touchPage.waitForTimeout(300);
    const after = await touchPage.evaluate(() => ({ yaw: __map.yaw, pitch: __map.pitch, scroll: scrollY, pinned: __map.pinned }));
    return { yaw: +(after.yaw - before.yaw).toFixed(3), pitch: +(after.pitch - before.pitch).toFixed(3), scroll: Math.round(after.scroll - before.scroll), pinned: after.pinned };
  };
  // The flat map a phone opens with: a finger scrolls past it, and a tap pins a cell.
  const flatScroll = await gesture([[0, 60]], [[0, -120]]);
  check("on the flat map a vertical touch drag scrolls the page and pins nothing", flatScroll.scroll > 50 && flatScroll.pinned === -1, JSON.stringify(flatScroll));
  const flatTap = await gesture([[10, 10]], [[10, 10]]);
  check("on the flat map a tap pins a cell", flatTap.scroll === 0 && flatTap.pinned >= 0, JSON.stringify(flatTap));
  // A link opens the terrain on a phone too.
  await touchPage.evaluate(() => (location.hash = "#map?view=terrain"));
  await touchPage.waitForFunction(() => window.__map.view === "terrain", null, { timeout: 5000 });
  const swipe = await gesture([[-80, 0]], [[80, 0]]);
  check("a sideways touch drag orbits the terrain without scrolling", swipe.yaw > 0.5 && swipe.scroll === 0 && swipe.pinned === -1, JSON.stringify(swipe));
  const scroll = await gesture([[0, 60]], [[0, -120]]);
  check("a vertical touch drag scrolls the page and leaves the view as it was", scroll.scroll > 50 && Math.abs(scroll.pitch) < 1e-9 && Math.abs(scroll.yaw) < 1e-9 && scroll.pinned === -1, JSON.stringify(scroll));
  const spreadOut = await gesture([[0, -30], [0, 30]], [[0, -120], [0, 120]]);
  check("a touch pinch tilts the terrain without scrolling", spreadOut.pitch > 0.3 && spreadOut.scroll === 0 && spreadOut.pinned === -1, JSON.stringify(spreadOut));
  check("touch pages have no errors", faults(tlog).length === 0, faults(tlog).join(" | "));
  await touchContext.close();
  phase("touch-controls-complete");

  // ------------------------------------------------------------ Oniro CPU playground
  const oniro = await browser.newPage({ viewport: { width: 1440, height: 900 } });
  const olog = watch(oniro, "oniro");
  const playgroundStatus = (await oniro.request.get(origin + BASE + "oniro/")).status();
  check("Oniro CPU playground responds 200", playgroundStatus === 200, String(playgroundStatus));
  // Every one-click preset must be accepted exactly (a rejected link trains nothing and logs nothing).
  const accepted = [];
  for (const [i, query] of presets.entries()) {
    const params = new URLSearchParams(query);
    const want = `run started: algo=${params.get("algo")} env=${params.get("env")} seed=${params.get("seed")}`;
    const from = olog.length;
    const seen = () => olog.slice(from).some((l) => l.includes(want) && l.includes("envs=16"));
    const opened = Date.now();
    await oniro.goto(origin + BASE + `oniro/?${query}`, { waitUntil: "load" });
    await until(seen, 90000, 500);
    if (i === 0) {
      // Fixed by design: the capture shows the first preset some seconds into training.
      await oniro.waitForTimeout(Math.max(0, 20000 - (Date.now() - opened)));
      await oniro.screenshot({ path: join(evidence, "09-oniro-cpu.png") });
    }
    accepted.push([query, seen()]);
  }
  check("every CPU preset starts a run", presets.length === 3 && accepted.every(([, ok]) => ok), JSON.stringify(accepted));
  const ofaults = faults(olog);
  check("Oniro CPU playground trains without faults", ofaults.length === 0, ofaults.join(" | "));
  await oniro.close();
  // The poster quotes the trainer's download size.
  const wasmFiles = (await readdir(join(siteDir, "oniro"))).filter((f) => f.endsWith("_bg.wasm"));
  const wasmMb = wasmFiles.length === 1 ? (await stat(join(siteDir, "oniro", wasmFiles[0]))).size / 2 ** 20 : 0;
  check("the trainer download matches the 10 MB the page quotes", wasmMb >= 9.5 && wasmMb < 10.5, `${wasmMb.toFixed(2)} MiB`);
  phase("oniro-cpu-training-and-checks-complete");

} catch (err) {
  check("check run completed", false, String(err?.stack ?? err));
} finally {
  try {
    await browserCdp?.detach();
  } catch (err) {
    check("browser CDP session disposed", false, String(err?.stack ?? err));
  } finally {
    await browser.close();
    server.close();
    await writeFile(join(evidence, "report.json"), JSON.stringify(report, null, 2));
    phase("report-written");
  }
}

console.log(failures.length ? `${failures.length} check(s) failed` : `all ${report.checks.length} checks passed`);
process.exit(failures.length ? 1 : 0);
