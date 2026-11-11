import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import { runInNewContext } from "node:vm";

// The merged families run their continuous forms: [id, observation width, action axes, lab lanes].
const rows = [
  ["cartpole", 5, 1, 256],
  ["mountaincar", 2, 1, 256],
  ["acrobot", 6, 1, 64],
  ["lander", 9, 2, 64],
];

async function metadata() {
  const source = await readFile(new URL("./site/assets/app.js", import.meta.url), "utf8");
  // Evaluate only the environment metadata; no DOM, WASM, timers or browser are needed.
  const slice = source.slice(source.indexOf("const CURATED_ENVIRONMENTS"), source.indexOf("// Parallel environments"));
  const result = runInNewContext(`${slice}; JSON.stringify({
    ids: FEATURED_ENVIRONMENTS,
    rows: Object.fromEntries(FEATURED_ENVIRONMENTS.map(id => [id, { ...ENV_INFO[id], lanes: defaultLabLanes(id) }])),
    recovered: Object.fromEntries(["mountaincarcontinuous", "landercontinuous", "cartpolebalance", "acrobotswingup", "suiteswingup", "frozenlake"].map(id => [id, recoverEnvironment(id)])),
  })`);
  return JSON.parse(result);
}

test("cards are the curated nine, one row per family, with continuous merged rows and manual keys", async () => {
  const { ids, rows: info } = await metadata();
  assert.deepEqual(ids, ["cartpole", "mountaincar", "acrobot", "pendulum", "flappy", "pointmass", "taxi", "lander", "pusher"]);
  for (const [id, width, actions, lanes] of rows) {
    assert.equal(info[id].obs, width, id);
    assert.equal(info[id].labels.length, width, id);
    assert.match(info[id].action, /^Box\(/, id);
    assert.equal(info[id].keys.axes.length, actions, id);
    assert.equal(info[id].lanes, lanes, id);
    assert.ok(info[id].title && info[id].blurb && info[id].keys.hint, id);
  }
});

test("retired row links open their merged row and other names recover to CartPole", async () => {
  const { recovered } = await metadata();
  for (const [id, target, title] of [
    ["mountaincarcontinuous", "mountaincar", "MountainCarContinuous"],
    ["landercontinuous", "lander", "LanderContinuous"],
    ["cartpolebalance", "cartpole", "Balance"],
    ["acrobotswingup", "acrobot", "Acrobot Swingup"],
  ]) {
    assert.equal(recovered[id].id, target, id);
    assert.ok(recovered[id].migrated, id);
    assert.ok(recovered[id].message.startsWith(`Legacy ${title} link opened as `), recovered[id].message);
  }
  for (const id of ["suiteswingup", "frozenlake"]) {
    assert.equal(recovered[id].id, "cartpole", id);
    assert.match(recovered[id].message, /is unavailable in this featured demo; showing CartPole/, id);
  }
});
