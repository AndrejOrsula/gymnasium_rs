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

test("cards keep the curated nine first and add six catalog rows", async () => {
  const { ids, rows: info } = await metadata();
  assert.deepEqual(ids, ["cartpole", "mountaincar", "acrobot", "pendulum", "flappy", "pointmass", "taxi", "lander", "pusher", "maze", "wildfire", "shepherd", "fourinarow", "tsp", "volleyball"]);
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
  const { recovered, rows: info } = await metadata();
  for (const [id, target, title] of [
    ["mountaincarcontinuous", "mountaincar", "MountainCarContinuous"],
    ["landercontinuous", "lander", "LanderContinuous"],
    ["cartpolebalance", "cartpole", "Balance"],
    ["acrobotswingup", "acrobot", "Acrobot Swingup"],
  ]) {
    assert.equal(recovered[id].id, target, id);
    assert.ok(recovered[id].migrated, id);
    assert.ok(recovered[id].message.includes(`${title} links now open ${info[target].title}`), id);
    assert.match(recovered[id].message, /settings reset/i, id);
  }
  for (const id of ["suiteswingup", "frozenlake"]) {
    assert.equal(recovered[id].id, "cartpole", id);
    assert.match(recovered[id].message, /isn't in this demo.*showing CartPole/i, id);
  }
});

test("added rows have public metadata, bounded defaults and meaningful controls", async () => {
  const { rows: info } = await metadata();
  for (const [id, width, lanes] of [["maze", "3×32×32", 16], ["wildfire", "3×32×32", 16], ["shepherd", 103, 64], ["fourinarow", 91, 256], ["tsp", 100, 256], ["volleyball", 12, 256]]) {
    assert.ok(info[id], id);
    assert.equal(info[id].obs, width, id);
    assert.equal(info[id].lanes, lanes, id);
    assert.ok(info[id].title && info[id].blurb, id);
    if (info[id].frame) {
      assert.equal(info[id].frame, 32);
      assert.equal(info[id].channels, 3);
    } else assert.equal(info[id].labels.length, width, id);
  }
});

test("Wildfire names Space as stay and board controls name their columns", async () => {
  const { rows: info } = await metadata();
  assert.deepEqual(info.wildfire.keys.labels, { Space: "Space · stay" });
  assert.deepEqual(info.fourinarow.keys.labels, { Digit1: "1", Digit2: "2", Digit3: "3", Digit4: "4", Digit5: "5", Digit6: "6", Digit7: "7" });
});

test("Volleyball names its court observation, map axes and six actions", async () => {
  const { rows: info } = await metadata();
  const row = info.volleyball;
  assert.ok(row, "Volleyball card exists");
  assert.equal(row.title, "Volleyball");
  assert.equal(row.action, "Discrete(6)");
  assert.deepEqual(row.labels, ["agent x", "agent y", "agent vx", "agent vy", "ball x", "ball y", "ball vx", "ball vy", "opponent x", "opponent y", "opponent vx", "opponent vy"]);
  assert.deepEqual(row.map, ["opponent_noise", "survival_bonus"]);
  assert.deepEqual(row.keys.discrete, { ArrowLeft: 1, KeyQ: 2, Space: 3, KeyE: 4, ArrowRight: 5 });
  assert.equal(row.keys.idle, 0);
  assert.equal(row.keys.labels.Space, "Space · jump");
});
