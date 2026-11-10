import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import { runInNewContext } from "node:vm";

const rows = [
  ["pendulumswingup", 3, 1], ["acrobotswingup", 6, 1], ["acrobotswingupsparse", 6, 1],
  ["pointmasseasy", 4, 2], ["reachereasy", 6, 2], ["reacherhard", 6, 2], ["invertedpendulum", 4, 1],
];

test("unit 2 cards follow the curated nine and four cartpoles, with scalar lane defaults and manual keys", async () => {
  const source = await readFile(new URL("./site/assets/app.js", import.meta.url), "utf8");
  // Evaluate only the environment metadata; no DOM, WASM, timers or browser are needed.
  const metadata = source.slice(source.indexOf("const CURATED_ENVIRONMENTS"), source.indexOf("// Parallel environments"));
  const result = runInNewContext(`${metadata}; JSON.stringify({ ids: FEATURED_ENVIRONMENTS, rows: Object.fromEntries(FEATURED_ENVIRONMENTS.map(id => [id, { ...ENV_INFO[id], lanes: defaultLabLanes(id) }])) })`);
  const { ids, rows: info } = JSON.parse(result);
  assert.equal(ids.length, 20);
  assert.deepEqual(ids.slice(13), rows.map(([id]) => id));
  assert.deepEqual(ids.slice(0, 9), ["cartpole", "mountaincar", "acrobot", "pendulum", "flappy", "pointmass", "taxi", "lander", "pusher"]);
  assert.deepEqual(ids.slice(9, 13), ["cartpolebalance", "cartpolebalancesparse", "suiteswingup", "suiteswingupsparse"]);
  for (const [id, width, actions] of rows) {
    assert.equal(info[id].obs, width, id);
    assert.equal(info[id].labels.length, width, id);
    assert.equal(info[id].keys.axes.length, actions, id);
    assert.equal(info[id].lanes, 64, id);
    assert.ok(info[id].title && info[id].blurb && info[id].keys.hint, id);
  }
});
