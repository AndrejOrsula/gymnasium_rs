import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import { runInNewContext } from "node:vm";

test("Lab RGB observation panel draws one coloured pixel per spatial location", async () => {
  const source = await readFile(new URL("./site/assets/app.js", import.meta.url), "utf8");
  const start = source.indexOf("  renderStats() {");
  const end = source.indexOf("\n  },", start);
  const cells = [];
  const host = {
    childElementCount: 0, dataset: {}, classList: { toggle() {} }, style: { setProperty() {} },
    appendChild(pixel) { cells.push(pixel); this.childElementCount++; return pixel; },
    set innerHTML(_) { cells.length = 0; this.childElementCount = 0; },
  };
  const ui = { swarm: { episodes: () => 0, recentReturns: () => [], observation: () => new Float32Array([1, 0, 0, 1, 0, 1, 0, 1, 0, 0, 1, 1]) }, env: "rgb", renderTransition() {} };
  const context = { document: { getElementById: (id) => id === "lab-obs" ? host : {}, createElement: () => ({ style: {} }) }, ENV_INFO: { rgb: { frame: 2, channels: 3 } }, setText() {}, drawSpark() {}, formatCount: String, ui };
  runInNewContext(`const panel = { ${source.slice(start, end)}\n} }; panel.renderStats.call(ui);`, context);
  assert.equal(cells.length, 4);
  assert.equal(cells[0].style.backgroundColor, "rgb(255, 0, 0)");
  assert.equal(cells[1].style.backgroundColor, "rgb(0, 255, 0)");
  assert.equal(cells[2].style.backgroundColor, "rgb(0, 0, 255)");
  assert.equal(cells[3].style.backgroundColor, "rgb(255, 255, 255)");
});
