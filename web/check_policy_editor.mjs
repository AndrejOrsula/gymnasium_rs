// Focused browser regressions for the live policy editor and network graph.
// Imported by check_site.mjs after the real CPU-WASM Lab and map are ready.
// This runner deliberately uses the app's active Swarms and PolicyEditors; it
// does not replace the bridge, inference, or editor callbacks with test doubles.

const WAIT_MS = 12_000;
const waitReady = (page) => page.waitForFunction(() => {
  const lab = window.__lab;
  const editor = lab?.policyEditor;
  return lab?.swarm && editor?.swarm === lab.swarm && editor.env === lab.env
    && editor.meta?.network?.env === lab.env && editor.applied;
}, null, { timeout: WAIT_MS });
const waitFor = (page, predicate, arg) => page.waitForFunction(predicate, arg, { timeout: WAIT_MS });
const pauseLab = (page) => page.evaluate(() => {
  if (!window.__lab.held) document.querySelector("#lab-pause").click();
  return window.__lab.held;
});
const choosePolicy = (page, view, policy) => page.locator(`#${view}-policy button[data-value="${policy === "editable" ? "rl" : policy}"]`).click();
const chooseEnvironment = (page, view, env) => page.locator(`#${view}-env`).selectOption(env);
const getState = (page, view = "lab") => page.evaluate((view) => {
  const owner = view === "lab" ? window.__lab : window.__map;
  const editor = owner.policyEditor;
  return {
    env: editor.env,
    policy: owner.policy,
    runtimePolicy: editor.runtimePolicy(),
    edited: editor.isNetworkEdited(),
    heuristic: Array.from(owner.swarm.heuristicValues()),
    weights: Array.from(owner.swarm.editableWeights()),
    steps: owner.swarm.totalSteps(),
    action: Array.from(owner.swarm.lastTransition(0) ?? []).slice(4),
    share: editor.state(),
    summary: editor.summary.textContent,
  };
}, view);
const frame = (page) => page.evaluate(() => new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve))));

export async function openPolicyDetails(page, view = "lab") {
  const details = page.locator(`#${view}-policy-details`);
  if (!await details.evaluate((element) => element.open)) await details.locator("summary").click();
  return details.evaluate((element) => element.open);
}

export async function runPolicyEditorGate({ page, check, capture }) {
  page.setDefaultTimeout(WAIT_MS);
  page.setDefaultNavigationTimeout(WAIT_MS);
  try {
  await waitReady(page);
  const record = async (name, action) => {
    try {
      const result = await action();
      check(name, result?.ok ?? Boolean(result), result?.detail ?? "");
    } catch (error) {
      check(name, false, error?.stack ?? String(error));
    }
  };
  const openLab = async (env, policy = "rl") => {
    await page.evaluate(({ env, policy }) => {
      const lab = window.__lab;
      if (lab.held) document.querySelector("#lab-pause").click();
      lab.select(env);
    }, { env, policy });
    await page.waitForFunction((env) => {
      const lab = window.__lab;
      const editor = lab?.policyEditor;
      return lab?.env === env && lab.swarm && editor?.swarm === lab.swarm
        && editor.env === env && editor.meta?.network?.env === env && editor.meta?.heuristic?.env === env;
    }, env, { timeout: WAIT_MS });
    if (policy !== "rl") await choosePolicy(page, "lab", policy);
    else if (!await page.locator("#lab-policy button[data-value=rl]").count()) {
      await choosePolicy(page, "lab", "editable");
    } else await choosePolicy(page, "lab", "rl");
    if (!await openPolicyDetails(page, "lab")) throw new Error("Lab policy controls did not open from their summary");
    await pauseLab(page);
    await frame(page);
  };
  const graphPage = (view = "lab") => page.locator(`#${view}-policy-editor .policy-editor__page`);
  const hitPoint = async (slider) => {
    await slider.scrollIntoViewIfNeeded();
    await frame(page);
    return slider.evaluate((group) => {
      const path = group.querySelector(".network-graph__edge-hit");
      const point = path.getPointAtLength(path.getTotalLength() * 0.25);
      const screen = new DOMPoint(point.x, point.y).matrixTransform(path.getScreenCTM());
      if (screen.x < 0 || screen.x >= innerWidth || screen.y < 0 || screen.y >= innerHeight) {
        throw new Error(`SVG hit point outside viewport: ${screen.x}, ${screen.y}`);
      }
      const hit = document.elementFromPoint(screen.x, screen.y)?.closest(".network-graph__connection");
      if (hit !== group) throw new Error("SVG hit point resolves to another element, not the selected connection");
      return { x: screen.x, y: screen.y };
    });
  };
  const watchPointerCapture = (slider) => slider.evaluate((element) => {
    element.addEventListener("pointerdown", (event) => {
      window.__policyGraphCapture = { element, pointerId: event.pointerId };
    }, { once: true });
  });
  const pointerIsCaptured = (slider) => slider.evaluate((element) => {
    const capture = window.__policyGraphCapture;
    return capture?.element === element && element.hasPointerCapture(capture.pointerId);
  });
  const withMouseDown = async (action) => {
    try {
      await page.mouse.down();
      return await action();
    } finally {
      await page.mouse.up();
    }
  };

  await record("policy editor: heuristic numeric input commits to active WASM immediately", async () => {
    await openLab("pendulum", "heuristic");
    const before = await getState(page);
    const input = page.locator("#lab-policy-editor .policy-editor__number").first();
    const current = await input.inputValue();
    await input.fill(String(Number(current) + 0.05));
    await input.dispatchEvent("input");
    const committed = await getState(page);
    await input.fill("");
    await input.dispatchEvent("input");
    const invalid = await page.evaluate(() => ({
      heuristic: Array.from(window.__lab.swarm.heuristicValues()),
      share: window.__lab.policyEditor.state(),
      focused: document.activeElement === document.querySelector("#lab-policy-editor .policy-editor__number"),
      valid: document.querySelector("#lab-policy-editor .policy-editor__number").validity.valid,
    }));
    const detailsOpen = await page.locator("#lab-policy-details").evaluate((element) => element.open);
    return { ok: committed.heuristic.some((v, i) => v !== before.heuristic[i]) && committed.share !== before.share
        && invalid.heuristic.every((v, i) => v === committed.heuristic[i]) && invalid.share === committed.share
        && invalid.focused && !invalid.valid && detailsOpen,
      detail: `bridge ${before.heuristic[0]} → ${committed.heuristic[0]}; share changed=${committed.share !== before.share}; invalid value preserved bridge/focus=${invalid.focused}; details open=${detailsOpen}` };
  });

  await record("policy editor: network edit updates real WASM copy, runtime identity, and inference", async () => {
    await openLab("pendulum", "rl");
    const editor = page.locator("#lab-policy-editor");
    const before = await getState(page);
    const baseline = await page.evaluate(() => {
      const lab = window.__lab;
      lab.swarm.reset();
      lab.swarm.step("rl", new Float32Array(), 1);
      return {
        action: Array.from(lab.swarm.lastTransition(0) ?? []).slice(4),
        lanes: lab.swarm.lanes(),
      };
    });
    const baselineAction = baseline.action;
    const meta = await page.evaluate(() => window.__lab.policyEditor.meta.network);
    const finalLayer = meta.layers.at(-1);
    // Pendulum's head is `[mean | log_std]` under `tanh_mean`: a saturated mean bias with zero
    // incoming weights drives the action to the bound opposite the trained one.
    const [low, high] = await page.evaluate(() => Array.from(window.__lab.swarm.actionBounds()).slice(0, 2));
    const desired = baselineAction[0] > (low + high) / 2 ? low : high;
    await editor.locator(".policy-editor__layer").selectOption(String(meta.layers.length - 1));
    const neuron = editor.locator(".policy-editor__neuron");
    await neuron.selectOption("0");
    for (let i = 0; i < finalLayer.input; i += 1) {
      const weight = editor.locator('input[data-network-control="weight"]').nth(i);
      await weight.fill("0");
      await weight.dispatchEvent("input");
    }
    const mean = editor.locator(`input[data-network-control="bias"][data-weight-index="${finalLayer.bias_offset}"]`);
    await mean.fill(desired === high ? "100" : "-100");
    await mean.dispatchEvent("input");
    await page.evaluate(() => {
      const lab = window.__lab;
      lab.swarm.reset();
      lab.swarm.step(lab.policyEditor.runtimePolicy(), new Float32Array(), 1);
    });
    const after = await getState(page);
    return { ok: after.edited && after.runtimePolicy === "editable"
        && after.weights.some((v, i) => v !== before.weights[i])
        && after.action.length > 0 && after.steps === baseline.lanes && Math.abs(after.action[0] - desired) < 1e-6
        && after.action[0] !== baselineAction[0],
      detail: `runtime=${after.runtimePolicy}; lanes=${baseline.lanes}; changed weights=${after.weights.filter((v, i) => v !== before.weights[i]).length}; baseline action=${baselineAction.join(",")}; edited action=${after.action.join(",")}` };
  });

  await record("policy editor: graph keyboard changes a weight and sign/zero text stay explicit", async () => {
    await openLab("pendulum", "editable");
    const target = page.locator('#lab-policy-editor [role="slider"][data-network-control="weight"]').first();
    const index = Number(await target.getAttribute("data-weight-index"));
    const before = await getState(page);
    await target.focus();
    await target.press("ArrowUp");
    let after = await getState(page);
    if (after.weights[index] === before.weights[index]) {
      await target.press("ArrowDown");
      after = await getState(page);
    }
    const sign = await target.locator(".network-graph__edge-value").textContent();
    const edgeWidth = Number(await target.locator(".network-graph__edge-line").getAttribute("stroke-width"));
    const connectionClass = await target.getAttribute("class");
    const semantic = await target.getAttribute("aria-valuetext");
    const topology = await page.evaluate(() => {
      const root = document.querySelector("#lab-policy-editor .network-graph");
      const layers = [...root.querySelectorAll("svg.network-graph__mini")];
      const diagram = root.querySelector("svg.network-graph__diagram");
      return {
        layers: layers.length,
        groupedNodes: layers.every((svg) => svg.querySelectorAll("circle.network-graph__mini-node").length === 6),
        groupedEdges: layers.every((svg) => svg.querySelectorAll("path.network-graph__mini-edge").length === 9),
        inputNodes: diagram.querySelectorAll(".network-graph__node.is-input").length,
        biasNodes: diagram.querySelectorAll(".network-graph__node.is-bias").length,
        outputNodes: diagram.querySelectorAll(".network-graph__node.is-output").length,
        connections: diagram.querySelectorAll(".network-graph__connection[role=slider]").length,
        weights: diagram.querySelectorAll(".network-graph__connection[data-network-control=weight]").length,
      };
    });
    const exact = page.locator(`#lab-policy-editor input[data-network-control="weight"][data-weight-index="${index}"]`);
    await exact.fill("-1");
    await exact.dispatchEvent("input");
    const negativeSlider = page.locator(`#lab-policy-editor [role="slider"][data-network-control="weight"][data-weight-index="${index}"]`);
    const negativeValue = (await getState(page)).weights[index];
    const negativeText = await negativeSlider.locator(".network-graph__edge-value").textContent();
    const negativeClass = await negativeSlider.getAttribute("class");
    const negativeWidth = Number(await negativeSlider.locator(".network-graph__edge-line").getAttribute("stroke-width"));
    await exact.fill("0");
    await exact.dispatchEvent("input");
    const zeroSlider = page.locator(`#lab-policy-editor [role="slider"][data-network-control="weight"][data-weight-index="${index}"]`);
    const zeroText = await zeroSlider.locator(".network-graph__edge-value").textContent();
    const zeroClass = await zeroSlider.getAttribute("class");
    const zeroWidth = Number(await zeroSlider.locator(".network-graph__edge-line").getAttribute("stroke-width"));
    return { ok: after.weights[index] !== before.weights[index] && after.edited
        && (semantic.includes("positive") || semantic.includes("negative") || semantic.includes("zero"))
        && sign.trim() !== "" && edgeWidth > 0 && /is-(positive|negative|zero)/.test(connectionClass)
        && negativeValue === -1 && negativeText.trim().startsWith("-") && negativeClass.includes("is-negative")
        && negativeWidth > zeroWidth
        && topology.layers >= 1 && topology.groupedNodes && topology.groupedEdges
        && topology.inputNodes <= 16 && topology.inputNodes > 0
        && topology.biasNodes === 1 && topology.outputNodes === 1
        && topology.connections === topology.weights + 1
        && zeroText.trim() === "0" && zeroClass.includes("is-zero") && zeroWidth > 0,
      detail: `weight[${index}] ${before.weights[index]} → ${after.weights[index]}; ${semantic}; edge width=${edgeWidth}; text=${sign.trim()}; negative=${negativeText}/${negativeWidth}; zero=${zeroText}/${zeroWidth}; topology=${JSON.stringify(topology)}` };
  });

  await record("policy editor: invalid intermediate number preserves applied weights, share, and focus", async () => {
    await openLab("pendulum", "editable");
    const target = page.locator("#lab-policy-editor input[data-network-control=weight]").first();
    const before = await getState(page);
    await target.fill("");
    await target.dispatchEvent("input");
    const observed = await page.evaluate(() => ({
      weights: Array.from(window.__lab.swarm.editableWeights()),
      share: window.__lab.policyEditor.state(),
      focused: document.activeElement?.matches("#lab-policy-editor input[data-network-control=weight]"),
      valid: window.__lab.policyEditor.graph.validInputs(false),
    }));
    await page.locator("#lab-policy-editor button.policy-editor__restore").click();
    const restored = await page.evaluate(() => ({
      valid: window.__lab.policyEditor.graph.validInputs(false),
      inputValid: document.querySelector("#lab-policy-editor input[data-network-control=weight]").validity.valid,
      page: document.querySelector("#lab-policy-editor .policy-editor__layer").value,
    }));
    const layerSelect = page.locator("#lab-policy-editor .policy-editor__layer");
    await layerSelect.selectOption("1");
    const navigated = await layerSelect.inputValue();
    return { ok: observed.weights.every((v, i) => v === before.weights[i]) && observed.share === before.share
        && observed.focused && !observed.valid && restored.valid && restored.inputValid && navigated === "1",
      detail: `bridge/share preserved; focus=${observed.focused}; invalid=${!observed.valid}; restore valid=${restored.valid}; layer navigation=${navigated}` };
  });

  await record("policy editor: pointer cancel and Escape revert; pointer release outside commits", async () => {
    await openLab("pendulum", "editable");
    const slider = page.locator('#lab-policy-editor [role="slider"][data-network-control="weight"]').first();
    const index = Number(await slider.getAttribute("data-weight-index"));
    const start = await getState(page);
    const point = await hitPoint(slider);
    await watchPointerCapture(slider);
    await page.mouse.move(point.x, point.y);
    const { captured, drag } = await withMouseDown(async () => {
      const captured = await pointerIsCaptured(slider);
      await page.mouse.move(point.x, point.y + 24, { steps: 3 });
      await frame(page);
      let drag = await getState(page);
      if (drag.weights[index] === start.weights[index]) {
        await page.mouse.move(point.x, point.y - 32, { steps: 3 });
        await frame(page);
        drag = await getState(page);
      }
      return { captured, drag };
    });
    await frame(page);
    const outside = await getState(page);
    const committed = drag.weights[index] !== start.weights[index] && outside.weights[index] === drag.weights[index];
    await slider.focus();
    const beforeCancel = await getState(page);
    const cancelPoint = await hitPoint(slider);
    await watchPointerCapture(slider);
    await page.mouse.move(cancelPoint.x, cancelPoint.y);
    const { cancelCaptured, cancelPreview } = await withMouseDown(async () => {
      const cancelCaptured = await pointerIsCaptured(slider);
      if (!cancelCaptured) throw new Error("pointercancel case did not capture the selected SVG connection");
      await page.mouse.move(cancelPoint.x, cancelPoint.y - 28, { steps: 2 });
      await frame(page);
      let cancelPreview = await getState(page);
      if (cancelPreview.weights[index] === beforeCancel.weights[index]) {
        await page.mouse.move(cancelPoint.x, cancelPoint.y + 32, { steps: 2 });
        await frame(page);
        cancelPreview = await getState(page);
      }
      await page.evaluate((index) => {
        const node = document.querySelector(`#lab-policy-editor [role=slider][data-network-control=weight][data-weight-index="${index}"]`);
        node.dispatchEvent(new PointerEvent("pointercancel", {
          bubbles: true, pointerId: window.__policyGraphCapture.pointerId, pointerType: "mouse",
        }));
      }, index);
      return { cancelCaptured, cancelPreview };
    });
    const cancelled = await getState(page);
    const cancelRestored = cancelPreview.weights[index] !== beforeCancel.weights[index]
      && cancelled.weights[index] === beforeCancel.weights[index];
    const escapePoint = await hitPoint(slider);
    await watchPointerCapture(slider);
    await page.mouse.move(escapePoint.x, escapePoint.y);
    const { escapeCaptured, escapePreview } = await withMouseDown(async () => {
      const escapeCaptured = await pointerIsCaptured(slider);
      if (!escapeCaptured) throw new Error("Escape case did not capture the selected SVG connection");
      await page.mouse.move(escapePoint.x, escapePoint.y - 28, { steps: 2 });
      await frame(page);
      let escapePreview = await getState(page);
      if (escapePreview.weights[index] === cancelled.weights[index]) {
        await page.mouse.move(escapePoint.x, escapePoint.y + 32, { steps: 2 });
        await frame(page);
        escapePreview = await getState(page);
      }
      await page.keyboard.press("Escape");
      return { escapeCaptured, escapePreview };
    });
    const escaped = await getState(page);
    const escapeRestored = escapePreview.weights[index] !== cancelled.weights[index]
      && escaped.weights[index] === cancelled.weights[index];
    const touchPoint = await hitPoint(slider);
    const { x, y } = touchPoint;
    const beforeTouch = await getState(page);
    const cdp = await page.context().newCDPSession(page);
    let touchEnabled = false;
    let touchStarted = false;
    let touchPreview = beforeTouch;
    let afterTouch;
    try {
      await cdp.send("Emulation.setTouchEmulationEnabled", { enabled: true });
      touchEnabled = true;
      await cdp.send("Input.dispatchTouchEvent", { type: "touchStart", touchPoints: [{ x, y, id: 1 }] });
      touchStarted = true;
      await cdp.send("Input.dispatchTouchEvent", { type: "touchMove", touchPoints: [{ x, y: y - 24, id: 1 }] });
      await frame(page);
      touchPreview = await getState(page);
      if (touchPreview.weights[index] === beforeTouch.weights[index]) {
        await cdp.send("Input.dispatchTouchEvent", { type: "touchMove", touchPoints: [{ x, y: y + 32, id: 1 }] });
        await frame(page);
        touchPreview = await getState(page);
      }
      await cdp.send("Input.dispatchTouchEvent", { type: "touchCancel", touchPoints: [] });
      touchStarted = false;
      await waitFor(page, ({ index, weight }) =>
        window.__lab.swarm.editableWeights()[index] === weight,
      { index, weight: beforeTouch.weights[index] });
      afterTouch = await getState(page);
    } finally {
      try {
        if (touchStarted) await cdp.send("Input.dispatchTouchEvent", { type: "touchCancel", touchPoints: [] });
      } finally {
        try {
          if (touchEnabled) await cdp.send("Emulation.setTouchEmulationEnabled", { enabled: false });
        } finally {
          await cdp.detach();
        }
      }
    }
    const touchRestored = touchPreview.weights[index] !== beforeTouch.weights[index]
      && afterTouch?.weights[index] === beforeTouch.weights[index];
    const meta = await page.evaluate(() => window.__lab.policyEditor.meta.network);
    await page.locator("#lab-policy-editor .policy-editor__layer").selectOption(String(meta.layers.length - 1));
    await page.locator("#lab-policy-editor .policy-editor__neuron").selectOption("0");
    const biasIndex = meta.layers.at(-1).bias_offset;
    const biasSlider = page.locator(`#lab-policy-editor [role="slider"][data-network-control="bias"][data-weight-index="${biasIndex}"]`);
    const biasBefore = await getState(page);
    const biasPoint = await hitPoint(biasSlider);
    await watchPointerCapture(biasSlider);
    await page.mouse.move(biasPoint.x, biasPoint.y);
    const { biasCaptured, biasPreview } = await withMouseDown(async () => {
      const biasCaptured = await pointerIsCaptured(biasSlider);
      await page.mouse.move(biasPoint.x, biasPoint.y + 24, { steps: 3 });
      await frame(page);
      let biasPreview = await getState(page);
      if (biasPreview.weights[biasIndex] === biasBefore.weights[biasIndex]) {
        await page.mouse.move(biasPoint.x, biasPoint.y - 32, { steps: 3 });
        await frame(page);
        biasPreview = await getState(page);
      }
      return { biasCaptured, biasPreview };
    });
    const biasCommitted = biasCaptured && biasPreview.weights[biasIndex] !== biasBefore.weights[biasIndex]
      && (await getState(page)).weights[biasIndex] === biasPreview.weights[biasIndex];
    const defaults = await page.evaluate(() => Array.from(window.__lab.policyEditor.defaults.weights));
    const restorePoint = await hitPoint(slider);
    await watchPointerCapture(slider);
    await page.mouse.move(restorePoint.x, restorePoint.y);
    await withMouseDown(async () => {
      await page.mouse.move(restorePoint.x, restorePoint.y - 25, { steps: 2 });
      await page.evaluate(() => window.__lab.policyEditor.restoreDefaults());
    });
    const afterRestore = await getState(page);
    const restoreCancelledGesture = afterRestore.weights.every((v, i) => v === defaults[i]);
    return { ok: captured && committed && biasCommitted && cancelRestored && escapeRestored && touchRestored && restoreCancelledGesture,
      detail: `weight pointer captured=${captured}; outside-up committed=${committed}; bias pointer captured=${biasCaptured} and committed=${biasCommitted}; pointercancel restored=${cancelRestored}; Escape restored=${escapeRestored}; touchcancel restored=${touchRestored} (weight ${beforeTouch.weights[index]} → ${touchPreview.weights[index]} → ${afterTouch?.weights[index]}); restore canceled gesture=${restoreCancelledGesture}` };
  });

  await record("policy editor: blank SVG permits native touch pan without changing weights", async () => {
    await openLab("pendulum", "editable");
    const diagram = page.locator("#lab-policy-editor svg.network-graph__diagram");
    const originalScroll = await page.evaluate(() => ({
      top: document.scrollingElement.scrollTop,
      behavior: document.documentElement.style.scrollBehavior,
    }));
    let cdp;
    let touchEnabled = false;
    let touchStarted = false;
    let before;
    let after;
    let beforeScroll;
    let afterScroll;
    let point;
    let scrollObserved = false;
    try {
      await page.evaluate(() => { document.documentElement.style.scrollBehavior = "auto"; });
      cdp = await page.context().newCDPSession(page);
      await diagram.scrollIntoViewIfNeeded();
      await frame(page);
      await frame(page);
      point = await diagram.evaluate((svg) => {
        const box = svg.viewBox.baseVal;
        const screen = new DOMPoint(box.x + box.width * 0.985, box.y + box.height * 0.5)
          .matrixTransform(svg.getScreenCTM());
        const target = document.elementFromPoint(screen.x, screen.y);
        return {
          x: screen.x,
          y: screen.y,
          hitSvg: target === svg,
          inViewport: screen.x >= 0 && screen.x < innerWidth && screen.y >= 0 && screen.y < innerHeight,
        };
      });
      before = await getState(page);
      beforeScroll = await page.evaluate(() => document.scrollingElement.scrollTop);
      const direction = await page.evaluate(() => {
        const node = document.scrollingElement;
        return node.scrollTop < node.scrollHeight - innerHeight - 2 ? -1 : 1;
      });
      if (!point.hitSvg || !point.inViewport) throw new Error(`blank SVG point missed: ${JSON.stringify(point)}`);
      await cdp.send("Emulation.setTouchEmulationEnabled", { enabled: true });
      touchEnabled = true;
      await cdp.send("Input.dispatchTouchEvent", { type: "touchStart", touchPoints: [{ x: point.x, y: point.y, id: 2 }] });
      touchStarted = true;
      for (const fraction of [0.25, 0.55, 1]) {
        await cdp.send("Input.dispatchTouchEvent", {
          type: "touchMove",
          touchPoints: [{ x: point.x, y: point.y + direction * 90 * fraction, id: 2 }],
        });
      }
      scrollObserved = await page.waitForFunction((initial) => document.scrollingElement.scrollTop !== initial,
        beforeScroll, { timeout: 2_000 }).then(() => true, () => false);
      afterScroll = await page.evaluate(() => document.scrollingElement.scrollTop);
      await cdp.send("Input.dispatchTouchEvent", { type: "touchEnd", touchPoints: [] });
      touchStarted = false;
      await frame(page);
      after = await getState(page);
    } finally {
      try {
        if (touchStarted) await cdp.send("Input.dispatchTouchEvent", { type: "touchCancel", touchPoints: [] });
      } finally {
        try {
          if (touchEnabled) await cdp.send("Emulation.setTouchEmulationEnabled", { enabled: false });
        } finally {
          try {
            if (cdp) await cdp.detach();
          } finally {
            await page.evaluate(({ top, behavior }) => {
              document.documentElement.style.scrollBehavior = "auto";
              window.scrollTo({ top, behavior: "instant" });
              document.documentElement.style.scrollBehavior = behavior;
            }, originalScroll);
            await frame(page);
          }
        }
      }
    }
    const unchanged = before && after && after.weights.every((value, i) => value === before.weights[i]);
    const delta = afterScroll - beforeScroll;
    return { ok: scrollObserved && delta !== 0 && unchanged,
      detail: `blank SVG hit=${point?.hitSvg}; scroll ${beforeScroll} → ${afterScroll} (delta=${delta}, observed=${scrollObserved}); all ${before?.weights.length} bridge weights unchanged=${unchanged}` };
  });

  await record("policy editor: restore returns network to immutable baseline", async () => {
    await openLab("pendulum", "rl");
    const editor = page.locator("#lab-policy-editor");
    const baseline = await page.evaluate(() => Array.from(window.__lab.policyEditor.defaults.weights));
    const index = Number(await editor.locator("[data-network-control=weight]").first().getAttribute("data-weight-index"));
    const input = editor.locator(`input[data-network-control=weight][data-weight-index="${index}"]`);
    await input.fill("99");
    await input.dispatchEvent("input");
    await editor.locator("button.policy-editor__restore").click();
    const restored = await getState(page);
    return { ok: restored.weights.every((v, i) => v === baseline[i]) && restored.runtimePolicy === "rl" && !restored.edited,
      detail: `all ${baseline.length} bridge values match defaults; runtime=${restored.runtimePolicy}` };
  });

  await record("policy editor: both-vector import is immediate and atomic", async () => {
    await openLab("pendulum", "editable");
    const original = await getState(page);
    const payload = await page.evaluate(() => {
      const editor = window.__lab.policyEditor;
      return { version: 1, env: editor.env, heuristic: Array.from(editor.applied.heuristic),
        network: { model: editor.meta.network.model, weights: Array.from(editor.applied.weights) } };
    });
    // Move the first heuristic coefficient inward so the import stays inside its domain, whatever
    // earlier cases left it at.
    const firstMax = await page.evaluate(() => JSON.parse(window.__lab.swarm.heuristicInfo()).parameters[0].max);
    payload.heuristic[0] = Math.fround(payload.heuristic[0] + (payload.heuristic[0] + 0.05 <= firstMax ? 0.05 : -0.05));
    payload.network.weights[0] = Math.fround(payload.network.weights[0] + 0.25);
    await page.evaluate((payload) => {
      window.__lab.policyEditor.importFile(new File([JSON.stringify(payload)], "policy.json", { type: "application/json" }));
    }, payload);
    await waitFor(page, (expected) => window.__lab.swarm.heuristicValues()[0] === expected.heuristic
      && window.__lab.swarm.editableWeights()[0] === expected.weight,
    { heuristic: payload.heuristic[0], weight: payload.network.weights[0] });
    const imported = await getState(page);
    const okImport = imported.heuristic[0] === payload.heuristic[0] && imported.weights[0] === payload.network.weights[0]
      && imported.share !== original.share;
    const invalidPayload = structuredClone(payload);
    invalidPayload.heuristic[0] = Number.NaN;
    await page.evaluate((invalid) => {
      window.__lab.policyEditor.importFile(new File([JSON.stringify(invalid)], "invalid.json", { type: "application/json" }));
    }, invalidPayload);
    await waitFor(page, () => document.querySelector("#lab-policy-notice").textContent.includes("Import rejected"));
    const afterInvalid = await getState(page);
    return { ok: okImport && afterInvalid.heuristic[0] === imported.heuristic[0]
        && afterInvalid.weights.every((v, i) => v === imported.weights[i]),
      detail: `heuristic and network committed together=${okImport}; invalid import preserved both vectors` };
  });

  await record("policy editor: completed import cancels an active graph gesture", async () => {
    await openLab("pendulum", "editable");
    const target = page.locator('#lab-policy-editor [role="slider"][data-network-control="weight"]').first();
    const index = Number(await target.getAttribute("data-weight-index"));
    const point = await hitPoint(target);
    const payload = await page.evaluate((index) => {
      const editor = window.__lab.policyEditor;
      const weights = Array.from(editor.applied.weights);
      weights[index] = Math.fround(weights[index] + 0.5);
      return { version: 1, env: editor.env, heuristic: Array.from(editor.applied.heuristic),
        network: { model: editor.meta.network.model, weights } };
    }, index);
    await watchPointerCapture(target);
    await page.mouse.move(point.x, point.y);
    const captured = await withMouseDown(async () => {
      const captured = await pointerIsCaptured(target);
      await page.mouse.move(point.x, point.y - 18, { steps: 2 });
      await page.evaluate(async (payload) => {
        await window.__lab.policyEditor.importFile(new File([JSON.stringify(payload)], "gesture-import.json", { type: "application/json" }));
      }, payload);
      return captured;
    });
    const after = await getState(page);
    const gestureActive = await page.evaluate(() => Boolean(window.__lab.policyEditor.graph.gesture));
    return { ok: captured && after.weights[index] === payload.network.weights[index] && !gestureActive,
      detail: `pointer captured=${captured}; imported weight=${after.weights[index]}; gesture active after import/up=${gestureActive}` };
  });

  await record("policy editor: stale async import is rejected after invalid intermediate input", async () => {
    await openLab("pendulum", "editable");
    const before = await getState(page);
    const payload = await page.evaluate(() => {
      const editor = window.__lab.policyEditor;
      return { version: 1, env: editor.env, heuristic: Array.from(editor.applied.heuristic),
        network: { model: editor.meta.network.model, weights: Array.from(editor.applied.weights) } };
    });
    payload.network.weights[0] = Math.fround(payload.network.weights[0] + 0.5);
    await page.evaluate((payload) => {
      let release;
      const file = { size: 1, text: () => new Promise((resolve) => { release = resolve; }) };
      window.__policyImportPromise = window.__lab.policyEditor.importFile(file);
      window.__policyImportRelease = () => release(JSON.stringify(payload));
      return true;
    }, payload);
    const input = page.locator("#lab-policy-editor input[data-network-control=weight]").first();
    await input.fill("");
    await input.dispatchEvent("input");
    await page.evaluate(() => window.__policyImportRelease());
    await page.evaluate(() => window.__policyImportPromise);
    const after = await getState(page);
    const inputInvalidated = after.weights.every((v, i) => v === before.weights[i]) && after.share === before.share;
    await page.evaluate(() => {
      let release;
      const file = { size: 1, text: () => new Promise((resolve) => { release = resolve; }) };
      window.__policyImportPromise = window.__lab.policyEditor.importFile(file);
      window.__policyImportRelease = () => release(JSON.stringify({
        version: 1, env: window.__lab.policyEditor.env,
        heuristic: Array.from(window.__lab.policyEditor.applied.heuristic),
        network: { model: window.__lab.policyEditor.meta.network.model,
          weights: Array.from(window.__lab.policyEditor.applied.weights).map((value, i) => i === 0 ? value + 0.5 : value) },
      }));
    });
    await page.locator("#lab-policy-editor button.policy-editor__restore").click();
    const restored = await getState(page);
    await page.evaluate(() => window.__policyImportRelease());
    await page.evaluate(() => window.__policyImportPromise);
    const afterRestore = await getState(page);
    const restoreInvalidated = afterRestore.weights.every((v, i) => v === restored.weights[i]);
    return { ok: inputInvalidated && restoreInvalidated,
      detail: `invalid input invalidated stale import=${inputInvalidated}; restore invalidated pending import=${restoreInvalidated}` };
  });

  await record("policy editor: untrained networks are labeled and start editable", async () => {
    await openLab("mountaincar", "rl");
    const state = await getState(page);
    const labels = await page.locator("#lab-policy-editor .policy-editor__summary").textContent().catch(() => "");
    const trained = await page.evaluate(() => window.__lab.policyEditor.meta.network.source);
    return { ok: trained === "untrained" && state.runtimePolicy === "editable" && /untrained/i.test(state.summary || labels),
      detail: `source=${trained}; runtime=${state.runtimePolicy}; label=${state.summary || labels}` };
  });

  await record("policy editor: Taxi page 2 clamps on Pendulum in Lab and map", async () => {
    await openLab("taxi", "rl");
    await page.locator("#lab-policy-editor .policy-editor__pager button").nth(1).click();
    const taxiPage = await graphPage().textContent();
    const taxiPageWeightCount = await page.locator("#lab-policy-editor input[data-network-control=weight]").count();
    const taxiDiagram = await page.evaluate(() => {
      const diagram = document.querySelector("#lab-policy-editor svg.network-graph__diagram");
      return {
        inputNodes: diagram.querySelectorAll(".network-graph__node.is-input").length,
        biasNodes: diagram.querySelectorAll(".network-graph__node.is-bias").length,
        outputNodes: diagram.querySelectorAll(".network-graph__node.is-output").length,
        connections: diagram.querySelectorAll(".network-graph__connection[role=slider]").length,
      };
    });
    for (let pageNumber = 2; pageNumber < 32; pageNumber += 1) {
      await page.locator("#lab-policy-editor .policy-editor__pager button").nth(1).click();
    }
    const taxiLastPage = await graphPage().textContent();
    await chooseEnvironment(page, "lab", "pendulum");
    await waitFor(page, () => window.__lab.policyEditor?.env === "pendulum"
      && window.__lab.policyEditor.swarm === window.__lab.swarm
      && window.__lab.policyEditor.meta?.network?.env === "pendulum" && window.__lab.policyEditor.graph?.info);
    const labClamped = await graphPage().textContent();
    await page.locator("#map-env").selectOption("taxi");
    await waitFor(page, () => window.__map.env === "taxi" && window.__map.policyEditor?.env === "taxi"
      && window.__map.policyEditor.swarm === window.__map.swarm
      && window.__map.policyEditor.meta?.network?.env === "taxi");
    await choosePolicy(page, "map", "rl");
    await waitFor(page, () => window.__map.policyEditor?.graph?.info);
    const mapDetailsOpened = await openPolicyDetails(page, "map");
    await page.locator("#map-policy-editor .policy-editor__pager button").nth(1).click();
    const mapTaxi = await graphPage("map").textContent();
    await chooseEnvironment(page, "map", "pendulum");
    await waitFor(page, () => window.__map.env === "pendulum" && window.__map.policyEditor?.env === "pendulum"
      && window.__map.policyEditor.swarm === window.__map.swarm
      && window.__map.policyEditor.meta?.network?.env === "pendulum" && window.__map.policyEditor.graph?.info);
    const mapClamped = await graphPage("map").textContent();
    return { ok: taxiPage.includes("of 500") && taxiPageWeightCount === 16
        && taxiDiagram.inputNodes === 16 && taxiDiagram.biasNodes === 1
        && taxiDiagram.outputNodes === 1 && taxiDiagram.connections === 17
        && taxiLastPage.includes("Incoming weights 497–500 of 500")
        && labClamped.includes("of 3")
        && !labClamped.includes("Incoming weights 33–32") && mapTaxi.includes("of 500")
        && mapClamped.includes("of 3") && !mapClamped.includes("Incoming weights 33–32") && mapDetailsOpened,
      detail: `Lab Taxi=${taxiPage} (${taxiPageWeightCount} fields, ${JSON.stringify(taxiDiagram)}); last=${taxiLastPage}; Pendulum=${labClamped}; map Taxi=${mapTaxi}; Pendulum=${mapClamped}; map details opened=${mapDetailsOpened}` };
  });

  await record("policy editor: environment caches are per-view and legacy editable link migrates", async () => {
    await openLab("taxi", "rl");
    const taxiIndex = Number(await page.locator("#lab-policy-editor [data-network-control=weight]").first().getAttribute("data-weight-index"));
    const taxiInput = page.locator(`#lab-policy-editor input[data-network-control=weight][data-weight-index="${taxiIndex}"]`);
    const taxiBefore = Number(await taxiInput.inputValue());
    await taxiInput.fill(String(taxiBefore + 0.25));
    await taxiInput.dispatchEvent("input");
    const taxiChanged = await getState(page);
    await chooseEnvironment(page, "lab", "pendulum");
    await chooseEnvironment(page, "lab", "taxi");
    const taxiRestored = await getState(page);
    await page.locator("#map-env").selectOption("taxi");
    await waitFor(page, () => window.__map.env === "taxi" && window.__map.policyEditor?.env === "taxi"
      && window.__map.policyEditor.swarm === window.__map.swarm
      && window.__map.policyEditor.meta?.network?.env === "taxi");
    await choosePolicy(page, "map", "rl");
    await waitFor(page, () => window.__map.policyEditor?.graph?.info);
    const map = await getState(page, "map");
    const envCache = taxiRestored.weights[taxiIndex] === taxiChanged.weights[taxiIndex]
      && map.weights[taxiIndex] !== taxiChanged.weights[taxiIndex];
    await chooseEnvironment(page, "lab", "pendulum");
    await waitFor(page, () => window.__lab.env === "pendulum" && window.__lab.policyEditor?.env === "pendulum"
      && window.__lab.policyEditor.swarm === window.__lab.swarm
      && window.__lab.policyEditor.meta?.network?.env === "pendulum");
    await choosePolicy(page, "lab", "rl");
    const pendulumInput = page.locator("#lab-policy-editor input[data-network-control=weight]").first();
    await pendulumInput.fill(String(Number(await pendulumInput.inputValue()) + 0.5));
    await pendulumInput.dispatchEvent("input");
    const expectedWeight = (await getState(page)).weights[0];
    const encodedPolicyState = await page.evaluate(() => window.__lab.policyEditor.state());
    const base = new URL(page.url());
    base.hash = `#lab?env=pendulum&policy=editable&lanes=1&speed=1&pc=${encodeURIComponent(encodedPolicyState)}`;
    await page.goto(base.href);
    await waitReady(page);
    await waitFor(page, (value) => window.__lab.policyEditor?.env === "pendulum"
      && window.__lab.policyEditor.runtimePolicy() === "editable"
      && window.__lab.policyEditor.swarm === window.__lab.swarm
      && window.__lab.swarm.editableWeights()[0] === value, expectedWeight);
    const migrated = await page.evaluate(() => ({ env: window.__lab.env, policy: window.__lab.policy,
      runtime: window.__lab.policyEditor.runtimePolicy(), graph: Boolean(window.__lab.policyEditor.graph?.info),
      weight: window.__lab.swarm.editableWeights()[0] }));
    return { ok: envCache && migrated.env === "pendulum" && migrated.policy === "rl"
        && migrated.runtime === "editable" && migrated.graph && migrated.weight === expectedWeight,
      detail: `Lab env cache preserved=${envCache}; legacy editable URL=${JSON.stringify(migrated)}` };
  });

  await record("policy editor: mid-gesture environment change cancels old context", async () => {
    await openLab("pendulum", "rl");
    const pendulumBefore = await getState(page);
    await openLab("taxi", "rl");
    const slider = page.locator('#lab-policy-editor [role="slider"][data-network-control="weight"]').first();
    const index = Number(await slider.getAttribute("data-weight-index"));
    const taxiBefore = await getState(page);
    const point = await hitPoint(slider);
    await watchPointerCapture(slider);
    await page.mouse.move(point.x, point.y);
    let captured = false;
    let taxiDuringGesture;
    let switched = false;
    try {
      await page.mouse.down();
      captured = await pointerIsCaptured(slider);
      await page.mouse.move(point.x, point.y + 35, { steps: 2 });
      await frame(page);
      taxiDuringGesture = await getState(page);
      if (taxiDuringGesture.weights[index] === taxiBefore.weights[index]) {
        await page.mouse.move(point.x, point.y - 35, { steps: 2 });
        await frame(page);
        taxiDuringGesture = await getState(page);
      }
      await chooseEnvironment(page, "lab", "pendulum");
      await waitFor(page, () => window.__lab.env === "pendulum" && window.__lab.policyEditor?.env === "pendulum"
        && window.__lab.policyEditor.swarm === window.__lab.swarm
        && window.__lab.policyEditor.meta?.network?.env === "pendulum");
      switched = true;
    } finally {
      await page.mouse.up();
    }
    const pendulumAfter = await getState(page);
    const acceptedOnTaxi = taxiDuringGesture.weights[index] !== taxiBefore.weights[index];
    const pendulumUntouched = pendulumAfter.weights.every((value, i) => value === pendulumBefore.weights[i]);
    return { ok: captured && switched && acceptedOnTaxi && pendulumUntouched,
      detail: `captured=${captured}; switched=${switched}; Taxi WASM accepted edit=${acceptedOnTaxi}; Pendulum full-vector snapshot unchanged=${pendulumUntouched}` };
  });

  if (capture) {
    await page.evaluate(() => window.getSelection()?.removeAllRanges());
    await capture("policy-editor-graph-desktop", page);
    await page.locator("[data-demo-theme-toggle]").click();
    await page.evaluate(() => window.getSelection()?.removeAllRanges());
    await capture("policy-editor-graph-desktop-other-theme", page);
    await page.locator("[data-demo-theme-toggle]").click();
  }
  await record("policy editor: expanded graph fits viewport at desktop and phone widths", async () => {
    const results = [];
    for (const width of [1280, 390, 320]) {
      await page.setViewportSize({ width, height: width < 500 ? 844 : 900 });
      await frame(page);
      if (capture && width === 390) {
        await page.evaluate(() => window.getSelection()?.removeAllRanges());
        await capture("policy-editor-graph-mobile", page);
      }
      results.push(await page.evaluate(() => {
        const root = document.querySelector("#lab-policy-editor .network-graph");
        const rect = root.getBoundingClientRect();
        return rect.width > 0 && rect.right <= innerWidth + 1 && rect.left >= -1
          && root.scrollWidth <= root.clientWidth + 1;
      }));
    }
    return { ok: results.every(Boolean), detail: `viewport containment 1280/390/320=${results.join("/")}` };
  });
  await page.setViewportSize({ width: 1280, height: 900 });
  return { checks: "focused live policy editor", finalEnvironment: await page.evaluate(() => window.__lab.env) };
  } finally {
    page.setDefaultTimeout(30_000);
    page.setDefaultNavigationTimeout(30_000);
  }
}
