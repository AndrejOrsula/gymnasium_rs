// Headless browser check for a built demo site (web/build_site.sh output).
//
//   node web/check_site.mjs SITE_DIR [--evidence DIR] [--playwright MODULE] [--browser PATH]
//                                    [--social-card OUT.png]
//
// Serves SITE_DIR under /gymnasium_rs/ (the Pages project path, so absolute-path
// mistakes fail here), then drives Chromium through the landing page, the swarm
// lab and both Oniro playgrounds. It asserts on page state and painted pixels,
// not merely on load events, and writes screenshots plus report.json to the
// evidence directory. Software rendering in CI proves page behavior only; it is
// not GPU evidence, so the WebGPU page is only required to load without faults.
//
// --social-card captures the hero at 1200x630 in the page's deterministic `?still=` mode and
// writes OUT.png (web/site/assets/social-card.png is produced this way); no checks run.

import { createServer } from "node:http";
import { mkdir, readdir, readFile, stat, writeFile } from "node:fs/promises";
import { extname, join, normalize, resolve } from "node:path";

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
const BASE = "/gymnasium_rs/";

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
};

const failures = [];
const report = { site: siteDir, checks: [], console: {}, failures };
const check = (name, ok, detail = "") => {
  report.checks.push({ name, ok, detail });
  console.log(`${ok ? "PASS" : "FAIL"} ${name}${detail ? ` — ${detail}` : ""}`);
  if (!ok) failures.push(name);
};

const server = createServer(async (req, res) => {
  try {
    const url = new URL(req.url, "http://localhost");
    if (!url.pathname.startsWith(BASE)) {
      res.writeHead(404).end("outside the Pages base path");
      return;
    }
    let path = normalize(join(siteDir, decodeURIComponent(url.pathname.slice(BASE.length))));
    if (!path.startsWith(siteDir)) {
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
const browser = await chromium.launch({
  executablePath: browserPath,
  args: ["--enable-unsafe-swiftshader", "--ignore-gpu-blocklist", "--use-angle=swiftshader"],
});

function watch(page, label) {
  const log = [];
  report.console[label] = log;
  page.on("console", (m) => log.push(`${m.type()}: ${m.text()}`));
  page.on("pageerror", (e) => log.push(`pageerror: ${e.message}`));
  page.on("requestfailed", (r) => log.push(`requestfailed: ${r.url()} ${r.failure()?.errorText}`));
  page.on("response", (r) => {
    if (r.status() >= 400) log.push(`http ${r.status()}: ${r.url()}`);
  });
  return log;
}
// HTTP failures are recorded with their URL by the response listener, so the browser's URL-less
// "Failed to load resource" console duplicate is skipped; the root /favicon.ico lookup lies
// outside the Pages project path by design.
const faults = (log) =>
  log.filter(
    (l) => /^(pageerror|error|requestfailed|http [45])/.test(l) && !/favicon|^error: Failed to load resource/.test(l),
  );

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

if (socialCard) {
  const card = await browser.newPage({ viewport: { width: 1200, height: 630 }, deviceScaleFactor: 1 });
  await card.goto(origin + BASE + "?still=240", { waitUntil: "load" });
  await card.waitForFunction(() => window.__demoReady === true, null, { timeout: 30000 });
  await card.evaluate(() => document.fonts.ready);
  await card.screenshot({ path: resolve(socialCard), animations: "disabled", caret: "hide" });
  await browser.close();
  server.close();
  console.log(`wrote ${resolve(socialCard)}`);
  process.exit(0);
}

try {
  // ------------------------------------------------------------ landing page
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 1 });
  const log = watch(page, "landing");
  const response = await page.goto(origin + BASE, { waitUntil: "load" });
  check("landing page responds 200", response?.status() === 200, String(response?.status()));
  await page.waitForFunction(() => window.__demoReady === true, null, { timeout: 30000 });
  await page.waitForTimeout(2500);
  const envs = Number((await page.textContent("#stat-envs")).replace(/,/g, ""));
  check("hero wall hosts live environments", envs >= 12, `${envs} cells`);
  const steps1 = await page.textContent("#stat-steps");
  await page.waitForTimeout(1500);
  const steps2 = await page.textContent("#stat-steps");
  check("step counter advances", steps1 !== steps2, `${steps1} -> ${steps2}`);
  const wallPixels = await painted(page, "#wall");
  check("hero wall paints scenes", wallPixels > 20000, `${wallPixels} px`);
  const info = await page.textContent("#build-info");
  check("build info is shown", /Built from|Local build/.test(info), info.trim());
  // web/build_site.sh publishes the build date only with SHOW_BUILD_DATE=1.
  const built = (await (await page.request.get(origin + BASE + "build-info.json")).json()).built;
  check(
    "the build date appears only when enabled",
    built === null ? !/\d{4}-\d{2}-\d{2}/.test(info) : info.includes(built),
    `built=${JSON.stringify(built)}: ${info.trim()}`,
  );
  await page.screenshot({ path: join(evidence, "01-hero.png") });
  const kicksBefore = await page.evaluate(() => window.__wall.kicks());
  await page.mouse.click(180, 460);
  await page.waitForTimeout(350);
  const fxPixels = await painted(page, "#wall-fx");
  await page.screenshot({ path: join(evidence, "01b-shockwave.png") });
  await page.waitForTimeout(1500);
  const kicked = (await page.evaluate(() => window.__wall.kicks())) - kicksBefore;
  check("a click sends a shockwave that shoves the wall", fxPixels > 5000 && kicked >= 20, `${fxPixels} fx px, ${kicked} cells shoved`);
  check("the opening shockwave ran", kicksBefore >= 20, `${kicksBefore} cells shoved`);

  await page.locator("#arcade").scrollIntoViewIfNeeded();
  await page.waitForTimeout(1500);
  const cardPixels = await page.evaluate(() =>
    [...document.querySelectorAll(".card canvas")].map((c) => {
      const d = c.getContext("2d").getImageData(0, 0, c.width, c.height).data;
      let n = 0;
      for (let i = 3; i < d.length; i += 4) if (d[i] > 16) n++;
      return n;
    }),
  );
  check("six catalog cards paint", cardPixels.length === 6 && cardPixels.every((n) => n > 500), cardPixels.join(","));
  const ids = await page.$$eval(".card .id", (els) => els.map((e) => e.textContent));
  check("cards show canonical ids", ids.every((id) => id.startsWith("rs/classic_control/")), ids.join(" "));
  await page.screenshot({ path: join(evidence, "02-arcade.png") });

  // ------------------------------------------------------------ swarm lab
  await page.locator("#lab").scrollIntoViewIfNeeded();
  await page.waitForTimeout(1500);
  const labDefault = await page.evaluate(() => [
    document.getElementById("lab-env").value,
    document.getElementById("lab-id").textContent,
    document.getElementById("lab-rate").textContent,
  ]);
  check("the lab opens on 256 Acrobots in a full 16 × 16 grid", labDefault[0] === "acrobot" && /Acrobot · 256 copies/.test(labDefault[1]) && /^16 × 16 grid/.test(labDefault[2]), labDefault.join(" | "));
  await page.locator(".lab").screenshot({ path: join(evidence, "03a-lab-default.png") });
  // Acrobot steps at 5 Hz in real time: the picture must still change on nearly every display
  // frame, and the readout must not flicker between frames.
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
  check("5 Hz Acrobots move on every frame under a steady readout", motion.changed >= motion.frames * 0.8 && motion.texts.length === 1, `${motion.changed}/${motion.frames} frames changed; ${motion.texts.join(" | ")}`);
  for (const env of ["cartpole", "mountaincar", "acrobot", "pendulum", "mountaincarcontinuous", "pointmass"]) {
    await page.selectOption("#lab-env", env);
    await page.waitForTimeout(700);
    const px = await painted(page, "#lab-canvas");
    const params = await page.$$eval("#lab-params .param", (els) => els.length);
    check(`lab runs ${env}`, px > 2000 && params > 0, `${px} px, ${params} params`);
  }
  await page.selectOption("#lab-env", "cartpole");
  await page.click('#lab-lanes >> text="64"');
  await page.click("#lab-randomize");
  await page.waitForTimeout(1200);
  await page.locator(".lab").screenshot({ path: join(evidence, "03-lab-grid.png") });
  // The grid is full: its tiles are exactly the copies, laid out as cols x rows.
  const gridOf = async () => {
    const text = await page.textContent("#lab-rate");
    const m = /(\d+) × (\d+) grid/.exec(text);
    return { text, tiles: m ? Number(m[1]) * Number(m[2]) : 0 };
  };
  const grid64 = await gridOf();
  check("the grid shows every copy in a full grid", grid64.tiles === 64, grid64.text);
  await page.click("#lab-lanes >> text=1,024");
  await page.click("#lab-view >> text=Overlay");
  await page.selectOption("#lab-env", "acrobot");
  await page.waitForTimeout(2000);
  const rate = await page.textContent("#lab-rate");
  check("overlay draws a 1,024-copy swarm", /overlaying 1,024 copies/.test(rate), rate);
  await page.locator(".lab").screenshot({ path: join(evidence, "04-lab-ghost.png") });
  await page.click("#lab-view >> text=Long exposure");
  await page.waitForTimeout(2000);
  const exposure = await page.textContent("#lab-rate");
  const exposurePixels = await painted(page, "#lab-canvas");
  check("long exposure accumulates the swarm's trails", /exposing/.test(exposure) && exposurePixels > 40000, `${exposure}; ${exposurePixels} px`);
  await page.locator(".lab").screenshot({ path: join(evidence, "04b-lab-exposure.png") });
  await page.locator("#lab-speed").fill("17");
  await page.waitForTimeout(1500);
  const turbo = await page.textContent("#lab-rate");
  check("max speed reports a live step rate", /steps\/s/.test(turbo), turbo);
  await page.locator("#lab-speed").fill("1");
  await page.click("#lab-view >> text=Grid");
  await page.click("#lab-lanes >> text=4,096");
  await page.waitForTimeout(3000);
  const grid4096 = await gridOf();
  const bigPixels = await painted(page, "#lab-canvas");
  // Frame interval with 4,096 copies stepping and drawing (CPU WebAssembly and software canvas here).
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
  check("4,096 copies run in a full grid", grid4096.tiles === 4096 && bigPixels > 20000 && frameMs < 250, `${grid4096.text}; ${bigPixels} px; ${frameMs.toFixed(0)} ms/frame`);
  await page.locator(".lab").screenshot({ path: join(evidence, "04c-lab-4096.png") });
  await page.click("#lab-lanes >> text=16");
  await page.click("#lab-view >> text=Grid");
  await page.selectOption("#lab-env", "pendulum");
  await page.click("#lab-policy >> text=You");
  await page.keyboard.down("ArrowRight");
  await page.waitForTimeout(800);
  await page.keyboard.up("ArrowRight");
  check("manual policy steps without errors", faults(log).length === 0, faults(log).join(" | "));
  await page.click("#lab .params summary");
  const slider = page.locator("#lab-params input[type=range]").first();
  await slider.focus();
  await page.keyboard.press("End");
  await page.waitForTimeout(300);
  check("parameter slider writes are accepted", faults(log).length === 0, faults(log).join(" | "));

  // The address bar follows the lab; a fresh page opened on that link restores it.
  await page.waitForTimeout(300);
  const labLink = await page.evaluate(() => location.href);
  check("lab changes are mirrored into a share link", /#lab\?env=pendulum&lanes=16&policy=manual/.test(labLink), labLink);

  // ------------------------------------------------------------ robustness map
  await page.locator("#map").scrollIntoViewIfNeeded();
  for (const env of ["cartpole", "mountaincar", "acrobot", "pendulum", "mountaincarcontinuous", "pointmass"]) {
    await page.selectOption("#map-env", env);
    await page.waitForTimeout(600);
    const progress = await page.textContent("#map-progress");
    const axes = await page.evaluate(() => [document.getElementById("map-x").value, document.getElementById("map-y").value]);
    check(`map sweeps ${env}`, /simulating|every cell scored/.test(progress) && axes[0] && axes[0] !== axes[1], `${axes.join(" x ")}: ${progress}`);
  }
  await page.selectOption("#map-env", "mountaincar");
  await page.waitForFunction(() => /every cell scored/.test(document.getElementById("map-progress").textContent), null, { timeout: 60000 });
  const box = await page.locator("#map-canvas").boundingBox();
  check("mountain car map scores every cell", /episodes each\)/.test(await page.textContent("#map-progress")), await page.textContent("#map-progress"));
  // The terrain view is the default: it paints, picks the cell under the pointer and orbits on drag.
  const terrainPixels = await painted(page, "#map-canvas");
  await page.mouse.move(box.x + box.width * 0.5, box.y + box.height * 0.5);
  await page.waitForTimeout(400);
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
  await page.click("#map-view >> text=Flat");
  await page.mouse.move(box.x + box.width * 0.8, box.y + box.height * 0.3);
  await page.waitForTimeout(400);
  const readout = await page.textContent("#map-readout");
  check("hovering a cell reports its parameters and return", /force = .* gravity = .* mean return -?[\d.]+ over \d+ episodes?$/.test(readout), readout);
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
  await page.waitForTimeout(200);
  const mapLink = await page.evaluate(() => location.href);
  check("map changes are mirrored into a share link", /#map\?env=mountaincar&x=force&y=goal_position&range=wide&policy=controller&view=flat/.test(mapLink), mapLink);

  // The trainer stage starts its first preset by itself once it is on screen (desktop widths),
  // and the page's own simulations pause only while it is visible.
  await page.locator("#oniro-frame").scrollIntoViewIfNeeded();
  await page.waitForFunction(() => window.__oniro.running(), null, { timeout: 10000 }).catch(() => {});
  const trainState = await page.evaluate(() => ({ src: window.__oniro.src(), paused: document.body.classList.contains("paused") }));
  check(
    "the trainer starts PPO on CartPole when it scrolls into view and pauses the page",
    /oniro\/\?algo=ppo&env=cartpole&seed=1&iters=400&envs=16&lanes=16&go=1$/.test(trainState.src ?? "") && trainState.paused,
    JSON.stringify(trainState),
  );
  await page.waitForFunction(() => document.getElementById("oniro-iframe").contentDocument?.readyState === "complete", null, { timeout: 30000 });
  // The same-origin trainer shares this page's main thread, so wait for its run to finish before
  // driving the page again (slow CI runners are still training after 20 s).
  const trainStart = Date.now();
  const complete = () => log.find((l) => /run complete: iterations=400/.test(l));
  while (!complete() && Date.now() - trainStart < 180000) await page.waitForTimeout(1000);
  await page.waitForTimeout(1500);
  await page.screenshot({ path: join(evidence, "06-train.png") });
  const started = log.find((l) => /run started: algo=ppo env=cartpole seed=1 iterations=400 envs=16/.test(l));
  check("the embedded trainer accepted the PPO preset", Boolean(started), started ?? log.filter((l) => /oniro|autostart/i.test(l)).slice(-3).join(" | "));
  check("the embedded PPO run completes its 400 updates", Boolean(complete()), `${((Date.now() - trainStart) / 1000).toFixed(0)} s`);
  await page.locator("#code").scrollIntoViewIfNeeded();
  await page.waitForTimeout(300);
  await page.screenshot({ path: join(evidence, "07-code.png") });
  const resumed = await page.evaluate(() => !document.body.classList.contains("paused"));
  check("the page resumes once the trainer scrolls out of view", resumed);
  // The embedded CPU trainer's WebGPU badge probe may log adapter failures under software rendering.
  const landingFaults = faults(log).filter((l) => !/WebGPU|webgpu|adapter/i.test(l));
  check("landing page has no console errors or failed requests", landingFaults.length === 0, landingFaults.join(" | "));
  const leftovers = await page.evaluate(() => ({
    stack: document.querySelectorAll(".stack, .layer").length,
    hints: [...document.querySelectorAll("#lab-policy-hint, #lab-view-hint")].map((e) => e.textContent.trim().length),
  }));
  check("the architecture list is gone and the lab explains its controls", leftovers.stack === 0 && leftovers.hints.every((n) => n > 10), JSON.stringify(leftovers));
  const links = await page.$$eval("a[href^='http']", (as) => as.map((a) => a.href));
  check("no links to the private source repository", links.every((href) => !/github\.com\/AndrejOrsula\/gymnasium_rs/i.test(href)), links.join(" "));
  const meta = await page.evaluate(() =>
    Object.fromEntries(
      ["og:image", "og:url", "twitter:card"].map((k) => [k, document.querySelector(`meta[property="${k}"],meta[name="${k}"]`)?.content]),
    ),
  );
  const cardResponse = await page.request.get(origin + BASE + "social-card.png");
  const cardBytes = await cardResponse.body();
  const cardSize = cardBytes.length > 24 ? [cardBytes.readUInt32BE(16), cardBytes.readUInt32BE(20)] : [0, 0];
  check(
    "social preview metadata points at a 1200x630 card",
    meta["og:image"] === "https://andrejorsula.github.io/gymnasium_rs/social-card.png" && meta["twitter:card"] === "summary_large_image" &&
      cardResponse.ok() && cardSize[0] === 1200 && cardSize[1] === 630,
    `${JSON.stringify(meta)} card ${cardResponse.status()} ${cardSize.join("x")}`,
  );

  // ------------------------------------------------------------ share links restore state
  const restored = await browser.newPage({ viewport: { width: 1440, height: 900 } });
  const rlog = watch(restored, "share-links");
  await restored.goto(origin + BASE + "?visit=1#lab?env=acrobot&lanes=256&policy=random&view=ghost&speed=4&spread=50&roll=3&p.gravity=12", { waitUntil: "load" });
  await restored.waitForFunction(() => window.__demoReady === true, null, { timeout: 30000 });
  await restored.waitForTimeout(500);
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
    labState.env === "acrobot" && /256 copies/.test(labState.id) && labState.speed === "4× real time" && labState.spread === "50%" &&
      labState.view === "Overlay" && labState.policy === "Random" && labState.gravity === "12",
    JSON.stringify(labState),
  );
  // The same (spread, roll) pair must reproduce the same lanes.
  const lanesA = await restored.evaluate(() => [0, 1, 2].map((i) => window.__lab.swarm.laneParam(i, "link_length_1")));
  await restored.goto(origin + BASE + "?visit=2#lab?env=acrobot&lanes=256&spread=50&roll=3", { waitUntil: "load" });
  await restored.waitForFunction(() => window.__demoReady === true, null, { timeout: 30000 });
  const lanesB = await restored.evaluate(() => [0, 1, 2].map((i) => window.__lab.swarm.laneParam(i, "link_length_1")));
  check("a lab link reproduces its randomized lanes", JSON.stringify(lanesA) === JSON.stringify(lanesB) && new Set(lanesA).size === 3, `${lanesA} / ${lanesB}`);
  await restored.goto(origin + BASE + "?visit=3#map?env=pendulum&x=length&y=gravity&range=default&policy=random&view=flat", { waitUntil: "load" });
  await restored.waitForFunction(() => window.__demoReady === true, null, { timeout: 30000 });
  await restored.waitForTimeout(500);
  const mapState = await restored.evaluate(() => [
    document.getElementById("map-env").value,
    document.getElementById("map-x").value,
    document.getElementById("map-y").value,
    document.querySelector("#map-range [aria-checked=true]").textContent,
    document.querySelector("#map-policy [aria-checked=true]").textContent,
    document.querySelector("#map-view [aria-checked=true]").textContent,
  ]);
  check("a map link restores its setup", mapState.join("|") === "pendulum|length|gravity|Default|Random|Flat", mapState.join("|"));
  check("share-link pages have no errors", faults(rlog).length === 0, faults(rlog).join(" | "));
  await restored.close();

  // ------------------------------------------------------------ mobile layout
  const mobile = await browser.newPage({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 2 });
  const mlog = watch(mobile, "mobile");
  await mobile.goto(origin + BASE, { waitUntil: "load" });
  await mobile.waitForFunction(() => window.__demoReady === true, null, { timeout: 30000 });
  await mobile.waitForTimeout(1500);
  const overflow = await mobile.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
  check("mobile layout has no horizontal overflow", overflow <= 1, `${overflow}px`);
  await mobile.screenshot({ path: join(evidence, "08-mobile.png") });
  await mobile.locator("#oniro-frame").scrollIntoViewIfNeeded();
  await mobile.waitForTimeout(500);
  const mobileTrainer = await mobile.evaluate(() => ({ running: window.__oniro.running(), poster: !document.getElementById("oniro-poster").hidden }));
  check("small screens wait for the Start button instead of loading the trainer", !mobileTrainer.running && mobileTrainer.poster, JSON.stringify(mobileTrainer));
  await mobile.screenshot({ path: join(evidence, "08b-mobile-train.png") });
  check("mobile page has no errors", faults(mlog).length === 0, faults(mlog).join(" | "));
  await mobile.close();

  // ------------------------------------------------------------ Oniro CPU playground
  const oniro = await browser.newPage({ viewport: { width: 1440, height: 900 } });
  const olog = watch(oniro, "oniro");
  const oresp = await oniro.goto(origin + BASE + "oniro/", { waitUntil: "load" });
  check("Oniro CPU playground responds 200", oresp?.status() === 200, String(oresp?.status()));
  // Every one-click preset must be accepted exactly (a rejected link trains nothing and logs nothing).
  const presets = await page.evaluate(() => window.__oniro.presets);
  const accepted = [];
  for (const [i, query] of presets.entries()) {
    const params = new URLSearchParams(query);
    await oniro.goto(origin + BASE + `oniro/?${query}`, { waitUntil: "load" });
    await oniro.waitForTimeout(i === 0 ? 20000 : 6000);
    if (i === 0) await oniro.screenshot({ path: join(evidence, "09-oniro-cpu.png") });
    const want = `run started: algo=${params.get("algo")} env=${params.get("env")} seed=${params.get("seed")}`;
    accepted.push([query, olog.some((l) => l.includes(want) && l.includes("envs=16"))]);
  }
  check("every CPU preset starts a run", presets.length === 3 && accepted.every(([, ok]) => ok), JSON.stringify(accepted));
  const ofaults = faults(olog).filter((l) => !/WebGPU|webgpu|adapter/i.test(l));
  check("Oniro CPU playground trains without faults", ofaults.length === 0, ofaults.join(" | "));
  await oniro.close();
  // The poster quotes the trainer's download size.
  const wasmFiles = (await readdir(join(siteDir, "oniro"))).filter((f) => f.endsWith("_bg.wasm"));
  const wasmMb = wasmFiles.length === 1 ? (await stat(join(siteDir, "oniro", wasmFiles[0]))).size / 2 ** 20 : 0;
  check("the trainer download matches the 8 MB the page quotes", wasmMb >= 7.5 && wasmMb < 8.5, `${wasmMb.toFixed(2)} MiB`);

  // ------------------------------------------------------------ Oniro WebGPU playground
  const gpu = await browser.newPage({ viewport: { width: 1440, height: 900 } });
  const glog = watch(gpu, "oniro-gpu");
  const gresp = await gpu.goto(origin + BASE + "oniro-gpu/", { waitUntil: "load" });
  check("Oniro WebGPU playground responds 200", gresp?.status() === 200, String(gresp?.status()));
  await gpu.waitForTimeout(8000);
  await gpu.screenshot({ path: join(evidence, "10-oniro-gpu.png") });
  const gfaults = glog.filter((l) => /^(pageerror|requestfailed|http [45])/.test(l) && !/favicon/.test(l));
  check("Oniro WebGPU page loads without page faults", gfaults.length === 0, gfaults.join(" | "));
  await gpu.close();
} catch (err) {
  check("check run completed", false, String(err?.stack ?? err));
} finally {
  await browser.close();
  server.close();
  await writeFile(join(evidence, "report.json"), JSON.stringify(report, null, 2));
}

console.log(failures.length ? `${failures.length} check(s) failed` : `all ${report.checks.length} checks passed`);
process.exit(failures.length ? 1 : 0);
