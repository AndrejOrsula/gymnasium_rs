// Headless browser check for a built demo site (web/build_site.sh output).
//
//   node web/check_site.mjs SITE_DIR [--evidence DIR] [--playwright MODULE] [--browser PATH]
//
// Serves SITE_DIR under /gymnasium_rs/ (the Pages project path, so absolute-path
// mistakes fail here), then drives Chromium through the landing page, the swarm
// lab and both Oniro playgrounds. It asserts on page state and painted pixels,
// not merely on load events, and writes screenshots plus report.json to the
// evidence directory. Software rendering in CI proves page behavior only; it is
// not GPU evidence, so the WebGPU page is only required to load without faults.

import { createServer } from "node:http";
import { mkdir, readFile, stat, writeFile } from "node:fs/promises";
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
await mkdir(evidence, { recursive: true });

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
  await page.screenshot({ path: join(evidence, "01-hero.png") });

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
  for (const env of ["cartpole", "mountaincar", "acrobot", "pendulum", "mountaincarcontinuous", "pointmass"]) {
    await page.selectOption("#lab-env", env);
    await page.waitForTimeout(700);
    const px = await painted(page, "#lab-canvas");
    const params = await page.$$eval("#lab-params .param", (els) => els.length);
    check(`lab runs ${env}`, px > 2000 && params > 0, `${px} px, ${params} params`);
  }
  await page.selectOption("#lab-env", "cartpole");
  await page.click("#lab-randomize");
  await page.waitForTimeout(1200);
  await page.locator(".lab").screenshot({ path: join(evidence, "03-lab-grid.png") });
  await page.click("#lab-lanes >> text=1,024");
  await page.click("#lab-view >> text=Ghost overlay");
  await page.selectOption("#lab-env", "acrobot");
  await page.waitForTimeout(2000);
  const rate = await page.textContent("#lab-rate");
  check("ghost overlay draws a 1024-lane swarm", /1,024/.test(rate), rate);
  await page.locator(".lab").screenshot({ path: join(evidence, "04-lab-ghost.png") });
  await page.locator("#lab-speed").fill("17");
  await page.waitForTimeout(1500);
  const turbo = await page.textContent("#lab-rate");
  check("max speed reports a live step rate", /steps\/s/.test(turbo), turbo);
  await page.locator("#lab-speed").fill("1");
  await page.click("#lab-lanes >> text=16");
  await page.click("#lab-view >> text=Grid");
  await page.selectOption("#lab-env", "pendulum");
  await page.click("#lab-policy >> text=You");
  await page.keyboard.down("ArrowRight");
  await page.waitForTimeout(800);
  await page.keyboard.up("ArrowRight");
  check("manual policy steps without errors", faults(log).length === 0, faults(log).join(" | "));
  const slider = page.locator("#lab-params input[type=range]").first();
  await slider.focus();
  await page.keyboard.press("End");
  await page.waitForTimeout(300);
  check("parameter slider writes are accepted", faults(log).length === 0, faults(log).join(" | "));

  await page.locator("#train").scrollIntoViewIfNeeded();
  await page.waitForTimeout(500);
  await page.screenshot({ path: join(evidence, "05-train.png") });
  await page.locator("#code").scrollIntoViewIfNeeded();
  await page.screenshot({ path: join(evidence, "06-code.png") });
  check("landing page has no console errors or failed requests", faults(log).length === 0, faults(log).join(" | "));

  // ------------------------------------------------------------ mobile layout
  const mobile = await browser.newPage({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 2 });
  const mlog = watch(mobile, "mobile");
  await mobile.goto(origin + BASE, { waitUntil: "load" });
  await mobile.waitForFunction(() => window.__demoReady === true, null, { timeout: 30000 });
  await mobile.waitForTimeout(1500);
  const overflow = await mobile.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
  check("mobile layout has no horizontal overflow", overflow <= 1, `${overflow}px`);
  await mobile.screenshot({ path: join(evidence, "07-mobile.png") });
  check("mobile page has no errors", faults(mlog).length === 0, faults(mlog).join(" | "));
  await mobile.close();

  // ------------------------------------------------------------ Oniro CPU playground
  const oniro = await browser.newPage({ viewport: { width: 1440, height: 900 } });
  const olog = watch(oniro, "oniro");
  const oresp = await oniro.goto(origin + BASE + "oniro/?algo=ppo&env=cartpole&seed=1&go=1", { waitUntil: "load" });
  check("Oniro CPU playground responds 200", oresp?.status() === 200, String(oresp?.status()));
  await oniro.waitForTimeout(20000);
  await oniro.screenshot({ path: join(evidence, "08-oniro-cpu.png") });
  const ofaults = faults(olog).filter((l) => !/WebGPU|webgpu|adapter/i.test(l));
  check("Oniro CPU playground trains without faults", ofaults.length === 0, ofaults.join(" | "));
  await oniro.close();

  // ------------------------------------------------------------ Oniro WebGPU playground
  const gpu = await browser.newPage({ viewport: { width: 1440, height: 900 } });
  const glog = watch(gpu, "oniro-gpu");
  const gresp = await gpu.goto(origin + BASE + "oniro-gpu/", { waitUntil: "load" });
  check("Oniro WebGPU playground responds 200", gresp?.status() === 200, String(gresp?.status()));
  await gpu.waitForTimeout(8000);
  await gpu.screenshot({ path: join(evidence, "09-oniro-gpu.png") });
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
