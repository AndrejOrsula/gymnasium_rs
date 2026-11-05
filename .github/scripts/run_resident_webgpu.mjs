#!/usr/bin/env node

/**
 * Run wasm-bindgen browser tests against a physical headless WebGPU adapter.
 *
 * Usage:
 *   node .github/scripts/run_resident_webgpu.mjs --wasm PATH --chrome PATH --runner PATH --output-dir DIR \
 *     [--expected-vendor nvidia] [--timeout-seconds 90] [--filter TEST_FILTER ...] [TEST_FILTER ...]
 *
 * Each filter is run in its own wasm-bindgen server process, Chrome process,
 * browser profile, and evidence pair. Node 22 or newer is required.
 */

import childProcess from "node:child_process";
import crypto from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { pathToFileURL } from "node:url";

const DEFAULT_TIMEOUT_SECONDS = 90;
const MAX_TIMEOUT_SECONDS = 2_147_483;
const STARTUP_TIMEOUT_MS = 15_000;
const CDP_TIMEOUT_MS = 15_000;
const PROCESS_STOP_TIMEOUT_MS = 5_000;
const MAX_CAPTURE_BYTES = 2 * 1024 * 1024;
const DEFAULT_LD_LIBRARY_PATH = "/usr/lib/x86_64-linux-gnu";
const DEFAULT_VK_ICD_FILENAMES = "/usr/share/vulkan/icd.d/nvidia_icd.json";

const USAGE = `Usage:
  node .github/scripts/run_resident_webgpu.mjs --wasm PATH --chrome PATH --runner PATH --output-dir DIR \\
    [--expected-vendor nvidia] [--timeout-seconds 90] [--filter TEST_FILTER ...] [TEST_FILTER ...]

Options:
  --wasm PATH                 emitted wasm-bindgen test binary
  --chrome PATH               headless Chrome executable
  --runner PATH               wasm-bindgen-test-runner executable
  --output-dir DIR            directory for per-filter JSON and log evidence
  --expected-vendor VENDOR    required WebGPU adapter vendor (default: nvidia)
  --timeout-seconds SECONDS   bounded deadline for each filter (default: 90)
  --filter FILTER             test filter; may be repeated
  --help                      print this usage text

Filters may also be supplied as positional arguments after the required options.
`;

function parseArguments(argv) {
  const options = {
    chrome: undefined,
    expectedVendor: "nvidia",
    filters: [],
    help: false,
    outputDir: undefined,
    runner: undefined,
    timeoutSeconds: DEFAULT_TIMEOUT_SECONDS,
    wasm: undefined,
  };

  const valueOptions = new Map([
    ["--chrome", "chrome"],
    ["--expected-adapter-vendor", "expectedVendor"],
    ["--expected-vendor", "expectedVendor"],
    ["--filter", "filter"],
    ["--runner", "runner"],
    ["--test", "filter"],
    ["--test-filter", "filter"],
    ["--timeout-seconds", "timeoutSeconds"],
    ["--deadline-seconds", "timeoutSeconds"],
    ["--output-dir", "outputDir"],
    ["--vendor", "expectedVendor"],
    ["--wasm", "wasm"],
  ]);

  let positionalOnly = false;
  for (let index = 0; index < argv.length; index += 1) {
    const argument = argv[index];
    if (positionalOnly) {
      options.filters.push(argument);
      continue;
    }
    if (argument === "--") {
      positionalOnly = true;
      continue;
    }
    if (argument === "--help" || argument === "-h") {
      options.help = true;
      continue;
    }
    const option = valueOptions.get(argument);
    if (option) {
      const value = argv[index + 1];
      if (value === undefined || value.startsWith("--")) {
        throw new Error(`${argument} requires a value`);
      }
      index += 1;
      if (option === "filter") options.filters.push(value);
      else options[option] = value;
      continue;
    }
    if (argument.startsWith("-")) {
      throw new Error(`unknown argument ${JSON.stringify(argument)}`);
    }
    options.filters.push(argument);
  }

  if (options.help) return options;
  for (const [name, value] of [
    ["--wasm", options.wasm],
    ["--chrome", options.chrome],
    ["--runner", options.runner],
    ["--output-dir", options.outputDir],
  ]) {
    if (!value) throw new Error(`${name} is required`);
  }
  if (options.filters.length === 0) {
    throw new Error("at least one test filter is required");
  }
  if (!options.expectedVendor || !options.expectedVendor.trim()) {
    throw new Error("--expected-vendor must not be empty");
  }
  options.expectedVendor = options.expectedVendor.trim();
  options.timeoutSeconds = Number(options.timeoutSeconds);
  if (
    !Number.isInteger(options.timeoutSeconds)
    || options.timeoutSeconds < 1
    || options.timeoutSeconds > MAX_TIMEOUT_SECONDS
  ) {
    throw new Error(
      `--timeout-seconds must be an integer between 1 and ${MAX_TIMEOUT_SECONDS}`,
    );
  }
  if (options.filters.some((filter) => !filter.trim())) {
    throw new Error("test filters must not be empty");
  }

  options.wasm = path.resolve(options.wasm);
  options.outputDir = path.resolve(options.outputDir);
  for (const [label, command] of [
    ["wasm", options.wasm],
    ["chrome", options.chrome],
    ["runner", options.runner],
  ]) {
    if (label === "wasm" || command.includes(path.sep) || command.includes("/")) {
      const candidate = label === "wasm" ? command : path.resolve(command);
      let stat;
      try {
        stat = fs.statSync(candidate);
      } catch (error) {
        throw new Error(`${label} does not exist: ${candidate}`, { cause: error });
      }
      if (!stat.isFile()) throw new Error(`${label} is not a file: ${candidate}`);
      if (label === "chrome") options.chrome = candidate;
      if (label === "runner") options.runner = candidate;
    }
  }
  let wasmStat;
  try {
    wasmStat = fs.statSync(options.wasm);
  } catch (error) {
    throw new Error(`wasm does not exist: ${options.wasm}`, { cause: error });
  }
  if (!wasmStat.isFile()) throw new Error(`wasm is not a file: ${options.wasm}`);
  options.wasmBytes = wasmStat.size;
  options.wasmSha256 = crypto.createHash("sha256").update(fs.readFileSync(options.wasm)).digest("hex");
  return options;
}

function delay(milliseconds) {
  return new Promise((resolve) => setTimeout(resolve, milliseconds));
}

function appendCapture(current, value, limit = MAX_CAPTURE_BYTES) {
  const text = current + String(value);
  if (text.length <= limit) return text;
  return `${text.slice(0, limit)}\n[output truncated at ${limit} bytes]`;
}

function attachCapture(stream, state, field) {
  stream.setEncoding("utf8");
  stream.on("data", (chunk) => {
    state[field] = appendCapture(state[field], chunk);
  });
}

function trackChild(child, captures, field) {
  child.spawnError = undefined;
  child.exitState = undefined;
  child.cleanupSignals = [];
  child.once("error", (error) => {
    child.spawnError = error;
    captures[field] = appendCapture(captures[field], `${error.stack ?? error}\n`);
  });
  child.once("exit", (code, signal) => {
    child.exitState = { code, signal };
  });
  return child;
}

function hasExited(child) {
  return !child || child.exitCode !== null || child.signalCode !== null;
}

function childExitState(child) {
  if (!child) return undefined;
  if (child.exitState) return child.exitState;
  if (child.exitCode !== null || child.signalCode !== null) {
    return { code: child.exitCode, signal: child.signalCode };
  }
  return undefined;
}

async function waitForChildExit(child, timeoutMs) {
  if (!child || childExitState(child)) return;
  await new Promise((resolve) => {
    let timer;
    const finish = () => {
      clearTimeout(timer);
      child.off("exit", finish);
      resolve();
    };
    child.once("exit", finish);
    timer = setTimeout(finish, timeoutMs);
  });
}

function signalOwnedProcess(child, signal) {
  if (!child) return { sent: false };
  let sent = false;
  if (child.pid) {
    try {
      process.kill(-child.pid, signal);
      sent = true;
    } catch {
      // The process group may already have gone away. Try the direct child below.
    }
  }
  if (!sent && !hasExited(child)) {
    try {
      sent = child.kill(signal);
    } catch {
      // The child may have exited between the state check and the signal call.
    }
  }
  return { sent };
}

function ownedGroupRunning(child) {
  if (!child?.pid) return !hasExited(child);
  // Chrome's leader can exit before its renderer/GPU children. On Linux,
  // distinguish live group members from zombies awaiting their parent's reap.
  if (process.platform === "linux") {
    for (const entry of fs.readdirSync("/proc")) {
      if (!/^\d+$/.test(entry)) continue;
      try {
        const stat = fs.readFileSync(`/proc/${entry}/stat`, "utf8");
        const fields = stat.slice(stat.lastIndexOf(")") + 2).split(" ");
        if (Number(fields[2]) === child.pid && !["Z", "X"].includes(fields[0])) return true;
      } catch (error) {
        if (error.code !== "ENOENT" && error.code !== "ESRCH") throw error;
      }
    }
    return !hasExited(child);
  }
  try {
    process.kill(-child.pid, 0);
    return true;
  } catch (error) {
    if (error.code !== "ESRCH") throw error;
    return !hasExited(child);
  }
}

async function waitForOwnedGroup(child, timeoutMs) {
  const deadline = Date.now() + timeoutMs;
  while (ownedGroupRunning(child)) {
    if (Date.now() >= deadline) return false;
    await delay(50);
  }
  return true;
}

async function stopOwnedProcess(child, onSignal) {
  if (!child) return true;
  if (ownedGroupRunning(child)) {
    const leaderRunning = !hasExited(child);
    const result = signalOwnedProcess(child, "SIGTERM");
    if (leaderRunning && result.sent && !childExitState(child)) onSignal?.("SIGTERM");
  }
  if (await waitForOwnedGroup(child, PROCESS_STOP_TIMEOUT_MS)) return true;
  const leaderRunning = !hasExited(child);
  const result = signalOwnedProcess(child, "SIGKILL");
  if (leaderRunning && result.sent && !childExitState(child)) onSignal?.("SIGKILL");
  return waitForOwnedGroup(child, PROCESS_STOP_TIMEOUT_MS);
}

function remainingMs(deadline) {
  return Math.max(0, deadline - Date.now());
}

function assertTime(deadline, label, interrupted) {
  if (interrupted?.()) throw new Error(`${label} interrupted`);
  if (remainingMs(deadline) <= 0) throw new Error(`${label} exceeded its deadline`);
}

function isLoopbackHost(hostname) {
  return hostname === "localhost"
    || hostname === "127.0.0.1"
    || hostname === "[::1]"
    || hostname === "::1";
}

function localUrl(value, label, protocols = ["http:"]) {
  let url;
  try {
    url = new URL(value);
  } catch (error) {
    throw new Error(`${label} is not a URL: ${value}`, { cause: error });
  }
  if (!protocols.includes(url.protocol) || !isLoopbackHost(url.hostname)) {
    throw new Error(`${label} must use a loopback ${protocols.join(" or ")} URL: ${value}`);
  }
  return url;
}

async function fetchLocal(url, deadline, label) {
  assertTime(deadline, label);
  const controller = new AbortController();
  let timer = setTimeout(() => controller.abort(), Math.min(2_000, remainingMs(deadline)));
  try {
    const response = await fetch(url, { signal: controller.signal });
    clearTimeout(timer);
    // Headers can arrive while the body stalls, so the deadline covers the body as well.
    timer = setTimeout(() => controller.abort(), remainingMs(deadline));
    const body = Buffer.from(await response.arrayBuffer());
    return { ok: response.ok, status: response.status, body };
  } catch (error) {
    throw new Error(`${label} failed: ${error.message}`, { cause: error });
  } finally {
    clearTimeout(timer);
  }
}

class Cdp {
  constructor(url) {
    localUrl(url, "CDP endpoint", ["ws:", "wss:"]);
    this.nextId = 1;
    this.pending = new Map();
    this.listeners = new Map();
    this.opened = false;
    this.socket = new WebSocket(url);
    this.openPromise = new Promise((resolve, reject) => {
      this.resolveOpen = resolve;
      this.rejectOpen = reject;
      this.socket.addEventListener("open", () => {
        this.opened = true;
        resolve();
      }, { once: true });
      this.socket.addEventListener("error", (event) => {
        if (!this.opened) reject(new Error(`CDP WebSocket error: ${event.message ?? "unknown"}`));
      }, { once: true });
    });
    this.socket.addEventListener("close", () => this.rejectPending());
    this.socket.addEventListener("message", (event) => {
      let message;
      try {
        message = JSON.parse(event.data);
      } catch {
        return;
      }
      if (message.id !== undefined) {
        const pending = this.pending.get(message.id);
        if (!pending) return;
        this.pending.delete(message.id);
        clearTimeout(pending.timer);
        if (message.error) pending.reject(new Error(message.error.message));
        else pending.resolve(message.result ?? {});
        return;
      }
      for (const listener of this.listeners.get(message.method) ?? []) {
        listener(message.params ?? {});
      }
    });
  }

  on(method, listener) {
    const listeners = this.listeners.get(method) ?? [];
    listeners.push(listener);
    this.listeners.set(method, listeners);
  }

  async send(method, params = {}, timeoutMs = CDP_TIMEOUT_MS) {
    let openTimer;
    try {
      await Promise.race([
        this.openPromise,
        new Promise((_, reject) => {
          openTimer = setTimeout(() => reject(new Error(`CDP connection timed out after ${timeoutMs}ms`)), timeoutMs);
        }),
      ]);
    } finally {
      clearTimeout(openTimer);
    }
    if (this.socket.readyState !== WebSocket.OPEN) throw new Error("CDP WebSocket is not open");
    const id = this.nextId;
    this.nextId += 1;
    const result = new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        this.pending.delete(id);
        reject(new Error(`CDP ${method} timed out after ${timeoutMs}ms`));
      }, timeoutMs);
      this.pending.set(id, { resolve, reject, timer });
    });
    this.socket.send(JSON.stringify({ id, method, params }));
    return result;
  }

  rejectPending() {
    const error = new Error("CDP connection closed");
    if (!this.opened) this.rejectOpen(error);
    for (const pending of this.pending.values()) {
      clearTimeout(pending.timer);
      pending.reject(error);
    }
    this.pending.clear();
  }

  close() {
    this.rejectPending();
    try {
      this.socket.close();
    } catch {
      // A socket which is already closed is cleanly owned no longer.
    }
  }
}

async function waitForDevToolsPort(profile, chrome, deadline, interrupted) {
  const activePort = path.join(profile, "DevToolsActivePort");
  while (remainingMs(deadline) > 0) {
    assertTime(deadline, "Chrome startup", interrupted);
    if (chrome.spawnError) throw chrome.spawnError;
    if (fs.existsSync(activePort)) {
      const lines = fs.readFileSync(activePort, "utf8").trim().split(/\r?\n/);
      const port = Number(lines[0]);
      if (!Number.isInteger(port) || port < 1 || port > 65_535 || !lines[1]) {
        throw new Error(`invalid DevToolsActivePort in ${profile}`);
      }
      const browserUrl = `ws://127.0.0.1:${port}${lines[1]}`;
      localUrl(browserUrl, "Chrome browser CDP URL", ["ws:"]);
      return { browserUrl, port };
    }
    if (hasExited(chrome)) {
      throw new Error(`Chrome exited before DevTools startup: ${chrome.exitCode ?? chrome.signalCode}`);
    }
    await delay(Math.min(50, remainingMs(deadline)));
  }
  throw new Error("Chrome did not publish DevToolsActivePort before its deadline");
}

async function pageTarget(port, deadline, interrupted) {
  while (remainingMs(deadline) > 0) {
    assertTime(deadline, "Chrome page target discovery", interrupted);
    const response = await fetchLocal(`http://127.0.0.1:${port}/json/list`, deadline, "Chrome page target request");
    if (!response.ok) throw new Error(`Chrome page target request returned HTTP ${response.status}`);
    const targets = JSON.parse(response.body);
    const pageTargetInfo = targets.find((target) => target.type === "page");
    if (pageTargetInfo?.webSocketDebuggerUrl) {
      localUrl(pageTargetInfo.webSocketDebuggerUrl, "Chrome page CDP URL", ["ws:"]);
      return pageTargetInfo;
    }
    await delay(Math.min(50, remainingMs(deadline)));
  }
  throw new Error("Chrome did not expose a page target before its deadline");
}

function consoleArgumentText(argument) {
  return argument?.value ?? argument?.description ?? argument?.unserializableValue ?? "";
}

function testSummaries(text) {
  return [...text.matchAll(/test result:\s*(ok|FAILED)\.\s*(\d+)\s+passed;\s*(\d+)\s+failed;/gi)]
    .map((match) => ({
      status: match[1].toLowerCase(),
      passed: Number(match[2]),
      failed: Number(match[3]),
      text: match[0],
    }));
}

function terminalSummary(state) {
  const domSummaries = testSummaries(state.domOutput);
  if (domSummaries.length > 0) return { summary: domSummaries.at(-1), source: "dom" };
  const consoleSummaries = testSummaries(state.consoleLines.join("\n"));
  if (consoleSummaries.length > 0) return { summary: consoleSummaries.at(-1), source: "console" };
  return undefined;
}

function isExpectedTestResult(summary) {
  return summary?.status === "ok" && summary.passed === 1 && summary.failed === 0;
}

async function waitForTerminal(page, state, deadline, interrupted) {
  while (remainingMs(deadline) > 0) {
    assertTime(deadline, "browser test", interrupted);
    if (state.exceptions.length > 0) {
      throw new Error(`browser exception: ${state.exceptions[0].text}`);
    }
    const result = await page.send(
      "Runtime.evaluate",
      {
        expression: "document.getElementById('output')?.textContent || ''",
        returnByValue: true,
      },
      // Synchronous WASM tests can occupy the page thread for longer than a
      // control command. Their result is still bounded by the test deadline.
      remainingMs(deadline),
    );
    state.domOutput = appendCapture("", result.result?.value ?? "");
    const terminal = terminalSummary(state);
    if (terminal) return terminal;
    await delay(Math.min(100, remainingMs(deadline)));
  }
  throw new Error("browser test did not publish a test result before its deadline");
}

export const ADAPTER_EVIDENCE_EXPRESSION = `(async () => {
  const gpu = globalThis.navigator?.gpu;
  if (!gpu) return null;
  const adapter = await gpu.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) return null;
  const info = adapter.info || {};
  return {
    vendor: info.vendor ?? "",
    architecture: info.architecture ?? "",
    device: info.device ?? "",
    description: info.description ?? "",
    isFallbackAdapter: info.isFallbackAdapter ?? adapter.isFallbackAdapter ?? null,
  };
})()`;

function adapterIsSoftware(adapter, gpuInfo) {
  const text = JSON.stringify({ adapter, gpuInfo }).toLowerCase();
  return ["swiftshader", "llvmpipe", "software rasterizer", "software adapter", "microsoft basic render"]
    .some((marker) => text.includes(marker));
}

async function readAdapterEvidence(page, browser, deadline) {
  const gpuInfo = await browser.send("SystemInfo.getInfo", {}, Math.min(CDP_TIMEOUT_MS, remainingMs(deadline)));
  const adapterResult = await page.send(
    "Runtime.evaluate",
    {
      expression: ADAPTER_EVIDENCE_EXPRESSION,
      awaitPromise: true,
      returnByValue: true,
    },
    Math.min(CDP_TIMEOUT_MS, remainingMs(deadline)),
  );
  return {
    adapter: adapterResult.result?.value ?? null,
    chromeGpu: gpuInfo.gpu ?? null,
  };
}

function validatePhysicalAdapter(evidence, expectedVendor) {
  const adapter = evidence.adapter;
  if (!adapter) throw new Error("page did not expose a WebGPU adapter");
  if (adapter.isFallbackAdapter !== false) {
    throw new Error("Chrome did not explicitly identify a physical WebGPU adapter");
  }
  const vendor = String(adapter.vendor ?? "").toLowerCase();
  if (vendor !== expectedVendor.toLowerCase()) {
    throw new Error(`WebGPU adapter vendor ${JSON.stringify(adapter.vendor)} does not match expected ${JSON.stringify(expectedVendor)}`);
  }
  if (adapterIsSoftware(adapter, evidence.chromeGpu)) {
    throw new Error(`WebGPU adapter evidence identifies software rendering: ${JSON.stringify(adapter)}`);
  }
}

function safeStem(filter, index) {
  const normalized = filter.replace(/[^A-Za-z0-9._-]+/g, "_").replace(/^\.+|\.+$/g, "");
  const short = normalized.slice(0, 96) || "filter";
  return `${String(index + 1).padStart(3, "0")}-${short}`;
}

function cleanupState({ server, chrome, page, browser, profile }) {
  return {
    browserClosed: !browser,
    chromeStopped: !chrome,
    pageClosed: !page,
    profileRemoved: !profile,
    serverStopped: !server,
  };
}

function cleanupTerminationExpected(child, termination = childExitState(child)) {
  if (!termination || !child?.cleanupSignals?.length) return false;
  if (termination.code !== null && termination.code !== 0) return false;
  if (termination.signal) {
    return child.cleanupSignals.some(({ signal }) => signal === termination.signal);
  }
  return termination.code === 0;
}

function unexpectedRunnerTermination(server) {
  const termination = childExitState(server);
  if (!termination || cleanupTerminationExpected(server, termination)) return undefined;
  if (termination.signal) {
    return new Error(`wasm test runner terminated by ${termination.signal}`);
  }
  if (termination.code !== null && termination.code !== 0) {
    return new Error(`wasm test runner exited with ${termination.code}`);
  }
  return undefined;
}

function eventLoopTurn() {
  return new Promise((resolve) => setImmediate(resolve));
}

async function runFilter(options, filter, index, interrupted) {
  const startedAt = Date.now();
  const deadline = startedAt + options.timeoutSeconds * 1000;
  const captures = { chromeStderr: "", runnerOutput: "" };
  const state = {
    consoleLines: [],
    domOutput: "",
    exceptions: [],
  };
  const stem = safeStem(filter, index);
  const evidencePaths = {
    json: path.join(options.outputDir, `${stem}.json`),
    log: path.join(options.outputDir, `${stem}.log`),
  };
  let server;
  let chrome;
  let browser;
  let page;
  let profile;
  let serverUrl;
  let adapterEvidence;
  let terminal;
  let error;
  const cleanupErrors = [];
  const cleanup = cleanupState({ server, chrome, page, browser, profile });

  try {
    fs.mkdirSync(options.outputDir, { recursive: true });
    const currentWasmSha256 = crypto.createHash("sha256").update(fs.readFileSync(options.wasm)).digest("hex");
    if (currentWasmSha256 !== options.wasmSha256) {
      throw new Error("wasm changed after argument validation; refusing a mixed-evidence run");
    }
    profile = fs.mkdtempSync(path.join(os.tmpdir(), `gymnasium-resident-webgpu-${index + 1}-`));
    cleanup.profileRemoved = false;

    const runnerEnv = {
      ...process.env,
      LD_LIBRARY_PATH: process.env.LD_LIBRARY_PATH || DEFAULT_LD_LIBRARY_PATH,
      NO_HEADLESS: "1",
      VK_ICD_FILENAMES: process.env.VK_ICD_FILENAMES || DEFAULT_VK_ICD_FILENAMES,
      WASM_BINDGEN_TEST_ADDRESS: "127.0.0.1:0",
    };
    delete runnerEnv.DISPLAY;

    server = trackChild(
      childProcess.spawn(options.runner, [options.wasm, filter, "--nocapture"], {
        cwd: process.cwd(),
        detached: true,
        env: runnerEnv,
        stdio: ["ignore", "pipe", "pipe"],
      }),
      captures,
      "runnerOutput",
    );
    cleanup.serverStopped = false;
    attachCapture(server.stdout, captures, "runnerOutput");
    attachCapture(server.stderr, captures, "runnerOutput");

    const serverDeadline = Math.min(deadline, Date.now() + STARTUP_TIMEOUT_MS);
    let match;
    while (!match && remainingMs(serverDeadline) > 0) {
      assertTime(serverDeadline, "wasm test server startup", interrupted);
      if (server.spawnError) throw server.spawnError;
      match = captures.runnerOutput.match(/available at\s+(https?:\/\/[^\s"'<>]+)/i);
      if (match) break;
      if (hasExited(server)) {
        throw new Error(`wasm test runner exited before server startup: ${server.exitCode ?? server.signalCode}`);
      }
      await delay(Math.min(50, remainingMs(serverDeadline)));
    }
    if (!match) throw new Error("wasm test runner did not publish a server URL");
    const serverValue = match[1].replace(/[),.;]+$/, "");
    const serverLocation = localUrl(serverValue, "wasm test server URL");
    serverUrl = serverLocation.href;
    const response = await fetchLocal(serverUrl, deadline, "wasm test server HTTP request");
    if (!response.ok) throw new Error(`wasm test server returned HTTP ${response.status}`);

    const chromeEnv = { ...runnerEnv };
    chrome = trackChild(
      childProcess.spawn(options.chrome, [
        "--headless=new",
        "--remote-debugging-address=127.0.0.1",
        "--remote-debugging-port=0",
        `--user-data-dir=${profile}`,
        "--remote-allow-origins=*",
        "--enable-unsafe-webgpu",
        "--ignore-gpu-blocklist",
        "--use-angle=vulkan",
        "--enable-features=Vulkan,UseSkiaRenderer",
        "--disable-vulkan-surface",
        "--no-first-run",
        "--no-default-browser-check",
        "about:blank",
      ], {
        detached: true,
        env: chromeEnv,
        stdio: ["ignore", "ignore", "pipe"],
      }),
      captures,
      "chromeStderr",
    );
    cleanup.chromeStopped = false;
    attachCapture(chrome.stderr, captures, "chromeStderr");

    const startupDeadline = Math.min(deadline, Date.now() + STARTUP_TIMEOUT_MS);
    const devtools = await waitForDevToolsPort(profile, chrome, startupDeadline, interrupted);
    browser = new Cdp(devtools.browserUrl);
    const target = await pageTarget(devtools.port, startupDeadline, interrupted);
    page = new Cdp(target.webSocketDebuggerUrl);
    cleanup.browserClosed = false;
    cleanup.pageClosed = false;
    await page.send("Runtime.enable");
    await page.send("Log.enable");
    await page.send("Page.enable");
    page.on("Runtime.consoleAPICalled", ({ args }) => {
      state.consoleLines.push(args.map(consoleArgumentText).join(" "));
    });
    page.on("Log.entryAdded", ({ entry }) => {
      state.consoleLines.push(entry?.text ?? "");
    });
    page.on("Runtime.exceptionThrown", ({ exceptionDetails }) => {
      const exception = exceptionDetails?.exception;
      state.exceptions.push({
        text: exception?.description ?? exceptionDetails?.text ?? "unknown browser exception",
      });
    });

    await page.send("Page.navigate", { url: serverUrl }, Math.min(60_000, remainingMs(deadline)));
    terminal = await waitForTerminal(page, state, deadline, interrupted);
    if (!isExpectedTestResult(terminal.summary)) {
      throw new Error(`test result was not exactly one pass and zero failures: ${terminal.summary.text}`);
    }
    if (state.exceptions.length > 0) {
      throw new Error(`browser exception: ${state.exceptions[0].text}`);
    }
    const earlyRunnerError = unexpectedRunnerTermination(server);
    if (earlyRunnerError) throw earlyRunnerError;
    adapterEvidence = await readAdapterEvidence(page, browser, deadline);
    if (state.exceptions.length > 0) {
      throw new Error(`browser exception: ${state.exceptions[0].text}`);
    }
    const postAdapterRunnerError = unexpectedRunnerTermination(server);
    if (postAdapterRunnerError) throw postAdapterRunnerError;
    validatePhysicalAdapter(adapterEvidence, options.expectedVendor);
  } catch (caught) {
    error = caught;
  } finally {
    // Let page and runner events queued by the final CDP request settle before
    // asking either owned process to terminate. Their original exit state must
    // remain distinguishable from the cleanup signal below.
    await eventLoopTurn();
    const close = async (label, action) => {
      try {
        await action();
      } catch (caught) {
        cleanupErrors.push(`${label}: ${caught.stack ?? caught}`);
      }
    };
    if (browser) {
      await close("Browser.close", () => browser.send("Browser.close", {}, PROCESS_STOP_TIMEOUT_MS));
    }
    if (page) {
      await close("page CDP close", () => page.close());
      cleanup.pageClosed = true;
    }
    if (browser) {
      await close("browser CDP close", () => browser.close());
      cleanup.browserClosed = true;
    }
    if (chrome) {
      try {
        cleanup.chromeStopped = await stopOwnedProcess(chrome);
      } catch (caught) {
        cleanupErrors.push(`Chrome shutdown: ${caught.stack ?? caught}`);
      }
    }
    if (cleanup.chromeStopped && profile) {
      try {
        fs.rmSync(profile, { recursive: true, force: true, maxRetries: 3, retryDelay: 100 });
        cleanup.profileRemoved = !fs.existsSync(profile);
        if (!cleanup.profileRemoved) cleanupErrors.push(`Chrome profile remains: ${profile}`);
      } catch (caught) {
        cleanupErrors.push(`Chrome profile removal: ${caught.stack ?? caught}`);
      }
    }
    if (server) {
      try {
        cleanup.serverStopped = await stopOwnedProcess(server, (signal) => {
          server.cleanupSignals.push({ signal });
        });
        if (cleanup.serverStopped) await waitForChildExit(server, PROCESS_STOP_TIMEOUT_MS);
      } catch (caught) {
        cleanupErrors.push(`wasm test runner shutdown: ${caught.stack ?? caught}`);
      }
    }
  }

  // Cleanup itself can trigger a browser exception or expose a runner failure.
  // Make the acceptance decision only after those asynchronous operations have
  // completed and their final child state has been observed.
  await eventLoopTurn();
  if (!error && state.exceptions.length > 0) {
    error = new Error(`browser exception: ${state.exceptions[0].text}`);
  }
  const finalRunnerError = unexpectedRunnerTermination(server);
  if (!error && finalRunnerError) error = finalRunnerError;

  const cleanupOk = Object.values(cleanup).every(Boolean) && cleanupErrors.length === 0;
  if (!cleanupOk && !error) error = new Error("owned process or profile cleanup failed");
  const runnerTermination = childExitState(server);
  const runnerExitExpectedCleanup = runnerTermination
    ? cleanupTerminationExpected(server, runnerTermination)
    : null;
  const report = {
    schemaVersion: 1,
    outcome: error || !cleanupOk ? "failed" : "passed",
    filter,
    durationMs: Date.now() - startedAt,
    deadlineSeconds: options.timeoutSeconds,
    wasm: {
      path: options.wasm,
      bytes: options.wasmBytes,
      sha256: options.wasmSha256,
    },
    runner: options.runner,
    chrome: options.chrome,
    runnerExitCode: runnerTermination?.code ?? null,
    runnerExitSignal: runnerTermination?.signal ?? null,
    runnerExitExpectedCleanup,
    expectedVendor: options.expectedVendor,
    serverUrl,
    ownedProcesses: {
      runnerPid: server?.pid ?? null,
      chromePid: chrome?.pid ?? null,
      profile,
    },
    test: {
      summary: terminal?.summary ?? null,
      source: terminal?.source ?? null,
      exactOnePassZeroFail: isExpectedTestResult(terminal?.summary),
      exceptions: state.exceptions,
    },
    adapter: adapterEvidence?.adapter ?? null,
    chromeGpu: adapterEvidence?.chromeGpu ?? null,
    cleanup: { ...cleanup, ok: cleanupOk, errors: cleanupErrors },
    error: error ? String(error.stack ?? error) : null,
    evidence: evidencePaths,
  };
  const log = [
    `filter=${filter}`,
    `wasm_sha256=${options.wasmSha256}`,
    `server_url=${serverUrl ?? ""}`,
    `test_dom_output:\n${state.domOutput}`,
    `test_console_output:\n${state.consoleLines.join("\n")}`,
    `browser_exceptions:\n${state.exceptions.map((exception) => exception.text).join("\n")}`,
    `adapter=${JSON.stringify(adapterEvidence?.adapter ?? null)}`,
    `chrome_gpu=${JSON.stringify(adapterEvidence?.chromeGpu ?? null)}`,
    `runner_exit_code=${report.runnerExitCode}`,
    `runner_exit_signal=${report.runnerExitSignal ?? ""}`,
    `runner_exit_expected_cleanup=${report.runnerExitExpectedCleanup ?? ""}`,
    `runner_output:\n${captures.runnerOutput}`,
    `chrome_stderr:\n${captures.chromeStderr}`,
    `cleanup=${JSON.stringify(report.cleanup)}`,
    `error=${report.error ?? ""}`,
  ].join("\n\n");
  try {
    fs.mkdirSync(options.outputDir, { recursive: true });
    fs.writeFileSync(evidencePaths.log, `${log}\n`);
    fs.writeFileSync(evidencePaths.json, `${JSON.stringify(report, null, 2)}\n`);
  } catch (caught) {
    report.outcome = "failed";
    report.error = `${report.error ? `${report.error}\n` : ""}evidence write failed: ${caught.stack ?? caught}`;
    try {
      fs.writeFileSync(evidencePaths.json, `${JSON.stringify(report, null, 2)}\n`);
    } catch {
      // The original evidence write failure is already the reported result.
    }
  }
  return report;
}

async function main(argv = process.argv.slice(2)) {
  const options = parseArguments(argv);
  if (options.help) {
    process.stdout.write(USAGE);
    return 0;
  }
  fs.mkdirSync(options.outputDir, { recursive: true });
  let interrupted = false;
  const onSignal = () => {
    interrupted = true;
  };
  process.on("SIGINT", onSignal);
  process.on("SIGTERM", onSignal);
  const reports = [];
  try {
    for (let index = 0; index < options.filters.length; index += 1) {
      const report = await runFilter(options, options.filters[index], index, () => interrupted);
      reports.push(report);
      process.stdout.write(`${JSON.stringify({
        filter: report.filter,
        outcome: report.outcome,
        wasmSha256: report.wasm.sha256,
        adapter: report.adapter,
        cleanup: report.cleanup,
        evidence: report.evidence,
      })}\n`);
      if (report.outcome !== "passed" || interrupted) break;
    }
  } finally {
    process.off("SIGINT", onSignal);
    process.off("SIGTERM", onSignal);
  }
  if (interrupted || reports.length !== options.filters.length || reports.some((report) => report.outcome !== "passed")) {
    return 1;
  }
  return 0;
}

const invokedScript = process.argv[1] ? pathToFileURL(path.resolve(process.argv[1])).href : undefined;
if (import.meta.url === invokedScript) {
  main().then((exitCode) => {
    process.exitCode = exitCode;
  }).catch((error) => {
    process.stderr.write(`error: ${error.stack ?? error}\n\n${USAGE}`);
    process.exitCode = 2;
  });
}

export {
  Cdp,
  fetchLocal,
  isExpectedTestResult,
  main,
  parseArguments,
  runFilter,
  stopOwnedProcess,
  testSummaries,
};
