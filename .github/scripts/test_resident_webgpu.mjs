#!/usr/bin/env node

import assert from "node:assert/strict";
import crypto from "node:crypto";
import { spawn } from "node:child_process";
import { once } from "node:events";
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import vm from "node:vm";
import { ADAPTER_EVIDENCE_EXPRESSION, fetchLocal, runFilter, stopOwnedProcess } from "./run_resident_webgpu.mjs";

let syntheticMode = "healthy";
let syntheticMarker;
let syntheticAdapter;

function evaluateAdapterEvidence(adapter) {
  return vm.runInNewContext(ADAPTER_EVIDENCE_EXPRESSION, {
    navigator: { gpu: { requestAdapter: async () => adapter } },
  });
}

class FakeWebSocket {
  static OPEN = 1;

  constructor(url) {
    this.url = url;
    this.readyState = 0;
    this.listeners = new Map();
    queueMicrotask(() => {
      this.readyState = FakeWebSocket.OPEN;
      this.emit("open", {});
    });
  }

  addEventListener(type, listener) {
    const listeners = this.listeners.get(type) ?? [];
    listeners.push(listener);
    this.listeners.set(type, listeners);
  }

  emit(type, event) {
    for (const listener of this.listeners.get(type) ?? []) listener(event);
  }

  send(raw) {
    const message = JSON.parse(raw);
    const expression = message.params?.expression ?? "";
    let result = {};
    let response = Promise.resolve(result);
    let adapterProbe = false;
    if (message.method === "Runtime.evaluate" && expression.includes("document.getElementById")) {
      result = { result: { value: "test result: ok. 1 passed; 0 failed;" } };
    } else if (message.method === "Runtime.evaluate" && expression.includes("requestAdapter")) {
      adapterProbe = true;
      response = evaluateAdapterEvidence(syntheticAdapter).then((value) => ({ result: { value } }));
    } else if (message.method === "SystemInfo.getInfo") {
      result = { gpu: { devices: [{ driverVendor: "NVIDIA" }], featureStatus: { webgpu: "enabled_readback" } } };
    }
    if (!adapterProbe) response = Promise.resolve(result);
    if (message.method === "Runtime.evaluate" && expression.includes("document.getElementById")
      && syntheticMode === "stalled-main-thread") return;
    const responseDelay = message.method === "Runtime.evaluate"
      && expression.includes("document.getElementById") && syntheticMode === "slow-main-thread"
      ? 16_000 : 0;
    response.then((responseResult) => setTimeout(() => {
      this.emit("message", { data: JSON.stringify({ id: message.id, result: responseResult }) });
      if (adapterProbe && syntheticMode === "exception") {
        setTimeout(() => this.emit("message", {
          data: JSON.stringify({
            method: "Runtime.exceptionThrown",
            params: { exceptionDetails: { exception: { description: "TypeError: synthetic late exception" } } },
          }),
        }), 0);
      }
      if (adapterProbe && syntheticMode === "runner-exit") {
        setTimeout(() => fs.writeFileSync(syntheticMarker, "runner-exit-requested"), 0);
      }
    }, responseDelay));
  }

  close() {
    this.readyState = 3;
    this.emit("close", {});
  }
}

async function runSyntheticFilter(mode, timeoutSeconds = 5, adapter = {
  info: { vendor: "nvidia", architecture: "lovelace" },
  isFallbackAdapter: false,
}) {
  syntheticMode = mode;
  syntheticAdapter = adapter;
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "resident-runfilter-test-"));
  const wasm = path.join(root, "fake-wasm.js");
  const runner = path.join(root, "fake-runner.mjs");
  const chrome = path.join(root, "fake-chrome.mjs");
  syntheticMarker = path.join(root, "runner-exit-marker");
  const exitRecord = path.join(root, "runner-exit-record");
  fs.writeFileSync(wasm, "// fake wasm input\n");
  fs.writeFileSync(runner, `#!/usr/bin/env node
import fs from "node:fs";
import http from "node:http";
const marker = process.env.RUNNER_MARKER;
const exitRecord = process.env.RUNNER_EXIT_RECORD;
const stopMode = process.env.RUNNER_STOP_MODE;
const server = http.createServer((_req, res) => { res.writeHead(200); res.end(); });
server.listen(0, "127.0.0.1", () => {
  const address = server.address();
  console.log("Interactive browsers tests are now available at http://127.0.0.1:" + address.port + "/");
});
const poll = setInterval(() => {
  if (marker && fs.existsSync(marker)) {
    fs.writeFileSync(exitRecord, "runner-exiting-23");
    clearInterval(poll);
    process.exit(23);
  }
}, 1);
const stop = () => {
  clearInterval(poll);
  if (stopMode === "exit23") {
    process.exit(23);
  } else if (stopMode === "different-signal") {
    process.kill(process.pid, "SIGUSR2");
  } else {
    server.close(() => process.exit(0));
  }
};
if (stopMode !== "unhandled") {
  process.on("SIGTERM", stop);
  process.on("SIGINT", stop);
}
`);
  fs.writeFileSync(chrome, `#!/usr/bin/env node
import fs from "node:fs";
import path from "node:path";
const profileArg = process.argv.find((arg) => arg.startsWith("--user-data-dir="));
const profile = profileArg.slice("--user-data-dir=".length);
fs.mkdirSync(profile, { recursive: true });
fs.writeFileSync(path.join(profile, "DevToolsActivePort"), "43123\\n/devtools/browser/fake\\n");
setInterval(() => {}, 1000);
process.on("SIGTERM", () => process.exit(0));
process.on("SIGINT", () => process.exit(0));
`);
  fs.chmodSync(runner, 0o755);
  fs.chmodSync(chrome, 0o755);
  const wasmSha256 = crypto.createHash("sha256").update(fs.readFileSync(wasm)).digest("hex");
  const previousWebSocket = globalThis.WebSocket;
  const previousFetch = globalThis.fetch;
  const previousMarker = process.env.RUNNER_MARKER;
  const previousExitRecord = process.env.RUNNER_EXIT_RECORD;
  const previousStopMode = process.env.RUNNER_STOP_MODE;
  globalThis.WebSocket = FakeWebSocket;
  globalThis.fetch = async (input) => {
    if (String(input).endsWith("/json/list")) {
      return new Response(JSON.stringify([{
        type: "page", webSocketDebuggerUrl: "ws://127.0.0.1:43123/devtools/page/fake",
      }]));
    }
    return new Response("");
  };
  process.env.RUNNER_MARKER = syntheticMarker;
  process.env.RUNNER_EXIT_RECORD = exitRecord;
  process.env.RUNNER_STOP_MODE = {
    "cleanup-exit-23": "exit23",
    "cleanup-different-signal": "different-signal",
    "healthy-unhandled": "unhandled",
  }[mode] ?? "clean";
  try {
    const report = await runFilter({
      chrome,
      expectedVendor: "nvidia",
      filters: ["synthetic"],
      outputDir: path.join(root, "out"),
      runner,
      timeoutSeconds,
      wasm,
      wasmBytes: fs.statSync(wasm).size,
      wasmSha256,
    }, "synthetic", 0, () => false);
    const persisted = JSON.parse(fs.readFileSync(report.evidence.json, "utf8"));
    return { report, persisted, runnerExitRecord: fs.existsSync(exitRecord) };
  } finally {
    if (previousWebSocket === undefined) delete globalThis.WebSocket;
    else globalThis.WebSocket = previousWebSocket;
    if (previousFetch === undefined) delete globalThis.fetch;
    else globalThis.fetch = previousFetch;
    if (previousMarker === undefined) delete process.env.RUNNER_MARKER;
    else process.env.RUNNER_MARKER = previousMarker;
    if (previousExitRecord === undefined) delete process.env.RUNNER_EXIT_RECORD;
    else process.env.RUNNER_EXIT_RECORD = previousExitRecord;
    if (previousStopMode === undefined) delete process.env.RUNNER_STOP_MODE;
    else process.env.RUNNER_STOP_MODE = previousStopMode;
    fs.rmSync(root, { recursive: true, force: true });
    syntheticMarker = undefined;
    syntheticAdapter = undefined;
  }
}

test("browser adapter expression reads current info and legacy fallback status", async () => {
  const adapterInfo = { vendor: "nvidia", architecture: "lovelace" };
  assert.equal((await evaluateAdapterEvidence({ info: { ...adapterInfo, isFallbackAdapter: false }, isFallbackAdapter: true })).isFallbackAdapter, false);
  assert.equal((await evaluateAdapterEvidence({ info: { ...adapterInfo, isFallbackAdapter: true }, isFallbackAdapter: false })).isFallbackAdapter, true);
  assert.equal((await evaluateAdapterEvidence({ info: adapterInfo, isFallbackAdapter: false })).isFallbackAdapter, false);
  assert.equal((await evaluateAdapterEvidence({ info: adapterInfo, isFallbackAdapter: true })).isFallbackAdapter, true);
  assert.equal((await evaluateAdapterEvidence({ info: adapterInfo })).isFallbackAdapter, null);
});

test("missing fallback status fails closed and retains cleanup evidence", { concurrency: false, timeout: 15_000 }, async () => {
  const { report, persisted } = await runSyntheticFilter("healthy", 5, {
    info: { vendor: "nvidia", architecture: "lovelace" },
  });
  assert.equal(report.outcome, "failed");
  assert.match(report.error, /did not explicitly identify a physical WebGPU adapter/);
  assert.equal(report.cleanup.ok, true);
  assert.equal(persisted.adapter.isFallbackAdapter, null);
  assert.equal(persisted.cleanup.ok, true);
});

test("physical validation honors info status before the legacy property", { concurrency: false, timeout: 30_000 }, async () => {
  const infoFalseWins = await runSyntheticFilter("healthy", 5, {
    info: { vendor: "nvidia", architecture: "lovelace", isFallbackAdapter: false },
    isFallbackAdapter: true,
  });
  assert.equal(infoFalseWins.report.outcome, "passed");
  const infoTrueWins = await runSyntheticFilter("healthy", 5, {
    info: { vendor: "nvidia", architecture: "lovelace", isFallbackAdapter: true },
    isFallbackAdapter: false,
  });
  assert.equal(infoTrueWins.report.outcome, "failed");
  const legacyTrue = await runSyntheticFilter("healthy", 5, {
    info: { vendor: "nvidia", architecture: "lovelace" },
    isFallbackAdapter: true,
  });
  assert.equal(legacyTrue.report.outcome, "failed");
});

test("late browser exceptions fail after cleanup", { concurrency: false, timeout: 15_000 }, async () => {
  const { report, persisted } = await runSyntheticFilter("exception");
  assert.equal(report.outcome, "failed");
  assert.match(report.error, /browser exception: TypeError: synthetic late exception/);
  assert.equal(report.test.exceptions.length, 1);
  assert.equal(report.cleanup.ok, true);
  assert.equal(report.runnerExitCode, 0);
  assert.equal(report.runnerExitExpectedCleanup, true);
  assert.equal(persisted.outcome, "failed");
});

test("late nonzero runner exit fails after cleanup", { concurrency: false, timeout: 15_000 }, async () => {
  const { report, persisted, runnerExitRecord } = await runSyntheticFilter("runner-exit");
  assert.equal(report.outcome, "failed");
  assert.match(report.error, /wasm test runner exited with 23/);
  assert.equal(report.runnerExitCode, 23);
  assert.equal(report.runnerExitSignal, null);
  assert.equal(report.runnerExitExpectedCleanup, false);
  assert.equal(runnerExitRecord, true);
  assert.equal(report.cleanup.ok, true);
  assert.equal(persisted.runnerExitCode, 23);
});

test("healthy persistent runner termination passes as cleanup", { concurrency: false, timeout: 15_000 }, async () => {
  const { report, persisted, runnerExitRecord } = await runSyntheticFilter("healthy");
  assert.equal(report.outcome, "passed");
  assert.equal(report.error, null);
  assert.equal(report.cleanup.ok, true);
  assert.equal(report.runnerExitCode, 0);
  assert.equal(report.runnerExitSignal, null);
  assert.equal(report.runnerExitExpectedCleanup, true);
  assert.equal(runnerExitRecord, false);
  assert.equal(persisted.outcome, "passed");
});

test("synchronous WASM may occupy the page beyond the control-command timeout", {
  concurrency: false, timeout: 40_000,
}, async () => {
  const { report, persisted } = await runSyntheticFilter("slow-main-thread", 30);
  assert.equal(report.outcome, "passed");
  assert.equal(report.test.exactOnePassZeroFail, true);
  assert.equal(report.cleanup.ok, true);
  assert.equal(persisted.outcome, "passed");
});

test("an unresponsive page still fails at the overall test deadline", {
  concurrency: false, timeout: 15_000,
}, async () => {
  const { report, persisted } = await runSyntheticFilter("stalled-main-thread", 2);
  assert.equal(report.outcome, "failed");
  assert.match(report.error, /timed out|deadline/);
  assert.equal(report.test.exactOnePassZeroFail, false);
  assert.equal(report.cleanup.ok, true);
  assert.equal(persisted.outcome, "failed");
});

test("nonzero runner exit caused during cleanup still fails", { concurrency: false, timeout: 15_000 }, async () => {
  const { report, persisted } = await runSyntheticFilter("cleanup-exit-23");
  assert.equal(report.outcome, "failed");
  assert.match(report.error, /wasm test runner exited with 23/);
  assert.equal(report.runnerExitCode, 23);
  assert.equal(report.runnerExitSignal, null);
  assert.equal(report.runnerExitExpectedCleanup, false);
  assert.equal(report.cleanup.ok, true);
  assert.equal(persisted.outcome, "failed");
});

test("different runner signal during cleanup still fails", { concurrency: false, timeout: 15_000 }, async () => {
  const { report, persisted } = await runSyntheticFilter("cleanup-different-signal");
  assert.equal(report.outcome, "failed");
  assert.match(report.error, /wasm test runner terminated by SIGUSR2/);
  assert.equal(report.runnerExitCode, null);
  assert.equal(report.runnerExitSignal, "SIGUSR2");
  assert.equal(report.runnerExitExpectedCleanup, false);
  assert.equal(report.cleanup.ok, true);
  assert.equal(persisted.outcome, "failed");
});

test("healthy unhandled SIGTERM is accepted as cleanup", { concurrency: false, timeout: 15_000 }, async () => {
  const { report, persisted } = await runSyntheticFilter("healthy-unhandled");
  assert.equal(report.outcome, "passed");
  assert.equal(report.error, null);
  assert.equal(report.cleanup.ok, true);
  assert.equal(report.runnerExitCode, null);
  assert.equal(report.runnerExitSignal, "SIGTERM");
  assert.equal(report.runnerExitExpectedCleanup, true);
  assert.equal(persisted.outcome, "passed");
});

test("cleanup stops a surviving child after its group leader exits", {
  skip: process.platform !== "linux",
  timeout: 15_000,
}, async () => {
  const source = `
    const { spawn } = require("node:child_process");
    const child = spawn(process.execPath, ["-e", "setInterval(() => {}, 1000)"], {
      stdio: "ignore",
    });
    process.stdout.write(String(child.pid));
    child.unref();
  `;
  const leader = spawn(process.execPath, ["-e", source], {
    detached: true,
    stdio: ["ignore", "pipe", "inherit"],
  });
  let output = "";
  leader.stdout.on("data", (chunk) => { output += chunk; });
  try {
    await once(leader, "close");
    assert.equal(leader.exitCode, 0);
    const descendant = Number(output);
    assert.ok(descendant > 0);
    process.kill(descendant, 0);
    const cleanupSignals = [];
    assert.equal(await stopOwnedProcess(leader, (signal) => cleanupSignals.push(signal)), true);
    assert.deepEqual(cleanupSignals, []);
    try {
      const stat = fs.readFileSync(`/proc/${descendant}/stat`, "utf8");
      assert.match(stat.slice(stat.lastIndexOf(")") + 2), /^[ZX] /);
    } catch (error) {
      if (error.code !== "ENOENT") throw error;
    }
  } finally {
    await stopOwnedProcess(leader);
  }
});

test("a local response whose body stalls fails at the deadline", { concurrency: false, timeout: 15_000 }, async () => {
  const server = http.createServer((_request, response) => {
    response.writeHead(200, { "content-type": "text/plain" });
    response.write("partial");
  });
  server.listen(0, "127.0.0.1");
  await once(server, "listening");
  try {
    const url = `http://127.0.0.1:${server.address().port}/`;
    await assert.rejects(fetchLocal(url, Date.now() + 500, "stalled body"), /stalled body/);
  } finally {
    server.closeAllConnections();
    server.close();
  }
});
