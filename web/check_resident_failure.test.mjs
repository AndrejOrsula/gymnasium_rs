// Browser-free unit tests for the resident failure gate's own control flow: argument
// validation, HTTP and unavailable outcomes, and browser-context cleanup. A fake Playwright
// browser stands in for Chromium; no page script runs here, so this is not WebGPU evidence.
import assert from "node:assert/strict";
import test from "node:test";
import { runResidentFailureGate } from "./check_resident_failure.mjs";

function fakeBrowser({ status = 200, probe, pageErrors = [], closeError } = {}) {
  const contexts = [];
  return {
    contexts,
    async newContext() {
      const context = {
        closed: false,
        async newPage() {
          const handlers = {};
          return {
            on(event, handler) { handlers[event] = handler; },
            async goto() {
              for (const error of pageErrors) handlers.pageerror?.(new Error(error));
              return { ok: () => status >= 200 && status < 300, status: () => status };
            },
            async waitForFunction() {},
            async evaluate() { return probe; },
          };
        },
        async close() {
          context.closed = true;
          if (closeError) throw new Error(closeError);
        },
      };
      contexts.push(context);
      return context;
    },
  };
}

const unavailableProbe = { outcome: "unavailable", unavailableReason: "navigator.gpu is unavailable", adapter: null };

test("rejects missing or malformed arguments before opening a browser context", async () => {
  const browser = fakeBrowser({ probe: unavailableProbe });
  const check = () => {};
  const cases = [
    [{ browser: {}, baseUrl: "http://site", check }, /browser must be a Playwright Browser/],
    [{ browser, baseUrl: "", check }, /baseUrl is required/],
    [{ browser, baseUrl: "http://site" }, /check callback is required/],
    [{ browser, baseUrl: "http://site", check, unavailable: "skip" }, /unavailable callback must be a function/],
  ];
  for (const [options, message] of cases) {
    await assert.rejects(runResidentFailureGate(options), (error) => error instanceof TypeError && message.test(error.message));
  }
  assert.equal(browser.contexts.length, 0);
});

test("an HTTP failure rejects with the probe record and closes its context", async () => {
  const browser = fakeBrowser({ status: 503, probe: unavailableProbe });
  await assert.rejects(
    runResidentFailureGate({ browser, baseUrl: "http://site", check: () => {} }),
    (error) => /site returned HTTP 503/.test(error.message) && error.residentFailureProbe?.outcome === "failed",
  );
  assert.deepEqual(browser.contexts.map(({ closed }) => closed), [true]);
});

test("an unavailable adapter is reported once and skips the device-loss probe", async () => {
  const browser = fakeBrowser({ probe: unavailableProbe });
  const reports = [];
  const checks = [];
  const outcome = await runResidentFailureGate({
    browser,
    baseUrl: "http://site",
    check: (...entry) => checks.push(entry),
    unavailable: (name, reason) => reports.push([name, reason]),
  });
  assert.equal(outcome.outcome, "unavailable");
  assert.deepEqual(reports, [["resident failure regression", "navigator.gpu is unavailable"]]);
  assert.deepEqual(checks, []);
  assert.equal(browser.contexts.length, 1, "no device-loss context opens when the first probe is unavailable");
  assert.equal(browser.contexts[0].closed, true);
});

test("page errors during an unavailable probe fail instead of passing as unavailable", async () => {
  const browser = fakeBrowser({ probe: unavailableProbe, pageErrors: ["boom"] });
  await assert.rejects(
    runResidentFailureGate({ browser, baseUrl: "http://site", check: () => {}, unavailable: () => {} }),
    (error) => /browser errors occurred during an unavailable resident probe/.test(error.message) &&
      error.residentFailureProbe?.pageErrors?.length === 1,
  );
  assert.equal(browser.contexts[0].closed, true);
});

test("a context that fails to close turns an unavailable outcome into a failure", async () => {
  const browser = fakeBrowser({ probe: unavailableProbe, closeError: "close failed" });
  await assert.rejects(
    runResidentFailureGate({ browser, baseUrl: "http://site", check: () => {}, unavailable: () => {} }),
    (error) => /resident probe browser context cleanup failed: .*close failed/s.test(error.message),
  );
});
