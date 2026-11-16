// Focused actual-WASM regression for resident batch failure ownership.
// The caller supplies Chromium configured for the target WebGPU adapter and a URL serving the
// built site. This stays separate from the software-rendered site gate.
//
// HTTP failures are recorded with their URL, so Chrome's URL-less "Failed to load resource"
// console duplicate is skipped, and a URL the caller excuses (`excusedUrl`; check_site.mjs passes
// its root favicons) is not a fault. Nothing else is excused.
const watchPage = (page, pageErrors, consoleErrors, excusedUrl) => {
  page.on("pageerror", (error) => pageErrors.push(error?.stack ?? error?.message ?? String(error)));
  page.on("console", (entry) => {
    if (entry.type() === "error" && !/^Failed to load resource/.test(entry.text())) consoleErrors.push(entry.text());
  });
  page.on("response", (response) => {
    if (response.status() >= 400 && !excusedUrl(response.url())) consoleErrors.push(`http ${response.status()}: ${response.url()}`);
  });
};

export async function runResidentFailureGate({ browser, baseUrl, check, unavailable, excusedUrl = () => false }) {
  if (!browser || typeof browser.newContext !== "function") throw new TypeError("browser must be a Playwright Browser");
  if (typeof baseUrl !== "string" || !baseUrl) throw new TypeError("baseUrl is required");
  if (typeof check !== "function") throw new TypeError("check callback is required");
  if (unavailable !== undefined && typeof unavailable !== "function") throw new TypeError("unavailable callback must be a function");
  if (typeof excusedUrl !== "function") throw new TypeError("excusedUrl must be a function");

  let context;
  let page;
  let lossContext;
  let lossPage;
  let result;
  let lossResult;
  let lossUnavailableReason;
  let failure;
  let contextError;
  let lossContextError;
  const checks = {};
  const pageErrors = [];
  const consoleErrors = [];
  const lossPageErrors = [];
  const lossConsoleErrors = [];
  const record = (name, passed, details = null) => {
    checks[name] = { passed: Boolean(passed), details };
    check(name, Boolean(passed), details);
  };
  try {
    context = await browser.newContext();
    page = await context.newPage();
    watchPage(page, pageErrors, consoleErrors, excusedUrl);
    const response = await page.goto(baseUrl, { waitUntil: "load", timeout: 90_000 });
    if (!response?.ok()) throw new Error(`site returned HTTP ${response?.status() ?? "no response"}`);
    await page.waitForFunction(() => Boolean(window.wasmBindings?.Swarm), null, { timeout: 90_000 });

    result = await page.evaluate(async () => {
      const equal = (left, right) => left.length === right.length && left.every((value, index) => Object.is(value, right[index]));
      const message = (error) => String(error?.message ?? error);
      const attempt = async (operation) => {
        try {
          await operation();
          return null;
        } catch (error) {
          return message(error);
        }
      };
      const describeAdapter = (adapter) => {
        if (!adapter) return null;
        const info = adapter.info ?? {};
        return {
          vendor: info.vendor ?? "",
          device: info.device ?? "",
          architecture: info.architecture ?? "",
          description: info.description ?? "",
          isFallbackAdapter: info.isFallbackAdapter ?? null,
          legacyIsFallbackAdapter: adapter.isFallbackAdapter ?? null,
        };
      };
      const unavailableError = (reason) => Object.assign(new Error(reason), { residentUnavailable: true });
      const wasm = window.wasmBindings;
      const gpu = navigator.gpu;
      const data = { adapterCreations: [], blocked: {}, freed: true, mapOverridesRestored: [] };
      if (!gpu) return { ...data, outcome: "unavailable", unavailableReason: "navigator.gpu is unavailable" };

      const swarms = [];
      let requestDescriptor;
      let originalRequest;
      let requestOverridden = false;
      let activeCreation;
      let mapDescriptor;
      const mapPrototype = globalThis.GPUBuffer?.prototype;
      const requestRestored = () => {
        const current = Object.getOwnPropertyDescriptor(gpu, "requestAdapter");
        return requestDescriptor
          ? ("value" in requestDescriptor
            ? current?.value === requestDescriptor.value && current?.get === requestDescriptor.get
            : current?.get === requestDescriptor.get && current?.set === requestDescriptor.set)
          : !current && gpu.requestAdapter === originalRequest;
      };
      const restoreRequest = () => {
        if (requestDescriptor) Object.defineProperty(gpu, "requestAdapter", requestDescriptor);
        else delete gpu.requestAdapter;
        requestOverridden = false;
        data.requestAdapterRestored = requestRestored();
        if (!data.requestAdapterRestored) throw new Error("navigator.gpu.requestAdapter identity was not restored");
      };
      const makeSwarm = async () => {
        const creation = { adapters: [] };
        data.adapterCreations.push(creation);
        activeCreation = creation;
        try {
          const swarm = await wasm.Swarm.create("pendulum", 4, 42, "cubecl-gpu");
          swarms.push(swarm);
          return swarm;
        } catch (error) {
          if (creation.adapters.includes(null)) throw unavailableError("WebGPU returned no adapter for resident swarm creation");
          throw error;
        } finally {
          activeCreation = null;
        }
      };
      const injectMapFailure = async (operation, cause) => {
        const descriptor = Object.getOwnPropertyDescriptor(mapPrototype, "mapAsync");
        mapDescriptor = descriptor;
        if (!descriptor?.value || !descriptor.configurable) throw new Error("GPUBuffer.mapAsync cannot be safely intercepted");
        const probe = { calls: 0, injected: false, rejected: false, error: null, restored: false };
        Object.defineProperty(mapPrototype, "mapAsync", {
          ...descriptor,
          value: function (...args) {
            probe.calls += 1;
            if (!probe.injected) {
              probe.injected = true;
              return Promise.reject(new DOMException(cause, "AbortError"));
            }
            return descriptor.value.apply(this, args);
          },
        });
        try {
          await operation();
        } catch (error) {
          probe.rejected = true;
          probe.error = message(error);
        } finally {
          Object.defineProperty(mapPrototype, "mapAsync", descriptor);
          probe.restored = Object.getOwnPropertyDescriptor(mapPrototype, "mapAsync")?.value === descriptor.value;
          data.mapOverridesRestored.push(probe.restored);
        }
        return probe;
      };

      try {
        if (!mapPrototype) throw new Error("GPUBuffer is unavailable despite navigator.gpu");
        requestDescriptor = Object.getOwnPropertyDescriptor(gpu, "requestAdapter");
        originalRequest = gpu.requestAdapter;
        requestOverridden = true;
        Object.defineProperty(gpu, "requestAdapter", {
          configurable: true,
          writable: true,
          value: async function (...args) {
            const adapter = await originalRequest.apply(this, args);
            if (activeCreation) activeCreation.adapters.push(describeAdapter(adapter));
            return adapter;
          },
        });
        const control = await makeSwarm();
        const failed = await makeSwarm();
        const independent = await makeSwarm();
        restoreRequest();

        const usedAdapters = data.adapterCreations.flatMap((creation) => creation.adapters);
        data.usedAdapters = usedAdapters;
        data.adapter = usedAdapters.at(-1) ?? null;
        if (usedAdapters.some((adapter) => adapter === null)) {
          throw unavailableError("WebGPU returned no adapter for resident swarm creation");
        }
        if (!usedAdapters.length) throw new Error("resident creation did not request an observable WebGPU adapter");
        if (usedAdapters.some((adapter) => adapter.isFallbackAdapter === true)) {
          throw unavailableError("no non-fallback WebGPU adapter is available to resident swarm creation");
        }
        if (usedAdapters.some((adapter) => adapter.isFallbackAdapter !== false)) {
          throw new Error(`resident adapter did not explicitly report non-fallback status: ${JSON.stringify(usedAdapters)}`);
        }
        const softwareLabels = ["swiftshader", "llvmpipe", "lavapipe", "software", "microsoft basic render"];
        if (usedAdapters.some((adapter) => softwareLabels.some((label) =>
          JSON.stringify(adapter).toLowerCase().includes(label)))) {
          throw new Error(`resident adapter label indicates software despite non-fallback status: ${JSON.stringify(usedAdapters)}`);
        }
        data.hardwareAdapter = true;
        if ([control, failed, independent].some((swarm) => swarm.simulator() !== "cubecl-gpu")) {
          throw new Error("the actual WASM bridge did not construct CubeCL GPU swarms");
        }

        await control.stepAsync("manual", new Float32Array([1]), 1);
        await independent.stepAsync("manual", new Float32Array([1]), 1);
        await failed.stepAsync("manual", new Float32Array([1]), 1);
        const oldObservation = Array.from(failed.observation(0));
        const oldTransition = Array.from(failed.lastTransition(0));
        const oldTotal = failed.totalSteps();
        if (!equal(oldObservation, Array.from(control.observation(0)))) throw new Error("same-seed first successful steps disagree");

        const stepProbe = await injectMapFailure(
          () => failed.stepAsync("manual", new Float32Array([1]), 1),
          "resident step probe rejection",
        );
        data.stepFailure = stepProbe;
        data.failedStepReadsStayedLastGood = equal(Array.from(failed.observation(0)), oldObservation) &&
          equal(Array.from(failed.lastTransition(0)), oldTransition) && failed.totalSteps() === oldTotal;
        data.blocked = {};
        const blockedOperations = {
          "refresh": () => failed.refresh(),
          "async step": () => failed.stepAsync("manual", new Float32Array([1]), 1),
          "sync step": () => failed.step("manual", new Float32Array([1]), 1),
          "reset": () => failed.reset(),
          "parameter write": () => failed.setParam("gravity", 9.8),
          "heuristic write": () => failed.setHeuristicValues(new Float32Array(failed.heuristicValues())),
          "heuristic reset": () => failed.resetHeuristic(),
          "editable policy write": () => failed.setEditableWeights(new Float32Array(failed.editableWeights())),
          "editable policy reset": () => failed.resetEditablePolicy(),
          "randomize": () => failed.randomize(0.5, 43),
          // Four lanes, two columns; both axes are searchable Pendulum Dynamic f64 parameters.
          "sweep": () => failed.sweep("gravity", 5, 15, "mass", 0.5, 2, 2),
          "clear returns": () => failed.clearPolicyReturns(),
        };
        for (const [name, operation] of Object.entries(blockedOperations)) data.blocked[name] = await attempt(operation);
        data.failedStepReadsStillLastGood = equal(Array.from(failed.observation(0)), oldObservation) &&
          equal(Array.from(failed.lastTransition(0)), oldTransition) && failed.totalSteps() === oldTotal;

        await control.stepAsync("manual", new Float32Array([1]), 1);
        await independent.stepAsync("manual", new Float32Array([1]), 1);
        data.independentStillWorks = equal(Array.from(independent.observation(0)), Array.from(control.observation(0))) &&
          independent.totalSteps() === control.totalSteps();
        const rebuilt = await makeSwarm();
        await rebuilt.stepAsync("manual", new Float32Array([1]), 1);
        data.rebuiltStillWorks = equal(Array.from(rebuilt.observation(0)), oldObservation) &&
          equal(Array.from(rebuilt.lastTransition(0)), oldTransition) && rebuilt.totalSteps() === oldTotal;

        const refreshControl = await makeSwarm();
        const refreshRetry = await makeSwarm();
        const refreshLastGood = Array.from(refreshRetry.observation(0));
        refreshControl.reset();
        refreshRetry.reset();
        data.refreshFailure = await injectMapFailure(
          () => refreshRetry.refresh(),
          "resident refresh probe rejection",
        );
        data.refreshFailureKeptLastGood = equal(Array.from(refreshRetry.observation(0)), refreshLastGood);
        await refreshControl.refresh();
        data.refreshRetryError = await attempt(() => refreshRetry.refresh());
        data.refreshRetryMatchesControl = data.refreshRetryError === null &&
          equal(Array.from(refreshRetry.observation(0)), Array.from(refreshControl.observation(0)));
        data.outcome = "passed";
      } catch (error) {
        if (error?.residentUnavailable) {
          data.outcome = "unavailable";
          data.unavailableReason = message(error);
        } else {
          data.outcome = "failed";
          data.error = error?.stack ?? String(error);
        }
      } finally {
        if (requestOverridden) {
          try { restoreRequest(); }
          catch (error) { data.restoreAdapterError = message(error); }
        } else if (originalRequest) {
          data.requestAdapterRestored ??= requestRestored();
        }
        if (mapDescriptor) {
          try {
            Object.defineProperty(mapPrototype, "mapAsync", mapDescriptor);
            data.mapOverrideRestoredAfterCleanup = Object.getOwnPropertyDescriptor(mapPrototype, "mapAsync")?.value === mapDescriptor.value;
          } catch (error) { data.restoreMapError = message(error); }
        }
        for (const swarm of swarms) {
          try { swarm.free(); }
          catch (error) {
            data.freed = false;
            data.freeError = `${data.freeError ? `${data.freeError}; ` : ""}${message(error)}`;
          }
        }
      }
      data.cleanupOk = data.freed && !data.restoreAdapterError && !data.restoreMapError &&
        data.requestAdapterRestored !== false && data.mapOverrideRestoredAfterCleanup !== false && data.mapOverridesRestored.every(Boolean);
      if (!data.cleanupOk && data.outcome === "unavailable") {
        data.outcome = "failed";
        data.error = "resident adapter was unavailable but probe cleanup or override restoration failed";
      } else if (!data.cleanupOk) {
        data.outcome = "failed";
        data.error ??= "resident probe cleanup or override restoration failed";
      }
      return data;
    });

    if (result.outcome === "unavailable") {
      if (pageErrors.length || consoleErrors.length) {
        throw new Error("browser errors occurred during an unavailable resident probe");
      }
    } else {
      const rebuildRequirement = "rebuild the swarm before retrying";
      const stepFailureError = result.stepFailure?.error;
      record("non-fallback adapter used by resident creation is physical and not software-labelled",
        result.hardwareAdapter === true, result.usedAdapters);
      record("injected step mapAsync failure retained its cause and rejected", result.stepFailure?.injected === true &&
        result.stepFailure?.rejected === true && result.stepFailure?.calls > 0 &&
        typeof stepFailureError === "string" && stepFailureError.includes("CubeCL readback failed:"), result.stepFailure);
      record("first failed-operation error retains original cause and rebuild requirement",
        typeof stepFailureError === "string" && result.blocked?.refresh?.includes(stepFailureError) &&
          result.blocked?.refresh?.includes(rebuildRequirement), result.blocked?.refresh);
      record("poisoned batch blocks refresh, step, reset, parameter/policy mutation, randomize, sweep and clear with cause and rebuild requirement",
        Object.values(result.blocked ?? {}).length === 12 && Object.values(result.blocked).every((error) =>
          typeof stepFailureError === "string" && error?.includes(stepFailureError) && error.includes(rebuildRequirement)), result.blocked);
      record("failed step and blocked operations keep last-good host reads",
        result.failedStepReadsStayedLastGood === true && result.failedStepReadsStillLastGood === true);
      record("independent resident batch remains usable", result.independentStillWorks === true);
      record("freshly rebuilt resident batch remains usable", result.rebuiltStillWorks === true);
      record("injected observation-only refresh failure retained its cause and rejected",
        result.refreshFailure?.injected === true && result.refreshFailure?.rejected === true && result.refreshFailure?.calls > 0 &&
          result.refreshFailure?.error?.includes("CubeCL readback failed:"), result.refreshFailure);
      record("failed observation-only refresh kept last-good host reads and remains retryable against control",
        result.refreshFailureKeptLastGood === true && result.refreshRetryError === null && result.refreshRetryMatchesControl === true, {
          error: result.refreshRetryError,
          matchesControl: result.refreshRetryMatchesControl,
        });
      record("resident browser has no page errors or unexpected console errors", pageErrors.length === 0 && consoleErrors.length === 0, {
        pageErrors,
        consoleErrors,
      });
      record("all resident swarms were freed and browser overrides restored by identity",
        result.cleanupOk === true && result.requestAdapterRestored === true && result.mapOverridesRestored?.every(Boolean) === true, {
          freed: result.freed,
          freeError: result.freeError,
          requestAdapterRestored: result.requestAdapterRestored,
          mapOverridesRestored: result.mapOverridesRestored,
          mapOverrideRestoredAfterCleanup: result.mapOverrideRestoredAfterCleanup,
          restoreAdapterError: result.restoreAdapterError,
          restoreMapError: result.restoreMapError,
        });

      lossContext = await browser.newContext();
      lossPage = await lossContext.newPage();
      watchPage(lossPage, lossPageErrors, lossConsoleErrors, excusedUrl);
      const lossResponse = await lossPage.goto(baseUrl, { waitUntil: "load", timeout: 90_000 });
      if (!lossResponse?.ok()) throw new Error(`device-loss site returned HTTP ${lossResponse?.status() ?? "no response"}`);
      await lossPage.waitForFunction(() => Boolean(window.wasmBindings?.Swarm), null, { timeout: 90_000 });
      lossResult = await lossPage.evaluate(async () => {
        const message = (error) => String(error?.message ?? error);
        const equal = (left, right) => left.length === right.length && left.every((value, index) => Object.is(value, right[index]));
        const timeout = (promise, milliseconds, label) => {
          let timer;
          return Promise.race([
            promise,
            new Promise((_, reject) => {
              timer = setTimeout(() => reject(new Error(`${label} timed out after ${milliseconds} ms`)), milliseconds);
            }),
          ]).finally(() => clearTimeout(timer));
        };
        const attempt = async (operation, label) => {
          try {
            await timeout(Promise.resolve().then(operation), 30_000, label);
            return null;
          } catch (error) {
            return message(error);
          }
        };
        const describeAdapter = (adapter) => {
          if (!adapter) return null;
          const info = adapter.info ?? {};
          return {
            vendor: info.vendor ?? "",
            device: info.device ?? "",
            architecture: info.architecture ?? "",
            description: info.description ?? "",
            isFallbackAdapter: info.isFallbackAdapter ?? null,
            legacyIsFallbackAdapter: adapter.isFallbackAdapter ?? null,
          };
        };
        const unavailableError = (reason) => Object.assign(new Error(reason), { residentUnavailable: true });
        const data = {
          outcome: "failed",
          capturedDevices: 0,
          overrideRestored: {},
          cleanupOk: true,
          freed: true,
        };
        const swarms = [];
        const gpu = navigator.gpu;
        let requestAdapterDescriptor;
        let originalRequestAdapter;
        let requestAdapterOverridden = false;
        let activeCreation;
        let adapterPrototype;
        let requestDeviceDescriptor;
        let requestDeviceOverridden = false;
        if (!gpu) return { ...data, outcome: "unavailable", unavailableReason: "navigator.gpu is unavailable" };
        const restoreAdapterRequest = () => {
          if (requestAdapterDescriptor) Object.defineProperty(gpu, "requestAdapter", requestAdapterDescriptor);
          else delete gpu.requestAdapter;
          requestAdapterOverridden = false;
          const current = Object.getOwnPropertyDescriptor(gpu, "requestAdapter");
          data.overrideRestored.requestAdapter = requestAdapterDescriptor
            ? ("value" in requestAdapterDescriptor
              ? current?.value === requestAdapterDescriptor.value && current?.get === requestAdapterDescriptor.get
              : current?.get === requestAdapterDescriptor.get && current?.set === requestAdapterDescriptor.set)
            : !current && gpu.requestAdapter === originalRequestAdapter;
          if (!data.overrideRestored.requestAdapter) throw new Error("navigator.gpu.requestAdapter identity was not restored");
        };
        const restoreDeviceRequest = () => {
          if (requestDeviceDescriptor) Object.defineProperty(adapterPrototype, "requestDevice", requestDeviceDescriptor);
          requestDeviceOverridden = false;
          data.overrideRestored.requestDevice = Object.getOwnPropertyDescriptor(adapterPrototype, "requestDevice")?.value === requestDeviceDescriptor?.value;
          if (!data.overrideRestored.requestDevice) throw new Error("GPUAdapter.requestDevice identity was not restored");
        };
        const makeSwarm = async () => {
          const creation = { adapters: [], devices: [] };
          activeCreation = creation;
          try {
            const swarm = await timeout(
              window.wasmBindings.Swarm.create("pendulum", 4, 42, "cubecl-gpu"),
              90_000,
              "device-loss resident creation",
            );
            swarms.push(swarm);
            return { swarm, creation };
          } catch (error) {
            if (creation.adapters.includes(null)) throw unavailableError("WebGPU returned no adapter for device-loss resident creation");
            throw error;
          } finally {
            activeCreation = null;
          }
        };
        try {
          adapterPrototype = globalThis.GPUAdapter?.prototype;
          if (!adapterPrototype) throw new Error("GPUAdapter.prototype is unavailable; cannot capture resident device");
          requestAdapterDescriptor = Object.getOwnPropertyDescriptor(gpu, "requestAdapter");
          originalRequestAdapter = gpu.requestAdapter;
          requestDeviceDescriptor = Object.getOwnPropertyDescriptor(adapterPrototype, "requestDevice");
          if (!originalRequestAdapter || !requestDeviceDescriptor?.value || !requestDeviceDescriptor.configurable) {
            throw new Error("WebGPU adapter/device request methods cannot be safely intercepted");
          }
          Object.defineProperty(gpu, "requestAdapter", {
            configurable: true,
            writable: true,
            value: async function (...args) {
              const adapter = await originalRequestAdapter.apply(this, args);
              if (activeCreation) activeCreation.adapters.push(describeAdapter(adapter));
              return adapter;
            },
          });
          requestAdapterOverridden = true;
          Object.defineProperty(adapterPrototype, "requestDevice", {
            ...requestDeviceDescriptor,
            value: async function (...args) {
              const device = await requestDeviceDescriptor.value.apply(this, args);
              if (activeCreation) activeCreation.devices.push(device);
              return device;
            },
          });
          requestDeviceOverridden = true;

          const { swarm, creation } = await makeSwarm();
          restoreDeviceRequest();
          restoreAdapterRequest();
          data.adapter = creation.adapters.at(-1) ?? null;
          data.capturedDevices = creation.devices.length;
          data.simulator = swarm.simulator();
          data.deviceHasDestroy = typeof creation.devices[0]?.destroy === "function";
          if (creation.adapters.includes(null)) throw unavailableError("WebGPU returned no adapter for device-loss resident creation");
          if (data.adapter?.isFallbackAdapter === true) throw unavailableError("no physical non-fallback adapter is available for device-loss probe");
          if (data.adapter?.isFallbackAdapter !== false) throw new Error(`device-loss adapter did not explicitly report non-fallback status: ${JSON.stringify(data.adapter)}`);
          const softwareLabels = ["swiftshader", "llvmpipe", "lavapipe", "software", "microsoft basic render"];
          if (softwareLabels.some((label) => JSON.stringify(data.adapter).toLowerCase().includes(label))) {
            throw new Error(`device-loss adapter label indicates software despite non-fallback status: ${JSON.stringify(data.adapter)}`);
          }
          if (data.simulator !== "cubecl-gpu") throw new Error("device-loss probe did not construct a CubeCL GPU swarm");
          if (creation.devices.length !== 1 || !data.deviceHasDestroy) {
            throw new Error(`resident device capture/destroy unavailable: ${creation.devices.length} devices`);
          }
          data.physicalAdapter = true;

          await timeout(swarm.stepAsync("manual", new Float32Array([1]), 1), 30_000, "initial device-loss probe step");
          const lastGood = {
            observation: Array.from(swarm.observation(0)),
            transition: Array.from(swarm.lastTransition(0)),
            totalSteps: swarm.totalSteps(),
          };
          const device = creation.devices[0];
          const lostPromise = device.lost;
          if (!lostPromise || typeof lostPromise.then !== "function") throw new Error("captured GPUDevice.lost promise is unavailable");
          device.destroy();
          const lost = await timeout(lostPromise, 15_000, "GPUDevice.lost");
          data.loss = { reason: String(lost?.reason ?? ""), message: String(lost?.message ?? "") };
          if (data.loss.reason !== "destroyed") {
            throw new Error(`GPUDevice.destroy() resolved GPUDevice.lost with reason ${JSON.stringify(data.loss.reason)}, expected "destroyed"`);
          }

          // Force one real resident operation after loss, then verify every admission path reports
          // the same sticky device cause instead of mutating host state or taking a busy batch.
          data.deviceOperationError = await attempt(
            () => swarm.stepAsync("manual", new Float32Array([1]), 1),
            "resident operation after device loss",
          );
          data.blocked = {};
          const operations = {
            "parameter write": () => swarm.setParam("gravity", 9.8),
            "reset": () => swarm.reset(),
            "heuristic write": () => swarm.setHeuristicValues(new Float32Array(swarm.heuristicValues())),
            "heuristic reset": () => swarm.resetHeuristic(),
            "editable policy write": () => swarm.setEditableWeights(new Float32Array(swarm.editableWeights())),
            "editable policy reset": () => swarm.resetEditablePolicy(),
            "randomize": () => swarm.randomize(0.5, 43),
            "sweep": () => swarm.sweep("gravity", 5, 15, "mass", 0.5, 2, 2),
            "clear returns": () => swarm.clearPolicyReturns(),
            "refresh": () => swarm.refresh(),
            "sync step": () => swarm.step("manual", new Float32Array([1]), 1),
          };
          for (const [name, operation] of Object.entries(operations)) {
            data.blocked[name] = await attempt(operation, `post-loss ${name}`);
          }
          data.lastGoodPreserved = equal(Array.from(swarm.observation(0)), lastGood.observation) &&
            equal(Array.from(swarm.lastTransition(0)), lastGood.transition) && swarm.totalSteps() === lastGood.totalSteps;
          const replacement = await timeout(
            window.wasmBindings.Swarm.create("pendulum", 4, 42, "cubecl-gpu"),
            90_000,
            "replacement resident creation",
          );
          swarms.push(replacement);
          data.replacementSimulator = replacement.simulator();
          await timeout(replacement.stepAsync("manual", new Float32Array([1]), 1), 30_000, "replacement resident step");
          data.replacementHealthy = replacement.simulator() === "cubecl-gpu" &&
            replacement.totalSteps() === lastGood.totalSteps &&
            equal(Array.from(replacement.observation(0)), lastGood.observation) &&
            equal(Array.from(replacement.lastTransition(0)), lastGood.transition);
          data.outcome = "passed";
        } catch (error) {
          if (error?.residentUnavailable) {
            data.outcome = "unavailable";
            data.unavailableReason = message(error);
          } else {
            data.outcome = "failed";
            data.error = error?.stack ?? String(error);
          }
        } finally {
          if (requestDeviceOverridden) {
            try { restoreDeviceRequest(); }
            catch (error) { data.restoreDeviceRequestError = message(error); }
          }
          if (requestAdapterOverridden) {
            try { restoreAdapterRequest(); }
            catch (error) { data.restoreAdapterRequestError = message(error); }
          } else if (originalRequestAdapter) {
            data.overrideRestored.requestAdapter ??= requestAdapterDescriptor
              ? Object.getOwnPropertyDescriptor(gpu, "requestAdapter")?.value === requestAdapterDescriptor.value
              : !Object.getOwnPropertyDescriptor(gpu, "requestAdapter") && gpu.requestAdapter === originalRequestAdapter;
          }
          for (const swarm of swarms) {
            try { swarm.free(); }
            catch (error) {
              data.freed = false;
              data.freeError = `${data.freeError ? `${data.freeError}; ` : ""}${message(error)}`;
            }
          }
          data.cleanupOk = data.freed && !data.restoreDeviceRequestError && !data.restoreAdapterRequestError &&
            data.overrideRestored.requestAdapter === true && data.overrideRestored.requestDevice === true;
        }
        if (!data.cleanupOk && data.outcome === "unavailable") {
          data.outcome = "failed";
          data.error = "device-loss probe cleanup or override restoration failed";
        } else if (!data.cleanupOk) {
          data.outcome = "failed";
          data.error ??= "device-loss probe cleanup or override restoration failed";
        }
        return data;
      });
      if (lossResult.outcome === "unavailable") {
        lossUnavailableReason = lossResult.unavailableReason ?? "physical adapter unavailable to device-loss probe";
      } else {
        const deviceError = lossResult.deviceOperationError;
        const blockedErrors = Object.values(lossResult.blocked ?? {});
        record("device loss was induced on the captured physical resident GPU device",
          lossResult.physicalAdapter === true && lossResult.capturedDevices === 1 && lossResult.deviceHasDestroy === true &&
            lossResult.loss?.reason === "destroyed" && lossResult.simulator === "cubecl-gpu", {
            adapter: lossResult.adapter,
            capturedDevices: lossResult.capturedDevices,
            loss: lossResult.loss,
            simulator: lossResult.simulator,
          });
        record("resident device operation after loss reports the sticky cause and rebuild requirement",
          typeof deviceError === "string" && /device lost/i.test(deviceError) &&
            deviceError.includes("rebuild the swarm before retrying"), deviceError);
        record("host and policy edits, refresh, and synchronous step refuse with the same loss error",
          blockedErrors.length === 11 && blockedErrors.every((error) => error === deviceError), lossResult.blocked);
        record("device-loss refusals preserve last-good observations, transition, and step count",
          lossResult.lastGoodPreserved === true);
        record("fresh swarm replaces the failed connection and steps successfully",
          lossResult.replacementHealthy === true && lossResult.replacementSimulator === "cubecl-gpu", {
            simulator: lossResult.replacementSimulator,
            healthy: lossResult.replacementHealthy,
          });
      }
      record("device-loss page has no page errors or unexpected console errors",
        lossPageErrors.length === 0 && lossConsoleErrors.length === 0, {
          pageErrors: lossPageErrors,
          consoleErrors: lossConsoleErrors,
        });
      record("device-loss swarms were freed and any request overrides restored by identity",
        lossResult.cleanupOk === true && (lossResult.overrideRestored?.requestAdapter ?? true) === true &&
          (lossResult.overrideRestored?.requestDevice ?? true) === true, {
          freed: lossResult.freed,
          freeError: lossResult.freeError,
          overrides: lossResult.overrideRestored,
          restoreAdapterError: lossResult.restoreAdapterRequestError,
          restoreDeviceError: lossResult.restoreDeviceRequestError,
        });
      if (lossResult.error) throw new Error(lossResult.error);
      if (result.error) throw new Error(result.error);
      if (Object.values(checks).some(({ passed }) => !passed)) throw new Error("one or more resident failure checks failed");
    }
  } catch (error) {
    failure = error;
  } finally {
    if (lossContext) {
      try { await lossContext.close(); }
      catch (error) { lossContextError = error?.stack ?? String(error); }
    }
    if (context) {
      try { await context.close(); }
      catch (error) { contextError = error?.stack ?? String(error); }
    }
  }
  if (lossContextError) failure ??= new Error(`resident device-loss browser context cleanup failed: ${lossContextError}`);
  if (contextError) failure ??= new Error(`resident probe browser context cleanup failed: ${contextError}`);
  if (lossUnavailableReason && !failure) {
    const details = { reason: lossUnavailableReason, probe: lossResult, checks };
    try { unavailable?.("resident device-loss regression", lossUnavailableReason, details); }
    catch (error) { failure = error; }
    if (!failure) {
      return { outcome: "unavailable", adapter: result?.adapter ?? null, checks, result, lossResult };
    }
  }
  if (failure) {
    const reportedFailure = failure instanceof Error ? failure : new Error(String(failure));
    reportedFailure.residentFailureProbe = {
      outcome: result?.outcome ?? "failed",
      adapter: result?.adapter ?? null,
      checks,
      pageErrors,
      consoleErrors,
      lossPageErrors,
      lossConsoleErrors,
      lossContextError,
      contextError,
      failure: { message: String(failure?.message ?? failure), stack: failure?.stack ?? null },
      result,
      lossResult,
    };
    throw reportedFailure;
  }
  if (result.outcome === "unavailable") {
    const details = { reason: result.unavailableReason, probe: result };
    try { unavailable?.("resident failure regression", result.unavailableReason, details); }
    catch (error) {
      const reportedFailure = error instanceof Error ? error : new Error(String(error));
      reportedFailure.residentFailureProbe = { outcome: "unavailable", adapter: result.adapter ?? null, checks, pageErrors, consoleErrors, result };
      throw reportedFailure;
    }
    return { outcome: "unavailable", adapter: result.adapter ?? null, checks, result };
  }
  return { outcome: "passed", adapter: result.adapter, checks, result, lossResult };
}
