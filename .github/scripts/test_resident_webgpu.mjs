#!/usr/bin/env node

import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { once } from "node:events";
import fs from "node:fs";
import test from "node:test";
import { stopOwnedProcess } from "./run_resident_webgpu.mjs";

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
    assert.equal(await stopOwnedProcess(leader), true);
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
