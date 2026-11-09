// Browser-free unit tests for the shipped-RL frame-time verdict in check_site.mjs.
import assert from "node:assert/strict";
import test from "node:test";
import { frameRatioVerdict, needsAnotherRound } from "./frame_ratio.mjs";

test("a load spike on one round does not fail an RL policy as fast as the heuristic", () => {
  // H R H R H R H: the middle RL sample met a spike, the others match the heuristic.
  const verdict = frameRatioVerdict({ heuristicMs: [40, 41, 39, 40], rlMs: [42, 140, 41] }, 1.25);
  assert.equal(verdict.pass, true);
  assert.equal(verdict.ratio, 42 / 40);
});

test("a consistently slower RL policy still fails", () => {
  const verdict = frameRatioVerdict({ heuristicMs: [40, 40, 40, 40], rlMs: [60, 58, 62] }, 1.25);
  assert.equal(verdict.pass, false);
  assert.equal(verdict.ratio, 1.5);
});

test("a spike on one heuristic baseline does not pass a slower RL policy", () => {
  // The median baseline ignores the inflated sample.
  const verdict = frameRatioVerdict({ heuristicMs: [40, 200, 40, 40], rlMs: [60, 60, 60] }, 1.25);
  assert.equal(verdict.pass, false);
});

test("the boundary ratio passes", () => {
  assert.equal(frameRatioVerdict({ heuristicMs: [40, 40], rlMs: [50] }, 1.25).pass, true);
});

test("malformed samples fail instead of passing vacuously", () => {
  assert.equal(frameRatioVerdict({ heuristicMs: [], rlMs: [] }, 1.25).pass, false);
  assert.equal(frameRatioVerdict({ heuristicMs: [40, 40, 40], rlMs: [50] }, 1.25).pass, false);
  assert.equal(frameRatioVerdict({ heuristicMs: [40, Number.NaN], rlMs: [50] }, 1.25).pass, false);
  assert.equal(frameRatioVerdict({ heuristicMs: [0, 0], rlMs: [0] }, 1.25).pass, false);
});

test("a failed verdict asks for more rounds until the cap, a passing one never does", () => {
  const failing = frameRatioVerdict({ heuristicMs: [40, 40, 40, 40], rlMs: [60, 60, 60] }, 1.25);
  const passing = frameRatioVerdict({ heuristicMs: [40, 40, 40, 40], rlMs: [40, 40, 40] }, 1.25);
  assert.equal(needsAnotherRound(failing, 3, 5), true);
  assert.equal(needsAnotherRound(failing, 4, 5), true);
  assert.equal(needsAnotherRound(failing, 5, 5), false);
  assert.equal(needsAnotherRound(passing, 3, 5), false);
});

test("two extra rounds outvote a load ramp across the first three", () => {
  // Recorded 2026-11-09 (cartpole, host load 9.7 rising to 21.6), then two quiet rounds.
  const first = { heuristicMs: [48, 68, 51, 56], rlMs: [53, 77, 69] };
  assert.equal(frameRatioVerdict(first, 1.25).pass, false);
  const extended = { heuristicMs: [...first.heuristicMs, 47, 46], rlMs: [...first.rlMs, 48, 49] };
  assert.equal(frameRatioVerdict(extended, 1.25).pass, true);
});
