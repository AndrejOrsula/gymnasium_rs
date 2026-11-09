// The shipped-RL frame-time verdict for check_site.mjs, kept browser-free so its unit
// tests run under `node --test`. check_site.mjs samples Heuristic and RL alternately
// (H R H … R H); each sample is the mean frame time over 30 animation frames, so an RL
// policy that stalls every few frames still raises its own sample. Comparing medians
// across samples lets one sample that met a shared-host load spike decide nothing, on
// either side of the ratio.

const median = (values) => {
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
};

// heuristicMs has one more sample than rlMs: the alternation starts and ends on Heuristic.
export function frameRatioVerdict({ heuristicMs, rlMs }, limit) {
  const wellFormed =
    rlMs.length > 0 &&
    heuristicMs.length === rlMs.length + 1 &&
    [...heuristicMs, ...rlMs].every((ms) => Number.isFinite(ms) && ms > 0);
  if (!wellFormed) return { pass: false, ratio: Number.NaN, heuristicMs: Number.NaN, rlMs: Number.NaN };
  const heuristic = median(heuristicMs);
  const rl = median(rlMs);
  const ratio = rl / heuristic;
  return { pass: ratio <= limit, ratio, heuristicMs: heuristic, rlMs: rl };
}

// A failed verdict earns more rounds up to maxRounds, so a load ramp across the first few
// samples meets later quiet ones; a passing verdict stops sampling. A policy that is
// really slower fails every round and still fails at the cap.
export function needsAnotherRound(verdict, rounds, maxRounds) {
  return !verdict.pass && rounds < maxRounds;
}
