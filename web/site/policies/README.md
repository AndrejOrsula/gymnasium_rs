# Shipped policies

The manifest schema below is a draft. Oniro owns the artifact contract and
produces it with `oniro export-policy` (adopted in Oniro `3e11318`). Update this
reader when that schema settles.

Shipped policies: `cartpole` (REINFORCE, width 8, 58 parameters; recommended
trial 0 of its 8-trial CPU tier study) and `acrobot` (PPO, width 8, 83
parameters; recommended trial 1), both from the 2026-10-11 campaign. Oniro
`795a662` with the policy-export change that `3e11318` adopted trained them.
`oniro export-policy` at Oniro `295ea5d` wrote both pairs as committed here
(apart from the final newline) and reproduces the earlier weights byte for byte.
Each manifest's `provenance` names that exporter commit, Oniro's pinned
gymnasium commit, the SHA-256 of the tuning study's report, and the held-out
evaluation: `held_out_return` is the IQM across held-out seeds of 10-episode
greedy means. `pretrained.rs` also replays gate seeds 0 to 9 against `solve_bar`.

Each `<name>.policy.json` file in this directory is validated by `build.rs` and
compiled into the site with the adjacent `<name>.safetensors` file. An absent or
empty directory ships no policies. The build checks the SHA-256 digest, tensor names,
shapes, chained layer widths, supported activations and action rule, normalization
vectors, and declared inference costs. Generated numeric data is embedded in the
WASM and no artifact file is fetched at runtime.

The manifest uses `schema: "oniro.policy/0-draft"` and these fields:

- `env_id`, `family`, `weights`, `weights_sha256`, and `weight_layout: "in_out"`.
- `layers`: ordered objects with `weight`, `bias`, and `activation` (`relu`,
  `tanh`, or `none`). Weights have shape `[input, output]`; biases have shape
  `[output]`. Adjacent layer widths must match.
- `obs_norm`: `null` or an object with numeric `mean` and `std` vectors and an
  optional positive `clip`. The vectors must match the network input; standard
  deviation values must be positive. Inference divides by `std`.
- `action_rule`: `argmax` for discrete actions, or `tanh_mean` for continuous
  actions. `tanh_mean` reads Oniro's `[mean | log_std]` output, so the final
  width is twice the action dimension. The action is the squashed mean
  `low + (tanh(mean) + 1) / 2 * (high - low)`, which equals Oniro's greedy SAC
  action.
- `provenance`: `oniro_commit` and `gymnasium_commit` (commit identifiers or
  `null`), `report_sha256` (a digest or `null`), `held_out_return`, `eval_seeds`,
  `solve_bar`, and `note`.
- `cost`: `parameters` counts layer weights and biases, `multiply_adds` counts
  one multiply-add per weight per inference, and `bytes` counts the raw tensor
  payload for layer weights and biases. Observation-normalization values live in
  the manifest and do not add tensor payload bytes.

Manifests are public build inputs. Keep provenance factual, avoid private
repository names or paths, and do not include credentials or local machine data.

`../tests/fixtures/oniro_policy_export/` holds Oniro `3e11318`'s golden fixtures
(`crates/oniro/tests/fixtures/policy_export/`): byte-identical weights, and JSON
that differs only by the final newline this repository's end-of-file hook adds.
Each directory holds a manifest, its weights and `golden.json` (one observation,
the actor's raw output and its greedy action). The weights are seeded and
untrained, so they are not shippable; `pretrained.rs` uses them to check that
this reader validates Oniro's artifacts and reproduces the producer's outputs.
