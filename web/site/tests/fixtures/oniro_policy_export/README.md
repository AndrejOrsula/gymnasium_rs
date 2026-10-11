# Oniro policy export fixtures

Copies of the producer's golden fixtures from Oniro `3e11318`
(`crates/oniro/tests/fixtures/policy_export/<name>/`); the weights are
byte-for-byte, and the JSON files differ only by the final newline this
repository's end-of-file hook adds. Each directory holds the
exported `<name>.policy.json` and `<name>.safetensors` and the producer's
`golden.json` (one fixed observation, the actor's raw output and its greedy
action). The checkpoints and run configuration they were exported from are not
copied. The weights are seeded and untrained, so these artifacts are not
shippable; `pretrained.rs` uses them only to check that this reader validates
Oniro's artifacts and reproduces the producer's outputs.
