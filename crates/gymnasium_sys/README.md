# Generated registration bindings

`generated/` packages `pyo3_bindgen` output for selected Gymnasium registration
APIs. `build.rs` stages it in `OUT_DIR`. `src/generated.rs` includes it.
`GYMNASIUM_PACKAGE_VERSION` exposes the pinned Gymnasium version.
`generated/pyo3_bindgen_commit.txt` and
`generated/gymnasium_package_version.txt` pin generator and package versions.
`pyproject.toml` sets the runtime range.

## Verification and generator selection

Set `PYO3_BINDGEN_MANIFEST_DIR` to the pinned checkout's `Cargo.toml`. A clean
checkout resolves to HEAD. A dirty checkout adds a fingerprint of tracked changes,
status and non-ignored untracked files to HEAD. The revision must match
`generated/pyo3_bindgen_commit.txt`. For a prebuilt `PYO3_BINDGEN_BIN`, set
`PYO3_BINDGEN_BIN_REVISION` to the committed pin. Verification trusts that
declared revision.

Run both verification entries from the repository root.

```bash
cargo run --locked -p gymnasium_sys --example generate_registration --features python -- --check
env GYMNASIUM_RS_CHECK_GENERATED_SYS=1 cargo test --locked -p gymnasium_sys --features python
```

Both commands verify the generated inputs and output.

1. Exact generator revision and installed Gymnasium package/report version.
1. Byte-identical generated Rust, error-free reports and the exact reviewed warning set.
1. Reports match after removing only documented machine-specific fields.

Missing inputs and mismatched pins fail the check. Review new warnings in
`examples/generate_registration/provenance.rs`.

## Deliberate regeneration

Choose the generator revision and Gymnasium version before regenerating.

```bash
cargo run --locked -p gymnasium_sys --example generate_registration --features python
```

Review generated Rust, diagnostics and both pins. Never hand-edit generated
files or advance a pin to silence a mismatch. Rerun both checks. `--help` lists
path overrides.
