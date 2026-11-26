# Generated registration bindings

`generated/` contains `pyo3_bindgen` output for selected Gymnasium registration
APIs. `build.rs` copies it to `OUT_DIR`; `src/generated.rs` includes it.
`GYMNASIUM_PACKAGE_VERSION` exposes the pinned Gymnasium version. The files
`generated/pyo3_bindgen_commit.txt` and
`generated/gymnasium_package_version.txt` pin the generator and package.
`pyproject.toml` sets the supported runtime range.

## Verification and generator selection

Set `PYO3_BINDGEN_MANIFEST_DIR` to the pinned checkout's `Cargo.toml`. A clean
checkout uses HEAD; a modified checkout includes tracked changes, status and
non-ignored untracked files in its revision. That revision must match
`generated/pyo3_bindgen_commit.txt`. For a prebuilt `PYO3_BINDGEN_BIN`, set
`PYO3_BINDGEN_BIN_REVISION` to the committed pin. Verification trusts this value.

Run both verification entries from the repository root.

```bash
cargo run --locked -p gymnasium_sys --example generate_registration --features python -- --check
env GYMNASIUM_RS_CHECK_GENERATED_SYS=1 cargo test --locked -p gymnasium_sys --features python
```

Both commands check the generated inputs and output.

1. Exact generator revision and installed Gymnasium package/report version.
1. Byte-identical generated Rust, error-free reports and the exact reviewed warning set.
1. Reports match after removing documented machine-specific fields only.

Missing inputs and mismatched pins fail the check. Review new warnings in
`examples/generate_registration/provenance.rs`.

## Deliberate regeneration

Choose the generator revision and Gymnasium version first.

```bash
cargo run --locked -p gymnasium_sys --example generate_registration --features python
```

Review generated Rust, diagnostics and both pins. Never hand-edit generated
files or advance a pin to hide a mismatch. Rerun both checks. `--help` lists
path options.
