# Generated registration bindings

`generated/` contains packaged `pyo3_bindgen` output for selected Gymnasium
registration APIs. `build.rs` stages it in `OUT_DIR`, where `src/generated.rs`
includes it. `GYMNASIUM_PACKAGE_VERSION` exposes the generation-time package
pin. `generated/pyo3_bindgen_commit.txt` and
`generated/gymnasium_package_version.txt` pin the generator inputs. `pyproject.toml` sets the supported runtime range.

## Verification and generator selection

Set `PYO3_BINDGEN_MANIFEST_DIR` to the pinned checkout's `Cargo.toml`.
A clean checkout resolves to HEAD. A dirty checkout
resolves to HEAD plus a fingerprint of tracked changes, status, and
non-ignored untracked entries. It passes only when that identity matches
`generated/pyo3_bindgen_commit.txt`. For a prebuilt `PYO3_BINDGEN_BIN`, set
`PYO3_BINDGEN_BIN_REVISION` to the committed pin. Verification trusts the
binary's declared revision.

Run both verification entries from the repository root.

```bash
cargo run --locked -p gymnasium_sys --example generate_registration --features python -- --check
env GYMNASIUM_RS_CHECK_GENERATED_SYS=1 cargo test --locked -p gymnasium_sys --features python
```

Both commands verify the same three things.

1. Exact generator revision and installed Gymnasium package/report version.
1. Byte-identical generated Rust with no errors and precisely the reviewed warning set.
1. Equal reports after removing only documented machine-specific fields.

Missing inputs and mismatched pins fail, never skip. New warnings need review in
examples/generate_registration/provenance.rs.

## Deliberate regeneration

Choose the generator revision and Gymnasium version before regenerating.

```bash
cargo run --locked -p gymnasium_sys --example generate_registration --features python
```

Review generated Rust, diagnostics and both pins together. During regeneration,
never hand-edit generated files or advance a pin to silence a mismatch.
Rerun both checks. Use `--help` for path overrides.
