# Generated registration bindings

`generated/` contains packaged pyo3_bindgen output for selected Gymnasium
registration APIs. build.rs stages it into OUT_DIR; src/generated.rs includes
it. GYMNASIUM_PACKAGE_VERSION exposes the generation-time Python package pin.

The files generated/pyo3_bindgen_commit.txt and gymnasium_package_version.txt
own exact generator/package versions. Generation requires those exact inputs;
pyproject.toml's wider runtime compatibility range is a separate contract.

## Verification and generator selection

Point PYO3_BINDGEN_MANIFEST_DIR at the Cargo.toml of a clean checkout of the
committed generator revision (a dirty or mismatched sibling is never evidence); a prebuilt
PYO3_BINDGEN_BIN must declare PYO3_BINDGEN_BIN_REVISION.

Run both verification entries from the repository root:

```bash
cargo run --locked -p gymnasium_sys --example generate_registration --features python -- --check
env GYMNASIUM_RS_CHECK_GENERATED_SYS=1 cargo test --locked -p gymnasium_sys --features python
```

Both entries use the same engine, which checks:

1. Exact generator revision, including dirty-checkout fingerprinting.
1. Exact installed Gymnasium package and report version.
1. Byte-identical generated Rust.
1. No errors and precisely the reviewed warning set.
1. Report equality after removing only documented machine-specific fields.

Missing inputs and mismatched pins fail, never skip. The reviewed warning set is
owned by examples/generate_registration/provenance.rs; new warnings need review.

## Deliberate regeneration

Choose the generator revision and Gymnasium version explicitly, then run:

```bash
cargo run --locked -p gymnasium_sys --example generate_registration --features python
```

Review generated Rust, report/diagnostics, package version and generator pin
together; never hand-edit generated files or advance a pin to silence verification.
See `--help` for artifact-path overrides. Re-run provenance and runtime
compatibility tests before committing the complete artifact set.
