# Generated registration bindings

`generated/` contains packaged pyo3_bindgen output for selected Gymnasium
registration APIs. build.rs stages it into OUT_DIR; src/generated.rs includes
it. GYMNASIUM_PACKAGE_VERSION exposes the generation-time Python package pin.

The files generated/pyo3_bindgen_commit.txt and generated/gymnasium_package_version.txt
own exact generator/package versions. Generation requires those exact inputs;
pyproject.toml's wider runtime compatibility range is a separate contract.

## Verification and generator selection

For PYO3_BINDGEN_MANIFEST_DIR, use a clean checkout at the committed generator
revision for qualification. The check resolves a clean checkout to its HEAD
commit; for a dirty checkout, it appends a fingerprint of the tracked diff,
status, and non-ignored untracked entries. Revision verification passes only
when that resolved value exactly matches generated/pyo3_bindgen_commit.txt;
cleanliness itself is not checked. A dirty checkout is therefore identified by
its fingerprint and can match only if that value is pinned.

A prebuilt PYO3_BINDGEN_BIN must declare PYO3_BINDGEN_BIN_REVISION. The check
compares that declared revision with the committed pin; it does not inspect the
binary to independently establish which source revision built it.

Run both verification entries from the repository root:

```bash
cargo run --locked -p gymnasium_sys --example generate_registration --features python -- --check
env GYMNASIUM_RS_CHECK_GENERATED_SYS=1 cargo test --locked -p gymnasium_sys --features python
```

Both entries run the same provenance checks:

1. Exact generator revision: the resolved revision must equal the committed pin, and a dirty checkout resolves to its fingerprinted identity.
1. Exact installed Gymnasium package and report version.
1. Byte-identical generated Rust.
1. No errors and precisely the reviewed warning set.
1. Report equality after removing only documented machine-specific fields.

Missing inputs and mismatched pins fail, never skip. New warnings need review in
examples/generate_registration/provenance.rs.

## Deliberate regeneration

Choose the generator revision and Gymnasium version explicitly, then run:

```bash
cargo run --locked -p gymnasium_sys --example generate_registration --features python
```

Review generated Rust, diagnostics and both pins together; never hand-edit
generated files or advance a pin to silence verification. Rerun both verification
entries before committing (`--help` lists path overrides).
