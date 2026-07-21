# Generated Gymnasium Bindings

This directory stores packaged `pyo3_bindgen` artifacts for selected Python
Gymnasium modules. They are not compiled directly from `src`; `build.rs` stages
them into `OUT_DIR`, and `src/generated.rs` includes the staged artifact.

Alongside the `pyo3_bindgen` output, `gymnasium_package_version.txt` pins the
installed `gymnasium` PyPI package version at generation time (also recorded
as `gymnasium_package_version` in the JSON report). `build.rs` stages it into
`OUT_DIR` the same way, and `src/lib.rs` exposes it as
`gymnasium_sys::GYMNASIUM_PACKAGE_VERSION` so the runtime `python` backend can
detect drift against whatever `gymnasium` is actually installed.

Regenerate the registration binding, JSON report, and pinned package version
after changing `pyo3_bindgen` or the supported Python Gymnasium version. By
default this uses the sibling `../pyo3_bindgen` checkout through Cargo; set
`PYO3_BINDGEN_BIN` to use an already-installed generator binary instead.

```bash
cargo run -p gymnasium_sys --example generate_registration --features python
```

Check that the packaged binding is current without rewriting files:

```bash
cargo run -p gymnasium_sys --example generate_registration --features python -- --check
GYMNASIUM_RS_CHECK_GENERATED_SYS=1 cargo test -p gymnasium_sys --features python generated_registration_bindings_are_current_when_requested
```
