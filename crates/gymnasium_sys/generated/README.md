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

The report intentionally records two non-runtime Protocol fallbacks
(`EnvCreator` and `VectorEnvCreator`) plus unresolved imports whose origin
modules are outside the selected registration-module traversal. The drift test
pins this exact warning set and rejects any error or unreviewed fallback.

`pyo3_bindgen_commit.txt` pins the sibling `pyo3_bindgen` checkout revision
that produced the current artifact. A clean checkout is recorded as its full
commit SHA; a dirty checkout adds a fingerprint of its binary diff and status,
so uncommitted generator changes are never misreported as clean HEAD.
`--check` compares this pin against the checkout's current revision (in
addition to the byte comparison of the Rust binding output) and fails if they
disagree, naming both revisions. This guards against the case where someone
regenerates with a different generator state whose output happens not to
change the bytes being diffed — a plain byte comparison alone couldn't tell
you which generator produced the committed artifact. If the pin file is
missing, or the current generator revision can't be resolved (e.g.
`PYO3_BINDGEN_BIN` is set to a pre-built binary instead of the sibling
checkout), the pin comparison is skipped with a warning rather than failing
the check.

Regenerate the registration binding, JSON report, pinned package version, and
pinned generator revision after changing `pyo3_bindgen` or the supported Python
Gymnasium version. By default this uses the sibling
`../pyo3_bindgen` checkout through Cargo; set `PYO3_BINDGEN_BIN` to use an
already-installed generator binary instead (in which case the
generator-revision pin is left unchanged, since there is no checkout revision
to resolve).

```bash
cargo run -p gymnasium_sys --example generate_registration --features python
```

Check that the packaged binding and generator-revision pin are current without
rewriting files:

```bash
cargo run -p gymnasium_sys --example generate_registration --features python -- --check
GYMNASIUM_RS_CHECK_GENERATED_SYS=1 cargo test -p gymnasium_sys --features python generated_registration_bindings_are_current_when_requested
```

Use `-o/--output`, `--report`, `--package-version`, or `--generator-commit` to
override any of the default artifact paths under `generated/`.
