# Workspace crates

All publishable Rust and Python-extension packages live in this directory.
The workspace root keeps repository-wide configuration, automation, release
policy, and documentation.

## Packages

- [`gymnasium`](gymnasium): public facade.
- [`gymnasium_core`](gymnasium_core): environment, space, vector, dataset,
  backend, and wrapper contracts.
- [`gymnasium_envs`](gymnasium_envs): native Rust environments.
- [`gymnasium_sys`](gymnasium_sys): generated PyO3 bindings for selected
  upstream Gymnasium registration APIs.
- [`gymnasium_tui`](gymnasium_tui): terminal widgets and runners.
- [`gymnasium_cli`](gymnasium_cli): command-line environment and dataset tools.
- [`gymnasium_py`](gymnasium_py): Python extension package.

Dependencies flow from consumers toward foundations: CLI, TUI, and Python
bindings consume the public facade and environment packages; `gymnasium_core`
does not depend on presentation or training layers. The separate `oniro`
repository consumes `gymnasium_rs`; `gymnasium_rs` does not depend on `oniro`.
