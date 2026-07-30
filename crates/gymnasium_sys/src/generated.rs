//! Generated raw bindings for selected Python Gymnasium modules.
//!
//! Packaged generated artifacts are copied into `OUT_DIR` by `build.rs`.
//! Run the `generate_registration` example after updating Python Gymnasium or
//! `pyo3_bindgen`, then run the opt-in drift test with
//! `GYMNASIUM_RS_CHECK_GENERATED_SYS=1`.

include!(concat!(env!("OUT_DIR"), "/gymnasium_envs_registration.rs"));
