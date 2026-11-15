//! Every resident pipeline fits WebGPU's default storage-buffer budget.
//!
//! WebGPU guarantees 8 storage buffers per shader stage (`maxStorageBuffersPerShaderStage`);
//! an adapter may expose more, but a pipeline that needs more cannot be created on one that does
//! not. CubeCL binds each kernel array as a storage buffer and adds a read-only storage buffer for
//! its scalars and array metadata, so the count is only visible in the compiled shader. This test
//! routes CubeCL's compilation log to a file, drives every resident family through construction,
//! reset, checked steps, observation packing and rendering, and counts the storage bindings of
//! every compiled kernel.
#![cfg(feature = "cubecl-wgpu")]

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::Path;
use std::process;
use std::thread;
use std::time;

use cubecl::config::compilation::CompilationLogLevel;
use cubecl::config::{CubeClRuntimeConfig, RuntimeConfig};
use cubecl::prelude::*;
use cubecl::wgpu::{AutoCompiler, WgpuRuntime};
use cubecl_runtime::runtime::Runtime;
use gymnasium_core::{CubeClBuffer, DeviceDType};
use gymnasium_envs::{
    ResidentContinuousEnv, ResidentDiscreteEnv, ResidentPixelEnv, WgpuResidentAcrobot,
    WgpuResidentCartPole, WgpuResidentFlappy, WgpuResidentMountainCar,
    WgpuResidentMountainCarContinuous, WgpuResidentPendulum, WgpuResidentPointMass,
};

/// WebGPU's default `maxStorageBuffersPerShaderStage`.
const WEBGPU_DEFAULT_STORAGE_BUFFERS: usize = 8;

/// Kernels the families below must compile; a missing name means the drive did not reach it, so
/// its budget went unchecked.
const EXPECTED_KERNELS: &[&str] = &[
    "cartpole_autoreset_step",
    "flappy_autoreset_step",
    "pendulum_autoreset_step",
    "mcc_autoreset_step",
    "mc_autoreset_step",
    "ac_autoreset_step",
    "point_mass_autoreset_step",
    "classify_and_pack_mcc",
    "classify_and_pack_mc",
    "classify_and_pack_ac",
    "pack_obs_pendulum",
    "pack_obs_mcc",
    "pack_obs_mc",
    "pack_obs_ac",
    "pack_obs_point_mass",
    "render_pixels",
    "render_flappy",
    "validate_u32_action_values",
    "validate_f32_action_values",
];

const LANES: usize = 3;
const STEPS: usize = 4;

fn drive_pixel<E: ResidentPixelEnv>() {
    let mut env = E::new(LANES, 7);
    env.reset_env();
    for _ in 0..STEPS {
        env.step_host_actions(&[0; LANES])
            .expect("valid resident step");
    }
    env.render_packed_buffer().expect("resident render");
}

fn drive_continuous<E: ResidentContinuousEnv>() {
    let mut env = E::new(LANES, 7);
    env.reset();
    for _ in 0..STEPS {
        env.step_host_actions(&vec![0.0; LANES * E::ACT_DIM])
            .expect("valid resident step");
    }
    let obs = env.obs_packed_buffer().expect("resident observations");
    let client = WgpuRuntime::<AutoCompiler>::client(obs.device());
    client.read_one_unchecked(obs.into_handle());
}

fn drive_discrete<E: ResidentDiscreteEnv>() {
    let mut env = E::new(LANES, 7);
    env.try_reset_device().expect("resident reset");
    for _ in 0..STEPS {
        let actions = vec![0u32; LANES];
        let device = E::device(&env).clone();
        let client = WgpuRuntime::<AutoCompiler>::client(&device);
        // SAFETY: upload and lease have the same device, shape and dtype.
        let action = unsafe {
            CubeClBuffer::try_from_handle(
                client.create_from_slice(u32::as_bytes(&actions)),
                vec![LANES],
                DeviceDType::U32,
                device,
            )
        }
        .expect("discrete action lease");
        env.step_device(action).expect("valid resident step");
    }
    let obs = env.obs_packed_buffer().expect("resident observations");
    let client = WgpuRuntime::<AutoCompiler>::client(obs.device());
    client.read_one_unchecked(obs.into_handle());
}

/// Storage bindings per compiled kernel, keyed by the WGSL entry point's name.
fn storage_bindings(log: &str) -> BTreeMap<String, usize> {
    let mut counts = BTreeMap::new();
    for block in log.split("[START_KERNEL_COMPILATION]").skip(1) {
        let source = block
            .split("[END_KERNEL_COMPILATION]")
            .next()
            .and_then(|block| block.split_once("\nsource:"))
            .map(|(_, source)| source)
            .expect("a logged kernel carries its source");
        let name = source
            .split("@compute")
            .nth(1)
            .and_then(|entry| entry.split_once("fn "))
            .and_then(|(_, rest)| rest.split_once('('))
            .map(|(name, _)| name.trim().to_owned())
            .expect("the logged source is WGSL with a compute entry point");
        let bindings = source.matches("var<storage").count();
        let previous = counts.insert(name.clone(), bindings);
        assert!(
            previous.is_none_or(|previous| previous == bindings),
            "{name} compiled with {previous:?} and {bindings} storage bindings"
        );
    }
    counts
}

/// Whether `counts` holds a specialization of `kernel`. CubeCL 0.11 names each one
/// `<kernel>_<8 hex digits>`; `counts` keeps the full names, so every specialization still
/// receives its own binding-budget check.
fn compiled(counts: &BTreeMap<String, usize>, kernel: &str) -> bool {
    counts.keys().any(|name| {
        name.strip_prefix(kernel)
            .and_then(|suffix| suffix.strip_prefix('_'))
            .is_some_and(|suffix| {
                suffix.len() == 8 && suffix.bytes().all(|byte| byte.is_ascii_hexdigit())
            })
    })
}

/// Storage bindings from the compilation log once CubeCL's logger has written it.
///
/// CubeCL sends compilation records over a channel to a detached logging task
/// (`cubecl-runtime` `logging/server.rs`), so the newest records can still be in flight when the
/// last kernel has run. Wait, up to a deadline, until every logged block is complete and every
/// expected kernel is present; past the deadline return what was logged, which the caller's
/// assertions then report.
fn settled_storage_bindings(log_path: &Path) -> BTreeMap<String, usize> {
    let deadline = time::Instant::now() + time::Duration::from_secs(30);
    loop {
        let log = fs::read_to_string(log_path).unwrap_or_default();
        let complete = log.matches("[START_KERNEL_COMPILATION]").count()
            == log.matches("[END_KERNEL_COMPILATION]").count();
        if complete {
            let counts = storage_bindings(&log);
            if EXPECTED_KERNELS
                .iter()
                .all(|kernel| compiled(&counts, kernel))
                || time::Instant::now() >= deadline
            {
                return counts;
            }
        }
        assert!(
            time::Instant::now() < deadline + time::Duration::from_secs(5),
            "the CubeCL compilation log never settled into complete records"
        );
        thread::sleep(time::Duration::from_millis(50));
    }
}

#[test]
fn every_resident_pipeline_fits_the_default_webgpu_storage_buffer_budget() {
    let log_path =
        env::temp_dir().join(format!("gymnasium-resident-bindings-{}.log", process::id()));
    let mut config = CubeClRuntimeConfig::default();
    config.compilation.logger.file = Some(log_path.clone());
    config.compilation.logger.append = false;
    config.compilation.logger.level = CompilationLogLevel::Full;
    // The only CubeCL use in this binary follows, so this is the first configuration read.
    CubeClRuntimeConfig::set(config);

    drive_pixel::<WgpuResidentCartPole>();
    drive_pixel::<WgpuResidentFlappy>();
    drive_continuous::<WgpuResidentPendulum>();
    drive_continuous::<WgpuResidentMountainCarContinuous>();
    drive_continuous::<WgpuResidentPointMass>();
    drive_discrete::<WgpuResidentMountainCar>();
    drive_discrete::<WgpuResidentAcrobot>();

    let counts = settled_storage_bindings(&log_path);
    fs::remove_file(&log_path).expect("remove the compilation log");
    println!("resident storage bindings: {counts:?}");
    for kernel in EXPECTED_KERNELS {
        assert!(
            compiled(&counts, kernel),
            "{kernel} was never compiled; compiled kernels: {counts:?}"
        );
    }
    let over: Vec<_> = counts
        .iter()
        .filter(|(_, bindings)| **bindings > WEBGPU_DEFAULT_STORAGE_BUFFERS)
        .collect();
    assert!(
        over.is_empty(),
        "kernels over WebGPU's default {WEBGPU_DEFAULT_STORAGE_BUFFERS} storage buffers per \
         stage: {over:?}"
    );
}
