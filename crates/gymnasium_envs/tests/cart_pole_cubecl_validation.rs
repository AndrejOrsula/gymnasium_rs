//! Provider-independent validation for the host-state CubeCL CartPole backends.
//!
//! Every assertion must complete before runtime acquisition, so these tests are
//! valid even on hosts whose optional CubeCL provider is unavailable.
#![cfg(any(feature = "cubecl-cpu", feature = "cubecl-wgpu"))]

use gymnasium_core::{Env, VectorAutoResetMode};
use gymnasium_envs::{
    classic_control::cart_pole_cubecl::{CartPoleCubeVectorEnv, CartPolePhysics},
    CartPoleConfig, CartPoleEnv, CartPoleState,
};

fn assert_length_validation<P: CartPolePhysics>() {
    let two_f64 = [0.0, 0.0];
    let one_f64 = [0.0];
    let two_u32 = [0, 0];
    let one_u32 = [0];

    let cases = [
        (
            &one_f64[..],
            &two_f64[..],
            &two_f64[..],
            &two_f64[..],
            &two_u32[..],
        ),
        (
            &two_f64[..],
            &one_f64[..],
            &two_f64[..],
            &two_f64[..],
            &two_u32[..],
        ),
        (
            &two_f64[..],
            &two_f64[..],
            &one_f64[..],
            &two_f64[..],
            &two_u32[..],
        ),
        (
            &two_f64[..],
            &two_f64[..],
            &two_f64[..],
            &one_f64[..],
            &two_u32[..],
        ),
        (
            &two_f64[..],
            &two_f64[..],
            &two_f64[..],
            &two_f64[..],
            &one_u32[..],
        ),
    ];

    for (x, x_dot, theta, theta_dot, action) in cases {
        let error = P::new()
            .try_step(x, x_dot, theta, theta_dot, action)
            .expect_err("unequal input lengths must fail before provider access");
        let message = error.to_string();
        assert!(
            message.contains("CartPole physics input lengths must match")
                && message.contains("x=")
                && message.contains("action="),
            "error must report every input length: {message}"
        );
    }
}

fn invalid_configs() -> Vec<CartPoleConfig> {
    vec![
        CartPoleConfig::default().with_reset_bounds(f64::NAN, 0.05),
        CartPoleConfig::default().with_reset_bounds(-0.05, f64::INFINITY),
        CartPoleConfig::default().with_reset_bounds(-1.0, 1.0),
        CartPoleConfig::default().with_initial_state(CartPoleState::new(f64::NAN, 0.0, 0.0, 0.0)),
        CartPoleConfig::default().with_initial_state(CartPoleState::new(10.0, 0.0, 0.0, 0.0)),
        CartPoleConfig::default().with_initial_state(CartPoleState::new(
            0.0,
            f64::INFINITY,
            0.0,
            0.0,
        )),
        CartPoleConfig::default().with_initial_state(CartPoleState::new(0.0, 0.0, 1.0, 0.0)),
        CartPoleConfig::default().with_initial_state(CartPoleState::new(0.0, 0.0, 0.0, f64::NAN)),
    ]
}

fn assert_shared_config_validation<P: CartPolePhysics>() {
    for cfg in invalid_configs() {
        let scalar_error = match CartPoleEnv::new(cfg.clone()) {
            Ok(_) => panic!("invalid test fixture was accepted by scalar CartPole"),
            Err(error) => error,
        };
        let cube_error =
            match CartPoleCubeVectorEnv::<P>::new(cfg, 1, VectorAutoResetMode::Disabled) {
                Ok(_) => {
                    panic!("CubeCL CartPole accepted configuration rejected by scalar CartPole")
                }
                Err(error) => error,
            };
        assert_eq!(
            cube_error.to_string(),
            scalar_error.to_string(),
            "all CartPole implementations must use one configuration validator"
        );
    }
}

#[cfg(feature = "cubecl-cpu")]
#[test]
fn cpu_cart_pole_physics_rejects_mismatched_lengths_before_provider_access() {
    use gymnasium_envs::classic_control::cart_pole_cubecl::CpuPhysics;

    assert_length_validation::<CpuPhysics>();
}

#[cfg(feature = "cubecl-wgpu")]
#[test]
fn wgpu_cart_pole_physics_rejects_mismatched_lengths_before_provider_access() {
    use gymnasium_envs::classic_control::cart_pole_cubecl::WgpuPhysics;

    assert_length_validation::<WgpuPhysics>();
}

#[cfg(feature = "cubecl-cpu")]
#[test]
fn cpu_cube_cart_pole_uses_scalar_configuration_validation() {
    use gymnasium_envs::classic_control::cart_pole_cubecl::CpuPhysics;

    assert_shared_config_validation::<CpuPhysics>();
}

#[cfg(feature = "cubecl-wgpu")]
#[test]
fn wgpu_cube_cart_pole_uses_scalar_configuration_validation() {
    use gymnasium_envs::classic_control::cart_pole_cubecl::WgpuPhysics;

    assert_shared_config_validation::<WgpuPhysics>();
}
