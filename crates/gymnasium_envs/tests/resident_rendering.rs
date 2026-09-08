//! Resident environments reach a terminal: per-lane scenes and per-lane RGB frames.
//!
//! The conversion arithmetic itself is unit-tested inside
//! `classic_control::pixels` and runs in every feature profile, including profiles with no GPU.
//! These tests are the other half: that the resident environments actually produce those views
//! from their own device state, that each lane gets its own, and that a lane's scene is the same
//! picture the stateless host door draws from the same observation. They need a real WGPU device
//! and are recorded as unavailable without one.
#![cfg(feature = "cubecl-wgpu")]

use gymnasium_core::{
    Primitive, RenderFrame, RenderMode, RenderOutput, Scene, VectorAutoResetMode, VectorEnv,
};
use gymnasium_envs::classic_control::cart_pole::CartPoleConfig;
use gymnasium_envs::classic_control::pixels::lease_frames;
use gymnasium_envs::classic_control::scene_from_obs;
use gymnasium_envs::{
    ResidentContinuousEnv, ResidentPixelEnv, ResidentSceneEnv, WgpuHostCartPoleVectorEnv,
    WgpuResidentCartPole, WgpuResidentFlappy, WgpuResidentPendulum,
};

const LANES: usize = 3;

fn frame_size(frame: &RenderFrame) -> (usize, usize, usize) {
    match frame {
        RenderFrame::RgbArray {
            data,
            width,
            height,
        } => (data.len(), *width, *height),
        other => panic!("expected an RGB frame, got {other:?}"),
    }
}

fn is_drawn(scene: &Scene) -> bool {
    !scene.primitives.is_empty()
}

/// A resident pixel environment converts its own lease into one frame per lane.
#[test]
fn a_resident_pixel_environment_produces_one_rgb_frame_per_lane() {
    let mut env = WgpuResidentFlappy::try_new(LANES, 7).expect("resident Flappy");
    env.reset_env();

    let frames = env.render_frames().expect("frames from the pixel lease");
    assert_eq!(frames.len(), LANES);
    for frame in &frames {
        let (bytes, width, height) = frame_size(frame);
        assert_eq!(
            (width, height),
            (
                <WgpuResidentFlappy as ResidentPixelEnv>::RENDER_W,
                <WgpuResidentFlappy as ResidentPixelEnv>::RENDER_H
            )
        );
        assert_eq!(bytes, width * height * 3);
    }
    // A drawn frame is not a uniform field: the bird and the pipes have to be somewhere in it.
    let (_, width, height) = frame_size(&frames[0]);
    let RenderFrame::RgbArray { data, .. } = &frames[0] else {
        unreachable!("checked above");
    };
    assert!(
        data.iter().any(|byte| *byte != data[0]),
        "a {width}x{height} render of a live lane is not one flat colour"
    );
}

/// Resident CartPole draws one scene per lane, and the scene matches the stateless host door.
///
/// This is the parity that matters: the resident tier renders through the SAME visual owner as
/// the host tier, so a device lane and a host environment in the same state are the same picture.
#[test]
fn a_resident_lane_scene_equals_the_host_scene_for_the_same_observation() {
    let mut env = WgpuResidentCartPole::try_new(LANES, 11).expect("resident CartPole");
    env.reset_env();

    let scenes = env.lane_scenes().expect("scenes from the state lease");
    assert_eq!(scenes.len(), LANES);

    let observations = env.try_reset().expect("resident observation readback");
    for (lane, obs) in observations.iter().enumerate() {
        let host = scene_from_obs("cartpole", obs).expect("the host door draws CartPole");
        let resident = env.lane_scenes().expect("scenes")[lane].clone();
        assert_eq!(
            resident, host,
            "lane {lane} draws a different picture than the host door for the same observation"
        );
        assert!(is_drawn(&resident));
    }
}

/// A continuous resident environment splits its packed observation lease per lane.
#[test]
fn a_continuous_resident_environment_splits_its_observation_lease_per_lane() {
    let mut env = WgpuResidentPendulum::try_new(LANES, 3).expect("resident Pendulum");
    ResidentContinuousEnv::reset(&mut env);

    let observations = env.lane_observations().expect("per-lane observations");
    assert_eq!(observations.len(), LANES);
    for obs in &observations {
        assert_eq!(
            obs.len(),
            <WgpuResidentPendulum as ResidentContinuousEnv>::OBS_DIM
        );
    }

    let scenes = env.lane_scenes().expect("per-lane scenes");
    assert_eq!(scenes.len(), LANES);
    for (lane, obs) in observations.iter().enumerate() {
        let host = scene_from_obs("pendulum", obs).expect("the host door draws Pendulum");
        assert_eq!(
            scenes[lane], host,
            "lane {lane} scene differs from the host"
        );
    }
}

/// Flappy has both views: a raster for a conv policy and a scene for a person.
#[test]
fn flappy_offers_both_a_raster_and_a_scene_view() {
    let mut env = WgpuResidentFlappy::try_new(LANES, 5).expect("resident Flappy");
    env.reset_env();

    let scenes = env.lane_scenes().expect("per-lane scenes");
    assert_eq!(scenes.len(), LANES);
    for scene in &scenes {
        assert!(is_drawn(scene), "a live Flappy lane draws something");
        assert!(
            scene
                .primitives
                .iter()
                .any(|primitive| matches!(primitive, Primitive::Circle { .. })),
            "the bird is a circle and is always drawn"
        );
    }
    assert_eq!(env.render_frames().expect("frames").len(), LANES);
}

/// The vector render contract: one output per lane, in lane order, in the requested mode.
#[test]
fn the_host_cube_vector_environment_renders_one_output_per_lane_in_the_requested_mode() {
    let mut env = WgpuHostCartPoleVectorEnv::new(
        CartPoleConfig::default()
            .with_seed(9)
            .with_render_mode(RenderMode::Scene),
        LANES,
        VectorAutoResetMode::NextStep,
    )
    .expect("cube vector CartPole");

    // Before any reset, no lane has a state to draw, and an empty tile is honest.
    let unreset = VectorEnv::render(&mut env).expect("render before reset");
    assert_eq!(unreset.len(), LANES);
    assert!(unreset
        .iter()
        .all(|output| matches!(output, RenderOutput::None)));

    VectorEnv::reset(&mut env, gymnasium_core::VectorResetOptions::default()).expect("reset");
    let rendered = VectorEnv::render(&mut env).expect("render after reset");
    assert_eq!(rendered.len(), LANES);
    for (lane, output) in rendered.iter().enumerate() {
        match output {
            RenderOutput::Scene(scene) => assert!(is_drawn(scene), "lane {lane} draws something"),
            other => panic!("lane {lane} rendered {other:?} instead of a scene"),
        }
    }
    VectorEnv::close(&mut env).expect("close");
}

/// The requested render mode means the same thing here as it does for the scalar environments.
///
/// A vector env that ignored its mode would hand a `RenderMode::None` caller pictures it never
/// asked for, and would answer a text request with a scene.
#[test]
fn the_host_cube_vector_environment_honours_every_render_mode() {
    for (mode, expect_text) in [
        (RenderMode::None, None),
        (RenderMode::Text, Some(true)),
        (RenderMode::Scene, Some(false)),
    ] {
        let mut env = WgpuHostCartPoleVectorEnv::new(
            CartPoleConfig::default()
                .with_seed(9)
                .with_render_mode(mode.clone()),
            LANES,
            VectorAutoResetMode::NextStep,
        )
        .expect("cube vector CartPole");
        VectorEnv::reset(&mut env, gymnasium_core::VectorResetOptions::default()).expect("reset");
        let rendered = VectorEnv::render(&mut env).expect("render");
        assert_eq!(rendered.len(), LANES, "mode {mode}");
        for output in &rendered {
            match (expect_text, output) {
                (None, RenderOutput::None) => {}
                (Some(true), RenderOutput::Text(text)) => assert!(!text.is_empty()),
                (Some(false), RenderOutput::Scene(scene)) => assert!(is_drawn(scene)),
                (_, other) => panic!("mode {mode} rendered {other:?}"),
            }
        }
        VectorEnv::close(&mut env).expect("close");
    }
}

/// The lease conversion is reachable as a published host function, not only through an env.
#[test]
fn the_lease_conversion_is_a_published_host_function() {
    let frames = lease_frames(&[0.0_f32, 1.0], 2, 1, 1, 1).expect("well-formed lease");
    assert_eq!(frames.len(), 2);
    assert_eq!(frame_size(&frames[0]).0, 3);
}
