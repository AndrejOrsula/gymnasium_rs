//! Resident environments reach a terminal: per-lane scenes and per-lane RGB frames.
//!
//! The conversion arithmetic itself is unit-tested inside
//! `classic_control::pixels` and runs in every feature profile, including profiles with no GPU.
//! These tests are the other half: that the resident environments actually produce those views
//! from their own device state, that each lane gets its own, and that a lane's scene is the same
//! picture the stateless host door draws from the same observation. They run on every enabled CubeCL
//! runtime; a WGPU run needs a real device and is recorded as unavailable without one.

use super::{HostCartPole, Rt};
use cubecl::prelude::CubeElement;
use cubecl_runtime::runtime::Runtime;
use gymnasium_core::CubeClBuffer;
use gymnasium_core::{
    DeviceDType, Primitive, RenderFrame, RenderMode, RenderOutput, Scene, VectorAutoResetMode,
    VectorEnv, VectorResetOptions,
};
use gymnasium_envs::classic_control;
use gymnasium_envs::classic_control::cart_pole::CartPoleConfig;
use gymnasium_envs::classic_control::pixels;
use gymnasium_envs::{
    ResidentAcrobot, ResidentCartPole, ResidentContinuousEnv, ResidentFlappy, ResidentMountainCar,
    ResidentPendulum, ResidentPixelEnv, ResidentSceneEnv,
};

type Dev = <Rt as Runtime>::Device;
type Lease = CubeClBuffer<Rt>;
type CartPole = ResidentCartPole<Rt>;
type Flappy = ResidentFlappy<Rt>;
type Pendulum = ResidentPendulum<Rt>;

#[test]
fn new_discrete_resident_scenes_match_the_host_decoder() {
    fn check<E: gymnasium_envs::ResidentDiscreteEnv<Rt> + ResidentSceneEnv>(id: &str) {
        let mut env = E::new(LANES, 43);
        env.try_reset_device().expect("device reset must succeed");
        let lease = env
            .obs_packed_buffer()
            .expect("observation lease access must succeed");
        let client = Rt::client(lease.device());
        let values = f32::from_bytes(&client.read_one_unchecked(lease.into_handle())).to_vec();
        let scenes = env.lane_scenes().expect("lane scene readback must succeed");
        assert_eq!(scenes.len(), LANES);
        for (lane, row) in values.chunks_exact(E::OBS_DIM).enumerate() {
            assert_eq!(
                scenes[lane],
                classic_control::scene_from_obs(id, row)
                    .expect("scene from observation must succeed")
            );
        }
    }
    check::<ResidentMountainCar<Rt>>("mountain_car");
    check::<ResidentAcrobot<Rt>>("acrobot");
}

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
    let mut env = Flappy::try_new(LANES, 7).expect("resident Flappy");
    env.reset_env();

    let frames = env.render_frames().expect("frames from the pixel lease");
    assert_eq!(frames.len(), LANES);
    for frame in &frames {
        let (bytes, width, height) = frame_size(frame);
        assert_eq!(
            (width, height),
            (
                <Flappy as ResidentPixelEnv<Rt>>::RENDER_W,
                <Flappy as ResidentPixelEnv<Rt>>::RENDER_H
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
    let mut env = CartPole::try_new(LANES, 11).expect("resident CartPole");
    env.reset_env();

    let scenes = env.lane_scenes().expect("scenes from the state lease");
    assert_eq!(scenes.len(), LANES);

    let observations = env.try_reset().expect("resident observation readback");
    for (lane, obs) in observations.iter().enumerate() {
        let host =
            classic_control::scene_from_obs("cartpole", obs).expect("the host door draws CartPole");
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
    let mut env = Pendulum::try_new(LANES, 3).expect("resident Pendulum");
    ResidentContinuousEnv::reset(&mut env);

    let observations = env.lane_observations().expect("per-lane observations");
    assert_eq!(observations.len(), LANES);
    for obs in &observations {
        assert_eq!(obs.len(), <Pendulum as ResidentContinuousEnv<Rt>>::OBS_DIM);
    }

    let scenes = env.lane_scenes().expect("per-lane scenes");
    assert_eq!(scenes.len(), LANES);
    for (lane, obs) in observations.iter().enumerate() {
        let host =
            classic_control::scene_from_obs("pendulum", obs).expect("the host door draws Pendulum");
        assert_eq!(
            scenes[lane], host,
            "lane {lane} scene differs from the host"
        );
    }
}

/// Flappy has both views: a raster for a conv policy and a scene for a person.
#[test]
fn flappy_offers_both_a_raster_and_a_scene_view() {
    let mut env = Flappy::try_new(LANES, 5).expect("resident Flappy");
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
    let mut env = HostCartPole::new(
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
    assert!(
        unreset
            .iter()
            .all(|output| matches!(output, RenderOutput::None))
    );

    VectorEnv::reset(&mut env, VectorResetOptions::default()).expect("reset");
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
        let mut env = HostCartPole::new(
            CartPoleConfig::default()
                .with_seed(9)
                .with_render_mode(mode.clone()),
            LANES,
            VectorAutoResetMode::NextStep,
        )
        .expect("cube vector CartPole");
        VectorEnv::reset(&mut env, VectorResetOptions::default()).expect("reset");
        let rendered = VectorEnv::render(&mut env).expect("render");
        assert_eq!(rendered.len(), LANES, "mode {mode}");
        for output in &rendered {
            match (expect_text, output) {
                (None, RenderOutput::None) => {}
                (Some(true), RenderOutput::Text(text)) => assert_ne!(text, ""),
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
    let frames = pixels::lease_frames(&[0.0_f32, 1.0], 2, 1, 1, 1).expect("well-formed lease");
    assert_eq!(frames.len(), 2);
    assert_eq!(frame_size(&frames[0]).0, 3);
}

fn read_cart_pixels(env: &CartPole) -> (Lease, Vec<f32>) {
    use cubecl::prelude::*;
    let lease = env.render_packed_buffer().expect("pixel lease");
    assert_eq!(lease.shape(), &[2, 2, 16, 16]);
    assert_eq!(lease.dtype(), DeviceDType::F32);
    assert_eq!(lease.device(), env.device());
    let client = Rt::client(&Dev::default());
    let pixels = f32::from_bytes(&client.read_one_unchecked(lease.clone().into_handle())).to_vec();
    (lease, pixels)
}

/// Independent host raster: a finite rod and cart share a camera centred on the pivot.
/// The legacy projection is linear in angle; longer rods fit by reducing the camera scale.
fn cart_pixel_oracle(state: &[f32], half_length: f32) -> Vec<f32> {
    let zoom = (0.5 / half_length).min(1.0);
    let pole_height = if half_length > 0.5 {
        13.0
    } else {
        26.0 * half_length
    };
    let mut pixels = Vec::new();
    for channel in 0..2 {
        let (x, theta) = if channel == 0 {
            (state[0], state[2])
        } else {
            (state[0] + state[1] * 0.15, state[2] + state[3] * 0.15)
        };
        let pivot_x = (x * zoom / 4.8 + 0.5) * 16.0;
        for row in 0..16 {
            for col in 0..16 {
                let (x, y) = (col as f32, row as f32);
                let cart = y >= 13.0 && y <= 13.0 + 3.0 * zoom && (x - pivot_x).abs() < 2.0 * zoom;
                let pole = y <= 13.0
                    && y >= 13.0 - pole_height
                    && (x - (pivot_x + (13.0 - y) * theta * 4.0)).abs() < 1.3 * zoom;
                pixels.push(if cart || pole { 1.0 } else { 0.0 });
            }
        }
    }
    pixels
}

#[test]
fn cart_pixels_follow_lane_lengths_and_preserve_old_leases() {
    use cubecl::prelude::*;
    use gymnasium_core::EnvParams;
    use gymnasium_envs::classic_control::cart_pole_params::CartPoleParams;
    let params = CartPoleParams {
        reset_low: 0.0,
        reset_high: 1.0e-20,
        ..CartPoleParams::defaults()
    };
    let mut env = CartPole::try_new_with_params_on(2, 17, params, Dev::default())
        .expect("fixed-state CartPole");
    let states = env.try_reset().expect("reset");
    assert!(
        states
            .iter()
            .flatten()
            .all(|value| (0.0..=1.0e-20).contains(value))
    );
    let (old_lease, before) = read_cart_pixels(&env);
    let expected_default = cart_pixel_oracle(&states[0], 0.5);
    // Existing default raster: vertical pole at columns 7..=9 in every row, both channels.
    let legacy: Vec<f32> = (0..512)
        .map(|p| {
            if (7..=9).contains(&(p % 16)) {
                1.0
            } else {
                0.0
            }
        })
        .collect();
    assert_eq!(expected_default, legacy);
    assert_eq!(&before[..512], legacy);
    assert_eq!(&before[512..], legacy);

    env.set_lane_params(
        1,
        CartPoleParams {
            length: 0.9,
            ..params
        },
    )
    .expect("longer lane");
    let (_, after) = read_cart_pixels(&env);
    assert_eq!(&after[..512], &before[..512], "excluded lane unchanged");
    assert!(
        after[512..] != before[512..],
        "long pole must change its framing"
    );
    assert_eq!(&after[512..], cart_pixel_oracle(&states[1], 0.9));
    assert_eq!(env.lane_scenes().expect("scenes").len(), 2);

    if let Ok(path) = std::env::var("GYMNASIUM_RS_PIXEL_CAPTURE") {
        // PGM stores exact channel-0 pixels; no active display or image dependency needed.
        let mut image = b"P5\n32 16\n255\n".to_vec();
        for row in 0..16 {
            for lane in 0..2 {
                image.extend(
                    after[lane * 512 + row * 16..lane * 512 + row * 16 + 16]
                        .iter()
                        .map(|v| (v * 255.0) as u8),
                );
            }
        }
        std::fs::write(path, image).expect("write requested headless capture");
    }

    env.set_lane_params(
        1,
        CartPoleParams {
            length: 0.25,
            ..params
        },
    )
    .expect("shorter lane");
    let (_, short) = read_cart_pixels(&env);
    assert_eq!(&short[512..], cart_pixel_oracle(&states[1], 0.25));
    env.step_k(&[vec![0, 1]]).expect("step after rendering");
    let _ = read_cart_pixels(&env);
    let client = Rt::client(&Dev::default());
    eprintln!("resident pixel backend: {:?}", client.target_properties());
    let retained = f32::from_bytes(&client.read_one_unchecked(old_lease.into_handle())).to_vec();
    assert_eq!(retained, before, "old pixel lease must remain immutable");
}

#[test]
fn cart_pixel_projection_preserves_defaults_and_lookahead_at_nonzero_states() {
    use cubecl::prelude::*;
    use gymnasium_core::EnvParams;
    use gymnasium_envs::classic_control::cart_pole_params::CartPoleParams;
    let client = Rt::client(&Dev::default());
    for seed in [0, 7, 42] {
        let mut env = CartPole::try_new(2, seed).expect("CartPole");
        env.try_reset().expect("reset");
        for _ in 0..8 {
            let states =
                f32::from_bytes(&client.read_one_unchecked(
                    env.obs_packed_buffer().expect("state lease").into_handle(),
                ))
                .to_vec();
            let (_, actual) = read_cart_pixels(&env);
            let expected: Vec<_> = states
                .as_chunks::<4>()
                .0
                .iter()
                .flat_map(|state| cart_pixel_oracle(state, 0.5))
                .collect();
            assert_eq!(actual, expected, "default raster, seed {seed}");
            env.step_k(&[vec![0, 1]]).expect("step");
        }
        let states = f32::from_bytes(
            &client.read_one_unchecked(env.obs_packed_buffer().expect("state lease").into_handle()),
        )
        .to_vec();
        for (lane, length) in [(0, 0.25), (1, 0.9)] {
            env.set_lane_params(
                lane,
                CartPoleParams {
                    length,
                    ..CartPoleParams::defaults()
                },
            )
            .expect("lane geometry update");
        }
        let (_, actual) = read_cart_pixels(&env);
        let expected: Vec<_> = states
            .as_chunks::<4>()
            .0
            .iter()
            .zip([0.25, 0.9])
            .flat_map(|(state, length)| cart_pixel_oracle(state, length))
            .collect();
        assert_eq!(actual, expected, "short/long nonzero raster, seed {seed}");
    }
}

// Third-party implementations exercise the default host helpers independently of
// built-in constructors, which already validate their fixed layouts. The device-mismatch cases
// need a second device selector, which only WGPU has; they live in the `resident_rendering`
// target's `wgpu` module.
pub(super) mod external_host_helpers {
    use super::{Dev, Lease, Rt};
    use cubecl::prelude::*;
    use cubecl_runtime::runtime::Runtime;
    use gymnasium_core::{DeviceDType, GymnasiumError, GymnasiumResult, RenderFrame};
    use gymnasium_envs::{DeviceStep, ResidentContinuousEnv, ResidentPixelEnv};
    use std::cell::Cell;

    pub(crate) struct Provider {
        lanes: usize,
        device: Dev,
        pub(crate) output: Option<Lease>,
        producer_calls: Cell<usize>,
        device_calls: Cell<usize>,
        action: Option<Lease>,
    }

    impl Provider {
        fn new(lanes: usize, device: Dev) -> Self {
            Self {
                lanes,
                device,
                output: None,
                producer_calls: Cell::new(0),
                device_calls: Cell::new(0),
                action: None,
            }
        }

        fn device(&self) -> &Dev {
            self.device_calls.set(self.device_calls.get() + 1);
            &self.device
        }

        fn output(&self) -> GymnasiumResult<Lease> {
            self.producer_calls.set(self.producer_calls.get() + 1);
            self.output
                .clone()
                .ok_or_else(|| GymnasiumError::ValueError("fixture producer reached".to_string()))
        }

        fn step(&mut self, action: Lease) -> GymnasiumResult<DeviceStep<Rt>> {
            self.action = Some(action);
            Err(GymnasiumError::ValueError(
                "fixture checked step reached".to_string(),
            ))
        }

        fn assert_unreached(&self, result: GymnasiumResult<impl Sized>) {
            assert!(matches!(result, Err(GymnasiumError::ValueError(_))));
            assert_eq!(self.producer_calls.get(), 0, "lease producer was called");
            assert_eq!(self.device_calls.get(), 0, "device was requested");
            assert!(self.action.is_none(), "checked step was called");
        }
    }

    pub(crate) struct Continuous<const OBS: usize, const ACT: usize>(pub(crate) Provider);

    impl<const OBS: usize, const ACT: usize> ResidentContinuousEnv<Rt> for Continuous<OBS, ACT> {
        const OBS_DIM: usize = OBS;
        const ACT_DIM: usize = ACT;
        const ACTION_LOW: f32 = -1.0;
        const ACTION_HIGH: f32 = 1.0;
        const ACTION_LOW_PER_DIM: &'static [f32] = &[-1.0; ACT];
        const ACTION_HIGH_PER_DIM: &'static [f32] = &[1.0; ACT];
        const MAX_EPISODE_STEPS: usize = 10;

        fn try_new_on(lanes: usize, _seed: u64, device: Dev) -> GymnasiumResult<Self> {
            Ok(Self(Provider::new(lanes, device)))
        }

        fn num_envs(&self) -> usize {
            self.0.lanes
        }

        fn device(&self) -> &Dev {
            self.0.device()
        }

        fn reset(&mut self) {}

        fn obs_packed_buffer(&self) -> GymnasiumResult<Lease> {
            self.0.output()
        }

        fn step_device(&mut self, action: Lease) -> GymnasiumResult<DeviceStep<Rt>> {
            self.0.step(action)
        }
    }

    pub(crate) struct Pixel<const C: usize, const H: usize, const W: usize>(pub(crate) Provider);

    impl<const C: usize, const H: usize, const W: usize> ResidentPixelEnv<Rt> for Pixel<C, H, W> {
        const N_ACTIONS: usize = 2;
        const RENDER_C: usize = C;
        const RENDER_H: usize = H;
        const RENDER_W: usize = W;

        fn try_new_on(lanes: usize, _seed: u64, device: Dev) -> GymnasiumResult<Self> {
            Ok(Self(Provider::new(lanes, device)))
        }

        fn num_envs(&self) -> usize {
            self.0.lanes
        }

        fn device(&self) -> &Dev {
            self.0.device()
        }

        fn reset_env(&mut self) {}

        fn render_packed_buffer(&self) -> GymnasiumResult<Lease> {
            self.0.output()
        }

        fn step_device(&mut self, action: Lease) -> GymnasiumResult<DeviceStep<Rt>> {
            self.0.step(action)
        }
    }

    pub(crate) fn lease(shape: Vec<usize>, dtype: DeviceDType) -> Lease {
        let device = Dev::default();
        let client = Rt::client(&device);
        // Both element types have the same size. The actual bytes represent
        // values of the declared type; no unsafe device-provenance forgery.
        let handle = match dtype {
            DeviceDType::F32 => client.create_from_slice(f32::as_bytes(&[0.0, 0.25, 0.5, 1.0])),
            DeviceDType::U32 => client.create_from_slice(u32::as_bytes(&[0, 1, 2, 3])),
            other => panic!("unexpected test dtype {other:?}"),
        };
        // SAFETY: the handle was allocated by the runtime client for `device`. A raw CubeCL Handle
        // carries no runtime or device identity; safe typed lease APIs expose only resident-owned
        // buffers and cannot import this fixture allocation.
        unsafe { Lease::try_from_handle(handle, shape, dtype, device) }
            .expect("small four-element test lease")
    }

    pub(crate) fn assert_metadata_error(result: GymnasiumResult<impl Sized>, field: &str) {
        let Err(GymnasiumError::ValueError(message)) = result else {
            panic!("expected a typed {field} admission error");
        };
        assert!(message.contains(field), "{message}");
    }

    #[test]
    fn continuous_host_readback_rejects_same_count_wrong_shape() {
        let mut env = Continuous::<2, 1>::try_new(2, 0).expect("fixture construction must succeed");
        env.0.output = Some(lease(vec![1, 4], DeviceDType::F32));
        assert_metadata_error(env.lane_observations(), "shape");
    }

    #[test]
    fn continuous_host_readback_rejects_wrong_dtype() {
        let mut env = Continuous::<2, 1>::try_new(2, 0).expect("fixture construction must succeed");
        env.0.output = Some(lease(vec![2, 2], DeviceDType::U32));
        assert_metadata_error(env.lane_observations(), "dtype");
    }

    #[test]
    fn pixel_host_readback_rejects_same_count_wrong_shape() {
        let mut env = Pixel::<1, 1, 2>::try_new(2, 0).expect("fixture construction must succeed");
        env.0.output = Some(lease(vec![1, 1, 2, 2], DeviceDType::F32));
        assert_metadata_error(env.render_frames(), "shape");
    }

    #[test]
    fn pixel_host_readback_rejects_wrong_dtype() {
        let mut env = Pixel::<1, 1, 2>::try_new(2, 0).expect("fixture construction must succeed");
        env.0.output = Some(lease(vec![2, 1, 1, 2], DeviceDType::U32));
        assert_metadata_error(env.render_frames(), "dtype");
    }

    #[test]
    fn host_readbacks_preserve_values_and_lane_order() {
        let mut continuous =
            Continuous::<2, 1>::try_new(2, 0).expect("fixture construction must succeed");
        continuous.0.output = Some(lease(vec![2, 2], DeviceDType::F32));
        assert_eq!(
            continuous
                .lane_observations()
                .expect("observation readback must succeed"),
            [vec![0.0, 0.25], vec![0.5, 1.0]]
        );
        let mut pixel = Pixel::<1, 1, 2>::try_new(2, 0).expect("fixture construction must succeed");
        pixel.0.output = Some(lease(vec![2, 1, 1, 2], DeviceDType::F32));
        let frames = pixel.render_frames().expect("frame readback must succeed");
        assert_eq!(
            frames,
            [
                RenderFrame::rgb_array(vec![0, 0, 0, 64, 64, 64], 2, 1)
                    .expect("RGB frame construction must succeed"),
                RenderFrame::rgb_array(vec![128, 128, 128, 255, 255, 255], 2, 1)
                    .expect("RGB frame construction must succeed"),
            ]
        );
    }

    fn bad_observation_shape<const OBS: usize>(lanes: usize) {
        let env =
            Continuous::<OBS, 1>::try_new(lanes, 0).expect("fixture construction must succeed");
        env.0.assert_unreached(env.lane_observations());
    }

    #[test]
    fn observation_geometry_fails_before_producer_or_device_calls() {
        bad_observation_shape::<2>(0);
        bad_observation_shape::<0>(2);
        bad_observation_shape::<2>(usize::MAX / 2 + 1);
        bad_observation_shape::<1>(usize::MAX / 4 + 1);
    }

    fn bad_pixel_shape<const C: usize, const H: usize, const W: usize>(lanes: usize) {
        let env = Pixel::<C, H, W>::try_new(lanes, 0).expect("fixture construction must succeed");
        env.0.assert_unreached(env.render_frames());
    }

    #[test]
    fn pixel_geometry_fails_before_producer_or_device_calls() {
        bad_pixel_shape::<1, 1, 1>(0);
        bad_pixel_shape::<0, 1, 1>(1);
        bad_pixel_shape::<1, 0, 1>(1);
        bad_pixel_shape::<1, 1, 0>(1);
        bad_pixel_shape::<4, 1, 1>(1);
        bad_pixel_shape::<1, { usize::MAX }, 2>(1);
        bad_pixel_shape::<2, 1, { usize::MAX / 2 + 1 }>(1);
        bad_pixel_shape::<1, 1, 2>(usize::MAX);
        bad_pixel_shape::<1, 1, { usize::MAX / 3 + 1 }>(1);
        bad_pixel_shape::<1, 1, { usize::MAX / 4 + 1 }>(1);
    }

    fn bad_action_shape<const ACT: usize>(lanes: usize) {
        let mut env =
            Continuous::<1, ACT>::try_new(lanes, 0).expect("fixture construction must succeed");
        let result = env.step_host_actions(&[]);
        env.0.assert_unreached(result);
    }

    #[test]
    fn host_action_geometry_fails_before_upload_or_step() {
        bad_action_shape::<2>(usize::MAX / 2 + 1);
        bad_action_shape::<1>(usize::MAX / 4 + 1);
        bad_action_shape::<1>(0);
        bad_action_shape::<0>(2);
        bad_action_shape::<2>(2); // wrong length for a valid layout
        let mut pixel = Pixel::<1, 1, 2>::try_new(0, 0).expect("fixture construction must succeed");
        let result = pixel.step_host_actions(&[]);
        pixel.0.assert_unreached(result);
        let mut pixel = Pixel::<1, 1, 2>::try_new(2, 0).expect("fixture construction must succeed");
        let result = pixel.step_host_actions(&[0]);
        pixel.0.assert_unreached(result);
    }

    #[test]
    fn host_actions_reach_checked_step_with_exact_values_and_metadata() {
        let client = Rt::client(&Dev::default());
        let mut continuous =
            Continuous::<2, 2>::try_new(2, 0).expect("continuous action fixture with two lanes");
        let actions = [-1.0, -0.5, 0.25, 1.0];
        let error = continuous.step_host_actions(&actions).unwrap_err();
        assert!(error.to_string().contains("fixture checked step reached"));
        let action = continuous
            .0
            .action
            .expect("continuous fixture action captured by checked step");
        action
            .expect(&[2, 2], DeviceDType::F32, &Dev::default())
            .expect("continuous action lease metadata matches the fixture");
        assert_eq!(
            f32::from_bytes(
                &client
                    .read_one(action.into_handle())
                    .expect("read back uploaded continuous actions")
            ),
            actions
        );

        let mut pixel =
            Pixel::<1, 1, 2>::try_new(2, 0).expect("pixel action fixture with two lanes");
        let error = pixel.step_host_actions(&[0, 1]).unwrap_err();
        assert!(error.to_string().contains("fixture checked step reached"));
        let action = pixel
            .0
            .action
            .expect("pixel fixture action captured by checked step");
        action
            .expect(&[2], DeviceDType::U32, &Dev::default())
            .expect("pixel action lease metadata matches the fixture");
        assert_eq!(
            u32::from_bytes(
                &client
                    .read_one(action.into_handle())
                    .expect("read back uploaded pixel actions")
            ),
            [0, 1]
        );
    }
}
