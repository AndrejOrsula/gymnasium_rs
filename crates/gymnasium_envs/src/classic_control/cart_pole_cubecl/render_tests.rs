//! Bit identity of the CartPole render, in both of its unit shapes (one pixel or one row per
//! unit), against the original one-unit-per-pixel kernel, on every enabled CubeCL runtime.
//!
//! `render_pixels` only hoists lane, channel and row invariants out of the per-pixel work, so its
//! raster must match the reference byte for byte for every finite state and positive pole
//! length — including the exact pixel-boundary ties where a fused multiply-add or reordered
//! operation would flip a pixel.

use core::f32::consts::PI;
#[cfg(feature = "cubecl-cpu")]
use cubecl::cpu::CpuRuntime;
use cubecl::prelude::*;
#[cfg(feature = "cubecl-wgpu")]
use cubecl::wgpu::WgpuRuntime;
use cubecl_runtime::runtime::Runtime;
use gymnasium_core::EnvParams;

use super::super::cart_pole_params::{CART_POLE_PARAM_COUNT, CartPoleParams, IDX_LENGTH};
use super::super::resident;
use super::kernels::{CARTPOLE_CUBE_BLOCK, render_pixels, render_pixels_reference};

const OBS_DIM: usize = 4;
const PIXELS_PER_LANE: usize = 2 * 16 * 16;
const ROWS_PER_LANE: usize = 2 * 16;

/// Positions: the origin, signed zeros, a subnormal, the track edges, exact column ties
/// (`(k / 16 - 0.5) · 4.8` lands the cart centre on column `k` at the default zoom), and
/// far-off-screen magnitudes up to `f32::MAX`.
const POSITIONS: [f32; 20] = [
    0.0,
    -0.0,
    1.0e-40,
    -1.0e-40,
    2.4,
    -2.4,
    4.8,
    -4.8,
    0.3,
    -0.3,
    0.6,
    -1.5,
    2.1,
    -2.1,
    1.0e3,
    -1.0e3,
    1.0e30,
    -1.0e30,
    f32::MAX,
    -f32::MAX,
];

/// Angles: upright, the termination threshold, exact slant ties (`0.25` moves the pole one
/// column per row), a half turn, and huge magnitudes.
const ANGLES: [f32; 16] = [
    0.0,
    -0.0,
    0.209_439_5,
    -0.209_439_5,
    0.25,
    -0.25,
    0.125,
    -0.0625,
    1.0,
    -1.0,
    PI,
    -PI,
    1.0e3,
    -1.0e3,
    f32::MAX,
    -f32::MAX,
];

/// Velocities: at rest, exact look-ahead ties (`dt = 0.15`), moderate, huge, and the
/// magnitudes whose look-ahead overflows to infinity.
const VELOCITIES: [f32; 14] = [
    0.0,
    -0.0,
    1.0,
    -1.0,
    2.0,
    -2.0,
    10.0 / 3.0,
    -10.0 / 3.0,
    50.0,
    -50.0,
    1.0e20,
    -1.0e20,
    f32::MAX,
    -f32::MAX,
];

/// Half-lengths below, at, straddling and above the 0.5 camera fit.
const LENGTHS: [f32; 13] = [
    0.5,
    0.499_999_97,
    0.500_000_06,
    0.25,
    0.05,
    1.0e-3,
    1.0e-30,
    0.75,
    1.0,
    2.5,
    10.0,
    1.0e3,
    1.0e30,
];

/// Half-lengths whose zoom (`0.5 / length`) and pole height are short binary fractions, so the
/// lattice lanes hit exact ties under zoom as well as at the default camera.
const TIE_LENGTHS: [f32; 11] = [0.5, 0.625, 0.75, 1.0, 1.25, 2.0, 2.5, 5.0, 0.25, 0.125, 0.3];

/// SplitMix64: a dependency-free deterministic stream for the pseudo-random lanes.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform in `[-scale, scale)`.
    fn uniform(&mut self, scale: f32) -> f32 {
        let unit = (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32;
        (unit * 2.0 - 1.0) * scale
    }

    /// Any finite f32 bit pattern, sign and exponent included.
    fn finite_bits(&mut self) -> f32 {
        loop {
            let value = f32::from_bits(self.next_u64() as u32);
            if value.is_finite() {
                return value;
            }
        }
    }

    /// A value from one of several regimes: on-screen, near the camera's range, or any finite.
    fn state_value(&mut self, on_screen: f32) -> f32 {
        match self.next_u64() % 4 {
            0 => self.uniform(on_screen),
            1 => self.uniform(on_screen * 4.0),
            2 => self.uniform(on_screen * 1.0e3),
            _ => self.finite_bits(),
        }
    }
}

/// `num_envs` lanes of packed `[N, 4]` state and `[N, CART_POLE_PARAM_COUNT]` parameters. Lanes
/// below the engineered count walk the edge-case tables with co-prime strides so the dimensions
/// combine differently per lane; the rest are pseudo-random. `offset` shifts the walk so small
/// batches do not all start at lane zero's combination.
fn scenario(num_envs: usize, offset: usize, seed: u64) -> (Vec<f32>, Vec<f32>) {
    let defaults = CartPoleParams::defaults().to_f32_values();
    assert_eq!(defaults.len(), CART_POLE_PARAM_COUNT);
    let mut rng = SplitMix64(seed);
    let engineered = num_envs * 3 / 5 + 1;
    let mut state = Vec::with_capacity(num_envs * OBS_DIM);
    let mut params = Vec::with_capacity(num_envs * CART_POLE_PARAM_COUNT);
    for lane in 0..num_envs {
        let j = lane + offset;
        let (row, length) = if lane < engineered {
            (
                [
                    POSITIONS[j % POSITIONS.len()],
                    VELOCITIES[(j / 3) % VELOCITIES.len()],
                    ANGLES[(j / 5) % ANGLES.len()],
                    VELOCITIES[(j / 7 + 3) % VELOCITIES.len()],
                ],
                LENGTHS[(j / 2) % LENGTHS.len()],
            )
        } else if rng.next_u64().is_multiple_of(3) {
            // Lattice values that land cart edges and pole strokes exactly on pixel boundaries,
            // where any reordering or fusion of the per-pixel arithmetic would flip a pixel.
            let mut lattice = |steps: u64, unit: f32| {
                let k = (rng.next_u64() % (2 * steps + 1)) as f32 - steps as f32;
                k * unit
            };
            let row = [
                lattice(48, 0.15),
                lattice(16, 2.0),
                lattice(32, 1.0 / 64.0),
                lattice(16, 0.5),
            ];
            let length = TIE_LENGTHS[(rng.next_u64() % TIE_LENGTHS.len() as u64) as usize];
            (row, length)
        } else {
            let length = match rng.next_u64() % 3 {
                0 => 0.5,
                1 => 0.01 + (rng.uniform(1.0) + 1.0) * 0.245,
                _ => 0.5 + (rng.uniform(1.0) + 1.0) * 2.0,
            };
            (
                [
                    rng.state_value(2.4),
                    rng.state_value(2.0),
                    rng.state_value(0.21),
                    rng.state_value(2.0),
                ],
                length,
            )
        };
        assert!(row.iter().all(|value| value.is_finite()));
        assert!(length.is_finite() && length > 0.0);
        state.extend_from_slice(&row);
        let mut lane_params = defaults.clone();
        lane_params[IDX_LENGTH] = length;
        params.extend_from_slice(&lane_params);
    }
    (state, params)
}

/// Render `state`/`params` through the reference and through `render_pixels` in each unit shape
/// on runtime `R`, with the production launch shapes. Returns the raw output bytes of
/// `(reference, [one pixel per unit, one row per unit])`.
fn render_all(client: &Client, state: &[f32], params: &[f32]) -> (Vec<u8>, [Vec<u8>; 2]) {
    let num_envs = state.len() / OBS_DIM;
    let elems = num_envs * PIXELS_PER_LANE;
    let bytes = elems * size_of::<f32>();
    let state_h = client.create_from_slice(f32::as_bytes(state));
    let params_h = client.create_from_slice(f32::as_bytes(params));

    let ref_out = client.empty(bytes);
    let (cubes, dim) = resident::launch_dims(client, elems as u32, CARTPOLE_CUBE_BLOCK);
    // SAFETY: every handle was allocated by `client` with exactly the element counts passed
    // here, the kernels length-guard their units, and no launch aliases an input with its output.
    unsafe {
        render_pixels_reference::launch(
            client,
            cubes,
            dim,
            BufferArg::from_raw_parts(state_h.clone(), state.len()),
            BufferArg::from_raw_parts(params_h.clone(), params.len()),
            BufferArg::from_raw_parts(ref_out.clone(), elems),
        );
    }
    let shapes = [false, true].map(|row_per_unit| {
        let units = if row_per_unit {
            num_envs * ROWS_PER_LANE
        } else {
            elems
        };
        let out = client.empty(bytes);
        let (cubes, dim) = resident::launch_dims(client, units as u32, CARTPOLE_CUBE_BLOCK);
        // SAFETY: as for the reference launch above.
        unsafe {
            render_pixels::launch(
                client,
                cubes,
                dim,
                BufferArg::from_raw_parts(state_h.clone(), state.len()),
                BufferArg::from_raw_parts(params_h.clone(), params.len()),
                BufferArg::from_raw_parts(out.clone(), elems),
                row_per_unit,
            );
        }
        client.read_one_unchecked(out).to_vec()
    });
    (client.read_one_unchecked(ref_out).to_vec(), shapes)
}

fn assert_render_matches_reference<R: Runtime>() {
    let client = R::client(&R::Device::default());
    let mut lit_total = 0usize;
    let mut zoomed_lit = 0usize;
    // The three lane counts the contract names, plus one wide batch for pseudo-random coverage.
    for (case, num_envs) in [1usize, 37, 1000, 65_536].into_iter().enumerate() {
        for (pass, offset) in [0usize, 11, 523].into_iter().enumerate() {
            let seed = 0x5eed_0000 + (case * 16 + pass) as u64;
            let (state, params) = scenario(num_envs, offset, seed);
            let (reference, shapes) = render_all(&client, &state, &params);
            assert_eq!(reference.len(), num_envs * PIXELS_PER_LANE * 4);
            for (shape, rendered) in ["one pixel per unit", "one row per unit"]
                .into_iter()
                .zip(&shapes)
            {
                assert_eq!(rendered.len(), reference.len());
                if *rendered == reference {
                    continue;
                }
                let got = f32::from_bytes(rendered);
                let want = f32::from_bytes(&reference);
                let first = (0..got.len())
                    .find(|&k| got[k].to_bits() != want[k].to_bits())
                    .expect("differing bytes imply a differing pixel");
                let lane = first / PIXELS_PER_LANE;
                let rem = first % PIXELS_PER_LANE;
                panic!(
                    "{}: render_pixels ({shape}) diverges from the per-pixel reference at \
                     N={num_envs} offset={offset}: lane {lane} channel {} row {} col {}: {} vs \
                     reference {}; state {:?}, length {}",
                    client.name(),
                    rem / 256,
                    (rem % 256) / 16,
                    rem % 16,
                    got[first],
                    want[first],
                    &state[lane * OBS_DIM..(lane + 1) * OBS_DIM],
                    params[lane * CART_POLE_PARAM_COUNT + IDX_LENGTH],
                );
            }
            // Guard against a vacuous pass: the raster is binary and actually draws.
            let pixels = f32::from_bytes(&reference);
            assert!(pixels.iter().all(|&p| p == 0.0 || p == 1.0));
            lit_total += pixels.iter().filter(|&&p| p == 1.0).count();
            zoomed_lit += pixels
                .as_chunks::<PIXELS_PER_LANE>()
                .0
                .iter()
                .enumerate()
                .filter(|(lane, _)| params[lane * CART_POLE_PARAM_COUNT + IDX_LENGTH] > 0.5)
                .map(|(_, image)| image.iter().filter(|&&p| p == 1.0).count())
                .sum::<usize>();
        }
    }
    assert!(lit_total > 10_000, "only {lit_total} lit pixels rendered");
    assert!(
        zoomed_lit > 1_000,
        "only {zoomed_lit} lit pixels on zoomed lanes"
    );
}

#[cfg(feature = "cubecl-cpu")]
#[test]
fn render_is_bit_identical_to_per_pixel_reference_on_cubecl_cpu() {
    assert_render_matches_reference::<CpuRuntime>();
}

#[cfg(feature = "cubecl-wgpu")]
#[test]
fn render_is_bit_identical_to_per_pixel_reference_on_wgpu() {
    assert_render_matches_reference::<WgpuRuntime>();
}
