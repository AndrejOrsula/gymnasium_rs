//! The FIRST of the pixel wedge's two compounding factors: rendering the observation. The
//! resident env rasterizes all N lanes' images in one on-device launch (state stays resident,
//! no host round-trip); a CPU pixel env rasterizes them serially. Swept over N — like the env
//! step, GPU-parallel rendering pulls away from CPU-serial rendering as N grows.
//!
//! The SECOND factor — the Conv2d update over the `[batch, C, H, W]` image batch — is already
//! measured GPU-favorable (11-19x, oniro `examples/pixel_update_scaling`). A pixel training
//! iteration does BOTH, so the GPU wins compound: it renders faster AND updates faster.
//!
//! GPU timing is render launches + one small sync (the wedge keeps the render device-resident
//! for the conv net); CPU timing rasterizes to a host buffer (where a CPU conv net would read
//! it). Both leave the images where their conv net consumes them — a fair render comparison.
//!
//! Run: `cargo run -p gymnasium_envs --features cubecl-wgpu --example pixel_render_scaling --release`
#![cfg(feature = "cubecl-wgpu")]

use cubecl::prelude::*;
use cubecl::wgpu::WgpuRuntime;
use gymnasium_envs::{ResidentPixelEnv, WgpuResidentCartPole};
use std::hint::black_box;
use std::time::Instant;

const C: usize = WgpuResidentCartPole::RENDER_C;
const H: usize = WgpuResidentCartPole::RENDER_H;
const W: usize = WgpuResidentCartPole::RENDER_W;

/// CPU rasterize matching the `render_pixels` kernel: one lane's state -> a `[C, H, W]` image.
fn cpu_render_one(s: [f32; 4], out: &mut [f32]) {
    for (ch, chunk) in out.chunks_mut(H * W).enumerate() {
        let (xv, thv) = if ch == 1 {
            (s[0] + s[1] * 0.15, s[2] + s[3] * 0.15)
        } else {
            (s[0], s[2])
        };
        let cart_col = (xv / 4.8 + 0.5) * W as f32;
        let pivot = H as f32 - 3.0;
        for r in 0..H {
            for c in 0..W {
                let (rf, cf) = (r as f32, c as f32);
                let is_cart = (rf >= H as f32 - 3.0 && (cf - cart_col).abs() < 2.0) as u8 as f32;
                let pole_col = cart_col + (pivot - rf) * thv * 4.0;
                let is_pole = (rf <= pivot && (cf - pole_col).abs() < 1.3) as u8 as f32;
                chunk[r * W + c] = is_cart.max(is_pole);
            }
        }
    }
}

fn cpu_render_n(states: &[[f32; 4]]) -> Vec<f32> {
    let mut out = vec![0.0f32; states.len() * C * H * W];
    for (i, s) in states.iter().enumerate() {
        cpu_render_one(*s, &mut out[i * C * H * W..(i + 1) * C * H * W]);
    }
    out
}

/// The `[N, C, H, W]` render as a raw handle to read back, via the typed lease.
fn render_handle(env: &WgpuResidentCartPole) -> cubecl::server::Handle {
    env.render_packed_buffer()
        .expect("resident render lease")
        .into_handle()
}

fn main() {
    let reps = 10usize;
    let client = WgpuRuntime::client(&Default::default());

    // Warm up JIT + autotune.
    let mut warm = WgpuResidentCartPole::new(1024, 0);
    warm.reset();
    let _ = client.read_one_unchecked(render_handle(&warm));

    println!("Pixel render ({C}x{H}x{W}), GPU on-device (one launch) vs CPU serial rasterize");
    println!(
        "{:>9} {:>11} {:>11} {:>15}",
        "N", "cpu_ms", "gpu_ms", "render_speedup"
    );
    for &n in &[256usize, 1024, 4096, 16_384, 65_536] {
        let mut env = WgpuResidentCartPole::new(n, 1);
        let init = env.reset(); // Vec<[f32; 4]> — real states to rasterize on the CPU side.

        // GPU: `reps` render launches + one small sync (render stays device-resident).
        let t = Instant::now();
        let mut last = render_handle(&env);
        for _ in 1..reps {
            last = render_handle(&env);
        }
        let done = client.read_one_unchecked(last);
        black_box(&done);
        let gpu = t.elapsed().as_secs_f64() / reps as f64;

        // CPU: `reps` serial rasterizations to a host buffer.
        let t = Instant::now();
        let mut img = Vec::new();
        for _ in 0..reps {
            img = cpu_render_n(&init);
        }
        black_box(&img);
        let cpu = t.elapsed().as_secs_f64() / reps as f64;

        println!(
            "{:>9} {:>11.2} {:>11.2} {:>15.1}",
            n,
            cpu * 1e3,
            gpu * 1e3,
            cpu / gpu,
        );
    }
    println!(
        "(GPU render stays device-resident for the conv net; CPU rasterizes to host. Combined \
         with the measured Conv2d update win (11-19x, oniro pixel_update_scaling), the pixel \
         training iteration compounds: GPU renders AND updates faster.)"
    );
}
