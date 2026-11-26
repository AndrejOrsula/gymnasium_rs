//! Compare resident batch rasterization with serial host rasterization over lane counts. CubeCL
//! CPU results are host evidence, never GPU evidence. Training updates are outside this
//! measurement.
//!
//! # What each timed region contains (measurement contract)
//!
//! `dev_ms` times `reps` calls to the public `render_packed_buffer` method plus one final
//! readback sync. Each call launches the render kernel AND mints the typed lease (host-side
//! metadata validation: byte-extent check + shape/dtype/device attach — no device work and no
//! sync), so the two costs cannot be separated through that method. `mint_us` measures lease
//! validation from the timed region by timing `reps` standalone typed-lease mints over an
//! already-produced render handle (`try_from_handle`, which performs the same validation,
//! with no kernel launch), so `dev_ms`'s launch cost can be judged with the mint share
//! quantified rather than silently included. CPU timing rasterizes to a host buffer (where a
//! CPU conv net would read it). Both sides leave the images where their conv net consumes
//! them, so the render comparison uses the same output location.
//!
//! Run: `cargo run -p gymnasium_envs --features cubecl-wgpu,cubecl-cpu --example
//! pixel_render_scaling --release [-- --runtime cpu|wgpu]`. Without `--runtime`, every enabled
//! runtime is measured in turn.

#[cfg(any(feature = "cubecl-cpu", feature = "cubecl-wgpu"))]
mod sweep {
    use std::hint;
    use std::time::Instant;

    use cubecl::server;
    use gymnasium_core::{CubeClBackend, CubeClBuffer, DeviceDType};
    use gymnasium_envs::{ResidentCartPole, ResidentPixelEnv};
    use server::Handle;

    /// The CartPole render extent; `run` checks it against the environment's published one.
    const C: usize = 2;
    const H: usize = 16;
    const W: usize = 16;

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
                    let is_cart =
                        (rf >= H as f32 - 3.0 && (cf - cart_col).abs() < 2.0) as u8 as f32;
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
    fn render_handle<R: CubeClBackend>(env: &ResidentCartPole<R>) -> Handle {
        env.render_packed_buffer()
            .expect("resident render lease")
            .into_handle()
    }

    /// Time `reps` standalone typed-lease mints over an existing render handle: exactly the
    /// lease-validation work `render_packed_buffer` performs per call (byte-extent check and
    /// metadata attach), with no kernel launch. This separates lease validation from render
    /// timing. Returns seconds for all `reps` mints.
    fn mint_probe<R: CubeClBackend>(handle: &Handle, n: usize, reps: usize) -> f64 {
        let t = Instant::now();
        for _ in 0..reps {
            // SAFETY: `handle` was allocated by the env's own default-device client (the same
            // provider-origin contract `render_packed_buffer` discharges internally).
            let lease = unsafe {
                CubeClBuffer::<R>::try_from_handle(
                    handle.clone(),
                    vec![n, C, H, W],
                    DeviceDType::F32,
                    Default::default(),
                )
            }
            .expect("typed render lease over a live render handle");
            hint::black_box(&lease);
        }
        t.elapsed().as_secs_f64()
    }

    pub(crate) fn run<R: CubeClBackend>() {
        assert_eq!(
            (C, H, W),
            (
                <ResidentCartPole<R> as ResidentPixelEnv<R>>::RENDER_C,
                <ResidentCartPole<R> as ResidentPixelEnv<R>>::RENDER_H,
                <ResidentCartPole<R> as ResidentPixelEnv<R>>::RENDER_W,
            ),
            "the CPU rasterizer's extent must match the resident render"
        );
        let reps = 10usize;
        let client = R::client(&Default::default());

        // Warm up JIT + autotune.
        let mut warm = ResidentCartPole::<R>::new(1024, 0);
        let _ = warm.reset();
        let _ = client.read_one_unchecked(render_handle(&warm));

        println!(
            "Pixel render ({C}x{H}x{W}) on {}: resident (one launch) vs CPU serial rasterize",
            R::LABEL
        );
        println!(
            "{:>9} {:>11} {:>11} {:>11} {:>15}",
            "N", "cpu_ms", "dev_ms", "mint_us", "render_speedup"
        );
        for &n in &[256usize, 1024, 4096, 16_384, 65_536] {
            let mut env = ResidentCartPole::<R>::new(n, 1);
            let init = env.reset(); // Vec<[f32; 4]> — real states to rasterize on the CPU side.

            // The resident path makes `reps` render calls (launch + lease mint) and one small sync
            // (render stays device-resident).
            let t = Instant::now();
            let mut last = render_handle(&env);
            for _ in 1..reps {
                last = render_handle(&env);
            }
            let done = client.read_one_unchecked(last.clone());
            hint::black_box(&done);
            let dev = t.elapsed().as_secs_f64() / reps as f64;

            // Lease-validation share, separated: `reps` mint-only passes over the live handle.
            let mint = mint_probe::<R>(&last, n, reps) / reps as f64;

            // CPU: `reps` serial rasterizations to a host buffer.
            let t = Instant::now();
            let mut img = Vec::new();
            for _ in 0..reps {
                img = cpu_render_n(&init);
            }
            hint::black_box(&img);
            let cpu = t.elapsed().as_secs_f64() / reps as f64;

            println!(
                "{:>9} {:>11.2} {:>11.2} {:>11.2} {:>15.1}",
                n,
                cpu * 1e3,
                dev * 1e3,
                mint * 1e6,
                cpu / dev,
            );
        }
        println!(
            "(dev_ms = per-rep render-method cost: kernel launch + typed-lease mint, with one final \
             readback sync amortized over reps; mint_us separates the lease-validation share \
             (host-side metadata only, no launch, no sync). The resident render stays \
             device-resident for the conv net; CPU rasterizes to host. Combined with the measured \
             GPU Conv2d update win (11-19x, oniro pixel_update_scaling), the pixel training \
             iteration compounds on a GPU: it renders AND updates faster.)"
        );
        println!();
    }
}

#[cfg(any(feature = "cubecl-cpu", feature = "cubecl-wgpu"))]
fn main() {
    use std::env;

    #[cfg(feature = "cubecl-cpu")]
    use cubecl::cpu;
    #[cfg(feature = "cubecl-wgpu")]
    use cubecl::wgpu;

    let args: Vec<String> = env::args().skip(1).collect();
    let selected = match args.as_slice() {
        [] => None,
        [flag, runtime] if flag == "--runtime" => Some(runtime.as_str()),
        _ => panic!("usage: pixel_render_scaling [--runtime cpu|wgpu]"),
    };
    let wants = |name: &str| selected.is_none_or(|runtime| runtime == name);
    let mut ran = false;
    #[cfg(feature = "cubecl-wgpu")]
    if wants("wgpu") {
        sweep::run::<wgpu::WgpuRuntime>();
        ran = true;
    }
    #[cfg(feature = "cubecl-cpu")]
    if wants("cpu") {
        sweep::run::<cpu::CpuRuntime>();
        ran = true;
    }
    assert!(ran, "runtime {selected:?} is not enabled in this build");
}

#[cfg(not(any(feature = "cubecl-cpu", feature = "cubecl-wgpu")))]
fn main() {
    eprintln!("pixel_render_scaling needs the cubecl-cpu and/or cubecl-wgpu feature");
}
