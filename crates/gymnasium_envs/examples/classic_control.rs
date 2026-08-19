//! Steps two text-rendered classic-control environments and prints each render.
//!
//! Both are constructed with [`RenderMode::Text`], so [`Env::render`] yields
//! [`RenderOutput::Text`]; the example prints it rather than discarding it, since an
//! example that renders invisibly demonstrates nothing to whoever runs it.

use gymnasium_core::{Env, GymnasiumResult, RenderMode, RenderOutput};
use gymnasium_envs::{CartPoleConfig, CartPoleEnv, MountainCarConfig, MountainCarEnv};

/// Prints a text render, naming any non-text variant instead of silently ignoring it.
fn show(label: &str, output: &RenderOutput) {
    match output {
        RenderOutput::Text(text) => println!("== {label} ==\n{text}"),
        other => println!("== {label} == produced no text render: {other:?}"),
    }
}

fn main() -> GymnasiumResult<()> {
    let mut cart_pole =
        CartPoleEnv::new(CartPoleConfig::default().with_render_mode(RenderMode::Text))?;
    let mut mountain_car =
        MountainCarEnv::new(MountainCarConfig::default().with_render_mode(RenderMode::Text))?;

    cart_pole.reset()?;
    mountain_car.reset()?;

    for _ in 0..3 {
        cart_pole.step(CartPoleEnv::action(1)?)?;
        mountain_car.step(MountainCarEnv::action(2)?)?;
    }

    show("CartPole", &cart_pole.render()?);
    show("MountainCar", &mountain_car.render()?);
    Ok(())
}
