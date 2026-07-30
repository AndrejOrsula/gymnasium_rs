use gymnasium_core::{Env, GymnasiumResult, RenderMode};
use gymnasium_envs::{CartPoleConfig, CartPoleEnv, MountainCarConfig, MountainCarEnv};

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

    cart_pole.render()?;
    mountain_car.render()?;
    Ok(())
}
