//! The field rows through their public step: a scripted jet herds the tracers, a fire without
//! spread burns out on schedule and a crew in the flames ends the episode, deposits move the
//! sculpting score the way the target says, the garden pays on ticks only, and a probe that
//! walks to the reflector finds it.

use gymnasium_core::Env;
use gymnasium_envs::device_tasks::{
    cell_garden, echo_locate, fluid_herding, pattern_sculpting, wildfire,
};
use gymnasium_envs::{
    CellGardenConfig, CellGardenEnv, CellGardenState, EchoLocateConfig, EchoLocateEnv,
    EchoLocateParams, EchoLocateState, FluidHerdingConfig, FluidHerdingEnv, FluidHerdingState,
    PatternSculptingConfig, PatternSculptingEnv, PatternSculptingState, WildfireConfig,
    WildfireEnv, WildfireParams, WildfireState,
};

use super::values;

fn cloud_centroid(row: &[f32]) -> (f32, f32) {
    use fluid_herding::{CLOUD, TRACERS};
    let (mut x, mut y) = (0.0, 0.0);
    for t in 0..TRACERS {
        x += row[CLOUD + 2 * t];
        y += row[CLOUD + 2 * t + 1];
    }
    (x / TRACERS as f32, y / TRACERS as f32)
}

#[test]
fn an_idle_jet_moves_nothing_and_a_herding_jet_brings_the_cloud_to_the_target() {
    use fluid_herding::{FRACTION, JET_X, JET_Y, TARGET_X, TARGET_Y};
    for key in [3_u32, 10, 400, 0xABCD] {
        let config =
            || FluidHerdingConfig::default().with_initial_state(FluidHerdingState::spawned(key));
        let mut idle = FluidHerdingEnv::new(config()).expect("fluid");
        idle.reset().expect("reset");
        let start = idle.state().expect("state").values;
        for _ in 0..40 {
            let step = idle
                .step(FluidHerdingEnv::action(vec![0.0; 4]).expect("action"))
                .expect("step");
            assert_eq!(step.reward, 0.0);
        }
        // A still fluid moves no tracer.
        assert_eq!(
            &idle.state().expect("state").values[fluid_herding::CLOUD..],
            &start[fluid_herding::CLOUD..]
        );
        // Herding: keep the jet three cells behind the cloud and blow towards the target.
        let mut env = FluidHerdingEnv::new(config()).expect("fluid");
        env.reset().expect("reset");
        let (mut total, mut best) = (0.0_f32, start[FRACTION]);
        for _ in 0..300 {
            let row = env.state().expect("state").values;
            let (cx, cy) = cloud_centroid(&row);
            let (tx, ty) = (row[TARGET_X] - cx, row[TARGET_Y] - cy);
            let norm = (tx * tx + ty * ty).sqrt().max(1e-3);
            let (ux, uy) = (tx / norm, ty / norm);
            let (gx, gy) = (cx - 3.0 * ux, cy - 3.0 * uy);
            let move_x = ((gx - row[JET_X]) / 0.8).clamp(-1.0, 1.0);
            let move_y = ((gy - row[JET_Y]) / 0.8).clamp(-1.0, 1.0);
            let step = env
                .step(FluidHerdingEnv::action(vec![move_x, move_y, ux, uy]).expect("action"))
                .expect("step");
            total += step.reward;
            best = best.max(env.state().expect("state").values[FRACTION]);
            if step.terminated {
                break;
            }
        }
        // The reward telescopes to the fraction's change (plus the bonus on success).
        let end = env.state().expect("state").values;
        let bonus = if end[gymnasium_envs::device_tasks::TERMINAL] > 0.5 {
            1.0
        } else {
            0.0
        };
        assert!((total - (end[FRACTION] - start[FRACTION] + bonus)).abs() < 1e-5);
        assert!(
            best >= 0.25,
            "key {key}: the herded cloud peaked at {best} in the target"
        );
    }
}

#[test]
fn a_fire_without_spread_burns_out_on_schedule() {
    let params = WildfireParams {
        spread_rate: 0.0,
        ..WildfireParams::default()
    };
    let mut env = WildfireEnv::new(
        WildfireConfig::default()
            .with_params(params)
            .with_initial_state(WildfireState::spawned(17)),
    )
    .expect("fire");
    env.reset().expect("reset");
    let starting = env.state().expect("state").values[wildfire::BURNING];
    assert!((1.0..=2.0).contains(&starting));
    for step_index in 1..=4 {
        let step = env
            .step(WildfireEnv::action(vec![0]).expect("action"))
            .expect("step");
        assert_eq!(step.reward, 0.0);
        assert_eq!(step.terminated, step_index == 4, "step {step_index}");
    }
    let row = env.state().expect("state").values;
    assert_eq!(row[wildfire::IGNITED], starting);
    assert!(row[wildfire::FIRE..].iter().all(|f| *f == 0.0));
}

#[test]
fn the_crew_clears_fuel_and_walking_into_the_fire_ends_the_episode() {
    use wildfire::{CREW_X, CREW_Y, FIRE, FUEL, N};
    let params = WildfireParams {
        spread_rate: 0.0,
        ..WildfireParams::default()
    };
    let mut state = WildfireState::spawned(23);
    // Light the cell east of the crew.
    let (x, y) = (state.values[CREW_X] as usize, state.values[CREW_Y] as usize);
    state.values[FIRE + y * N + x + 1] = 9.0;
    state.values[FUEL + y * N + x + 1] = 1.0;
    state.values[wildfire::BURNING] += 1.0;
    let mut env = WildfireEnv::new(
        WildfireConfig::default()
            .with_params(params)
            .with_initial_state(state),
    )
    .expect("fire");
    env.reset().expect("reset");
    // North first: the crew clears the cell it reaches.
    env.step(WildfireEnv::action(vec![1]).expect("action"))
        .expect("step");
    assert_eq!(
        env.state().expect("state").values[FUEL + (y + 1) * N + x],
        0.0
    );
    // Then south-east into the burning cell: east from the start row.
    env.step(WildfireEnv::action(vec![3]).expect("action"))
        .expect("step");
    let step = env
        .step(WildfireEnv::action(vec![2]).expect("action"))
        .expect("step");
    assert!(step.terminated);
    // The crew's loss also charges every fuelled cell the fire has not reached.
    let unburnt = wildfire::unburnt(&env.state().expect("state").values);
    assert!(unburnt > 900.0);
    let charged = params.crew_penalty + params.burn_cost * f64::from(unburnt);
    assert!(
        (f64::from(step.reward) + charged).abs() < 1e-4,
        "{}",
        step.reward
    );
}

#[test]
fn deposits_inside_the_target_raise_the_score_and_outside_lower_it() {
    use pattern_sculpting::{BRUSH_X, BRUSH_Y, N, SHAPE, in_target};
    for key in [1_u32, 2, 3, 4, 5, 6, 7, 8] {
        let state = PatternSculptingState::spawned(key);
        let shape = state.values[SHAPE] as u32;
        let cells: Vec<(usize, usize)> = (2..N - 2)
            .flat_map(|j| (2..N - 2).map(move |i| (i, j)))
            .collect();
        // A spot whose whole brush footprint is inside (or outside) the target.
        let covered = |i: usize, j: usize, inside: bool| {
            (i - 2..=i + 2).all(|a| (j - 2..=j + 2).all(|b| in_target(shape, a, b) == inside))
        };
        for inside in [true, false] {
            let Some(&(i, j)) = cells.iter().find(|&&(i, j)| covered(i, j, inside)) else {
                continue;
            };
            let mut pinned = state;
            pinned.values[BRUSH_X] = i as f32;
            pinned.values[BRUSH_Y] = j as f32;
            let mut env = PatternSculptingEnv::new(
                PatternSculptingConfig::default().with_initial_state(pinned),
            )
            .expect("medium");
            env.reset().expect("reset");
            let step = env
                .step(PatternSculptingEnv::action(vec![0.0, 0.0, 1.0]).expect("action"))
                .expect("step");
            assert_eq!(
                step.reward > 0.0,
                inside,
                "key {key} at ({i}, {j}): {}",
                step.reward
            );
        }
    }
}

#[test]
fn the_garden_pays_on_ticks_and_the_cursor_toggles_cells() {
    use cell_garden::{CURSOR_X, CURSOR_Y, GRID, N};
    let mut env = CellGardenEnv::new(
        CellGardenConfig::default().with_initial_state(CellGardenState::spawned(77)),
    )
    .expect("garden");
    env.reset().expect("reset");
    let mut paid = Vec::new();
    for _ in 0..9 {
        let step = env
            .step(CellGardenEnv::action(vec![0]).expect("action"))
            .expect("step");
        paid.push(step.reward != 0.0);
    }
    // The first tick is the third decision, then every third (`tick_every` = 3).
    assert_eq!(
        paid,
        [false, false, true, false, false, true, false, false, true]
    );
    let row = env.state().expect("state").values;
    let cell = GRID + row[CURSOR_Y] as usize * N + row[CURSOR_X] as usize;
    let before = row[cell];
    env.step(CellGardenEnv::action(vec![5]).expect("action"))
        .expect("step");
    assert_eq!(env.state().expect("state").values[cell], 1.0 - before);
}

#[test]
fn a_probe_walking_to_the_reflector_finds_it_and_pings_are_heard() {
    use echo_locate::{PROBE_X, PROBE_Y, REFLECTOR_X, REFLECTOR_Y};
    let params = EchoLocateParams::default();
    for key in [6_u32, 60, 600, 6_000] {
        let mut env = EchoLocateEnv::new(
            EchoLocateConfig::default().with_initial_state(EchoLocateState::spawned(key)),
        )
        .expect("field");
        env.reset().expect("reset");
        let first = env
            .step(EchoLocateEnv::action(vec![0.0, 0.0, 1.0]).expect("action"))
            .expect("step");
        let heard = values(&first.observation)[3..]
            .iter()
            .any(|v| v.abs() > 1e-3);
        assert!(heard, "key {key}: the ping was not heard");
        let mut found = false;
        for _ in 0..200 {
            let row = env.state().expect("state").values;
            let (dx, dy) = (
                row[REFLECTOR_X] - row[PROBE_X],
                row[REFLECTOR_Y] - row[PROBE_Y],
            );
            let norm = (dx * dx + dy * dy).sqrt().max(1e-3);
            let step = env
                .step(EchoLocateEnv::action(vec![dx / norm, dy / norm, -1.0]).expect("action"))
                .expect("step");
            if step.terminated {
                assert!((step.reward - (1.0 - params.step_cost as f32)).abs() < 1e-6);
                found = true;
                break;
            }
        }
        assert!(found, "key {key}: the probe never reached the reflector");
    }
}

#[test]
fn pinned_states_with_off_grid_indices_are_refused() {
    let mut garden = CellGardenState::spawned(1);
    garden.values[cell_garden::CURSOR_X] = 40.0;
    let refused = CellGardenEnv::new(CellGardenConfig::default().with_initial_state(garden))
        .and_then(|mut env| env.reset().map(|_| ()));
    assert!(refused.is_err());
    let mut fire = WildfireState::spawned(1);
    fire.values[wildfire::CREW_Y] = -1.0;
    let refused = WildfireEnv::new(WildfireConfig::default().with_initial_state(fire))
        .and_then(|mut env| env.reset().map(|_| ()));
    assert!(refused.is_err());
    let mut fluid = FluidHerdingState::spawned(1);
    fluid.values[fluid_herding::CLOUD + 1] = 31.5;
    let refused = FluidHerdingEnv::new(FluidHerdingConfig::default().with_initial_state(fluid))
        .and_then(|mut env| env.reset().map(|_| ()));
    assert!(refused.is_err());
}

#[test]
fn a_pinned_crew_must_stand_on_the_grid() {
    let pinned = |x: usize, y: usize| {
        let mut state = WildfireState::spawned(0);
        state.values[wildfire::CREW_X] = x as f32;
        state.values[wildfire::CREW_Y] = y as f32;
        WildfireEnv::new(WildfireConfig::default().with_initial_state(state))
            .and_then(|mut env| env.reset().map(|_| ()))
    };
    let last = wildfire::N - 1;
    assert!(pinned(last, last).is_ok());
    assert!(pinned(last + 1, last).is_err());
    assert!(pinned(last, last + 1).is_err());
}

#[test]
fn pinned_fuel_outside_the_unit_range_is_refused() {
    let pinned = |fuel: f32| {
        let mut state = WildfireState::spawned(0);
        state.values[wildfire::FUEL] = fuel;
        WildfireEnv::new(WildfireConfig::default().with_initial_state(state))
            .and_then(|mut env| env.reset().map(|_| ()))
    };
    assert!(pinned(2.0).is_err());
    assert!(pinned(-0.5).is_err());
    assert!(pinned(1.0).is_ok());
}
