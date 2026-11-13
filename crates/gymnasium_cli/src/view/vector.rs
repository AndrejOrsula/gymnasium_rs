//! Private vector live-view owner of the view command (see the seam map in
//! [`super`]): the fixed-width [`VectorLiveApp`] over one native vector
//! environment, its per-worker [`VectorWorker`] mirrors, batched
//! action/observation plumbing, and the NextStep-autoreset worker-update
//! rules ([`apply_vector_worker_update`]) that reject mismatched reset
//! semantics without mutating worker state.

use std::num::NonZeroU32;
use std::time::Duration;

use gymnasium::{VectorAutoResetMode, VectorResetOptions, VectorWorkerStep, VectorWorkerStepKind};
use gymnasium_tui::EpisodeProgress;
use gymnasium_tui::TileStatus;
use gymnasium_tui::TileVisual;
use gymnasium_tui::rendering::{Buffer, Rect};
use gymnasium_tui::runner::{RunnerMode, RunnerState, TerminalApp};
use rand::rngs::StdRng;

use super::support;
use crate::{CliError, CliResult};

struct VectorWorker {
    index: usize,
    title: String,
    observation: gymnasium::envs::Observation,
    rng: StdRng,
    progress: EpisodeProgress,
    visual: TileVisual,
}

impl VectorWorker {
    fn status(&self) -> TileStatus {
        self.progress.status()
    }

    fn replace_observation(
        &mut self,
        observation: gymnasium::envs::Observation,
        visual: TileVisual,
    ) {
        self.observation = observation;
        self.visual = visual;
    }
}

pub(super) struct VectorLiveApp {
    env: gymnasium::envs::AnyNativeFamilyVectorEnv,
    single_observation_shape: Vec<usize>,
    workers: Vec<VectorWorker>,
    step_interval: Duration,
    presentation: support::Presentation,
    closed: bool,
}

impl VectorLiveApp {
    #[cfg(test)]
    pub(super) fn new(
        catalog: &gymnasium::envs::NativeEnvCatalog,
        env_id: impl Into<String>,
        count: usize,
        base_seed: u64,
        params: std::collections::BTreeMap<String, gymnasium::InfoValue>,
        fallback_fps: NonZeroU32,
    ) -> CliResult<Self> {
        Self::new_with_presentation(
            catalog,
            support::ViewEnv::new(env_id, std::collections::BTreeMap::new()),
            count,
            base_seed,
            params,
            fallback_fps,
            support::Presentation::default(),
        )
    }

    pub(super) fn new_with_presentation(
        catalog: &gymnasium::envs::NativeEnvCatalog,
        env: support::ViewEnv,
        count: usize,
        base_seed: u64,
        params: std::collections::BTreeMap<String, gymnasium::InfoValue>,
        fallback_fps: NonZeroU32,
        presentation: support::Presentation,
    ) -> CliResult<Self> {
        use rand::SeedableRng;

        if count == 0 {
            return Err(CliError::unsupported(
                "vector live view requires at least one worker",
            ));
        }
        let support::ViewEnv {
            id: env_id,
            options,
        } = env;
        let seeds = (0..count)
            .map(|index| support::tile_seed(base_seed, index))
            .collect::<CliResult<Vec<_>>>()?;
        let mut env = catalog.make_family_vector(
            gymnasium::envs::NativeVectorEnvConfig::new(&env_id, count)
                .with_options(options)
                .with_seed(base_seed)
                .with_render_mode(presentation.render.clone())
                .with_auto_reset_mode(VectorAutoResetMode::NextStep)
                .with_params_map(params),
        )?;
        let single_observation_shape = env.observation_shape().to_vec();
        let reset = match env.reset(VectorResetOptions::default()) {
            Ok(reset) => reset,
            Err(error) => {
                return Err(close_after_vector_initialization_error(env, error.into()));
            }
        };
        if reset.reset_mask().len() != count || reset.reset_mask().iter().any(|reset| !reset) {
            let error = CliError::unsupported(format!(
                "initial vector reset mask must contain {count} true entries, got {:?}",
                reset.reset_mask()
            ));
            return Err(close_after_vector_initialization_error(env, error));
        }
        let observations = match gymnasium::split_batched_tensor::<f32, gymnasium::envs::Observation>(
            reset.observations(),
            count,
            &single_observation_shape,
        ) {
            Ok(observations) => observations,
            Err(error) => {
                return Err(close_after_vector_initialization_error(env, error.into()));
            }
        };
        let visuals = match vector_visuals(&mut env, count) {
            Ok(visuals) => visuals,
            Err(error) => {
                return Err(close_after_vector_initialization_error(env, error));
            }
        };
        let workers = observations
            .into_iter()
            .zip(visuals)
            .zip(seeds)
            .enumerate()
            .map(|(index, ((observation, visual), seed))| VectorWorker {
                index,
                title: support::tile_title(env.spec().identity(), index),
                observation,
                rng: StdRng::seed_from_u64(seed),
                progress: EpisodeProgress::new(),
                visual,
            })
            .collect();

        let step_interval = support::render_interval(env.render_fps(), fallback_fps);
        Ok(Self {
            env,
            single_observation_shape,
            workers,
            step_interval,
            presentation,
            closed: false,
        })
    }

    fn tick(&mut self) -> CliResult<()> {
        // Each worker keeps its own RNG stream, so a replayed worker draws the
        // same action sequence regardless of action family.
        let step = self
            .env
            .step_sampled_per_worker(self.workers.iter_mut().map(|worker| &mut worker.rng))?;
        let count = self.workers.len();
        let semantics = step.worker_steps(count)?;
        let observations = gymnasium::split_batched_tensor::<f32, gymnasium::envs::Observation>(
            step.observations(),
            count,
            &self.single_observation_shape,
        )?;
        let visuals = vector_visuals(&mut self.env, count)?;

        for ((((worker, observation), visual), semantic), reward) in self
            .workers
            .iter_mut()
            .zip(observations)
            .zip(visuals)
            .zip(semantics)
            .zip(step.rewards())
        {
            apply_vector_worker_update(worker, observation, visual, semantic, f64::from(*reward))?;
        }
        Ok(())
    }

    pub(super) fn close_vector(&mut self) -> CliResult<()> {
        support::close_once(&mut self.closed, || self.env.close().map_err(Into::into))
    }

    #[must_use]
    fn fixed_width_error(&self) -> CliError {
        CliError::unsupported(format!(
            "vector width fixed at {}; restart with --count to change it",
            self.workers.len()
        ))
    }
}

impl Drop for VectorLiveApp {
    fn drop(&mut self) {
        let _ = self.close_vector();
    }
}

impl TerminalApp for VectorLiveApp {
    type Error = CliError;

    fn mode(&self) -> RunnerMode {
        RunnerMode::Vector
    }

    fn tile_count(&self) -> usize {
        self.workers.len()
    }

    fn step_interval(&self) -> Duration {
        self.step_interval
    }

    fn render(&self, state: &RunnerState, area: Rect, buffer: &mut Buffer) {
        support::render_tiles(
            self.workers
                .iter()
                .map(|worker| (worker.title.as_str(), &worker.visual, worker.status())),
            &self.presentation,
            state,
            area,
            buffer,
        );
    }

    fn step(&mut self) -> Result<(), Self::Error> {
        self.tick()
    }

    fn add_tile(&mut self) -> Result<(), Self::Error> {
        Err(self.fixed_width_error())
    }

    fn remove_tile(&mut self) -> Result<(), Self::Error> {
        Err(self.fixed_width_error())
    }

    fn close(&mut self) -> Result<(), Self::Error> {
        self.close_vector()
    }
}

fn apply_vector_worker_update(
    worker: &mut VectorWorker,
    observation: gymnasium::envs::Observation,
    visual: TileVisual,
    semantic: VectorWorkerStep,
    reward: f64,
) -> CliResult<()> {
    match semantic.kind() {
        VectorWorkerStepKind::Transition => {
            if worker.progress.pending_reset() {
                return Err(CliError::unsupported(format!(
                    "vector worker {} expected a next-step reset entry",
                    worker.index
                )));
            }
            worker.replace_observation(observation, visual);
            worker
                .progress
                .on_transition(reward, semantic.terminated(), semantic.truncated());
        }
        VectorWorkerStepKind::NextStepAutoReset => {
            if !worker.progress.pending_reset() {
                return Err(CliError::unsupported(format!(
                    "vector worker {} reset without a preceding terminal transition",
                    worker.index
                )));
            }
            worker.replace_observation(observation, visual);
            worker.progress.on_reset();
        }
        VectorWorkerStepKind::SameStepAutoReset => {
            return Err(CliError::unsupported(format!(
                "vector worker {} returned same-step autoreset while NextStep was configured",
                worker.index
            )));
        }
    }
    Ok(())
}

fn vector_visuals(
    env: &mut gymnasium::envs::AnyNativeFamilyVectorEnv,
    worker_count: usize,
) -> CliResult<Vec<TileVisual>> {
    let outputs = env.render()?;
    if outputs.len() != worker_count {
        return Err(CliError::unsupported(format!(
            "vector render returned {} frames for {worker_count} workers",
            outputs.len()
        )));
    }
    outputs
        .into_iter()
        .enumerate()
        .map(|(index, output)| {
            support::visual_from_output(output, &format!("vector worker {index}"))
        })
        .collect()
}

/// [`support::close_after_initialization_error`] for the vector environment.
#[must_use]
fn close_after_vector_initialization_error(
    env: gymnasium::envs::AnyNativeFamilyVectorEnv,
    primary: CliError,
) -> CliError {
    support::close_after_initialization_error(
        env,
        primary,
        gymnasium::envs::AnyNativeFamilyVectorEnv::close,
    )
}

#[cfg(test)]
mod tests {
    use gymnasium::TensorLike;

    use super::*;
    use crate::cleanup;
    use crate::view::support::DEFAULT_FALLBACK_FPS;

    #[test]
    fn vector_live_catalog_is_seeded_next_step_and_deterministic() {
        let catalog = gymnasium::envs::NativeEnvCatalog::new().unwrap();
        let env_ids = catalog
            .ids()
            .into_iter()
            .map(str::to_string)
            .collect::<Vec<_>>();

        for env_id in env_ids {
            let mut first = VectorLiveApp::new(
                &catalog,
                &env_id,
                3,
                17,
                std::collections::BTreeMap::new(),
                DEFAULT_FALLBACK_FPS,
            )
            .unwrap();
            let mut second = VectorLiveApp::new(
                &catalog,
                &env_id,
                3,
                17,
                std::collections::BTreeMap::new(),
                DEFAULT_FALLBACK_FPS,
            )
            .unwrap();

            assert_eq!(first.mode(), RunnerMode::Vector);
            assert_eq!(first.env.num_envs(), 3);
            assert_eq!(first.env.auto_reset_mode(), VectorAutoResetMode::NextStep);
            assert_eq!(
                first.single_observation_shape,
                second.single_observation_shape
            );
            for (index, (first_worker, second_worker)) in
                first.workers.iter().zip(&second.workers).enumerate()
            {
                assert_eq!(first_worker.index, index);
                assert_eq!(first_worker.status(), TileStatus::default());
                assert!(matches!(first_worker.visual, TileVisual::Scene(_)));
                assert_eq!(
                    first_worker.observation.to_vec().unwrap(),
                    second_worker.observation.to_vec().unwrap()
                );
            }

            first.tick().unwrap();
            second.tick().unwrap();
            for (first_worker, second_worker) in first.workers.iter().zip(&second.workers) {
                assert_eq!(first_worker.status(), second_worker.status());
                assert_eq!(
                    first_worker.observation.to_vec().unwrap(),
                    second_worker.observation.to_vec().unwrap()
                );
            }

            first.close_vector().unwrap();
            assert!(first.closed);
            first.close_vector().unwrap();
            second.close_vector().unwrap();
        }
    }

    #[test]
    fn vector_live_next_step_reset_is_placeholder_not_transition() {
        let catalog = gymnasium::envs::NativeEnvCatalog::new().unwrap();
        let mut app = VectorLiveApp::new(
            &catalog,
            "rs/classic_control/cart_pole",
            4,
            23,
            std::collections::BTreeMap::new(),
            DEFAULT_FALLBACK_FPS,
        )
        .unwrap();

        let terminal_worker = loop {
            app.tick().unwrap();
            if let Some(index) = app
                .workers
                .iter()
                .position(|worker| worker.progress.pending_reset())
            {
                break index;
            }
            assert!(
                app.workers
                    .iter()
                    .all(|worker| worker.status().step < 1_000),
                "seeded CartPole vector did not terminate or truncate"
            );
        };
        let terminal = app.workers[terminal_worker].status();
        assert!(terminal.terminated || terminal.truncated);
        assert_ne!(terminal.terminated, terminal.truncated);
        assert!(terminal.step > 0);
        assert!(app.workers[terminal_worker].progress.pending_reset());

        app.tick().unwrap();

        let reset = &app.workers[terminal_worker];
        assert_eq!(reset.status(), TileStatus::default());
        assert!(!reset.progress.pending_reset());
        assert!(matches!(reset.visual, TileVisual::Scene(_)));
        app.close_vector().unwrap();
    }

    #[test]
    fn vector_live_fixed_width_methods_never_mutate_workers() {
        let catalog = gymnasium::envs::NativeEnvCatalog::new().unwrap();
        let mut app = VectorLiveApp::new(
            &catalog,
            "rs/classic_control/mountain_car",
            3,
            5,
            std::collections::BTreeMap::new(),
            DEFAULT_FALLBACK_FPS,
        )
        .unwrap();
        let initial_observations = app
            .workers
            .iter()
            .map(|worker| worker.observation.to_vec().unwrap())
            .collect::<Vec<_>>();

        let add_error = TerminalApp::add_tile(&mut app).unwrap_err();
        let remove_error = TerminalApp::remove_tile(&mut app).unwrap_err();

        assert!(add_error.to_string().contains("vector width fixed at 3"));
        assert!(remove_error.to_string().contains("vector width fixed at 3"));
        assert_eq!(app.tile_count(), 3);
        assert_eq!(
            app.workers
                .iter()
                .map(|worker| worker.observation.to_vec().unwrap())
                .collect::<Vec<_>>(),
            initial_observations
        );
        app.close_vector().unwrap();
    }

    #[test]
    fn vector_live_renders_worker_status_grid() {
        let catalog = gymnasium::envs::NativeEnvCatalog::new().unwrap();
        let mut app = VectorLiveApp::new(
            &catalog,
            "rs/classic_control/acrobot",
            2,
            31,
            std::collections::BTreeMap::new(),
            DEFAULT_FALLBACK_FPS,
        )
        .unwrap();
        app.tick().unwrap();
        let state = RunnerState::new(2, 0);
        let area = Rect::new(0, 0, 140, 16);
        let mut buffer = Buffer::empty(area);

        TerminalApp::render(&app, &state, area, &mut buffer);
        let output = gymnasium_tui::buffer_to_string(&buffer);

        assert!(output.contains("rs/classic_control/acrobot #0"));
        assert!(output.contains("rs/classic_control/acrobot #1"));
        assert!(output.contains("step=1"));
        assert!(output.contains("term=false trunc=false"));
        app.close_vector().unwrap();
    }

    #[test]
    fn vector_tensor_split_and_batch_errors_propagate() {
        let batched = <gymnasium::envs::Observation as TensorLike<f32>>::from_shape_vec(
            &[2, 2],
            vec![0.0, 1.0, 2.0, 3.0],
        )
        .unwrap();
        let split_error =
            gymnasium::split_batched_tensor::<f32, gymnasium::envs::Observation>(&batched, 3, &[2])
                .unwrap_err();
        assert!(split_error.to_string().contains("wrong shape"));

        let actions = Vec::<gymnasium::envs::DiscreteAction>::new();
        let batch_error =
            gymnasium::batch_tensors::<usize, gymnasium::envs::DiscreteAction>(actions.iter())
                .unwrap_err();
        assert!(batch_error.to_string().contains("empty tensor collection"));
    }

    #[test]
    fn vector_same_step_semantics_are_rejected_without_state_mutation() {
        use rand::SeedableRng;

        let observation =
            <gymnasium::envs::Observation as TensorLike<f32>>::from_shape_vec(&[1], vec![0.0])
                .unwrap();
        let semantic = vector_worker_step(&observation, true, false, true, true);
        let mut progress = EpisodeProgress::new();
        progress.on_transition(5.0, false, false);
        progress.on_transition(4.0, true, false);
        let mut worker = VectorWorker {
            index: 2,
            title: "worker".to_string(),
            observation: observation.clone(),
            rng: StdRng::seed_from_u64(0),
            progress,
            visual: TileVisual::Text("terminal".to_string()),
        };
        let before = worker.status();

        let error = apply_vector_worker_update(
            &mut worker,
            observation,
            TileVisual::Text("reset".to_string()),
            semantic,
            0.0,
        )
        .unwrap_err();

        assert!(error.to_string().contains("same-step autoreset"));
        assert_eq!(worker.status(), before);
        assert!(worker.progress.pending_reset());
        assert_eq!(worker.visual, TileVisual::Text("terminal".to_string()));
    }

    #[test]
    fn vector_transition_preserves_terminated_and_truncated_independently() {
        use rand::SeedableRng;

        let initial =
            <gymnasium::envs::Observation as TensorLike<f32>>::from_shape_vec(&[1], vec![0.0])
                .unwrap();
        let transition =
            <gymnasium::envs::Observation as TensorLike<f32>>::from_shape_vec(&[1], vec![1.0])
                .unwrap();
        let semantic = vector_worker_step(&transition, false, true, false, true);
        let mut worker = VectorWorker {
            index: 0,
            title: "worker".to_string(),
            observation: initial,
            rng: StdRng::seed_from_u64(0),
            progress: EpisodeProgress::new(),
            visual: TileVisual::Text(String::new()),
        };

        apply_vector_worker_update(
            &mut worker,
            transition,
            TileVisual::Text("truncated".to_string()),
            semantic,
            1.5,
        )
        .unwrap();

        assert_eq!(worker.status(), TileStatus::new(1.5, 1, 1.5, false, true));
        assert!(worker.progress.pending_reset());
    }

    fn vector_worker_step(
        observation: &gymnasium::envs::Observation,
        terminated: bool,
        truncated: bool,
        auto_reset: bool,
        has_final_observation: bool,
    ) -> VectorWorkerStep {
        gymnasium::VectorStepReturn::<gymnasium::envs::AnyNativeVectorEnv> {
            observations: observation.clone(),
            rewards: vec![0.0],
            terminations: vec![terminated],
            truncations: vec![truncated],
            infos: gymnasium::VectorInfo::new(1),
            auto_reset_mask: vec![auto_reset],
            final_observation_mask: vec![has_final_observation],
            final_observations: has_final_observation.then(|| observation.clone()),
            final_infos: gymnasium::VectorInfo::new(1),
        }
        .worker_step(0)
        .unwrap()
    }

    #[test]
    fn vector_seed_overflow_fails_before_construction() {
        let catalog = gymnasium::envs::NativeEnvCatalog::new().unwrap();
        let error = VectorLiveApp::new(
            &catalog,
            "rs/classic_control/cart_pole",
            2,
            u64::MAX,
            std::collections::BTreeMap::new(),
            DEFAULT_FALLBACK_FPS,
        )
        .err()
        .expect("second worker seed must overflow");

        assert!(error.to_string().contains("overflows u64 at tile 1"));
    }

    #[test]
    fn vector_constructor_cleanup_is_attempted_exactly_once_and_preserved() {
        let mut attempts = 0;

        let error = cleanup::run_with_cleanup(
            (),
            |()| Err::<(), _>(CliError::unsupported("vector construction failed")),
            |()| {
                attempts += 1;
                Err(gymnasium::GymnasiumError::ValueError(
                    "injected close failure".to_string(),
                ))
            },
        )
        .unwrap_err();

        assert_eq!(attempts, 1);
        let message = error.to_string();
        assert!(message.contains("vector construction failed"));
        assert!(message.contains("injected close failure"));
    }
}
