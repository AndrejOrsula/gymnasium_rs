//! Persistent provider ownership and typed calls; no vector lifecycle policy lives here.

use std::fmt;
use std::sync::mpsc::RecvTimeoutError;
use std::sync::{Arc, Mutex, mpsc};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use crate::env::{Env, RenderOutput, ResetOptions, ResetReturn, StepReturn};
use crate::utils::error;
use crate::{EnvironmentOperation, GymnasiumError, Info, RenderFrame, Result, Scene};

enum RenderReply {
    Frame(RenderFrame),
    Scene(Scene),
}

type Task<E> = Box<dyn FnOnce(&mut E) + Send>;

pub(super) struct Worker<E: Env<InfoType = Info> + 'static> {
    commands: Option<mpsc::Sender<Task<E>>>,
    closed: mpsc::Receiver<Result<()>>,
    handle: Option<JoinHandle<()>>,
    action_space: E::ActionSpace,
    observation_space: E::ObservationSpace,
    fps: Option<u32>,
    pub(super) step_reply: Option<mpsc::Receiver<Result<StepReturn<Self>>>>,
    pub(super) reset_reply: Option<mpsc::Receiver<Result<ResetReturn<Self>>>>,
    pub(super) step: Option<Result<StepReturn<Self>>>,
    pub(super) reset: Option<Result<ResetReturn<Self>>>,
    pub(super) close_result: Option<Result<()>>,
}

impl<E: Env<InfoType = Info> + 'static> fmt::Debug for Worker<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Worker")
            .field("running", &self.handle.is_some())
            .finish_non_exhaustive()
    }
}

pub(super) fn disconnected() -> GymnasiumError {
    GymnasiumError::EnvLifecycleError("asynchronous worker disconnected".to_string())
}

pub(super) fn receive<T>(rx: &mpsc::Receiver<T>, deadline: Option<Instant>) -> Result<T> {
    match deadline {
        None => rx.recv().map_err(|_| disconnected()),
        Some(deadline) => rx
            .recv_timeout(deadline.saturating_duration_since(Instant::now()))
            .map_err(|error| match error {
                RecvTimeoutError::Timeout => GymnasiumError::AsyncTimeout("wait"),
                RecvTimeoutError::Disconnected => disconnected(),
            }),
    }
}

impl<E: Env<InfoType = Info> + 'static> Worker<E> {
    pub(super) fn start(env: E) -> Result<Self>
    where
        E: Send + 'static,
    {
        let action_space = env.action_space().clone();
        let observation_space = env.observation_space().clone();
        let fps = env.render_fps();
        let (commands, jobs) = mpsc::channel::<Task<E>>();
        let (closed_tx, closed) = mpsc::channel();
        // A failed spawn drops its closure. Keep the acquired provider outside that closure
        // until a thread actually starts, so the failure path can close it and report cleanup.
        let acquired = Arc::new(Mutex::new(Some(env)));
        let thread_acquired = Arc::clone(&acquired);
        let handle = match thread::Builder::new()
            .name("gymnasium-vector".to_string())
            .spawn(move || {
                let mut env = thread_acquired
                    .lock()
                    .expect("worker acquisition mutex is unpoisoned")
                    .take()
                    .expect("worker owns exactly one acquired provider");
                while let Ok(job) = jobs.recv() {
                    job(&mut env);
                }
                let result =
                    error::catch_provider_call(EnvironmentOperation::Close, || env.close());
                drop(env);
                let _ = closed_tx.send(result);
            }) {
            Ok(handle) => handle,
            Err(error) => {
                let mut env = acquired
                    .lock()
                    .expect("unstarted worker mutex is unpoisoned")
                    .take()
                    .expect("failed spawn retains provider");
                let primary = GymnasiumError::IoError(error);
                return Err(
                    match error::catch_provider_call(EnvironmentOperation::Close, || env.close()) {
                        Ok(()) => primary,
                        Err(cleanup) => GymnasiumError::PrimaryAndCleanupError {
                            primary: Box::new(primary),
                            cleanup: Box::new(cleanup),
                        },
                    },
                );
            }
        };
        Ok(Self {
            commands: Some(commands),
            closed,
            handle: Some(handle),
            action_space,
            observation_space,
            fps,
            step_reply: None,
            reset_reply: None,
            step: None,
            reset: None,
            close_result: None,
        })
    }

    pub(super) fn submit<T: Send + 'static>(
        &self,
        operation: EnvironmentOperation,
        call: impl FnOnce(&mut E) -> Result<T> + Send + 'static,
    ) -> Result<mpsc::Receiver<Result<T>>> {
        let (tx, rx) = mpsc::channel();
        self.commands
            .as_ref()
            .ok_or_else(disconnected)?
            .send(Box::new(move |env| {
                let result = error::catch_provider_call(operation, || call(env));
                let _ = tx.send(result);
            }))
            .map_err(|_| disconnected())?;
        Ok(rx)
    }

    pub(super) fn shutdown(&mut self) {
        self.commands.take();
    }

    pub(super) fn join(&mut self, deadline: Option<Instant>) -> Result<()> {
        if self.close_result.is_none() {
            self.close_result = Some(receive(&self.closed, deadline)?);
        }
        if let (Some(handle), Some(deadline)) = (&self.handle, deadline) {
            // The close reply follows provider destruction, but the thread may still need
            // scheduling to exit. Never turn a bounded close into an unbounded join.
            while !handle.is_finished() {
                if Instant::now() >= deadline {
                    return Err(GymnasiumError::AsyncTimeout("close"));
                }
                thread::yield_now();
            }
        }
        if let Some(handle) = self.handle.take() {
            handle.join().map_err(|_| disconnected())?;
        }
        Ok(())
    }
}

impl<E: Env<InfoType = Info> + 'static> Drop for Worker<E> {
    fn drop(&mut self) {
        self.shutdown();
        // Joining is intentional, including while a provider is still executing a call.
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

impl<E: Env<InfoType = Info> + 'static> Env for Worker<E> {
    type DType = E::DType;
    type TensorLike = E::TensorLike;
    type ActionDType = E::ActionDType;
    type ActionTensorLike = E::ActionTensorLike;
    type Config = E::Config;
    type ActionSpace = E::ActionSpace;
    type ObservationSpace = E::ObservationSpace;
    type RewardType = E::RewardType;
    type InfoType = Info;

    fn new(_: Self::Config) -> Result<Self> {
        Err(GymnasiumError::InvalidConfigError(
            "worker needs an acquired provider".to_string(),
        ))
    }
    fn action_space(&self) -> &Self::ActionSpace {
        &self.action_space
    }
    fn observation_space(&self) -> &Self::ObservationSpace {
        &self.observation_space
    }
    fn step(&mut self, _: Self::ActionTensorLike) -> Result<StepReturn<Self>> {
        self.step.take().ok_or_else(disconnected)?
    }
    fn reset(&mut self) -> Result<ResetReturn<Self>> {
        self.reset.take().ok_or_else(disconnected)?
    }
    fn reset_with(&mut self, _: ResetOptions) -> Result<ResetReturn<Self>> {
        self.reset()
    }
    fn preflight_reset_with(&self, options: &ResetOptions) -> Result<()> {
        let options = options.clone();
        receive(
            &self.submit(EnvironmentOperation::Reset, move |env| {
                env.preflight_reset_with(&options)
            })?,
            None,
        )?
    }
    fn render(&mut self) -> Result<RenderOutput> {
        let reply = receive(
            &self.submit(EnvironmentOperation::Render, |env| {
                Ok(match env.render()? {
                    RenderOutput::None => RenderReply::Frame(RenderFrame::None),
                    RenderOutput::Text(text) => RenderReply::Frame(RenderFrame::Text(text)),
                    RenderOutput::RgbArray {
                        data,
                        width,
                        height,
                    } => RenderReply::Frame(RenderFrame::RgbArray {
                        data,
                        width,
                        height,
                    }),
                    RenderOutput::Scene(scene) => RenderReply::Scene(scene),
                    RenderOutput::Opaque(_) => {
                        return Err(GymnasiumError::TypeError(
                            "opaque render output cannot cross an asynchronous worker boundary"
                                .to_string(),
                        ));
                    }
                })
            })?,
            None,
        )??;
        Ok(match reply {
            RenderReply::Frame(frame) => frame.into(),
            RenderReply::Scene(scene) => RenderOutput::Scene(scene),
        })
    }
    fn render_fps(&self) -> Option<u32> {
        self.fps
    }
    fn close(&mut self) -> Result<()> {
        self.shutdown();
        self.join(None)?;
        self.close_result.take().unwrap_or(Ok(()))
    }
}
