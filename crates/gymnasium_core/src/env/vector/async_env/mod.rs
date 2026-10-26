//! Native persistent workers, with caller-owned admission and shared autoreset publication.

use std::time::{Duration, Instant};

use super::autoreset::WorkerState;
use super::{
    VectorAutoResetMode, VectorEnv, VectorResetOptions, VectorResetReturn, VectorStepReturn,
};
use crate::env::Env;
use crate::{GymnasiumError, Info, MutationDisposition, Result, VectorOperation};

mod async_vector_env;
mod coordinator;
mod lifecycle;
mod params;
mod worker;

pub use async_vector_env::AsyncVectorEnv;
use async_vector_env::Pending;
