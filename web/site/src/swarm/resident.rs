//! The resident path: construction, the asynchronous step and read, and the host copy's upkeep.
//! Browser builds only.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;

use gymnasium::envs::NativeEnvCatalog;
use gymnasium::{GymnasiumError, GymnasiumResult, InfoValue, ParamSchema};

use super::Policy;
use super::action::{self, ActionDomain};
use super::lanes;
use super::stats::{self, Signals};
use super::swarm::{Simulator, Swarm};
use crate::device::{self, Adapter, Connection, Readback, ResidentBatch};

/// A resident batch and the host copy the page reads between steps. Browser builds only.
pub(super) struct Resident {
    /// Owns the batch while ready, marks asynchronous work while it is taken, and remembers
    /// ambiguous device failures until this swarm is rebuilt.
    batch: ResidentBatchState,
    pub(super) connection: Rc<Connection>,
    pub(super) adapter: Adapter,
    /// Values in one lane's state row.
    pub(super) width: usize,
    /// Every lane's state row as last read, lane-major.
    pub(super) observations: Vec<f32>,
    /// Each lane's parameter values in schema order; the device holds the same values as f32.
    pub(super) params: Vec<Vec<f64>>,
    /// A device reset moved the state since `observations` was read; read it before choosing.
    stale: bool,
    /// Lanes whose episode ended on the last step. The resident environments reset them on the
    /// next step and ignore their action there.
    pub(super) ended: Vec<bool>,
    pub(super) render_fps: Option<u32>,
    /// The implementation's descriptor ID, which keys its scene.
    pub(super) scene_id: String,
}

enum ResidentBatchState {
    Ready(Box<ResidentBatch>),
    Busy,
    Failed(String),
}

struct ResidentActionsLease {
    swarm: Rc<RefCell<Swarm>>,
    buffer: Vec<f32>,
}

impl Drop for ResidentActionsLease {
    fn drop(&mut self) {
        if let Ok(mut swarm) = self.swarm.try_borrow_mut() {
            swarm.resident_actions = std::mem::take(&mut self.buffer);
        }
    }
}

fn busy() -> GymnasiumError {
    GymnasiumError::EnvLifecycleError(
        "the CubeCL simulator is busy with a step; try again once it lands".to_owned(),
    )
}

fn failed(cause: &str) -> GymnasiumError {
    GymnasiumError::EnvLifecycleError(format!(
        "resident device operation failed: {cause}; rebuild the swarm before retrying"
    ))
}

/// The refusal of a synchronous step on a resident swarm.
pub(super) fn asynchronous() -> GymnasiumError {
    GymnasiumError::ValueError("a resident swarm steps asynchronously".to_owned())
}

impl Resident {
    pub(super) fn check_failure(&self) -> GymnasiumResult<()> {
        if let ResidentBatchState::Failed(cause) = &self.batch {
            return Err(failed(cause));
        }
        if let Some(failure) = self.connection.failure() {
            return Err(failed(&failure));
        }
        Ok(())
    }

    fn batch(&mut self) -> GymnasiumResult<&mut ResidentBatch> {
        self.check_failure()?;
        match &mut self.batch {
            ResidentBatchState::Ready(batch) => Ok(batch),
            ResidentBatchState::Busy => Err(busy()),
            ResidentBatchState::Failed(_) => unreachable!("failure was checked above"),
        }
    }

    fn take_batch(&mut self) -> GymnasiumResult<Box<ResidentBatch>> {
        self.check_failure()?;
        if matches!(&self.batch, ResidentBatchState::Busy) {
            return Err(busy());
        }
        match std::mem::replace(&mut self.batch, ResidentBatchState::Busy) {
            ResidentBatchState::Ready(batch) => Ok(batch),
            ResidentBatchState::Busy | ResidentBatchState::Failed(_) => {
                unreachable!("batch state was checked before taking")
            }
        }
    }

    fn fail_batch(&mut self, batch: Box<ResidentBatch>, error: &GymnasiumError) {
        drop(batch);
        self.batch = ResidentBatchState::Failed(error.to_string());
    }

    /// Reset every lane on the device; the host copy is read again before the next choice.
    pub(super) fn reset(&mut self) -> GymnasiumResult<()> {
        if let Err(error) = self.batch()?.reset() {
            self.batch = ResidentBatchState::Failed(error.to_string());
            return Err(error);
        }
        self.stale = true;
        self.ended.fill(false);
        Ok(())
    }

    /// Merge `maps[i]` into lane `i`'s values and install them all with one upload, or none.
    pub(super) fn write_lanes(
        &mut self,
        schema: ParamSchema,
        maps: &[BTreeMap<String, InfoValue>],
    ) -> GymnasiumResult<()> {
        let mut updates = Vec::with_capacity(maps.len());
        for (lane, map) in maps.iter().enumerate() {
            let mut values = self.params[lane].clone();
            schema.apply_map(&mut values, map, true)?;
            updates.push((lane, values));
        }
        if let Err(error) = self.batch()?.set_lanes_params(&updates) {
            self.batch = ResidentBatchState::Failed(error.to_string());
            return Err(error);
        }
        for (lane, values) in updates {
            self.params[lane] = values;
        }
        Ok(())
    }
}

impl Swarm {
    /// Build `lanes` resident lanes of `env` on `adapter`'s WebGPU device, seeded with `seed`
    /// (the device keys each lane's draws on seed, lane and episode), and read their starts.
    /// Random actions still come from lane `i`'s host stream, seeded `seed + i`.
    ///
    /// # Errors
    ///
    /// Fails like [`Swarm::new`] for an unknown `env`, an inadmissible `lanes`, or an error
    /// from the catalog, the heuristic or the editable policy. Returns
    /// [`GymnasiumError::EnvLifecycleError`] if `adapter` cannot be connected or the device
    /// reports a failure after the first read, and [`GymnasiumError::ValueError`] for a
    /// discrete row whose actions do not start at 0. Propagates errors from building the
    /// resident batch on the device and reading the lanes' starts.
    pub async fn new_resident(
        env: &str,
        lanes: usize,
        seed: u64,
        adapter: Adapter,
    ) -> GymnasiumResult<Self> {
        let (short_name, id) = lanes::admit(env, lanes)?;
        let catalog = NativeEnvCatalog::new()?;
        let descriptor = catalog.descriptor(id)?;
        let connection = device::connect(adapter)
            .await
            .map_err(GymnasiumError::EnvLifecycleError)?;
        let batch = ResidentBatch::new(short_name, lanes, seed, &connection.device)?;
        let observations = batch.observe().await?;
        if let Some(failure) = connection.failure() {
            return Err(GymnasiumError::EnvLifecycleError(failure));
        }
        let schema = descriptor.params_schema();
        let resident = Resident {
            width: batch.row_width(),
            batch: ResidentBatchState::Ready(Box::new(batch)),
            connection,
            adapter,
            observations,
            params: vec![schema.default_values(); lanes],
            stale: false,
            ended: vec![false; lanes],
            render_fps: descriptor.capabilities().render_fps(),
            scene_id: descriptor.id().to_owned(),
        };
        let swarm = Self::assemble(
            short_name,
            id,
            &descriptor,
            Simulator::Resident(Box::new(resident)),
            lanes,
            seed,
        )?;
        if let ActionDomain::Discrete { start, .. } = swarm.domain
            && start != 0
        {
            return Err(GymnasiumError::ValueError(format!(
                "{} numbers its actions from {start}; resident actions start at 0",
                swarm.env_id
            )));
        }
        Ok(swarm)
    }

    pub(super) fn ensure_host_policy_mutable(&self) -> GymnasiumResult<()> {
        if let Simulator::Resident(resident) = &self.sim {
            resident.check_failure()?;
            match &resident.batch {
                ResidentBatchState::Ready(_) => {}
                ResidentBatchState::Busy => return Err(asynchronous()),
                ResidentBatchState::Failed(_) => unreachable!("failure was checked above"),
            }
        }
        Ok(())
    }

    fn resident(&mut self) -> GymnasiumResult<&mut Resident> {
        match &mut self.sim {
            Simulator::Resident(resident) => Ok(resident),
            Simulator::Host(_) | Simulator::Scalar(_) => Err(GymnasiumError::ValueError(
                "the host batch steps synchronously".to_owned(),
            )),
        }
    }

    /// Take the device batch for an asynchronous operation, after any device failure.
    fn take_batch(&mut self) -> GymnasiumResult<Box<ResidentBatch>> {
        let resident = self.resident()?;
        resident.take_batch()
    }

    /// Choose every lane's action, admissible for the strict resident admission: a manual
    /// action is checked like the host batch's, and a box action is clipped into the bounds
    /// as the host batch clips it.
    fn resident_actions(&mut self, policy: &Policy) -> GymnasiumResult<()> {
        if let Policy::Manual(action) = policy {
            self.domain.check_manual(self.env_id, action)?;
        }
        self.check_pretrained(policy)?;
        self.fill_actions(policy)?;
        action::fill_resident_actions(&self.domain, &self.actions, &mut self.resident_actions)
    }

    fn finish_step(
        &mut self,
        batch: Box<ResidentBatch>,
        actions: &[f32],
        readback: GymnasiumResult<Readback>,
    ) -> GymnasiumResult<()> {
        let width = self.domain.width();
        let Self {
            sim, lanes, tally, ..
        } = self;
        let Simulator::Resident(resident) = sim else {
            unreachable!("only resident swarms take a device batch");
        };
        let readback = match readback {
            Ok(readback) => readback,
            Err(error) => {
                resident.fail_batch(batch, &error);
                return Err(error);
            }
        };
        resident.batch = ResidentBatchState::Ready(batch);
        stats::record(
            lanes,
            tally,
            actions,
            width,
            &Signals {
                rewards: &readback.rewards,
                terminated: &readback.terminated,
                truncated: &readback.truncated,
                success: &[],
                reset: Some(&readback.reset),
            },
        );
        let end_states = readback.terminated.iter().zip(&readback.truncated);
        for (ended, (terminated, truncated)) in resident.ended.iter_mut().zip(end_states) {
            *ended = *terminated || *truncated;
        }
        resident.observations = readback.observations;
        Ok(())
    }

    fn finish_read(
        &mut self,
        batch: Box<ResidentBatch>,
        observations: GymnasiumResult<Vec<f32>>,
    ) -> GymnasiumResult<()> {
        let resident = self.resident()?;
        resident.batch = ResidentBatchState::Ready(batch);
        resident.observations = observations?;
        resident.stale = false;
        Ok(())
    }
}

/// Read a resident swarm's state again if a reset moved it.
pub(crate) async fn refresh(swarm: &Rc<RefCell<Swarm>>) -> GymnasiumResult<()> {
    let batch = {
        let mut guard = swarm.borrow_mut();
        let resident = guard.resident()?;
        resident.check_failure()?;
        if !resident.stale {
            return Ok(());
        }
        guard.take_batch()?
    };
    let observations = batch.observe().await;
    swarm.borrow_mut().finish_read(batch, observations)
}

/// Step a resident swarm once with actions from `policy`. No borrow of the swarm is held
/// across an await, so the page can read the host copy while the device works; anything
/// that needs the device meanwhile is refused as busy.
pub(crate) async fn step_resident(
    swarm: &Rc<RefCell<Swarm>>,
    policy: &Policy,
) -> GymnasiumResult<()> {
    refresh(swarm).await?;
    let (mut batch, actions) = {
        let mut guard = swarm.borrow_mut();
        // A busy or failed device is refused before the choice, which advances the lanes'
        // random streams and controller memory.
        guard.resident()?.batch()?;
        guard.resident_actions(policy)?;
        let batch = guard.take_batch()?;
        let actions = ResidentActionsLease {
            swarm: Rc::clone(swarm),
            buffer: std::mem::take(&mut guard.resident_actions),
        };
        (batch, actions)
    };
    let readback = batch.step(&actions.buffer).await;
    let result = {
        swarm
            .borrow_mut()
            .finish_step(batch, &actions.buffer, readback)
    };
    drop(actions);
    result
}
