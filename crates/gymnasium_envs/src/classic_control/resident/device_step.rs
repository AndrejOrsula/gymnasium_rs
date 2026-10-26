use cubecl::server::Handle;
use gymnasium_core::{
    CubeClBackend, CubeClBuffer, DeviceDType, GymnasiumError, GymnasiumResult, VectorAutoResetMode,
    VectorInfo,
};

runtime_generic! {
/// The per-transition device signals from a resident env's [`super::ResidentPixelEnv::step_device`]:
/// observation plus reward, terminated, truncated, and episode-start (`first`) signals. Buffers
/// remain on-device; host `infos` and `final_infos` use the ordinary empty [`VectorInfo`] contract
/// because the current resident environments emit no info values.
///
/// Consumers read every signal through the typed `*_buffer()` accessors, which attach the shape,
/// dtype and device selector the raw CubeCL handles do not carry. The handles themselves are
/// `pub(super)` producer state: the resident environments in this module tree assemble and read
/// them directly, nothing outside does.
///
/// The buffers, like every resident output lease, live on the CubeCL stream of the thread that
/// built the environment, and CubeCL does not keep a queued launch's inputs reserved. Work that
/// reads one from another thread must be submitted before the lease is dropped: a read or flush on
/// that thread does it, and so does a step whose action that thread allocated.
#[derive(Debug, Clone)]
pub struct DeviceStep {
    /// `[N]` reward (env-defined; e.g. 1.0 on a live step, 0.0 on a reset step).
    pub(in crate::classic_control) reward: Handle,
    /// `[N]` termination flags (u32 0/1).
    pub(in crate::classic_control) terminated: Handle,
    /// `[N]` time-limit truncation flags (u32 0/1).
    pub(in crate::classic_control) truncated: Handle,
    /// `[N]` episode-start flags (u32 0/1, set on a reset step).
    pub(in crate::classic_control) first: Handle,
    observation: Option<(Handle, Vec<usize>, DeviceDType)>,
    infos: VectorInfo,
    final_infos: VectorInfo,
    num_envs: usize,
    device: R::Device,
}
}

impl<R: CubeClBackend> DeviceStep<R> {
    /// Assemble one transition's signal set from the buffers a [`super::simulation::ResidentCore`] step
    /// just committed. Private to the resident tree: only the shared simulation owner mints
    /// transitions.
    pub(in crate::classic_control) fn from_signals(
        reward: Handle,
        terminated: Handle,
        truncated: Handle,
        first: Handle,
        num_envs: usize,
        device: R::Device,
    ) -> Self {
        Self {
            reward,
            terminated,
            truncated,
            first,
            observation: None,
            infos: VectorInfo::new(num_envs),
            final_infos: VectorInfo::new(num_envs),
            num_envs,
            device,
        }
    }

    /// Mint one typed lease over a retained signal handle.
    ///
    /// Deliberate `&self` CLONE semantics (the "action-signal extra refcount" retained from
    /// the raw-handle deletion): the transition keeps its copy so every accessor is
    /// repeatable, at the cost of one extra handle reference per minted lease while this
    /// `DeviceStep` is alive (the allocation reads as shared — `can_mut()` false — so the
    /// provider pool cannot recycle it and copy-on-write consumers copy). The extra
    /// reference is bounded by this transition's lifetime and values are unaffected;
    /// `resident_signal_lease_shares_the_step_handle_until_the_step_drops` pins both
    /// halves. A consuming accessor would trade the repeatability contract for exclusivity
    /// and is deliberately not offered.
    fn signal_buffer(
        &self,
        handle: &Handle,
        dtype: DeviceDType,
    ) -> GymnasiumResult<CubeClBuffer<R>> {
        // SAFETY: every DeviceStep signal is allocated by ResidentCore's runtime client, whose
        // device is retained in this DeviceStep.
        unsafe {
            CubeClBuffer::<R>::try_from_handle(
                handle.clone(),
                vec![self.num_envs],
                dtype,
                self.device.clone(),
            )
        }
    }

    /// Typed `[N]` `f32` reward lease.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if the retained handle's byte extent does not match
    /// `[num_envs]` `f32` values. The resident step doors always allocate exactly that extent, so
    /// this does not occur for the transitions they return.
    pub fn reward_buffer(&self) -> GymnasiumResult<CubeClBuffer<R>> {
        self.signal_buffer(&self.reward, DeviceDType::F32)
    }

    /// Typed `[N]` `u32` termination lease.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if the retained handle's byte extent does not match
    /// `[num_envs]` `u32` values. The resident step doors always allocate exactly that extent, so
    /// this does not occur for the transitions they return.
    pub fn terminated_buffer(&self) -> GymnasiumResult<CubeClBuffer<R>> {
        self.signal_buffer(&self.terminated, DeviceDType::U32)
    }

    /// Typed `[N]` `u32` TimeLimit-truncation lease.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if the retained handle's byte extent does not match
    /// `[num_envs]` `u32` values. The resident step doors always allocate exactly that extent, so
    /// this does not occur for the transitions they return.
    pub fn truncated_buffer(&self) -> GymnasiumResult<CubeClBuffer<R>> {
        self.signal_buffer(&self.truncated, DeviceDType::U32)
    }

    /// Typed `[N]` `u32` episode-start lease.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if the retained handle's byte extent does not match
    /// `[num_envs]` `u32` values. The resident step doors always allocate exactly that extent, so
    /// this does not occur for the transitions they return.
    pub fn first_buffer(&self) -> GymnasiumResult<CubeClBuffer<R>> {
        self.signal_buffer(&self.first, DeviceDType::U32)
    }

    /// Typed observation produced by this transition.
    ///
    /// Pixel resident environments attach `[N, C, H, W]`; continuous resident environments attach
    /// `[N, OBS_DIM]`. Under the explicit NextStep autoreset contract this is also the final
    /// observation for lanes whose `terminated` or `truncated` signal is set. It remains valid
    /// after the environment advances because every producer attaches a fresh allocation.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::EnvLifecycleError`] if the transition carries no observation
    /// attachment, and [`GymnasiumError::ValueError`] if the attached handle's byte extent does not
    /// match its recorded shape and dtype. Every transition the bundled step doors return carries a
    /// correctly sized observation, so neither occurs for them.
    pub fn observation_buffer(&self) -> GymnasiumResult<CubeClBuffer<R>> {
        let (handle, shape, dtype) = self.observation.as_ref().ok_or_else(|| {
            GymnasiumError::EnvLifecycleError(
                "resident transition is missing its observation attachment".to_string(),
            )
        })?;
        // SAFETY: resident implementations attach only fresh handles allocated by the same
        // retained device client as this transition.
        unsafe {
            CubeClBuffer::<R>::try_from_handle(
                handle.clone(),
                shape.clone(),
                *dtype,
                self.device.clone(),
            )
        }
    }

    /// Final-observation lease for ended lanes.
    ///
    /// Resident environments use NextStep autoreset, so the ordinary transition observation is
    /// the final observation wherever `terminated` or `truncated` is set. Callers keep those
    /// device masks and select ended lanes without a host synchronization.
    ///
    /// # Errors
    ///
    /// Propagates the errors of [`Self::observation_buffer`].
    pub fn final_observation_buffer(&self) -> GymnasiumResult<CubeClBuffer<R>> {
        self.observation_buffer()
    }

    /// Ordinary per-worker infos. Empty for the current resident environments.
    #[must_use]
    pub const fn infos(&self) -> &VectorInfo {
        &self.infos
    }

    /// Final per-worker infos for ended lanes. Empty for the current resident environments.
    #[must_use]
    pub const fn final_infos(&self) -> &VectorInfo {
        &self.final_infos
    }

    /// Explicit autoreset behavior carried by every resident transition.
    #[must_use]
    pub const fn auto_reset_mode(&self) -> VectorAutoResetMode {
        VectorAutoResetMode::NextStep
    }

    /// Number of worker lanes represented by every transition buffer.
    #[must_use]
    pub const fn num_envs(&self) -> usize {
        self.num_envs
    }

    /// Device selector used to allocate every signal in this transition.
    #[must_use]
    pub const fn device(&self) -> &R::Device {
        &self.device
    }

    #[must_use]
    pub(in crate::classic_control) fn with_end_flags(
        self,
        terminated: Handle,
        truncated: Handle,
    ) -> Self {
        Self {
            terminated,
            truncated,
            ..self
        }
    }

    #[must_use]
    pub(in crate::classic_control) fn with_observation(
        mut self,
        observation: Handle,
        shape: Vec<usize>,
        dtype: DeviceDType,
    ) -> Self {
        self.observation = Some((observation, shape, dtype));
        self
    }
}
