//! The wasm-bindgen surface: flat values in and out of a [`Swarm`].

use std::cell::{Ref, RefCell, RefMut};
use std::rc::Rc;

use wasm_bindgen::prelude::*;

use gymnasium::GymnasiumError;
use gymnasium::envs::NativeEnvCatalog;

#[cfg(target_arch = "wasm32")]
use crate::device::Adapter;
use crate::{ENVIRONMENTS, Policy, Swarm, SweepAxis};
use crate::{controller, pretrained, software_adapter, wire};

fn js_error(error: &GymnasiumError) -> JsError {
    JsError::new(&error.to_string())
}

fn parse_seed64(seed: &str) -> Result<u64, &'static str> {
    let parsed = seed
        .parse::<u64>()
        .map_err(|_| "seed must be a canonical decimal u64")?;
    if parsed.to_string() != seed {
        return Err("seed must be a canonical decimal u64");
    }
    Ok(parsed)
}

/// Installs the panic hook used to report Rust panics in the browser console.
#[wasm_bindgen(start)]
pub fn start() {
    console_error_panic_hook::set_once();
}

/// Short names of the environments this build can construct, in page order.
#[wasm_bindgen(js_name = environmentIds)]
#[must_use]
pub fn environment_ids() -> Vec<String> {
    ENVIRONMENTS
        .iter()
        .map(|(short, _)| (*short).to_owned())
        .collect()
}

/// Public row IDs and complete default option combinations, in page order.
///
/// # Errors
/// Returns catalog construction or lookup errors.
#[wasm_bindgen(js_name = environmentCatalog)]
pub fn environment_catalog() -> Result<String, JsError> {
    let catalog = NativeEnvCatalog::new().map_err(|error| js_error(&error))?;
    let mut out = String::from("[");
    for (index, (short, id)) in ENVIRONMENTS.iter().enumerate() {
        let descriptor = catalog.descriptor(id).map_err(|error| js_error(&error))?;
        if index > 0 {
            out.push(',');
        }
        out.push_str("{\"name\":");
        wire::json_string(&mut out, short);
        out.push_str(",\"id\":");
        wire::json_string(&mut out, descriptor.id());
        out.push_str(",\"options\":");
        out.push_str(&wire::options_json(descriptor.options()));
        out.push('}');
    }
    out.push(']');
    Ok(out)
}

/// Maximum lane count accepted by [`WebSwarm::new`] for `env`.
///
/// # Errors
///
/// Returns a [`JsError`] carrying [`crate::max_lanes`]'s refusal when `env` is neither a short
/// name nor a canonical ID in [`ENVIRONMENTS`].
#[wasm_bindgen(js_name = maxLanes)]
pub fn max_lanes(env: &str) -> Result<u32, JsError> {
    crate::max_lanes(env)
        .map(|lanes| lanes as u32)
        .map_err(|error| js_error(&error))
}

/// The shipped policy metadata for `env`, as JSON, or `None` when no policy ships for it.
#[wasm_bindgen(js_name = pretrainedInfo)]
#[must_use]
pub fn pretrained_info(env: &str) -> Option<String> {
    pretrained::for_env(env).map(|policy| policy.info_json().to_owned())
}

/// Whether a WebGPU adapter is a software implementation: `label` joins its vendor,
/// architecture, device and description, `fallback` is the browser's fallback flag. The resident
/// simulator applies the same test before it creates a device.
#[wasm_bindgen(js_name = isSoftwareAdapter)]
#[must_use]
pub fn is_software_adapter(label: &str, fallback: bool) -> bool {
    software_adapter::is_software_adapter(label, fallback)
}

/// Whether `env` has a hand-written heuristic.
#[wasm_bindgen(js_name = hasHeuristic)]
#[must_use]
pub fn has_heuristic(env: &str) -> bool {
    controller::covers(env)
}

fn parse_policy(env: &str, policy: &str, action: &[f32]) -> Result<Policy, JsError> {
    match policy {
        "random" => Ok(Policy::Random),
        "heuristic" => Ok(Policy::Controller),
        "rl" if pretrained::for_env(env).is_some() => Ok(Policy::Pretrained),
        "rl" => Err(JsError::new(&format!(
            "no RL policy for environment {env:?}"
        ))),
        "editable" => Ok(Policy::Editable),
        "manual" => Ok(Policy::Manual(action.to_vec())),
        other => Err(JsError::new(&format!("unknown policy {other:?}"))),
    }
}

/// JavaScript handle for a [`Swarm`].
///
/// A resident swarm's steps are asynchronous, and the page keeps reading the swarm while one is
/// in flight, so the swarm is shared with the step's future. No borrow outlives a call or spans
/// an await.
#[wasm_bindgen(js_name = Swarm)]
#[derive(Debug)]
pub struct WebSwarm {
    inner: Rc<RefCell<Swarm>>,
    packed: Vec<f32>,
}

impl WebSwarm {
    fn wrap(inner: Swarm) -> Self {
        Self {
            inner: Rc::new(RefCell::new(inner)),
            packed: Vec::new(),
        }
    }

    fn swarm(&self) -> Ref<'_, Swarm> {
        self.inner.borrow()
    }

    fn swarm_mut(&self) -> RefMut<'_, Swarm> {
        self.inner.borrow_mut()
    }
}

#[wasm_bindgen(js_class = Swarm)]
impl WebSwarm {
    /// A swarm on the host batch: the native environments stepped by this WASM module.
    ///
    /// # Errors
    ///
    /// Returns a [`JsError`] carrying the message of any error from [`Swarm::try_new`], such as an
    /// unknown `env` or a `lanes` of zero or above [`crate::max_lanes`] for it.
    #[wasm_bindgen(constructor)]
    pub fn new(env: &str, lanes: u32, seed: u32) -> Result<Self, JsError> {
        let inner =
            Swarm::try_new(env, lanes as usize, u64::from(seed)).map_err(|e| js_error(&e))?;
        Ok(Self::wrap(inner))
    }

    /// Construct a host swarm from a canonical decimal `u64` seed without JavaScript number loss.
    ///
    /// # Errors
    ///
    /// Returns a [`JsError`] if `seed` is not the canonical decimal form of a `u64` (no sign,
    /// leading zeros, whitespace or value above `u64::MAX`), or carrying the message of any error
    /// from [`Swarm::try_new`].
    #[wasm_bindgen(js_name = withSeed64)]
    pub fn with_seed64(env: &str, lanes: u32, seed: &str) -> Result<Self, JsError> {
        let parsed = parse_seed64(seed).map_err(JsError::new)?;
        let inner = Swarm::try_new(env, lanes as usize, parsed).map_err(|e| js_error(&e))?;
        Ok(Self::wrap(inner))
    }

    /// A swarm on `simulator`: `"rust"` for the host batch, `"cubecl-gpu"` or `"cubecl-cpu"`
    /// for the resident (CubeCL) twins on the browser's high-performance or fallback (CPU)
    /// WebGPU adapter. Resolves once the lanes' first states are on the host.
    ///
    /// # Errors
    ///
    /// Returns a [`JsError`] if `simulator` is not one of those names (native builds accept only
    /// `"rust"`), or carrying the message of any error from [`Swarm::try_new`] for `"rust"` or from
    /// `Swarm::new_resident` for a resident simulator, which also fails when the adapter cannot
    /// be connected or the device fails while building or reading the lanes.
    // Native builds (the unit tests) have only the host simulator, which needs no await.
    // Older Clippy versions predate `unused_async_trait_impl`; later stable
    // Clippy reports this wasm-bindgen export under it.
    #[cfg_attr(
        not(target_arch = "wasm32"),
        allow(
            unknown_lints,
            clippy::unused_async,
            clippy::unused_async_trait_impl,
            reason = "the native build awaits nothing in this wasm-bindgen export"
        )
    )]
    pub async fn create(
        env: String,
        lanes: u32,
        seed: u32,
        simulator: String,
    ) -> Result<Self, JsError> {
        let (lanes, seed) = (lanes as usize, u64::from(seed));
        let inner = match simulator.as_str() {
            "rust" => Swarm::try_new(&env, lanes, seed),
            #[cfg(target_arch = "wasm32")]
            "cubecl-gpu" => Swarm::new_resident(&env, lanes, seed, Adapter::Gpu).await,
            #[cfg(target_arch = "wasm32")]
            "cubecl-cpu" => Swarm::new_resident(&env, lanes, seed, Adapter::Cpu).await,
            other => return Err(JsError::new(&format!("unknown simulator {other:?}"))),
        }
        .map_err(|e| js_error(&e))?;
        Ok(Self::wrap(inner))
    }

    /// `"rust"`, `"cubecl-gpu"` or `"cubecl-cpu"`.
    #[must_use]
    pub fn simulator(&self) -> String {
        self.swarm().simulator().to_owned()
    }

    /// A resident swarm's WebGPU adapter description; empty for the host batch or when the
    /// browser withholds it.
    #[wasm_bindgen(js_name = adapterLabel)]
    #[must_use]
    pub fn adapter_label(&self) -> String {
        self.swarm().adapter_label().to_owned()
    }

    /// Step every lane `repeat` times on the host batch. `policy` is `"random"`, `"heuristic"`
    /// (the hand-written controller), `"rl"` (the shipped Oniro policy), `"editable"` (the
    /// visitor-editable neural policy) or `"manual"`; a manual step applies `action` to every
    /// lane. A resident swarm refuses; it steps through
    /// `stepAsync`.
    ///
    /// # Errors
    ///
    /// Returns a [`JsError`] if `policy` is not one of those names or is `"rl"` for an
    /// environment without a shipped policy, or carrying the message of the first error from
    /// [`Swarm::step`]; steps taken before that error stay taken.
    pub fn step(&mut self, policy: &str, action: &[f32], repeat: u32) -> Result<(), JsError> {
        let mut swarm = self.swarm_mut();
        let policy = parse_policy(swarm.short_name(), policy, action)?;
        for _ in 0..repeat {
            swarm.step(&policy).map_err(|e| js_error(&e))?;
        }
        Ok(())
    }

    /// [`WebSwarm::step`] for any simulator, resolving once the steps have landed. While a
    /// resident step is in flight the swarm still answers reads; device operations are refused
    /// as busy, so callers wait for the promise first.
    ///
    /// # Errors
    ///
    /// Returns a [`JsError`] at once if `policy` is not a [`WebSwarm::step`] policy name or is
    /// `"rl"` for an environment without a shipped policy. On the host batch the steps run before
    /// this returns, and the first error from [`Swarm::step`] is returned the same way; steps
    /// taken before it stay taken. On a resident swarm the returned promise rejects instead with
    /// the first step's error, such as a busy or failed device or a refused action.
    #[wasm_bindgen(js_name = stepAsync)]
    pub fn step_async(
        &self,
        policy: &str,
        action: &[f32],
        repeat: u32,
    ) -> Result<js_sys::Promise, JsError> {
        let short_name = self.swarm().short_name();
        let policy = parse_policy(short_name, policy, action)?;
        #[cfg(target_arch = "wasm32")]
        if self.swarm().simulator() != "rust" {
            use crate::swarm;

            let inner = self.inner.clone();
            return Ok(wasm_bindgen_futures::future_to_promise(async move {
                for _ in 0..repeat {
                    swarm::step_resident(&inner, &policy)
                        .await
                        .map_err(|e| JsValue::from(js_error(&e)))?;
                }
                Ok(JsValue::UNDEFINED)
            }));
        }
        let mut swarm = self.swarm_mut();
        for _ in 0..repeat {
            swarm.step(&policy).map_err(|e| js_error(&e))?;
        }
        Ok(js_sys::Promise::resolve(&JsValue::UNDEFINED))
    }

    /// Resolves once the host copy of a resident swarm is current after a reset or a parameter
    /// write that redrew its lanes; at once for the host batch.
    pub fn refresh(&self) -> js_sys::Promise {
        #[cfg(target_arch = "wasm32")]
        if self.swarm().simulator() != "rust" {
            use crate::swarm;

            let inner = self.inner.clone();
            return wasm_bindgen_futures::future_to_promise(async move {
                swarm::refresh(&inner)
                    .await
                    .map_err(|e| JsValue::from(js_error(&e)))?;
                Ok(JsValue::UNDEFINED)
            });
        }
        js_sys::Promise::resolve(&JsValue::UNDEFINED)
    }

    /// See [`Swarm::reset`].
    ///
    /// # Errors
    ///
    /// Returns a [`JsError`] carrying the message of any error from [`Swarm::reset`].
    pub fn reset(&mut self) -> Result<(), JsError> {
        self.swarm_mut().reset().map_err(|e| js_error(&e))
    }

    /// Clear completed-return statistics and exclude episodes already in progress until their
    /// next reset. Refuses while a resident device step is pending.
    ///
    /// # Errors
    ///
    /// Returns a [`JsError`] carrying the message of [`Swarm::clear_policy_returns`]'s refusal,
    /// which happens only for a resident swarm whose device step is pending or whose device has
    /// failed.
    #[wasm_bindgen(js_name = clearPolicyReturns)]
    pub fn clear_policy_returns(&mut self) -> Result<(), JsError> {
        self.swarm_mut()
            .clear_policy_returns()
            .map_err(|e| js_error(&e))
    }

    /// The first `max_lanes` lanes' current frames, each packed by `pack_scene`, preceded by the
    /// number of lanes packed.
    ///
    /// # Errors
    ///
    /// Returns a [`JsError`] carrying the message of the first error from [`Swarm::scene`] for
    /// one of those lanes, such as a frame the environment cannot draw.
    pub fn scenes(&mut self, max_lanes: u32) -> Result<js_sys::Float32Array, JsError> {
        self.pack_scenes(max_lanes)?;
        Ok(js_sys::Float32Array::from(self.packed.as_slice()))
    }

    /// [`WebSwarm::scenes`] written over the start of `out` when it is long enough, else into a
    /// new array, so a caller painting every frame can reuse its buffers. Returns the array
    /// written, which may run past the frames it holds.
    ///
    /// # Errors
    ///
    /// Returns a [`JsError`] under the same conditions as [`WebSwarm::scenes`]; `out` is then
    /// left unchanged.
    #[wasm_bindgen(js_name = scenesInto)]
    pub fn scenes_into(
        &mut self,
        max_lanes: u32,
        out: Option<js_sys::Float32Array>,
    ) -> Result<js_sys::Float32Array, JsError> {
        self.pack_scenes(max_lanes)?;
        let len = self.packed.len() as u32;
        match out {
            Some(out) if out.length() >= len => {
                out.subarray(0, len).copy_from(&self.packed);
                Ok(out)
            }
            _ => Ok(js_sys::Float32Array::from(self.packed.as_slice())),
        }
    }

    /// Aspect ratio (width / height) of lane 0's frame.
    ///
    /// # Errors
    ///
    /// Returns a [`JsError`] carrying the message of any error from [`Swarm::scene`] for lane 0.
    #[wasm_bindgen(js_name = aspectRatio)]
    pub fn aspect_ratio(&mut self) -> Result<f32, JsError> {
        Ok(self
            .swarm_mut()
            .scene(0)
            .map_err(|e| js_error(&e))?
            .aspect_ratio)
    }

    /// Return the lane's current observation, or an empty vector when `lane` is invalid.
    #[must_use]
    pub fn observation(&self, lane: u32) -> Vec<f32> {
        self.swarm()
            .observation(lane as usize)
            .map(<[f32]>::to_vec)
            .unwrap_or_default()
    }

    /// Return the lane's accumulated episode return, or `0.0` when `lane` is invalid.
    #[wasm_bindgen(js_name = episodeReturn)]
    #[must_use]
    pub fn episode_return(&self, lane: u32) -> f32 {
        self.swarm().episode_return(lane as usize).unwrap_or(0.0)
    }

    /// `lane`'s last step as `[reward, terminated, truncated, episode step, action...]`, flags as
    /// 0 or 1; empty before its first step since construction or the last reset.
    #[wasm_bindgen(js_name = lastTransition)]
    pub fn last_transition(&self, lane: u32) -> Vec<f64> {
        let swarm = self.swarm();
        let Some(last) = swarm.last_transition(lane as usize) else {
            return Vec::new();
        };
        let mut out = vec![
            f64::from(last.reward),
            f64::from(u8::from(last.terminated)),
            f64::from(u8::from(last.truncated)),
            last.episode_step as f64,
        ];
        out.extend(last.action.iter().copied().map(f64::from));
        out
    }

    /// Native task success reported on `lane`'s last step, or `None` when not reported.
    #[wasm_bindgen(js_name = lastSuccess)]
    #[must_use]
    pub fn last_success(&self, lane: u32) -> Option<bool> {
        self.swarm()
            .last_transition(lane as usize)
            .and_then(|transition| transition.success)
    }

    /// One byte per lane, for the first `max_lanes` lanes: 1 when [`Swarm::fresh`] holds.
    #[wasm_bindgen(js_name = freshLanes)]
    #[must_use]
    pub fn fresh_lanes(&self, max_lanes: u32) -> Vec<u8> {
        let lanes = self.swarm().lanes().min(max_lanes as usize);
        (0..lanes)
            .map(|lane| u8::from(self.swarm().fresh(lane).unwrap_or(true)))
            .collect()
    }

    /// Completed episode returns retained by the swarm's policy statistics.
    #[wasm_bindgen(js_name = recentReturns)]
    #[must_use]
    pub fn recent_returns(&self) -> Vec<f32> {
        self.swarm().recent_returns().collect()
    }

    /// Environment steps taken since construction or the last reset. `f64` keeps it exact in JS.
    #[wasm_bindgen(js_name = totalSteps)]
    #[must_use]
    pub fn total_steps(&self) -> f64 {
        self.swarm().total_steps() as f64
    }

    /// Completed episodes since the swarm's statistics were last reset.
    #[must_use]
    pub fn episodes(&self) -> f64 {
        self.swarm().episodes() as f64
    }

    /// Number of lanes in the swarm.
    #[must_use]
    pub fn lanes(&self) -> u32 {
        self.swarm().lanes() as u32
    }

    /// Canonical public ID of the swarm's environment.
    #[wasm_bindgen(js_name = envId)]
    #[must_use]
    pub fn env_id(&self) -> String {
        self.swarm().env_id().to_owned()
    }
    /// Complete resolved options beside [`Self::env_id`].
    #[must_use]
    pub fn env_options(&self) -> String {
        wire::options_json(self.swarm().identity().options())
    }

    /// Declared real-time rate, or 0 when the environment declares none.
    #[wasm_bindgen(js_name = renderFps)]
    #[must_use]
    pub fn render_fps(&self) -> u32 {
        self.swarm().render_fps().unwrap_or(0)
    }

    /// Number of discrete actions, or zero for continuous action spaces.
    #[wasm_bindgen(js_name = discreteActions)]
    #[must_use]
    pub fn discrete_actions(&self) -> u32 {
        self.swarm().discrete_actions() as u32
    }

    /// Flattened lower and upper bounds for the continuous action dimensions.
    #[wasm_bindgen(js_name = actionBounds)]
    #[must_use]
    pub fn action_bounds(&self) -> Vec<f32> {
        self.swarm().action_bounds()
    }

    /// JSON schema describing the observation and action spaces.
    #[wasm_bindgen(js_name = schemaJson)]
    #[must_use]
    pub fn schema_json(&self) -> String {
        wire::schema_json(self.swarm().schema())
    }

    /// JSON descriptors for the active heuristic's editable parameters.
    #[wasm_bindgen(js_name = heuristicInfo)]
    #[must_use]
    pub fn heuristic_info(&self) -> String {
        self.swarm().heuristic_info()
    }

    /// Current heuristic parameter values in schema order.
    #[wasm_bindgen(js_name = heuristicValues)]
    #[must_use]
    pub fn heuristic_values(&self) -> Vec<f32> {
        self.swarm().heuristic_values().to_vec()
    }

    /// Replace the heuristic's settings; see [`Swarm::set_heuristic_values`].
    ///
    /// # Errors
    ///
    /// Returns a [`JsError`] carrying the message of any error from
    /// [`Swarm::set_heuristic_values`], such as a wrong value count or a value outside its
    /// setting's range.
    #[wasm_bindgen(js_name = setHeuristicValues)]
    pub fn set_heuristic_values(&mut self, values: &[f32]) -> Result<(), JsError> {
        self.swarm_mut()
            .set_heuristic_values(values)
            .map_err(|e| js_error(&e))
    }

    /// Restore the heuristic's default settings; see [`Swarm::reset_heuristic`].
    ///
    /// # Errors
    ///
    /// Returns a [`JsError`] carrying the message of [`Swarm::reset_heuristic`]'s refusal, which
    /// happens only for a resident swarm whose device step is pending or whose device has failed.
    #[wasm_bindgen(js_name = resetHeuristic)]
    pub fn reset_heuristic(&mut self) -> Result<(), JsError> {
        self.swarm_mut().reset_heuristic().map_err(|e| js_error(&e))
    }

    /// JSON metadata describing the visitor-editable policy.
    #[wasm_bindgen(js_name = editablePolicyInfo)]
    #[must_use]
    pub fn editable_policy_info(&self) -> String {
        self.swarm().editable_policy_info()
    }

    /// Current visitor-editable policy weights in model order.
    #[wasm_bindgen(js_name = editableWeights)]
    #[must_use]
    pub fn editable_weights(&self) -> Vec<f32> {
        self.swarm().editable_weights().to_vec()
    }

    /// Replace the editable policy's weights; see [`Swarm::set_editable_weights`].
    ///
    /// # Errors
    ///
    /// Returns a [`JsError`] carrying the message of any error from
    /// [`Swarm::set_editable_weights`], such as a wrong value count or a value that is not finite
    /// or lies outside `[-100, 100]`.
    #[wasm_bindgen(js_name = setEditableWeights)]
    pub fn set_editable_weights(&mut self, values: &[f32]) -> Result<(), JsError> {
        self.swarm_mut()
            .set_editable_weights(values)
            .map_err(|e| js_error(&e))
    }

    /// Restore the editable policy's default weights; see [`Swarm::reset_editable_policy`].
    ///
    /// # Errors
    ///
    /// Returns a [`JsError`] carrying the message of [`Swarm::reset_editable_policy`]'s refusal,
    /// which happens only for a resident swarm whose device step is pending or whose device has
    /// failed.
    #[wasm_bindgen(js_name = resetEditablePolicy)]
    pub fn reset_editable_policy(&mut self) -> Result<(), JsError> {
        self.swarm_mut()
            .reset_editable_policy()
            .map_err(|e| js_error(&e))
    }

    /// See [`Swarm::set_param`]; returns the canonical name, so an alias is recorded once.
    ///
    /// # Errors
    ///
    /// Returns a [`JsError`] carrying the message of any error from [`Swarm::set_param`], such
    /// as an unknown name, a value of the wrong kind or a value a lane refuses.
    #[wasm_bindgen(js_name = setParam)]
    pub fn set_param(&mut self, name: &str, value: f64) -> Result<String, JsError> {
        self.swarm_mut()
            .set_param(name, value)
            .map(str::to_owned)
            .map_err(|e| js_error(&e))
    }

    /// See [`Swarm::randomize`]; `spread` is a finite number, clamped to `[0, 1]`, and `roll` a
    /// JavaScript integer below 2^53.
    ///
    /// # Errors
    ///
    /// Returns a [`JsError`] if `spread` is not finite or `roll` is not a non-negative integer
    /// below 2^53, or carrying the message of any error from [`Swarm::randomize`].
    pub fn randomize(&mut self, spread: f64, roll: f64) -> Result<(), JsError> {
        if !spread.is_finite() {
            return Err(JsError::new(&format!(
                "spread must be a finite number, got {spread}"
            )));
        }
        if !(roll.is_finite()
            && roll >= 0.0
            && roll.fract() == 0.0
            && roll < 9_007_199_254_740_992.0)
        {
            return Err(JsError::new(&format!(
                "roll must be a non-negative integer, got {roll}"
            )));
        }
        self.swarm_mut()
            .randomize(spread, roll as u64)
            .map_err(|e| js_error(&e))
    }

    /// Lane 0's current value of `name`, or NaN when unknown.
    #[must_use]
    pub fn param(&self, name: &str) -> f64 {
        self.swarm().param(0, name).unwrap_or(f64::NAN)
    }

    /// `lane`'s current value of `name`, or NaN when unknown.
    #[wasm_bindgen(js_name = laneParam)]
    #[must_use]
    pub fn lane_param(&self, lane: u32, name: &str) -> f64 {
        self.swarm().param(lane as usize, name).unwrap_or(f64::NAN)
    }

    /// Grid the lanes `columns` cells wide over two parameters; see [`Swarm::sweep`]. Returns
    /// the row count.
    ///
    /// # Errors
    ///
    /// Returns a [`JsError`] carrying the message of any error from [`Swarm::sweep`], such as a
    /// lane count not divisible by `columns`, equal or unsearchable axes, an invalid range, or a
    /// cell a lane refuses.
    #[expect(
        clippy::too_many_arguments,
        reason = "a wasm-bindgen export takes plain arguments"
    )]
    pub fn sweep(
        &mut self,
        x: &str,
        x_low: f64,
        x_high: f64,
        y: &str,
        y_low: f64,
        y_high: f64,
        columns: u32,
    ) -> Result<u32, JsError> {
        let rows = self
            .swarm_mut()
            .sweep(
                &SweepAxis {
                    name: x,
                    low: x_low,
                    high: x_high,
                },
                &SweepAxis {
                    name: y,
                    low: y_low,
                    high: y_high,
                },
                columns as usize,
            )
            .map_err(|e| js_error(&e))?;
        Ok(rows as u32)
    }

    /// Each lane's mean completed-episode return since the last reset, accepted parameter write
    /// or policy-return clear, NaN before its first.
    #[wasm_bindgen(js_name = laneMeanReturns)]
    #[must_use]
    pub fn lane_mean_returns(&self) -> Vec<f32> {
        self.swarm()
            .lane_mean_returns()
            .map(|mean| mean.unwrap_or(f32::NAN))
            .collect()
    }

    /// Each lane's completed episodes since the last reset, accepted parameter write or
    /// policy-return clear.
    #[wasm_bindgen(js_name = laneEpisodes)]
    #[must_use]
    pub fn lane_episodes(&self) -> Vec<u32> {
        self.swarm().lane_episodes().collect()
    }

    /// One lane's current frame, packed like [`WebSwarm::scenes`] with a count of 1.
    ///
    /// # Errors
    ///
    /// Returns a [`JsError`] carrying the message of any error from [`Swarm::scene`], such as a
    /// `lane` out of range or a frame the environment cannot draw.
    #[wasm_bindgen(js_name = sceneOf)]
    pub fn scene_of(&mut self, lane: u32) -> Result<js_sys::Float32Array, JsError> {
        self.packed.clear();
        self.packed.push(1.0);
        let scene = self
            .swarm_mut()
            .scene(lane as usize)
            .map_err(|e| js_error(&e))?;
        wire::pack_scene(&scene, &mut self.packed);
        Ok(js_sys::Float32Array::from(self.packed.as_slice()))
    }
}

impl WebSwarm {
    /// Pack the first `max_lanes` lanes' frames into `self.packed`, preceded by their count.
    fn pack_scenes(&mut self, max_lanes: u32) -> Result<(), JsError> {
        self.packed.clear();
        let mut swarm = self.inner.borrow_mut();
        let lanes = swarm.lanes().min(max_lanes as usize);
        self.packed.push(lanes as f32);
        for lane in 0..lanes {
            let scene = swarm.scene(lane).map_err(|e| js_error(&e))?;
            wire::pack_scene(&scene, &mut self.packed);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::WebSwarm;

    #[test]
    fn wasm_policy_names_step_through_the_public_api() {
        let mut swarm = WebSwarm::new("cartpole", 1, 7).expect("construct the CartPole swarm");
        swarm
            .step("heuristic", &[], 1)
            .expect("step the heuristic policy");
        swarm
            .step("editable", &[], 1)
            .expect("step the editable policy");
        swarm.clear_policy_returns().expect("clear policy returns");
        assert_eq!(swarm.total_steps().to_bits(), 2.0_f64.to_bits());
    }

    #[test]
    fn wasm_seed64_constructor_preserves_wide_seeds() {
        let seed = "4294967296";
        let swarm = WebSwarm::with_seed64("taxi", 1, seed)
            .expect("construct the Taxi swarm with a wide seed");
        let parsed_seed = seed.parse().expect("parse the canonical u64 seed");
        let expected = super::Swarm::try_new("taxi", 1, parsed_seed)
            .expect("construct the expected Taxi swarm");
        assert_eq!(
            swarm.observation(0),
            expected
                .observation(0)
                .expect("read the Taxi swarm observation")
        );
    }

    #[test]
    fn seed64_parser_rejects_noncanonical_and_out_of_range_input_without_wasm() {
        for invalid in ["01", "+1", "-1", "18446744073709551616"] {
            assert_eq!(
                super::parse_seed64(invalid),
                Err("seed must be a canonical decimal u64")
            );
        }
        assert_eq!(super::parse_seed64("0"), Ok(0));
        assert_eq!(super::parse_seed64("18446744073709551615"), Ok(u64::MAX));
    }
}

#[cfg(test)]
mod catalog_identity_tests {
    #[test]
    fn catalog_data_carries_public_ids_and_complete_default_options() {
        let data: serde_json::Value =
            serde_json::from_str(&super::environment_catalog().unwrap()).unwrap();
        for (name, id, options) in [
            (
                "cartpole",
                "rs/classic_control/cart_pole",
                serde_json::json!({"action":"continuous", "task":"balance"}),
            ),
            (
                "mountaincar",
                "rs/classic_control/mountain_car",
                serde_json::json!({"action":"continuous"}),
            ),
            (
                "gridworld",
                "rs/toy_text/grid_world",
                serde_json::json!({"map":"grid_world"}),
            ),
        ] {
            let row = data
                .as_array()
                .unwrap()
                .iter()
                .find(|row| row["name"] == name)
                .unwrap();
            assert_eq!(row["id"], id);
            assert_eq!(row["options"], options);
        }
    }
}
