//! Private scalar native-environment adapter owner: the [`NativeEnv`] wrapper
//! around the family-erased catalog handle behind the Python-facing
//! `NativeEnv` extension class ([`PyNativeEnv`]), its seeded-replacement state
//! machine, and its `make_native_env` construction seam. Without `envs` the
//! wrapper and the seam come from the `unavailable` stand-in.

use std::collections::BTreeMap;
use std::marker::PhantomData;

#[cfg(feature = "envs")]
use gymnasium::envs::AnyNativeFamilyEnv;
#[cfg(feature = "envs")]
use gymnasium::envs::catalog::NativeFamilyAction;
#[cfg(feature = "envs")]
use gymnasium::envs::classic_control::Observation;
#[cfg(feature = "envs")]
use gymnasium::{DynResetReturn, Env, GymnasiumResult, InfoValue};
use gymnasium::{EnvSpec, RenderMode};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;

#[cfg(feature = "envs")]
use crate::convert;
use crate::modes;
#[cfg(not(feature = "envs"))]
use crate::unavailable::{self, NativeEnv};

/// The family-erased catalog handle the `NativeEnv` class delegates to.
///
/// Every operation goes through the handle except action and action-space
/// conversion, the two places the families genuinely differ, which match the
/// family once each.
#[cfg(feature = "envs")]
pub(crate) struct NativeEnv(AnyNativeFamilyEnv);

/// Owns a constructed replacement until it is either transferred or closed once.
///
/// The guard stays armed while reset and conversion run. Any early return (or
/// unwind) therefore attempts replacement cleanup before the acquired resource
/// is dropped. A failed close is terminal: the guard never retries it.
/// Cleanup errors or panics during a Rust unwind cannot be returned to Python
/// and are therefore best-effort only; the normal error path aggregates errors.
struct ReplacementCleanupGuard<R, E, C>
where
    C: FnMut(&mut R) -> Result<(), E>,
{
    resource: Option<R>,
    close: C,
    close_attempted: bool,
    _error: PhantomData<fn() -> E>,
}

impl<R, E, C> ReplacementCleanupGuard<R, E, C>
where
    C: FnMut(&mut R) -> Result<(), E>,
{
    fn new(resource: R, close: C) -> Self {
        Self {
            resource: Some(resource),
            close,
            close_attempted: false,
            _error: PhantomData,
        }
    }

    fn resource_mut(&mut self) -> &mut R {
        self.resource
            .as_mut()
            .expect("replacement cleanup guard lost its resource")
    }

    fn close_once(&mut self) -> Option<Result<(), E>> {
        if self.close_attempted {
            return None;
        }
        self.close_attempted = true;
        Some((self.close)(
            self.resource
                .as_mut()
                .expect("replacement cleanup guard lost its resource"),
        ))
    }

    fn close_other(&mut self, resource: &mut R) -> Result<(), E> {
        (self.close)(resource)
    }

    fn into_resource(mut self) -> R {
        self.resource
            .take()
            .expect("replacement cleanup guard lost its resource")
    }
}

impl<R, E, C> Drop for ReplacementCleanupGuard<R, E, C>
where
    C: FnMut(&mut R) -> Result<(), E>,
{
    fn drop(&mut self) {
        if self.close_attempted {
            return;
        }
        self.close_attempted = true;
        if let Some(resource) = self.resource.as_mut() {
            let close = &mut self.close;
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = close(resource);
            }));
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
enum ReplacementTransferError<E> {
    Construction(E),
    Reset(E),
    OldClose(E),
}

/// Reset and commit a constructed replacement without dropping either owner
/// before its close obligation has been attempted.
fn transfer_replacement<R, M, T, E, Reset, Close, Combine>(
    old: &mut R,
    constructed: Result<(R, M), E>,
    reset: Reset,
    close: Close,
    mut combine: Combine,
) -> Result<(T, M), ReplacementTransferError<E>>
where
    Reset: FnOnce(&mut R) -> Result<T, E>,
    Close: FnMut(&mut R) -> Result<(), E>,
    Combine: FnMut(E, E) -> E,
{
    let (replacement, metadata) = constructed.map_err(ReplacementTransferError::Construction)?;
    let mut replacement = ReplacementCleanupGuard::new(replacement, close);
    let output = match reset(replacement.resource_mut()) {
        Ok(output) => output,
        Err(primary) => {
            let cleanup = replacement
                .close_once()
                .expect("replacement cleanup must be attempted once");
            return Err(ReplacementTransferError::Reset(match cleanup {
                Ok(()) => primary,
                Err(cleanup) => combine(primary, cleanup),
            }));
        }
    };

    if let Err(primary) = replacement.close_other(old) {
        let cleanup = replacement
            .close_once()
            .expect("replacement cleanup must be attempted once");
        return Err(ReplacementTransferError::OldClose(match cleanup {
            Ok(()) => primary,
            Err(cleanup) => combine(primary, cleanup),
        }));
    }

    *old = replacement.into_resource();
    Ok((output, metadata))
}

fn combine_python_errors(py: Python<'_>, primary: PyErr, cleanup: PyErr) -> PyErr {
    let exception_type = primary.get_type(py);
    let message =
        format!("Environment seeded replacement failed: {primary}; cleanup also failed: {cleanup}");
    PyErr::from_type(exception_type, message)
}

fn unknown_native_env_state_error() -> PyErr {
    PyRuntimeError::new_err(
        "Rust-native environment state is unknown after a failed seeded replacement",
    )
}

#[pyclass(name = "NativeEnv", unsendable)]
pub(crate) struct PyNativeEnv {
    env_id: String,
    // The ID and row options construction asked for; a seeded reset rebuilds from these, because
    // the row ID alone names its default, which may differ from the selected combination.
    requested_id: String,
    options: BTreeMap<String, String>,
    render_mode: RenderMode,
    spec: EnvSpec,
    // Whether construction applies the registered `TimeLimit`; a seeded reset rebuilds alike.
    time_limit: bool,
    inner: NativeEnv,
    // A failed old-owner close is terminally unknown: the owner is retained
    // for deterministic drop, but no later provider operation is permitted.
    state_unknown: bool,
}

#[pymethods]
impl PyNativeEnv {
    /// `time_limit=False` omits the registered `TimeLimit` so the caller can apply its own, as
    /// the Gymnasium registration does through `gym.make`. `options` selects one combination of
    /// the row's declared options (`name -> value`); `env_id` then names the public
    /// row.
    #[new]
    #[pyo3(signature = (env_id, *, seed=None, render_mode=None, params=None, options=None, time_limit=true))]
    #[cfg(feature = "envs")]
    fn new(
        env_id: &str,
        seed: Option<u64>,
        render_mode: Option<String>,
        params: Option<&Bound<'_, PyAny>>,
        options: Option<&Bound<'_, PyAny>>,
        time_limit: bool,
    ) -> PyResult<Self> {
        let render_mode = modes::parse_render_mode(render_mode.as_deref())?;
        let overrides = match params {
            Some(params) => crate::params::params_from_py(params)?,
            None => BTreeMap::new(),
        };
        let options = match options {
            Some(options) => crate::params::options_from_py(options)?,
            None => BTreeMap::new(),
        };
        let (inner, spec) = make_native_env(
            env_id,
            &options,
            seed,
            render_mode.clone(),
            overrides,
            time_limit,
        )?;
        Ok(Self {
            env_id: spec.id().to_string(),
            requested_id: env_id.to_owned(),
            options,
            render_mode,
            spec,
            time_limit,
            inner,
            state_unknown: false,
        })
    }

    #[new]
    #[pyo3(signature = (env_id, *, seed=None, render_mode=None, params=None, options=None, time_limit=None))]
    #[cfg(not(feature = "envs"))]
    fn new(
        env_id: &Bound<'_, PyAny>,
        seed: Option<&Bound<'_, PyAny>>,
        render_mode: Option<&Bound<'_, PyAny>>,
        params: Option<&Bound<'_, PyAny>>,
        options: Option<&Bound<'_, PyAny>>,
        time_limit: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let _ = (env_id, seed, render_mode, params, options, time_limit);
        Err(unavailable::envs_unavailable_error())
    }

    #[getter]
    fn options(&self) -> BTreeMap<String, String> {
        self.spec.options().clone()
    }

    #[getter]
    fn env_id(&self) -> &str {
        &self.env_id
    }

    #[getter]
    fn render_mode(&self) -> Option<&str> {
        modes::render_mode_to_python(&self.render_mode)
    }

    #[getter]
    fn metadata(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        modes::metadata_to_py(py, &self.spec, self.inner.render_fps())
    }

    #[getter]
    fn action_space(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.ensure_usable()?;
        self.inner.action_space_py(py)
    }

    #[getter]
    fn observation_space(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.ensure_usable()?;
        self.inner.observation_space_py(py)
    }

    /// Current parameter values, keyed by canonical schema name.
    #[getter]
    fn params(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.ensure_usable()?;
        self.inner.params_py(py)
    }

    /// The environment's published parameter schema, in schema order.
    fn params_schema(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.ensure_usable()?;
        self.inner.params_schema_py(py)
    }

    /// Write parameters between steps.
    ///
    /// Only `Dynamic` fields are writable here; a `Static` field is refused,
    /// because changing one would change a space, a tensor shape, or the spec
    /// that Python already holds. Pass it to the constructor instead.
    fn set_params(&mut self, params: &Bound<'_, PyAny>) -> PyResult<()> {
        self.ensure_usable()?;
        self.inner.set_params_py(params)
    }

    #[pyo3(signature = (*, seed=None, params=None, initial_state=None, tag=None))]
    fn reset(
        &mut self,
        py: Python<'_>,
        seed: Option<u64>,
        params: Option<&Bound<'_, PyAny>>,
        initial_state: Option<&Bound<'_, PyAny>>,
        tag: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        self.ensure_usable()?;
        let request = NativeEnv::reset_request(params, initial_state, tag)?;
        if seed.is_some() {
            // A seeded reset replaces the environment, so the replacement is constructed with the
            // parameters the caller last wrote rather than with the schema defaults: reseeding is
            // a reseed, not a reconfiguration. Reset-time writes are applied to the replacement
            // through the same reset options the unseeded path uses, so both paths refuse a
            // `Static` field alike. The read is inside this branch because the unseeded path
            // keeps the same environment and needs no copy of its parameters.
            let current_params = self.inner.params_map_raw();
            #[cfg(feature = "envs")]
            let construct_native_env = make_native_env;
            #[cfg(not(feature = "envs"))]
            let construct_native_env = unavailable::make_native_env;
            let Ok(transfer) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                transfer_replacement(
                    &mut self.inner,
                    construct_native_env(
                        &self.requested_id,
                        &self.options,
                        seed,
                        self.render_mode.clone(),
                        current_params,
                        self.time_limit,
                    ),
                    move |inner| inner.reset_py_with(py, request),
                    NativeEnv::close_py,
                    |primary, cleanup| combine_python_errors(py, primary, cleanup),
                )
            })) else {
                self.state_unknown = true;
                return Err(PyRuntimeError::new_err(
                    "Rust-native environment seeded replacement panicked; provider state is unknown",
                ));
            };
            let (reset, spec) = match transfer {
                Ok(ready) => ready,
                Err(
                    ReplacementTransferError::Construction(error)
                    | ReplacementTransferError::Reset(error),
                ) => return Err(error),
                Err(ReplacementTransferError::OldClose(error)) => {
                    self.state_unknown = true;
                    return Err(error);
                }
            };
            self.spec = spec;
            self.env_id = self.spec.id().to_string();
            return Ok(reset);
        }
        self.inner.reset_py_with(py, request)
    }

    fn step(&mut self, py: Python<'_>, action: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.ensure_usable()?;
        self.inner.step_py(py, action)
    }

    fn render(&mut self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.ensure_usable()?;
        self.inner.render_py(py)
    }

    fn close(&mut self) -> PyResult<()> {
        self.ensure_usable()?;
        self.inner.close_py()
    }
}

impl PyNativeEnv {
    fn ensure_usable(&self) -> PyResult<()> {
        if self.state_unknown {
            Err(unknown_native_env_state_error())
        } else {
            Ok(())
        }
    }
}

/// Reset arguments parsed once, before a seeded reset constructs its
/// replacement, so a malformed argument is refused first and both reset paths
/// apply the same writes.
#[cfg(feature = "envs")]
pub(crate) struct ResetRequest {
    params: BTreeMap<String, InfoValue>,
    initial_state: Option<Vec<InfoValue>>,
    tag: Option<String>,
}

#[cfg(feature = "envs")]
impl ResetRequest {
    #[must_use]
    fn is_empty(&self) -> bool {
        self.params.is_empty() && self.initial_state.is_none() && self.tag.is_none()
    }

    fn options(self) -> gymnasium::ResetOptions {
        let mut info = BTreeMap::new();
        if !self.params.is_empty() {
            info.insert(
                gymnasium::PARAMS_KEY.to_string(),
                InfoValue::Map(self.params),
            );
        }
        if let Some(initial_state) = self.initial_state {
            info.insert(
                gymnasium::INITIAL_STATE_KEY.to_string(),
                InfoValue::List(initial_state),
            );
        }
        if let Some(tag) = self.tag {
            info.insert(gymnasium::TAG_KEY.to_string(), InfoValue::String(tag));
        }
        gymnasium::ResetOptions::new().with_info(info)
    }
}

#[cfg(feature = "envs")]
impl NativeEnv {
    /// Parse the reset arguments in their documented order: parameters,
    /// initial state, tag.
    fn reset_request(
        params: Option<&Bound<'_, PyAny>>,
        initial_state: Option<&Bound<'_, PyAny>>,
        tag: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<ResetRequest> {
        let params = match params {
            Some(params) => crate::params::params_from_py(params)?,
            None => BTreeMap::new(),
        };
        let initial_state = match initial_state {
            Some(initial_state) => Some(crate::params::initial_state_from_py(initial_state)?),
            None => None,
        };
        let tag = match tag {
            Some(tag) => Some(crate::params::tag_from_py(tag)?),
            None => None,
        };
        Ok(ResetRequest {
            params,
            initial_state,
            tag,
        })
    }

    fn action_space_py(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        match &self.0 {
            AnyNativeFamilyEnv::Discrete(env) => {
                convert::discrete_space_to_py(py, env.action_space())
            }
            AnyNativeFamilyEnv::Continuous(env) => {
                convert::box_space_f32_to_py(py, env.action_space())
            }
        }
    }

    fn observation_space_py(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        convert::box_space_f32_to_py(py, self.0.observation_space())
    }

    /// Current parameters as the map codec's own representation.
    fn params_map_raw(&self) -> BTreeMap<String, InfoValue> {
        self.0.params_map()
    }

    fn params_py(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        crate::params::params_to_py(py, &self.params_map_raw())
    }

    fn params_schema_py(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        crate::params::schema_to_py(py, &self.0.params_schema())
    }

    fn set_params_py(&mut self, params: &Bound<'_, PyAny>) -> PyResult<()> {
        let map = crate::params::params_from_py(params)?;
        self.0
            .set_params_map(&map)
            .map_err(convert::gymnasium_error_to_py)
    }

    /// Reset, writing the request's `Dynamic` parameters, initial state and
    /// tag for this reset onward. Touches no Python object.
    ///
    /// An empty request takes the plain reset path, so a caller that passes no
    /// reset arguments exercises exactly the code it did before.
    fn reset_native(
        &mut self,
        request: ResetRequest,
    ) -> GymnasiumResult<DynResetReturn<Observation>> {
        if request.is_empty() {
            self.0.reset()
        } else {
            self.0.reset_with(request.options())
        }
    }

    /// [`Self::reset_native`] with the GIL held. A scalar reset is far shorter than the
    /// interpreter's switch interval, so releasing the GIL for it would gain other threads
    /// little and could cost this one a whole interval to reattach (see `crate::gil`); the
    /// seeded replacement transaction also needs its conversion and cleanup ordering inside one
    /// attached closure.
    fn reset_py_with(&mut self, py: Python<'_>, request: ResetRequest) -> PyResult<Py<PyAny>> {
        let reset = self
            .reset_native(request)
            .map_err(convert::gymnasium_error_to_py)?;
        convert::reset_to_py(py, reset.observation, reset.info)
    }

    fn step_py(&mut self, py: Python<'_>, action: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let action = match &self.0 {
            AnyNativeFamilyEnv::Discrete(_) => {
                NativeFamilyAction::Discrete(convert::discrete_action_from_py(action)?)
            }
            AnyNativeFamilyEnv::Continuous(env) => NativeFamilyAction::Continuous(
                convert::continuous_action_from_py(action, env.action_space().shape())?,
            ),
        };
        // A scalar step stays attached for the reason `reset_py_with` gives.
        let step = self
            .0
            .step_action(action)
            .map_err(convert::gymnasium_error_to_py)?;
        convert::step_to_py(
            py,
            step.observation,
            step.reward,
            step.terminated,
            step.truncated,
            step.info,
        )
    }

    fn render_py(&mut self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        convert::render_to_py(py, self.0.render().map_err(convert::gymnasium_error_to_py)?)
    }

    fn render_fps(&self) -> Option<u32> {
        self.0.render_fps()
    }

    fn close_py(&mut self) -> PyResult<()> {
        self.0.close().map_err(convert::gymnasium_error_to_py)
    }
}

#[cfg(feature = "envs")]
pub(crate) fn make_native_env(
    env_id: &str,
    options: &BTreeMap<String, String>,
    seed: Option<u64>,
    render_mode: RenderMode,
    params: BTreeMap<String, InfoValue>,
    time_limit: bool,
) -> PyResult<(NativeEnv, EnvSpec)> {
    let catalog =
        gymnasium::envs::NativeEnvCatalog::new().map_err(convert::gymnasium_error_to_py)?;
    // Render-mode support is validated by the catalog's construction owner
    // against the registered spec; unsupported modes fail before construction
    // and surface as Python ValueError. The family door refuses an unknown or
    // resident-only ID with the same errors as the typed doors it selects.
    let mut cfg = gymnasium::envs::NativeEnvConfig::new(env_id)
        .with_options(options.clone())
        .with_optional_seed(seed)
        .with_render_mode(render_mode)
        .with_params_map(params);
    if !time_limit {
        cfg = cfg.without_time_limit();
    }
    let env = catalog
        .make_family(cfg)
        .map_err(convert::gymnasium_error_to_py)?;
    let spec = env.spec().clone();
    Ok((NativeEnv(env), spec))
}

#[cfg(test)]
mod replacement_tests {
    use super::*;
    use pyo3::exceptions::PyValueError;
    use std::cell::RefCell;
    use std::rc::Rc;

    #[derive(Debug, PartialEq, Eq)]
    enum Failure {
        Construct,
        Reset,
        OldClose,
        NewClose,
        Combined(Box<Self>, Box<Self>),
    }

    struct Probe {
        name: &'static str,
        events: Rc<RefCell<Vec<String>>>,
    }

    impl Probe {
        fn new(name: &'static str, events: Rc<RefCell<Vec<String>>>) -> Self {
            Self { name, events }
        }
    }

    impl Drop for Probe {
        fn drop(&mut self) {
            self.events.borrow_mut().push(format!("drop:{}", self.name));
        }
    }

    fn close_probe(
        events: Rc<RefCell<Vec<String>>>,
        fail_old: bool,
        fail_new: bool,
    ) -> impl FnMut(&mut Probe) -> Result<(), Failure> {
        move |probe| {
            events.borrow_mut().push(format!("close:{}", probe.name));
            match (probe.name, fail_old, fail_new) {
                ("old", true, _) => Err(Failure::OldClose),
                ("new", _, true) => Err(Failure::NewClose),
                _ => Ok(()),
            }
        }
    }

    fn panicking_close_probe(
        events: Rc<RefCell<Vec<String>>>,
        panic_on: &'static str,
    ) -> impl FnMut(&mut Probe) -> Result<(), Failure> {
        move |probe| {
            events.borrow_mut().push(format!("close:{}", probe.name));
            assert_ne!(probe.name, panic_on, "injected replacement close panic");
            Ok(())
        }
    }

    fn reset_probe(
        events: Rc<RefCell<Vec<String>>>,
        fail: bool,
    ) -> impl FnOnce(&mut Probe) -> Result<String, Failure> {
        move |probe| {
            events.borrow_mut().push(format!("reset:{}", probe.name));
            if fail {
                Err(Failure::Reset)
            } else {
                Ok(format!("reset:{}", probe.name))
            }
        }
    }

    fn combine_failures(primary: Failure, cleanup: Failure) -> Failure {
        Failure::Combined(Box::new(primary), Box::new(cleanup))
    }

    fn assert_events(events: &Rc<RefCell<Vec<String>>>, expected: &[&str]) {
        let actual = events.borrow();
        assert_eq!(
            actual.iter().map(String::as_str).collect::<Vec<_>>(),
            expected
        );
    }

    #[test]
    fn construction_failure_preserves_old_owner_without_cleanup_calls() {
        let events = Rc::new(RefCell::new(Vec::new()));
        let mut old = Probe::new("old", Rc::clone(&events));
        let constructed: Result<(Probe, &'static str), Failure> = Err(Failure::Construct);

        let result: Result<(String, &'static str), ReplacementTransferError<Failure>> =
            transfer_replacement(
                &mut old,
                constructed,
                |_| unreachable!("construction failure must not reset a replacement"),
                close_probe(Rc::clone(&events), false, false),
                combine_failures,
            );

        assert_eq!(
            result,
            Err(ReplacementTransferError::Construction(Failure::Construct))
        );
        assert_eq!(old.name, "old");
        assert_events(&events, &[]);
    }

    #[test]
    fn successful_transfer_resets_new_then_closes_old_once() {
        let events = Rc::new(RefCell::new(Vec::new()));
        let mut old = Probe::new("old", Rc::clone(&events));
        let constructed = Ok((Probe::new("new", Rc::clone(&events)), "new-spec"));

        let result = transfer_replacement(
            &mut old,
            constructed,
            reset_probe(Rc::clone(&events), false),
            close_probe(Rc::clone(&events), false, false),
            combine_failures,
        )
        .expect("replacement should commit");

        assert_eq!(result, ("reset:new".to_owned(), "new-spec"));
        assert_eq!(old.name, "new");
        assert_events(&events, &["reset:new", "close:old", "drop:old"]);
    }

    #[test]
    fn replacement_reset_failure_closes_new_and_preserves_old() {
        let events = Rc::new(RefCell::new(Vec::new()));
        let mut old = Probe::new("old", Rc::clone(&events));
        let constructed = Ok((Probe::new("new", Rc::clone(&events)), "new-spec"));

        let result = transfer_replacement(
            &mut old,
            constructed,
            reset_probe(Rc::clone(&events), true),
            close_probe(Rc::clone(&events), false, false),
            combine_failures,
        );

        assert_eq!(result, Err(ReplacementTransferError::Reset(Failure::Reset)));
        assert_eq!(old.name, "old");
        assert_events(&events, &["reset:new", "close:new", "drop:new"]);
    }

    #[test]
    fn replacement_reset_and_cleanup_failures_are_both_returned() {
        let events = Rc::new(RefCell::new(Vec::new()));
        let mut old = Probe::new("old", Rc::clone(&events));
        let constructed = Ok((Probe::new("new", Rc::clone(&events)), "new-spec"));

        let result = transfer_replacement(
            &mut old,
            constructed,
            reset_probe(Rc::clone(&events), true),
            close_probe(Rc::clone(&events), false, true),
            combine_failures,
        );

        assert_eq!(
            result,
            Err(ReplacementTransferError::Reset(Failure::Combined(
                Box::new(Failure::Reset),
                Box::new(Failure::NewClose),
            )))
        );
        assert_eq!(old.name, "old");
        assert_events(&events, &["reset:new", "close:new", "drop:new"]);
    }

    #[test]
    fn old_close_failure_closes_new_and_preserves_old_owner() {
        let events = Rc::new(RefCell::new(Vec::new()));
        let mut old = Probe::new("old", Rc::clone(&events));
        let constructed = Ok((Probe::new("new", Rc::clone(&events)), "new-spec"));

        let result = transfer_replacement(
            &mut old,
            constructed,
            reset_probe(Rc::clone(&events), false),
            close_probe(Rc::clone(&events), true, false),
            combine_failures,
        );

        assert_eq!(
            result,
            Err(ReplacementTransferError::OldClose(Failure::OldClose))
        );
        assert_eq!(old.name, "old");
        assert_events(
            &events,
            &["reset:new", "close:old", "close:new", "drop:new"],
        );
    }

    #[test]
    fn cleanup_failure_aggregates_primary_and_cleanup_without_swapping() {
        let events = Rc::new(RefCell::new(Vec::new()));
        let mut old = Probe::new("old", Rc::clone(&events));
        let constructed = Ok((Probe::new("new", Rc::clone(&events)), "new-spec"));

        let result = transfer_replacement(
            &mut old,
            constructed,
            reset_probe(Rc::clone(&events), false),
            close_probe(Rc::clone(&events), true, true),
            combine_failures,
        );

        assert_eq!(
            result,
            Err(ReplacementTransferError::OldClose(Failure::Combined(
                Box::new(Failure::OldClose),
                Box::new(Failure::NewClose),
            )))
        );
        assert_eq!(old.name, "old");
        assert_events(
            &events,
            &["reset:new", "close:old", "close:new", "drop:new"],
        );
    }

    #[test]
    fn guard_close_is_attempted_at_most_once() {
        let events = Rc::new(RefCell::new(Vec::new()));
        {
            let mut guard = ReplacementCleanupGuard::new(
                Probe::new("new", Rc::clone(&events)),
                close_probe(Rc::clone(&events), false, false),
            );
            assert_eq!(guard.close_once(), Some(Ok(())));
            assert_eq!(guard.close_once(), None);
        }
        assert_events(&events, &["close:new", "drop:new"]);
    }

    #[test]
    fn reset_unwind_closes_replacement_before_drop() {
        let events = Rc::new(RefCell::new(Vec::new()));
        let mut old = Probe::new("old", Rc::clone(&events));
        let constructed = Ok((Probe::new("new", Rc::clone(&events)), "new-spec"));

        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            transfer_replacement(
                &mut old,
                constructed,
                |_| -> Result<String, Failure> { panic!("injected reset unwind") },
                close_probe(Rc::clone(&events), false, false),
                combine_failures,
            )
        }));

        assert!(result.is_err());
        assert_eq!(old.name, "old");
        assert_events(&events, &["close:new", "drop:new"]);
    }

    #[test]
    fn replacement_cleanup_close_panic_is_attempted_once() {
        let events = Rc::new(RefCell::new(Vec::new()));
        let mut old = Probe::new("old", Rc::clone(&events));
        let constructed = Ok((Probe::new("new", Rc::clone(&events)), "new-spec"));

        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            transfer_replacement(
                &mut old,
                constructed,
                reset_probe(Rc::clone(&events), true),
                panicking_close_probe(Rc::clone(&events), "new"),
                combine_failures,
            )
        }));

        assert!(result.is_err());
        assert_eq!(old.name, "old");
        assert_events(&events, &["reset:new", "close:new", "drop:new"]);
    }

    #[test]
    fn displaced_owner_close_panic_still_closes_replacement_once() {
        let events = Rc::new(RefCell::new(Vec::new()));
        let mut old = Probe::new("old", Rc::clone(&events));
        let constructed = Ok((Probe::new("new", Rc::clone(&events)), "new-spec"));

        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            transfer_replacement(
                &mut old,
                constructed,
                reset_probe(Rc::clone(&events), false),
                panicking_close_probe(Rc::clone(&events), "old"),
                combine_failures,
            )
        }));

        assert!(result.is_err());
        assert_eq!(old.name, "old");
        assert_events(
            &events,
            &["reset:new", "close:old", "close:new", "drop:new"],
        );
    }

    #[test]
    fn reset_unwind_with_cleanup_close_panic_does_not_double_panic() {
        let events = Rc::new(RefCell::new(Vec::new()));
        let mut old = Probe::new("old", Rc::clone(&events));
        let constructed = Ok((Probe::new("new", Rc::clone(&events)), "new-spec"));

        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            transfer_replacement(
                &mut old,
                constructed,
                |probe| -> Result<String, Failure> {
                    events.borrow_mut().push(format!("reset:{}", probe.name));
                    panic!("injected reset unwind")
                },
                panicking_close_probe(Rc::clone(&events), "new"),
                combine_failures,
            )
        }));

        assert!(result.is_err());
        assert_eq!(old.name, "old");
        assert_events(&events, &["reset:new", "close:new", "drop:new"]);
    }

    #[test]
    fn combined_python_errors_keep_primary_exception_family() {
        Python::initialize();
        Python::attach(|py| {
            let error = combine_python_errors(
                py,
                PyValueError::new_err("reset failed"),
                PyRuntimeError::new_err("close failed"),
            );
            assert!(error.is_instance_of::<PyValueError>(py));
            let message = error.to_string();
            assert!(message.contains("reset failed"));
            assert!(message.contains("close failed"));
        });
    }

    #[cfg(not(feature = "envs"))]
    #[test]
    fn unknown_state_blocks_every_stateful_operation() {
        let spec = EnvSpec::new_rs("rs/test_env", "test::Env").expect("valid test spec");
        let mut env = PyNativeEnv {
            env_id: spec.id().to_owned(),
            requested_id: spec.id().to_owned(),
            options: BTreeMap::new(),
            render_mode: RenderMode::None,
            spec,
            time_limit: true,
            inner: NativeEnv::Unavailable,
            state_unknown: true,
        };

        Python::initialize();
        Python::attach(|py| {
            let action = py.None();
            let errors = [
                env.reset(py, None, None, None, None)
                    .expect_err("unknown state must block reset"),
                env.action_space(py)
                    .expect_err("unknown state must block action-space access"),
                env.observation_space(py)
                    .expect_err("unknown state must block observation-space access"),
                env.step(py, action.bind(py))
                    .expect_err("unknown state must block step"),
                env.render(py).expect_err("unknown state must block render"),
                env.close()
                    .expect_err("unknown state must block close retry"),
            ];
            for error in errors {
                assert!(error.is_instance_of::<PyRuntimeError>(py));
                assert!(error.to_string().contains("state is unknown"));
            }
        });
    }

    #[cfg(not(feature = "envs"))]
    #[test]
    fn unavailable_constructor_accepts_borrowed_arguments_without_inspection() {
        Python::initialize();
        Python::attach(|py| {
            use pyo3::ffi::c_str;
            let hostile = py
                .eval(
                    c_str!(
                        "type('HostileArgument', (), {\
                            '__index__': lambda self: (_ for _ in ()).throw(AssertionError()),\
                            '__str__': lambda self: (_ for _ in ()).throw(AssertionError())\
                        })()"
                    ),
                    None,
                    None,
                )
                .expect("hostile Python argument fixture should evaluate");
            let Err(error) = PyNativeEnv::new(
                &hostile,
                Some(&hostile),
                Some(&hostile),
                Some(&hostile),
                Some(&hostile),
                Some(&hostile),
            ) else {
                panic!("the unavailable constructor must fail before argument parsing")
            };
            assert!(error.is_instance_of::<PyRuntimeError>(py));
        });
    }

    #[cfg(not(feature = "envs"))]
    #[test]
    fn unavailable_constructor_wrapper_rejects_hostile_arguments_before_extraction() {
        Python::initialize();
        Python::attach(|py| {
            use crate::gymnasium_rs;
            use pyo3::types::{PyAnyMethods, PyDict, PyDictMethods, PyModule};

            let module =
                PyModule::new(py, "gymnasium_rs_test").expect("test module should be created");
            gymnasium_rs(py, &module).expect("test module should register the Python classes");
            let native_env = module
                .getattr("NativeEnv")
                .expect("registered test module should expose NativeEnv");
            let hostile = py
                .eval(
                    pyo3::ffi::c_str!(
                        "type('HostileArgument', (), {\
                            '__index__': lambda self: (_ for _ in ()).throw(AssertionError()),\
                            '__str__': lambda self: (_ for _ in ()).throw(AssertionError())\
                        })()"
                    ),
                    None,
                    None,
                )
                .expect("hostile Python argument fixture should evaluate");
            let kwargs = PyDict::new(py);
            kwargs
                .set_item("seed", &hostile)
                .expect("seed keyword should be added to constructor fixture");
            kwargs
                .set_item("render_mode", &hostile)
                .expect("render mode keyword should be added to constructor fixture");
            let Err(error) = native_env.call((&hostile,), Some(&kwargs)) else {
                panic!("the unavailable constructor must fail before extraction")
            };
            assert!(error.is_instance_of::<PyRuntimeError>(py));
        });
    }
}
