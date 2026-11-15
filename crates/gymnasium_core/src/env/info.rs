use crate::{GymnasiumError, Result};

use std::collections::btree_map::{IntoIter, Iter};
use std::collections::{BTreeMap, HashMap};

pub(crate) const MAX_DIAGNOSTIC_NAME_BYTES: usize = 64;

pub(crate) fn validate_diagnostic_name(name: &str) -> Result<()> {
    if name.is_empty()
        || name.len() > MAX_DIAGNOSTIC_NAME_BYTES
        || !name.as_bytes()[0].is_ascii_lowercase()
        || !name
            .bytes()
            .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'_')
    {
        return Err(GymnasiumError::ValueError(format!(
            "diagnostic name must match [a-z][a-z0-9_]* and contain 1–{MAX_DIAGNOSTIC_NAME_BYTES} bytes"
        )));
    }
    Ok(())
}

/// The [`Info`] key carrying ELAPSED SUB-STEPS: how many underlying env steps the just-returned
/// step spanned, as [`InfoValue::U64`].
///
/// Semantics, fixed here so every emitter and consumer conforms to one definition:
/// - **Absent means exactly 1.** An environment or wrapper that never emits the key is already
///   correct — one call to `step` is one env step — and historical records backfill for free.
/// - The value is an INTEGER count, never seconds: downstream discounting computes `gamma^dt`
///   through an integer power, whose `dt = 1` result is exactly `gamma`; a float channel would
///   carry no such guarantee.
/// - `0` is invalid (a step that spanned no env step never happened) and consumers refuse it.
/// - On the vector path the key rides `VectorStepReturn::infos` per lane, and a step that ENDED
///   its episode reports the pre-reset transition's count in `final_infos` — the same split
///   `final_observations` draws (the autoreset layer clones the pre-reset `step.info` there).
///
/// The intended emitters are time-aggregating wrappers (action repeat / frame skip), where the
/// final repeat of an episode that terminates or truncates mid-repeat is genuinely shorter.
pub const ELAPSED_STEPS_KEY: &str = "elapsed_steps";

/// Deterministic key-value metadata returned by environments.
///
/// `Info` is intentionally separate from observations and rewards. It is meant for diagnostics,
/// episode metadata, wrapper bookkeeping, and backend-agnostic values that registry/vector/dataset
/// layers can carry without knowing an environment's concrete `InfoType`.
///
/// # Reserved keys
///
/// These keys are shared by every environment and listed in one place so an emitter and a consumer
/// cannot disagree about them.
///
/// Two channels carry reserved keys and they are deliberately separate:
///
/// - **Reset options in, via [`crate::ResetOptions`]:** [`crate::PARAMS_KEY`] carries a partial
///   parameter map, [`crate::INITIAL_STATE_KEY`] pins the exact initial state for one reset, and
///   [`crate::TAG_KEY`] carries an opaque label. An environment decodes exactly these through
///   [`crate::ResetOptions::native_scalar_reset`]; anything else is unsupported, never ignored.
/// - **Info out:** a reset emits [`crate::PARAMS_KEY`] only when the environment's parameters
///   differ from their schema defaults, so a default run's records stay byte-identical to what
///   they were before parameters existed. It echoes [`crate::TAG_KEY`] verbatim when one was
///   supplied. A step emits [`crate::IS_SUCCESS_KEY`] only on the terminating step of a
///   goal-reaching environment that was constructed with success reporting enabled.
/// - [`ELAPSED_STEPS_KEY`] is documented on its own constant.
/// - [`crate::reward::REWARD_BREAKDOWN_KEY`] is emitted only by an explicit reward outcome
///   diagnostic request. Its versioned map is documented by [`crate::reward::RewardOutcome`].
/// - [`crate::metrics::EPISODE_METRICS_KEY`] contains an explicitly requested completed-episode
///   metric summary. Its observer and wire contract are documented in [`crate::metrics`].
///
/// Device-resident environments carry no per-step info, so the tag echo and `is_success` are
/// host-tier only.
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Info {
    values: BTreeMap<String, InfoValue>,
}

impl Info {
    /// Creates an empty metadata map.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            values: BTreeMap::new(),
        }
    }

    /// Wraps an ordered map as environment metadata.
    #[must_use]
    pub const fn from_map(values: BTreeMap<String, InfoValue>) -> Self {
        Self { values }
    }

    /// Wraps a hash map, storing its entries in deterministic key order.
    #[must_use]
    pub fn from_hash_map(values: HashMap<String, InfoValue>) -> Self {
        Self::from_map(values.into_iter().collect())
    }

    /// Inserts a value and returns the previous value for `key`, if any.
    pub fn insert(
        &mut self,
        key: impl Into<String>,
        value: impl Into<InfoValue>,
    ) -> Option<InfoValue> {
        self.values.insert(key.into(), value.into())
    }

    /// Looks up a metadata value by key.
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&InfoValue> {
        self.values.get(key)
    }

    /// Reports whether this map contains `key`.
    #[must_use]
    pub fn contains_key(&self, key: &str) -> bool {
        self.values.contains_key(key)
    }

    /// Iterates over entries in deterministic key order.
    pub fn iter(&self) -> impl Iterator<Item = (&String, &InfoValue)> {
        self.values.iter()
    }

    /// Returns the number of metadata entries.
    #[must_use]
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// Reports whether this map has no entries.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// Consumes the wrapper and returns its ordered entries.
    #[must_use]
    pub fn into_inner(self) -> BTreeMap<String, InfoValue> {
        self.values
    }
}

impl From<BTreeMap<String, InfoValue>> for Info {
    fn from(value: BTreeMap<String, InfoValue>) -> Self {
        Self::from_map(value)
    }
}

impl From<HashMap<String, InfoValue>> for Info {
    fn from(value: HashMap<String, InfoValue>) -> Self {
        Self::from_hash_map(value)
    }
}

impl FromIterator<(String, InfoValue)> for Info {
    fn from_iter<T: IntoIterator<Item = (String, InfoValue)>>(iter: T) -> Self {
        Self::from_map(iter.into_iter().collect())
    }
}

impl IntoIterator for Info {
    type IntoIter = IntoIter<String, InfoValue>;
    type Item = (String, InfoValue);

    fn into_iter(self) -> Self::IntoIter {
        self.values.into_iter()
    }
}

impl<'info> IntoIterator for &'info Info {
    type IntoIter = Iter<'info, String, InfoValue>;
    type Item = (&'info String, &'info InfoValue);

    fn into_iter(self) -> Self::IntoIter {
        self.values.iter()
    }
}

/// Backend-neutral metadata value stored inside [`Info`].
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
#[derive(Clone, Debug, Default, PartialEq)]
pub enum InfoValue {
    /// No value, used for unit values.
    #[default]
    Null,
    /// Boolean metadata.
    Bool(bool),
    /// Signed integer metadata.
    I64(i64),
    /// Unsigned integer metadata.
    U64(u64),
    /// Floating-point metadata.
    F64(f64),
    /// Text metadata.
    String(String),
    /// Ordered sequence of metadata values.
    List(Vec<Self>),
    /// String-keyed metadata map.
    Map(BTreeMap<String, Self>),
}

impl From<()> for InfoValue {
    fn from((): ()) -> Self {
        Self::Null
    }
}

impl From<bool> for InfoValue {
    fn from(value: bool) -> Self {
        Self::Bool(value)
    }
}

macro_rules! impl_info_value_from_signed {
    ($($ty:ty),* $(,)?) => {
        $(
            impl From<$ty> for InfoValue {
                fn from(value: $ty) -> Self {
                    Self::I64(i64::from(value))
                }
            }
        )*
    };
}

impl_info_value_from_signed!(i8, i16, i32, i64);

impl From<isize> for InfoValue {
    fn from(value: isize) -> Self {
        Self::I64(value as i64)
    }
}

macro_rules! impl_info_value_from_unsigned {
    ($($ty:ty),* $(,)?) => {
        $(
            impl From<$ty> for InfoValue {
                fn from(value: $ty) -> Self {
                    Self::U64(u64::from(value))
                }
            }
        )*
    };
}

impl_info_value_from_unsigned!(u8, u16, u32, u64);

impl From<usize> for InfoValue {
    fn from(value: usize) -> Self {
        Self::U64(value as u64)
    }
}

impl From<f32> for InfoValue {
    fn from(value: f32) -> Self {
        Self::F64(f64::from(value))
    }
}

impl From<f64> for InfoValue {
    fn from(value: f64) -> Self {
        Self::F64(value)
    }
}

impl From<String> for InfoValue {
    fn from(value: String) -> Self {
        Self::String(value)
    }
}

impl From<&str> for InfoValue {
    fn from(value: &str) -> Self {
        Self::String(value.to_string())
    }
}

impl From<Vec<Self>> for InfoValue {
    fn from(value: Vec<Self>) -> Self {
        Self::List(value)
    }
}

impl From<BTreeMap<String, Self>> for InfoValue {
    fn from(value: BTreeMap<String, Self>) -> Self {
        Self::Map(value)
    }
}

impl From<Info> for InfoValue {
    fn from(value: Info) -> Self {
        Self::Map(value.into_inner())
    }
}

impl<T> From<Option<T>> for InfoValue
where
    T: Into<Self>,
{
    fn from(value: Option<T>) -> Self {
        value.map_or(Self::Null, Into::into)
    }
}

/// Converts an environment-specific `InfoType` into the dynamic [`Info`] boundary.
pub trait IntoInfo {
    /// Converts `self` into the dynamic [`Info`] map.
    ///
    /// # Errors
    ///
    /// Implementations return an error when a value cannot be represented as an [`InfoValue`].
    /// The provided implementations for [`Info`], `()`, `BTreeMap<String, InfoValue>` and
    /// `HashMap<String, InfoValue>` never fail.
    fn into_info(self) -> Result<Info>;
}

impl IntoInfo for Info {
    fn into_info(self) -> Result<Info> {
        Ok(self)
    }
}

impl IntoInfo for () {
    fn into_info(self) -> Result<Info> {
        Ok(Info::new())
    }
}

impl IntoInfo for BTreeMap<String, InfoValue> {
    fn into_info(self) -> Result<Info> {
        Ok(Info::from(self))
    }
}

impl IntoInfo for HashMap<String, InfoValue> {
    fn into_info(self) -> Result<Info> {
        Ok(Info::from(self))
    }
}

#[cfg(feature = "python")]
mod python {
    use super::{Info, InfoValue, IntoInfo};
    use crate::backend::python::limits::{self, PythonConversionBudget};
    use crate::{GymnasiumError, Result};

    use pyo3::types::{
        PyAny, PyAnyMethods, PyBool, PyBoolMethods, PyDict, PyDictMethods, PyFloat, PyInt, PyList,
        PyListMethods, PyString, PyStringMethods, PyTuple, PyTupleMethods, PyTypeMethods,
    };
    use pyo3::{Bound, Py, Python};

    impl IntoInfo for Py<PyDict> {
        fn into_info(self) -> Result<Info> {
            Python::attach(|py| {
                let mut budget = PythonConversionBudget::default();
                py_dict_to_info(self.bind(py), &mut budget)
            })
        }
    }

    fn py_dict_to_info(
        dict: &Bound<'_, PyDict>,
        budget: &mut PythonConversionBudget,
    ) -> Result<Info> {
        budget.with_object(dict.as_any(), "info", |budget| {
            budget.charge_elements(dict.len(), "info")?;
            let mut info = Info::new();
            for (key, value) in dict.iter() {
                let key = key.cast::<PyString>().map_err(|err| {
                    GymnasiumError::TypeError(format!("Python info key is not a string: {err}"))
                })?;
                budget.preflight_string(key, "info")?;
                let key = key.to_str().map_err(|err| {
                    GymnasiumError::TypeError(format!("Python info key is not valid UTF-8: {err}"))
                })?;
                budget.charge_string_bytes(key.len(), "info")?;
                let key = key.to_owned();
                info.insert(key, py_any_to_info_value(&value, budget)?);
            }
            Ok(info)
        })
    }

    fn py_any_to_info_value(
        value: &Bound<'_, PyAny>,
        budget: &mut PythonConversionBudget,
    ) -> Result<InfoValue> {
        if value.is_none() {
            budget.charge_elements(1, "info")?;
            return Ok(InfoValue::Null);
        }

        if let Ok(value) = value.cast::<PyBool>() {
            budget.charge_elements(1, "info")?;
            return Ok(InfoValue::Bool(value.is_true()));
        }

        if value.is_instance_of::<PyInt>() {
            if let Ok(value) = value.extract::<i64>() {
                budget.charge_elements(1, "info")?;
                return Ok(InfoValue::I64(value));
            }
            if let Ok(value) = value.extract::<u64>() {
                budget.charge_elements(1, "info")?;
                return Ok(InfoValue::U64(value));
            }
        }

        if value.is_instance_of::<PyFloat>() {
            budget.charge_elements(1, "info")?;
            return Ok(InfoValue::F64(value.extract::<f64>()?));
        }

        if value.is_instance_of::<PyString>() {
            let value = value.cast::<PyString>().map_err(|err| {
                GymnasiumError::TypeError(format!("Python info string is invalid: {err}"))
            })?;
            budget.preflight_string(value, "info")?;
            let value = value.to_str().map_err(|err| {
                GymnasiumError::TypeError(format!("Python info string is not valid UTF-8: {err}"))
            })?;
            budget.charge_elements(1, "info")?;
            budget.charge_string_bytes(value.len(), "info")?;
            return Ok(InfoValue::String(value.to_owned()));
        }

        if let Ok(dict) = value.cast::<PyDict>() {
            return Ok(InfoValue::Map(py_dict_to_info(dict, budget)?.into_inner()));
        }

        if let Ok(list) = value.cast::<PyList>() {
            return budget.with_object(value, "info", |budget| {
                budget.charge_elements(list.len(), "info")?;
                list.iter()
                    .map(|item| py_any_to_info_value(&item, budget))
                    .collect::<Result<Vec<_>>>()
                    .map(InfoValue::List)
            });
        }

        if let Ok(tuple) = value.cast::<PyTuple>() {
            return budget.with_object(value, "info", |budget| {
                budget.charge_elements(tuple.len(), "info")?;
                tuple
                    .iter()
                    .map(|item| py_any_to_info_value(&item, budget))
                    .collect::<Result<Vec<_>>>()
                    .map(InfoValue::List)
            });
        }

        if let Some(value) = numpy_info_value(value, budget)? {
            return Ok(value);
        }

        Err(GymnasiumError::TypeError(format!(
            "Unsupported Python info value type: {}",
            value.get_type().name()?
        )))
    }

    /// Gymnasium environments commonly put NumPy scalars and arrays in their info (Taxi's
    /// `action_mask`, MuJoCo's `np.float32` reward terms). A scalar converts as the Python value
    /// its `item()` returns; datetimes and durations are refused, because `item()` turns some of
    /// them into bare integers. An array converts as its `tolist()`, after its shape passes the
    /// element limit, so the list built is bounded before the converted values are charged.
    /// NumPy is looked up among the loaded modules only: if it was never imported, no value can
    /// be a NumPy value.
    fn numpy_info_value(
        value: &Bound<'_, PyAny>,
        budget: &mut PythonConversionBudget,
    ) -> Result<Option<InfoValue>> {
        let py = value.py();
        let modules = py.import("sys")?.getattr("modules")?;
        let Ok(modules) = modules.cast::<PyDict>() else {
            return Ok(None);
        };
        let Some(numpy) = modules.get_item("numpy")? else {
            return Ok(None);
        };
        if value.is_instance(&numpy.getattr("generic")?)? {
            if value.is_instance(&numpy.getattr("datetime64")?)?
                || value.is_instance(&numpy.getattr("timedelta64")?)?
            {
                return Ok(None);
            }
            let item = value.call_method0("item")?;
            if item.is_instance(&numpy.getattr("generic")?)? {
                return Ok(None);
            }
            return budget
                .with_object(value, "info", |budget| py_any_to_info_value(&item, budget))
                .map(Some);
        }
        if value.is_instance(&numpy.getattr("ndarray")?)? {
            let shape = limits::extract_shape(&value.getattr("shape")?, "info", budget)?;
            budget.validate_nested_shape(&shape, "info")?;
            let list = value.call_method0("tolist")?;
            return budget
                .with_object(value, "info", |budget| py_any_to_info_value(&list, budget))
                .map(Some);
        }
        Ok(None)
    }
}
