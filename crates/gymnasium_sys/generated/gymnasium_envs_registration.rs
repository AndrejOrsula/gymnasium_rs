#[allow(
    clippy::all,
    clippy::nursery,
    clippy::pedantic,
    clippy::restriction,
    missing_docs,
    non_camel_case_types,
    non_snake_case,
    non_upper_case_globals,
    rustdoc::all,
    unused
)]
/// Root `__init__` of the gymnasium module setting the `__all__` of gymnasium modules.
pub mod gymnasium {
    #[doc(hidden)]
    pub const PYO3_BINDGEN_GENERATOR_VERSION: &str = "0.6.0";
    #[doc(hidden)]
    pub const PYO3_BINDGEN_MODULE_NAME: &str = "gymnasium";
    #[doc(hidden)]
    pub const PYO3_BINDGEN_INPUT_HASH: &str = "fnv1a64:6db0db302a4d1078";
    /// Registers the internal gym envs then loads the env plugins for module using the entry point.
    pub mod envs {
        #[doc(hidden)]
        pub const PYO3_BINDGEN_GENERATOR_VERSION: &str = "0.6.0";
        #[doc(hidden)]
        pub const PYO3_BINDGEN_MODULE_NAME: &str = "gymnasium.envs";
        #[doc(hidden)]
        pub const PYO3_BINDGEN_INPUT_HASH: &str = "fnv1a64:3ded776e33e38f47";
        /// Functions for registering environments within gymnasium using public functions `make`, `register` and `spec`.
        pub mod registration {
            #[doc(hidden)]
            pub const PYO3_BINDGEN_GENERATOR_VERSION: &str = "0.6.0";
            #[doc(hidden)]
            pub const PYO3_BINDGEN_MODULE_NAME: &str = "gymnasium.envs.registration";
            #[doc(hidden)]
            pub const PYO3_BINDGEN_INPUT_HASH: &str = "fnv1a64:d1d46cacf03989a5";
            pub use super::super::super::gymnasium as gym;
            pub type EnvCreator = ::pyo3::types::PyAny;
            pub type VectorEnvCreator = ::pyo3::types::PyAny;
            /// Python enum mirror for `gymnasium.envs.registration.VectorizeMode`.
            /// All possible vectorization modes used in `make_vec`.
            #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
            pub enum VectorizeMode {
                /// Python enum member `gymnasium.envs.registration.VectorizeMode.ASYNC` with value `'async'`.
                #[doc(alias = "ASYNC")]
                Async,
                /// Python enum member `gymnasium.envs.registration.VectorizeMode.SYNC` with value `'sync'`.
                #[doc(alias = "SYNC")]
                Sync,
                /// Python enum member `gymnasium.envs.registration.VectorizeMode.VECTOR_ENTRY_POINT` with value `'vector_entry_point'`.
                #[doc(alias = "VECTOR_ENTRY_POINT")]
                VectorEntryPoint,
            }
            impl VectorizeMode {
                pub fn as_py_name(self) -> &'static ::core::primitive::str {
                    match self {
                        Self::Async => "ASYNC",
                        Self::Sync => "SYNC",
                        Self::VectorEntryPoint => "VECTOR_ENTRY_POINT",
                    }
                }
                pub fn from_py_name(
                    name: &::core::primitive::str,
                ) -> ::pyo3::PyResult<Self> {
                    match name {
                        "ASYNC" => ::std::result::Result::Ok(Self::Async),
                        "SYNC" => ::std::result::Result::Ok(Self::Sync),
                        "VECTOR_ENTRY_POINT" => {
                            ::std::result::Result::Ok(Self::VectorEntryPoint)
                        }
                        _ => {
                            ::std::result::Result::Err(
                                ::pyo3::exceptions::PyValueError::new_err(
                                    ::std::format!(
                                        "unknown Python enum member '{}.{}'",
                                        "gymnasium.envs.registration.VectorizeMode", name
                                    ),
                                ),
                            )
                        }
                    }
                }
                pub fn into_py_any<'py>(
                    self,
                    py: ::pyo3::marker::Python<'py>,
                ) -> ::pyo3::PyResult<::pyo3::Bound<'py, ::pyo3::types::PyAny>> {
                    let enum_type = ::pyo3::types::PyAnyMethods::getattr(
                        py
                            .import(::pyo3::intern!(py, "gymnasium.envs.registration"))?
                            .as_any(),
                        ::pyo3::intern!(py, "VectorizeMode"),
                    )?;
                    ::pyo3::types::PyAnyMethods::getattr(
                        enum_type.as_any(),
                        self.as_py_name(),
                    )
                }
            }
            #[automatically_derived]
            impl<'py> ::pyo3::FromPyObject<'_, 'py> for VectorizeMode {
                type Error = ::pyo3::PyErr;
                fn extract(
                    obj: ::pyo3::Borrowed<'_, 'py, ::pyo3::types::PyAny>,
                ) -> ::std::result::Result<Self, ::pyo3::PyErr> {
                    let py = obj.py();
                    let expected_type = ::pyo3::types::PyAnyMethods::getattr(
                        py
                            .import(::pyo3::intern!(py, "gymnasium.envs.registration"))?
                            .as_any(),
                        ::pyo3::intern!(py, "VectorizeMode"),
                    )?;
                    if !::pyo3::types::PyAnyMethods::is_instance(
                        obj.as_any(),
                        expected_type.as_any(),
                    )? {
                        return ::std::result::Result::Err(
                            ::pyo3::exceptions::PyTypeError::new_err(
                                ::std::format!(
                                    "expected Python enum member of '{}'",
                                    "gymnasium.envs.registration.VectorizeMode"
                                ),
                            ),
                        );
                    }
                    let name_attr = ::pyo3::types::PyAnyMethods::getattr(
                        obj.as_any(),
                        ::pyo3::intern!(py, "name"),
                    )?;
                    let member_name = ::pyo3::types::PyAnyMethods::extract::<
                        ::std::string::String,
                    >(&name_attr)?;
                    Self::from_py_name(&member_name)
                }
            }
            #[automatically_derived]
            impl<'py> ::pyo3::IntoPyObject<'py> for VectorizeMode {
                type Target = ::pyo3::types::PyAny;
                type Output = ::pyo3::Bound<'py, ::pyo3::types::PyAny>;
                type Error = ::pyo3::PyErr;
                fn into_pyobject(
                    self,
                    py: ::pyo3::marker::Python<'py>,
                ) -> ::std::result::Result<
                    ::pyo3::Bound<'py, ::pyo3::types::PyAny>,
                    ::pyo3::PyErr,
                > {
                    self.into_py_any(py)
                }
            }
            #[automatically_derived]
            impl<'a, 'py> ::pyo3::IntoPyObject<'py> for &'a VectorizeMode {
                type Target = ::pyo3::types::PyAny;
                type Output = ::pyo3::Bound<'py, ::pyo3::types::PyAny>;
                type Error = ::pyo3::PyErr;
                fn into_pyobject(
                    self,
                    py: ::pyo3::marker::Python<'py>,
                ) -> ::std::result::Result<
                    ::pyo3::Bound<'py, ::pyo3::types::PyAny>,
                    ::pyo3::PyErr,
                > {
                    (*self).into_py_any(py)
                }
            }
            /** A specification for creating environments with :meth:`gymnasium.make`.

```text
* **id**: The string used to create the environment with :meth:`gymnasium.make`
* **entry_point**: A string for the environment location, ``(import path):(environment name)`` or a function that creates the environment.
* **reward_threshold**: The reward threshold for completing the environment.
* **nondeterministic**: If the observation of an environment cannot be repeated with the same initial state, random number generator state and actions.
* **max_episode_steps**: The max number of steps that the environment can take before truncation
* **order_enforce**: If to enforce the order of :meth:`gymnasium.Env.reset` before :meth:`gymnasium.Env.step` and :meth:`gymnasium.Env.render` functions
* **disable_env_checker**: If to disable the environment checker wrapper in :meth:`gymnasium.make`, by default False (runs the environment checker)
* **kwargs**: Additional keyword arguments passed to the environment during initialisation
* **additional_wrappers**: A tuple of additional wrappers applied to the environment (WrapperSpec)
* **vector_entry_point**: The location of the vectorized environment to create from

Changelogs:
    v1.0.0 - Autoreset attribute removed
```
*/
            #[derive(Debug)]
            pub struct EnvSpec {
                obj: ::pyo3::Py<::pyo3::types::PyAny>,
            }
            impl EnvSpec {
                pub fn from_py_any(
                    obj: ::pyo3::Bound<'_, ::pyo3::types::PyAny>,
                ) -> ::pyo3::PyResult<Self> {
                    let py = obj.py();
                    let expected_type = ::pyo3::types::PyAnyMethods::getattr(
                        py
                            .import(::pyo3::intern!(py, "gymnasium.envs.registration"))?
                            .as_any(),
                        ::pyo3::intern!(py, "EnvSpec"),
                    )?;
                    if !::pyo3::types::PyAnyMethods::is_instance(
                        obj.as_any(),
                        expected_type.as_any(),
                    )? {
                        return ::std::result::Result::Err(
                            ::pyo3::exceptions::PyTypeError::new_err(
                                ::std::format!(
                                    "expected Python instance of '{}'",
                                    "gymnasium.envs.registration.EnvSpec"
                                ),
                            ),
                        );
                    }
                    ::std::result::Result::Ok(Self { obj: obj.unbind() })
                }
                #[inline]
                pub fn bind<'py>(
                    &self,
                    py: ::pyo3::marker::Python<'py>,
                ) -> &::pyo3::Bound<'py, ::pyo3::types::PyAny> {
                    self.obj.bind(py)
                }
                #[inline]
                pub fn as_any<'py>(
                    &self,
                    py: ::pyo3::marker::Python<'py>,
                ) -> &::pyo3::Bound<'py, ::pyo3::types::PyAny> {
                    self.bind(py)
                }
                #[inline]
                pub fn clone_ref(&self, py: ::pyo3::marker::Python<'_>) -> Self {
                    Self {
                        obj: self.obj.clone_ref(py),
                    }
                }
                #[inline]
                pub fn into_py_any(self) -> ::pyo3::Py<::pyo3::types::PyAny> {
                    self.obj
                }
            }
            #[automatically_derived]
            impl<'py> ::pyo3::FromPyObject<'_, 'py> for EnvSpec {
                type Error = ::pyo3::PyErr;
                fn extract(
                    obj: ::pyo3::Borrowed<'_, 'py, ::pyo3::types::PyAny>,
                ) -> ::std::result::Result<Self, Self::Error> {
                    Self::from_py_any(obj.to_owned())
                }
            }
            #[automatically_derived]
            impl<'py> ::pyo3::IntoPyObject<'py> for EnvSpec {
                type Target = ::pyo3::types::PyAny;
                type Output = ::pyo3::Bound<'py, Self::Target>;
                type Error = ::std::convert::Infallible;
                fn into_pyobject(
                    self,
                    py: ::pyo3::marker::Python<'py>,
                ) -> ::std::result::Result<Self::Output, Self::Error> {
                    ::std::result::Result::Ok(self.obj.into_bound(py))
                }
            }
            #[automatically_derived]
            impl<'a, 'py> ::pyo3::IntoPyObject<'py> for &'a EnvSpec {
                type Target = ::pyo3::types::PyAny;
                type Output = ::pyo3::Borrowed<'a, 'py, Self::Target>;
                type Error = ::std::convert::Infallible;
                fn into_pyobject(
                    self,
                    py: ::pyo3::marker::Python<'py>,
                ) -> ::std::result::Result<Self::Output, Self::Error> {
                    ::std::result::Result::Ok(self.obj.bind_borrowed(py))
                }
            }
            impl EnvSpec {
                pub fn new<'py>(
                    py: ::pyo3::marker::Python<'py>,
                    p_id: &::core::primitive::str,
                    p_entry_point: impl ::pyo3::IntoPyObject<'py>,
                    p_reward_threshold: ::std::option::Option<::core::primitive::f64>,
                    p_nondeterministic: ::core::primitive::bool,
                    p_max_episode_steps: ::std::option::Option<::core::primitive::i64>,
                    p_order_enforce: ::core::primitive::bool,
                    p_disable_env_checker: ::core::primitive::bool,
                    p_kwargs: impl ::pyo3::types::IntoPyDict<'py>,
                    p_additional_wrappers: &::pyo3::Bound<'py, ::pyo3::types::PyTuple>,
                    p_vector_entry_point: impl ::pyo3::IntoPyObject<'py>,
                ) -> ::pyo3::PyResult<Self> {
                    let p_kwargs = ::pyo3::types::IntoPyDict::into_py_dict(
                        p_kwargs,
                        py,
                    )?;
                    ::std::result::Result::Ok(
                        ::pyo3::types::PyAnyMethods::extract(
                            &::pyo3::types::PyAnyMethods::call1(
                                ::pyo3::types::PyAnyMethods::getattr(
                                        py
                                            .import(::pyo3::intern!(py, "gymnasium.envs.registration"))?
                                            .as_any(),
                                        ::pyo3::intern!(py, "EnvSpec"),
                                    )?
                                    .as_any(),
                                ::pyo3::types::PyTuple::new(
                                    py,
                                    [
                                        ::pyo3::IntoPyObjectExt::into_bound_py_any(p_id, py)?,
                                        ::pyo3::IntoPyObjectExt::into_bound_py_any(
                                            p_entry_point,
                                            py,
                                        )?,
                                        ::pyo3::IntoPyObjectExt::into_bound_py_any(
                                            p_reward_threshold,
                                            py,
                                        )?,
                                        ::pyo3::IntoPyObjectExt::into_bound_py_any(
                                            p_nondeterministic,
                                            py,
                                        )?,
                                        ::pyo3::IntoPyObjectExt::into_bound_py_any(
                                            p_max_episode_steps,
                                            py,
                                        )?,
                                        ::pyo3::IntoPyObjectExt::into_bound_py_any(
                                            p_order_enforce,
                                            py,
                                        )?,
                                        ::pyo3::IntoPyObjectExt::into_bound_py_any(
                                            p_disable_env_checker,
                                            py,
                                        )?,
                                        ::pyo3::IntoPyObjectExt::into_bound_py_any(p_kwargs, py)?,
                                        ::pyo3::IntoPyObjectExt::into_bound_py_any(
                                            p_additional_wrappers,
                                            py,
                                        )?,
                                        ::pyo3::IntoPyObjectExt::into_bound_py_any(
                                            p_vector_entry_point,
                                            py,
                                        )?,
                                    ],
                                )?,
                            )?,
                        )?,
                    )
                }
                /** Converts a JSON string into a specification stack.

```text
Args:
    json_env_spec: A JSON string representing the env specification.

Returns:
    An environment spec
```
*/
                pub fn from_json(
                    py: ::pyo3::marker::Python<'_>,
                    p_json_env_spec: &::core::primitive::str,
                ) -> ::pyo3::PyResult<EnvSpec> {
                    ::std::result::Result::Ok(
                        ::pyo3::types::PyAnyMethods::extract(
                            &::pyo3::types::PyAnyMethods::call_method1(
                                ::pyo3::types::PyAnyMethods::getattr(
                                        py
                                            .import(::pyo3::intern!(py, "gymnasium.envs.registration"))?
                                            .as_any(),
                                        ::pyo3::intern!(py, "EnvSpec"),
                                    )?
                                    .as_any(),
                                ::pyo3::intern!(py, "from_json"),
                                ::pyo3::types::PyTuple::new(
                                    py,
                                    [
                                        ::pyo3::IntoPyObjectExt::into_bound_py_any(
                                            p_json_env_spec,
                                            py,
                                        )?,
                                    ],
                                )?,
                            )?,
                        )?,
                    )
                }
            }
            /// These methods are defined on the owning Python object wrapper.
            #[doc(alias = "EnvSpec")]
            pub trait EnvSpecMethods {
                fn make<'py>(
                    &self,
                    py: ::pyo3::marker::Python<'py>,
                    p_kwargs: ::std::option::Option<
                        ::pyo3::Bound<'py, ::pyo3::types::PyDict>,
                    >,
                ) -> ::pyo3::PyResult<::pyo3::Bound<'py, ::pyo3::types::PyAny>>;
                fn pprint(
                    &self,
                    py: ::pyo3::marker::Python<'_>,
                    p_disable_print: ::core::primitive::bool,
                    p_include_entry_points: ::core::primitive::bool,
                    p_print_all: ::core::primitive::bool,
                ) -> ::pyo3::PyResult<::std::option::Option<::std::string::String>>;
                fn to_json(
                    &self,
                    py: ::pyo3::marker::Python<'_>,
                ) -> ::pyo3::PyResult<::std::string::String>;
                fn disable_env_checker(
                    &self,
                    py: ::pyo3::marker::Python<'_>,
                ) -> ::pyo3::PyResult<::core::primitive::bool>;
                fn set_disable_env_checker(
                    &self,
                    py: ::pyo3::marker::Python<'_>,
                    p_value: ::core::primitive::bool,
                ) -> ::pyo3::PyResult<()>;
                fn entry_point<'py>(
                    &self,
                    py: ::pyo3::marker::Python<'py>,
                ) -> ::pyo3::PyResult<::pyo3::Bound<'py, ::pyo3::types::PyAny>>;
                fn set_entry_point<'py>(
                    &self,
                    py: ::pyo3::marker::Python<'py>,
                    p_value: impl ::pyo3::IntoPyObject<'py>,
                ) -> ::pyo3::PyResult<()>
                where
                    Self: ::core::marker::Sized;
                fn max_episode_steps(
                    &self,
                    py: ::pyo3::marker::Python<'_>,
                ) -> ::pyo3::PyResult<::std::option::Option<::core::primitive::i64>>;
                fn set_max_episode_steps(
                    &self,
                    py: ::pyo3::marker::Python<'_>,
                    p_value: ::std::option::Option<::core::primitive::i64>,
                ) -> ::pyo3::PyResult<()>;
                fn nondeterministic(
                    &self,
                    py: ::pyo3::marker::Python<'_>,
                ) -> ::pyo3::PyResult<::core::primitive::bool>;
                fn set_nondeterministic(
                    &self,
                    py: ::pyo3::marker::Python<'_>,
                    p_value: ::core::primitive::bool,
                ) -> ::pyo3::PyResult<()>;
                fn order_enforce(
                    &self,
                    py: ::pyo3::marker::Python<'_>,
                ) -> ::pyo3::PyResult<::core::primitive::bool>;
                fn set_order_enforce(
                    &self,
                    py: ::pyo3::marker::Python<'_>,
                    p_value: ::core::primitive::bool,
                ) -> ::pyo3::PyResult<()>;
                fn reward_threshold(
                    &self,
                    py: ::pyo3::marker::Python<'_>,
                ) -> ::pyo3::PyResult<::std::option::Option<::core::primitive::f64>>;
                fn set_reward_threshold(
                    &self,
                    py: ::pyo3::marker::Python<'_>,
                    p_value: ::std::option::Option<::core::primitive::f64>,
                ) -> ::pyo3::PyResult<()>;
                fn vector_entry_point<'py>(
                    &self,
                    py: ::pyo3::marker::Python<'py>,
                ) -> ::pyo3::PyResult<::pyo3::Bound<'py, ::pyo3::types::PyAny>>;
                fn set_vector_entry_point<'py>(
                    &self,
                    py: ::pyo3::marker::Python<'py>,
                    p_value: impl ::pyo3::IntoPyObject<'py>,
                ) -> ::pyo3::PyResult<()>
                where
                    Self: ::core::marker::Sized;
                fn id(
                    &self,
                    py: ::pyo3::marker::Python<'_>,
                ) -> ::pyo3::PyResult<::std::string::String>;
                fn set_id(
                    &self,
                    py: ::pyo3::marker::Python<'_>,
                    p_value: &::core::primitive::str,
                ) -> ::pyo3::PyResult<()>;
                fn kwargs<'py>(
                    &self,
                    py: ::pyo3::marker::Python<'py>,
                ) -> ::pyo3::PyResult<::pyo3::Bound<'py, ::pyo3::types::PyDict>>;
                fn set_kwargs<'py>(
                    &self,
                    py: ::pyo3::marker::Python<'py>,
                    p_value: impl ::pyo3::types::IntoPyDict<'py>,
                ) -> ::pyo3::PyResult<()>
                where
                    Self: ::core::marker::Sized;
                fn namespace(
                    &self,
                    py: ::pyo3::marker::Python<'_>,
                ) -> ::pyo3::PyResult<::std::option::Option<::std::string::String>>;
                fn set_namespace(
                    &self,
                    py: ::pyo3::marker::Python<'_>,
                    p_value: ::std::option::Option<::std::string::String>,
                ) -> ::pyo3::PyResult<()>;
                fn name(
                    &self,
                    py: ::pyo3::marker::Python<'_>,
                ) -> ::pyo3::PyResult<::std::string::String>;
                fn set_name(
                    &self,
                    py: ::pyo3::marker::Python<'_>,
                    p_value: &::core::primitive::str,
                ) -> ::pyo3::PyResult<()>;
                fn version(
                    &self,
                    py: ::pyo3::marker::Python<'_>,
                ) -> ::pyo3::PyResult<::std::option::Option<::core::primitive::i64>>;
                fn set_version(
                    &self,
                    py: ::pyo3::marker::Python<'_>,
                    p_value: ::std::option::Option<::core::primitive::i64>,
                ) -> ::pyo3::PyResult<()>;
                fn additional_wrappers<'py>(
                    &self,
                    py: ::pyo3::marker::Python<'py>,
                ) -> ::pyo3::PyResult<::pyo3::Bound<'py, ::pyo3::types::PyTuple>>;
                fn set_additional_wrappers<'py>(
                    &self,
                    py: ::pyo3::marker::Python<'py>,
                    p_value: &::pyo3::Bound<'py, ::pyo3::types::PyTuple>,
                ) -> ::pyo3::PyResult<()>;
            }
            #[automatically_derived]
            impl EnvSpecMethods for EnvSpec {
                /// Calls `make` using the environment spec and any keyword arguments.
                fn make<'py>(
                    &self,
                    py: ::pyo3::marker::Python<'py>,
                    p_kwargs: ::std::option::Option<
                        ::pyo3::Bound<'py, ::pyo3::types::PyDict>,
                    >,
                ) -> ::pyo3::PyResult<::pyo3::Bound<'py, ::pyo3::types::PyAny>> {
                    let p_kwargs = if let ::core::option::Option::Some(p_kwargs) = p_kwargs {
                        ::pyo3::types::IntoPyDict::into_py_dict(p_kwargs, py)?
                    } else {
                        ::pyo3::types::PyDict::new(py)
                    };
                    ::std::result::Result::Ok(
                        ::pyo3::types::PyAnyMethods::extract(
                            &::pyo3::types::PyAnyMethods::call_method(
                                self.bind(py),
                                ::pyo3::intern!(py, "make"),
                                (),
                                ::core::option::Option::Some(&p_kwargs),
                            )?,
                        )?,
                    )
                }
                /** Pretty prints the environment spec.

```text
Args:
    disable_print: If to disable print and return the output
    include_entry_points: If to include the entry_points in the output
    print_all: If to print all information, including variables with default values

Returns:
    If ``disable_print is True`` a string otherwise ``None``
```
*/
                fn pprint(
                    &self,
                    py: ::pyo3::marker::Python<'_>,
                    p_disable_print: ::core::primitive::bool,
                    p_include_entry_points: ::core::primitive::bool,
                    p_print_all: ::core::primitive::bool,
                ) -> ::pyo3::PyResult<::std::option::Option<::std::string::String>> {
                    ::std::result::Result::Ok(
                        ::pyo3::types::PyAnyMethods::extract(
                            &::pyo3::types::PyAnyMethods::call_method1(
                                self.bind(py),
                                ::pyo3::intern!(py, "pprint"),
                                ::pyo3::types::PyTuple::new(
                                    py,
                                    [
                                        ::pyo3::IntoPyObjectExt::into_bound_py_any(
                                            p_disable_print,
                                            py,
                                        )?,
                                        ::pyo3::IntoPyObjectExt::into_bound_py_any(
                                            p_include_entry_points,
                                            py,
                                        )?,
                                        ::pyo3::IntoPyObjectExt::into_bound_py_any(p_print_all, py)?,
                                    ],
                                )?,
                            )?,
                        )?,
                    )
                }
                /** Converts the environment spec into a json compatible string.

```text
Returns:
    A jsonifyied string for the environment spec
```
*/
                fn to_json(
                    &self,
                    py: ::pyo3::marker::Python<'_>,
                ) -> ::pyo3::PyResult<::std::string::String> {
                    ::std::result::Result::Ok(
                        ::pyo3::types::PyAnyMethods::extract(
                            &::pyo3::types::PyAnyMethods::call_method0(
                                self.bind(py),
                                ::pyo3::intern!(py, "to_json"),
                            )?,
                        )?,
                    )
                }
                fn disable_env_checker(
                    &self,
                    py: ::pyo3::marker::Python<'_>,
                ) -> ::pyo3::PyResult<::core::primitive::bool> {
                    ::std::result::Result::Ok(
                        ::pyo3::types::PyAnyMethods::extract(
                            &::pyo3::types::PyAnyMethods::getattr(
                                self.bind(py),
                                ::pyo3::intern!(py, "disable_env_checker"),
                            )?,
                        )?,
                    )
                }
                fn set_disable_env_checker(
                    &self,
                    py: ::pyo3::marker::Python<'_>,
                    p_value: ::core::primitive::bool,
                ) -> ::pyo3::PyResult<()> {
                    ::pyo3::types::PyAnyMethods::setattr(
                        self.bind(py),
                        ::pyo3::intern!(py, "disable_env_checker"),
                        p_value,
                    )
                }
                fn entry_point<'py>(
                    &self,
                    py: ::pyo3::marker::Python<'py>,
                ) -> ::pyo3::PyResult<::pyo3::Bound<'py, ::pyo3::types::PyAny>> {
                    ::std::result::Result::Ok(
                        ::pyo3::types::PyAnyMethods::extract(
                            &::pyo3::types::PyAnyMethods::getattr(
                                self.bind(py),
                                ::pyo3::intern!(py, "entry_point"),
                            )?,
                        )?,
                    )
                }
                fn set_entry_point<'py>(
                    &self,
                    py: ::pyo3::marker::Python<'py>,
                    p_value: impl ::pyo3::IntoPyObject<'py>,
                ) -> ::pyo3::PyResult<()>
                where
                    Self: ::core::marker::Sized,
                {
                    ::pyo3::types::PyAnyMethods::setattr(
                        self.bind(py),
                        ::pyo3::intern!(py, "entry_point"),
                        p_value,
                    )
                }
                fn max_episode_steps(
                    &self,
                    py: ::pyo3::marker::Python<'_>,
                ) -> ::pyo3::PyResult<::std::option::Option<::core::primitive::i64>> {
                    ::std::result::Result::Ok(
                        ::pyo3::types::PyAnyMethods::extract(
                            &::pyo3::types::PyAnyMethods::getattr(
                                self.bind(py),
                                ::pyo3::intern!(py, "max_episode_steps"),
                            )?,
                        )?,
                    )
                }
                fn set_max_episode_steps(
                    &self,
                    py: ::pyo3::marker::Python<'_>,
                    p_value: ::std::option::Option<::core::primitive::i64>,
                ) -> ::pyo3::PyResult<()> {
                    ::pyo3::types::PyAnyMethods::setattr(
                        self.bind(py),
                        ::pyo3::intern!(py, "max_episode_steps"),
                        p_value,
                    )
                }
                fn nondeterministic(
                    &self,
                    py: ::pyo3::marker::Python<'_>,
                ) -> ::pyo3::PyResult<::core::primitive::bool> {
                    ::std::result::Result::Ok(
                        ::pyo3::types::PyAnyMethods::extract(
                            &::pyo3::types::PyAnyMethods::getattr(
                                self.bind(py),
                                ::pyo3::intern!(py, "nondeterministic"),
                            )?,
                        )?,
                    )
                }
                fn set_nondeterministic(
                    &self,
                    py: ::pyo3::marker::Python<'_>,
                    p_value: ::core::primitive::bool,
                ) -> ::pyo3::PyResult<()> {
                    ::pyo3::types::PyAnyMethods::setattr(
                        self.bind(py),
                        ::pyo3::intern!(py, "nondeterministic"),
                        p_value,
                    )
                }
                fn order_enforce(
                    &self,
                    py: ::pyo3::marker::Python<'_>,
                ) -> ::pyo3::PyResult<::core::primitive::bool> {
                    ::std::result::Result::Ok(
                        ::pyo3::types::PyAnyMethods::extract(
                            &::pyo3::types::PyAnyMethods::getattr(
                                self.bind(py),
                                ::pyo3::intern!(py, "order_enforce"),
                            )?,
                        )?,
                    )
                }
                fn set_order_enforce(
                    &self,
                    py: ::pyo3::marker::Python<'_>,
                    p_value: ::core::primitive::bool,
                ) -> ::pyo3::PyResult<()> {
                    ::pyo3::types::PyAnyMethods::setattr(
                        self.bind(py),
                        ::pyo3::intern!(py, "order_enforce"),
                        p_value,
                    )
                }
                fn reward_threshold(
                    &self,
                    py: ::pyo3::marker::Python<'_>,
                ) -> ::pyo3::PyResult<::std::option::Option<::core::primitive::f64>> {
                    ::std::result::Result::Ok(
                        ::pyo3::types::PyAnyMethods::extract(
                            &::pyo3::types::PyAnyMethods::getattr(
                                self.bind(py),
                                ::pyo3::intern!(py, "reward_threshold"),
                            )?,
                        )?,
                    )
                }
                fn set_reward_threshold(
                    &self,
                    py: ::pyo3::marker::Python<'_>,
                    p_value: ::std::option::Option<::core::primitive::f64>,
                ) -> ::pyo3::PyResult<()> {
                    ::pyo3::types::PyAnyMethods::setattr(
                        self.bind(py),
                        ::pyo3::intern!(py, "reward_threshold"),
                        p_value,
                    )
                }
                fn vector_entry_point<'py>(
                    &self,
                    py: ::pyo3::marker::Python<'py>,
                ) -> ::pyo3::PyResult<::pyo3::Bound<'py, ::pyo3::types::PyAny>> {
                    ::std::result::Result::Ok(
                        ::pyo3::types::PyAnyMethods::extract(
                            &::pyo3::types::PyAnyMethods::getattr(
                                self.bind(py),
                                ::pyo3::intern!(py, "vector_entry_point"),
                            )?,
                        )?,
                    )
                }
                fn set_vector_entry_point<'py>(
                    &self,
                    py: ::pyo3::marker::Python<'py>,
                    p_value: impl ::pyo3::IntoPyObject<'py>,
                ) -> ::pyo3::PyResult<()>
                where
                    Self: ::core::marker::Sized,
                {
                    ::pyo3::types::PyAnyMethods::setattr(
                        self.bind(py),
                        ::pyo3::intern!(py, "vector_entry_point"),
                        p_value,
                    )
                }
                fn id(
                    &self,
                    py: ::pyo3::marker::Python<'_>,
                ) -> ::pyo3::PyResult<::std::string::String> {
                    ::std::result::Result::Ok(
                        ::pyo3::types::PyAnyMethods::extract(
                            &::pyo3::types::PyAnyMethods::getattr(
                                self.bind(py),
                                ::pyo3::intern!(py, "id"),
                            )?,
                        )?,
                    )
                }
                fn set_id(
                    &self,
                    py: ::pyo3::marker::Python<'_>,
                    p_value: &::core::primitive::str,
                ) -> ::pyo3::PyResult<()> {
                    ::pyo3::types::PyAnyMethods::setattr(
                        self.bind(py),
                        ::pyo3::intern!(py, "id"),
                        p_value,
                    )
                }
                fn kwargs<'py>(
                    &self,
                    py: ::pyo3::marker::Python<'py>,
                ) -> ::pyo3::PyResult<::pyo3::Bound<'py, ::pyo3::types::PyDict>> {
                    ::std::result::Result::Ok(
                        ::pyo3::types::PyAnyMethods::extract(
                            &::pyo3::types::PyAnyMethods::getattr(
                                self.bind(py),
                                ::pyo3::intern!(py, "kwargs"),
                            )?,
                        )?,
                    )
                }
                fn set_kwargs<'py>(
                    &self,
                    py: ::pyo3::marker::Python<'py>,
                    p_value: impl ::pyo3::types::IntoPyDict<'py>,
                ) -> ::pyo3::PyResult<()>
                where
                    Self: ::core::marker::Sized,
                {
                    let p_value = ::pyo3::types::IntoPyDict::into_py_dict(p_value, py)?;
                    ::pyo3::types::PyAnyMethods::setattr(
                        self.bind(py),
                        ::pyo3::intern!(py, "kwargs"),
                        p_value,
                    )
                }
                fn namespace(
                    &self,
                    py: ::pyo3::marker::Python<'_>,
                ) -> ::pyo3::PyResult<::std::option::Option<::std::string::String>> {
                    ::std::result::Result::Ok(
                        ::pyo3::types::PyAnyMethods::extract(
                            &::pyo3::types::PyAnyMethods::getattr(
                                self.bind(py),
                                ::pyo3::intern!(py, "namespace"),
                            )?,
                        )?,
                    )
                }
                fn set_namespace(
                    &self,
                    py: ::pyo3::marker::Python<'_>,
                    p_value: ::std::option::Option<::std::string::String>,
                ) -> ::pyo3::PyResult<()> {
                    ::pyo3::types::PyAnyMethods::setattr(
                        self.bind(py),
                        ::pyo3::intern!(py, "namespace"),
                        p_value,
                    )
                }
                fn name(
                    &self,
                    py: ::pyo3::marker::Python<'_>,
                ) -> ::pyo3::PyResult<::std::string::String> {
                    ::std::result::Result::Ok(
                        ::pyo3::types::PyAnyMethods::extract(
                            &::pyo3::types::PyAnyMethods::getattr(
                                self.bind(py),
                                ::pyo3::intern!(py, "name"),
                            )?,
                        )?,
                    )
                }
                fn set_name(
                    &self,
                    py: ::pyo3::marker::Python<'_>,
                    p_value: &::core::primitive::str,
                ) -> ::pyo3::PyResult<()> {
                    ::pyo3::types::PyAnyMethods::setattr(
                        self.bind(py),
                        ::pyo3::intern!(py, "name"),
                        p_value,
                    )
                }
                fn version(
                    &self,
                    py: ::pyo3::marker::Python<'_>,
                ) -> ::pyo3::PyResult<::std::option::Option<::core::primitive::i64>> {
                    ::std::result::Result::Ok(
                        ::pyo3::types::PyAnyMethods::extract(
                            &::pyo3::types::PyAnyMethods::getattr(
                                self.bind(py),
                                ::pyo3::intern!(py, "version"),
                            )?,
                        )?,
                    )
                }
                fn set_version(
                    &self,
                    py: ::pyo3::marker::Python<'_>,
                    p_value: ::std::option::Option<::core::primitive::i64>,
                ) -> ::pyo3::PyResult<()> {
                    ::pyo3::types::PyAnyMethods::setattr(
                        self.bind(py),
                        ::pyo3::intern!(py, "version"),
                        p_value,
                    )
                }
                fn additional_wrappers<'py>(
                    &self,
                    py: ::pyo3::marker::Python<'py>,
                ) -> ::pyo3::PyResult<::pyo3::Bound<'py, ::pyo3::types::PyTuple>> {
                    ::std::result::Result::Ok(
                        ::pyo3::types::PyAnyMethods::extract(
                            &::pyo3::types::PyAnyMethods::getattr(
                                self.bind(py),
                                ::pyo3::intern!(py, "additional_wrappers"),
                            )?,
                        )?,
                    )
                }
                fn set_additional_wrappers<'py>(
                    &self,
                    py: ::pyo3::marker::Python<'py>,
                    p_value: &::pyo3::Bound<'py, ::pyo3::types::PyTuple>,
                ) -> ::pyo3::PyResult<()> {
                    ::pyo3::types::PyAnyMethods::setattr(
                        self.bind(py),
                        ::pyo3::intern!(py, "additional_wrappers"),
                        p_value,
                    )
                }
            }
            /** A specification for recording wrapper configs.

```text
* name: The name of the wrapper.
* entry_point: The location of the wrapper to create from.
* kwargs: Additional keyword arguments passed to the wrapper. If the wrapper doesn't inherit from EzPickle then this is ``None``
```
*/
            #[derive(Debug)]
            pub struct WrapperSpec {
                obj: ::pyo3::Py<::pyo3::types::PyAny>,
            }
            impl WrapperSpec {
                pub fn from_py_any(
                    obj: ::pyo3::Bound<'_, ::pyo3::types::PyAny>,
                ) -> ::pyo3::PyResult<Self> {
                    let py = obj.py();
                    let expected_type = ::pyo3::types::PyAnyMethods::getattr(
                        py
                            .import(::pyo3::intern!(py, "gymnasium.envs.registration"))?
                            .as_any(),
                        ::pyo3::intern!(py, "WrapperSpec"),
                    )?;
                    if !::pyo3::types::PyAnyMethods::is_instance(
                        obj.as_any(),
                        expected_type.as_any(),
                    )? {
                        return ::std::result::Result::Err(
                            ::pyo3::exceptions::PyTypeError::new_err(
                                ::std::format!(
                                    "expected Python instance of '{}'",
                                    "gymnasium.envs.registration.WrapperSpec"
                                ),
                            ),
                        );
                    }
                    ::std::result::Result::Ok(Self { obj: obj.unbind() })
                }
                #[inline]
                pub fn bind<'py>(
                    &self,
                    py: ::pyo3::marker::Python<'py>,
                ) -> &::pyo3::Bound<'py, ::pyo3::types::PyAny> {
                    self.obj.bind(py)
                }
                #[inline]
                pub fn as_any<'py>(
                    &self,
                    py: ::pyo3::marker::Python<'py>,
                ) -> &::pyo3::Bound<'py, ::pyo3::types::PyAny> {
                    self.bind(py)
                }
                #[inline]
                pub fn clone_ref(&self, py: ::pyo3::marker::Python<'_>) -> Self {
                    Self {
                        obj: self.obj.clone_ref(py),
                    }
                }
                #[inline]
                pub fn into_py_any(self) -> ::pyo3::Py<::pyo3::types::PyAny> {
                    self.obj
                }
            }
            #[automatically_derived]
            impl<'py> ::pyo3::FromPyObject<'_, 'py> for WrapperSpec {
                type Error = ::pyo3::PyErr;
                fn extract(
                    obj: ::pyo3::Borrowed<'_, 'py, ::pyo3::types::PyAny>,
                ) -> ::std::result::Result<Self, Self::Error> {
                    Self::from_py_any(obj.to_owned())
                }
            }
            #[automatically_derived]
            impl<'py> ::pyo3::IntoPyObject<'py> for WrapperSpec {
                type Target = ::pyo3::types::PyAny;
                type Output = ::pyo3::Bound<'py, Self::Target>;
                type Error = ::std::convert::Infallible;
                fn into_pyobject(
                    self,
                    py: ::pyo3::marker::Python<'py>,
                ) -> ::std::result::Result<Self::Output, Self::Error> {
                    ::std::result::Result::Ok(self.obj.into_bound(py))
                }
            }
            #[automatically_derived]
            impl<'a, 'py> ::pyo3::IntoPyObject<'py> for &'a WrapperSpec {
                type Target = ::pyo3::types::PyAny;
                type Output = ::pyo3::Borrowed<'a, 'py, Self::Target>;
                type Error = ::std::convert::Infallible;
                fn into_pyobject(
                    self,
                    py: ::pyo3::marker::Python<'py>,
                ) -> ::std::result::Result<Self::Output, Self::Error> {
                    ::std::result::Result::Ok(self.obj.bind_borrowed(py))
                }
            }
            impl WrapperSpec {
                pub fn new<'py>(
                    py: ::pyo3::marker::Python<'py>,
                    p_name: &::core::primitive::str,
                    p_entry_point: &::core::primitive::str,
                    p_kwargs: ::std::option::Option<
                        ::pyo3::Bound<'py, ::pyo3::types::PyDict>,
                    >,
                ) -> ::pyo3::PyResult<Self> {
                    let p_kwargs = p_kwargs
                        .map(|p_kwargs| ::pyo3::types::IntoPyDict::into_py_dict(
                            p_kwargs,
                            py,
                        ))
                        .transpose()?;
                    ::std::result::Result::Ok(
                        ::pyo3::types::PyAnyMethods::extract(
                            &::pyo3::types::PyAnyMethods::call1(
                                ::pyo3::types::PyAnyMethods::getattr(
                                        py
                                            .import(::pyo3::intern!(py, "gymnasium.envs.registration"))?
                                            .as_any(),
                                        ::pyo3::intern!(py, "WrapperSpec"),
                                    )?
                                    .as_any(),
                                ::pyo3::types::PyTuple::new(
                                    py,
                                    [
                                        ::pyo3::IntoPyObjectExt::into_bound_py_any(p_name, py)?,
                                        ::pyo3::IntoPyObjectExt::into_bound_py_any(
                                            p_entry_point,
                                            py,
                                        )?,
                                        ::pyo3::IntoPyObjectExt::into_bound_py_any(p_kwargs, py)?,
                                    ],
                                )?,
                            )?,
                        )?,
                    )
                }
            }
            /// These methods are defined on the owning Python object wrapper.
            #[doc(alias = "WrapperSpec")]
            pub trait WrapperSpecMethods {
                fn name(
                    &self,
                    py: ::pyo3::marker::Python<'_>,
                ) -> ::pyo3::PyResult<::std::string::String>;
                fn set_name(
                    &self,
                    py: ::pyo3::marker::Python<'_>,
                    p_value: &::core::primitive::str,
                ) -> ::pyo3::PyResult<()>;
                fn entry_point(
                    &self,
                    py: ::pyo3::marker::Python<'_>,
                ) -> ::pyo3::PyResult<::std::string::String>;
                fn set_entry_point(
                    &self,
                    py: ::pyo3::marker::Python<'_>,
                    p_value: &::core::primitive::str,
                ) -> ::pyo3::PyResult<()>;
                fn kwargs<'py>(
                    &self,
                    py: ::pyo3::marker::Python<'py>,
                ) -> ::pyo3::PyResult<
                    ::std::option::Option<::pyo3::Bound<'py, ::pyo3::types::PyDict>>,
                >;
                fn set_kwargs<'py>(
                    &self,
                    py: ::pyo3::marker::Python<'py>,
                    p_value: ::std::option::Option<
                        ::pyo3::Bound<'py, ::pyo3::types::PyDict>,
                    >,
                ) -> ::pyo3::PyResult<()>;
            }
            #[automatically_derived]
            impl WrapperSpecMethods for WrapperSpec {
                fn name(
                    &self,
                    py: ::pyo3::marker::Python<'_>,
                ) -> ::pyo3::PyResult<::std::string::String> {
                    ::std::result::Result::Ok(
                        ::pyo3::types::PyAnyMethods::extract(
                            &::pyo3::types::PyAnyMethods::getattr(
                                self.bind(py),
                                ::pyo3::intern!(py, "name"),
                            )?,
                        )?,
                    )
                }
                fn set_name(
                    &self,
                    py: ::pyo3::marker::Python<'_>,
                    p_value: &::core::primitive::str,
                ) -> ::pyo3::PyResult<()> {
                    ::pyo3::types::PyAnyMethods::setattr(
                        self.bind(py),
                        ::pyo3::intern!(py, "name"),
                        p_value,
                    )
                }
                fn entry_point(
                    &self,
                    py: ::pyo3::marker::Python<'_>,
                ) -> ::pyo3::PyResult<::std::string::String> {
                    ::std::result::Result::Ok(
                        ::pyo3::types::PyAnyMethods::extract(
                            &::pyo3::types::PyAnyMethods::getattr(
                                self.bind(py),
                                ::pyo3::intern!(py, "entry_point"),
                            )?,
                        )?,
                    )
                }
                fn set_entry_point(
                    &self,
                    py: ::pyo3::marker::Python<'_>,
                    p_value: &::core::primitive::str,
                ) -> ::pyo3::PyResult<()> {
                    ::pyo3::types::PyAnyMethods::setattr(
                        self.bind(py),
                        ::pyo3::intern!(py, "entry_point"),
                        p_value,
                    )
                }
                fn kwargs<'py>(
                    &self,
                    py: ::pyo3::marker::Python<'py>,
                ) -> ::pyo3::PyResult<
                    ::std::option::Option<::pyo3::Bound<'py, ::pyo3::types::PyDict>>,
                > {
                    ::std::result::Result::Ok(
                        ::pyo3::types::PyAnyMethods::extract(
                            &::pyo3::types::PyAnyMethods::getattr(
                                self.bind(py),
                                ::pyo3::intern!(py, "kwargs"),
                            )?,
                        )?,
                    )
                }
                fn set_kwargs<'py>(
                    &self,
                    py: ::pyo3::marker::Python<'py>,
                    p_value: ::std::option::Option<
                        ::pyo3::Bound<'py, ::pyo3::types::PyDict>,
                    >,
                ) -> ::pyo3::PyResult<()> {
                    let p_value = p_value
                        .map(|p_value| ::pyo3::types::IntoPyDict::into_py_dict(
                            p_value,
                            py,
                        ))
                        .transpose()?;
                    ::pyo3::types::PyAnyMethods::setattr(
                        self.bind(py),
                        ::pyo3::intern!(py, "kwargs"),
                        p_value,
                    )
                }
            }
            /** Finds the highest registered version of the environment given the namespace and name in the registry.

```text
Args:
    ns: The environment namespace
    name: The environment name (id)

Returns:
    The highest version of an environment with matching namespace and name, otherwise ``None`` is returned.
```
*/
            pub fn find_highest_version(
                py: ::pyo3::marker::Python<'_>,
                p_ns: ::std::option::Option<::std::string::String>,
                p_name: &::core::primitive::str,
            ) -> ::pyo3::PyResult<::std::option::Option<::core::primitive::i64>> {
                ::std::result::Result::Ok(
                    ::pyo3::types::PyAnyMethods::extract(
                        &::pyo3::types::PyAnyMethods::call_method1(
                            ::pyo3::types::PyAnyMethods::getattr(
                                    py.import(::pyo3::intern!(py, "gymnasium.envs"))?.as_any(),
                                    ::pyo3::intern!(py, "registration"),
                                )?
                                .as_any(),
                            ::pyo3::intern!(py, "find_highest_version"),
                            ::pyo3::types::PyTuple::new(
                                py,
                                [
                                    ::pyo3::IntoPyObjectExt::into_bound_py_any(p_ns, py)?,
                                    ::pyo3::IntoPyObjectExt::into_bound_py_any(p_name, py)?,
                                ],
                            )?,
                        )?,
                    )?,
                )
            }
            /** Get the full env ID given a name and (optional) version and namespace. Inverse of :meth:`parse_env_id`.

```text
Args:
    ns: The environment namespace
    name: The environment name
    version: The environment version

Returns:
    The environment id
```
*/
            pub fn get_env_id(
                py: ::pyo3::marker::Python<'_>,
                p_ns: ::std::option::Option<::std::string::String>,
                p_name: &::core::primitive::str,
                p_version: ::std::option::Option<::core::primitive::i64>,
            ) -> ::pyo3::PyResult<::std::string::String> {
                ::std::result::Result::Ok(
                    ::pyo3::types::PyAnyMethods::extract(
                        &::pyo3::types::PyAnyMethods::call_method1(
                            ::pyo3::types::PyAnyMethods::getattr(
                                    py.import(::pyo3::intern!(py, "gymnasium.envs"))?.as_any(),
                                    ::pyo3::intern!(py, "registration"),
                                )?
                                .as_any(),
                            ::pyo3::intern!(py, "get_env_id"),
                            ::pyo3::types::PyTuple::new(
                                py,
                                [
                                    ::pyo3::IntoPyObjectExt::into_bound_py_any(p_ns, py)?,
                                    ::pyo3::IntoPyObjectExt::into_bound_py_any(p_name, py)?,
                                    ::pyo3::IntoPyObjectExt::into_bound_py_any(p_version, py)?,
                                ],
                            )?,
                        )?,
                    )?,
                )
            }
            /** Loads an environment with name of style `"(import path):(environment name)"` and returns the environment creation function, normally the environment class type.

```text
Args:
    name: The environment name

Returns:
    The environment constructor for the given environment name.
```
*/
            pub fn load_env_creator<'py>(
                py: ::pyo3::marker::Python<'py>,
                p_name: &::core::primitive::str,
            ) -> ::pyo3::PyResult<::pyo3::Bound<'py, ::pyo3::types::PyAny>> {
                ::std::result::Result::Ok(
                    ::pyo3::types::PyAnyMethods::extract(
                        &::pyo3::types::PyAnyMethods::call_method1(
                            ::pyo3::types::PyAnyMethods::getattr(
                                    py.import(::pyo3::intern!(py, "gymnasium.envs"))?.as_any(),
                                    ::pyo3::intern!(py, "registration"),
                                )?
                                .as_any(),
                            ::pyo3::intern!(py, "load_env_creator"),
                            ::pyo3::types::PyTuple::new(
                                py,
                                [::pyo3::IntoPyObjectExt::into_bound_py_any(p_name, py)?],
                            )?,
                        )?,
                    )?,
                )
            }
            /** Creates an environment previously registered with :meth:`gymnasium.register` or a :class:`EnvSpec`.

```text
To find all available environments use ``gymnasium.envs.registry.keys()`` for all valid ids.

Args:
    id: A string for the environment id or a :class:`EnvSpec`. Optionally if using a string, a module to import can be included, e.g. ``'module:Env-v0'``.
        This is equivalent to importing the module first to register the environment followed by making the environment.
    max_episode_steps: Maximum length of an episode, can override the registered :class:`EnvSpec` ``max_episode_steps``
        with the value being passed to :class:`gymnasium.wrappers.TimeLimit`.
        Using ``max_episode_steps=-1`` will not apply the wrapper to the environment.
    disable_env_checker: If to add :class:`gymnasium.wrappers.PassiveEnvChecker`, ``None`` will default to the
        :class:`EnvSpec` ``disable_env_checker`` value otherwise use this value will be used.
    kwargs: Additional arguments to pass to the environment constructor.

Returns:
    An instance of the environment with wrappers applied.

Raises:
    Error: If the ``id`` doesn't exist in the :attr:`registry`

Changelogs:
    v1.0.0 - `autoreset` and `apply_api_compatibility` was removed
```
*/
            pub fn make<'py>(
                py: ::pyo3::marker::Python<'py>,
                p_id: impl ::pyo3::IntoPyObject<'py>,
                p_max_episode_steps: ::std::option::Option<::core::primitive::i64>,
                p_disable_env_checker: ::std::option::Option<::core::primitive::bool>,
                p_kwargs: ::std::option::Option<
                    ::pyo3::Bound<'py, ::pyo3::types::PyDict>,
                >,
            ) -> ::pyo3::PyResult<::pyo3::Bound<'py, ::pyo3::types::PyAny>> {
                let p_kwargs = if let ::core::option::Option::Some(p_kwargs) = p_kwargs {
                    ::pyo3::types::IntoPyDict::into_py_dict(p_kwargs, py)?
                } else {
                    ::pyo3::types::PyDict::new(py)
                };
                ::std::result::Result::Ok(
                    ::pyo3::types::PyAnyMethods::extract(
                        &::pyo3::types::PyAnyMethods::call_method(
                            ::pyo3::types::PyAnyMethods::getattr(
                                    py.import(::pyo3::intern!(py, "gymnasium.envs"))?.as_any(),
                                    ::pyo3::intern!(py, "registration"),
                                )?
                                .as_any(),
                            ::pyo3::intern!(py, "make"),
                            ::pyo3::types::PyTuple::new(
                                py,
                                [
                                    ::pyo3::IntoPyObjectExt::into_bound_py_any(p_id, py)?,
                                    ::pyo3::IntoPyObjectExt::into_bound_py_any(
                                        p_max_episode_steps,
                                        py,
                                    )?,
                                    ::pyo3::IntoPyObjectExt::into_bound_py_any(
                                        p_disable_env_checker,
                                        py,
                                    )?,
                                ],
                            )?,
                            ::core::option::Option::Some(&p_kwargs),
                        )?,
                    )?,
                )
            }
            /** Create a vector environment according to the given ID.

```text
To find all available environments use :func:`gymnasium.pprint_registry` or ``gymnasium.registry.keys()`` for all valid ids.
We refer to the Vector environment as the vectorizor while the environment being vectorized is the base or vectorized environment (``vectorizor(vectorized env)``).

Args:
    id: Name of the environment. Optionally, a module to import can be included, e.g. 'module:Env-v0'
    num_envs: Number of environments to create
    vectorization_mode: The vectorization method used, defaults to ``None`` such that if env id' spec has a ``vector_entry_point`` (not ``None``),
        this is first used otherwise defaults to ``sync`` to use the :class:`gymnasium.vector.SyncVectorEnv`.
        Valid modes are ``"async"``, ``"sync"`` or ``"vector_entry_point"``. Recommended to use the :class:`VectorizeMode` enum rather than strings.
    vector_kwargs: Additional arguments to pass to the vectorizor environment constructor, i.e., ``SyncVectorEnv(..., **vector_kwargs)``.
    wrappers: A sequence of wrapper functions to apply to the base environment. Can only be used in ``"sync"`` or ``"async"`` mode.
    **kwargs: Additional arguments passed to the base environment constructor.

Returns:
    An instance of the environment.

Raises:
    Error: If the ``id`` doesn't exist then an error is raised
```
*/
            pub fn make_vec<'py>(
                py: ::pyo3::marker::Python<'py>,
                p_id: impl ::pyo3::IntoPyObject<'py>,
                p_num_envs: ::core::primitive::i64,
                p_vectorization_mode: impl ::pyo3::IntoPyObject<'py>,
                p_vector_kwargs: ::std::option::Option<
                    ::pyo3::Bound<'py, ::pyo3::types::PyDict>,
                >,
                p_wrappers: ::std::option::Option<
                    ::pyo3::Bound<'py, ::pyo3::types::PyAny>,
                >,
                p_kwargs: ::std::option::Option<
                    ::pyo3::Bound<'py, ::pyo3::types::PyDict>,
                >,
            ) -> ::pyo3::PyResult<::pyo3::Bound<'py, ::pyo3::types::PyAny>> {
                let p_vector_kwargs = p_vector_kwargs
                    .map(|p_vector_kwargs| ::pyo3::types::IntoPyDict::into_py_dict(
                        p_vector_kwargs,
                        py,
                    ))
                    .transpose()?;
                let p_kwargs = if let ::core::option::Option::Some(p_kwargs) = p_kwargs {
                    ::pyo3::types::IntoPyDict::into_py_dict(p_kwargs, py)?
                } else {
                    ::pyo3::types::PyDict::new(py)
                };
                ::std::result::Result::Ok(
                    ::pyo3::types::PyAnyMethods::extract(
                        &::pyo3::types::PyAnyMethods::call_method(
                            ::pyo3::types::PyAnyMethods::getattr(
                                    py.import(::pyo3::intern!(py, "gymnasium.envs"))?.as_any(),
                                    ::pyo3::intern!(py, "registration"),
                                )?
                                .as_any(),
                            ::pyo3::intern!(py, "make_vec"),
                            ::pyo3::types::PyTuple::new(
                                py,
                                [
                                    ::pyo3::IntoPyObjectExt::into_bound_py_any(p_id, py)?,
                                    ::pyo3::IntoPyObjectExt::into_bound_py_any(p_num_envs, py)?,
                                    ::pyo3::IntoPyObjectExt::into_bound_py_any(
                                        p_vectorization_mode,
                                        py,
                                    )?,
                                    ::pyo3::IntoPyObjectExt::into_bound_py_any(
                                        p_vector_kwargs,
                                        py,
                                    )?,
                                    ::pyo3::IntoPyObjectExt::into_bound_py_any(p_wrappers, py)?,
                                ],
                            )?,
                            ::core::option::Option::Some(&p_kwargs),
                        )?,
                    )?,
                )
            }
            /// Context manager for modifying the current namespace.
            pub fn namespace<'py>(
                py: ::pyo3::marker::Python<'py>,
                p_ns: &::core::primitive::str,
            ) -> ::pyo3::PyResult<::pyo3::Bound<'py, ::pyo3::types::PyAny>> {
                ::std::result::Result::Ok(
                    ::pyo3::types::PyAnyMethods::extract(
                        &::pyo3::types::PyAnyMethods::call_method1(
                            ::pyo3::types::PyAnyMethods::getattr(
                                    py.import(::pyo3::intern!(py, "gymnasium.envs"))?.as_any(),
                                    ::pyo3::intern!(py, "registration"),
                                )?
                                .as_any(),
                            ::pyo3::intern!(py, "namespace"),
                            ::pyo3::types::PyTuple::new(
                                py,
                                [::pyo3::IntoPyObjectExt::into_bound_py_any(p_ns, py)?],
                            )?,
                        )?,
                    )?,
                )
            }
            /** Parse environment ID string format - `[namespace/](env-name)[-v(version)]` where the namespace and version are optional.

```text
Args:
    env_id: The environment id to parse

Returns:
    A tuple of environment namespace, environment name and version number

Raises:
    Error: If the environment id is not valid environment regex
```
*/
            pub fn parse_env_id(
                py: ::pyo3::marker::Python<'_>,
                p_env_id: &::core::primitive::str,
            ) -> ::pyo3::PyResult<
                (
                    ::std::option::Option<::std::string::String>,
                    ::std::string::String,
                    ::std::option::Option<::core::primitive::i64>,
                ),
            > {
                ::std::result::Result::Ok(
                    ::pyo3::types::PyAnyMethods::extract(
                        &::pyo3::types::PyAnyMethods::call_method1(
                            ::pyo3::types::PyAnyMethods::getattr(
                                    py.import(::pyo3::intern!(py, "gymnasium.envs"))?.as_any(),
                                    ::pyo3::intern!(py, "registration"),
                                )?
                                .as_any(),
                            ::pyo3::intern!(py, "parse_env_id"),
                            ::pyo3::types::PyTuple::new(
                                py,
                                [::pyo3::IntoPyObjectExt::into_bound_py_any(p_env_id, py)?],
                            )?,
                        )?,
                    )?,
                )
            }
            /** Pretty prints all environments in the :attr:`registry`.

```text
Note:
    All arguments are keyword only

Args:
    print_registry: Environment registry to be printed. By default, :attr:`registry`
    num_cols: Number of columns to arrange environments in, for display.
    exclude_namespaces: A list of namespaces to be excluded from printing. Helpful if only ALE environments are wanted.
    disable_print: Whether to return a string of all the namespaces and environment IDs
        or to print the string to console.
```
*/
            pub fn pprint_registry(
                py: ::pyo3::marker::Python<'_>,
                p_print_registry: &::std::collections::HashMap<
                    ::std::string::String,
                    EnvSpec,
                >,
                p_num_cols: ::core::primitive::i64,
                p_exclude_namespaces: ::std::option::Option<
                    ::std::vec::Vec<::std::string::String>,
                >,
                p_disable_print: ::core::primitive::bool,
            ) -> ::pyo3::PyResult<::std::option::Option<::std::string::String>> {
                ::std::result::Result::Ok(
                    ::pyo3::types::PyAnyMethods::extract(
                        &::pyo3::types::PyAnyMethods::call_method(
                            ::pyo3::types::PyAnyMethods::getattr(
                                    py.import(::pyo3::intern!(py, "gymnasium.envs"))?.as_any(),
                                    ::pyo3::intern!(py, "registration"),
                                )?
                                .as_any(),
                            ::pyo3::intern!(py, "pprint_registry"),
                            ::pyo3::types::PyTuple::new(
                                py,
                                [
                                    ::pyo3::IntoPyObjectExt::into_bound_py_any(
                                        p_print_registry,
                                        py,
                                    )?,
                                ],
                            )?,
                            ::core::option::Option::Some(
                                &{
                                    let __internal__kwargs = ::pyo3::types::PyDict::new(py);
                                    ::pyo3::types::PyDictMethods::set_item(
                                        &__internal__kwargs,
                                        ::pyo3::intern!(py, "num_cols"),
                                        p_num_cols,
                                    )?;
                                    ::pyo3::types::PyDictMethods::set_item(
                                        &__internal__kwargs,
                                        ::pyo3::intern!(py, "exclude_namespaces"),
                                        p_exclude_namespaces,
                                    )?;
                                    ::pyo3::types::PyDictMethods::set_item(
                                        &__internal__kwargs,
                                        ::pyo3::intern!(py, "disable_print"),
                                        p_disable_print,
                                    )?;
                                    __internal__kwargs
                                },
                            ),
                        )?,
                    )?,
                )
            }
            /** Registers an environment in gymnasium with an `id` to use with :meth:`gymnasium.make` with the `entry_point` being a string or callable for creating the environment.

```text
The ``id`` parameter corresponds to the name of the environment, with the syntax as follows:
``[namespace/](env_name)[-v(version)]`` where ``namespace`` and ``-v(version)`` is optional.

It takes arbitrary keyword arguments, which are passed to the :class:`EnvSpec` ``kwargs`` parameter.

Args:
    id: The environment id
    entry_point: The entry point for creating the environment
    reward_threshold: The reward threshold considered for an agent to have learnt the environment
    nondeterministic: If the environment is nondeterministic (even with knowledge of the initial seed and all actions, the same state cannot be reached)
    max_episode_steps: The maximum number of episodes steps before truncation. Used by the :class:`gymnasium.wrappers.TimeLimit` wrapper if not ``None``.
    order_enforce: If to enable the order enforcer wrapper to ensure users run functions in the correct order.
        If ``True``, then the :class:`gymnasium.wrappers.OrderEnforcing` is applied to the environment.
    disable_env_checker: If to disable the :class:`gymnasium.wrappers.PassiveEnvChecker` to the environment.
    additional_wrappers: Additional wrappers to apply the environment.
    vector_entry_point: The entry point for creating the vector environment
    kwargs: arbitrary keyword arguments which are passed to the environment constructor on initialisation.

Changelogs:
    v1.0.0 - `autoreset` and `apply_api_compatibility` parameter was removed
```
*/
            pub fn register<'py>(
                py: ::pyo3::marker::Python<'py>,
                p_id: &::core::primitive::str,
                p_entry_point: impl ::pyo3::IntoPyObject<'py>,
                p_reward_threshold: ::std::option::Option<::core::primitive::f64>,
                p_nondeterministic: ::core::primitive::bool,
                p_max_episode_steps: ::std::option::Option<::core::primitive::i64>,
                p_order_enforce: ::core::primitive::bool,
                p_disable_env_checker: ::core::primitive::bool,
                p_additional_wrappers: &::pyo3::Bound<'py, ::pyo3::types::PyTuple>,
                p_vector_entry_point: impl ::pyo3::IntoPyObject<'py>,
                p_kwargs: ::std::option::Option<
                    ::pyo3::Bound<'py, ::pyo3::types::PyDict>,
                >,
            ) -> ::pyo3::PyResult<::pyo3::Bound<'py, ::pyo3::types::PyAny>> {
                let p_kwargs = p_kwargs
                    .map(|p_kwargs| ::pyo3::types::IntoPyDict::into_py_dict(
                        p_kwargs,
                        py,
                    ))
                    .transpose()?;
                ::std::result::Result::Ok(
                    ::pyo3::types::PyAnyMethods::extract(
                        &::pyo3::types::PyAnyMethods::call_method1(
                            ::pyo3::types::PyAnyMethods::getattr(
                                    py.import(::pyo3::intern!(py, "gymnasium.envs"))?.as_any(),
                                    ::pyo3::intern!(py, "registration"),
                                )?
                                .as_any(),
                            ::pyo3::intern!(py, "register"),
                            ::pyo3::types::PyTuple::new(
                                py,
                                [
                                    ::pyo3::IntoPyObjectExt::into_bound_py_any(p_id, py)?,
                                    ::pyo3::IntoPyObjectExt::into_bound_py_any(
                                        p_entry_point,
                                        py,
                                    )?,
                                    ::pyo3::IntoPyObjectExt::into_bound_py_any(
                                        p_reward_threshold,
                                        py,
                                    )?,
                                    ::pyo3::IntoPyObjectExt::into_bound_py_any(
                                        p_nondeterministic,
                                        py,
                                    )?,
                                    ::pyo3::IntoPyObjectExt::into_bound_py_any(
                                        p_max_episode_steps,
                                        py,
                                    )?,
                                    ::pyo3::IntoPyObjectExt::into_bound_py_any(
                                        p_order_enforce,
                                        py,
                                    )?,
                                    ::pyo3::IntoPyObjectExt::into_bound_py_any(
                                        p_disable_env_checker,
                                        py,
                                    )?,
                                    ::pyo3::IntoPyObjectExt::into_bound_py_any(
                                        p_additional_wrappers,
                                        py,
                                    )?,
                                    ::pyo3::IntoPyObjectExt::into_bound_py_any(
                                        p_vector_entry_point,
                                        py,
                                    )?,
                                    ::pyo3::IntoPyObjectExt::into_bound_py_any(p_kwargs, py)?,
                                ],
                            )?,
                        )?,
                    )?,
                )
            }
            /// A No-op function such that it can appear to IDEs that a module is used.
            pub fn register_envs<'py>(
                py: ::pyo3::marker::Python<'py>,
                p_env_module: impl ::pyo3::IntoPyObject<'py>,
            ) -> ::pyo3::PyResult<::pyo3::Bound<'py, ::pyo3::types::PyAny>> {
                ::std::result::Result::Ok(
                    ::pyo3::types::PyAnyMethods::extract(
                        &::pyo3::types::PyAnyMethods::call_method1(
                            ::pyo3::types::PyAnyMethods::getattr(
                                    py.import(::pyo3::intern!(py, "gymnasium.envs"))?.as_any(),
                                    ::pyo3::intern!(py, "registration"),
                                )?
                                .as_any(),
                            ::pyo3::intern!(py, "register_envs"),
                            ::pyo3::types::PyTuple::new(
                                py,
                                [
                                    ::pyo3::IntoPyObjectExt::into_bound_py_any(
                                        p_env_module,
                                        py,
                                    )?,
                                ],
                            )?,
                        )?,
                    )?,
                )
            }
            /** Retrieve the :class:`EnvSpec` for the environment id from the :attr:`registry`.

```text
Args:
    env_id: The environment id with the expected format of ``[(namespace)/]id[-v(version)]``

Returns:
    The environment spec if it exists

Raises:
    Error: If the environment id doesn't exist
```
*/
            pub fn spec(
                py: ::pyo3::marker::Python<'_>,
                p_env_id: &::core::primitive::str,
            ) -> ::pyo3::PyResult<EnvSpec> {
                ::std::result::Result::Ok(
                    ::pyo3::types::PyAnyMethods::extract(
                        &::pyo3::types::PyAnyMethods::call_method1(
                            ::pyo3::types::PyAnyMethods::getattr(
                                    py.import(::pyo3::intern!(py, "gymnasium.envs"))?.as_any(),
                                    ::pyo3::intern!(py, "registration"),
                                )?
                                .as_any(),
                            ::pyo3::intern!(py, "spec"),
                            ::pyo3::types::PyTuple::new(
                                py,
                                [::pyo3::IntoPyObjectExt::into_bound_py_any(p_env_id, py)?],
                            )?,
                        )?,
                    )?,
                )
            }
            pub fn ENV_ID_RE<'py>(
                py: ::pyo3::marker::Python<'py>,
            ) -> ::pyo3::PyResult<::pyo3::Bound<'py, ::pyo3::types::PyAny>> {
                ::std::result::Result::Ok(
                    ::pyo3::types::PyAnyMethods::extract(
                        &::pyo3::types::PyAnyMethods::getattr(
                            ::pyo3::types::PyAnyMethods::getattr(
                                    py.import(::pyo3::intern!(py, "gymnasium.envs"))?.as_any(),
                                    ::pyo3::intern!(py, "registration"),
                                )?
                                .as_any(),
                            ::pyo3::intern!(py, "ENV_ID_RE"),
                        )?,
                    )?,
                )
            }
            pub fn set_ENV_ID_RE<'py>(
                py: ::pyo3::marker::Python<'py>,
                p_value: impl ::pyo3::IntoPyObject<'py>,
            ) -> ::pyo3::PyResult<()> {
                ::pyo3::types::PyAnyMethods::setattr(
                    ::pyo3::types::PyAnyMethods::getattr(
                            py.import(::pyo3::intern!(py, "gymnasium.envs"))?.as_any(),
                            ::pyo3::intern!(py, "registration"),
                        )?
                        .as_any(),
                    ::pyo3::intern!(py, "ENV_ID_RE"),
                    p_value,
                )
            }
            pub fn current_namespace<'py>(
                py: ::pyo3::marker::Python<'py>,
            ) -> ::pyo3::PyResult<::pyo3::Bound<'py, ::pyo3::types::PyAny>> {
                ::std::result::Result::Ok(
                    ::pyo3::types::PyAnyMethods::extract(
                        &::pyo3::types::PyAnyMethods::getattr(
                            ::pyo3::types::PyAnyMethods::getattr(
                                    py.import(::pyo3::intern!(py, "gymnasium.envs"))?.as_any(),
                                    ::pyo3::intern!(py, "registration"),
                                )?
                                .as_any(),
                            ::pyo3::intern!(py, "current_namespace"),
                        )?,
                    )?,
                )
            }
            pub fn set_current_namespace<'py>(
                py: ::pyo3::marker::Python<'py>,
                p_value: impl ::pyo3::IntoPyObject<'py>,
            ) -> ::pyo3::PyResult<()> {
                ::pyo3::types::PyAnyMethods::setattr(
                    ::pyo3::types::PyAnyMethods::getattr(
                            py.import(::pyo3::intern!(py, "gymnasium.envs"))?.as_any(),
                            ::pyo3::intern!(py, "registration"),
                        )?
                        .as_any(),
                    ::pyo3::intern!(py, "current_namespace"),
                    p_value,
                )
            }
            pub fn registry<'py>(
                py: ::pyo3::marker::Python<'py>,
            ) -> ::pyo3::PyResult<::pyo3::Bound<'py, ::pyo3::types::PyDict>> {
                ::std::result::Result::Ok(
                    ::pyo3::types::PyAnyMethods::extract(
                        &::pyo3::types::PyAnyMethods::getattr(
                            ::pyo3::types::PyAnyMethods::getattr(
                                    py.import(::pyo3::intern!(py, "gymnasium.envs"))?.as_any(),
                                    ::pyo3::intern!(py, "registration"),
                                )?
                                .as_any(),
                            ::pyo3::intern!(py, "registry"),
                        )?,
                    )?,
                )
            }
            pub fn set_registry<'py>(
                py: ::pyo3::marker::Python<'py>,
                p_value: impl ::pyo3::types::IntoPyDict<'py>,
            ) -> ::pyo3::PyResult<()> {
                let p_value = ::pyo3::types::IntoPyDict::into_py_dict(p_value, py)?;
                ::pyo3::types::PyAnyMethods::setattr(
                    ::pyo3::types::PyAnyMethods::getattr(
                            py.import(::pyo3::intern!(py, "gymnasium.envs"))?.as_any(),
                            ::pyo3::intern!(py, "registration"),
                        )?
                        .as_any(),
                    ::pyo3::intern!(py, "registry"),
                    p_value,
                )
            }
            pub mod prelude {
                pub use super::{
                    EnvSpec, VectorizeMode, WrapperSpec, make, make_vec, pprint_registry,
                    register, register_envs, spec,
                };
            }
        }
    }
}
