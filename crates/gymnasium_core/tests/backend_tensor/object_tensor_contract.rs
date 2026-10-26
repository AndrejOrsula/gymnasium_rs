//! PyTensor (object backend) integrity contract: list/NumPy-protocol conversion and rejection of live shape-metadata drift.

#[cfg(all(feature = "python", not(feature = "numpy")))]
#[test]
fn python_object_tensor_converts_lists_and_numpy_protocol_without_numpy_feature() {
    use gymnasium_core::{BackendKind, DeviceKind, PyTensor, TensorLike};

    pyo3::Python::initialize();

    let tensor = <PyTensor<f32> as TensorLike<f32>>::from_shape_vec(&[2], vec![1.0, 2.5])
        .expect("Python list tensor should be constructible without the numpy Rust feature");
    assert_eq!(tensor.shape().as_ref(), &[2]);
    assert_eq!(tensor.to_vec().unwrap(), vec![1.0, 2.5]);

    let metadata = tensor.metadata();
    assert_eq!(metadata.backend, BackendKind::PythonObject);
    assert_eq!(metadata.device, DeviceKind::Cpu);
    assert_eq!(metadata.shape, vec![2]);
    assert!(metadata.is_contiguous);

    pyo3::Python::attach(|py| {
        use pyo3::ffi::c_str;

        let Ok(array) = py.eval(
            c_str!("__import__('numpy').array([[1.0, 2.0], [3.0, 4.0]], dtype='float32')"),
            None,
            None,
        ) else {
            eprintln!("Skipping NumPy protocol smoke because Python NumPy is not installed");
            return;
        };

        let tensor = PyTensor::<f32>::from_py_any(&array).expect("valid NumPy protocol array");
        assert_eq!(tensor.shape().as_ref(), &[2, 2]);
        assert_eq!(tensor.to_vec().unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
    });
}

#[cfg(all(feature = "python", not(feature = "numpy")))]
#[test]
fn python_object_tensor_rejects_shape_metadata_drift_on_read() {
    use gymnasium_core::{PyTensor, TensorLike};
    use pyo3::types::{PyList, PyListMethods};

    pyo3::Python::initialize();

    let tensor =
        <PyTensor<f32> as TensorLike<f32>>::from_shape_vec(&[2, 2], vec![1.0, 2.0, 3.0, 4.0])
            .expect("valid tensor shape and values should construct");
    assert_eq!(
        tensor
            .to_vec()
            .expect("constructed tensor values should be readable"),
        vec![1.0, 2.0, 3.0, 4.0]
    );

    // Mutate the live Python object behind the recorded [2, 2] metadata into
    // [[1, 2, 3, 4]]: the element count still matches, but the realized structure
    // no longer does, so a read must fail instead of silently flattening.
    pyo3::Python::attach(|py| {
        let list = tensor
            .as_py_any(py)
            .cast::<PyList>()
            .expect("object tensor is list-backed");
        let first = list.get_item(0).unwrap();
        let first = first.cast::<PyList>().expect("nested row is a list");
        first.append(3.0).unwrap();
        first.append(4.0).unwrap();
        list.del_item(1).unwrap();
    });

    let error = tensor
        .to_vec()
        .expect_err("a live object reshaped behind the recorded metadata must be rejected");
    assert!(error.to_string().contains("shape"), "{error}");
}

#[cfg(all(feature = "python", not(feature = "numpy")))]
#[test]
fn python_object_tensor_rejects_zero_element_shape_metadata_drift_on_read() {
    use gymnasium_core::{PyTensor, TensorLike};
    use pyo3::types::PyAnyMethods;

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        use pyo3::ffi::c_str;

        let object = py
            .eval(
                c_str!(
                    "type('MutableEmptyTensor', (), {'shape': (0, 2), 'tolist': lambda self: []})()"
                ),
                None,
                None,
            )
            .unwrap();
        let tensor = PyTensor::<f32>::from_py_any(&object).unwrap();
        assert_eq!(tensor.shape().as_ref(), &[0, 2]);
        assert_eq!(tensor.to_vec().unwrap(), Vec::<f32>::new());

        object.setattr("shape", (0, 3)).unwrap();

        let error = tensor
            .to_vec()
            .expect_err("live zero-element shape metadata drift must be rejected");
        assert!(error.to_string().contains("shape"), "{error}");
        assert!(error.to_string().contains("[0, 2]"), "{error}");
        assert!(error.to_string().contains("[0, 3]"), "{error}");
    });
}

#[cfg(all(feature = "python", not(feature = "numpy")))]
#[test]
fn python_object_tensor_rejects_live_shape_drift_before_conversion() {
    use gymnasium_core::{PyTensor, TensorLike};
    use pyo3::types::PyAnyMethods;

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        use pyo3::ffi::c_str;

        let object = py
            .eval(
                c_str!(
                    "type('ConversionWitnessTensor', (), {\
                        'shape': (0, 2), \
                        'conversion_count': 0, \
                        'tolist': lambda self: (\
                            setattr(self, 'conversion_count', self.conversion_count + 1), \
                            [] if self.conversion_count == 1 else \
                            (_ for _ in ()).throw(RuntimeError('conversion ran after shape drift'))\
                        )[1]\
                    })()"
                ),
                None,
                None,
            )
            .unwrap();
        let tensor = PyTensor::<f32>::from_py_any(&object).unwrap();
        object.setattr("shape", (0, 3)).unwrap();

        let error = tensor
            .to_vec()
            .expect_err("live shape drift must be rejected before invoking tolist again");
        assert!(error.to_string().contains("live shape metadata"), "{error}");
        assert!(!error.to_string().contains("conversion ran"), "{error}");
    });
}

#[cfg(all(feature = "python", not(feature = "numpy")))]
#[test]
fn python_object_tensor_construction_rejects_lying_shape_metadata() {
    use gymnasium_core::PyTensor;

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        use pyo3::ffi::c_str;

        // A `shape` attribute of (2, 2) with a realized tolist() structure of
        // [1, 4] matches on element count alone; construction must still reject it.
        let object = py
            .eval(
                c_str!(
                    "type('FakeTensor', (), {'shape': (2, 2), 'tolist': lambda self: \
                     [[1.0, 2.0, 3.0, 4.0]]})()"
                ),
                None,
                None,
            )
            .unwrap();
        let Err(error) = PyTensor::<f32>::from_py_any(&object) else {
            panic!("a shape attribute that disagrees with the realized structure must be rejected")
        };
        assert!(error.to_string().contains("shape"), "{error}");
    });
}

#[cfg(all(feature = "python", not(feature = "numpy")))]
#[test]
fn python_object_tensor_rejects_identity_cycles_and_excessive_depth() {
    use gymnasium_core::PyTensor;
    use pyo3::types::{PyList, PyListMethods};

    pyo3::Python::initialize();
    pyo3::Python::attach(|py| {
        use pyo3::ffi::c_str;

        let self_cycle = PyList::empty(py);
        self_cycle.append(self_cycle.as_any()).unwrap();
        let error = PyTensor::<f32>::from_py_any(self_cycle.as_any())
            .expect_err("self-cycle must be rejected");
        assert!(error.to_string().contains("cyclic"), "{error}");

        let first = PyList::empty(py);
        let second = PyList::empty(py);
        first.append(second.as_any()).unwrap();
        second.append(first.as_any()).unwrap();
        let error = PyTensor::<f32>::from_py_any(first.as_any())
            .expect_err("mutual cycle must be rejected");
        assert!(error.to_string().contains("cyclic"), "{error}");

        let nested = py
            .eval(
                c_str!("__import__('functools').reduce(lambda value, _: [value], range(70), 0.0)"),
                None,
                None,
            )
            .unwrap();
        let error =
            PyTensor::<f32>::from_py_any(&nested).expect_err("excessive depth must be rejected");
        assert!(error.to_string().contains("depth"), "{error}");
    });
}

#[cfg(all(feature = "python", not(feature = "numpy")))]
#[test]
fn python_object_tensor_preflights_huge_declared_shape_before_tolist() {
    use gymnasium_core::PyTensor;
    use pyo3::types::PyAnyMethods;

    pyo3::Python::initialize();
    pyo3::Python::attach(|py| {
        use pyo3::ffi::c_str;
        let object = py
            .eval(
                c_str!(
                    "type('HugeShape', (), {\
                        'shape': (1_000_001,),\
                        'calls': 0,\
                        'tolist': lambda self: setattr(self, 'calls', self.calls + 1)\
                    })()"
                ),
                None,
                None,
            )
            .unwrap();
        let error = PyTensor::<f32>::from_py_any(&object)
            .expect_err("huge declared shape must be rejected");
        assert!(error.to_string().contains("budget"), "{error}");
        assert_eq!(
            object.getattr("calls").unwrap().extract::<usize>().unwrap(),
            0
        );
    });
}

#[cfg(all(feature = "python", not(feature = "numpy")))]
#[test]
fn python_object_tensor_rejects_large_zero_product_shape_before_building_lists() {
    use gymnasium_core::{PyTensor, TensorLike};

    pyo3::Python::initialize();

    let Err(error) =
        <PyTensor<f32> as TensorLike<f32>>::from_shape_vec(&[1_000_000, 0], Vec::new())
    else {
        panic!("a zero-product shape must not amplify into a million Python lists")
    };
    assert!(error.to_string().contains("structural element"), "{error}");
    assert!(error.to_string().contains("budget"), "{error}");
}

#[cfg(all(feature = "python", not(feature = "numpy")))]
#[test]
fn python_object_tensor_preflights_zero_product_declared_shape_before_tolist() {
    use gymnasium_core::{GymnasiumError, PyTensor};
    use pyo3::types::PyAnyMethods;

    pyo3::Python::initialize();
    pyo3::Python::attach(|py| {
        use pyo3::ffi::c_str;
        // `(1_000_000, 0)` passes the rank, per-dimension and product checks
        // (product 0), yet its nested-list form is one million empty lists.
        // The structural budget must refuse it before provider `tolist()` runs.
        let object = py
            .eval(
                c_str!(
                    "type('ZeroProductShape', (), {\
                        'shape': (1_000_000, 0),\
                        'calls': 0,\
                        'tolist': lambda self: (setattr(self, 'calls', self.calls + 1), [])[1]\
                    })()"
                ),
                None,
                None,
            )
            .unwrap();
        let error = PyTensor::<f32>::from_py_any(&object)
            .expect_err("a zero-product shape over the structural budget must be rejected");
        let calls = object.getattr("calls").unwrap().extract::<usize>().unwrap();
        assert_eq!(
            calls, 0,
            "tolist() must not run for a declared shape the structural budget refuses: {error}"
        );
        assert!(
            matches!(&error, GymnasiumError::ValueError(message)
                if message.contains("structural element budget exceeded")),
            "{error:?}"
        );
    });
}

#[cfg(all(feature = "python", not(feature = "numpy")))]
#[test]
fn python_object_tensor_charges_each_element_once_against_the_budget() {
    use gymnasium_core::backend::python::PYTHON_CONVERSION_MAX_ELEMENTS;
    use gymnasium_core::{PyTensor, TensorLike};
    use pyo3::types::PyList;

    pyo3::Python::initialize();

    // One list plus its scalars is the largest flat tensor the structural
    // budget admits; reading it back and converting the same list must agree.
    let len = PYTHON_CONVERSION_MAX_ELEMENTS - 1;
    let tensor = <PyTensor<f32> as TensorLike<f32>>::from_shape_vec(&[len], vec![0.5; len])
        .expect("a list of max - 1 scalars fits the structural budget");
    assert_eq!(tensor.to_vec().unwrap().len(), len);

    pyo3::Python::attach(|py| {
        let list = PyList::new(py, vec![0.5_f32; len]).unwrap();
        let tensor = PyTensor::<f32>::from_py_any(list.as_any()).unwrap();
        assert_eq!(tensor.shape().as_ref(), &[len]);

        let list = PyList::new(py, vec![0.5_f32; len + 1]).unwrap();
        let Err(error) = PyTensor::<f32>::from_py_any(list.as_any()) else {
            panic!("a list of max scalars plus its container exceeds the budget");
        };
        assert!(error.to_string().contains("budget"), "{error}");
    });
}

#[cfg(all(feature = "python", not(feature = "numpy")))]
#[test]
fn python_object_tensor_accepts_shared_subobjects() {
    use gymnasium_core::{PyTensor, TensorLike};
    use pyo3::types::{PyList, PyListMethods};

    pyo3::Python::initialize();
    pyo3::Python::attach(|py| {
        let child = PyList::new(py, [1.0_f32, 2.0]).unwrap();
        let outer = PyList::empty(py);
        outer.append(child.as_any()).unwrap();
        outer.append(child.as_any()).unwrap();
        let tensor = PyTensor::<f32>::from_py_any(outer.as_any()).unwrap();
        assert_eq!(tensor.shape().as_ref(), &[2, 2]);
        assert_eq!(tensor.to_vec().unwrap(), vec![1.0, 2.0, 1.0, 2.0]);
    });
}

#[cfg(all(feature = "python", not(feature = "numpy")))]
#[test]
fn python_info_rejects_cycles_depth_and_string_budget() {
    use gymnasium_core::IntoInfo;
    use pyo3::types::{PyDict, PyDictMethods, PyList};

    pyo3::Python::initialize();
    pyo3::Python::attach(|py| {
        use pyo3::ffi::c_str;

        let self_cycle = PyDict::new(py);
        self_cycle.set_item("self", self_cycle.as_any()).unwrap();
        let error = self_cycle
            .unbind()
            .into_info()
            .expect_err("self-cycle info must be rejected");
        assert!(error.to_string().contains("cyclic"), "{error}");

        let nested = py
            .eval(
                c_str!(
                    "__import__('functools').reduce(lambda value, _: {'nested': value}, range(70), {})"
                ),
                None,
                None,
            )
            .unwrap();
        let nested = nested.cast::<PyDict>().unwrap().clone().unbind();
        let error = nested
            .into_info()
            .expect_err("excessive info depth must be rejected");
        assert!(error.to_string().contains("depth"), "{error}");

        let long_value = "x".repeat(1024 * 1024 + 1);
        let oversized = PyDict::new(py);
        oversized.set_item("value", long_value).unwrap();
        let error = oversized
            .unbind()
            .into_info()
            .expect_err("oversized info string must be rejected");
        assert!(error.to_string().contains("string byte"), "{error}");

        let shared = PyList::new(py, [1_i64, 2]).unwrap();
        let shared_info = PyDict::new(py);
        shared_info.set_item("first", shared.as_any()).unwrap();
        shared_info.set_item("second", shared.as_any()).unwrap();
        shared_info
            .unbind()
            .into_info()
            .expect("shared noncyclic info values are valid");
    });
}

#[cfg(feature = "python")]
#[test]
fn python_string_admission_rejects_info_before_utf8_cache_growth() {
    use gymnasium_core::IntoInfo;
    use gymnasium_core::backend::python::PYTHON_CONVERSION_MAX_STRING_BYTES;
    use pyo3::ffi::c_str;
    use pyo3::types::{PyAnyMethods, PyDict, PyDictMethods};

    pyo3::Python::initialize();
    pyo3::Python::attach(|py| {
        for as_key in [false, true] {
            for aggregate in [false, true] {
                for subclass in [false, true] {
                    let locals = PyDict::new(py);
                    locals.set_item("subclass", subclass).unwrap();
                    locals
                        .set_item(
                            "code_points",
                            if aggregate {
                                4
                            } else {
                                PYTHON_CONVERSION_MAX_STRING_BYTES + 1
                            },
                        )
                        .unwrap();
                    py.run(
                        c_str!(
                            r#"
class MisleadingLength(str):
    def __len__(self):
        raise AssertionError("Unicode admission invoked a subclass hook")

text = chr(0x100) * code_points
if subclass:
    text = MisleadingLength(text)
before = str.__sizeof__(text)
"#
                        ),
                        Some(&locals),
                        Some(&locals),
                    )
                    .unwrap();
                    let text = locals.get_item("text").unwrap().unwrap();
                    let info = PyDict::new(py);
                    if aggregate {
                        info.set_item("", "a".repeat(PYTHON_CONVERSION_MAX_STRING_BYTES - 3))
                            .unwrap();
                    }
                    if as_key {
                        info.set_item(&text, 0).unwrap();
                    } else {
                        info.set_item("v", &text).unwrap();
                    }
                    let error = info
                        .unbind()
                        .into_info()
                        .expect_err("oversized Info accepted");
                    assert!(
                        error.to_string().contains("string byte budget exceeded"),
                        "{error}"
                    );
                    let unchanged = py
                        .eval(
                            c_str!("str.__sizeof__(text) == before"),
                            Some(&locals),
                            Some(&locals),
                        )
                        .unwrap()
                        .extract::<bool>()
                        .unwrap();
                    assert!(
                        unchanged,
                        "UTF-8 cache grew: key={as_key}, aggregate={aggregate}, subclass={subclass}"
                    );
                }
            }
        }
    });
}

#[cfg(feature = "python")]
#[test]
fn python_string_admission_preserves_exact_utf8_boundaries() {
    use gymnasium_core::backend::python::PYTHON_CONVERSION_MAX_STRING_BYTES;
    use gymnasium_core::{InfoValue, IntoInfo};
    use pyo3::types::{PyDict, PyDictMethods};

    pyo3::Python::initialize();
    pyo3::Python::attach(|py| {
        for as_key in [false, true] {
            for extra_byte in [false, true] {
                let mut text = "é".repeat(PYTHON_CONVERSION_MAX_STRING_BYTES / 2);
                if extra_byte {
                    text.push('x');
                }
                let info = PyDict::new(py);
                if as_key {
                    info.set_item(&text, 0).unwrap();
                } else {
                    info.set_item("", &text).unwrap();
                }
                let result = info.unbind().into_info();
                if extra_byte {
                    let error = result.expect_err("one extra UTF-8 byte was accepted");
                    assert!(
                        error.to_string().contains("string byte budget exceeded"),
                        "{error}"
                    );
                } else {
                    let info = result.expect("exact UTF-8 budget was rejected");
                    if as_key {
                        assert_eq!(info.get(&text), Some(&InfoValue::I64(0)));
                    } else {
                        assert_eq!(info.get(""), Some(&InfoValue::String(text)));
                    }
                }
            }
        }
    });
}

#[cfg(feature = "python")]
#[test]
fn python_string_admission_revalidates_retained_info_after_mutation() {
    use gymnasium_core::{InfoValue, IntoInfo};
    use pyo3::ffi::c_str;
    use pyo3::types::{PyDict, PyDictMethods};

    pyo3::Python::initialize();
    pyo3::Python::attach(|py| {
        let nested = PyDict::new(py);
        nested.set_item("value", "initial").unwrap();
        let info = PyDict::new(py);
        info.set_item("nested", &nested).unwrap();
        let retained = info.unbind();
        let snapshot = retained.clone_ref(py).into_info().unwrap();
        let oversized = py
            .eval(c_str!("chr(0x100) * 1_048_577"), None, None)
            .unwrap();
        nested.set_item("value", &oversized).unwrap();
        let error = retained
            .clone_ref(py)
            .into_info()
            .expect_err("mutated oversized Info accepted");
        assert!(
            error.to_string().contains("string byte budget exceeded"),
            "{error}"
        );
        nested.set_item("value", "updated").unwrap();
        let updated = retained.into_info().unwrap();
        let Some(InfoValue::Map(original)) = snapshot.get("nested") else {
            panic!("missing original nested map");
        };
        let Some(InfoValue::Map(current)) = updated.get("nested") else {
            panic!("missing updated nested map");
        };
        assert_eq!(
            original.get("value"),
            Some(&InfoValue::String("initial".to_owned()))
        );
        assert_eq!(
            current.get("value"),
            Some(&InfoValue::String("updated".to_owned()))
        );
    });
}

#[cfg(feature = "python")]
#[test]
fn python_info_converts_numpy_scalars_and_arrays_within_the_budget() {
    use gymnasium_core::{InfoValue, IntoInfo};
    use pyo3::ffi::c_str;
    use pyo3::types::PyDict;

    pyo3::Python::initialize();
    pyo3::Python::attach(|py| {
        let Ok(info) = py.eval(
            c_str!(
                "(lambda np: {'mask': np.array([1, 0], dtype=np.int8), 'r': np.float32(0.5), \
                 'n': np.int64(3), 'done': np.bool_(True), 'grid': np.zeros((2, 1)), \
                 'zero_d': np.array(7)})(__import__('numpy'))"
            ),
            None,
            None,
        ) else {
            eprintln!("Skipping NumPy info conversion because Python NumPy is not installed");
            return;
        };
        let info = info
            .cast::<PyDict>()
            .unwrap()
            .clone()
            .unbind()
            .into_info()
            .expect("NumPy info values convert like their Python counterparts");
        assert_eq!(
            info.get("mask"),
            Some(&InfoValue::List(vec![InfoValue::I64(1), InfoValue::I64(0)]))
        );
        assert_eq!(info.get("r"), Some(&InfoValue::F64(0.5)));
        assert_eq!(info.get("n"), Some(&InfoValue::I64(3)));
        assert_eq!(info.get("done"), Some(&InfoValue::Bool(true)));
        assert_eq!(
            info.get("grid"),
            Some(&InfoValue::List(vec![
                InfoValue::List(vec![InfoValue::F64(0.0)]),
                InfoValue::List(vec![InfoValue::F64(0.0)]),
            ]))
        );
        assert_eq!(info.get("zero_d"), Some(&InfoValue::I64(7)));

        let oversized = py
            .eval(
                c_str!("{'big': __import__('numpy').zeros(1_000_001)}"),
                None,
                None,
            )
            .unwrap();
        let error = oversized
            .cast::<PyDict>()
            .unwrap()
            .clone()
            .unbind()
            .into_info()
            .expect_err("an array past the element budget is refused before tolist");
        assert!(error.to_string().contains("budget exceeded"), "{error}");

        let datetime = py
            .eval(
                c_str!("{'when': __import__('numpy').datetime64(1, 'ns')}"),
                None,
                None,
            )
            .unwrap();
        let error = datetime
            .cast::<PyDict>()
            .unwrap()
            .clone()
            .unbind()
            .into_info()
            .expect_err("a NumPy datetime is not silently an integer");
        assert!(error.to_string().contains("datetime64"), "{error}");
    });
}
