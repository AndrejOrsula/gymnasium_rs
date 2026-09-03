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

        let tensor = PyTensor::<f32>::from_py_any(&array).unwrap();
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
            .unwrap();
    assert_eq!(tensor.to_vec().unwrap(), vec![1.0, 2.0, 3.0, 4.0]);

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
        assert!(tensor.to_vec().unwrap().is_empty());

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
        let error = match PyTensor::<f32>::from_py_any(&object) {
            Ok(_) => panic!(
                "a shape attribute that disagrees with the realized structure must be rejected"
            ),
            Err(error) => error,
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
        let self_cycle = PyList::empty(py);
        self_cycle.append(self_cycle.as_any()).unwrap();
        let error = PyTensor::<f32>::from_py_any(self_cycle.as_any())
            .err()
            .expect("self-cycle must be rejected");
        assert!(error.to_string().contains("cyclic"), "{error}");

        let first = PyList::empty(py);
        let second = PyList::empty(py);
        first.append(second.as_any()).unwrap();
        second.append(first.as_any()).unwrap();
        let error = PyTensor::<f32>::from_py_any(first.as_any())
            .err()
            .expect("mutual cycle must be rejected");
        assert!(error.to_string().contains("cyclic"), "{error}");

        use pyo3::ffi::c_str;
        let nested = py
            .eval(
                c_str!("__import__('functools').reduce(lambda value, _: [value], range(70), 0.0)"),
                None,
                None,
            )
            .unwrap();
        let error = PyTensor::<f32>::from_py_any(&nested)
            .err()
            .expect("excessive depth must be rejected");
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
            .err()
            .expect("huge declared shape must be rejected");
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

    let error =
        match <PyTensor<f32> as TensorLike<f32>>::from_shape_vec(&[1_000_000, 0], Vec::new()) {
            Ok(_) => panic!("a zero-product shape must not amplify into a million Python lists"),
            Err(error) => error,
        };
    assert!(error.to_string().contains("structural element"), "{error}");
    assert!(error.to_string().contains("budget"), "{error}");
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
        let self_cycle = PyDict::new(py);
        self_cycle.set_item("self", self_cycle.as_any()).unwrap();
        let error = self_cycle
            .unbind()
            .into_info()
            .expect_err("self-cycle info must be rejected");
        assert!(error.to_string().contains("cyclic"), "{error}");

        use pyo3::ffi::c_str;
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
