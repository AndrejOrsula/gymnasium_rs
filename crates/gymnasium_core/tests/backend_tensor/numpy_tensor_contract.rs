//! NumPy-backend TensorLike safety gates: C-contiguity (vs Fortran layout), alignment, zero-length data pointers, dtype identity, and fallible shape errors.

#[cfg(feature = "numpy")]
use gymnasium_core::{BackendKind, DeviceKind, TensorLike};

#[cfg(feature = "numpy")]
#[test]
fn numpy_contiguous_repair_stays_a_noop_under_a_mutable_borrow() {
    use numpy::PyArrayMethods;
    type PyArrayF32 = pyo3::Py<numpy::PyArray<f32, numpy::IxDyn>>;
    pyo3::Python::initialize();
    let mut tensor = <PyArrayF32 as TensorLike<f32>>::from_vec(vec![1.0, 2.0]).unwrap();
    pyo3::Python::attach(|py| {
        let alias = tensor.clone_ref(py);
        let guard = alias.bind(py).try_readwrite().unwrap();
        let pointer = tensor.as_ptr();
        tensor.ensure_contiguous().unwrap();
        assert_eq!(tensor.as_ptr(), pointer);
        drop(guard);
    });
    assert_eq!(tensor.to_vec().unwrap(), [1.0, 2.0]);
}

#[cfg(feature = "numpy")]
#[test]
fn numpy_owned_repacking_preserves_readonly_and_unaligned_strided_support() {
    use numpy::{PyArrayMethods, PyUntypedArrayMethods};
    use pyo3::{ffi::c_str, types::PyAnyMethods};
    type PyArrayF32 = pyo3::Py<numpy::PyArray<f32, numpy::IxDyn>>;

    pyo3::Python::initialize();
    pyo3::Python::attach(|py| {
        for (expression, expected, aligned) in [
            (
                c_str!("__import__('numpy').arange(6, dtype='float32').reshape(2, 3).T"),
                vec![0.0, 3.0, 1.0, 4.0, 2.0, 5.0],
                true,
            ),
            (
                c_str!("__import__('numpy').frombuffer(bytes(25), dtype='float32', offset=1)[::2]"),
                vec![0.0; 3],
                false,
            ),
        ] {
            let mut tensor: PyArrayF32 = py
                .eval(expression, None, None)
                .unwrap()
                .cast_into::<numpy::PyArray<f32, numpy::IxDyn>>()
                .unwrap()
                .unbind();
            assert!(!tensor.is_contiguous());
            assert_eq!(tensor.bind(py).is_aligned(), aligned);
            tensor.bind(py).call_method1("setflags", (false,)).unwrap();
            let alias = tensor.clone_ref(py);
            let guard = alias.bind(py).try_readonly().unwrap();
            assert_eq!(tensor.to_vec().unwrap(), expected);
            tensor.ensure_contiguous().unwrap();
            assert!(tensor.is_contiguous());
            assert_ne!(tensor.as_ptr(), alias.as_ptr());
            assert_eq!(tensor.to_vec().unwrap(), expected);
            drop(guard);
            assert_eq!(alias.to_vec().unwrap(), expected);
            assert!(!alias.is_contiguous());
        }
    });
}

#[cfg(feature = "numpy")]
#[test]
fn numpy_owned_export_refuses_mutable_borrows_before_any_copy() {
    use numpy::PyArrayMethods;
    use pyo3::ffi::c_str;
    use std::panic::AssertUnwindSafe;
    type PyArrayF64 = pyo3::Py<numpy::PyArray<f64, numpy::IxDyn>>;

    pyo3::Python::initialize();
    pyo3::Python::attach(|py| {
        for (expression, expected) in [
            (
                c_str!("__import__('numpy').arange(6, dtype='float64').reshape(2, 3)"),
                vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
            ),
            (
                c_str!("__import__('numpy').arange(6, dtype='float64').reshape(2, 3).T"),
                vec![0.0, 3.0, 1.0, 4.0, 2.0, 5.0],
            ),
            (
                c_str!("__import__('numpy').arange(6, dtype='float64').reshape(2, 3)[:, ::2]"),
                vec![0.0, 2.0, 3.0, 5.0],
            ),
            (
                c_str!("__import__('numpy').arange(6, dtype='float64')[::-1]"),
                vec![5.0, 4.0, 3.0, 2.0, 1.0, 0.0],
            ),
        ] {
            let tensor: PyArrayF64 = py
                .eval(expression, None, None)
                .unwrap()
                .cast_into::<numpy::PyArray<f64, numpy::IxDyn>>()
                .unwrap()
                .unbind();
            let pointer = tensor.as_ptr();
            let shape = tensor.shape().into_owned();
            let contiguous = tensor.is_contiguous();
            let guard = tensor
                .bind(py)
                .try_readwrite()
                .expect("fixture mutable borrow");
            let result = std::panic::catch_unwind(AssertUnwindSafe(|| tensor.to_vec()));
            let error = result
                .expect("owned export must return a typed borrow error")
                .expect_err("owned export must not copy around a mutable borrow");
            assert!(matches!(
                error,
                gymnasium_core::GymnasiumError::ValueError(_)
            ));
            assert!(error.to_string().contains("borrow"), "{error}");
            assert_eq!(tensor.as_ptr(), pointer);
            assert_eq!(tensor.shape().as_ref(), shape);
            assert_eq!(tensor.is_contiguous(), contiguous);
            drop(guard);
            assert_eq!(tensor.to_vec().unwrap(), expected);
        }
    });
}

#[cfg(feature = "numpy")]
#[test]
fn numpy_contiguity_repair_refuses_mutable_source_borrow_without_rebinding() {
    use numpy::PyArrayMethods;
    use pyo3::ffi::c_str;
    use std::panic::AssertUnwindSafe;
    type PyArrayF64 = pyo3::Py<numpy::PyArray<f64, numpy::IxDyn>>;

    pyo3::Python::initialize();
    pyo3::Python::attach(|py| {
        for (expression, expected) in [
            (
                c_str!("__import__('numpy').arange(6, dtype='float64').reshape(2, 3).T"),
                vec![0.0, 3.0, 1.0, 4.0, 2.0, 5.0],
            ),
            (
                c_str!("__import__('numpy').arange(6, dtype='float64').reshape(2, 3)[:, ::2]"),
                vec![0.0, 2.0, 3.0, 5.0],
            ),
            (
                c_str!("__import__('numpy').arange(6, dtype='float64')[::-1]"),
                vec![5.0, 4.0, 3.0, 2.0, 1.0, 0.0],
            ),
        ] {
            let mut tensor: PyArrayF64 = py
                .eval(expression, None, None)
                .unwrap()
                .cast_into::<numpy::PyArray<f64, numpy::IxDyn>>()
                .unwrap()
                .unbind();
            assert!(!tensor.is_contiguous());
            let alias = tensor.clone_ref(py);
            let pointer = tensor.as_ptr();
            let shape = tensor.shape().into_owned();
            let guard = alias
                .bind(py)
                .try_readwrite()
                .expect("fixture mutable borrow");
            let result = std::panic::catch_unwind(AssertUnwindSafe(|| tensor.ensure_contiguous()));
            let error = result
                .expect("repacking must return a typed borrow error")
                .expect_err("repacking must not copy around a mutable borrow");
            assert!(matches!(
                error,
                gymnasium_core::GymnasiumError::ValueError(_)
            ));
            assert!(error.to_string().contains("borrow"), "{error}");
            assert_eq!(tensor.as_ptr(), pointer);
            assert_eq!(tensor.shape().as_ref(), shape);
            assert!(!tensor.is_contiguous());
            drop(guard);
            tensor.ensure_contiguous().unwrap();
            assert_ne!(tensor.as_ptr(), pointer);
            assert_eq!(tensor.shape().as_ref(), shape);
            assert!(tensor.is_contiguous());
            assert_eq!(tensor.to_vec().unwrap(), expected);
            assert_eq!(alias.to_vec().unwrap(), expected);
            assert!(!alias.is_contiguous());
        }
    });
}

#[cfg(feature = "numpy")]
#[test]
fn numpy_shape_errors_and_contiguity_repair_are_fallible() {
    type PyArrayF64 = pyo3::Py<numpy::PyArray<f64, numpy::IxDyn>>;

    pyo3::Python::initialize();

    let bad_shape = <PyArrayF64 as TensorLike<f64>>::from_shape_vec(&[2, 2], vec![1.0, 2.0, 3.0]);
    assert!(bad_shape.is_err());

    pyo3::Python::attach(|py| {
        use pyo3::ffi::c_str;

        let view = py
            .eval(
                c_str!("__import__('numpy').arange(6, dtype='float64').reshape(2, 3)[:, ::2]"),
                None,
                None,
            )
            .unwrap()
            .cast_into::<numpy::PyArray<f64, numpy::IxDyn>>()
            .unwrap();
        let mut tensor = view.to_owned().unbind();

        assert!(!<PyArrayF64 as TensorLike<f64>>::is_contiguous(&tensor));

        <PyArrayF64 as TensorLike<f64>>::ensure_contiguous(&mut tensor).unwrap();

        assert!(<PyArrayF64 as TensorLike<f64>>::is_contiguous(&tensor));
        assert_eq!(tensor.to_vec().unwrap(), vec![0.0, 2.0, 3.0, 5.0]);
    });
}

/// Regression test for a C/F-contiguity bug: NumPy's own `is_contiguous` is true for
/// EITHER C-contiguous (row-major) OR Fortran-contiguous (column-major) arrays. A
/// Fortran-contiguous array's raw memory order does not match its logical (row-major)
/// shape, so treating it as already-contiguous would silently transpose the data instead
/// of repacking it. `TensorLike::is_contiguous`/`ensure_contiguous`/`to_vec`
/// must all be based on C-contiguity specifically.
#[cfg(feature = "numpy")]
#[test]
fn numpy_fortran_contiguous_array_is_not_treated_as_row_major_contiguous() {
    type PyArrayF64 = pyo3::Py<numpy::PyArray<f64, numpy::IxDyn>>;

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        use pyo3::ffi::c_str;

        // Fortran-contiguous 2x3 array holding logical row-major values
        // [[0, 1, 2], [3, 4, 5]], but stored in memory as [0, 3, 1, 4, 2, 5].
        let view = py
            .eval(
                c_str!(
                    "__import__('numpy').asfortranarray(\
                     __import__('numpy').arange(6, dtype='float64').reshape(2, 3))"
                ),
                None,
                None,
            )
            .unwrap()
            .cast_into::<numpy::PyArray<f64, numpy::IxDyn>>()
            .unwrap();
        let mut tensor = view.to_owned().unbind();

        // NumPy's array is BOTH "contiguous" in the loose (C-or-F) sense and F-contiguous,
        // but it is not C-contiguous, so `TensorLike::is_contiguous` must report false.
        assert!(!<PyArrayF64 as TensorLike<f64>>::is_contiguous(&tensor));

        // `to_vec` must repack into logical row-major order rather than exporting the raw
        // column-major memory ([0, 3, 1, 4, 2, 5]).
        assert_eq!(tensor.to_vec().unwrap(), vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);

        // `ensure_contiguous` must repack in place to C order for the same reason.
        <PyArrayF64 as TensorLike<f64>>::ensure_contiguous(&mut tensor).unwrap();
        assert!(<PyArrayF64 as TensorLike<f64>>::is_contiguous(&tensor));
        assert_eq!(tensor.to_vec().unwrap(), vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
    });
}

#[cfg(feature = "numpy")]
#[test]
fn numpy_to_vec_exports_noncontiguous_views_without_mutating() {
    type PyArrayF32 = pyo3::Py<numpy::PyArray<f32, numpy::IxDyn>>;

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        use pyo3::ffi::c_str;

        let view = py
            .eval(
                c_str!("__import__('numpy').arange(6, dtype='float32').reshape(2, 3)[:, ::2]"),
                None,
                None,
            )
            .unwrap()
            .cast_into::<numpy::PyArray<f32, numpy::IxDyn>>()
            .unwrap();
        let tensor = view.to_owned().unbind();

        assert!(!<PyArrayF32 as TensorLike<f32>>::is_contiguous(&tensor));
        assert_eq!(tensor.shape().as_ref(), &[2, 2]);
        assert_eq!(tensor.to_vec().unwrap(), vec![0.0, 2.0, 3.0, 5.0]);
        assert!(!<PyArrayF32 as TensorLike<f32>>::is_contiguous(&tensor));
    });
}

/// A zero-length NumPy array may carry a null or dangling data pointer. Owned
/// export and replacement must handle it without constructing a borrowed slice.
#[cfg(feature = "numpy")]
#[test]
fn numpy_empty_array_owned_roundtrip_is_safe() {
    type PyArrayF32 = pyo3::Py<numpy::PyArray<f32, numpy::IxDyn>>;

    pyo3::Python::initialize();

    let mut empty = <PyArrayF32 as TensorLike<f32>>::from_vec(Vec::<f32>::new()).unwrap();
    assert_eq!(empty.shape().as_ref(), &[0]);
    assert!(<PyArrayF32 as TensorLike<f32>>::is_contiguous(&empty));
    assert_eq!(empty.to_vec().unwrap(), [] as [f32; 0]);
    empty.replace_from_vec(Vec::new()).unwrap();
    assert_eq!(empty.to_vec().unwrap(), [] as [f32; 0]);
}

/// NumPy can expose contiguous arrays whose data pointer is not aligned for the element
/// type (e.g. a `frombuffer` view starting at a non-aligned byte offset). Safe owned
/// export must reject such arrays rather than constructing an unaligned slice.
#[cfg(feature = "numpy")]
#[test]
fn numpy_unaligned_contiguous_array_is_rejected_by_owned_export() {
    type PyArrayF32 = pyo3::Py<numpy::PyArray<f32, numpy::IxDyn>>;

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        use pyo3::ffi::c_str;

        // A 12-byte window (three `float32`s) viewed from a writable byte buffer starting
        // at byte offset 1: C-contiguous, but its data pointer is odd and therefore never
        // 4-byte aligned for `f32`.
        let view = py
            .eval(
                c_str!("__import__('numpy').frombuffer(bytearray(13), dtype='float32', offset=1)"),
                None,
                None,
            )
            .unwrap()
            .cast_into::<numpy::PyArray<f32, numpy::IxDyn>>()
            .unwrap();
        let tensor = view.to_owned().unbind();

        // The array is contiguous in the C sense, so alignment is the decisive gate.
        assert!(<PyArrayF32 as TensorLike<f32>>::is_contiguous(&tensor));
        assert!(tensor.to_vec().is_err());
    });
}

#[cfg(feature = "numpy")]
#[test]
fn numpy_scalar_metadata_and_dtype_mismatch_are_explicit() {
    type PyArrayF32 = pyo3::Py<numpy::PyArray<f32, numpy::IxDyn>>;

    pyo3::Python::initialize();

    let scalar = <PyArrayF32 as TensorLike<f32>>::from_shape_vec(&[], vec![1.5]).unwrap();
    assert_eq!(scalar.shape().as_ref(), &[] as &[usize]);
    assert_eq!(scalar.to_vec().unwrap(), vec![1.5]);

    let metadata = scalar.metadata();
    assert_eq!(metadata.backend, BackendKind::NumPy);
    assert_eq!(metadata.device, DeviceKind::Cpu);
    assert_eq!(metadata.dtype, std::any::type_name::<f32>());
    assert_eq!(metadata.shape, Vec::<usize>::new());
    assert!(metadata.is_contiguous);

    pyo3::Python::attach(|py| {
        use pyo3::ffi::c_str;

        let float64_array = py
            .eval(
                c_str!("__import__('numpy').array([1.0], dtype='float64')"),
                None,
                None,
            )
            .unwrap();
        let dtype_error = float64_array.cast_into::<numpy::PyArray<f32, numpy::IxDyn>>();
        assert!(dtype_error.is_err());
    });
}
