//! Borrowed host views: the `with_host_read`/`with_host_write` tri-state (borrowed / absent / detected conflict) across every backend.

#[cfg(any(feature = "burn", feature = "ndarray", feature = "numpy"))]
use gymnasium_core::TensorLike;

#[cfg(feature = "ndarray")]
use crate::{ArrayF32, ArrayI32};

// ---------------------------------------------------------------------------
// Borrowed host views (`with_host_read` / `with_host_write`).
//
// Contract: `Ok(Some(_))` = a provider guard was held for the closure's whole
// duration; `Ok(None)` = no sound borrowed path (caller falls back to the owned
// `to_vec`/`replace_from_vec` round-trip); `Err` = the provider DETECTED an
// aliasing/borrow conflict, which must never degrade into a silent copy.
// ---------------------------------------------------------------------------

#[cfg(feature = "ndarray")]
#[test]
fn ndarray_host_views_borrow_standard_layout_and_refuse_foreign_layout() {
    let mut tensor =
        <ArrayF32 as TensorLike<f32>>::from_shape_vec(&[2, 2], vec![1.0, 2.0, 3.0, 4.0])
            .expect("2x2 ndarray tensor fixture has four values");

    // (1) the read view sees exactly what `to_vec` exports.
    let expected = tensor
        .to_vec()
        .expect("ndarray tensor exports owned values");
    let seen = tensor
        .with_host_read(<[f32]>::to_vec)
        .expect("standard-layout ndarray supports a borrowed read view");
    assert_eq!(seen, Some(expected));

    // (2) write-view mutations are visible to a subsequent `to_vec`.
    let touched = tensor
        .with_host_write(|values| {
            for value in values.iter_mut() {
                *value *= 10.0;
            }
            values.len()
        })
        .expect("standard-layout ndarray supports a borrowed write view");
    assert_eq!(touched, Some(4));
    assert_eq!(
        tensor
            .to_vec()
            .expect("ndarray tensor exports mutated values"),
        vec![10.0, 20.0, 30.0, 40.0]
    );

    // (3) a non-standard (transposed / column-major) layout has no sound
    // borrowed path: logical order != memory order.
    let mut transposed = tensor.reversed_axes();
    assert!(!ndarray::Array::is_standard_layout(&transposed));
    assert_eq!(
        transposed
            .with_host_read(<[f32]>::to_vec)
            .expect("borrowed host read view succeeds"),
        None
    );
    assert_eq!(
        transposed
            .with_host_write(|values| values.len())
            .expect("borrowed host write view succeeds"),
        None
    );
    // The refusal must not have disturbed the values.
    assert_eq!(
        transposed.to_vec().expect("tensor exports owned values"),
        vec![10.0, 30.0, 20.0, 40.0]
    );
}

#[cfg(feature = "ndarray")]
#[test]
fn ndarray_host_views_handle_zero_length_tensors() {
    let mut tensor = <ArrayI32 as TensorLike<i32>>::from_shape_vec(&[0], Vec::new())
        .expect("tensor fixture has a valid shape");
    assert_eq!(
        tensor
            .with_host_read(<[i32]>::to_vec)
            .expect("borrowed host read view succeeds"),
        Some(vec![])
    );
    assert_eq!(
        tensor
            .with_host_write(|values| values.len())
            .expect("borrowed host write view succeeds"),
        Some(0)
    );
}

#[cfg(feature = "burn")]
#[test]
fn burn_host_data_views_read_and_write_in_place() {
    use gymnasium_core::backend::burn::BurnTensor;

    let mut tensor =
        <BurnTensor<f32> as TensorLike<f32>>::from_shape_vec(&[2, 2], vec![1.0, 2.0, 3.0, 4.0])
            .expect("tensor fixture has a valid shape");

    let expected = tensor.to_vec().expect("tensor exports owned values");
    assert_eq!(
        tensor
            .with_host_read(<[f32]>::to_vec)
            .expect("borrowed host read view succeeds"),
        Some(expected)
    );

    let touched = tensor
        .with_host_write(|values| {
            for value in values.iter_mut() {
                *value += 0.5;
            }
            values.len()
        })
        .expect("borrowed host write view succeeds");
    assert_eq!(touched, Some(4));
    assert_eq!(
        tensor.to_vec().expect("tensor exports owned values"),
        vec![1.5, 2.5, 3.5, 4.5]
    );
}

/// Ranked, potentially device-resident Burn tensors inherit the `Ok(None)`
/// defaults: their storage is not a host slice.
#[cfg(feature = "burn")]
#[test]
fn ranked_burn_tensor_has_no_borrowed_host_view() {
    type RankedBurnTensor1 = burn::tensor::Tensor<1>;

    let mut tensor =
        <RankedBurnTensor1 as TensorLike<f32>>::from_shape_vec(&[3], vec![1.0, 2.0, 3.0])
            .expect("tensor fixture has a valid shape");
    assert_eq!(
        <RankedBurnTensor1 as TensorLike<f32>>::with_host_read(&tensor, <[f32]>::to_vec)
            .expect("borrowed host read view succeeds"),
        None
    );
    assert_eq!(
        <RankedBurnTensor1 as TensorLike<f32>>::with_host_write(&mut tensor, |values| values.len())
            .expect("borrowed host write view succeeds"),
        None
    );
}

#[cfg(feature = "numpy")]
#[test]
fn numpy_host_views_read_write_and_refuse_noncontiguous() {
    type PyArrayF64 = pyo3::Py<numpy::PyArray<f64, numpy::IxDyn>>;

    pyo3::Python::initialize();

    let mut tensor =
        <PyArrayF64 as TensorLike<f64>>::from_shape_vec(&[2, 2], vec![1.0, 2.0, 3.0, 4.0])
            .expect("tensor fixture has a valid shape");

    // (1) read view == `to_vec`.
    let expected = tensor.to_vec().expect("tensor exports owned values");
    assert_eq!(
        tensor
            .with_host_read(<[f64]>::to_vec)
            .expect("borrowed host read view succeeds"),
        Some(expected)
    );

    // (2) write view mutation is visible to `to_vec`.
    let touched = tensor
        .with_host_write(|values| {
            for value in values.iter_mut() {
                *value *= 2.0;
            }
            values.len()
        })
        .expect("borrowed host write view succeeds");
    assert_eq!(touched, Some(4));
    assert_eq!(
        tensor.to_vec().expect("tensor exports owned values"),
        vec![2.0, 4.0, 6.0, 8.0]
    );

    // Zero-length arrays are borrowable without touching data pointers.
    let mut empty = <PyArrayF64 as TensorLike<f64>>::from_shape_vec(&[0], Vec::new())
        .expect("tensor fixture has a valid shape");
    assert_eq!(
        empty
            .with_host_read(<[f64]>::to_vec)
            .expect("borrowed host read view succeeds"),
        Some(vec![])
    );
    assert_eq!(
        empty
            .with_host_write(|values| values.len())
            .expect("borrowed host write view succeeds"),
        Some(0)
    );

    // (3) non-C-contiguous arrays have no sound borrowed path.
    pyo3::Python::attach(|py| {
        use pyo3::ffi::c_str;

        let view = py
            .eval(
                c_str!("__import__('numpy').arange(6, dtype='float64').reshape(2, 3)[:, ::2]"),
                None,
                None,
            )
            .expect("Python array-view fixture evaluates")
            .cast_into::<numpy::PyArray<f64, numpy::IxDyn>>()
            .expect("Python array-view fixture returns the expected array type");
        let mut strided = view.clone().unbind();
        assert!(!<PyArrayF64 as TensorLike<f64>>::is_contiguous(&strided));
        assert_eq!(
            strided
                .with_host_read(<[f64]>::to_vec)
                .expect("borrowed host read view succeeds"),
            None
        );
        assert_eq!(
            strided
                .with_host_write(|values| values.len())
                .expect("borrowed host write view succeeds"),
            None
        );
        assert_eq!(
            strided.to_vec().expect("tensor exports owned values"),
            vec![0.0, 2.0, 3.0, 5.0]
        );
    });
}

/// (4) Aliasing-refusal proof: while a mutable NumPy borrow is outstanding,
/// `with_host_read` must report the conflict as an error rather than silently
/// copying around it (the conflict case of the borrowed/absent/conflict split).
#[cfg(feature = "numpy")]
#[test]
fn numpy_host_read_refuses_while_array_is_mutably_borrowed() {
    use gymnasium_core::GymnasiumError;
    use numpy::PyArrayMethods;

    type PyArrayF64 = pyo3::Py<numpy::PyArray<f64, numpy::IxDyn>>;

    pyo3::Python::initialize();

    let mut tensor = <PyArrayF64 as TensorLike<f64>>::from_shape_vec(&[3], vec![1.0, 2.0, 3.0])
        .expect("tensor fixture has a valid shape");

    pyo3::Python::attach(|py| {
        let bound = tensor.bind(py);
        let mut guard = bound
            .try_readwrite()
            .expect("a fresh array must be mutably borrowable");
        guard
            .as_slice_mut()
            .expect("contiguous NumPy view exposes a mutable slice")[0] = 9.0;

        let read_error = tensor
            .with_host_read(<[f64]>::to_vec)
            .expect_err("an outstanding mutable borrow must be reported, not copied around");
        assert!(matches!(read_error, GymnasiumError::ValueError(_)));
        assert!(read_error.to_string().contains("borrow"));

        let write_error = tensor
            .with_host_write(|values| values.len())
            .expect_err("an outstanding mutable borrow must be reported, not copied around");
        assert!(matches!(write_error, GymnasiumError::ValueError(_)));
        assert!(write_error.to_string().contains("borrow"));
    });

    // Once the guard is dropped the borrowed path works again.
    assert_eq!(
        tensor
            .with_host_read(<[f64]>::to_vec)
            .expect("borrowed host read view succeeds"),
        Some(vec![9.0, 2.0, 3.0])
    );
}

/// (5) `with_host_write` mutates IN PLACE: the `Py` pointer identity is
/// unchanged and a pre-existing second handle on the same array observes the
/// new values. `replace_from_vec` is the contrast — it rebinds to fresh
/// storage, leaving the old handle behind.
#[cfg(feature = "numpy")]
#[test]
fn numpy_host_write_mutates_in_place_while_replace_from_vec_rebinds() {
    type PyArrayF64 = pyo3::Py<numpy::PyArray<f64, numpy::IxDyn>>;

    pyo3::Python::initialize();

    let mut tensor =
        <PyArrayF64 as TensorLike<f64>>::from_shape_vec(&[2, 2], vec![1.0, 2.0, 3.0, 4.0])
            .expect("tensor fixture has a valid shape");
    let alias = pyo3::Python::attach(|py| tensor.clone_ref(py));
    let pointer_before = tensor.as_ptr();

    let touched = tensor
        .with_host_write(|values| {
            for value in values.iter_mut() {
                *value *= 10.0;
            }
            values.len()
        })
        .expect("borrowed host write view succeeds");
    assert_eq!(touched, Some(4));

    assert_eq!(
        tensor.as_ptr(),
        pointer_before,
        "with_host_write must not rebind the Python object"
    );
    assert_eq!(
        alias.to_vec().expect("tensor exports owned values"),
        vec![10.0, 20.0, 30.0, 40.0],
        "a pre-existing handle must observe the in-place mutation"
    );

    tensor
        .replace_from_vec(vec![0.0, 0.0, 0.0, 0.0])
        .expect("tensor replacement succeeds");
    assert_ne!(
        tensor.as_ptr(),
        pointer_before,
        "replace_from_vec rebinds to fresh storage"
    );
    assert_eq!(
        alias.to_vec().expect("tensor exports owned values"),
        vec![10.0, 20.0, 30.0, 40.0],
        "the old handle keeps the pre-replacement values"
    );
}

/// Opaque Python object storage inherits the `Ok(None)` defaults.
#[cfg(feature = "python")]
#[test]
fn py_tensor_has_no_borrowed_host_view() {
    use gymnasium_core::{PyTensor, TensorLike};

    pyo3::Python::initialize();

    let mut tensor = <PyTensor<f32> as TensorLike<f32>>::from_shape_vec(&[2], vec![1.0, 2.5])
        .expect("tensor fixture has a valid shape");
    assert_eq!(
        tensor
            .with_host_read(<[f32]>::to_vec)
            .expect("borrowed host read view succeeds"),
        None
    );
    assert_eq!(
        tensor
            .with_host_write(|values| values.len())
            .expect("borrowed host write view succeeds"),
        None
    );
}

/// Borrowed/absent split: a read-only NumPy array is a permanent capability ABSENCE, not a
/// detected aliasing conflict. `with_host_write` therefore returns `Ok(None)`
/// (the caller falls back to the rebinding `replace_from_vec`), while reading
/// stays fully borrowable.
#[cfg(feature = "numpy")]
#[test]
fn numpy_read_only_array_has_no_borrowed_write_path_but_stays_readable() {
    use pyo3::types::{PyAnyMethods, PyDict, PyDictMethods};

    type PyArrayF64 = pyo3::Py<numpy::PyArray<f64, numpy::IxDyn>>;

    pyo3::Python::initialize();

    let mut tensor = pyo3::Python::attach(|py| {
        use pyo3::ffi::c_str;

        let array = py
            .eval(
                c_str!("__import__('numpy').arange(4, dtype='float64')"),
                None,
                None,
            )
            .expect("Python array-view fixture evaluates");
        let kwargs = PyDict::new(py);
        kwargs.set_item("write", false).unwrap();
        array.call_method("setflags", (), Some(&kwargs)).unwrap();

        array
            .cast_into::<numpy::PyArray<f64, numpy::IxDyn>>()
            .expect("Python array-view fixture returns the expected array type")
            .unbind()
    });

    // Reading a read-only array is perfectly sound.
    assert_eq!(
        tensor
            .with_host_read(<[f64]>::to_vec)
            .expect("borrowed host read view succeeds"),
        Some(vec![0.0, 1.0, 2.0, 3.0])
    );

    // Writing has no borrowed path — absence, not an error.
    let pointer_before = tensor.as_ptr();
    assert_eq!(
        tensor
            .with_host_write(|values| values.len())
            .expect("borrowed host write view succeeds"),
        None,
        "a read-only array must report absence, not an aliasing conflict"
    );

    // ... and the documented fallback works: `replace_from_vec` rebinds to a
    // fresh, writeable array.
    <PyArrayF64 as TensorLike<f64>>::replace_from_vec(&mut tensor, vec![9.0, 8.0, 7.0, 6.0])
        .expect("replacement NumPy tensor storage is allocated");
    assert_ne!(tensor.as_ptr(), pointer_before);
    assert_eq!(
        tensor.to_vec().expect("tensor exports owned values"),
        vec![9.0, 8.0, 7.0, 6.0]
    );
    assert_eq!(
        tensor
            .with_host_write(|values| values.len())
            .expect("borrowed host write view succeeds"),
        Some(4),
        "the rebound array is writeable again"
    );
}

/// Companion to `numpy_fortran_contiguous_array_is_not_treated_as_row_major_contiguous`
/// for the borrowed-view methods.
///
/// A Fortran-contiguous array is "contiguous" in rust-numpy's loose (C OR F)
/// sense, so its raw memory IS a valid slice — but that slice is in
/// column-major order and does NOT match the logical row-major sequence
/// `with_host_read`/`with_host_write` promise. Loosening the C-contiguity
/// pre-gate would therefore hand callers silently transposed data instead of
/// refusing, which the strided `[:, ::2]` fixture cannot catch (that view is
/// neither C- nor F-contiguous and would be rejected either way).
#[cfg(feature = "numpy")]
#[test]
fn numpy_fortran_contiguous_array_has_no_borrowed_host_view() {
    type PyArrayF64 = pyo3::Py<numpy::PyArray<f64, numpy::IxDyn>>;

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        use numpy::PyUntypedArrayMethods;
        use pyo3::ffi::c_str;

        // Logical row-major values [[0, 1, 2], [3, 4, 5]], stored in memory as
        // [0, 3, 1, 4, 2, 5].
        let view = py
            .eval(
                c_str!(
                    "__import__('numpy').asfortranarray(\
                     __import__('numpy').arange(6, dtype='float64').reshape(2, 3))"
                ),
                None,
                None,
            )
            .expect("Python array-view fixture evaluates")
            .cast_into::<numpy::PyArray<f64, numpy::IxDyn>>()
            .expect("Python array-view fixture returns the expected array type");
        let mut tensor = view.clone().unbind();

        // Precondition: the raw memory IS borrowable, it is just in the wrong order.
        assert!(PyUntypedArrayMethods::is_fortran_contiguous(&view));
        assert!(!<PyArrayF64 as TensorLike<f64>>::is_contiguous(&tensor));

        assert_eq!(
            tensor
                .with_host_read(<[f64]>::to_vec)
                .expect("borrowed host read view succeeds"),
            None,
            "an F-contiguous array must be refused, never exposed as [0, 3, 1, 4, 2, 5]"
        );
        assert_eq!(
            tensor
                .with_host_write(|values| values.len())
                .expect("borrowed host write view succeeds"),
            None,
            "an F-contiguous array must be refused rather than written through in memory order"
        );

        // The refusal left the array untouched; the owned fallback still repacks correctly.
        assert_eq!(
            tensor.to_vec().expect("tensor exports owned values"),
            vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
        );
    });
}

#[cfg(feature = "burn")]
#[test]
#[allow(
    deprecated,
    reason = "qualify the requested Burn NdArray provider line"
)]
fn burn_host_views_reject_unchecked_dtype_mismatch_without_calling_closures() {
    use gymnasium_core::{BurnTensor, GymnasiumError};
    type Ranked = burn::tensor::Tensor<1>;
    let values = vec![1.0 + 2.0_f64.powi(-40), 1.0e100];
    // Per-tensor dtype avoids changing the backend's global device policy.
    let ranked = Ranked::from_data(
        burn::tensor::TensorData::new(values.clone(), [2]),
        (
            &burn::tensor::Device::new(burn_ndarray::NdArrayDevice::Cpu),
            burn::tensor::DType::F64,
        ),
    );
    let mut host = BurnTensor::<f32>::from_ranked(ranked);
    let called = std::cell::Cell::new(false);
    assert!(matches!(
        host.with_host_read(|_| called.set(true)),
        Err(GymnasiumError::TypeError(_))
    ));
    assert!(matches!(
        host.with_host_write(|_| called.set(true)),
        Err(GymnasiumError::TypeError(_))
    ));
    assert!(!called.get());
    assert_eq!(host.as_data().dtype(), burn::tensor::DType::F64);
    assert_eq!(
        host.as_data()
            .to_vec::<f64>()
            .expect("tensor exports owned values"),
        values
    );
}

#[cfg(feature = "burn")]
#[test]
fn burn_host_views_handle_zero_length_tensors() {
    use gymnasium_core::backend::burn::BurnTensor;

    let mut tensor = <BurnTensor<f32> as TensorLike<f32>>::from_shape_vec(&[0], Vec::new())
        .expect("tensor fixture has a valid shape");
    assert_eq!(
        tensor
            .with_host_read(<[f32]>::to_vec)
            .expect("borrowed host read view succeeds"),
        Some(vec![])
    );
    assert_eq!(
        tensor
            .with_host_write(|values| values.len())
            .expect("borrowed host write view succeeds"),
        Some(0)
    );
}
