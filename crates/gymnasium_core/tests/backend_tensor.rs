#[cfg(any(feature = "burn", feature = "ndarray"))]
use gymnasium_core::space::BoxSpace;
#[cfg(any(feature = "burn", feature = "ndarray", feature = "numpy"))]
use gymnasium_core::Space;
#[cfg(any(feature = "burn", feature = "ndarray"))]
use gymnasium_core::{batch_tensors, split_batched_tensor};
#[cfg(any(feature = "burn", feature = "ndarray", feature = "numpy"))]
use gymnasium_core::{BackendKind, DeviceKind, TensorLike};

#[cfg(feature = "ndarray")]
type ArrayF32 = ndarray::Array<f32, ndarray::IxDyn>;
#[cfg(feature = "ndarray")]
type ArrayI32 = ndarray::Array<i32, ndarray::IxDyn>;

#[cfg(feature = "ndarray")]
#[test]
fn ndarray_from_vec_and_shape_errors_are_fallible() {
    let tensor = <ArrayF32 as TensorLike<f32>>::from_vec(vec![1.0, 2.0, 3.0]).unwrap();
    assert_eq!(tensor.shape(), &[3]);
    assert_eq!(tensor.to_vec().unwrap(), vec![1.0, 2.0, 3.0]);

    let bad_shape = <ArrayF32 as TensorLike<f32>>::from_shape_vec(&[2, 2], vec![1.0, 2.0, 3.0]);
    assert!(bad_shape.is_err());
}

#[cfg(feature = "ndarray")]
#[test]
fn ndarray_metadata_scalar_space_and_batch_roundtrip() {
    let scalar = <ArrayF32 as TensorLike<f32>>::from_shape_vec(&[], vec![1.5]).unwrap();
    assert_eq!(scalar.shape(), &[] as &[usize]);
    assert_eq!(scalar.to_vec().unwrap(), vec![1.5]);

    let metadata = scalar.metadata();
    assert_eq!(metadata.backend, BackendKind::Ndarray);
    assert_eq!(metadata.device, DeviceKind::Cpu);
    assert_eq!(metadata.dtype, std::any::type_name::<f32>());
    assert_eq!(metadata.shape, Vec::<usize>::new());
    assert!(metadata.is_contiguous);

    let space: BoxSpace<f32> = BoxSpace::new_identical_bounds(vec![2], -2.0, 2.0).unwrap();
    let first = <ArrayF32 as TensorLike<f32>>::from_shape_vec(&[2], vec![-0.5, 0.25]).unwrap();
    let second = <ArrayF32 as TensorLike<f32>>::from_shape_vec(&[2], vec![0.75, 1.25]).unwrap();
    assert!(space.contains(&first));
    assert!(space.contains(&second));

    let batch = batch_tensors::<f32, ArrayF32>([&first, &second]).unwrap();
    assert_eq!(batch.shape(), &[2, 2]);
    assert_eq!(batch.to_vec().unwrap(), vec![-0.5, 0.25, 0.75, 1.25]);

    let split = split_batched_tensor::<f32, ArrayF32>(&batch, 2, &[2]).unwrap();
    assert_eq!(split[0].to_vec().unwrap(), first.to_vec().unwrap());
    assert_eq!(split[1].to_vec().unwrap(), second.to_vec().unwrap());
}

#[cfg(feature = "ndarray")]
#[test]
fn ndarray_ensure_contiguous_repacks_view_layout() {
    let mut tensor = ndarray::Array::from_shape_vec(ndarray::IxDyn(&[2, 3]), (0..6).collect())
        .unwrap()
        .reversed_axes();

    assert!(!<ArrayI32 as TensorLike<i32>>::is_contiguous(&tensor));

    <ArrayI32 as TensorLike<i32>>::ensure_contiguous(&mut tensor).unwrap();

    assert!(<ArrayI32 as TensorLike<i32>>::is_contiguous(&tensor));
    assert_eq!(tensor.to_vec().unwrap(), vec![0, 3, 1, 4, 2, 5]);
}

#[cfg(feature = "ndarray")]
#[test]
fn ndarray_to_vec_exports_noncontiguous_views_without_mutating() {
    let tensor = ndarray::Array::from_shape_vec(ndarray::IxDyn(&[2, 3]), (0..6).collect())
        .unwrap()
        .reversed_axes();

    assert!(!<ArrayI32 as TensorLike<i32>>::is_contiguous(&tensor));
    assert_eq!(tensor.shape(), &[3, 2]);
    assert_eq!(tensor.to_vec().unwrap(), vec![0, 3, 1, 4, 2, 5]);
    assert!(!<ArrayI32 as TensorLike<i32>>::is_contiguous(&tensor));
}

#[cfg(feature = "burn")]
#[test]
fn burn_ndarray_float_tensors_expose_metadata_spaces_and_batches() {
    use burn_ndarray::NdArrayDevice;
    use gymnasium_core::burn_tensor_from_shape_vec_on;

    type BurnTensor = gymnasium_core::BurnTensor<f32>;
    type BurnBackend = burn_ndarray::NdArray<f32>;
    type RankedBurnTensor2 = burn::tensor::Tensor<burn_ndarray::NdArray<f32>, 2>;

    let mut tensor =
        <BurnTensor as TensorLike<f32>>::from_shape_vec(&[2, 2], vec![1.0, 2.0, 3.0, 4.0]).unwrap();

    assert_eq!(
        <BurnTensor as TensorLike<f32>>::shape(&tensor).as_ref(),
        &[2, 2]
    );
    assert_eq!(tensor.to_vec().unwrap(), vec![1.0, 2.0, 3.0, 4.0]);

    let metadata = tensor.metadata();
    assert_eq!(metadata.backend, BackendKind::BurnData);
    assert_eq!(metadata.device, DeviceKind::Cpu);
    assert_eq!(metadata.shape, vec![2, 2]);
    assert!(metadata.is_contiguous);

    <BurnTensor as TensorLike<f32>>::ensure_contiguous(&mut tensor).unwrap();
    tensor.replace_from_vec(vec![4.0, 3.0, 2.0, 1.0]).unwrap();
    assert_eq!(tensor.to_vec().unwrap(), vec![4.0, 3.0, 2.0, 1.0]);

    let target_device = NdArrayDevice::Cpu;
    let ranked: RankedBurnTensor2 = tensor.clone().into_ranked_on(&target_device).unwrap();
    let ranked_metadata = <RankedBurnTensor2 as TensorLike<f32>>::metadata(&ranked);
    assert_eq!(ranked_metadata.backend, BackendKind::Burn);
    match ranked_metadata.device {
        DeviceKind::Provider { backend, device } => {
            assert!(backend.contains("burn_ndarray"));
            assert_eq!(device, "Cpu");
        }
        other => panic!("unexpected ranked Burn device metadata: {other:?}"),
    }
    assert_eq!(
        <RankedBurnTensor2 as TensorLike<f32>>::shape(&ranked).as_ref(),
        &[2, 2]
    );
    assert_eq!(
        <RankedBurnTensor2 as TensorLike<f32>>::to_vec(&ranked).unwrap(),
        vec![4.0, 3.0, 2.0, 1.0]
    );
    let device = burn::tensor::Tensor::device(&ranked);
    let mut ranked = ranked;
    ranked.replace_from_vec(vec![1.0, 2.0, 3.0, 4.0]).unwrap();
    assert_eq!(burn::tensor::Tensor::device(&ranked), device);
    assert_eq!(
        <RankedBurnTensor2 as TensorLike<f32>>::to_vec(&ranked).unwrap(),
        vec![1.0, 2.0, 3.0, 4.0]
    );
    let dynamic_roundtrip = BurnTensor::from_ranked(ranked);
    assert_eq!(
        dynamic_roundtrip.to_vec().unwrap(),
        vec![1.0, 2.0, 3.0, 4.0]
    );

    let explicit: RankedBurnTensor2 = burn_tensor_from_shape_vec_on::<f32, BurnBackend, 2>(
        &[2, 1],
        vec![5.0, 6.0],
        &target_device,
    )
    .unwrap();
    assert_eq!(
        <RankedBurnTensor2 as TensorLike<f32>>::to_vec(&explicit).unwrap(),
        vec![5.0, 6.0]
    );

    let wrong_rank =
        burn_tensor_from_shape_vec_on::<f32, BurnBackend, 2>(&[2], vec![1.0, 2.0], &target_device);
    let error = match wrong_rank {
        Ok(_) => panic!("wrong-rank explicit Burn construction should fail"),
        Err(error) => error.to_string(),
    };
    assert!(error.contains("rank 2"));

    let wrong_len = burn_tensor_from_shape_vec_on::<f32, BurnBackend, 2>(
        &[2, 2],
        vec![1.0, 2.0, 3.0],
        &target_device,
    );
    let error = match wrong_len {
        Ok(_) => panic!("wrong-length explicit Burn construction should fail"),
        Err(error) => error.to_string(),
    };
    assert!(error.contains("expects 4 value(s), got 3"));

    let space: BoxSpace<f32> = BoxSpace::new_identical_bounds(vec![2], -2.0, 2.0).unwrap();
    let first = <BurnTensor as TensorLike<f32>>::from_shape_vec(&[2], vec![-0.5, 0.25]).unwrap();
    let second = <BurnTensor as TensorLike<f32>>::from_shape_vec(&[2], vec![0.75, 1.25]).unwrap();
    assert!(space.contains(&first));
    assert!(space.contains(&second));

    let batch = batch_tensors::<f32, BurnTensor>([&first, &second]).unwrap();
    assert_eq!(
        <BurnTensor as TensorLike<f32>>::shape(&batch).as_ref(),
        &[2, 2]
    );
    assert_eq!(batch.to_vec().unwrap(), vec![-0.5, 0.25, 0.75, 1.25]);

    let split = split_batched_tensor::<f32, BurnTensor>(&batch, 2, &[2]).unwrap();
    assert_eq!(split[0].to_vec().unwrap(), first.to_vec().unwrap());
    assert_eq!(split[1].to_vec().unwrap(), second.to_vec().unwrap());
}

#[cfg(all(feature = "ndarray", feature = "burn"))]
#[test]
fn tensorlike_from_tensor_converts_ndarray_burn_and_repacks_layout() {
    type BurnTensor = gymnasium_core::BurnTensor<f32>;

    let source: ArrayF32 =
        ndarray::Array::from_shape_vec(ndarray::IxDyn(&[2, 3]), vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
            .unwrap()
            .reversed_axes();

    assert!(!<ArrayF32 as TensorLike<f32>>::is_contiguous(&source));

    let burn = BurnTensor::from_tensor(source).unwrap();

    assert_eq!(burn.metadata().backend, BackendKind::BurnData);
    assert_eq!(burn.metadata().device, DeviceKind::Cpu);
    assert_eq!(burn.shape().as_ref(), &[3, 2]);
    assert_eq!(burn.to_vec().unwrap(), vec![0.0, 3.0, 1.0, 4.0, 2.0, 5.0]);

    let roundtrip = <ArrayF32 as TensorLike<f32>>::from_tensor(burn).unwrap();
    assert_eq!(roundtrip.shape(), &[3, 2]);
    assert_eq!(
        roundtrip.to_vec().unwrap(),
        vec![0.0, 3.0, 1.0, 4.0, 2.0, 5.0]
    );
}

#[cfg(all(feature = "ndarray", feature = "numpy"))]
#[test]
fn tensorlike_from_tensor_converts_ndarray_numpy_and_noncontiguous_views() {
    type PyArrayF32 = pyo3::Py<numpy::PyArray<f32, numpy::IxDyn>>;

    pyo3::Python::initialize();

    let source =
        <ArrayF32 as TensorLike<f32>>::from_shape_vec(&[2, 2], vec![1.0, 2.0, 3.0, 4.0]).unwrap();
    let py_array = <PyArrayF32 as TensorLike<f32>>::from_tensor(source).unwrap();
    assert_eq!(py_array.metadata().backend, BackendKind::NumPy);
    assert_eq!(py_array.shape().as_ref(), &[2, 2]);

    let roundtrip = <ArrayF32 as TensorLike<f32>>::from_tensor(py_array).unwrap();
    assert_eq!(roundtrip.shape(), &[2, 2]);
    assert_eq!(roundtrip.to_vec().unwrap(), vec![1.0, 2.0, 3.0, 4.0]);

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

        let converted =
            <ArrayF32 as TensorLike<f32>>::from_tensor(view.to_owned().unbind()).unwrap();

        assert_eq!(converted.shape(), &[2, 2]);
        assert_eq!(converted.to_vec().unwrap(), vec![0.0, 2.0, 3.0, 5.0]);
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
    assert!(empty.to_vec().unwrap().is_empty());
    empty.replace_from_vec(Vec::new()).unwrap();
    assert!(empty.to_vec().unwrap().is_empty());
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

#[cfg(feature = "numpy")]
#[test]
fn python_gymnasium_env_observations_use_numpy_conversion() {
    use gymnasium_core::{space::SpaceSampleUniform, Env, PythonEnv, PythonEnvConfig, RenderMode};

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        if py.import("gymnasium").is_err() {
            eprintln!("Skipping Python Gymnasium smoke because gymnasium is not installed");
            return;
        }

        let mut env = PythonEnv::<f32>::new(PythonEnvConfig {
            env_id: "MountainCarContinuous-v0".to_string(),
            seed: Some(7),
            render_mode: RenderMode::None,
        })
        .unwrap();

        let reset = env.reset().unwrap();
        assert_eq!(reset.observation.metadata().backend, BackendKind::NumPy);
        assert_eq!(reset.observation.shape().as_ref(), &[2]);
        assert!(env.observation_space().contains(&reset.observation));

        let action = env.action_space().sample_seeded(11).unwrap();
        assert_eq!(action.metadata().backend, BackendKind::NumPy);
        assert_eq!(action.shape().as_ref(), &[1]);
        assert!(env.action_space().contains(&action));

        let step = env.step(action).unwrap();
        assert_eq!(step.observation.metadata().backend, BackendKind::NumPy);
        assert_eq!(step.observation.shape().as_ref(), &[2]);
        assert!(env.observation_space().contains(&step.observation));

        env.close().unwrap();
    });
}

#[cfg(feature = "numpy")]
#[test]
fn python_numpy_env_reports_render_output_context() {
    use gymnasium_core::{Env, PythonEnv, PythonEnvConfig, RenderMode};
    use pyo3::{
        ffi::c_str,
        types::{PyDict, PyDictMethods},
    };

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
import numpy as np

Box = type("Box", (), {})

class Env:
    def __init__(self):
        self.action_space = Box()
        self.action_space.shape = (1,)
        self.action_space.low = np.array([-1.0], dtype=np.float32)
        self.action_space.high = np.array([1.0], dtype=np.float32)
        self.observation_space = Box()
        self.observation_space.shape = (1,)
        self.observation_space.low = np.array([-1.0], dtype=np.float32)
        self.observation_space.high = np.array([1.0], dtype=np.float32)

    def reset(self, seed=None):
        return np.array([0.0], dtype=np.float32), {}

    def step(self, action):
        return np.array([0.0], dtype=np.float32), 0.0, False, False, {}

    def render(self):
        return "not a numpy array"

env = Env()
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .unwrap();

        let env_object = locals.get_item("env").unwrap().unwrap().unbind();
        let mut env = PythonEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "numpy-render-output-context".to_string(),
                seed: None,
                render_mode: RenderMode::Image,
            },
            env_object,
        )
        .unwrap();

        let err = match env.render() {
            Ok(_) => panic!("render output should require a NumPy array in image mode"),
            Err(err) => err,
        };
        assert!(
            err.to_string().contains("PythonEnv render output"),
            "unexpected error: {err}"
        );
        assert!(
            err.to_string().contains("not a NumPy array"),
            "unexpected error: {err}"
        );
    });
}

#[cfg(feature = "numpy")]
#[test]
fn python_step_errors_distinguish_preflight_from_post_provider_conversion() {
    use gymnasium_core::{
        Env, EnvironmentOperation, GymnasiumError, MutationDisposition, PythonEnv, PythonEnvConfig,
        RenderMode, TensorLike,
    };
    use pyo3::{
        ffi::c_str,
        types::{PyAnyMethods, PyDict, PyDictMethods},
    };

    type PyArrayF32 = pyo3::Py<numpy::PyArray<f32, numpy::IxDyn>>;

    pyo3::Python::initialize();
    pyo3::Python::attach(|py| {
        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
import numpy as np

Box = type("Box", (), {})

class Env:
    def __init__(self):
        self.action_space = Box()
        self.action_space.shape = (1,)
        self.action_space.low = np.array([-1.0], dtype=np.float32)
        self.action_space.high = np.array([1.0], dtype=np.float32)
        self.observation_space = Box()
        self.observation_space.shape = (1,)
        self.observation_space.low = np.array([-1.0], dtype=np.float32)
        self.observation_space.high = np.array([1.0], dtype=np.float32)
        self.step_calls = 0

    def reset(self, seed=None):
        return np.array([0.0], dtype=np.float32), {}

    def step(self, action):
        self.step_calls += 1
        return np.array([2.0], dtype=np.float32), 0.0, False, False, {}

    def close(self):
        pass

env = Env()
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .unwrap();

        let env_object = locals.get_item("env").unwrap().unwrap().unbind();
        let mut env = PythonEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "provider-mutation-disposition".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            env_object,
        )
        .unwrap();

        let conversion_error = env
            .step(<PyArrayF32 as TensorLike<f32>>::from_vec(vec![0.0]).unwrap())
            .err()
            .expect("out-of-space provider observation must fail conversion");
        assert!(matches!(
            conversion_error,
            GymnasiumError::EnvironmentOperationError {
                operation: EnvironmentOperation::Step,
                disposition: MutationDisposition::ProviderUnknown,
                ..
            }
        ));
        assert_eq!(
            env.env
                .bind(py)
                .getattr("step_calls")
                .unwrap()
                .extract::<usize>()
                .unwrap(),
            1
        );

        let preflight_error = env
            .step(<PyArrayF32 as TensorLike<f32>>::from_vec(vec![2.0]).unwrap())
            .err()
            .expect("out-of-space action must fail before provider call");
        assert!(matches!(
            preflight_error,
            GymnasiumError::EnvironmentOperationError {
                operation: EnvironmentOperation::Step,
                disposition: MutationDisposition::Unchanged,
                ..
            }
        ));
        assert_eq!(
            env.env
                .bind(py)
                .getattr("step_calls")
                .unwrap()
                .extract::<usize>()
                .unwrap(),
            1
        );
    });
}

#[cfg(feature = "numpy")]
#[test]
fn python_numpy_env_reports_render_fps_from_metadata() {
    use gymnasium_core::{Env, PythonEnv, PythonEnvConfig, RenderMode};
    use pyo3::{
        ffi::c_str,
        types::{PyDict, PyDictMethods},
    };

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
import numpy as np

Box = type("Box", (), {})

class Env:
    metadata = {"render_modes": ["human"], "render_fps": 50}

    def __init__(self):
        self.action_space = Box()
        self.action_space.shape = (1,)
        self.action_space.low = np.array([-1.0], dtype=np.float32)
        self.action_space.high = np.array([1.0], dtype=np.float32)
        self.observation_space = Box()
        self.observation_space.shape = (1,)
        self.observation_space.low = np.array([-1.0], dtype=np.float32)
        self.observation_space.high = np.array([1.0], dtype=np.float32)

    def reset(self, seed=None):
        return np.array([0.0], dtype=np.float32), {}

    def step(self, action):
        return np.array([0.0], dtype=np.float32), 0.0, False, False, {}

env = Env()
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .unwrap();

        let env_object = locals.get_item("env").unwrap().unwrap().unbind();
        let env = PythonEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "numpy-render-fps-metadata".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            env_object,
        )
        .unwrap();

        // Mirrors Python Gymnasium's own `env.metadata["render_fps"]` instead of reinventing it.
        assert_eq!(env.render_fps(), Some(50));
    });
}

#[cfg(feature = "numpy")]
#[test]
fn python_numpy_env_render_fps_is_none_without_metadata() {
    use gymnasium_core::{Env, PythonEnv, PythonEnvConfig, RenderMode};
    use pyo3::{
        ffi::c_str,
        types::{PyDict, PyDictMethods},
    };

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
import numpy as np

Box = type("Box", (), {})

class Env:
    def __init__(self):
        self.action_space = Box()
        self.action_space.shape = (1,)
        self.action_space.low = np.array([-1.0], dtype=np.float32)
        self.action_space.high = np.array([1.0], dtype=np.float32)
        self.observation_space = Box()
        self.observation_space.shape = (1,)
        self.observation_space.low = np.array([-1.0], dtype=np.float32)
        self.observation_space.high = np.array([1.0], dtype=np.float32)

    def reset(self, seed=None):
        return np.array([0.0], dtype=np.float32), {}

    def step(self, action):
        return np.array([0.0], dtype=np.float32), 0.0, False, False, {}

env = Env()
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .unwrap();

        let env_object = locals.get_item("env").unwrap().unwrap().unbind();
        let env = PythonEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "numpy-render-fps-missing-metadata".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            env_object,
        )
        .unwrap();

        assert_eq!(env.render_fps(), None);
    });
}

#[cfg(feature = "numpy")]
#[test]
fn python_numpy_env_render_image_is_not_tied_to_observation_dtype() {
    use gymnasium_core::{Env, PythonEnv, PythonEnvConfig, RenderMode, TensorLike};
    use pyo3::{
        ffi::c_str,
        types::{PyDict, PyDictMethods},
    };

    type PyArrayU8 = pyo3::Py<numpy::PyArray<u8, numpy::IxDyn>>;

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
import numpy as np

Box = type("Box", (), {})

class Env:
    def __init__(self):
        self.action_space = Box()
        self.action_space.shape = (1,)
        self.action_space.low = np.array([-1.0], dtype=np.float32)
        self.action_space.high = np.array([1.0], dtype=np.float32)
        self.observation_space = Box()
        self.observation_space.shape = (1,)
        self.observation_space.low = np.array([-1.0], dtype=np.float32)
        self.observation_space.high = np.array([1.0], dtype=np.float32)

    def reset(self, seed=None):
        return np.array([0.0], dtype=np.float32), {}

    def step(self, action):
        return np.array([0.0], dtype=np.float32), 0.0, False, False, {}

    def render(self):
        # Gymnasium's rgb_array render contract always returns a uint8 array,
        # regardless of the environment's observation dtype (float32 here).
        return np.array([[[1, 2, 3], [4, 5, 6]]], dtype=np.uint8)

env = Env()
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .unwrap();

        let env_object = locals.get_item("env").unwrap().unwrap().unbind();
        // The observation/action element type is `f32`, deliberately different
        // from the `uint8` render pixel type, to prove image rendering does
        // not depend on the adapter's `T`.
        let mut env = PythonEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "numpy-render-image-dtype".to_string(),
                seed: None,
                render_mode: RenderMode::Image,
            },
            env_object,
        )
        .unwrap();

        let render = env.render().unwrap();
        let image = render
            .opaque_ref::<PyArrayU8>()
            .expect("render output should be a uint8 NumPy array");
        assert_eq!(image.to_vec().unwrap(), vec![1, 2, 3, 4, 5, 6]);
    });
}

#[cfg(feature = "numpy")]
#[test]
fn python_numpy_discrete_action_env_passes_scalar_int_to_python_step() {
    use gymnasium_core::{Env, PythonDiscreteActionEnv, PythonEnvConfig, RenderMode, TensorLike};
    use pyo3::{
        ffi::c_str,
        types::{PyAnyMethods, PyDict, PyDictMethods},
    };

    type PyArrayUsize = pyo3::Py<numpy::PyArray<usize, numpy::IxDyn>>;

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
import numpy as np

Discrete = type("Discrete", (), {})
Box = type("Box", (), {})

class Env:
    def __init__(self):
        self.action_space = Discrete()
        self.action_space.n = np.int64(3)
        self.action_space.start = np.int64(1)
        self.observation_space = Box()
        self.observation_space.shape = (2,)
        self.observation_space.low = np.array([-10.0, -10.0], dtype=np.float32)
        self.observation_space.high = np.array([10.0, 10.0], dtype=np.float32)
        self.last_action = None
        self.last_action_type = None

    def reset(self, seed=None):
        self.seed = seed
        return np.array([0.0, 0.5], dtype=np.float32), {"seed": seed}

    def step(self, action):
        self.last_action = action
        self.last_action_type = type(action).__name__
        return np.array([float(action), 0.25], dtype=np.float32), 1.5, False, False, {"action": action}

env = Env()
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .unwrap();

        let env_object = locals.get_item("env").unwrap().unwrap().unbind();
        let mut env = PythonDiscreteActionEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "positive-numpy-discrete".to_string(),
                seed: Some(13),
                render_mode: RenderMode::None,
            },
            env_object,
        )
        .unwrap();

        let reset = env.reset().unwrap();
        assert_eq!(reset.observation.to_vec().unwrap(), vec![0.0, 0.5]);

        let action = <PyArrayUsize as TensorLike<usize>>::from_vec(vec![2]).unwrap();
        let step = env.step(action).unwrap();

        assert_eq!(step.observation.to_vec().unwrap(), vec![2.0, 0.25]);

        let py_env = env.env.bind(py);
        let last_action: usize = py_env.getattr("last_action").unwrap().extract().unwrap();
        let last_action_type: String = py_env
            .getattr("last_action_type")
            .unwrap()
            .extract()
            .unwrap();
        assert_eq!(last_action, 2);
        assert_eq!(last_action_type, "int");
    });
}

/// Regression test: the configured seed must apply to the FIRST `reset()` only
/// (matching Python Gymnasium), not to every reset. Previously every adapter
/// passed `cfg.seed` unconditionally on every reset, so a seeded env replayed
/// the exact same episode forever.
#[cfg(feature = "numpy")]
#[test]
fn python_numpy_python_envs_apply_configured_seed_only_on_first_reset() {
    use gymnasium_core::{
        Env, PythonDiscreteActionEnv, PythonEnv, PythonEnvConfig, PythonMultiBinaryActionEnv,
        PythonMultiDiscreteActionEnv, RenderMode,
    };
    use pyo3::{
        ffi::c_str,
        types::{PyAnyMethods, PyDict, PyDictMethods},
    };

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
import numpy as np

Discrete = type("Discrete", (), {})
MultiBinary = type("MultiBinary", (), {})
MultiDiscrete = type("MultiDiscrete", (), {})
Box = type("Box", (), {})

class SeedTrackingEnv:
    def __init__(self, action_space):
        self.action_space = action_space
        self.observation_space = Box()
        self.observation_space.shape = [2]
        self.observation_space.low = np.array([-10.0, -10.0], dtype=np.float32)
        self.observation_space.high = np.array([10.0, 10.0], dtype=np.float32)
        self.seeds_seen = []

    def reset(self, seed=None):
        self.seeds_seen.append(seed)
        return np.array([0.0, 0.5], dtype=np.float32), {}

box_action = Box()
box_action.shape = [1]
box_action.low = np.array([-1.0], dtype=np.float32)
box_action.high = np.array([1.0], dtype=np.float32)
continuous_env = SeedTrackingEnv(box_action)

discrete_action = Discrete()
discrete_action.n = 3
discrete_env = SeedTrackingEnv(discrete_action)

multibinary_action = MultiBinary()
multibinary_action.n = 2
multibinary_env = SeedTrackingEnv(multibinary_action)

multidiscrete_action = MultiDiscrete()
multidiscrete_action.nvec = [2, 3]
multidiscrete_env = SeedTrackingEnv(multidiscrete_action)
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .unwrap();

        let seeded_config = |env_id: &str| PythonEnvConfig {
            env_id: env_id.to_string(),
            seed: Some(13),
            render_mode: RenderMode::None,
        };

        let assert_seeded_once_then_unseeded = |py_env: &pyo3::Bound<'_, pyo3::PyAny>| {
            let seeds_seen: Vec<Option<u64>> =
                py_env.getattr("seeds_seen").unwrap().extract().unwrap();
            assert_eq!(seeds_seen, vec![Some(13), None]);
        };

        let continuous_object = locals.get_item("continuous_env").unwrap().unwrap().unbind();
        let mut continuous_env =
            PythonEnv::<f32>::from_py_env(seeded_config("seed-once-continuous"), continuous_object)
                .unwrap();
        continuous_env.reset().unwrap();
        continuous_env.reset().unwrap();
        assert_seeded_once_then_unseeded(continuous_env.env.bind(py));

        let discrete_object = locals.get_item("discrete_env").unwrap().unwrap().unbind();
        let mut discrete_env = PythonDiscreteActionEnv::<f32>::from_py_env(
            seeded_config("seed-once-discrete"),
            discrete_object,
        )
        .unwrap();
        discrete_env.reset().unwrap();
        discrete_env.reset().unwrap();
        assert_seeded_once_then_unseeded(discrete_env.env.bind(py));

        let multibinary_object = locals
            .get_item("multibinary_env")
            .unwrap()
            .unwrap()
            .unbind();
        let mut multibinary_env = PythonMultiBinaryActionEnv::<f32>::from_py_env(
            seeded_config("seed-once-multibinary"),
            multibinary_object,
        )
        .unwrap();
        multibinary_env.reset().unwrap();
        multibinary_env.reset().unwrap();
        assert_seeded_once_then_unseeded(multibinary_env.env.bind(py));

        let multidiscrete_object = locals
            .get_item("multidiscrete_env")
            .unwrap()
            .unwrap()
            .unbind();
        let mut multidiscrete_env = PythonMultiDiscreteActionEnv::<f32>::from_py_env(
            seeded_config("seed-once-multidiscrete"),
            multidiscrete_object,
        )
        .unwrap();
        multidiscrete_env.reset().unwrap();
        multidiscrete_env.reset().unwrap();
        assert_seeded_once_then_unseeded(multidiscrete_env.env.bind(py));
    });
}

#[cfg(feature = "numpy")]
#[test]
fn python_numpy_python_envs_forward_reset_options_to_all_adapters() {
    use gymnasium_core::{
        Env, InfoValue, PythonDiscreteActionEnv, PythonEnv, PythonEnvConfig,
        PythonMultiBinaryActionEnv, PythonMultiDiscreteActionEnv, RenderMode, ResetOptions,
    };
    use pyo3::{
        ffi::c_str,
        types::{PyDict, PyDictMethods},
    };
    use std::collections::BTreeMap;

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
import numpy as np

Discrete = type("Discrete", (), {})
MultiBinary = type("MultiBinary", (), {})
MultiDiscrete = type("MultiDiscrete", (), {})
Box = type("Box", (), {})

class ResetOptionsTrackingEnv:
    def __init__(self, action_space):
        self.action_space = action_space
        self.observation_space = Box()
        self.observation_space.shape = [1]
        self.observation_space.low = np.array([-10.0], dtype=np.float32)
        self.observation_space.high = np.array([10.0], dtype=np.float32)
        self.reset_calls = []

    def reset(self, **kwargs):
        self.reset_calls.append(kwargs.copy())
        return np.array([0.0], dtype=np.float32), {}

box_action = Box()
box_action.shape = [1]
box_action.low = np.array([-1.0], dtype=np.float32)
box_action.high = np.array([1.0], dtype=np.float32)

discrete_action = Discrete()
discrete_action.n = 3
discrete_action.start = 0

multibinary_action = MultiBinary()
multibinary_action.n = 2

multidiscrete_action = MultiDiscrete()
multidiscrete_action.nvec = [2, 3]

continuous_env = ResetOptionsTrackingEnv(box_action)
discrete_env = ResetOptionsTrackingEnv(discrete_action)
multibinary_env = ResetOptionsTrackingEnv(multibinary_action)
multidiscrete_env = ResetOptionsTrackingEnv(multidiscrete_action)
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .unwrap();

        let info = BTreeMap::from([
            ("null".to_string(), InfoValue::Null),
            ("bool".to_string(), InfoValue::Bool(true)),
            ("i64".to_string(), InfoValue::I64(-7)),
            ("u64".to_string(), InfoValue::U64(u64::MAX)),
            ("f64".to_string(), InfoValue::F64(2.5)),
            ("string".to_string(), InfoValue::String("hello".to_string())),
            (
                "list".to_string(),
                InfoValue::List(vec![
                    InfoValue::I64(1),
                    InfoValue::Map(BTreeMap::from([(
                        "deep".to_string(),
                        InfoValue::String("value".to_string()),
                    )])),
                ]),
            ),
            (
                "map".to_string(),
                InfoValue::Map(BTreeMap::from([(
                    "nested".to_string(),
                    InfoValue::List(vec![InfoValue::Bool(false), InfoValue::Null]),
                )])),
            ),
        ]);
        let reset_options = ResetOptions::new().with_seed(29).with_info(info);

        let config = |env_id: &str| PythonEnvConfig {
            env_id: env_id.to_string(),
            seed: Some(13),
            render_mode: RenderMode::None,
        };

        let continuous_object = locals.get_item("continuous_env").unwrap().unwrap().unbind();
        let mut continuous_env =
            PythonEnv::<f32>::from_py_env(config("reset-options-continuous"), continuous_object)
                .unwrap();
        continuous_env.reset().unwrap();
        continuous_env.reset_with(reset_options.clone()).unwrap();
        continuous_env.reset().unwrap();

        let discrete_object = locals.get_item("discrete_env").unwrap().unwrap().unbind();
        let mut discrete_env = PythonDiscreteActionEnv::<f32>::from_py_env(
            config("reset-options-discrete"),
            discrete_object,
        )
        .unwrap();
        discrete_env.reset().unwrap();
        discrete_env.reset_with(reset_options.clone()).unwrap();
        discrete_env.reset().unwrap();

        let multibinary_object = locals
            .get_item("multibinary_env")
            .unwrap()
            .unwrap()
            .unbind();
        let mut multibinary_env = PythonMultiBinaryActionEnv::<f32>::from_py_env(
            config("reset-options-multibinary"),
            multibinary_object,
        )
        .unwrap();
        multibinary_env.reset().unwrap();
        multibinary_env.reset_with(reset_options.clone()).unwrap();
        multibinary_env.reset().unwrap();

        let multidiscrete_object = locals
            .get_item("multidiscrete_env")
            .unwrap()
            .unwrap()
            .unbind();
        let mut multidiscrete_env = PythonMultiDiscreteActionEnv::<f32>::from_py_env(
            config("reset-options-multidiscrete"),
            multidiscrete_object,
        )
        .unwrap();
        multidiscrete_env.reset().unwrap();
        multidiscrete_env.reset_with(reset_options).unwrap();
        multidiscrete_env.reset().unwrap();

        py.run(
            c_str!(
                r#"
expected_options = {
    "null": None,
    "bool": True,
    "i64": -7,
    "u64": 18446744073709551615,
    "f64": 2.5,
    "string": "hello",
    "list": [1, {"deep": "value"}],
    "map": {"nested": [False, None]},
}

for env in (continuous_env, discrete_env, multibinary_env, multidiscrete_env):
    assert env.reset_calls == [
        {"seed": 13},
        {"seed": 29, "options": expected_options},
        {},
    ]
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .unwrap();
    });
}

#[cfg(feature = "numpy")]
#[test]
fn python_numpy_discrete_action_env_rejects_negative_start() {
    use gymnasium_core::{PythonDiscreteActionEnv, PythonEnvConfig, RenderMode};
    use pyo3::{
        ffi::c_str,
        types::{PyAnyMethods, PyDict, PyDictMethods},
    };

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
import numpy as np

Discrete = type("Discrete", (), {})
Box = type("Box", (), {})

action_space = Discrete()
action_space.n = 3
action_space.start = -1

observation_space = Box()
observation_space.shape = (2,)
observation_space.low = np.array([-1.0, -1.0], dtype=np.float32)
observation_space.high = np.array([1.0, 1.0], dtype=np.float32)

Env = type("Env", (), {})
env = Env()
env.action_space = action_space
env.observation_space = observation_space
env.close_attempts = 0
def close():
    env.close_attempts += 1
env.close = close
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .unwrap();

        let env_object = locals.get_item("env").unwrap().unwrap().unbind();
        let err = match PythonDiscreteActionEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "negative-start-discrete".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            env_object,
        ) {
            Ok(_) => {
                panic!("negative Discrete action starts cannot be represented as usize actions")
            }
            Err(err) => err,
        };

        let message = err.to_string();
        assert!(
            message.contains("action_space"),
            "unexpected error: {message}"
        );
        assert!(
            message.contains("Discrete.start"),
            "unexpected error: {message}"
        );
        assert!(
            message.contains("Discrete action space start must be a non-negative usize"),
            "unexpected error: {message}"
        );
        let close_attempts: usize = locals
            .get_item("env")
            .unwrap()
            .unwrap()
            .getattr("close_attempts")
            .unwrap()
            .extract()
            .unwrap();
        assert_eq!(close_attempts, 1);
    });
}

#[cfg(feature = "numpy")]
#[test]
fn python_numpy_integer_action_envs_accept_real_gymnasium_spaces() {
    use gymnasium_core::{
        Env, PythonEnvConfig, PythonMultiBinaryActionEnv, PythonMultiDiscreteActionEnv, RenderMode,
        TensorLike,
    };
    use pyo3::{
        ffi::c_str,
        types::{PyAnyMethods, PyDict, PyDictMethods},
    };

    type PyArrayU8 = pyo3::Py<numpy::PyArray<u8, numpy::IxDyn>>;
    type PyArrayUsize = pyo3::Py<numpy::PyArray<usize, numpy::IxDyn>>;

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        if py.import("gymnasium").is_err() || py.import("numpy").is_err() {
            eprintln!("Skipping Python NumPy integer action smoke because gymnasium/numpy is not installed");
            return;
        }

        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
import gymnasium as gym
import numpy as np

class MultiBinaryEnv:
    def __init__(self):
        self.action_space = gym.spaces.MultiBinary((2, 2))
        self.observation_space = gym.spaces.Box(
            low=np.array([-10.0, -10.0], dtype=np.float32),
            high=np.array([10.0, 10.0], dtype=np.float32),
            dtype=np.float32,
        )
        self.last_action = None

    def reset(self, seed=None):
        return np.array([0.0, 0.5], dtype=np.float32), {"seed": seed}

    def step(self, action):
        self.last_action = action
        return np.array([float(action[0][0]), float(action[1][1])], dtype=np.float32), 0.0, False, False, {}

class MultiDiscreteEnv:
    def __init__(self):
        self.action_space = gym.spaces.MultiDiscrete(
            np.array([[3, 2], [4, 5]], dtype=np.int64),
            start=np.array([[1, 5], [0, 2]], dtype=np.int64),
        )
        self.observation_space = gym.spaces.Box(
            low=np.array([-10.0, -10.0], dtype=np.float32),
            high=np.array([10.0, 10.0], dtype=np.float32),
            dtype=np.float32,
        )
        self.last_action = None

    def reset(self, seed=None):
        return np.array([0.0, 0.5], dtype=np.float32), {"seed": seed}

    def step(self, action):
        self.last_action = action
        return np.array([float(action[0][0]), float(action[1][1])], dtype=np.float32), 0.0, False, False, {}

multibinary_env = MultiBinaryEnv()
multidiscrete_env = MultiDiscreteEnv()
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .unwrap();

        let multibinary_object = locals
            .get_item("multibinary_env")
            .unwrap()
            .unwrap()
            .unbind();
        let mut multibinary_env = PythonMultiBinaryActionEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "real-gymnasium-multibinary".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            multibinary_object,
        )
        .unwrap();
        let action =
            <PyArrayU8 as TensorLike<u8>>::from_shape_vec(&[2, 2], vec![1, 0, 0, 1]).unwrap();
        let step = multibinary_env.step(action).unwrap();
        assert_eq!(step.observation.to_vec().unwrap(), vec![1.0, 1.0]);
        let last_action = multibinary_env
            .env
            .bind(py)
            .getattr("last_action")
            .unwrap()
            .call_method0("tolist")
            .unwrap()
            .extract::<Vec<Vec<u8>>>()
            .unwrap();
        assert_eq!(last_action, vec![vec![1, 0], vec![0, 1]]);

        let multidiscrete_object = locals
            .get_item("multidiscrete_env")
            .unwrap()
            .unwrap()
            .unbind();
        let mut multidiscrete_env = PythonMultiDiscreteActionEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "real-gymnasium-multidiscrete".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            multidiscrete_object,
        )
        .unwrap();
        let action =
            <PyArrayUsize as TensorLike<usize>>::from_shape_vec(&[2, 2], vec![2, 6, 3, 4]).unwrap();
        let step = multidiscrete_env.step(action).unwrap();
        assert_eq!(step.observation.to_vec().unwrap(), vec![2.0, 4.0]);
        let last_action = multidiscrete_env
            .env
            .bind(py)
            .getattr("last_action")
            .unwrap()
            .call_method0("tolist")
            .unwrap()
            .extract::<Vec<Vec<usize>>>()
            .unwrap();
        assert_eq!(last_action, vec![vec![2, 6], vec![3, 4]]);
    });
}

#[cfg(feature = "numpy")]
#[test]
fn python_numpy_multibinary_action_env_passes_array_to_python_step() {
    use gymnasium_core::{
        Env, PythonEnvConfig, PythonMultiBinaryActionEnv, RenderMode, TensorLike,
    };
    use pyo3::{
        ffi::c_str,
        types::{PyAnyMethods, PyDict, PyDictMethods},
    };

    type PyArrayU8 = pyo3::Py<numpy::PyArray<u8, numpy::IxDyn>>;

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
import numpy as np

MultiBinary = type("MultiBinary", (), {})
Box = type("Box", (), {})

class Env:
    def __init__(self):
        self.action_space = MultiBinary()
        self.action_space.n = (2, 2)
        self.action_space.shape = (2, 2)
        self.observation_space = Box()
        self.observation_space.shape = (2,)
        self.observation_space.low = np.array([-10.0, -10.0], dtype=np.float32)
        self.observation_space.high = np.array([10.0, 10.0], dtype=np.float32)
        self.last_action = None

    def reset(self, seed=None):
        return np.array([0.0, 0.5], dtype=np.float32), {"seed": seed}

    def step(self, action):
        self.last_action = action
        return np.array([float(action[0][0]), float(action[1][1])], dtype=np.float32), 0.0, False, False, {}

env = Env()
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .unwrap();

        let env_object = locals.get_item("env").unwrap().unwrap().unbind();
        let mut env = PythonMultiBinaryActionEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "positive-numpy-multibinary".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            env_object,
        )
        .unwrap();

        let reset = env.reset().unwrap();
        assert_eq!(reset.observation.to_vec().unwrap(), vec![0.0, 0.5]);

        let action =
            <PyArrayU8 as TensorLike<u8>>::from_shape_vec(&[2, 2], vec![1, 0, 0, 1]).unwrap();
        let step = env.step(action).unwrap();
        assert_eq!(step.observation.to_vec().unwrap(), vec![1.0, 1.0]);

        let last_action = env
            .env
            .bind(py)
            .getattr("last_action")
            .unwrap()
            .call_method0("tolist")
            .unwrap()
            .extract::<Vec<Vec<u8>>>()
            .unwrap();
        assert_eq!(last_action, vec![vec![1, 0], vec![0, 1]]);
    });
}

#[cfg(feature = "numpy")]
#[test]
fn python_numpy_multidiscrete_action_env_passes_array_to_python_step() {
    use gymnasium_core::{
        Env, PythonEnvConfig, PythonMultiDiscreteActionEnv, RenderMode, TensorLike,
    };
    use pyo3::{
        ffi::c_str,
        types::{PyAnyMethods, PyDict, PyDictMethods, PyListMethods},
    };

    type PyArrayUsize = pyo3::Py<numpy::PyArray<usize, numpy::IxDyn>>;

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
import numpy as np

MultiDiscrete = type("MultiDiscrete", (), {})
Box = type("Box", (), {})

class Env:
    def __init__(self):
        self.action_space = MultiDiscrete()
        self.action_space.nvec = np.array([3, 2], dtype=np.int64)
        self.action_space.start = np.array([1, 5], dtype=np.int64)
        self.action_space.shape = (2,)
        self.observation_space = Box()
        self.observation_space.shape = (2,)
        self.observation_space.low = np.array([-10.0, -10.0], dtype=np.float32)
        self.observation_space.high = np.array([10.0, 10.0], dtype=np.float32)
        self.last_action = None

    def reset(self, seed=None):
        return np.array([0.0, 0.5], dtype=np.float32), {"seed": seed}

    def step(self, action):
        self.last_action = action
        return np.array([float(action[0]), float(action[1])], dtype=np.float32), 0.0, False, False, {}

env = Env()
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .unwrap();

        let env_object = locals.get_item("env").unwrap().unwrap().unbind();
        let mut env = PythonMultiDiscreteActionEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "positive-numpy-multidiscrete".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            env_object,
        )
        .unwrap();

        let reset = env.reset().unwrap();
        assert_eq!(reset.observation.to_vec().unwrap(), vec![0.0, 0.5]);

        let action = <PyArrayUsize as TensorLike<usize>>::from_vec(vec![2, 6]).unwrap();
        let step = env.step(action).unwrap();
        assert_eq!(step.observation.to_vec().unwrap(), vec![2.0, 6.0]);

        let last_action = env
            .env
            .bind(py)
            .getattr("last_action")
            .unwrap()
            .call_method0("tolist")
            .unwrap()
            .cast_into::<pyo3::types::PyList>()
            .unwrap();
        assert_eq!(last_action.len(), 2);
        assert_eq!(
            last_action.get_item(0).unwrap().extract::<usize>().unwrap(),
            2
        );
        assert_eq!(
            last_action.get_item(1).unwrap().extract::<usize>().unwrap(),
            6
        );
    });
}

#[cfg(feature = "numpy")]
#[test]
fn python_numpy_env_accepts_noncontiguous_box_bounds() {
    use gymnasium_core::{
        space::SpaceSampleUniform, Env, PythonEnv, PythonEnvConfig, RenderMode, TensorLike,
    };
    use pyo3::{
        ffi::c_str,
        types::{PyDict, PyDictMethods},
    };

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
import numpy as np

Box = type("Box", (), {})

class Env:
    def __init__(self):
        bounds = np.array(
            [[-1.0, -10.0], [1.0, 10.0], [-0.5, -5.0], [0.5, 5.0]],
            dtype=np.float32,
        )
        self.action_space = Box()
        self.action_space.shape = (2,)
        self.action_space.low = bounds[0::2, 0]
        self.action_space.high = bounds[1::2, 0]
        self.observation_space = Box()
        self.observation_space.shape = (2,)
        self.observation_space.low = bounds[0::2, 1]
        self.observation_space.high = bounds[1::2, 1]

    def reset(self, seed=None):
        return np.array([-10.0, -5.0], dtype=np.float32), {"seed": seed}

    def step(self, action):
        return np.array([10.0, 5.0], dtype=np.float32), 0.0, False, False, {}

env = Env()
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .unwrap();

        let env_object = locals.get_item("env").unwrap().unwrap().unbind();
        let mut env = PythonEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "noncontiguous-box-bounds".to_string(),
                seed: Some(3),
                render_mode: RenderMode::None,
            },
            env_object,
        )
        .unwrap();

        let reset = env.reset().unwrap();
        assert_eq!(reset.observation.to_vec().unwrap(), vec![-10.0, -5.0]);

        let action = env.action_space().sample_seeded(5).unwrap();
        assert!(env.action_space().contains(&action));

        let step = env.step(action).unwrap();
        assert_eq!(step.observation.to_vec().unwrap(), vec![10.0, 5.0]);
    });
}

#[cfg(feature = "numpy")]
#[test]
fn python_numpy_multidiscrete_action_env_reports_nvec_attr_context() {
    use gymnasium_core::{PythonEnvConfig, PythonMultiDiscreteActionEnv, RenderMode};
    use pyo3::{
        ffi::c_str,
        types::{PyDict, PyDictMethods},
    };

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
import numpy as np

MultiDiscrete = type("MultiDiscrete", (), {})
Box = type("Box", (), {})

class Env:
    def __init__(self):
        self.action_space = MultiDiscrete()
        self.action_space.start = np.array([0, 0], dtype=np.int64)
        self.observation_space = Box()
        self.observation_space.shape = (2,)
        self.observation_space.low = np.array([-10.0, -10.0], dtype=np.float32)
        self.observation_space.high = np.array([10.0, 10.0], dtype=np.float32)

env = Env()

class BadStartEnv:
    def __init__(self):
        self.action_space = MultiDiscrete()
        self.action_space.nvec = np.array([3, 2], dtype=np.int64)
        self.action_space.start = np.array([-1, 0], dtype=np.int64)
        self.observation_space = Box()
        self.observation_space.shape = (2,)
        self.observation_space.low = np.array([-10.0, -10.0], dtype=np.float32)
        self.observation_space.high = np.array([10.0, 10.0], dtype=np.float32)

bad_start_env = BadStartEnv()
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .unwrap();

        let env_object = locals.get_item("env").unwrap().unwrap().unbind();
        let err = match PythonMultiDiscreteActionEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "numpy-multidiscrete-missing-nvec-context".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            env_object,
        ) {
            Ok(_) => panic!("MultiDiscrete action spaces without nvec should be rejected"),
            Err(err) => err,
        };

        let message = err.to_string();
        assert!(
            message.contains("action_space"),
            "unexpected error: {message}"
        );
        assert!(
            message.contains("MultiDiscrete.nvec"),
            "unexpected error: {message}"
        );

        let bad_start_env = locals.get_item("bad_start_env").unwrap().unwrap().unbind();
        let err = match PythonMultiDiscreteActionEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "numpy-multidiscrete-bad-start-context".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            bad_start_env,
        ) {
            Ok(_) => panic!("negative MultiDiscrete starts should be rejected"),
            Err(err) => err,
        };

        let message = err.to_string();
        assert!(
            message.contains("action_space"),
            "unexpected error: {message}"
        );
        assert!(
            message.contains("MultiDiscrete.start"),
            "unexpected error: {message}"
        );
    });
}

#[cfg(feature = "numpy")]
#[test]
fn python_numpy_integer_action_envs_reject_failing_start_accessors() {
    use gymnasium_core::{
        PythonDiscreteActionEnv, PythonEnvConfig, PythonMultiDiscreteActionEnv, RenderMode,
    };
    use pyo3::{
        ffi::c_str,
        types::{PyDict, PyDictMethods},
    };

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
import numpy as np

class Box:
    shape = (2,)
    low = np.array([-10.0, -10.0], dtype=np.float32)
    high = np.array([10.0, 10.0], dtype=np.float32)

class Discrete:
    n = 3

    @property
    def start(self):
        raise ValueError("broken discrete start")

class MultiDiscrete:
    nvec = np.array([3, 2], dtype=np.int64)

    @property
    def start(self):
        raise ValueError("broken multidiscrete start")

class DiscreteEnv:
    action_space = Discrete()
    observation_space = Box()

class MultiDiscreteEnv:
    action_space = MultiDiscrete()
    observation_space = Box()

discrete_env = DiscreteEnv()
multidiscrete_env = MultiDiscreteEnv()
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .unwrap();

        let discrete_env = locals.get_item("discrete_env").unwrap().unwrap().unbind();
        let err = match PythonDiscreteActionEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "numpy-discrete-failing-start-context".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            discrete_env,
        ) {
            Ok(_) => panic!("failing Discrete.start accessors should be rejected"),
            Err(err) => err,
        };
        let message = err.to_string();
        assert!(
            message.contains("action_space"),
            "unexpected error: {message}"
        );
        assert!(
            message.contains("Discrete.start"),
            "unexpected error: {message}"
        );
        assert!(
            message.contains("broken discrete start"),
            "unexpected error: {message}"
        );

        let multidiscrete_env = locals
            .get_item("multidiscrete_env")
            .unwrap()
            .unwrap()
            .unbind();
        let err = match PythonMultiDiscreteActionEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "numpy-multidiscrete-failing-start-context".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            multidiscrete_env,
        ) {
            Ok(_) => panic!("failing MultiDiscrete.start accessors should be rejected"),
            Err(err) => err,
        };
        let message = err.to_string();
        assert!(
            message.contains("action_space"),
            "unexpected error: {message}"
        );
        assert!(
            message.contains("MultiDiscrete.start"),
            "unexpected error: {message}"
        );
        assert!(
            message.contains("broken multidiscrete start"),
            "unexpected error: {message}"
        );
    });
}

#[cfg(feature = "numpy")]
#[test]
fn python_numpy_integer_action_envs_report_missing_action_attr_context() {
    use gymnasium_core::{
        PythonDiscreteActionEnv, PythonEnvConfig, PythonMultiBinaryActionEnv, RenderMode,
    };
    use pyo3::{
        ffi::c_str,
        types::{PyDict, PyDictMethods},
    };

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
import numpy as np

Discrete = type("Discrete", (), {})
MultiBinary = type("MultiBinary", (), {})
Box = type("Box", (), {})

class BaseEnv:
    def __init__(self):
        self.close_attempts = 0
        self.observation_space = Box()
        self.observation_space.shape = (2,)
        self.observation_space.low = np.array([-10.0, -10.0], dtype=np.float32)
        self.observation_space.high = np.array([10.0, 10.0], dtype=np.float32)

    def close(self):
        self.close_attempts += 1

class DiscreteEnv(BaseEnv):
    def __init__(self):
        super().__init__()
        self.action_space = Discrete()

class MultiBinaryEnv(BaseEnv):
    def __init__(self):
        super().__init__()
        self.action_space = MultiBinary()

discrete_env = DiscreteEnv()
multibinary_env = MultiBinaryEnv()
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .unwrap();

        let discrete_env = locals.get_item("discrete_env").unwrap().unwrap().unbind();
        let err = match PythonDiscreteActionEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "numpy-discrete-missing-n-context".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            discrete_env,
        ) {
            Ok(_) => panic!("Discrete action spaces without n should be rejected"),
            Err(err) => err,
        };
        let message = err.to_string();
        assert!(
            message.contains("action_space"),
            "unexpected error: {message}"
        );
        assert!(
            message.contains("Discrete.n"),
            "unexpected error: {message}"
        );

        let multibinary_env = locals
            .get_item("multibinary_env")
            .unwrap()
            .unwrap()
            .unbind();
        let err = match PythonMultiBinaryActionEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "numpy-multibinary-missing-n-context".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            multibinary_env,
        ) {
            Ok(_) => panic!("MultiBinary action spaces without n should be rejected"),
            Err(err) => err,
        };
        let message = err.to_string();
        assert!(
            message.contains("action_space"),
            "unexpected error: {message}"
        );
        assert!(
            message.contains("MultiBinary.n"),
            "unexpected error: {message}"
        );
    });
}

#[cfg(feature = "numpy")]
#[test]
fn python_numpy_integer_action_envs_report_tolist_failure_context() {
    use gymnasium_core::{
        PythonEnvConfig, PythonMultiBinaryActionEnv, PythonMultiDiscreteActionEnv, RenderMode,
    };
    use pyo3::{
        ffi::c_str,
        types::{PyDict, PyDictMethods},
    };

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
import numpy as np

class Box:
    shape = (2,)
    low = np.array([-10.0, -10.0], dtype=np.float32)
    high = np.array([10.0, 10.0], dtype=np.float32)

class BadArray:
    def __init__(self, message):
        self.message = message

    def tolist(self):
        raise ValueError(self.message)

class MultiBinary:
    pass

class MultiDiscrete:
    pass

class MultiBinaryEnv:
    action_space = MultiBinary()
    action_space.n = BadArray("broken multibinary n tolist")
    observation_space = Box()

class MultiDiscreteNvecEnv:
    action_space = MultiDiscrete()
    action_space.nvec = BadArray("broken multidiscrete nvec tolist")
    action_space.start = np.array([0, 0], dtype=np.int64)
    observation_space = Box()

class MultiDiscreteStartEnv:
    action_space = MultiDiscrete()
    action_space.nvec = np.array([3, 2], dtype=np.int64)
    action_space.start = BadArray("broken multidiscrete start tolist")
    observation_space = Box()

multibinary_env = MultiBinaryEnv()
multidiscrete_nvec_env = MultiDiscreteNvecEnv()
multidiscrete_start_env = MultiDiscreteStartEnv()
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .unwrap();

        let multibinary_env = locals
            .get_item("multibinary_env")
            .unwrap()
            .unwrap()
            .unbind();
        let err = match PythonMultiBinaryActionEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "numpy-multibinary-n-tolist-context".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            multibinary_env,
        ) {
            Ok(_) => panic!("failing MultiBinary.n tolist conversion should be rejected"),
            Err(err) => err,
        };
        let message = err.to_string();
        assert!(
            message.contains("action_space"),
            "unexpected error: {message}"
        );
        assert!(
            message.contains("MultiBinary.n"),
            "unexpected error: {message}"
        );
        assert!(
            message.contains("broken multibinary n tolist"),
            "unexpected error: {message}"
        );

        let multidiscrete_nvec_env = locals
            .get_item("multidiscrete_nvec_env")
            .unwrap()
            .unwrap()
            .unbind();
        let err = match PythonMultiDiscreteActionEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "numpy-multidiscrete-nvec-tolist-context".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            multidiscrete_nvec_env,
        ) {
            Ok(_) => panic!("failing MultiDiscrete.nvec tolist conversion should be rejected"),
            Err(err) => err,
        };
        let message = err.to_string();
        assert!(
            message.contains("action_space"),
            "unexpected error: {message}"
        );
        assert!(
            message.contains("MultiDiscrete.nvec"),
            "unexpected error: {message}"
        );
        assert!(
            message.contains("broken multidiscrete nvec tolist"),
            "unexpected error: {message}"
        );

        let multidiscrete_start_env = locals
            .get_item("multidiscrete_start_env")
            .unwrap()
            .unwrap()
            .unbind();
        let err = match PythonMultiDiscreteActionEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "numpy-multidiscrete-start-tolist-context".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            multidiscrete_start_env,
        ) {
            Ok(_) => panic!("failing MultiDiscrete.start tolist conversion should be rejected"),
            Err(err) => err,
        };
        let message = err.to_string();
        assert!(
            message.contains("action_space"),
            "unexpected error: {message}"
        );
        assert!(
            message.contains("MultiDiscrete.start"),
            "unexpected error: {message}"
        );
        assert!(
            message.contains("broken multidiscrete start tolist"),
            "unexpected error: {message}"
        );
    });
}

#[cfg(feature = "numpy")]
#[test]
fn python_numpy_env_reports_box_bound_conversion_context() {
    use gymnasium_core::{PythonEnv, PythonEnvConfig, RenderMode};
    use pyo3::{
        ffi::c_str,
        types::{PyDict, PyDictMethods},
    };

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
import numpy as np

Box = type("Box", (), {})

class Env:
    def __init__(self):
        self.action_space = Box()
        self.action_space.shape = (1,)
        self.action_space.low = [-1.0]
        self.action_space.high = np.array([1.0], dtype=np.float32)
        self.observation_space = Box()
        self.observation_space.shape = (1,)
        self.observation_space.low = np.array([-10.0], dtype=np.float32)
        self.observation_space.high = np.array([10.0], dtype=np.float32)

env = Env()
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .unwrap();

        let env_object = locals.get_item("env").unwrap().unwrap().unbind();
        let err = match PythonEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "numpy-box-bound-context".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            env_object,
        ) {
            Ok(_) => panic!("NumPy backend should reject non-NumPy Box.low values"),
            Err(err) => err,
        };

        let message = err.to_string();
        assert!(
            message.contains("action_space"),
            "unexpected error: {message}"
        );
        assert!(
            message.contains("NumPy Box.low"),
            "unexpected error: {message}"
        );
    });
}

#[cfg(feature = "numpy")]
#[test]
fn python_numpy_env_rejects_box_bounds_that_do_not_match_shape() {
    use gymnasium_core::{PythonEnv, PythonEnvConfig, RenderMode};
    use pyo3::{
        ffi::c_str,
        types::{PyDict, PyDictMethods},
    };

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
import numpy as np

Box = type("Box", (), {})

class Env:
    def __init__(self):
        self.action_space = Box()
        self.action_space.shape = (2, 2)
        self.action_space.low = np.array([-1.0, -1.0, -1.0], dtype=np.float32)
        self.action_space.high = np.array([1.0, 1.0, 1.0], dtype=np.float32)
        self.observation_space = Box()
        self.observation_space.shape = (1,)
        self.observation_space.low = np.array([-10.0], dtype=np.float32)
        self.observation_space.high = np.array([10.0], dtype=np.float32)

env = Env()
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .unwrap();

        let env_object = locals.get_item("env").unwrap().unwrap().unbind();
        let err = match PythonEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "numpy-box-bound-shape-mismatch".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            env_object,
        ) {
            Ok(_) => panic!("NumPy backend should reject Box bounds that do not match shape"),
            Err(err) => err,
        };

        let message = err.to_string();
        assert!(
            message.contains("action_space"),
            "unexpected error: {message}"
        );
        assert!(message.contains("Box.shape"), "unexpected error: {message}");
    });
}

#[cfg(feature = "numpy")]
#[test]
fn python_numpy_env_reports_observation_box_shape_context() {
    use gymnasium_core::{PythonEnv, PythonEnvConfig, RenderMode};
    use pyo3::{
        ffi::c_str,
        types::{PyDict, PyDictMethods},
    };

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
import numpy as np

Box = type("Box", (), {})

class Env:
    def __init__(self):
        self.action_space = Box()
        self.action_space.shape = (1,)
        self.action_space.low = np.array([-1.0], dtype=np.float32)
        self.action_space.high = np.array([1.0], dtype=np.float32)
        self.observation_space = Box()
        self.observation_space.shape = (2, 2)
        self.observation_space.low = np.array([-10.0, -10.0, -10.0], dtype=np.float32)
        self.observation_space.high = np.array([10.0, 10.0, 10.0], dtype=np.float32)

env = Env()
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .unwrap();

        let env_object = locals.get_item("env").unwrap().unwrap().unbind();
        let err = match PythonEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "numpy-observation-box-shape-context".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            env_object,
        ) {
            Ok(_) => {
                panic!("NumPy backend should reject observation Box bounds that do not match shape")
            }
            Err(err) => err,
        };

        let message = err.to_string();
        assert!(
            message.contains("observation_space"),
            "unexpected error: {message}"
        );
        assert!(message.contains("Box.shape"), "unexpected error: {message}");
    });
}

#[cfg(feature = "numpy")]
#[test]
fn python_numpy_env_reports_observation_box_low_attr_context() {
    use gymnasium_core::{PythonEnv, PythonEnvConfig, RenderMode};
    use pyo3::{
        ffi::c_str,
        types::{PyDict, PyDictMethods},
    };

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
import numpy as np

Box = type("Box", (), {})

class Env:
    def __init__(self):
        self.action_space = Box()
        self.action_space.shape = (1,)
        self.action_space.low = np.array([-1.0], dtype=np.float32)
        self.action_space.high = np.array([1.0], dtype=np.float32)
        self.observation_space = Box()
        self.observation_space.shape = (1,)
        self.observation_space.high = np.array([10.0], dtype=np.float32)

env = Env()
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .unwrap();

        let env_object = locals.get_item("env").unwrap().unwrap().unbind();
        let err = match PythonEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "numpy-observation-box-low-attr-context".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            env_object,
        ) {
            Ok(_) => panic!("NumPy backend should reject observation Box without low"),
            Err(err) => err,
        };

        let message = err.to_string();
        assert!(
            message.contains("observation_space"),
            "unexpected error: {message}"
        );
        assert!(message.contains("Box.low"), "unexpected error: {message}");
    });
}

#[cfg(feature = "numpy")]
#[test]
fn python_numpy_env_reports_missing_observation_space_context() {
    use gymnasium_core::{PythonEnv, PythonEnvConfig, RenderMode};
    use pyo3::{
        ffi::c_str,
        types::{PyDict, PyDictMethods},
    };

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
import numpy as np

Box = type("Box", (), {})

class Env:
    def __init__(self):
        self.action_space = Box()
        self.action_space.shape = (1,)
        self.action_space.low = np.array([-1.0], dtype=np.float32)
        self.action_space.high = np.array([1.0], dtype=np.float32)

env = Env()
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .unwrap();

        let env_object = locals.get_item("env").unwrap().unwrap().unbind();
        let err = match PythonEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "numpy-missing-observation-space-context".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            env_object,
        ) {
            Ok(_) => panic!("NumPy backend should reject env without observation_space"),
            Err(err) => err,
        };

        let message = err.to_string();
        assert!(
            message.contains("observation_space"),
            "unexpected error: {message}"
        );
        assert!(
            message.contains("Python env"),
            "unexpected error: {message}"
        );
    });
}

#[cfg(feature = "numpy")]
#[test]
fn python_numpy_env_reports_space_classification_context() {
    use gymnasium_core::{PythonEnv, PythonEnvConfig, RenderMode};
    use pyo3::{
        ffi::c_str,
        types::{PyDict, PyDictMethods},
    };

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
import numpy as np

Box = type("Box", (), {})

class BrokenActionClassSpace:
    def __getattribute__(self, name):
        if name == "__class__":
            raise ValueError("broken action class metadata")
        return object.__getattribute__(self, name)

class BrokenObservationClassSpace:
    def __getattribute__(self, name):
        if name == "__class__":
            raise ValueError("broken observation class metadata")
        return object.__getattribute__(self, name)

class BaseEnv:
    def make_box(self):
        space = Box()
        space.shape = (1,)
        space.low = np.array([-1.0], dtype=np.float32)
        space.high = np.array([1.0], dtype=np.float32)
        return space

class BadActionEnv(BaseEnv):
    def __init__(self):
        self.action_space = BrokenActionClassSpace()
        self.observation_space = self.make_box()

class BadObservationEnv(BaseEnv):
    def __init__(self):
        self.action_space = self.make_box()
        self.observation_space = BrokenObservationClassSpace()

bad_action_env = BadActionEnv()
bad_observation_env = BadObservationEnv()
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .unwrap();

        let bad_action_env = locals.get_item("bad_action_env").unwrap().unwrap().unbind();
        let err = match PythonEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "numpy-action-space-classification-context".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            bad_action_env,
        ) {
            Ok(_) => panic!("broken action-space classification should be rejected"),
            Err(err) => err,
        };
        let message = err.to_string();
        assert!(
            message.contains("action_space"),
            "unexpected error: {message}"
        );
        assert!(
            message.contains("broken action class metadata"),
            "unexpected error: {message}"
        );

        let bad_observation_env = locals
            .get_item("bad_observation_env")
            .unwrap()
            .unwrap()
            .unbind();
        let err = match PythonEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "numpy-observation-space-classification-context".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            bad_observation_env,
        ) {
            Ok(_) => panic!("broken observation-space classification should be rejected"),
            Err(err) => err,
        };
        let message = err.to_string();
        assert!(
            message.contains("observation_space"),
            "unexpected error: {message}"
        );
        assert!(
            message.contains("broken observation class metadata"),
            "unexpected error: {message}"
        );
    });
}

#[cfg(feature = "numpy")]
#[test]
fn python_numpy_env_accepts_subclassed_box_spaces() {
    use gymnasium_core::{
        space::SpaceSampleUniform, Env, PythonEnv, PythonEnvConfig, RenderMode, TensorLike,
    };
    use pyo3::{
        ffi::c_str,
        types::{PyDict, PyDictMethods},
    };

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
import numpy as np

Box = type("Box", (), {})

class MyBox(Box):
    pass

class Env:
    def __init__(self):
        self.action_space = MyBox()
        self.action_space.shape = (1,)
        self.action_space.low = np.array([-1.0], dtype=np.float32)
        self.action_space.high = np.array([1.0], dtype=np.float32)
        self.observation_space = MyBox()
        self.observation_space.shape = (2,)
        self.observation_space.low = np.array([-10.0, -5.0], dtype=np.float32)
        self.observation_space.high = np.array([10.0, 5.0], dtype=np.float32)

    def reset(self, seed=None):
        return np.array([0.0, 0.5], dtype=np.float32), {"seed": seed}

    def step(self, action):
        return np.array([1.0, -0.5], dtype=np.float32), 0.0, False, False, {}

env = Env()
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .unwrap();

        let env_object = locals.get_item("env").unwrap().unwrap().unbind();
        let mut env = PythonEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "subclassed-box-spaces".to_string(),
                seed: Some(5),
                render_mode: RenderMode::None,
            },
            env_object,
        )
        .unwrap();

        let reset = env.reset().unwrap();
        assert_eq!(reset.observation.to_vec().unwrap(), vec![0.0, 0.5]);

        let action = env.action_space().sample_seeded(17).unwrap();
        let step = env.step(action).unwrap();
        assert_eq!(step.observation.to_vec().unwrap(), vec![1.0, -0.5]);
    });
}

#[cfg(feature = "numpy")]
#[test]
fn python_numpy_env_reports_typed_integer_action_adapter_for_multibinary_and_multidiscrete() {
    use gymnasium_core::{GymnasiumError, PythonEnv, PythonEnvConfig, PythonSpaceKind, RenderMode};
    use pyo3::{
        ffi::c_str,
        types::{PyDict, PyDictMethods},
    };

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
import numpy as np

Box = type("Box", (), {})
MultiBinary = type("MultiBinary", (), {})
MultiDiscrete = type("MultiDiscrete", (), {})

class BaseEnv:
    def __init__(self):
        self.close_attempts = 0
        self.observation_space = Box()
        self.observation_space.shape = (2,)
        self.observation_space.low = np.array([-10.0, -10.0], dtype=np.float32)
        self.observation_space.high = np.array([10.0, 10.0], dtype=np.float32)

    def close(self):
        self.close_attempts += 1

class MultiBinaryEnv(BaseEnv):
    def __init__(self):
        super().__init__()
        self.action_space = MultiBinary()
        self.action_space.n = (2, 2)

class MultiDiscreteEnv(BaseEnv):
    def __init__(self):
        super().__init__()
        self.action_space = MultiDiscrete()
        self.action_space.nvec = np.array([3, 2], dtype=np.int64)

multibinary_env = MultiBinaryEnv()
multidiscrete_env = MultiDiscreteEnv()
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .unwrap();

        let multibinary_env = locals
            .get_item("multibinary_env")
            .unwrap()
            .unwrap()
            .unbind();
        let err = match PythonEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "multibinary-as-box-env".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            multibinary_env,
        ) {
            Ok(_) => panic!("MultiBinary action space should require a typed integer adapter"),
            Err(err) => err,
        };
        assert!(
            err.to_string()
                .contains("MultiBinary Python spaces need typed integer action support"),
            "unexpected error: {err}"
        );
        assert!(matches!(
            &err,
            GymnasiumError::UnsupportedPythonSpace {
                space_label,
                space_kind: PythonSpaceKind::MultiBinary,
                adapter: "PythonEnv<T>",
            } if space_label == "action_space"
        ));

        let multidiscrete_env = locals
            .get_item("multidiscrete_env")
            .unwrap()
            .unwrap()
            .unbind();
        let err = match PythonEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "multidiscrete-as-box-env".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            multidiscrete_env,
        ) {
            Ok(_) => panic!("MultiDiscrete action space should require a typed integer adapter"),
            Err(err) => err,
        };
        assert!(
            err.to_string()
                .contains("MultiDiscrete Python spaces need typed integer action support"),
            "unexpected error: {err}"
        );
        assert!(matches!(
            &err,
            GymnasiumError::UnsupportedPythonSpace {
                space_label,
                space_kind: PythonSpaceKind::MultiDiscrete,
                adapter: "PythonEnv<T>",
            } if space_label == "action_space"
        ));
    });
}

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
fn python_gymnasium_env_runs_without_numpy_rust_feature() {
    use gymnasium_core::{
        space::SpaceSampleUniform, BackendKind, Env, PythonEnv, PythonEnvConfig, RenderMode, Space,
        TensorLike,
    };

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        if py.import("gymnasium").is_err() {
            eprintln!("Skipping Python Gymnasium smoke because gymnasium is not installed");
            return;
        }

        let mut env = PythonEnv::<f32>::new(PythonEnvConfig {
            env_id: "MountainCarContinuous-v0".to_string(),
            seed: Some(7),
            render_mode: RenderMode::None,
        })
        .unwrap();

        let reset = env.reset().unwrap();
        assert_eq!(
            reset.observation.metadata().backend,
            BackendKind::PythonObject
        );
        assert_eq!(reset.observation.shape().as_ref(), &[2]);
        assert!(env.observation_space().contains(&reset.observation));

        let action = env.action_space().sample_seeded(11).unwrap();
        assert_eq!(action.metadata().backend, BackendKind::PythonObject);
        assert_eq!(action.shape().as_ref(), &[1]);
        assert!(env.action_space().contains(&action));

        let step = env.step(action).unwrap();
        assert_eq!(
            step.observation.metadata().backend,
            BackendKind::PythonObject
        );
        assert_eq!(step.observation.shape().as_ref(), &[2]);
        assert!(env.observation_space().contains(&step.observation));

        env.close().unwrap();
    });
}

#[cfg(all(feature = "python", not(feature = "numpy")))]
#[test]
fn python_object_env_reports_observation_tensor_conversion_context() {
    use gymnasium_core::{Env, PyTensor, PythonEnv, PythonEnvConfig, RenderMode, TensorLike};
    use pyo3::{
        ffi::c_str,
        types::{PyDict, PyDictMethods},
    };

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
Box = type("Box", (), {})

class BrokenToListAvailability:
    shape = (1,)

    def __getattribute__(self, name):
        if name == "tolist":
            raise ValueError("broken reset observation tolist availability")
        return object.__getattribute__(self, name)

class BrokenToListCall:
    shape = (1,)

    def tolist(self):
        raise ValueError("broken step observation tolist")

class BaseEnv:
    def __init__(self):
        self.action_space = Box()
        self.action_space.shape = (1,)
        self.action_space.low = [-1.0]
        self.action_space.high = [1.0]
        self.observation_space = Box()
        self.observation_space.shape = (1,)
        self.observation_space.low = [-10.0]
        self.observation_space.high = [10.0]

class BadResetEnv(BaseEnv):
    def reset(self, seed=None):
        return BrokenToListAvailability(), {"seed": seed}

    def step(self, action):
        return [0.0], 0.0, False, False, {}

class BadStepEnv(BaseEnv):
    def reset(self, seed=None):
        return [0.0], {"seed": seed}

    def step(self, action):
        return BrokenToListCall(), 0.0, False, False, {}

bad_reset_env = BadResetEnv()
bad_step_env = BadStepEnv()
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .unwrap();

        let bad_reset_env = locals.get_item("bad_reset_env").unwrap().unwrap().unbind();
        let mut env = PythonEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "object-reset-observation-conversion-context".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            bad_reset_env,
        )
        .unwrap();
        let err = match env.reset() {
            Ok(_) => panic!("broken reset observation tensor conversion should be rejected"),
            Err(err) => err,
        };
        let message = err.to_string();
        assert!(
            message.contains("PythonEnv reset observation"),
            "unexpected error: {message}"
        );
        assert!(
            message.contains("broken reset observation tolist availability"),
            "unexpected error: {message}"
        );

        let bad_step_env = locals.get_item("bad_step_env").unwrap().unwrap().unbind();
        let mut env = PythonEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "object-step-observation-conversion-context".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            bad_step_env,
        )
        .unwrap();
        env.reset().unwrap();
        let action = <PyTensor<f32> as TensorLike<f32>>::from_vec(vec![0.0]).unwrap();
        let err = match env.step(action) {
            Ok(_) => panic!("broken step observation tensor conversion should be rejected"),
            Err(err) => err,
        };
        let message = err.to_string();
        assert!(
            message.contains("PythonEnv step observation"),
            "unexpected error: {message}"
        );
        assert!(
            message.contains("broken step observation tolist"),
            "unexpected error: {message}"
        );
    });
}

#[cfg(all(feature = "python", not(feature = "numpy")))]
#[test]
fn python_object_discrete_action_env_reports_action_tensor_conversion_context() {
    use gymnasium_core::{Env, PyTensor, PythonDiscreteActionEnv, PythonEnvConfig, RenderMode};
    use pyo3::{
        ffi::c_str,
        types::{PyDict, PyDictMethods},
    };

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
Discrete = type("Discrete", (), {})
Box = type("Box", (), {})

class FailsOnSecondToList:
    shape = (1,)

    def __init__(self):
        self.calls = 0

    def tolist(self):
        self.calls += 1
        if self.calls == 1:
            return [2]
        raise ValueError("broken discrete action tolist")

class Env:
    def __init__(self):
        self.action_space = Discrete()
        self.action_space.n = 3
        self.action_space.start = 0
        self.observation_space = Box()
        self.observation_space.shape = (1,)
        self.observation_space.low = [-10.0]
        self.observation_space.high = [10.0]

    def reset(self, seed=None):
        return [0.0], {"seed": seed}

    def step(self, action):
        return [float(action)], 0.0, False, False, {}

env = Env()
broken_action = FailsOnSecondToList()
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .unwrap();

        let env_object = locals.get_item("env").unwrap().unwrap().unbind();
        let mut env = PythonDiscreteActionEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "object-discrete-action-conversion-context".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            env_object,
        )
        .unwrap();

        let broken_action = locals.get_item("broken_action").unwrap().unwrap();
        let action = PyTensor::<usize>::from_py_any(&broken_action).unwrap();
        let err = match env.step(action) {
            Ok(_) => panic!("broken discrete action tensor conversion should be rejected"),
            Err(err) => err,
        };
        let message = err.to_string();
        assert!(
            message.contains("PythonDiscreteActionEnv step action"),
            "unexpected error: {message}"
        );
        assert!(
            message.contains("broken discrete action tolist"),
            "unexpected error: {message}"
        );
    });
}

#[cfg(all(feature = "python", not(feature = "numpy")))]
#[test]
fn python_object_discrete_action_env_passes_scalar_int_to_python_step() {
    use gymnasium_core::{
        Env, PyTensor, PythonDiscreteActionEnv, PythonEnvConfig, RenderMode, TensorLike,
    };
    use pyo3::{
        ffi::c_str,
        types::{PyAnyMethods, PyDict, PyDictMethods},
    };

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        if py.import("numpy").is_err() {
            eprintln!(
                "Skipping Python object Discrete metadata smoke because Python NumPy is not \
                 installed"
            );
            return;
        }

        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
import numpy as np

Discrete = type("Discrete", (), {})
Box = type("Box", (), {})

class Env:
    def __init__(self):
        self.action_space = Discrete()
        self.action_space.n = np.int64(3)
        self.action_space.start = np.int64(1)
        self.observation_space = Box()
        self.observation_space.shape = (2,)
        self.observation_space.low = [-10.0, -10.0]
        self.observation_space.high = [10.0, 10.0]
        self.last_action = None
        self.last_action_type = None

    def reset(self, seed=None):
        self.seed = seed
        return [0.0, 0.5], {"seed": seed}

    def step(self, action):
        self.last_action = action
        self.last_action_type = type(action).__name__
        return [float(action), 0.25], 1.5, False, False, {"action": action}

env = Env()
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .unwrap();

        let env_object = locals.get_item("env").unwrap().unwrap().unbind();
        let mut env = PythonDiscreteActionEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "positive-object-discrete".to_string(),
                seed: Some(13),
                render_mode: RenderMode::None,
            },
            env_object,
        )
        .unwrap();

        let reset = env.reset().unwrap();
        assert_eq!(reset.observation.to_vec().unwrap(), vec![0.0, 0.5]);

        let action = <PyTensor<usize> as TensorLike<usize>>::from_vec(vec![2]).unwrap();
        let step = env.step(action).unwrap();

        assert_eq!(step.observation.to_vec().unwrap(), vec![2.0, 0.25]);

        let py_env = env.env.bind(py);
        let last_action: usize = py_env.getattr("last_action").unwrap().extract().unwrap();
        let last_action_type: String = py_env
            .getattr("last_action_type")
            .unwrap()
            .extract()
            .unwrap();
        assert_eq!(last_action, 2);
        assert_eq!(last_action_type, "int");
    });
}

/// Regression test: the configured seed must apply to the FIRST `reset()` only
/// (matching Python Gymnasium), not to every reset. Previously every adapter
/// passed `cfg.seed` unconditionally on every reset, so a seeded env replayed
/// the exact same episode forever. This is the object-observation-backend twin
/// of `python_numpy_python_envs_apply_configured_seed_only_on_first_reset`.
#[cfg(all(feature = "python", not(feature = "numpy")))]
#[test]
fn python_object_python_envs_apply_configured_seed_only_on_first_reset() {
    use gymnasium_core::{
        Env, PythonDiscreteActionEnv, PythonEnv, PythonEnvConfig, PythonMultiBinaryActionEnv,
        PythonMultiDiscreteActionEnv, RenderMode,
    };
    use pyo3::{
        ffi::c_str,
        types::{PyAnyMethods, PyDict, PyDictMethods},
    };

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
Discrete = type("Discrete", (), {})
MultiBinary = type("MultiBinary", (), {})
MultiDiscrete = type("MultiDiscrete", (), {})
Box = type("Box", (), {})

class SeedTrackingEnv:
    def __init__(self, action_space):
        self.action_space = action_space
        self.observation_space = Box()
        self.observation_space.shape = [2]
        self.observation_space.low = [-10.0, -10.0]
        self.observation_space.high = [10.0, 10.0]
        self.seeds_seen = []

    def reset(self, seed=None):
        self.seeds_seen.append(seed)
        return [0.0, 0.5], {}

box_action = Box()
box_action.shape = [1]
box_action.low = [-1.0]
box_action.high = [1.0]
continuous_env = SeedTrackingEnv(box_action)

discrete_action = Discrete()
discrete_action.n = 3
discrete_env = SeedTrackingEnv(discrete_action)

multibinary_action = MultiBinary()
multibinary_action.n = 2
multibinary_env = SeedTrackingEnv(multibinary_action)

multidiscrete_action = MultiDiscrete()
multidiscrete_action.nvec = [2, 3]
multidiscrete_env = SeedTrackingEnv(multidiscrete_action)
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .unwrap();

        let seeded_config = |env_id: &str| PythonEnvConfig {
            env_id: env_id.to_string(),
            seed: Some(13),
            render_mode: RenderMode::None,
        };

        let assert_seeded_once_then_unseeded = |py_env: &pyo3::Bound<'_, pyo3::PyAny>| {
            let seeds_seen: Vec<Option<u64>> =
                py_env.getattr("seeds_seen").unwrap().extract().unwrap();
            assert_eq!(seeds_seen, vec![Some(13), None]);
        };

        let continuous_object = locals.get_item("continuous_env").unwrap().unwrap().unbind();
        let mut continuous_env =
            PythonEnv::<f32>::from_py_env(seeded_config("seed-once-continuous"), continuous_object)
                .unwrap();
        continuous_env.reset().unwrap();
        continuous_env.reset().unwrap();
        assert_seeded_once_then_unseeded(continuous_env.env.bind(py));

        let discrete_object = locals.get_item("discrete_env").unwrap().unwrap().unbind();
        let mut discrete_env = PythonDiscreteActionEnv::<f32>::from_py_env(
            seeded_config("seed-once-discrete"),
            discrete_object,
        )
        .unwrap();
        discrete_env.reset().unwrap();
        discrete_env.reset().unwrap();
        assert_seeded_once_then_unseeded(discrete_env.env.bind(py));

        let multibinary_object = locals
            .get_item("multibinary_env")
            .unwrap()
            .unwrap()
            .unbind();
        let mut multibinary_env = PythonMultiBinaryActionEnv::<f32>::from_py_env(
            seeded_config("seed-once-multibinary"),
            multibinary_object,
        )
        .unwrap();
        multibinary_env.reset().unwrap();
        multibinary_env.reset().unwrap();
        assert_seeded_once_then_unseeded(multibinary_env.env.bind(py));

        let multidiscrete_object = locals
            .get_item("multidiscrete_env")
            .unwrap()
            .unwrap()
            .unbind();
        let mut multidiscrete_env = PythonMultiDiscreteActionEnv::<f32>::from_py_env(
            seeded_config("seed-once-multidiscrete"),
            multidiscrete_object,
        )
        .unwrap();
        multidiscrete_env.reset().unwrap();
        multidiscrete_env.reset().unwrap();
        assert_seeded_once_then_unseeded(multidiscrete_env.env.bind(py));
    });
}

#[cfg(all(feature = "python", not(feature = "numpy")))]
#[test]
fn python_object_discrete_action_env_rejects_negative_start() {
    use gymnasium_core::{PythonDiscreteActionEnv, PythonEnvConfig, RenderMode};
    use pyo3::{
        ffi::c_str,
        types::{PyDict, PyDictMethods},
    };

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
Discrete = type("Discrete", (), {})
Box = type("Box", (), {})

action_space = Discrete()
action_space.n = 3
action_space.start = -1

observation_space = Box()
observation_space.shape = (2,)
observation_space.low = [-1.0, -1.0]
observation_space.high = [1.0, 1.0]

Env = type("Env", (), {})
env = Env()
env.action_space = action_space
env.observation_space = observation_space
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .unwrap();

        let env_object = locals.get_item("env").unwrap().unwrap().unbind();
        let err = match PythonDiscreteActionEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "negative-start-discrete".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            env_object,
        ) {
            Ok(_) => {
                panic!("negative Discrete action starts cannot be represented as usize actions")
            }
            Err(err) => err,
        };

        let message = err.to_string();
        assert!(
            message.contains("action_space"),
            "unexpected error: {message}"
        );
        assert!(
            message.contains("Discrete.start"),
            "unexpected error: {message}"
        );
        assert!(
            message.contains("Discrete action space start must be a non-negative usize"),
            "unexpected error: {message}"
        );
    });
}

#[cfg(all(feature = "python", not(feature = "numpy")))]
#[test]
fn python_object_env_reports_box_bound_conversion_context() {
    use gymnasium_core::{PythonEnv, PythonEnvConfig, RenderMode};
    use pyo3::{
        ffi::c_str,
        types::{PyDict, PyDictMethods},
    };

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
Box = type("Box", (), {})

class Env:
    def __init__(self):
        self.action_space = Box()
        self.action_space.shape = (1,)
        self.action_space.low = ["bad"]
        self.action_space.high = [1.0]
        self.observation_space = Box()
        self.observation_space.shape = (1,)
        self.observation_space.low = [-10.0]
        self.observation_space.high = [10.0]

env = Env()
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .unwrap();

        let env_object = locals.get_item("env").unwrap().unwrap().unbind();
        let err = match PythonEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "object-box-bound-context".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            env_object,
        ) {
            Ok(_) => panic!("Python object backend should reject non-f32 Box.low values"),
            Err(err) => err,
        };

        let message = err.to_string();
        assert!(
            message.contains("action_space"),
            "unexpected error: {message}"
        );
        assert!(
            message.contains("Python object Box.low"),
            "unexpected error: {message}"
        );
    });
}

#[cfg(all(feature = "python", not(feature = "numpy")))]
#[test]
fn python_object_env_rejects_box_bounds_that_do_not_match_shape() {
    use gymnasium_core::{PythonEnv, PythonEnvConfig, RenderMode};
    use pyo3::{
        ffi::c_str,
        types::{PyDict, PyDictMethods},
    };

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
Box = type("Box", (), {})

class Env:
    def __init__(self):
        self.action_space = Box()
        self.action_space.shape = (2, 2)
        self.action_space.low = [-1.0, -1.0, -1.0]
        self.action_space.high = [1.0, 1.0, 1.0]
        self.observation_space = Box()
        self.observation_space.shape = (1,)
        self.observation_space.low = [-10.0]
        self.observation_space.high = [10.0]

env = Env()
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .unwrap();

        let env_object = locals.get_item("env").unwrap().unwrap().unbind();
        let err = match PythonEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "object-box-bound-shape-mismatch".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            env_object,
        ) {
            Ok(_) => {
                panic!("Python object backend should reject Box bounds that do not match shape")
            }
            Err(err) => err,
        };

        let message = err.to_string();
        assert!(
            message.contains("action_space"),
            "unexpected error: {message}"
        );
        assert!(message.contains("Box.shape"), "unexpected error: {message}");
    });
}

#[cfg(all(feature = "python", not(feature = "numpy")))]
#[test]
fn python_object_env_reports_observation_box_shape_context() {
    use gymnasium_core::{PythonEnv, PythonEnvConfig, RenderMode};
    use pyo3::{
        ffi::c_str,
        types::{PyDict, PyDictMethods},
    };

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
Box = type("Box", (), {})

class Env:
    def __init__(self):
        self.action_space = Box()
        self.action_space.shape = (1,)
        self.action_space.low = [-1.0]
        self.action_space.high = [1.0]
        self.observation_space = Box()
        self.observation_space.shape = (2, 2)
        self.observation_space.low = [-10.0, -10.0, -10.0]
        self.observation_space.high = [10.0, 10.0, 10.0]

env = Env()
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .unwrap();

        let env_object = locals.get_item("env").unwrap().unwrap().unbind();
        let err = match PythonEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "object-observation-box-shape-context".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            env_object,
        ) {
            Ok(_) => {
                panic!(
                    "Python object backend should reject observation Box bounds that do not match \
                     shape"
                )
            }
            Err(err) => err,
        };

        let message = err.to_string();
        assert!(
            message.contains("observation_space"),
            "unexpected error: {message}"
        );
        assert!(message.contains("Box.shape"), "unexpected error: {message}");
    });
}

#[cfg(all(feature = "python", not(feature = "numpy")))]
#[test]
fn python_object_env_reports_observation_box_low_attr_context() {
    use gymnasium_core::{PythonEnv, PythonEnvConfig, RenderMode};
    use pyo3::{
        ffi::c_str,
        types::{PyDict, PyDictMethods},
    };

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
Box = type("Box", (), {})

class Env:
    def __init__(self):
        self.action_space = Box()
        self.action_space.shape = (1,)
        self.action_space.low = [-1.0]
        self.action_space.high = [1.0]
        self.observation_space = Box()
        self.observation_space.shape = (1,)
        self.observation_space.high = [10.0]

env = Env()
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .unwrap();

        let env_object = locals.get_item("env").unwrap().unwrap().unbind();
        let err = match PythonEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "object-observation-box-low-attr-context".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            env_object,
        ) {
            Ok(_) => panic!("Python object backend should reject observation Box without low"),
            Err(err) => err,
        };

        let message = err.to_string();
        assert!(
            message.contains("observation_space"),
            "unexpected error: {message}"
        );
        assert!(message.contains("Box.low"), "unexpected error: {message}");
    });
}

#[cfg(all(feature = "python", not(feature = "numpy")))]
#[test]
fn python_object_env_reports_missing_observation_space_context() {
    use gymnasium_core::{PythonEnv, PythonEnvConfig, RenderMode};
    use pyo3::{
        ffi::c_str,
        types::{PyDict, PyDictMethods},
    };

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
Box = type("Box", (), {})

class Env:
    def __init__(self):
        self.action_space = Box()
        self.action_space.shape = (1,)
        self.action_space.low = [-1.0]
        self.action_space.high = [1.0]

env = Env()
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .unwrap();

        let env_object = locals.get_item("env").unwrap().unwrap().unbind();
        let err = match PythonEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "object-missing-observation-space-context".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            env_object,
        ) {
            Ok(_) => panic!("Python object backend should reject env without observation_space"),
            Err(err) => err,
        };

        let message = err.to_string();
        assert!(
            message.contains("observation_space"),
            "unexpected error: {message}"
        );
        assert!(
            message.contains("Python env"),
            "unexpected error: {message}"
        );
    });
}

#[cfg(all(feature = "python", not(feature = "numpy")))]
#[test]
fn python_object_env_reports_space_classification_context() {
    use gymnasium_core::{PythonEnv, PythonEnvConfig, RenderMode};
    use pyo3::{
        ffi::c_str,
        types::{PyDict, PyDictMethods},
    };

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
Box = type("Box", (), {})

class BrokenActionClassSpace:
    def __getattribute__(self, name):
        if name == "__class__":
            raise ValueError("broken action class metadata")
        return object.__getattribute__(self, name)

class BrokenObservationClassSpace:
    def __getattribute__(self, name):
        if name == "__class__":
            raise ValueError("broken observation class metadata")
        return object.__getattribute__(self, name)

class BaseEnv:
    def make_box(self):
        space = Box()
        space.shape = (1,)
        space.low = [-1.0]
        space.high = [1.0]
        return space

class BadActionEnv(BaseEnv):
    def __init__(self):
        self.action_space = BrokenActionClassSpace()
        self.observation_space = self.make_box()

class BadObservationEnv(BaseEnv):
    def __init__(self):
        self.action_space = self.make_box()
        self.observation_space = BrokenObservationClassSpace()

bad_action_env = BadActionEnv()
bad_observation_env = BadObservationEnv()
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .unwrap();

        let bad_action_env = locals.get_item("bad_action_env").unwrap().unwrap().unbind();
        let err = match PythonEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "object-action-space-classification-context".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            bad_action_env,
        ) {
            Ok(_) => panic!("broken action-space classification should be rejected"),
            Err(err) => err,
        };
        let message = err.to_string();
        assert!(
            message.contains("action_space"),
            "unexpected error: {message}"
        );
        assert!(
            message.contains("broken action class metadata"),
            "unexpected error: {message}"
        );

        let bad_observation_env = locals
            .get_item("bad_observation_env")
            .unwrap()
            .unwrap()
            .unbind();
        let err = match PythonEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "object-observation-space-classification-context".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            bad_observation_env,
        ) {
            Ok(_) => panic!("broken observation-space classification should be rejected"),
            Err(err) => err,
        };
        let message = err.to_string();
        assert!(
            message.contains("observation_space"),
            "unexpected error: {message}"
        );
        assert!(
            message.contains("broken observation class metadata"),
            "unexpected error: {message}"
        );
    });
}

#[cfg(all(feature = "python", not(feature = "numpy")))]
#[test]
fn python_object_discrete_action_env_accepts_subclassed_spaces() {
    use gymnasium_core::{
        Env, PyTensor, PythonDiscreteActionEnv, PythonEnvConfig, RenderMode, TensorLike,
    };
    use pyo3::{
        ffi::c_str,
        types::{PyAnyMethods, PyDict, PyDictMethods},
    };

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
Discrete = type("Discrete", (), {})
Box = type("Box", (), {})

class MyDiscrete(Discrete):
    pass

class MyBox(Box):
    pass

class Env:
    def __init__(self):
        self.action_space = MyDiscrete()
        self.action_space.n = 3
        self.action_space.start = 1
        self.observation_space = MyBox()
        self.observation_space.shape = (2,)
        self.observation_space.low = [-10.0, -10.0]
        self.observation_space.high = [10.0, 10.0]
        self.last_action = None

    def reset(self, seed=None):
        return [0.0, 0.5], {"seed": seed}

    def step(self, action):
        self.last_action = action
        return [float(action), -0.5], 0.0, False, False, {}

env = Env()
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .unwrap();

        let env_object = locals.get_item("env").unwrap().unwrap().unbind();
        let mut env = PythonDiscreteActionEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "subclassed-discrete-box-spaces".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            env_object,
        )
        .unwrap();

        let reset = env.reset().unwrap();
        assert_eq!(reset.observation.to_vec().unwrap(), vec![0.0, 0.5]);

        let action = <PyTensor<usize> as TensorLike<usize>>::from_vec(vec![2]).unwrap();
        let step = env.step(action).unwrap();
        assert_eq!(step.observation.to_vec().unwrap(), vec![2.0, -0.5]);

        let last_action: usize = env
            .env
            .bind(py)
            .getattr("last_action")
            .unwrap()
            .extract()
            .unwrap();
        assert_eq!(last_action, 2);
    });
}

#[cfg(all(feature = "python", not(feature = "numpy")))]
#[test]
fn python_object_integer_action_envs_accept_real_gymnasium_spaces() {
    use gymnasium_core::{
        Env, PyTensor, PythonEnvConfig, PythonMultiBinaryActionEnv, PythonMultiDiscreteActionEnv,
        RenderMode, TensorLike,
    };
    use pyo3::{
        ffi::c_str,
        types::{PyAnyMethods, PyDict, PyDictMethods},
    };

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        if py.import("gymnasium").is_err() || py.import("numpy").is_err() {
            eprintln!("Skipping Python object integer action smoke because gymnasium/numpy is not installed");
            return;
        }

        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
import gymnasium as gym
import numpy as np

class MultiBinaryEnv:
    def __init__(self):
        self.action_space = gym.spaces.MultiBinary((2, 2))
        self.observation_space = gym.spaces.Box(
            low=np.array([-10.0, -10.0], dtype=np.float32),
            high=np.array([10.0, 10.0], dtype=np.float32),
            dtype=np.float32,
        )
        self.last_action = None

    def reset(self, seed=None):
        return [0.0, 0.5], {"seed": seed}

    def step(self, action):
        self.last_action = action
        return [float(action[0][0]), float(action[1][1])], 0.0, False, False, {}

class MultiDiscreteEnv:
    def __init__(self):
        self.action_space = gym.spaces.MultiDiscrete(
            np.array([[3, 2], [4, 5]], dtype=np.int64),
            start=np.array([[1, 5], [0, 2]], dtype=np.int64),
        )
        self.observation_space = gym.spaces.Box(
            low=np.array([-10.0, -10.0], dtype=np.float32),
            high=np.array([10.0, 10.0], dtype=np.float32),
            dtype=np.float32,
        )
        self.last_action = None

    def reset(self, seed=None):
        return [0.0, 0.5], {"seed": seed}

    def step(self, action):
        self.last_action = action
        return [float(action[0][0]), float(action[1][1])], 0.0, False, False, {}

multibinary_env = MultiBinaryEnv()
multidiscrete_env = MultiDiscreteEnv()
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .unwrap();

        let multibinary_object = locals
            .get_item("multibinary_env")
            .unwrap()
            .unwrap()
            .unbind();
        let mut multibinary_env = PythonMultiBinaryActionEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "real-gymnasium-object-multibinary".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            multibinary_object,
        )
        .unwrap();
        let action =
            <PyTensor<u8> as TensorLike<u8>>::from_shape_vec(&[2, 2], vec![1, 0, 0, 1]).unwrap();
        let step = multibinary_env.step(action).unwrap();
        assert_eq!(step.observation.to_vec().unwrap(), vec![1.0, 1.0]);
        let last_action = multibinary_env
            .env
            .bind(py)
            .getattr("last_action")
            .unwrap()
            .extract::<Vec<Vec<u8>>>()
            .unwrap();
        assert_eq!(last_action, vec![vec![1, 0], vec![0, 1]]);

        let multidiscrete_object = locals
            .get_item("multidiscrete_env")
            .unwrap()
            .unwrap()
            .unbind();
        let mut multidiscrete_env = PythonMultiDiscreteActionEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "real-gymnasium-object-multidiscrete".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            multidiscrete_object,
        )
        .unwrap();
        let action =
            <PyTensor<usize> as TensorLike<usize>>::from_shape_vec(&[2, 2], vec![2, 6, 3, 4])
                .unwrap();
        let step = multidiscrete_env.step(action).unwrap();
        assert_eq!(step.observation.to_vec().unwrap(), vec![2.0, 4.0]);
        let last_action = multidiscrete_env
            .env
            .bind(py)
            .getattr("last_action")
            .unwrap()
            .extract::<Vec<Vec<usize>>>()
            .unwrap();
        assert_eq!(last_action, vec![vec![2, 6], vec![3, 4]]);
    });
}

#[cfg(all(feature = "python", not(feature = "numpy")))]
#[test]
fn python_object_multibinary_action_env_passes_vector_to_python_step() {
    use gymnasium_core::{
        Env, PyTensor, PythonEnvConfig, PythonMultiBinaryActionEnv, RenderMode, TensorLike,
    };
    use pyo3::{
        ffi::c_str,
        types::{PyAnyMethods, PyDict, PyDictMethods},
    };

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
MultiBinary = type("MultiBinary", (), {})
Box = type("Box", (), {})

class Env:
    def __init__(self):
        self.action_space = MultiBinary()
        self.action_space.n = (2, 2)
        self.action_space.shape = (2, 2)
        self.observation_space = Box()
        self.observation_space.shape = (2,)
        self.observation_space.low = [-10.0, -10.0]
        self.observation_space.high = [10.0, 10.0]
        self.last_action = None

    def reset(self, seed=None):
        return [0.0, 0.5], {"seed": seed}

    def step(self, action):
        self.last_action = action
        return [float(action[0][0]), float(action[1][1])], 0.0, False, False, {}

env = Env()
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .unwrap();

        let env_object = locals.get_item("env").unwrap().unwrap().unbind();
        let mut env = PythonMultiBinaryActionEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "positive-object-multibinary".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            env_object,
        )
        .unwrap();

        let reset = env.reset().unwrap();
        assert_eq!(reset.observation.to_vec().unwrap(), vec![0.0, 0.5]);

        let action =
            <PyTensor<u8> as TensorLike<u8>>::from_shape_vec(&[2, 2], vec![1, 0, 0, 1]).unwrap();
        let step = env.step(action).unwrap();
        assert_eq!(step.observation.to_vec().unwrap(), vec![1.0, 1.0]);

        let last_action = env
            .env
            .bind(py)
            .getattr("last_action")
            .unwrap()
            .extract::<Vec<Vec<u8>>>()
            .unwrap();
        assert_eq!(last_action, vec![vec![1, 0], vec![0, 1]]);
    });
}

#[cfg(all(feature = "python", not(feature = "numpy")))]
#[test]
fn python_object_multidiscrete_action_env_passes_vector_to_python_step() {
    use gymnasium_core::{
        Env, PyTensor, PythonEnvConfig, PythonMultiDiscreteActionEnv, RenderMode, TensorLike,
    };
    use pyo3::{
        ffi::c_str,
        types::{PyAnyMethods, PyDict, PyDictMethods},
    };

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
MultiDiscrete = type("MultiDiscrete", (), {})
Box = type("Box", (), {})

class Env:
    def __init__(self):
        self.action_space = MultiDiscrete()
        self.action_space.nvec = [3, 2]
        self.action_space.start = [1, 5]
        self.action_space.shape = (2,)
        self.observation_space = Box()
        self.observation_space.shape = (2,)
        self.observation_space.low = [-10.0, -10.0]
        self.observation_space.high = [10.0, 10.0]
        self.last_action = None

    def reset(self, seed=None):
        return [0.0, 0.5], {"seed": seed}

    def step(self, action):
        self.last_action = action
        return [float(action[0]), float(action[1])], 0.0, False, False, {}

env = Env()
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .unwrap();

        let env_object = locals.get_item("env").unwrap().unwrap().unbind();
        let mut env = PythonMultiDiscreteActionEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "positive-object-multidiscrete".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            env_object,
        )
        .unwrap();

        let reset = env.reset().unwrap();
        assert_eq!(reset.observation.to_vec().unwrap(), vec![0.0, 0.5]);

        let action = <PyTensor<usize> as TensorLike<usize>>::from_vec(vec![2, 6]).unwrap();
        let step = env.step(action).unwrap();
        assert_eq!(step.observation.to_vec().unwrap(), vec![2.0, 6.0]);

        let last_action = env
            .env
            .bind(py)
            .getattr("last_action")
            .unwrap()
            .extract::<Vec<usize>>()
            .unwrap();
        assert_eq!(last_action, vec![2, 6]);
    });
}

#[cfg(all(feature = "python", not(feature = "numpy")))]
#[test]
fn python_object_env_reports_typed_integer_action_adapter_for_multibinary_and_multidiscrete() {
    use gymnasium_core::{GymnasiumError, PythonEnv, PythonEnvConfig, PythonSpaceKind, RenderMode};
    use pyo3::{
        ffi::c_str,
        types::{PyDict, PyDictMethods},
    };

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
Box = type("Box", (), {})
MultiBinary = type("MultiBinary", (), {})
MultiDiscrete = type("MultiDiscrete", (), {})

class BaseEnv:
    def __init__(self):
        self.observation_space = Box()
        self.observation_space.shape = (2,)
        self.observation_space.low = [-10.0, -10.0]
        self.observation_space.high = [10.0, 10.0]

    def close(self):
        pass

class MultiBinaryEnv(BaseEnv):
    def __init__(self):
        super().__init__()
        self.action_space = MultiBinary()
        self.action_space.n = (2, 2)

class MultiDiscreteEnv(BaseEnv):
    def __init__(self):
        super().__init__()
        self.action_space = MultiDiscrete()
        self.action_space.nvec = [3, 2]

multibinary_env = MultiBinaryEnv()
multidiscrete_env = MultiDiscreteEnv()
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .unwrap();

        let multibinary_env = locals
            .get_item("multibinary_env")
            .unwrap()
            .unwrap()
            .unbind();
        let err = match PythonEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "object-multibinary-as-box-env".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            multibinary_env,
        ) {
            Ok(_) => panic!("MultiBinary action space should require a typed integer adapter"),
            Err(err) => err,
        };
        assert!(
            err.to_string()
                .contains("MultiBinary Python spaces need typed integer action support"),
            "unexpected error: {err}"
        );
        assert!(matches!(
            &err,
            GymnasiumError::UnsupportedPythonSpace {
                space_label,
                space_kind: PythonSpaceKind::MultiBinary,
                adapter: "PythonEnv<T>",
            } if space_label == "action_space"
        ));

        let multidiscrete_env = locals
            .get_item("multidiscrete_env")
            .unwrap()
            .unwrap()
            .unbind();
        let err = match PythonEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "object-multidiscrete-as-box-env".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            multidiscrete_env,
        ) {
            Ok(_) => panic!("MultiDiscrete action space should require a typed integer adapter"),
            Err(err) => err,
        };
        assert!(
            err.to_string()
                .contains("MultiDiscrete Python spaces need typed integer action support"),
            "unexpected error: {err}"
        );
        assert!(matches!(
            &err,
            GymnasiumError::UnsupportedPythonSpace {
                space_label,
                space_kind: PythonSpaceKind::MultiDiscrete,
                adapter: "PythonEnv<T>",
            } if space_label == "action_space"
        ));
    });
}

#[cfg(all(feature = "python", not(feature = "numpy")))]
#[test]
fn python_object_env_render_close_and_unsupported_space_diagnostics() {
    use gymnasium_core::{Env, PythonEnv, PythonEnvConfig, RenderMode, TensorLike};
    use pyo3::{
        ffi::c_str,
        types::{PyAnyMethods, PyDict},
    };

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        if py.import("gymnasium").is_err() || py.import("numpy").is_err() {
            eprintln!("Skipping Python object env smoke because gymnasium/numpy is not installed");
            return;
        }

        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
import gymnasium as gym
import numpy as np

class TextBoxEnv:
    def __init__(self):
        self.action_space = gym.spaces.Box(
            low=np.array([-1.0], dtype=np.float32),
            high=np.array([1.0], dtype=np.float32),
            dtype=np.float32,
        )
        self.observation_space = gym.spaces.Box(
            low=np.array([-10.0, -10.0], dtype=np.float32),
            high=np.array([10.0, 10.0], dtype=np.float32),
            dtype=np.float32,
        )
        self.closed = False

    def reset(self, seed=None):
        self.seed = seed
        return [0.0, 0.5], {"seed": seed}

    def step(self, action):
        return [float(action[0]), 0.0], 1.25, False, False, {"action": action}

    def render(self):
        return "frame"

    def close(self):
        self.closed = True

class DiscreteActionEnv(TextBoxEnv):
    def __init__(self):
        super().__init__()
        self.action_space = gym.spaces.Discrete(2)

env = TextBoxEnv()
bad_env = DiscreteActionEnv()
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .unwrap();

        let env_object = locals.get_item("env").unwrap().unbind();
        let mut env = PythonEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "text-box".to_string(),
                seed: Some(23),
                render_mode: RenderMode::Text,
            },
            env_object,
        )
        .unwrap();

        let reset = env.reset().unwrap();
        assert_eq!(reset.observation.to_vec().unwrap(), vec![0.0, 0.5]);

        let render = env.render().unwrap();
        assert_eq!(render.as_text(), Some("frame"));

        env.close().unwrap();
        let closed: bool = env
            .env
            .bind(py)
            .getattr("closed")
            .unwrap()
            .extract()
            .unwrap();
        assert!(closed);

        let bad_env_object = locals.get_item("bad_env").unwrap().unbind();
        let err = match PythonEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "bad-env".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            bad_env_object,
        ) {
            Ok(_) => panic!("Discrete action space should be rejected"),
            Err(err) => err,
        };
        assert!(err
            .to_string()
            .contains("Discrete Python spaces need typed integer action support"));
    });
}

#[cfg(all(feature = "python", not(feature = "numpy")))]
#[test]
fn python_object_env_render_image_requires_uint8_dtype() {
    use gymnasium_core::{Env, PyTensor, PythonEnv, PythonEnvConfig, RenderMode, TensorLike};
    use pyo3::{
        ffi::c_str,
        types::{PyDict, PyDictMethods},
    };

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        if py.import("gymnasium").is_err() || py.import("numpy").is_err() {
            eprintln!(
                "Skipping Python object render dtype smoke because gymnasium/numpy is not \
                 installed"
            );
            return;
        }

        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
import gymnasium as gym
import numpy as np

class ImageEnv:
    def __init__(self):
        self.action_space = gym.spaces.Box(
            low=np.array([-1.0], dtype=np.float32),
            high=np.array([1.0], dtype=np.float32),
            dtype=np.float32,
        )
        self.observation_space = gym.spaces.Box(
            low=np.array([-1.0], dtype=np.float32),
            high=np.array([1.0], dtype=np.float32),
            dtype=np.float32,
        )

    def reset(self, seed=None):
        return [0.0], {}

    def step(self, action):
        return [float(action[0])], 0.0, False, False, {}

class Uint8ImageEnv(ImageEnv):
    def render(self):
        # A well-formed rgb_array frame: (H, W, 3) uint8.
        return np.array([[[1, 2, 3], [4, 5, 6]]], dtype=np.uint8)

class Float32ImageEnv(ImageEnv):
    def render(self):
        # Same shape, wrong dtype: must be rejected, not silently coerced.
        return np.array([[[0.1, 0.2, 0.3]]], dtype=np.float32)

good_env = Uint8ImageEnv()
bad_env = Float32ImageEnv()
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .unwrap();

        let good_env_object = locals.get_item("good_env").unwrap().unwrap().unbind();
        let mut good_env = PythonEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "object-render-image-uint8".to_string(),
                seed: None,
                render_mode: RenderMode::Image,
            },
            good_env_object,
        )
        .unwrap();

        let render = good_env.render().unwrap();
        let image = render
            .opaque_ref::<PyTensor<u8>>()
            .expect("valid uint8 render output should convert to PyTensor<u8>");
        assert_eq!(image.to_vec().unwrap(), vec![1, 2, 3, 4, 5, 6]);

        let bad_env_object = locals.get_item("bad_env").unwrap().unwrap().unbind();
        let mut bad_env = PythonEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "object-render-image-float32".to_string(),
                seed: None,
                render_mode: RenderMode::Image,
            },
            bad_env_object,
        )
        .unwrap();

        let err = match bad_env.render() {
            Ok(_) => panic!("float32 render output should be rejected, not silently coerced"),
            Err(err) => err,
        };
        assert!(
            err.to_string().contains("float32"),
            "error should name the offending dtype: {err}"
        );
        assert!(
            err.to_string().contains("uint8"),
            "error should name the expected dtype: {err}"
        );
    });
}

#[cfg(all(feature = "python", not(feature = "numpy")))]
#[test]
fn python_object_multidiscrete_action_env_reports_nvec_attr_context() {
    use gymnasium_core::{PythonEnvConfig, PythonMultiDiscreteActionEnv, RenderMode};
    use pyo3::{
        ffi::c_str,
        types::{PyDict, PyDictMethods},
    };

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
MultiDiscrete = type("MultiDiscrete", (), {})
Box = type("Box", (), {})

class Env:
    def __init__(self):
        self.action_space = MultiDiscrete()
        self.action_space.start = [0, 0]
        self.observation_space = Box()
        self.observation_space.shape = (2,)
        self.observation_space.low = [-10.0, -10.0]
        self.observation_space.high = [10.0, 10.0]

env = Env()

class BadStartEnv:
    def __init__(self):
        self.action_space = MultiDiscrete()
        self.action_space.nvec = [3, 2]
        self.action_space.start = [-1, 0]
        self.observation_space = Box()
        self.observation_space.shape = (2,)
        self.observation_space.low = [-10.0, -10.0]
        self.observation_space.high = [10.0, 10.0]

bad_start_env = BadStartEnv()
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .unwrap();

        let env_object = locals.get_item("env").unwrap().unwrap().unbind();
        let err = match PythonMultiDiscreteActionEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "object-multidiscrete-missing-nvec-context".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            env_object,
        ) {
            Ok(_) => panic!("MultiDiscrete action spaces without nvec should be rejected"),
            Err(err) => err,
        };

        let message = err.to_string();
        assert!(
            message.contains("action_space"),
            "unexpected error: {message}"
        );
        assert!(
            message.contains("MultiDiscrete.nvec"),
            "unexpected error: {message}"
        );

        let bad_start_env = locals.get_item("bad_start_env").unwrap().unwrap().unbind();
        let err = match PythonMultiDiscreteActionEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "object-multidiscrete-bad-start-context".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            bad_start_env,
        ) {
            Ok(_) => panic!("negative MultiDiscrete starts should be rejected"),
            Err(err) => err,
        };

        let message = err.to_string();
        assert!(
            message.contains("action_space"),
            "unexpected error: {message}"
        );
        assert!(
            message.contains("MultiDiscrete.start"),
            "unexpected error: {message}"
        );
    });
}

#[cfg(all(feature = "python", not(feature = "numpy")))]
#[test]
fn python_object_integer_action_envs_reject_failing_start_accessors() {
    use gymnasium_core::{
        PythonDiscreteActionEnv, PythonEnvConfig, PythonMultiDiscreteActionEnv, RenderMode,
    };
    use pyo3::{
        ffi::c_str,
        types::{PyDict, PyDictMethods},
    };

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
class Box:
    shape = (2,)
    low = [-10.0, -10.0]
    high = [10.0, 10.0]

class Discrete:
    n = 3

    @property
    def start(self):
        raise ValueError("broken discrete start")

class MultiDiscrete:
    nvec = [3, 2]

    @property
    def start(self):
        raise ValueError("broken multidiscrete start")

class DiscreteEnv:
    action_space = Discrete()
    observation_space = Box()

class MultiDiscreteEnv:
    action_space = MultiDiscrete()
    observation_space = Box()

discrete_env = DiscreteEnv()
multidiscrete_env = MultiDiscreteEnv()
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .unwrap();

        let discrete_env = locals.get_item("discrete_env").unwrap().unwrap().unbind();
        let err = match PythonDiscreteActionEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "object-discrete-failing-start-context".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            discrete_env,
        ) {
            Ok(_) => panic!("failing Discrete.start accessors should be rejected"),
            Err(err) => err,
        };
        let message = err.to_string();
        assert!(
            message.contains("action_space"),
            "unexpected error: {message}"
        );
        assert!(
            message.contains("Discrete.start"),
            "unexpected error: {message}"
        );
        assert!(
            message.contains("broken discrete start"),
            "unexpected error: {message}"
        );

        let multidiscrete_env = locals
            .get_item("multidiscrete_env")
            .unwrap()
            .unwrap()
            .unbind();
        let err = match PythonMultiDiscreteActionEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "object-multidiscrete-failing-start-context".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            multidiscrete_env,
        ) {
            Ok(_) => panic!("failing MultiDiscrete.start accessors should be rejected"),
            Err(err) => err,
        };
        let message = err.to_string();
        assert!(
            message.contains("action_space"),
            "unexpected error: {message}"
        );
        assert!(
            message.contains("MultiDiscrete.start"),
            "unexpected error: {message}"
        );
        assert!(
            message.contains("broken multidiscrete start"),
            "unexpected error: {message}"
        );
    });
}

#[cfg(all(feature = "python", not(feature = "numpy")))]
#[test]
fn python_object_integer_action_envs_report_missing_action_attr_context() {
    use gymnasium_core::{
        PythonDiscreteActionEnv, PythonEnvConfig, PythonMultiBinaryActionEnv, RenderMode,
    };
    use pyo3::{
        ffi::c_str,
        types::{PyDict, PyDictMethods},
    };

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
Discrete = type("Discrete", (), {})
MultiBinary = type("MultiBinary", (), {})
Box = type("Box", (), {})

class BaseEnv:
    def __init__(self):
        self.observation_space = Box()
        self.observation_space.shape = (2,)
        self.observation_space.low = [-10.0, -10.0]
        self.observation_space.high = [10.0, 10.0]

class DiscreteEnv(BaseEnv):
    def __init__(self):
        super().__init__()
        self.action_space = Discrete()

class MultiBinaryEnv(BaseEnv):
    def __init__(self):
        super().__init__()
        self.action_space = MultiBinary()

discrete_env = DiscreteEnv()
multibinary_env = MultiBinaryEnv()
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .unwrap();

        let discrete_env = locals.get_item("discrete_env").unwrap().unwrap().unbind();
        let err = match PythonDiscreteActionEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "object-discrete-missing-n-context".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            discrete_env,
        ) {
            Ok(_) => panic!("Discrete action spaces without n should be rejected"),
            Err(err) => err,
        };
        let message = err.to_string();
        assert!(
            message.contains("action_space"),
            "unexpected error: {message}"
        );
        assert!(
            message.contains("Discrete.n"),
            "unexpected error: {message}"
        );

        let multibinary_env = locals
            .get_item("multibinary_env")
            .unwrap()
            .unwrap()
            .unbind();
        let err = match PythonMultiBinaryActionEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "object-multibinary-missing-n-context".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            multibinary_env,
        ) {
            Ok(_) => panic!("MultiBinary action spaces without n should be rejected"),
            Err(err) => err,
        };
        let message = err.to_string();
        assert!(
            message.contains("action_space"),
            "unexpected error: {message}"
        );
        assert!(
            message.contains("MultiBinary.n"),
            "unexpected error: {message}"
        );
    });
}

#[cfg(all(feature = "python", not(feature = "numpy")))]
#[test]
fn python_object_integer_action_envs_report_tolist_failure_context() {
    use gymnasium_core::{
        PythonEnvConfig, PythonMultiBinaryActionEnv, PythonMultiDiscreteActionEnv, RenderMode,
    };
    use pyo3::{
        ffi::c_str,
        types::{PyDict, PyDictMethods},
    };

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
class Box:
    shape = (2,)
    low = [-10.0, -10.0]
    high = [10.0, 10.0]

class BadArray:
    def __init__(self, message):
        self.message = message

    def tolist(self):
        raise ValueError(self.message)

class MultiBinary:
    pass

class MultiDiscrete:
    pass

class MultiBinaryEnv:
    action_space = MultiBinary()
    action_space.n = BadArray("broken multibinary n tolist")
    observation_space = Box()

class MultiDiscreteNvecEnv:
    action_space = MultiDiscrete()
    action_space.nvec = BadArray("broken multidiscrete nvec tolist")
    action_space.start = [0, 0]
    observation_space = Box()

class MultiDiscreteStartEnv:
    action_space = MultiDiscrete()
    action_space.nvec = [3, 2]
    action_space.start = BadArray("broken multidiscrete start tolist")
    observation_space = Box()

multibinary_env = MultiBinaryEnv()
multidiscrete_nvec_env = MultiDiscreteNvecEnv()
multidiscrete_start_env = MultiDiscreteStartEnv()
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .unwrap();

        let multibinary_env = locals
            .get_item("multibinary_env")
            .unwrap()
            .unwrap()
            .unbind();
        let err = match PythonMultiBinaryActionEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "object-multibinary-n-tolist-context".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            multibinary_env,
        ) {
            Ok(_) => panic!("failing MultiBinary.n tolist conversion should be rejected"),
            Err(err) => err,
        };
        let message = err.to_string();
        assert!(
            message.contains("action_space"),
            "unexpected error: {message}"
        );
        assert!(
            message.contains("MultiBinary.n"),
            "unexpected error: {message}"
        );
        assert!(
            message.contains("broken multibinary n tolist"),
            "unexpected error: {message}"
        );

        let multidiscrete_nvec_env = locals
            .get_item("multidiscrete_nvec_env")
            .unwrap()
            .unwrap()
            .unbind();
        let err = match PythonMultiDiscreteActionEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "object-multidiscrete-nvec-tolist-context".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            multidiscrete_nvec_env,
        ) {
            Ok(_) => panic!("failing MultiDiscrete.nvec tolist conversion should be rejected"),
            Err(err) => err,
        };
        let message = err.to_string();
        assert!(
            message.contains("action_space"),
            "unexpected error: {message}"
        );
        assert!(
            message.contains("MultiDiscrete.nvec"),
            "unexpected error: {message}"
        );
        assert!(
            message.contains("broken multidiscrete nvec tolist"),
            "unexpected error: {message}"
        );

        let multidiscrete_start_env = locals
            .get_item("multidiscrete_start_env")
            .unwrap()
            .unwrap()
            .unbind();
        let err = match PythonMultiDiscreteActionEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "object-multidiscrete-start-tolist-context".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            multidiscrete_start_env,
        ) {
            Ok(_) => panic!("failing MultiDiscrete.start tolist conversion should be rejected"),
            Err(err) => err,
        };
        let message = err.to_string();
        assert!(
            message.contains("action_space"),
            "unexpected error: {message}"
        );
        assert!(
            message.contains("MultiDiscrete.start"),
            "unexpected error: {message}"
        );
        assert!(
            message.contains("broken multidiscrete start tolist"),
            "unexpected error: {message}"
        );
    });
}

#[cfg(feature = "cubecl-wgpu")]
#[test]
fn cubecl_wgpu_buffer_metadata_and_expect_are_truthful() {
    use cubecl::prelude::*;
    use cubecl::wgpu::{WgpuDevice, WgpuRuntime};
    use gymnasium_core::{BackendKind, CubeClWgpuBuffer, DeviceDType, DeviceKind, GymnasiumError};

    let device = WgpuDevice::default();
    let client = WgpuRuntime::client(&device);
    let n = 3usize;
    let handle = client.create_from_slice(u32::as_bytes(&vec![7u32; n]));
    // SAFETY: `handle` was allocated directly above by the client for `device`.
    let buffer = unsafe {
        CubeClWgpuBuffer::try_from_handle(handle, vec![n], DeviceDType::U32, device.clone())
    }
    .expect("byte extent matches shape/dtype");

    let metadata = buffer.metadata();
    assert_eq!(metadata.backend, BackendKind::CubeClWgpu);
    assert_eq!(
        metadata.device,
        DeviceKind::Provider {
            backend: "cubecl-wgpu",
            device: format!("{device:?}"),
        }
    );
    assert_eq!(metadata.dtype, "u32");
    assert_eq!(metadata.shape, vec![n]);
    assert!(metadata.is_contiguous);

    buffer
        .expect(&[n], DeviceDType::U32, &device)
        .expect("matching lease must pass expect()");

    let shape_error = buffer
        .expect(&[n + 1], DeviceDType::U32, &device)
        .expect_err("wrong shape must fail expect()");
    assert!(matches!(shape_error, GymnasiumError::ValueError(_)));
    assert!(shape_error.to_string().contains("shape"));

    let dtype_error = buffer
        .expect(&[n], DeviceDType::F32, &device)
        .expect_err("wrong dtype must fail expect()");
    assert!(matches!(dtype_error, GymnasiumError::ValueError(_)));
    assert!(dtype_error.to_string().contains("dtype"));

    let device_error = buffer
        .expect(&[n], DeviceDType::U32, &WgpuDevice::Cpu)
        .expect_err("wrong device must fail expect()");
    assert!(matches!(device_error, GymnasiumError::ValueError(_)));
    assert!(device_error.to_string().contains("device"));
}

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
        <ArrayF32 as TensorLike<f32>>::from_shape_vec(&[2, 2], vec![1.0, 2.0, 3.0, 4.0]).unwrap();

    // (1) the read view sees exactly what `to_vec` exports.
    let expected = tensor.to_vec().unwrap();
    let seen = tensor.with_host_read(<[f32]>::to_vec).unwrap();
    assert_eq!(seen, Some(expected));

    // (2) write-view mutations are visible to a subsequent `to_vec`.
    let touched = tensor
        .with_host_write(|values| {
            for value in values.iter_mut() {
                *value *= 10.0;
            }
            values.len()
        })
        .unwrap();
    assert_eq!(touched, Some(4));
    assert_eq!(tensor.to_vec().unwrap(), vec![10.0, 20.0, 30.0, 40.0]);

    // (3) a non-standard (transposed / column-major) layout has no sound
    // borrowed path: logical order != memory order.
    let mut transposed = tensor.reversed_axes();
    assert!(!ndarray::Array::is_standard_layout(&transposed));
    assert_eq!(transposed.with_host_read(<[f32]>::to_vec).unwrap(), None);
    assert_eq!(
        transposed.with_host_write(|values| values.len()).unwrap(),
        None
    );
    // The refusal must not have disturbed the values.
    assert_eq!(transposed.to_vec().unwrap(), vec![10.0, 30.0, 20.0, 40.0]);
}

#[cfg(feature = "ndarray")]
#[test]
fn ndarray_host_views_handle_zero_length_tensors() {
    let mut tensor = <ArrayI32 as TensorLike<i32>>::from_shape_vec(&[0], Vec::new()).unwrap();
    assert_eq!(
        tensor.with_host_read(<[i32]>::to_vec).unwrap(),
        Some(vec![])
    );
    assert_eq!(
        tensor.with_host_write(|values| values.len()).unwrap(),
        Some(0)
    );
}

#[cfg(feature = "burn")]
#[test]
fn burn_host_data_views_read_and_write_in_place() {
    use gymnasium_core::backend::burn::BurnTensor;

    let mut tensor =
        <BurnTensor<f32> as TensorLike<f32>>::from_shape_vec(&[2, 2], vec![1.0, 2.0, 3.0, 4.0])
            .unwrap();

    let expected = tensor.to_vec().unwrap();
    assert_eq!(
        tensor.with_host_read(<[f32]>::to_vec).unwrap(),
        Some(expected)
    );

    let touched = tensor
        .with_host_write(|values| {
            for value in values.iter_mut() {
                *value += 0.5;
            }
            values.len()
        })
        .unwrap();
    assert_eq!(touched, Some(4));
    assert_eq!(tensor.to_vec().unwrap(), vec![1.5, 2.5, 3.5, 4.5]);
}

/// Ranked, potentially device-resident Burn tensors inherit the `Ok(None)`
/// defaults: their storage is not a host slice.
#[cfg(feature = "burn")]
#[test]
fn ranked_burn_tensor_has_no_borrowed_host_view() {
    type RankedBurnTensor1 = burn::tensor::Tensor<burn_ndarray::NdArray<f32>, 1>;

    let mut tensor =
        <RankedBurnTensor1 as TensorLike<f32>>::from_shape_vec(&[3], vec![1.0, 2.0, 3.0]).unwrap();
    assert_eq!(
        <RankedBurnTensor1 as TensorLike<f32>>::with_host_read(&tensor, <[f32]>::to_vec).unwrap(),
        None
    );
    assert_eq!(
        <RankedBurnTensor1 as TensorLike<f32>>::with_host_write(&mut tensor, |values| values.len())
            .unwrap(),
        None
    );
}

#[cfg(feature = "numpy")]
#[test]
fn numpy_host_views_read_write_and_refuse_noncontiguous() {
    type PyArrayF64 = pyo3::Py<numpy::PyArray<f64, numpy::IxDyn>>;

    pyo3::Python::initialize();

    let mut tensor =
        <PyArrayF64 as TensorLike<f64>>::from_shape_vec(&[2, 2], vec![1.0, 2.0, 3.0, 4.0]).unwrap();

    // (1) read view == `to_vec`.
    let expected = tensor.to_vec().unwrap();
    assert_eq!(
        tensor.with_host_read(<[f64]>::to_vec).unwrap(),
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
        .unwrap();
    assert_eq!(touched, Some(4));
    assert_eq!(tensor.to_vec().unwrap(), vec![2.0, 4.0, 6.0, 8.0]);

    // Zero-length arrays are borrowable without touching data pointers.
    let mut empty = <PyArrayF64 as TensorLike<f64>>::from_shape_vec(&[0], Vec::new()).unwrap();
    assert_eq!(empty.with_host_read(<[f64]>::to_vec).unwrap(), Some(vec![]));
    assert_eq!(
        empty.with_host_write(|values| values.len()).unwrap(),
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
            .unwrap()
            .cast_into::<numpy::PyArray<f64, numpy::IxDyn>>()
            .unwrap();
        let mut strided = view.to_owned().unbind();
        assert!(!<PyArrayF64 as TensorLike<f64>>::is_contiguous(&strided));
        assert_eq!(strided.with_host_read(<[f64]>::to_vec).unwrap(), None);
        assert_eq!(
            strided.with_host_write(|values| values.len()).unwrap(),
            None
        );
        assert_eq!(strided.to_vec().unwrap(), vec![0.0, 2.0, 3.0, 5.0]);
    });
}

/// (4) Aliasing-refusal proof: while a mutable NumPy borrow is outstanding,
/// `with_host_read` must report the conflict as an error rather than silently
/// copying around it.
#[cfg(feature = "numpy")]
#[test]
fn numpy_host_read_refuses_while_array_is_mutably_borrowed() {
    use gymnasium_core::GymnasiumError;
    use numpy::PyArrayMethods;

    type PyArrayF64 = pyo3::Py<numpy::PyArray<f64, numpy::IxDyn>>;

    pyo3::Python::initialize();

    let mut tensor =
        <PyArrayF64 as TensorLike<f64>>::from_shape_vec(&[3], vec![1.0, 2.0, 3.0]).unwrap();

    pyo3::Python::attach(|py| {
        let bound = tensor.bind(py);
        let mut guard = bound
            .try_readwrite()
            .expect("a fresh array must be mutably borrowable");
        guard.as_slice_mut().unwrap()[0] = 9.0;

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
        tensor.with_host_read(<[f64]>::to_vec).unwrap(),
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
        <PyArrayF64 as TensorLike<f64>>::from_shape_vec(&[2, 2], vec![1.0, 2.0, 3.0, 4.0]).unwrap();
    let alias = pyo3::Python::attach(|py| tensor.clone_ref(py));
    let pointer_before = tensor.as_ptr();

    let touched = tensor
        .with_host_write(|values| {
            for value in values.iter_mut() {
                *value *= 10.0;
            }
            values.len()
        })
        .unwrap();
    assert_eq!(touched, Some(4));

    assert_eq!(
        tensor.as_ptr(),
        pointer_before,
        "with_host_write must not rebind the Python object"
    );
    assert_eq!(
        alias.to_vec().unwrap(),
        vec![10.0, 20.0, 30.0, 40.0],
        "a pre-existing handle must observe the in-place mutation"
    );

    tensor.replace_from_vec(vec![0.0, 0.0, 0.0, 0.0]).unwrap();
    assert_ne!(
        tensor.as_ptr(),
        pointer_before,
        "replace_from_vec rebinds to fresh storage"
    );
    assert_eq!(
        alias.to_vec().unwrap(),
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

    let mut tensor =
        <PyTensor<f32> as TensorLike<f32>>::from_shape_vec(&[2], vec![1.0, 2.5]).unwrap();
    assert_eq!(tensor.with_host_read(<[f32]>::to_vec).unwrap(), None);
    assert_eq!(tensor.with_host_write(|values| values.len()).unwrap(), None);
}

/// Split: a read-only NumPy array is a permanent capability ABSENCE, not a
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
            .unwrap();
        let kwargs = PyDict::new(py);
        kwargs.set_item("write", false).unwrap();
        array.call_method("setflags", (), Some(&kwargs)).unwrap();

        array
            .cast_into::<numpy::PyArray<f64, numpy::IxDyn>>()
            .unwrap()
            .unbind()
    });

    // Reading a read-only array is perfectly sound.
    assert_eq!(
        tensor.with_host_read(<[f64]>::to_vec).unwrap(),
        Some(vec![0.0, 1.0, 2.0, 3.0])
    );

    // Writing has no borrowed path — absence, not an error.
    let pointer_before = tensor.as_ptr();
    assert_eq!(
        tensor.with_host_write(|values| values.len()).unwrap(),
        None,
        "a read-only array must report absence, not an aliasing conflict"
    );

    // ... and the documented fallback works: `replace_from_vec` rebinds to a
    // fresh, writeable array.
    <PyArrayF64 as TensorLike<f64>>::replace_from_vec(&mut tensor, vec![9.0, 8.0, 7.0, 6.0])
        .unwrap();
    assert_ne!(tensor.as_ptr(), pointer_before);
    assert_eq!(tensor.to_vec().unwrap(), vec![9.0, 8.0, 7.0, 6.0]);
    assert_eq!(
        tensor.with_host_write(|values| values.len()).unwrap(),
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
            .unwrap()
            .cast_into::<numpy::PyArray<f64, numpy::IxDyn>>()
            .unwrap();
        let mut tensor = view.to_owned().unbind();

        // Precondition: the raw memory IS borrowable, it is just in the wrong order.
        assert!(PyUntypedArrayMethods::is_fortran_contiguous(&view));
        assert!(!<PyArrayF64 as TensorLike<f64>>::is_contiguous(&tensor));

        assert_eq!(
            tensor.with_host_read(<[f64]>::to_vec).unwrap(),
            None,
            "an F-contiguous array must be refused, never exposed as [0, 3, 1, 4, 2, 5]"
        );
        assert_eq!(
            tensor.with_host_write(|values| values.len()).unwrap(),
            None,
            "an F-contiguous array must be refused rather than written through in memory order"
        );

        // The refusal left the array untouched; the owned fallback still repacks correctly.
        assert_eq!(tensor.to_vec().unwrap(), vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
    });
}

// NOTE: a burn dtype-mismatch test was written and then REMOVED. The
// only way to build a `BurnTensor<f32>` holding F64 `TensorData` is
// `BurnTensor::<f32>::from_ranked` over a second backend instantiation
// (`NdArray<f64>`), and instantiating that backend flips burn 0.21's global
// default float dtype for the whole test binary — it made the pre-existing
// `burn_ndarray_float_tensors_expose_metadata_spaces_and_batches` fail with
// `expected F64, got F32`. The mismatch path is covered by construction
// instead: `with_host_read` is `TensorData::as_slice`, exactly what the
// already-tested `to_vec` is built on, so both fail identically.

#[cfg(feature = "burn")]
#[test]
fn burn_host_views_handle_zero_length_tensors() {
    use gymnasium_core::backend::burn::BurnTensor;

    let mut tensor =
        <BurnTensor<f32> as TensorLike<f32>>::from_shape_vec(&[0], Vec::new()).unwrap();
    assert_eq!(
        tensor.with_host_read(<[f32]>::to_vec).unwrap(),
        Some(vec![])
    );
    assert_eq!(
        tensor.with_host_write(|values| values.len()).unwrap(),
        Some(0)
    );
}

// ---------------------------------------------------------------------------
// Copy-spy proof that the owned-copy hot paths adopt the borrowed-host
// views.
//
// One spy tensor, three modes, covering the whole tri-state at the ADOPTION
// sites (host_views covers it at the provider sites):
//   BORROWED  — real views: every hot path must complete with ZERO copies.
//   ABSENT    — `Ok(None)`: every hot path must still succeed, via owned copies.
//   ERRORING  — `Err(_)`: every hot path must propagate and pay ZERO copies,
//               i.e. a detected conflict never degrades into a silent copy.
// Together they make the adoption observable without a wall-clock benchmark.
// ---------------------------------------------------------------------------

mod copy_spy {
    use gymnasium_core::{
        env::{Env, EnvConfig, ResetReturn, StepReturn},
        space::BoxSpace,
        GymnasiumError, GymnasiumResult, TensorLike,
    };
    use std::borrow::Cow;
    use std::cell::Cell;
    use std::marker::PhantomData;

    /// The backend offers real borrowed host views.
    pub const BORROWED: u8 = 0;
    /// The backend has no sound borrowed path (`Ok(None)`).
    pub const ABSENT: u8 = 1;
    /// The backend DETECTED an aliasing/borrow conflict (`Err`).
    pub const ERRORING: u8 = 2;

    /// Message carried by every `ERRORING` spy refusal.
    pub const CONFLICT: &str = "spy detected a borrow conflict";

    // Counters are thread-local, and libtest runs every `#[test]` on its own
    // thread, so each test observes only its own copies.
    thread_local! {
        static TO_VEC_CALLS: Cell<usize> = const { Cell::new(0) };
        static REPLACE_CALLS: Cell<usize> = const { Cell::new(0) };
    }

    pub fn reset_counters() {
        TO_VEC_CALLS.with(|calls| calls.set(0));
        REPLACE_CALLS.with(|calls| calls.set(0));
    }

    pub fn to_vec_calls() -> usize {
        TO_VEC_CALLS.with(Cell::get)
    }

    pub fn replace_calls() -> usize {
        REPLACE_CALLS.with(Cell::get)
    }

    pub fn copies() -> usize {
        to_vec_calls() + replace_calls()
    }

    /// A host-backed tensor that counts owned round-trips. `MODE` is one of
    /// [`BORROWED`], [`ABSENT`] or [`ERRORING`] and selects which of the three
    /// The outcomes the borrowed-view methods report.
    pub struct CopySpyTensor<const MODE: u8> {
        shape: Vec<usize>,
        values: Vec<f32>,
    }

    impl<const MODE: u8> CopySpyTensor<MODE> {
        pub fn new(shape: Vec<usize>, values: Vec<f32>) -> Self {
            Self { shape, values }
        }

        pub fn values(&self) -> &[f32] {
            &self.values
        }
    }

    impl<const MODE: u8> TensorLike<f32> for CopySpyTensor<MODE> {
        fn shape(&self) -> Cow<'_, [usize]> {
            Cow::Borrowed(&self.shape)
        }

        fn from_shape_vec(shape: &[usize], data: Vec<f32>) -> GymnasiumResult<Self> {
            Ok(Self {
                shape: shape.to_vec(),
                values: data,
            })
        }

        fn is_contiguous(&self) -> bool {
            true
        }

        fn ensure_contiguous(&mut self) -> GymnasiumResult<()> {
            Ok(())
        }

        fn to_vec(&self) -> GymnasiumResult<Vec<f32>> {
            TO_VEC_CALLS.with(|calls| calls.set(calls.get() + 1));
            Ok(self.values.clone())
        }

        fn replace_from_vec(&mut self, data: Vec<f32>) -> GymnasiumResult<()> {
            REPLACE_CALLS.with(|calls| calls.set(calls.get() + 1));
            self.values = data;
            Ok(())
        }

        fn with_host_read<R>(&self, f: impl FnOnce(&[f32]) -> R) -> GymnasiumResult<Option<R>> {
            match MODE {
                BORROWED => Ok(Some(f(&self.values))),
                ABSENT => Ok(None),
                _ => Err(GymnasiumError::ValueError(CONFLICT.to_string())),
            }
        }

        fn with_host_write<R>(
            &mut self,
            f: impl FnOnce(&mut [f32]) -> R,
        ) -> GymnasiumResult<Option<R>> {
            match MODE {
                BORROWED => Ok(Some(f(&mut self.values))),
                ABSENT => Ok(None),
                _ => Err(GymnasiumError::ValueError(CONFLICT.to_string())),
            }
        }
    }

    #[derive(Clone, Copy)]
    pub struct SpyEnvConfig;

    impl EnvConfig for SpyEnvConfig {}

    /// Minimal [`Env`] carrier: the wrappers under test are driven directly, so
    /// `step`/`reset` are never reached.
    pub struct SpyEnv<T> {
        action_space: BoxSpace<f32>,
        observation_space: BoxSpace<f32>,
        marker: PhantomData<fn() -> T>,
    }

    impl<T> Env for SpyEnv<T>
    where
        T: TensorLike<f32>,
    {
        type DType = f32;
        type TensorLike = T;
        type ActionDType = f32;
        type ActionTensorLike = T;
        type Config = SpyEnvConfig;
        type ActionSpace = BoxSpace<f32>;
        type ObservationSpace = BoxSpace<f32>;
        type RewardType = f32;
        type InfoType = ();

        fn action_space(&self) -> &Self::ActionSpace {
            &self.action_space
        }

        fn observation_space(&self) -> &Self::ObservationSpace {
            &self.observation_space
        }

        fn new(_cfg: Self::Config) -> GymnasiumResult<Self> {
            Ok(Self {
                action_space: BoxSpace::new_identical_bounds(vec![4], -1.0, 1.0)?,
                observation_space: BoxSpace::new_identical_bounds(vec![4], -10.0, 10.0)?,
                marker: PhantomData,
            })
        }

        fn step(&mut self, _action: Self::ActionTensorLike) -> GymnasiumResult<StepReturn<Self>> {
            unimplemented!("not exercised by the copy-spy tests")
        }

        fn reset(&mut self) -> GymnasiumResult<ResetReturn<Self>> {
            unimplemented!("not exercised by the copy-spy tests")
        }
    }
}

/// The three headline hot paths must complete with ZERO owned round-trips when
/// the backend offers borrowed host views.
#[test]
fn borrowed_host_views_eliminate_owned_copies_in_hot_paths() {
    use copy_spy::{copies, replace_calls, reset_counters, to_vec_calls, CopySpyTensor, SpyEnv};
    use gymnasium_core::{
        env::Env, space::BoxSpace, wrappers::normalize::NormalizeObservation, ActionClipping,
        Space, Wrapper,
    };

    type Spy = CopySpyTensor<{ copy_spy::BORROWED }>;

    let env = SpyEnv::<Spy>::new(copy_spy::SpyEnvConfig).expect("env construction");

    // (1) `ActionClipping::wrap_action` — in-place clamp.
    reset_counters();
    let mut action = Spy::new(vec![4], vec![-2.0, -0.5, 0.5, 2.0]);
    ActionClipping::new(-1.0_f32, 1.0)
        .wrap_action(&env, &mut action)
        .expect("clipping must succeed over a borrowed view");
    assert_eq!(action.values(), [-1.0, -0.5, 0.5, 1.0]);
    assert_eq!(
        copies(),
        0,
        "ActionClipping must not copy: {} to_vec + {} replace_from_vec",
        to_vec_calls(),
        replace_calls()
    );

    // (2) `NormalizeObservation::wrap_observation` — read + normalized write-back.
    reset_counters();
    let mut wrapper = NormalizeObservation::<SpyEnv<Spy>>::new();
    let mut observation = Spy::new(vec![4], vec![1.0, 2.0, 3.0, 4.0]);
    wrapper
        .wrap_observation(&env, &mut observation)
        .expect("normalization must succeed over a borrowed view");
    assert_eq!(wrapper.count(), 1, "statistics must still be committed");
    assert_eq!(observation.values(), [0.0, 0.0, 0.0, 0.0]);
    assert_eq!(
        copies(),
        0,
        "NormalizeObservation must not copy: {} to_vec + {} replace_from_vec",
        to_vec_calls(),
        replace_calls()
    );

    // (3) `BoxSpace::contains` — read-only bounds check.
    reset_counters();
    let space = BoxSpace::new_identical_bounds(vec![4], -1.0_f32, 1.0).expect("valid space");
    let inside = Spy::new(vec![4], vec![-1.0, -0.5, 0.5, 1.0]);
    let outside = Spy::new(vec![4], vec![-1.0, -0.5, 0.5, 7.0]);
    assert!(Space::contains(&space, &inside));
    assert!(!Space::contains(&space, &outside));
    assert_eq!(
        copies(),
        0,
        "BoxSpace::contains must not copy: {} to_vec + {} replace_from_vec",
        to_vec_calls(),
        replace_calls()
    );
}

/// The identical paths must still produce identical results against a backend
/// with no borrowed capability — through the owned fallback, copies and all.
///
/// Each path is counted SEPARATELY: one aggregate `copies() > 0` would be
/// satisfied by a single copying path while another had silently stopped
/// falling back.
#[test]
fn absent_host_views_still_drive_hot_paths_through_owned_copies() {
    use copy_spy::{copies, reset_counters, CopySpyTensor, SpyEnv};
    use gymnasium_core::{
        env::Env, space::BoxSpace, wrappers::normalize::NormalizeObservation, ActionClipping,
        Space, Wrapper,
    };

    type Spy = CopySpyTensor<{ copy_spy::ABSENT }>;

    let env = SpyEnv::<Spy>::new(copy_spy::SpyEnvConfig).expect("env construction");

    // (1) `ActionClipping::wrap_action`.
    reset_counters();
    let mut action = Spy::new(vec![4], vec![-2.0, -0.5, 0.5, 2.0]);
    ActionClipping::new(-1.0_f32, 1.0)
        .wrap_action(&env, &mut action)
        .expect("clipping must succeed through the owned fallback");
    assert_eq!(action.values(), [-1.0, -0.5, 0.5, 1.0]);
    assert!(
        copies() > 0,
        "ActionClipping must have fallen back to the owned round-trip"
    );

    // (2) `NormalizeObservation::wrap_observation`.
    reset_counters();
    let mut wrapper = NormalizeObservation::<SpyEnv<Spy>>::new();
    let mut observation = Spy::new(vec![4], vec![1.0, 2.0, 3.0, 4.0]);
    wrapper
        .wrap_observation(&env, &mut observation)
        .expect("normalization must succeed through the owned fallback");
    assert_eq!(wrapper.count(), 1);
    assert_eq!(observation.values(), [0.0, 0.0, 0.0, 0.0]);
    assert!(
        copies() > 0,
        "NormalizeObservation must have fallen back to the owned round-trip"
    );

    // (3) `BoxSpace::contains`.
    reset_counters();
    let space = BoxSpace::new_identical_bounds(vec![4], -1.0_f32, 1.0).expect("valid space");
    let inside = Spy::new(vec![4], vec![-1.0, -0.5, 0.5, 1.0]);
    let outside = Spy::new(vec![4], vec![-1.0, -0.5, 0.5, 7.0]);
    assert!(Space::contains(&space, &inside));
    assert!(!Space::contains(&space, &outside));
    assert!(
        copies() > 0,
        "BoxSpace::contains must have fallen back to the owned round-trip"
    );
}

/// The error half at the adoption sites: a provider that DETECTED an
/// aliasing/borrow conflict must surface as a propagated error, never as a silent
/// retry through the owned copy path.
#[test]
fn detected_conflicts_propagate_from_hot_paths_without_falling_back_to_copies() {
    use copy_spy::{copies, replace_calls, reset_counters, to_vec_calls, CopySpyTensor, SpyEnv};
    use gymnasium_core::{
        env::Env, space::BoxSpace, wrappers::normalize::NormalizeObservation, ActionClipping,
        GymnasiumError, Space, SpaceCheck, SpaceCheckIssue, Wrapper,
    };

    type Spy = CopySpyTensor<{ copy_spy::ERRORING }>;

    let env = SpyEnv::<Spy>::new(copy_spy::SpyEnvConfig).expect("env construction");

    // (1) `ActionClipping::wrap_action` propagates and leaves the action alone.
    reset_counters();
    let mut action = Spy::new(vec![4], vec![-2.0, -0.5, 0.5, 2.0]);
    let error = ActionClipping::new(-1.0_f32, 1.0)
        .wrap_action(&env, &mut action)
        .expect_err("a detected conflict must propagate out of wrap_action");
    assert!(matches!(error, GymnasiumError::ValueError(_)));
    assert!(error.to_string().contains(copy_spy::CONFLICT));
    assert_eq!(
        action.values(),
        [-2.0, -0.5, 0.5, 2.0],
        "a refused write must leave the action untouched"
    );
    assert_eq!(
        copies(),
        0,
        "ActionClipping must not retry a detected conflict as a copy: {} to_vec + {} \
         replace_from_vec",
        to_vec_calls(),
        replace_calls()
    );

    // (2) `NormalizeObservation::wrap_observation` propagates without advancing state.
    reset_counters();
    let mut wrapper = NormalizeObservation::<SpyEnv<Spy>>::new();
    let mut observation = Spy::new(vec![4], vec![1.0, 2.0, 3.0, 4.0]);
    let error = wrapper
        .wrap_observation(&env, &mut observation)
        .expect_err("a detected conflict must propagate out of wrap_observation");
    assert!(matches!(error, GymnasiumError::ValueError(_)));
    assert!(error.to_string().contains(copy_spy::CONFLICT));
    assert_eq!(
        observation.values(),
        [1.0, 2.0, 3.0, 4.0],
        "a refused write must leave the observation untouched"
    );
    assert_eq!(
        wrapper.count(),
        0,
        "a backend error must not advance the running statistics"
    );
    assert_eq!(
        copies(),
        0,
        "NormalizeObservation must not retry a detected conflict as a copy: {} to_vec + {} \
         replace_from_vec",
        to_vec_calls(),
        replace_calls()
    );

    // (3) `Space::check` cannot return a `Result`, so it reports the conflict as
    // the same `TensorReadError` diagnostic an owned export failure produces —
    // and still does not retry the read as a copy.
    reset_counters();
    let space = BoxSpace::new_identical_bounds(vec![4], -1.0_f32, 1.0).expect("valid space");
    let value = Spy::new(vec![4], vec![-1.0, -0.5, 0.5, 1.0]);
    let check = Space::check(&space, &value);
    assert!(
        matches!(
            check,
            SpaceCheck::Invalid(SpaceCheckIssue::TensorReadError { ref reason })
                if reason.contains(copy_spy::CONFLICT)
        ),
        "unexpected check outcome: {check:?}"
    );
    assert!(!Space::contains(&space, &value));
    assert_eq!(
        copies(),
        0,
        "BoxSpace::check must not retry a detected conflict as a copy: {} to_vec + {} \
         replace_from_vec",
        to_vec_calls(),
        replace_calls()
    );
}
