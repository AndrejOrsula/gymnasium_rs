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
fn python_numpy_discrete_action_env_rejects_negative_start() {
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
        self.observation_space = Box()
        self.observation_space.shape = (2,)
        self.observation_space.low = np.array([-10.0, -10.0], dtype=np.float32)
        self.observation_space.high = np.array([10.0, 10.0], dtype=np.float32)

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
        self.observation_space = Box()
        self.observation_space.shape = (2,)
        self.observation_space.low = np.array([-10.0, -10.0], dtype=np.float32)
        self.observation_space.high = np.array([10.0, 10.0], dtype=np.float32)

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
            .as_any()
            .downcast_ref::<PyTensor<u8>>()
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
