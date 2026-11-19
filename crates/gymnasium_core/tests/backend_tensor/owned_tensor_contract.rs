//! Owned TensorLike / device-buffer contract of the native backends (ndarray, Burn, CubeCL-wgpu) plus cross-backend `from_tensor` conversion: fallible construction, metadata truthfulness, contiguity repair, and batch/split round-trips.

use std::borrow::Cow;
use std::cell::Cell;

#[cfg(feature = "cubecl-wgpu")]
use cubecl_runtime::runtime::Runtime;
use gymnasium_core::space::BoxSpace;
#[cfg(any(feature = "burn", feature = "ndarray"))]
use gymnasium_core::{BackendKind, DeviceKind};
use gymnasium_core::{BatchSpace, GymnasiumResult, Space, TensorLike, env as core_env};

#[derive(Clone, Copy, Debug)]
enum HugeTensorAccess {
    Borrowed,
    Owned,
    Refuse,
}

#[derive(Debug)]
struct HugeShapeTensor {
    shape: Vec<usize>,
    access: HugeTensorAccess,
    reads: Cell<usize>,
    values: Vec<f32>,
}

impl HugeShapeTensor {
    fn new(shape: Vec<usize>, access: HugeTensorAccess) -> Self {
        Self {
            shape,
            access,
            reads: Cell::new(0),
            values: Vec::new(),
        }
    }

    fn reads(&self) -> usize {
        self.reads.get()
    }
}

impl TensorLike<f32> for HugeShapeTensor {
    fn shape(&self) -> Cow<'_, [usize]> {
        Cow::Borrowed(&self.shape)
    }

    fn from_shape_vec(shape: &[usize], data: Vec<f32>) -> GymnasiumResult<Self> {
        let mut tensor = Self::new(shape.to_vec(), HugeTensorAccess::Owned);
        tensor.values = data;
        Ok(tensor)
    }

    fn is_contiguous(&self) -> bool {
        true
    }

    fn ensure_contiguous(&mut self) -> GymnasiumResult<()> {
        Ok(())
    }

    fn to_vec(&self) -> GymnasiumResult<Vec<f32>> {
        self.reads.set(self.reads.get() + 1);
        Ok(self.values.clone())
    }

    fn with_host_read<R>(&self, f: impl FnOnce(&[f32]) -> R) -> GymnasiumResult<Option<R>> {
        self.reads.set(self.reads.get() + 1);
        match self.access {
            HugeTensorAccess::Borrowed => Ok(Some(f(&self.values))),
            HugeTensorAccess::Owned => Ok(None),
            HugeTensorAccess::Refuse => Err(gymnasium_core::GymnasiumError::ValueError(
                "injected empty tensor read refusal".into(),
            )),
        }
    }
}

const HUGE_DIMENSION: usize = usize::MAX / 2 + 1;

#[test]
fn empty_split_rejects_excess_storage_on_borrowed_and_owned_paths() {
    for access in [HugeTensorAccess::Borrowed, HugeTensorAccess::Owned] {
        for workers in [0, 2] {
            let mut source = HugeShapeTensor::new(vec![workers, 0, 3], access);
            source.values.push(7.0);
            let error =
                core_env::split_batched_tensor::<f32, HugeShapeTensor>(&source, workers, &[0, 3])
                    .expect_err("empty split must validate backing values");
            assert!(
                error
                    .to_string()
                    .contains("wrong element count: expected 0, got 1"),
                "{error}"
            );
            if workers != 0 {
                let space = BoxSpace::new_identical_bounds(vec![0, 3], -1.0_f32, 1.0)
                    .expect("valid empty test space");
                let batch = BatchSpace::new::<f32, HugeShapeTensor>(space, workers)
                    .expect("valid test batch space");
                assert!(batch.check(&source).is_invalid());
            }
        }
    }
}

#[test]
fn empty_split_propagates_backend_read_errors() {
    let source = HugeShapeTensor::new(vec![2, 0, 3], HugeTensorAccess::Refuse);
    let error = core_env::split_batched_tensor::<f32, HugeShapeTensor>(&source, 2, &[0, 3])
        .expect_err("empty split must not bypass backend errors");
    assert!(
        error
            .to_string()
            .contains("injected empty tensor read refusal"),
        "{error}"
    );
    assert_eq!(
        source.reads(),
        1,
        "a refused borrowed view must not trigger an owned export"
    );
}

#[test]
fn empty_split_keeps_zero_and_positive_worker_batches_valid() {
    for access in [HugeTensorAccess::Borrowed, HugeTensorAccess::Owned] {
        for workers in [0, 1, 3] {
            let source = HugeShapeTensor::new(vec![workers, 0, 2], access);
            let split =
                core_env::split_batched_tensor::<f32, HugeShapeTensor>(&source, workers, &[0, 2])
                    .unwrap();
            assert_eq!(split.len(), workers);
            for tensor in split {
                assert_eq!(tensor.shape().as_ref(), &[0, 2]);
                assert_eq!(tensor.to_vec().unwrap(), [] as [f32; 0]);
            }
            assert_eq!(
                source.reads(),
                if matches!(access, HugeTensorAccess::Borrowed) {
                    1
                } else {
                    2
                }
            );
        }
    }
}

#[test]
fn batch_tensors_rejects_overflowing_total_for_borrowed_and_owned_sources() {
    for access in [HugeTensorAccess::Borrowed, HugeTensorAccess::Owned] {
        let first = HugeShapeTensor::new(vec![HUGE_DIMENSION], access);
        let second = HugeShapeTensor::new(vec![HUGE_DIMENSION], access);

        let error = core_env::batch_tensors::<f32, HugeShapeTensor>([&first, &second])
            .expect_err("a huge batch total must return a typed error");
        assert!(matches!(
            error,
            gymnasium_core::GymnasiumError::SpaceError(_)
        ));
        assert_eq!(first.reads(), 0, "overflow must be rejected before reads");
        assert_eq!(second.reads(), 0, "overflow must be rejected before reads");
    }
}

#[test]
fn split_batched_tensor_rejects_overflowing_total_for_borrowed_and_owned_sources() {
    for access in [HugeTensorAccess::Borrowed, HugeTensorAccess::Owned] {
        let tensor = HugeShapeTensor::new(vec![2, HUGE_DIMENSION], access);

        let error =
            core_env::split_batched_tensor::<f32, HugeShapeTensor>(&tensor, 2, &[HUGE_DIMENSION])
                .expect_err("a huge split total must return a typed error");
        assert!(matches!(
            error,
            gymnasium_core::GymnasiumError::SpaceError(_)
        ));
        assert_eq!(tensor.reads(), 0, "overflow must be rejected before reads");
    }
}

#[test]
fn split_batched_tensor_reserves_outer_outputs_before_zero_and_nonzero_chunks() {
    for access in [HugeTensorAccess::Borrowed, HugeTensorAccess::Owned] {
        let zero = HugeShapeTensor::new(vec![usize::MAX, 0], access);
        let zero_error =
            core_env::split_batched_tensor::<f32, HugeShapeTensor>(&zero, usize::MAX, &[0])
                .expect_err("an impossible zero-element output width must return a typed error");
        assert!(matches!(
            zero_error,
            gymnasium_core::GymnasiumError::ValueError(_)
        ));
        assert_eq!(
            zero.reads(),
            0,
            "zero-element output reservation must precede reads"
        );

        let nonzero = HugeShapeTensor::new(vec![usize::MAX, 1], access);
        let nonzero_error =
            core_env::split_batched_tensor::<f32, HugeShapeTensor>(&nonzero, usize::MAX, &[1])
                .expect_err("an impossible nonzero output width must return a typed error");
        assert!(matches!(
            nonzero_error,
            gymnasium_core::GymnasiumError::ValueError(_)
        ));
        assert_eq!(
            nonzero.reads(),
            0,
            "nonzero output reservation must precede reads"
        );
    }
}

#[test]
fn batch_tensors_returns_error_when_capacity_cannot_be_reserved() {
    for access in [HugeTensorAccess::Borrowed, HugeTensorAccess::Owned] {
        let tensor = HugeShapeTensor::new(vec![usize::MAX], access);

        let error = core_env::batch_tensors::<f32, HugeShapeTensor>([&tensor])
            .expect_err("an impossible batch capacity must return a typed error");
        assert!(matches!(
            error,
            gymnasium_core::GymnasiumError::ValueError(_)
        ));
        assert_eq!(
            tensor.reads(),
            0,
            "capacity failure must be rejected before reads"
        );
    }
}

#[cfg(any(feature = "burn", feature = "ndarray"))]
#[test]
fn identical_box_check_rejects_wrong_value_count() {
    use gymnasium_core::space::SpaceCheckIssue;

    let space = BoxSpace::<f32>::new_identical_bounds(vec![1], 0.0, 1.0).unwrap();
    let tensor = HugeShapeTensor::new(vec![1], HugeTensorAccess::Owned);

    assert_eq!(
        space.check(&tensor).issue(),
        Some(&SpaceCheckIssue::WrongElementCount {
            expected: 1,
            actual: 0,
        })
    );
}

#[cfg(feature = "ndarray")]
use crate::{ArrayF32, ArrayI32};

#[cfg(feature = "ndarray")]
#[test]
fn ndarray_from_vec_and_shape_errors_are_fallible() {
    let tensor = <ArrayF32 as TensorLike<f32>>::from_vec(vec![1.0, 2.0, 3.0])
        .expect("valid one-dimensional tensor values should construct");
    assert_eq!(tensor.shape(), &[3]);
    assert_eq!(
        tensor
            .to_vec()
            .expect("constructed tensor values should be readable"),
        vec![1.0, 2.0, 3.0]
    );

    let bad_shape = <ArrayF32 as TensorLike<f32>>::from_shape_vec(&[2, 2], vec![1.0, 2.0, 3.0]);
    assert!(bad_shape.is_err());
}

/// Yields its items while reporting an upper bound no allocator can satisfy.
#[cfg(feature = "ndarray")]
struct LooseUpperBound<I>(I);

#[cfg(feature = "ndarray")]
impl<I: Iterator> Iterator for LooseUpperBound<I> {
    type Item = I::Item;

    fn next(&mut self) -> Option<Self::Item> {
        self.0.next()
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (0, Some(usize::MAX))
    }
}

#[cfg(feature = "ndarray")]
#[test]
fn batch_tensors_ignores_an_unreservable_upper_size_hint() {
    let first = <ArrayF32 as TensorLike<f32>>::from_shape_vec(&[1], vec![0.5]).unwrap();
    let second = <ArrayF32 as TensorLike<f32>>::from_shape_vec(&[1], vec![1.5]).unwrap();

    let batch =
        core_env::batch_tensors::<f32, ArrayF32>(LooseUpperBound([&first, &second].into_iter()))
            .expect("two one-element tensors fit whatever the iterator's upper bound claims");

    assert_eq!(batch.shape(), &[2, 1]);
    assert_eq!(batch.to_vec().unwrap(), vec![0.5, 1.5]);
}

#[cfg(feature = "ndarray")]
#[test]
fn ndarray_metadata_scalar_space_and_batch_roundtrip() {
    use std::any;

    let scalar = <ArrayF32 as TensorLike<f32>>::from_shape_vec(&[], vec![1.5]).unwrap();
    assert_eq!(scalar.shape(), &[] as &[usize]);
    assert_eq!(scalar.to_vec().unwrap(), vec![1.5]);

    let metadata = scalar.metadata();
    assert_eq!(metadata.backend, BackendKind::Ndarray);
    assert_eq!(metadata.device, DeviceKind::Cpu);
    assert_eq!(metadata.dtype, any::type_name::<f32>());
    assert_eq!(metadata.shape, Vec::<usize>::new());
    assert!(metadata.is_contiguous);

    let space: BoxSpace<f32> = BoxSpace::new_identical_bounds(vec![2], -2.0, 2.0).unwrap();
    let first = <ArrayF32 as TensorLike<f32>>::from_shape_vec(&[2], vec![-0.5, 0.25]).unwrap();
    let second = <ArrayF32 as TensorLike<f32>>::from_shape_vec(&[2], vec![0.75, 1.25]).unwrap();
    assert!(space.contains(&first));
    assert!(space.contains(&second));

    let batch = core_env::batch_tensors::<f32, ArrayF32>([&first, &second]).unwrap();
    assert_eq!(batch.shape(), &[2, 2]);
    assert_eq!(batch.to_vec().unwrap(), vec![-0.5, 0.25, 0.75, 1.25]);

    let split = core_env::split_batched_tensor::<f32, ArrayF32>(&batch, 2, &[2]).unwrap();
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
#[allow(
    deprecated,
    reason = "qualify the requested Burn NdArray provider line"
)]
fn ranked_burn_conversions_preserve_float_dtype_and_f64_precision() {
    use burn::tensor::{DType, Device, Tensor};
    use gymnasium_core::{BurnTensor, burn_tensor_from_shape_vec_on};
    type Ranked = Tensor<1>;
    let device = Device::new(burn_ndarray::NdArrayDevice::Cpu);
    let values = vec![1.0 + 2.0_f64.powi(-40), 1.0e100];
    let from_helper =
        burn_tensor_from_shape_vec_on::<f64, 1>(&[2], values.clone(), &device).unwrap();
    let from_trait = <Ranked as TensorLike<f64>>::from_shape_vec(&[2], values.clone()).unwrap();
    let host = BurnTensor::<f64>::from_shape_vec(&[2], values.clone()).unwrap();
    let from_host = host.clone().into_ranked_on::<1>(&device).unwrap();
    let from_default = host.into_ranked::<1>().unwrap();
    for tensor in [from_helper, from_trait, from_host, from_default] {
        assert_eq!(tensor.dtype(), DType::F64);
        assert_eq!(
            <Ranked as TensorLike<f64>>::to_vec(&tensor).unwrap(),
            values
        );
        assert_eq!(tensor.device(), device);
    }
}

#[cfg(feature = "burn")]
#[test]
#[allow(
    deprecated,
    reason = "qualify the requested Burn NdArray provider line"
)]
fn ranked_burn_replacement_preserves_dtype_and_rejects_mismatched_elements() {
    use burn::tensor::{DType, Device, Tensor, TensorData};

    type Ranked = Tensor<1>;
    let device = Device::new(burn_ndarray::NdArrayDevice::Cpu);
    let original = vec![1.0 + 2.0_f64.powi(-40), 1.0e100];
    let mut tensor = Ranked::from_data(
        TensorData::new(original.clone(), [2]),
        (&device, DType::F64),
    );
    let error = <Ranked as TensorLike<f32>>::replace_from_vec(&mut tensor, vec![3.0, 4.0])
        .expect_err("a mismatched replacement must not change dtype");
    assert!(matches!(
        error,
        gymnasium_core::GymnasiumError::TypeError(_)
    ));
    assert_eq!(tensor.dtype(), DType::F64);
    assert_eq!(
        <Ranked as TensorLike<f64>>::to_vec(&tensor).unwrap(),
        original
    );
    assert!(matches!(
        <Ranked as TensorLike<f64>>::replace_from_vec(&mut tensor, vec![0.0]),
        Err(gymnasium_core::GymnasiumError::ValueError(_))
    ));
    assert_eq!(tensor.dtype(), DType::F64);
    assert_eq!(
        <Ranked as TensorLike<f64>>::to_vec(&tensor).unwrap(),
        original
    );
    let replacement = vec![-1.0e100, 1.0 + 2.0_f64.powi(-45)];
    <Ranked as TensorLike<f64>>::replace_from_vec(&mut tensor, replacement.clone()).unwrap();
    assert_eq!(tensor.dtype(), DType::F64);
    assert_eq!(tensor.device(), device);
    assert_eq!(
        <Ranked as TensorLike<f64>>::to_vec(&tensor).unwrap(),
        replacement
    );
}

#[cfg(feature = "burn")]
#[test]
#[allow(
    deprecated,
    reason = "qualify the requested Burn NdArray provider line"
)]
fn ranked_burn_admission_rejects_rank_zero_and_nonfloat_requests() {
    use burn::tensor::{DType, Device, Tensor};
    use gymnasium_core::{BurnTensor, burn_tensor_from_shape_vec_on};
    let device = Device::new(burn_ndarray::NdArrayDevice::Cpu);
    assert!(burn_tensor_from_shape_vec_on::<f32, 0>(&[], vec![1.0], &device).is_err());
    let scalar = BurnTensor::<f32>::from_shape_vec(&[], vec![1.0]).unwrap();
    assert!(scalar.into_ranked_on::<0>(&device).is_err());
    assert!(matches!(
        burn_tensor_from_shape_vec_on::<i32, 1>(&[1], vec![1], &device),
        Err(gymnasium_core::GymnasiumError::TypeError(_))
    ));
    let integers = BurnTensor::<i32>::from_shape_vec(&[1], vec![1]).unwrap();
    assert!(matches!(
        integers.into_ranked_on::<1>(&device),
        Err(gymnasium_core::GymnasiumError::TypeError(_))
    ));
    let empty = burn_tensor_from_shape_vec_on::<f64, 2>(&[0, 3], Vec::new(), &device).unwrap();
    assert_eq!(empty.dtype(), DType::F64);
    assert_eq!(
        <Tensor<2> as TensorLike<f64>>::to_vec(&empty).unwrap(),
        [] as [f64; 0]
    );
}

#[cfg(feature = "burn")]
#[test]
#[allow(
    deprecated,
    reason = "qualify the requested Burn NdArray provider line"
)]
fn ranked_burn_checked_host_import_rejects_dtype_mismatch_without_narrowing() {
    use burn::tensor::{DType, Device, Tensor, TensorData};
    use gymnasium_core::{BurnTensor, GymnasiumError};
    type Ranked = Tensor<2>;
    let device = Device::new(burn_ndarray::NdArrayDevice::Cpu);
    let values = vec![1.0 + 2.0_f64.powi(-40), 1.0e100];
    let tensor = Ranked::from_data(
        TensorData::new(values.clone(), [1, 2]),
        (&device, DType::F64),
    );
    let host = BurnTensor::<f64>::try_from_ranked(tensor.clone()).unwrap();
    assert_eq!(host.shape().as_ref(), &[1, 2]);
    assert_eq!(host.to_vec().unwrap(), values);
    assert!(matches!(
        BurnTensor::<f32>::try_from_ranked(tensor.clone()),
        Err(GymnasiumError::TypeError(_))
    ));

    // The retained unchecked constructor must not silently repair the declared
    // type by narrowing values during a later ranked export.
    let legacy = BurnTensor::<f32>::from_ranked(tensor);
    assert!(matches!(legacy.to_vec(), Err(GymnasiumError::TypeError(_))));
    assert!(matches!(
        legacy.into_ranked_on::<2>(&device),
        Err(GymnasiumError::TypeError(_))
    ));

    let empty = Ranked::from_data(
        TensorData::new(Vec::<f64>::new(), [0, 2]),
        (&device, DType::F64),
    );
    let host = BurnTensor::<f64>::try_from_ranked(empty).unwrap();
    assert_eq!(host.shape().as_ref(), &[0, 2]);
    assert_eq!(host.to_vec().unwrap(), [] as [f64; 0]);
}

#[cfg(feature = "burn")]
#[test]
#[allow(
    deprecated,
    reason = "qualify the requested Burn NdArray provider line"
)]
fn burn_ndarray_float_tensors_expose_metadata_spaces_and_batches() {
    use burn::tensor::{Device, Tensor};
    use gymnasium_core::burn_tensor_from_shape_vec_on;

    type BurnTensor = gymnasium_core::BurnTensor<f32>;
    type RankedBurnTensor2 = Tensor<2>;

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

    let target_device = Device::new(burn_ndarray::NdArrayDevice::Cpu);
    let ranked: RankedBurnTensor2 = tensor.clone().into_ranked_on(&target_device).unwrap();
    let ranked_metadata = <RankedBurnTensor2 as TensorLike<f32>>::metadata(&ranked);
    assert_eq!(ranked_metadata.backend, BackendKind::Burn);
    match ranked_metadata.device {
        DeviceKind::Provider { backend, device } => {
            assert!(backend.contains("burn_tensor::device::Device"));
            assert_eq!(device, "Device<NdArray(Cpu)>");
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
    let device = Tensor::device(&ranked);
    let mut ranked = ranked;
    <RankedBurnTensor2 as TensorLike<f32>>::replace_from_vec(&mut ranked, vec![1.0, 2.0, 3.0, 4.0])
        .unwrap();
    assert_eq!(Tensor::device(&ranked), device);
    assert_eq!(
        <RankedBurnTensor2 as TensorLike<f32>>::to_vec(&ranked).unwrap(),
        vec![1.0, 2.0, 3.0, 4.0]
    );
    let dynamic_roundtrip = BurnTensor::from_ranked(ranked);
    assert_eq!(
        dynamic_roundtrip.to_vec().unwrap(),
        vec![1.0, 2.0, 3.0, 4.0]
    );

    let explicit: RankedBurnTensor2 =
        burn_tensor_from_shape_vec_on::<f32, 2>(&[2, 1], vec![5.0, 6.0], &target_device).unwrap();
    assert_eq!(
        <RankedBurnTensor2 as TensorLike<f32>>::to_vec(&explicit).unwrap(),
        vec![5.0, 6.0]
    );

    let wrong_rank = burn_tensor_from_shape_vec_on::<f32, 2>(&[2], vec![1.0, 2.0], &target_device);
    let error = match wrong_rank {
        Ok(_) => panic!("wrong-rank explicit Burn construction should fail"),
        Err(error) => error.to_string(),
    };
    assert!(error.contains("rank 2"));

    let wrong_len =
        burn_tensor_from_shape_vec_on::<f32, 2>(&[2, 2], vec![1.0, 2.0, 3.0], &target_device);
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

    let batch = core_env::batch_tensors::<f32, BurnTensor>([&first, &second]).unwrap();
    assert_eq!(
        <BurnTensor as TensorLike<f32>>::shape(&batch).as_ref(),
        &[2, 2]
    );
    assert_eq!(batch.to_vec().unwrap(), vec![-0.5, 0.25, 0.75, 1.25]);

    let split = core_env::split_batched_tensor::<f32, BurnTensor>(&batch, 2, &[2]).unwrap();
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

        let converted = <ArrayF32 as TensorLike<f32>>::from_tensor(view.clone().unbind()).unwrap();

        assert_eq!(converted.shape(), &[2, 2]);
        assert_eq!(converted.to_vec().unwrap(), vec![0.0, 2.0, 3.0, 5.0]);
    });
}

#[cfg(feature = "cubecl-wgpu")]
#[test]
fn cubecl_wgpu_buffer_metadata_and_expect_are_truthful() {
    use cubecl::prelude::*;
    use cubecl::wgpu::{AutoCompiler, WgpuDevice, WgpuDeviceKind, WgpuRuntime};
    use gymnasium_core::{BackendKind, CubeClWgpuBuffer, DeviceDType, DeviceKind, GymnasiumError};

    let device = WgpuDevice::default();
    let client = WgpuRuntime::<AutoCompiler>::client(&device);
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
        .expect(
            &[n],
            DeviceDType::U32,
            &WgpuDevice::new(WgpuDeviceKind::Cpu),
        )
        .expect_err("wrong device must fail expect()");
    assert!(matches!(device_error, GymnasiumError::ValueError(_)));
    assert!(device_error.to_string().contains("device"));
}
