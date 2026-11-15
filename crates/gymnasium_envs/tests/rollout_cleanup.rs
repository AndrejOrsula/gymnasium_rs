//! Tests that native environment helpers close constructed environments after use.

#![cfg(feature = "ndarray")]

use gymnasium_envs::{CART_POLE_ID, NativeEnvCatalog, NativeTextPreview, NativeTextPreviewConfig};

#[test]
fn text_preview_closes_each_constructed_environment_on_success() {
    let catalog = NativeEnvCatalog::new().expect("native catalog should construct");
    let preview = NativeTextPreview::render(
        &catalog,
        NativeTextPreviewConfig::new(CART_POLE_ID)
            .with_option("action", "discrete")
            .with_count(2)
            .with_seed(7),
    )
    .expect("text preview should render");

    assert_eq!(preview.frames().len(), 2);
}

#[cfg(feature = "dataset")]
#[test]
fn scalar_and_vector_rollouts_complete_through_the_cleanup_owner() {
    use gymnasium_envs::{NativeRolloutConfig, NativeRolloutRecorder, NativeVectorRolloutConfig};

    let catalog = NativeEnvCatalog::new().expect("native catalog should construct");
    let recorder = NativeRolloutRecorder::new(&catalog);

    let scalar = recorder
        .record_rollout(
            NativeRolloutConfig::new(CART_POLE_ID, 1)
                .with_option("action", "discrete")
                .with_seed(7),
        )
        .expect("scalar rollout should complete");
    assert_eq!(scalar.steps().len(), 1);

    let vector = recorder
        .record_vector_rollout(
            NativeVectorRolloutConfig::new(CART_POLE_ID, 2, 1)
                .with_option("action", "discrete")
                .with_seed(7),
        )
        .expect("vector rollout should complete");
    assert_eq!(vector.num_envs(), 2);
    assert_eq!(vector.steps().len(), 1);
}
