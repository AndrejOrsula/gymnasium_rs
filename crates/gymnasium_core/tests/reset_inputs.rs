//! Reset request construction as a downstream curriculum/level caller uses it.

use std::collections::BTreeMap;

use gymnasium_core::{
    InfoValue, ParamField, ParamKind, ParamSchema, ResetOptions, SplitLevel, INITIAL_STATE_KEY,
    PARAMS_KEY, TAG_KEY,
};

fn params(value: f64) -> BTreeMap<String, InfoValue> {
    BTreeMap::from([("power".to_owned(), InfoValue::F64(value))])
}

#[test]
fn reset_builders_encode_the_existing_wire_vocabulary_without_dropping_provider_options() {
    let options = ResetOptions::new()
        .with_seed(19)
        .with_info(BTreeMap::from([(
            "provider".to_owned(),
            InfoValue::Bool(true),
        )]))
        .with_params(params(2.0))
        .with_initial_state([-0.5, 0.0])
        .with_tag("evaluation/level-2");
    assert_eq!(options.seed(), Some(19));
    assert_eq!(
        options.info(),
        &BTreeMap::from([
            ("provider".to_owned(), InfoValue::Bool(true)),
            (PARAMS_KEY.to_owned(), InfoValue::Map(params(2.0))),
            (
                INITIAL_STATE_KEY.to_owned(),
                InfoValue::List(vec![InfoValue::F64(-0.5), InfoValue::F64(0.0)])
            ),
            (
                TAG_KEY.to_owned(),
                InfoValue::String("evaluation/level-2".to_owned())
            ),
        ])
    );
    // The encoding does not broaden the provider's supported option vocabulary.
    assert!(options.native_scalar_reset().is_err());
    assert!(options.native_scalar_seed().is_err());
}

#[test]
fn reset_builder_replacement_and_empty_values_are_explicit() {
    let options = ResetOptions::new()
        .with_seed(19)
        .with_params(BTreeMap::from([(
            "previous".to_owned(),
            InfoValue::F64(1.0),
        )]))
        .with_params(params(2.0))
        .with_initial_state([1.0, 2.0])
        .with_initial_state([-0.0])
        .with_tag("previous")
        .with_tag("");
    let request = options.native_scalar_reset().unwrap();
    assert_eq!(request.params, Some(&params(2.0)));
    assert_eq!(
        request.initial_state.unwrap()[0].to_bits(),
        (-0.0_f64).to_bits()
    );
    assert_eq!(request.tag, Some(""));
    assert_eq!(request.seed, Some(19));
    let empty_map = options.clone().with_params(BTreeMap::new());
    assert_eq!(
        empty_map.native_scalar_reset().unwrap().params,
        Some(&BTreeMap::new())
    );
    assert!(!empty_map.is_empty());
    let cleared = options.with_info(BTreeMap::new());
    assert!(cleared.info().is_empty());
    assert_eq!(cleared.native_scalar_seed().unwrap(), Some(19));
}

#[test]
fn split_level_conversion_distinguishes_absent_and_explicit_empty_state() {
    assert!(SplitLevel::default().into_reset_options().is_empty());
    let params_only = SplitLevel {
        params: params(2.0),
        initial_state: None,
    }
    .into_reset_options();
    assert_eq!(params_only.info().len(), 1);
    assert_eq!(
        params_only.native_scalar_reset().unwrap().params,
        Some(&params(2.0))
    );
    let state_only = SplitLevel {
        params: BTreeMap::new(),
        initial_state: Some(vec![]),
    }
    .into_reset_options();
    assert_eq!(
        state_only.info().get(INITIAL_STATE_KEY),
        Some(&InfoValue::List(vec![]))
    );
    assert!(!state_only.is_empty());
    assert_eq!(state_only.seed(), None);
    assert!(!state_only.info().contains_key(TAG_KEY));
}

#[test]
fn named_level_conversion_preserves_schema_state_order_and_uses_existing_admission() {
    const FIELDS: &[ParamField] = &[
        ParamField::new("power", ParamKind::F64, 1.0, (0.0, 10.0)),
        ParamField::new("init_z", ParamKind::F64, 0.0, (-10.0, 10.0)),
        ParamField::new("init_a", ParamKind::F64, 0.0, (-10.0, 10.0)),
    ];
    let schema = ParamSchema::new(FIELDS);
    let map = BTreeMap::from([
        ("power".to_owned(), InfoValue::F64(2.0)),
        ("init_a".to_owned(), InfoValue::F64(3.0)),
        ("init_z".to_owned(), InfoValue::F64(-4.0)),
    ]);
    let options = schema
        .split_level_map(&map)
        .unwrap()
        .into_reset_options()
        .with_tag("fixed")
        .with_seed(7);
    let request = options.native_scalar_reset().unwrap();
    assert_eq!(request.params, Some(&params(2.0)));
    assert_eq!(request.initial_state, Some(vec![-4.0, 3.0]));
    assert_eq!(request.seed, Some(7));
    assert_eq!(request.tag, Some("fixed"));
    let mut incomplete = map;
    incomplete.remove("init_a");
    assert!(schema.split_level_map(&incomplete).is_err());
    // Builders are encoders. Invalid values stay visible to the eventual owner.
    let malformed = ResetOptions::new().with_params(BTreeMap::from([(
        "power".to_owned(),
        InfoValue::String("invalid".to_owned()),
    )]));
    assert!(matches!(
        malformed.native_scalar_reset().unwrap().params.unwrap()["power"],
        InfoValue::String(_)
    ));
}
