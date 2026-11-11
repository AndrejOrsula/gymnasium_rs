//! Private public-row owner of the native catalog (see the seam map in [`super`]): which IDs are
//! public rows, the closed set of named options a row declares, and the one resolution from a
//! row and its option values to the implementation that builds it.
//!
//! The registry holds implementations; this table holds the rows users name. A row without
//! options is its own implementation. A row with options lists every legal combination and the
//! existing implementation it resolves to, so each combination keeps that implementation's fixed
//! descriptor. An implementation ID that is not itself a public row is a retired ID: a deprecated
//! alias of its combination that still resolves and constructs but is not listed.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use gymnasium_core::{GymnasiumError, GymnasiumResult, Registry};

use super::NativeEnvCatalog;

/// The row-option builder methods every native construction config shares: `with_options`,
/// `with_option` and `options`, over a `options: BTreeMap<String, String>` field. One copy, so
/// every config resolves options the same way, through [`NativeEnvCatalog::resolve`].
macro_rules! row_option_builders {
    () => {
        /// Row options selecting one combination, keyed by option name (`action`, `task`, `map`).
        ///
        /// Construction resolves the ID and these options once, through
        /// [`NativeEnvCatalog::resolve`](crate::catalog::NativeEnvCatalog::resolve): omitted
        /// options take the row's defaults, and an undeclared name, an illegal value or an
        /// unlisted combination is refused before any environment is built. What is built,
        /// recorded or reported names the resolved implementation's ID. This replaces the
        /// previous map.
        #[must_use]
        pub fn with_options(
            mut self,
            options: ::std::collections::BTreeMap<String, String>,
        ) -> Self {
            self.options = options;
            self
        }

        /// Adds or replaces one row option, as [`Self::with_options`] does for a whole map.
        #[must_use]
        pub fn with_option(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
            self.options.insert(name.into(), value.into());
            self
        }

        /// Row options carried by this config.
        #[must_use]
        pub const fn options(&self) -> &::std::collections::BTreeMap<String, String> {
            &self.options
        }
    };
}
pub(crate) use row_option_builders;

/// One named option a public catalog row declares: its closed set of values and its default.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NativeEnvOption {
    name: &'static str,
    values: &'static [&'static str],
    default: &'static str,
}

impl NativeEnvOption {
    const fn new(
        name: &'static str,
        values: &'static [&'static str],
        default: &'static str,
    ) -> Self {
        Self {
            name,
            values,
            default,
        }
    }

    /// Option name, such as `action`, `task` or `map`.
    #[must_use]
    pub const fn name(self) -> &'static str {
        self.name
    }

    /// Every legal value, in declaration order.
    #[must_use]
    pub const fn values(self) -> &'static [&'static str] {
        self.values
    }

    /// Value used when the option is omitted.
    #[must_use]
    pub const fn default(self) -> &'static str {
        self.default
    }

    fn value(self, value: &str) -> Option<&'static str> {
        self.values.iter().copied().find(|legal| *legal == value)
    }
}

/// A resolved catalog selection: the public row, its complete option combination (omitted
/// options filled with their defaults), and the implementation that combination builds.
///
/// Only the catalog creates one, so holding a variant means the combination is legal.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NativeEnvVariant {
    row_id: String,
    options: BTreeMap<String, String>,
    implementation_id: String,
}

impl NativeEnvVariant {
    /// Public row ID, as listed by [`NativeEnvCatalog::ids`].
    #[must_use]
    pub fn row_id(&self) -> &str {
        &self.row_id
    }

    /// Every declared option of the row with its resolved value; empty for a row without options.
    #[must_use]
    pub const fn options(&self) -> &BTreeMap<String, String> {
        &self.options
    }

    /// Registered implementation ID: the spec and descriptor ID of what this variant builds.
    #[must_use]
    pub fn implementation_id(&self) -> &str {
        &self.implementation_id
    }
}

/// One legal combination of a row's options, values in the row's option order.
struct Combination {
    values: &'static [&'static str],
    implementation: &'static str,
    /// Cargo feature without which the implementation is not compiled.
    feature: Option<&'static str>,
}

const fn combination(
    values: &'static [&'static str],
    implementation: &'static str,
    feature: Option<&'static str>,
) -> Combination {
    Combination {
        values,
        implementation,
        feature,
    }
}

/// A public row with options. The first combination is the default one and must equal the
/// options' defaults; `option_table_is_closed` in this module's tests checks that and that every
/// combination names declared values and a distinct implementation.
struct OptionRow {
    id: &'static str,
    options: &'static [NativeEnvOption],
    combinations: &'static [Combination],
}

const ACTION_CONTINUOUS_DISCRETE: NativeEnvOption =
    NativeEnvOption::new("action", &["continuous", "discrete"], "continuous");

const RAPIER: Option<&str> = Some("rapier");

const OPTION_ROWS: &[OptionRow] = &[
    OptionRow {
        id: crate::classic_control::CART_POLE_ID,
        options: &[
            ACTION_CONTINUOUS_DISCRETE,
            NativeEnvOption::new("task", &["balance", "swingup"], "balance"),
        ],
        combinations: &[
            combination(
                &["continuous", "balance"],
                crate::control_suite::CARTPOLE_BALANCE_ID,
                None,
            ),
            combination(
                &["continuous", "swingup"],
                crate::control_suite::CARTPOLE_SWINGUP_ID,
                None,
            ),
            combination(
                &["discrete", "balance"],
                crate::classic_control::CART_POLE_ID,
                None,
            ),
        ],
    },
    OptionRow {
        id: crate::classic_control::ACROBOT_ID,
        options: &[ACTION_CONTINUOUS_DISCRETE],
        combinations: &[
            combination(&["continuous"], "rs/control_suite/acrobot_swingup", RAPIER),
            combination(&["discrete"], crate::classic_control::ACROBOT_ID, None),
        ],
    },
    OptionRow {
        id: crate::classic_control::MOUNTAIN_CAR_ID,
        options: &[ACTION_CONTINUOUS_DISCRETE],
        combinations: &[
            combination(
                &["continuous"],
                crate::classic_control::MOUNTAIN_CAR_CONTINUOUS_ID,
                None,
            ),
            combination(&["discrete"], crate::classic_control::MOUNTAIN_CAR_ID, None),
        ],
    },
    OptionRow {
        id: "rs/physics/lander",
        options: &[ACTION_CONTINUOUS_DISCRETE],
        combinations: &[
            combination(&["continuous"], "rs/physics/lander_continuous", RAPIER),
            combination(&["discrete"], "rs/physics/lander", RAPIER),
        ],
    },
    OptionRow {
        id: "rs/maze/maze",
        options: &[NativeEnvOption::new(
            "task",
            &["beacon", "keys", "recall"],
            "beacon",
        )],
        combinations: &[
            combination(&["beacon"], crate::device_tasks::MAZE_BEACON_ID, None),
            combination(&["keys"], crate::device_tasks::MAZE_KEYS_ID, None),
            combination(&["recall"], crate::device_tasks::MAZE_RECALL_ID, None),
        ],
    },
    OptionRow {
        id: crate::toy_text::GRID_WORLD_ID,
        options: &[NativeEnvOption::new(
            "map",
            &["grid_world", "frozen_lake", "cliff_walking"],
            "grid_world",
        )],
        combinations: &[
            combination(&["grid_world"], crate::toy_text::GRID_WORLD_ID, None),
            combination(&["frozen_lake"], crate::toy_text::FROZEN_LAKE_ID, None),
            combination(&["cliff_walking"], crate::toy_text::CLIFF_WALKING_ID, None),
        ],
    },
];

impl OptionRow {
    const fn default_combination(&self) -> &Combination {
        &self.combinations[0]
    }

    fn variant(&self, combination: &Combination) -> NativeEnvVariant {
        NativeEnvVariant {
            row_id: self.id.to_owned(),
            options: self
                .options
                .iter()
                .zip(combination.values)
                .map(|(option, value)| (option.name.to_owned(), (*value).to_owned()))
                .collect(),
            implementation_id: combination.implementation.to_owned(),
        }
    }

    /// Resolve requested option values over `base` (the row's defaults or a retired ID's
    /// combination), refusing an undeclared name, an illegal value or an unlisted combination.
    fn resolve(
        &self,
        base: &[&'static str],
        requested: &BTreeMap<String, String>,
    ) -> GymnasiumResult<&Combination> {
        let mut values = base.to_vec();
        for (name, value) in requested {
            let Some(index) = self.options.iter().position(|option| option.name == name) else {
                return Err(GymnasiumError::ValueError(format!(
                    "Environment '{}' declares no option '{name}'; it declares: {}",
                    self.id,
                    self.option_names()
                )));
            };
            let option = self.options[index];
            values[index] = option.value(value).ok_or_else(|| {
                GymnasiumError::ValueError(format!(
                    "Option '{name}' of environment '{}' must be one of: {}; got '{value}'",
                    self.id,
                    option.values.join(", ")
                ))
            })?;
        }
        self.combinations
            .iter()
            .find(|combination| combination.values == values.as_slice())
            .ok_or_else(|| {
                GymnasiumError::ValueError(format!(
                    "Environment '{}' has no variant {}; legal combinations: {}",
                    self.id,
                    self.describe(&values),
                    self.combinations
                        .iter()
                        .map(|combination| self.describe(combination.values))
                        .collect::<Vec<_>>()
                        .join("; ")
                ))
            })
    }

    fn option_names(&self) -> String {
        self.options
            .iter()
            .map(|option| option.name)
            .collect::<Vec<_>>()
            .join(", ")
    }

    /// `name=value` pairs in option order, comma-separated.
    fn describe(&self, values: &[&str]) -> String {
        let mut text = String::new();
        for (index, (option, value)) in self.options.iter().zip(values).enumerate() {
            if index > 0 {
                text.push(',');
            }
            write!(text, "{}={value}", option.name).expect("writing to a String cannot fail");
        }
        text
    }
}

fn option_row(id: &str) -> Option<&'static OptionRow> {
    OPTION_ROWS.iter().find(|row| row.id == id)
}

/// The option row and combination that build `implementation`, when one does.
fn combination_for_implementation(
    implementation: &str,
) -> Option<(&'static OptionRow, &'static Combination)> {
    OPTION_ROWS.iter().find_map(|row| {
        row.combinations
            .iter()
            .find(|combination| combination.implementation == implementation)
            .map(|combination| (row, combination))
    })
}

/// The public row a registered implementation belongs to, if that row is listed in this build.
///
/// A row with options is listed only when its default implementation is registered, so a row's
/// default resolves the same way under every feature set: without the feature, the row is
/// unlisted and its default is refused naming the feature, rather than silently changing.
fn public_row_of<'id>(registry: &Registry, implementation: &'id str) -> Option<&'id str> {
    match combination_for_implementation(implementation) {
        Some((row, _)) => registry
            .contains(row.default_combination().implementation)
            .then_some(row.id),
        None => Some(implementation),
    }
}

impl NativeEnvCatalog {
    /// Public row IDs this catalog can construct on the host, in registration order.
    ///
    /// Each row is listed once, under its public ID, and only when its default combination is
    /// compiled. Retired IDs (deprecated aliases of a combination) are not listed, and
    /// resident-only rows are excluded on purpose: every existing consumer of this list treats an
    /// ID as constructible, and quietly widening it would turn a discovery change into a runtime
    /// failure at each of those call sites. Read [`Self::resident_only_ids`] or
    /// [`Self::all_ids`] to see them.
    #[must_use]
    pub fn ids(&self) -> Vec<&str> {
        let mut ids: Vec<&str> = Vec::new();
        for implementation in self.registry.ids() {
            if let Some(row) = public_row_of(&self.registry, implementation)
                && !ids.contains(&row)
            {
                ids.push(row);
            }
        }
        ids
    }

    /// The options a row declares, in declaration order; empty for a row without options,
    /// resident-only rows included.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if `id_or_alias` is neither a row, a retired ID,
    /// a resident-only ID, nor a registered alias.
    pub fn options(&self, id_or_alias: &str) -> GymnasiumResult<&'static [NativeEnvOption]> {
        if self.resident_only_ids().contains(&id_or_alias) {
            return Ok(&[]);
        }
        Ok(match self.row_for(id_or_alias)? {
            RowRef::Options { row, .. } => row.options,
            RowRef::Plain(_) => &[],
        })
    }

    /// Resolve a row (or alias, or retired ID) and requested option values to one variant.
    ///
    /// Omitted options take the row's defaults; a retired ID starts from its own combination,
    /// so a requested option overrides only that option. Resolution happens here once; every
    /// construction door and descriptor lookup goes through it.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if the ID is unknown, if an option name is not
    /// declared by the row (any name, for a row without options), if a value is not one of the
    /// option's values, if the combination is not one the row lists, or if the combination's
    /// implementation needs a Cargo feature this build lacks. Each message names the legal
    /// names, values or combinations.
    pub fn resolve(
        &self,
        id_or_alias: &str,
        options: &BTreeMap<String, String>,
    ) -> GymnasiumResult<NativeEnvVariant> {
        match self.row_for(id_or_alias)? {
            RowRef::Plain(id) => {
                if let Some(name) = options.keys().next() {
                    return Err(GymnasiumError::ValueError(format!(
                        "Environment '{id}' declares no options; got option '{name}'"
                    )));
                }
                Ok(NativeEnvVariant {
                    row_id: id.to_owned(),
                    options: BTreeMap::new(),
                    implementation_id: id.to_owned(),
                })
            }
            RowRef::Options { row, base } => {
                let combination = row.resolve(base, options)?;
                if !self.registry.contains(combination.implementation) {
                    let feature = combination.feature.map_or_else(
                        || "a Cargo feature this build lacks".to_owned(),
                        |feature| format!("the `{feature}` Cargo feature"),
                    );
                    return Err(GymnasiumError::ValueError(format!(
                        "Environment '{}' with {} resolves to '{}', which needs {feature}",
                        row.id,
                        row.describe(combination.values),
                        combination.implementation
                    )));
                }
                Ok(row.variant(combination))
            }
        }
    }

    /// Every legal combination of a row whose implementation this build registers, default
    /// first; one option-free variant for a row without options.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if `id_or_alias` is unknown.
    pub fn variants(&self, id_or_alias: &str) -> GymnasiumResult<Vec<NativeEnvVariant>> {
        match self.row_for(id_or_alias)? {
            RowRef::Plain(id) => self
                .resolve(id, &BTreeMap::new())
                .map(|variant| vec![variant]),
            RowRef::Options { row, .. } => Ok(row
                .combinations
                .iter()
                .filter(|combination| self.registry.contains(combination.implementation))
                .map(|combination| row.variant(combination))
                .collect()),
        }
    }

    /// Every combination of every row in [`Self::ids`], in that order, each row's default
    /// first: the walk that reaches every host implementation this build can construct
    /// through a public row.
    ///
    /// # Panics
    ///
    /// Never in practice: every listed row resolves to its own variants by construction.
    #[must_use]
    pub fn host_variants(&self) -> Vec<NativeEnvVariant> {
        self.ids()
            .into_iter()
            .flat_map(|id| {
                self.variants(id)
                    .expect("a listed row resolves to its own variants")
            })
            .collect()
    }

    /// Retired IDs this build registers, each with the combination it is a deprecated alias of.
    ///
    /// They resolve and construct exactly like that combination but are absent from
    /// [`Self::ids`]; they will be removed once their consumers migrate.
    #[must_use]
    pub fn deprecated_aliases(&self) -> Vec<(&'static str, NativeEnvVariant)> {
        OPTION_ROWS
            .iter()
            .flat_map(|row| {
                row.combinations
                    .iter()
                    .filter(|combination| {
                        combination.implementation != row.id
                            && self.registry.contains(combination.implementation)
                    })
                    .map(|combination| (combination.implementation, row.variant(combination)))
            })
            .collect()
    }

    /// The public row an ID, alias or retired ID names.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if `id_or_alias` is unknown.
    pub fn canonical_id(&self, id_or_alias: &str) -> GymnasiumResult<String> {
        Ok(match self.row_for(id_or_alias)? {
            RowRef::Plain(id) => id.to_owned(),
            RowRef::Options { row, .. } => row.id.to_owned(),
        })
    }

    /// Find the row an ID names. A row ID wins over a registered implementation of the same ID,
    /// so a merged row's ID always means its default combination; registered aliases mean what
    /// their target ID means.
    fn row_for<'catalog>(&'catalog self, id_or_alias: &str) -> GymnasiumResult<RowRef<'catalog>> {
        if let Some(row) = option_row(id_or_alias) {
            return Ok(RowRef::Options {
                row,
                base: row.default_combination().values,
            });
        }
        let id = self.registry.spec(id_or_alias)?.id();
        if let Some(row) = option_row(id) {
            return Ok(RowRef::Options {
                row,
                base: row.default_combination().values,
            });
        }
        Ok(match combination_for_implementation(id) {
            Some((row, combination)) => RowRef::Options {
                row,
                base: combination.values,
            },
            None => RowRef::Plain(id),
        })
    }
}

/// What an ID names: a row without options (its own registered implementation), or a row with
/// options together with the combination to resolve requested values over.
enum RowRef<'catalog> {
    Plain(&'catalog str),
    Options {
        row: &'static OptionRow,
        base: &'static [&'static str],
    },
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every row's table is closed: one value per option, each declared, the first combination
    /// is the defaults, no combination repeats, and no implementation is listed twice anywhere.
    #[test]
    fn option_table_is_closed() {
        let mut implementations = Vec::new();
        for row in OPTION_ROWS {
            assert!(!row.options.is_empty(), "{}", row.id);
            let defaults: Vec<&str> = row.options.iter().map(|option| option.default).collect();
            assert_eq!(
                row.default_combination().values,
                defaults.as_slice(),
                "{}",
                row.id
            );
            for option in row.options {
                assert!(option.values.contains(&option.default), "{}", row.id);
            }
            for (index, combination) in row.combinations.iter().enumerate() {
                assert_eq!(combination.values.len(), row.options.len(), "{}", row.id);
                for (option, value) in row.options.iter().zip(combination.values) {
                    assert!(option.values.contains(value), "{}: {value}", row.id);
                }
                assert!(
                    row.combinations[..index]
                        .iter()
                        .all(|earlier| earlier.values != combination.values),
                    "{}: repeated combination",
                    row.id
                );
                assert!(
                    !implementations.contains(&combination.implementation),
                    "{} is listed twice",
                    combination.implementation
                );
                implementations.push(combination.implementation);
            }
        }
    }
}
