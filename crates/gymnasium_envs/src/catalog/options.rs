//! Private public-row owner of the native catalog (see the seam map in [`super`]): which IDs are
//! public rows, the closed set of named options a row declares, and the one resolution from a
//! row and its option values to the implementation that builds it.
//!
//! The registry holds implementations; this table holds the rows users name. A row without
//! options is its own implementation. A row with options lists every legal combination and the
//! existing implementation it resolves to, so each combination keeps that implementation's fixed
//! descriptor. Registrations are keyed by public identity, never an implementation ID.

use std::any::TypeId;
use std::collections::BTreeMap;

use gymnasium_core::{EnvIdentity, GymnasiumError, GymnasiumResult, OptionsRole};

use super::NativeEnvCatalog;
use crate::classic_control::{ACROBOT_ID, CART_POLE_ID, MOUNTAIN_CAR_ID};
use crate::device_tasks::{HIDDEN_LANDER_ID, MAZE_ID};
use crate::toy_text::GRID_WORLD_ID;
use crate::{
    AcrobotEnv, CartPoleEnv, CartpoleBalanceEnv, CartpoleSwingupEnv, CliffWalkingEnv,
    FrozenLakeEnv, GridWorldEnv, HiddenLanderEnv, MazeBeaconEnv, MazeKeysEnv, MazeRecallEnv,
    MountainCarContinuousEnv, MountainCarEnv,
};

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
        /// recorded or reported carries the public row ID and resolved options. This replaces the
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
    identity: EnvIdentity,
}

impl NativeEnvVariant {
    /// Public row ID.
    #[must_use]
    pub fn row_id(&self) -> &str {
        self.identity.id()
    }

    /// Every declared option, with defaults filled in.
    #[must_use]
    pub const fn options(&self) -> &BTreeMap<String, String> {
        self.identity.options()
    }

    /// Public identity shared by specs, descriptors and recordings.
    #[must_use]
    pub const fn identity(&self) -> &EnvIdentity {
        &self.identity
    }
}

/// One legal combination of a row's options, values in the row's option order.
struct Combination {
    values: &'static [&'static str],
    type_id: fn() -> Option<TypeId>,
    /// Cargo feature without which the implementation is not compiled.
    feature: Option<&'static str>,
}

impl Combination {
    /// Whether this combination is built by implementation `E`.
    fn builds<E: 'static>(&self) -> bool {
        (self.type_id)() == Some(TypeId::of::<E>())
    }
}

const fn combination<E: 'static>(
    values: &'static [&'static str],
    feature: Option<&'static str>,
) -> Combination {
    Combination {
        values,
        type_id: || Some(TypeId::of::<E>()),
        feature,
    }
}

/// A combination whose implementation needs Rapier. Without the `rapier` feature the type does
/// not exist, so the combination keeps its values and feature and builds nothing; a function
/// cannot name the missing type, hence the macro.
macro_rules! rapier_combination {
    ($env:ident, $values:expr) => {{
        #[cfg(feature = "rapier")]
        let combination = combination::<crate::$env>($values, RAPIER);
        #[cfg(not(feature = "rapier"))]
        let combination = Combination {
            values: $values,
            type_id: || None,
            feature: RAPIER,
        };
        combination
    }};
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
        id: CART_POLE_ID,
        options: &[
            ACTION_CONTINUOUS_DISCRETE,
            NativeEnvOption::new("task", &["balance", "swingup"], "balance"),
        ],
        combinations: &[
            combination::<CartpoleBalanceEnv>(&["continuous", "balance"], None),
            combination::<CartpoleSwingupEnv>(&["continuous", "swingup"], None),
            combination::<CartPoleEnv>(&["discrete", "balance"], None),
        ],
    },
    OptionRow {
        id: ACROBOT_ID,
        options: &[ACTION_CONTINUOUS_DISCRETE],
        combinations: &[
            rapier_combination!(AcrobotSwingupEnv, &["continuous"]),
            combination::<AcrobotEnv>(&["discrete"], None),
        ],
    },
    OptionRow {
        id: MOUNTAIN_CAR_ID,
        options: &[ACTION_CONTINUOUS_DISCRETE],
        combinations: &[
            combination::<MountainCarContinuousEnv>(&["continuous"], None),
            combination::<MountainCarEnv>(&["discrete"], None),
        ],
    },
    OptionRow {
        // The hidden-dynamics combination keeps the row's ID, which is defined with it.
        id: HIDDEN_LANDER_ID,
        options: &[
            ACTION_CONTINUOUS_DISCRETE,
            NativeEnvOption::new("dynamics", &["fixed", "hidden"], "fixed"),
        ],
        combinations: &[
            rapier_combination!(LanderContinuousEnv, &["continuous", "fixed"]),
            rapier_combination!(LanderEnv, &["discrete", "fixed"]),
            combination::<HiddenLanderEnv>(&["continuous", "hidden"], None),
        ],
    },
    OptionRow {
        id: MAZE_ID,
        options: &[NativeEnvOption::new(
            "task",
            &["beacon", "keys", "recall"],
            "beacon",
        )],
        combinations: &[
            combination::<MazeBeaconEnv>(&["beacon"], None),
            combination::<MazeKeysEnv>(&["keys"], None),
            combination::<MazeRecallEnv>(&["recall"], None),
        ],
    },
    OptionRow {
        id: GRID_WORLD_ID,
        options: &[NativeEnvOption::new(
            "map",
            &["grid_world", "frozen_lake", "cliff_walking"],
            "grid_world",
        )],
        combinations: &[
            combination::<GridWorldEnv>(&["grid_world"], None),
            combination::<FrozenLakeEnv>(&["frozen_lake"], None),
            combination::<CliffWalkingEnv>(&["cliff_walking"], None),
        ],
    },
];

/// Concrete specs and catalog resolution obtain their options from this same table.
pub(crate) fn options_for<E: 'static>() -> BTreeMap<String, String> {
    OPTION_ROWS
        .iter()
        .find_map(|row| {
            row.combinations
                .iter()
                .find(|combination| combination.builds::<E>())
                .map(|combination| row.variant(combination).options().clone())
        })
        .unwrap_or_default()
}

/// Each concrete spec declares default status from the option table, independent of features.
pub(crate) fn options_role_for<E: 'static>() -> OptionsRole {
    let is_default = OPTION_ROWS
        .iter()
        .find(|row| row.combinations.iter().any(Combination::builds::<E>))
        .is_none_or(|row| row.default_combination().builds::<E>());
    if is_default {
        OptionsRole::Default
    } else {
        OptionsRole::NonDefault
    }
}

/// The complete option values `requested` selects on row `id`, read from the option table alone.
///
/// Drawing needs only this, and it must not build a [`NativeEnvCatalog`]: the catalog registers
/// every environment's constructor, which a consumer that only draws would then have to link.
/// An ID without options resolves to no options; [`None`] is an undeclared name, an illegal
/// value or an unlisted combination.
pub(crate) fn resolved_options(
    id: &str,
    requested: &BTreeMap<String, String>,
) -> Option<BTreeMap<String, String>> {
    let Some(row) = option_row(id) else {
        return requested.is_empty().then(BTreeMap::new);
    };
    let combination = row
        .resolve(row.default_combination().values, requested)
        .ok()?;
    Some(row.variant(combination).options().clone())
}

impl OptionRow {
    const fn default_combination(&self) -> &Combination {
        &self.combinations[0]
    }

    fn variant(&self, combination: &Combination) -> NativeEnvVariant {
        NativeEnvVariant {
            identity: EnvIdentity::new(
                self.id,
                self.options
                    .iter()
                    .zip(combination.values)
                    .map(|(option, value)| (option.name.to_owned(), (*value).to_owned()))
                    .collect(),
            ),
        }
    }

    /// Resolve requested option values over the row defaults, refusing an undeclared name, an
    /// illegal value or an unlisted combination.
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
        use std::fmt::Write as _;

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

impl NativeEnvCatalog {
    /// Public row IDs this catalog can construct on the host, sorted by public ID.
    ///
    /// Each row is listed once, under its public ID, and only when its default combination is
    /// compiled. Resident-only rows are excluded on purpose: every existing consumer of this list
    /// treats an ID as constructible, and quietly widening it would turn a discovery change into
    /// a runtime failure at each of those call sites. Read [`Self::resident_only_ids`] or
    /// [`Self::all_ids`] to see them.
    #[must_use]
    pub fn ids(&self) -> Vec<&str> {
        self.registry.ids()
    }

    /// The options a row declares, in declaration order; empty for a row without options,
    /// resident-only rows included.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if `id_or_alias` is neither a row, a resident-only
    /// ID, nor a registered alias.
    pub fn options(&self, id_or_alias: &str) -> GymnasiumResult<&'static [NativeEnvOption]> {
        if self.resident_only_ids().contains(&id_or_alias) {
            return Ok(&[]);
        }
        Ok(match self.row_for(id_or_alias)? {
            RowRef::Options { row, .. } => row.options,
            RowRef::Plain(_) => &[],
        })
    }

    /// Resolve a row (or ordinary registered alias) and requested option values to one variant.
    ///
    /// Omitted options take the row's defaults. Resolution happens here once; every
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
                    identity: EnvIdentity::new(id, BTreeMap::new()),
                })
            }
            RowRef::Options { row, base } => {
                let combination = row.resolve(base, options)?;
                let variant = row.variant(combination);
                if self
                    .registry
                    .spec_with_identity(variant.identity())
                    .is_err()
                {
                    let feature = combination.feature.map_or_else(
                        || "a Cargo feature this build lacks".to_owned(),
                        |feature| format!("the `{feature}` Cargo feature"),
                    );
                    return Err(GymnasiumError::ValueError(format!(
                        "Environment '{}' with {} needs {feature}",
                        row.id,
                        row.describe(combination.values)
                    )));
                }
                Ok(variant)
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
                .map(|combination| row.variant(combination))
                .filter(|variant| self.registry.spec_with_identity(variant.identity()).is_ok())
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

    /// The public row an ID or ordinary registered alias names.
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
        Ok(RowRef::Plain(id))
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
                    (combination.type_id)().is_none_or(|key| !implementations.contains(&key)),
                    "{} has a repeated implementation",
                    row.id
                );
                if let Some(key) = (combination.type_id)() {
                    implementations.push(key);
                }
            }
        }
    }
}
