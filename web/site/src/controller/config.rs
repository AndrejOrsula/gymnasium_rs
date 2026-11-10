use gymnasium::{GymnasiumError, GymnasiumResult};

use super::toy::Prepared;

/// One editable setting in a heuristic.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Parameter {
    pub name: &'static str,
    pub label: &'static str,
    pub description: &'static str,
    pub default: f32,
    pub min: f32,
    pub max: f32,
    pub step: f32,
}

/// Complete validated settings for one environment's heuristic.
#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub(super) env: String,
    /// The environment's heuristic schema, resolved once at construction.
    schema: &'static [Parameter],
    values: Vec<f32>,
    pub(super) toy_plan: Option<Prepared>,
}

impl Config {
    /// Construct a configuration with the schema defaults.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if `env` is not a short name with a heuristic (see
    /// [`super::covers`]), or if its defaults cannot prepare a fixed-map toy-text plan, which the
    /// shipped schemas' in-range defaults never cause.
    pub fn new(env: &str) -> GymnasiumResult<Self> {
        let schema = super::schema(env).ok_or_else(|| {
            GymnasiumError::ValueError(format!("unknown heuristic environment {env:?}"))
        })?;
        let values = schema
            .iter()
            .map(|parameter| parameter.default)
            .collect::<Vec<_>>();
        let toy_plan = prepare_toy(env, &values)?;
        Ok(Self {
            env: env.to_owned(),
            schema,
            values,
            toy_plan,
        })
    }

    /// Current values in schema order.
    pub fn values(&self) -> &[f32] {
        &self.values
    }

    /// Atomically replace the complete settings vector.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if `values` does not hold exactly one value per
    /// setting, if any value is not finite or lies outside its setting's `[min, max]`, if a setting
    /// with an integral `step` gets a fractional value, or if a toy-text plan cannot be prepared
    /// (which in-range values never cause). The settings are unchanged on error.
    pub fn replace(&mut self, values: &[f32]) -> GymnasiumResult<()> {
        let schema = self.schema;
        if values.len() != schema.len() {
            return Err(GymnasiumError::ValueError(format!(
                "heuristic {} expects {} values, got {}",
                self.env,
                schema.len(),
                values.len()
            )));
        }
        for (parameter, &value) in schema.iter().zip(values) {
            if !value.is_finite() || value < parameter.min || value > parameter.max {
                return Err(GymnasiumError::ValueError(format!(
                    "heuristic parameter {:?} must be finite and in [{}, {}]",
                    parameter.name, parameter.min, parameter.max
                )));
            }
            if parameter.step.fract() == 0.0 && value.fract() != 0.0 {
                return Err(GymnasiumError::ValueError(format!(
                    "heuristic parameter {:?} must be an integer",
                    parameter.name
                )));
            }
        }
        let toy_plan = prepare_toy(&self.env, values)?;
        self.values.copy_from_slice(values);
        self.toy_plan = toy_plan;
        Ok(())
    }

    /// Restore schema defaults.
    ///
    /// # Panics
    ///
    /// Panics if the schema defaults fail to prepare a fixed-map toy-text plan, which cannot
    /// happen while every default lies within its setting's `[min, max]`.
    pub fn reset(&mut self) {
        for (value, parameter) in self.values.iter_mut().zip(self.schema) {
            *value = parameter.default;
        }
        self.toy_plan = prepare_toy(&self.env, &self.values)
            .expect("schema defaults always produce a toy plan");
    }

    /// Serialize the versioned setting descriptors for the browser editor.
    pub fn info_json(&self) -> String {
        use std::fmt::Write as _;

        let schema = self.schema;
        let mut json = String::from("{\"version\":1,\"env\":");
        push_json_string(&mut json, &self.env);
        json.push_str(",\"parameters\":[");
        for (index, parameter) in schema.iter().enumerate() {
            if index != 0 {
                json.push(',');
            }
            json.push_str("{\"name\":");
            push_json_string(&mut json, parameter.name);
            json.push_str(",\"label\":");
            push_json_string(&mut json, parameter.label);
            json.push_str(",\"description\":");
            push_json_string(&mut json, parameter.description);
            let _ = write!(
                json,
                ",\"default\":{},\"min\":{},\"max\":{},\"step\":{} }}",
                parameter.default, parameter.min, parameter.max, parameter.step
            );
        }
        json.push_str("]}");
        json
    }
}

fn prepare_toy(env: &str, values: &[f32]) -> GymnasiumResult<Option<Prepared>> {
    let plan = super::toy::prepare(env, values);
    if super::toy::schema(env).is_some() && plan.is_none() {
        return Err(GymnasiumError::ValueError(format!(
            "heuristic settings for {env:?} could not be prepared"
        )));
    }
    Ok(plan)
}

fn push_json_string(json: &mut String, value: &str) {
    use std::fmt::Write as _;

    json.push('"');
    for character in value.chars() {
        match character {
            '"' => json.push_str("\\\""),
            '\\' => json.push_str("\\\\"),
            '\n' => json.push_str("\\n"),
            '\r' => json.push_str("\\r"),
            '\t' => json.push_str("\\t"),
            character if character < ' ' => {
                let _ = write!(json, "\\u{:04x}", u32::from(character));
            }
            character => json.push(character),
        }
    }
    json.push('"');
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn complete_replacements_are_validated_atomically() {
        let mut config = Config::new("cartpole").unwrap();
        let original = config.values().to_vec();
        for invalid in [
            vec![0.1],
            vec![0.1, 0.3, 10.0, 1.5, 0.0],
            vec![0.1, f32::NAN, 10.0, 1.5],
            vec![0.1, 2.01, 10.0, 1.5],
        ] {
            assert!(config.replace(&invalid).is_err());
            assert_eq!(config.values(), original);
        }
        config.replace(&[0.1, 0.333, 9.5, 1.65]).unwrap();
        config.reset();
        assert_eq!(config.values(), original);

        let mut blackjack = Config::new("blackjack").unwrap();
        let original = blackjack.values().to_vec();
        assert!(blackjack.replace(&[17.5, 6.0, 19.0]).is_err());
        assert_eq!(blackjack.values(), original);
    }

    #[test]
    fn descriptors_are_versioned_json() {
        let config = Config::new("cartpole").unwrap();
        let json: serde_json::Value = serde_json::from_str(&config.info_json()).unwrap();
        assert_eq!(json["version"], 1);
        assert_eq!(json["env"], "cartpole");
        assert_eq!(json["parameters"].as_array().unwrap().len(), 4);
        assert_eq!(json["parameters"][0]["name"], "position_gain");
        assert!(json["parameters"][0]["description"].as_str().is_some());
    }

    #[test]
    fn all_native_schemas_default_round_trip_and_parse() {
        let environments = [
            "cartpole",
            "mountaincar",
            "acrobot",
            "pendulum",
            "pointmass",
            "flappy",
            "mountaincarcontinuous",
            "frozenlake",
            "cliffwalking",
            "taxi",
            "blackjack",
            "gridworld",
            "cartpoleswingup",
            "cartpolebalance",
            "cartpolebalancesparse",
            "suiteswingup",
            "suiteswingupsparse",
            "pendulumswingup",
            "acrobotswingup",
            "acrobotswingupsparse",
            "pointmasseasy",
            "reachereasy",
            "reacherhard",
            "invertedpendulum",
            "lander",
            "landercontinuous",
            "reacher",
            "pusher",
        ];
        for env in environments {
            let mut config = Config::new(env).unwrap();
            let defaults = config.values().to_vec();
            config.replace(&defaults).unwrap_or_else(|error| {
                panic!("{env} defaults rejected: {error}");
            });
            let info: serde_json::Value = serde_json::from_str(&config.info_json())
                .unwrap_or_else(|error| panic!("{env} info JSON invalid: {error}"));
            assert_eq!(info["version"], 1, "{env}");
            assert_eq!(info["env"], env, "{env}");
            assert_eq!(
                info["parameters"].as_array().unwrap().len(),
                defaults.len(),
                "{env}"
            );
        }
        assert!(Config::new("unknown").is_err());
    }
}
