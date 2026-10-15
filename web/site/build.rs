#[path = "src/pretrained/artifact.rs"]
mod artifact;

use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

fn rust_string(value: &str) -> String {
    format!("{value:?}")
}

fn f32_slice(values: &[f32]) -> String {
    let values = values
        .iter()
        .map(|value| format!("{value:?}f32"))
        .collect::<Vec<_>>()
        .join(", ");
    format!("&[{values}]")
}

fn short_name(env_id: &str, path: &Path) -> Result<&'static str, String> {
    match env_id {
        "rs/classic_control/cart_pole" => Ok("cartpole"),
        "rs/classic_control/mountain_car" => Ok("mountaincar"),
        "rs/classic_control/acrobot" => Ok("acrobot"),
        "rs/classic_control/pendulum" => Ok("pendulum"),
        "rs/classic_control/flappy" => Ok("flappy"),
        "rs/classic_control/point_mass" => Ok("pointmass"),
        "rs/toy_text/taxi" => Ok("taxi"),
        "rs/physics/lander" => Ok("lander"),
        "rs/physics/pusher" => Ok("pusher"),
        _ => Err(format!(
            "{}: unsupported environment id {env_id:?}",
            path.display()
        )),
    }
}

#[allow(clippy::too_many_lines)]
fn main() {
    let manifest_dir =
        PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let policy_dir = manifest_dir.join("policies");
    println!("cargo:rerun-if-changed={}", policy_dir.display());
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=src/pretrained/artifact.rs");
    let manifests =
        artifact::policy_manifests(&policy_dir).unwrap_or_else(|error| panic!("{error}"));
    let mut policies = Vec::new();
    let mut ids = BTreeSet::new();
    for path in manifests {
        println!("cargo:rerun-if-changed={}", path.display());
        let policy = artifact::validate_policy(&path).unwrap_or_else(|error| panic!("{error}"));
        assert!(
            ids.insert(policy.env_id.clone()),
            "{}: duplicate policy for {}",
            path.display(),
            policy.env_id
        );
        let weights_path = path.parent().unwrap_or(Path::new(".")).join(
            std::fs::read_to_string(&path)
                .ok()
                .and_then(|contents| serde_json::from_str::<serde_json::Value>(&contents).ok())
                .and_then(|manifest| {
                    manifest
                        .get("weights")
                        .and_then(serde_json::Value::as_str)
                        .map(str::to_owned)
                })
                .unwrap_or_default(),
        );
        println!("cargo:rerun-if-changed={}", weights_path.display());
        policies.push((path, policy));
    }

    // Weights are emitted as shortest round-trip literals, which digit separators would not
    // make readable.
    let mut generated = String::from(
        "#[allow(clippy::unreadable_literal)]\npub(super) static SHIPPED: &[PretrainedPolicy] = &[\n",
    );
    for (path, policy) in policies {
        let short = short_name(&policy.env_id, &path).unwrap_or_else(|error| panic!("{error}"));
        writeln!(generated, "    PretrainedPolicy {{").unwrap();
        writeln!(generated, "        short_name: {},", rust_string(short)).unwrap();
        writeln!(
            generated,
            "        env_id: {},",
            rust_string(&policy.env_id)
        )
        .unwrap();
        writeln!(
            generated,
            "        family: {},",
            rust_string(&policy.family)
        )
        .unwrap();
        let preprocessing = match policy.preprocessing {
            artifact::ArtifactPreprocessing::Identity => "Preprocessing::Identity",
            artifact::ArtifactPreprocessing::FlappyPixelsV1 => "Preprocessing::FlappyPixelsV1",
            artifact::ArtifactPreprocessing::TaxiOneHotV1 => "Preprocessing::TaxiOneHotV1",
        };
        writeln!(generated, "        preprocessing: {preprocessing},").unwrap();
        writeln!(generated, "        layers: &[").unwrap();
        for layer in &policy.layers {
            let activation = match layer.activation.as_str() {
                "relu" => "Activation::Relu",
                "tanh" => "Activation::Tanh",
                "none" => "Activation::None",
                _ => unreachable!("validator checked activation"),
            };
            writeln!(generated, "            DenseLayer {{ input: {}, output: {}, weights: {}, bias: {}, activation: {activation} }},", layer.input, layer.output, f32_slice(&layer.weights), f32_slice(&layer.bias)).unwrap();
        }
        writeln!(generated, "        ],").unwrap();
        match &policy.obs_norm {
            None => writeln!(generated, "        obs_norm: None,").unwrap(),
            Some(norm) => writeln!(
                generated,
                "        obs_norm: Some(ObsNorm {{ mean: {}, scale: {}, clip: {} }}),",
                f32_slice(&norm.mean),
                f32_slice(&norm.scale),
                norm.clip
                    .map_or_else(|| "None".to_owned(), |v| format!("Some({v:?}f32)"))
            )
            .unwrap(),
        }
        let action = match policy.action_rule.as_str() {
            "argmax" => "ActionRule::Argmax",
            "tanh_mean" => "ActionRule::TanhMean",
            _ => unreachable!("validator checked action rule"),
        };
        writeln!(generated, "        action_rule: {action},").unwrap();
        writeln!(
            generated,
            "        oniro_commit: {},",
            policy
                .oniro_commit
                .as_deref()
                .map(rust_string)
                .map_or_else(|| "None".to_owned(), |s| format!("Some({s})"))
        )
        .unwrap();
        writeln!(
            generated,
            "        gymnasium_commit: {},",
            policy
                .gymnasium_commit
                .as_deref()
                .map(rust_string)
                .map_or_else(|| "None".to_owned(), |s| format!("Some({s})"))
        )
        .unwrap();
        writeln!(
            generated,
            "        report_sha256: {},",
            policy
                .report_sha256
                .as_deref()
                .map(rust_string)
                .map_or_else(|| "None".to_owned(), |s| format!("Some({s})"))
        )
        .unwrap();
        writeln!(
            generated,
            "        held_out_return: {:?},",
            policy.held_out_return
        )
        .unwrap();
        writeln!(generated, "        eval_seeds: &{:?},", policy.eval_seeds).unwrap();
        writeln!(generated, "        solve_bar: {:?},", policy.solve_bar).unwrap();
        writeln!(generated, "        note: {},", rust_string(&policy.note)).unwrap();
        writeln!(generated, "        parameter_count: {},", policy.parameters).unwrap();
        writeln!(
            generated,
            "        multiply_adds: {},",
            policy.multiply_adds
        )
        .unwrap();
        writeln!(generated, "        bytes: {},", policy.bytes).unwrap();
        writeln!(
            generated,
            "        sha256: {},",
            rust_string(&policy.weights_sha256)
        )
        .unwrap();
        writeln!(
            generated,
            "        info_json: {},",
            rust_string(&policy.info_json)
        )
        .unwrap();
        writeln!(generated, "    }},").unwrap();
    }
    generated.push_str("];\n");
    let out = PathBuf::from(std::env::var_os("OUT_DIR").expect("OUT_DIR"))
        .join("pretrained_generated.rs");
    std::fs::write(out, generated).expect("write generated pretrained policies");
}
