//! Generates the embedded pretrained artifact registry for the web site.

#[path = "src/pretrained/artifact.rs"]
mod artifact;

use std::collections::BTreeSet;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use artifact::ArtifactPreprocessing;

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

#[expect(
    clippy::too_many_lines,
    reason = "one linear pass validates every manifest and writes the generated constants"
)]
fn main() {
    use std::fmt::Write as _;

    let manifest_dir =
        PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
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
        println!("cargo:rerun-if-changed={}", policy.weights_path.display());
        policies.push((path, policy));
    }

    // Weights are emitted as shortest round-trip literals, which digit separators would not
    // make readable.
    let mut generated = String::from(
        "#[allow(\n    clippy::unreadable_literal,\n    reason = \"generated weights keep the producer's exact digits\"\n)]\npub(super) static SHIPPED: &[PretrainedPolicy] = &[\n",
    );
    for (path, policy) in policies {
        let short = short_name(&policy.env_id, &path).unwrap_or_else(|error| panic!("{error}"));
        writeln!(generated, "    PretrainedPolicy {{")
            .expect("writing generated source to String cannot fail");
        writeln!(generated, "        short_name: {},", rust_string(short))
            .expect("writing generated source to String cannot fail");
        writeln!(
            generated,
            "        env_id: {},",
            rust_string(&policy.env_id)
        )
        .expect("writing generated source to String cannot fail");
        writeln!(
            generated,
            "        family: {},",
            rust_string(&policy.family)
        )
        .expect("writing generated source to String cannot fail");
        let preprocessing = match policy.preprocessing {
            ArtifactPreprocessing::Identity => "Preprocessing::Identity",
            ArtifactPreprocessing::FlappyPixelsV1 => "Preprocessing::FlappyPixelsV1",
            ArtifactPreprocessing::TaxiOneHotV1 => "Preprocessing::TaxiOneHotV1",
        };
        writeln!(generated, "        preprocessing: {preprocessing},")
            .expect("writing generated source to String cannot fail");
        writeln!(generated, "        layers: &[")
            .expect("writing generated source to String cannot fail");
        for layer in &policy.layers {
            let activation = match layer.activation.as_str() {
                "relu" => "Activation::Relu",
                "tanh" => "Activation::Tanh",
                "none" => "Activation::None",
                _ => unreachable!("validator checked activation"),
            };
            writeln!(generated, "            DenseLayer {{ input: {}, output: {}, weights: {}, bias: {}, activation: {activation} }},", layer.input, layer.output, f32_slice(&layer.weights), f32_slice(&layer.bias)).expect("writing generated source to String cannot fail");
        }
        writeln!(generated, "        ],").expect("writing generated source to String cannot fail");
        match &policy.obs_norm {
            None => writeln!(generated, "        obs_norm: None,")
                .expect("writing generated source to String cannot fail"),
            Some(norm) => writeln!(
                generated,
                "        obs_norm: Some(ObsNorm {{ mean: {}, scale: {}, clip: {} }}),",
                f32_slice(&norm.mean),
                f32_slice(&norm.scale),
                norm.clip
                    .map_or_else(|| "None".to_owned(), |v| format!("Some({v:?}f32)"))
            )
            .expect("writing generated source to String cannot fail"),
        }
        let action = match policy.action_rule.as_str() {
            "argmax" => "ActionRule::Argmax",
            "tanh_mean" => "ActionRule::TanhMean",
            _ => unreachable!("validator checked action rule"),
        };
        writeln!(generated, "        action_rule: {action},")
            .expect("writing generated source to String cannot fail");
        writeln!(
            generated,
            "        oniro_commit: {},",
            policy
                .oniro_commit
                .as_deref()
                .map(rust_string)
                .map_or_else(|| "None".to_owned(), |s| format!("Some({s})"))
        )
        .expect("writing generated source to String cannot fail");
        writeln!(
            generated,
            "        gymnasium_commit: {},",
            policy
                .gymnasium_commit
                .as_deref()
                .map(rust_string)
                .map_or_else(|| "None".to_owned(), |s| format!("Some({s})"))
        )
        .expect("writing generated source to String cannot fail");
        writeln!(
            generated,
            "        report_sha256: {},",
            policy
                .report_sha256
                .as_deref()
                .map(rust_string)
                .map_or_else(|| "None".to_owned(), |s| format!("Some({s})"))
        )
        .expect("writing generated source to String cannot fail");
        writeln!(
            generated,
            "        held_out_return: {:?},",
            policy.held_out_return
        )
        .expect("writing generated source to String cannot fail");
        writeln!(generated, "        eval_seeds: &{:?},", policy.eval_seeds)
            .expect("writing generated source to String cannot fail");
        writeln!(generated, "        solve_bar: {:?},", policy.solve_bar)
            .expect("writing generated source to String cannot fail");
        writeln!(generated, "        note: {},", rust_string(&policy.note))
            .expect("writing generated source to String cannot fail");
        writeln!(generated, "        parameter_count: {},", policy.parameters)
            .expect("writing generated source to String cannot fail");
        writeln!(
            generated,
            "        multiply_adds: {},",
            policy.multiply_adds
        )
        .expect("writing generated source to String cannot fail");
        writeln!(generated, "        bytes: {},", policy.bytes)
            .expect("writing generated source to String cannot fail");
        writeln!(
            generated,
            "        sha256: {},",
            rust_string(&policy.weights_sha256)
        )
        .expect("writing generated source to String cannot fail");
        writeln!(
            generated,
            "        info_json: {},",
            rust_string(&policy.info_json)
        )
        .expect("writing generated source to String cannot fail");
        writeln!(generated, "    }},").expect("writing generated source to String cannot fail");
    }
    generated.push_str("];\n");
    let out =
        PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR")).join("pretrained_generated.rs");
    fs::write(out, generated).expect("write generated pretrained policies");
}
