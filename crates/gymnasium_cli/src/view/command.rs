//! CLI entry, validated state, and resident runtime selection for `view`.

use super::dispatch;
#[cfg(any(feature = "cubecl-wgpu", feature = "cubecl-cpu"))]
use super::resident;

use std::collections::BTreeMap;
use std::num::NonZeroU32;

use crate::args::OptionArgs;
use gymnasium::envs::{NativeEnvCatalog, NativeEnvDescriptor};

use crate::args::{ViewColor, ViewPixels, ViewRender, ViewRuntime};
#[cfg(feature = "cubecl-cpu")]
use cubecl::cpu::CpuRuntime;
#[cfg(feature = "cubecl-wgpu")]
use cubecl::wgpu::WgpuRuntime;
use gymnasium::InfoValue;
#[cfg(any(feature = "cubecl-wgpu", feature = "cubecl-cpu"))]
use gymnasium::backend::CubeClBackend;
use gymnasium::envs::NativeTextPreviewConfig;

use crate::{CliError, CliResult, native_env};

/// Upper bound on `--count`, `--width` and `--height`. Each sizes an allocation (one environment
/// per tile, one cell per headless position), so an unbounded value would abort the process
/// instead of reporting an error; no terminal shows more.
const MAX_VIEW_EXTENT: usize = 1024;

#[derive(Clone, Copy, Default)]
pub(super) struct ViewOptions {
    pub(super) render: Option<ViewRender>,
    pub(super) pixels: Option<ViewPixels>,
    pub(super) color: Option<ViewColor>,
    runtime: ViewRuntime,
}

#[derive(Clone, Debug, PartialEq)]
pub(super) struct ViewState {
    /// The public row ID naming tiles and routing the selected combination.
    pub(super) env_id: String,
    /// The full row options selecting that implementation at every host construction door.
    pub(super) options: BTreeMap<String, String>,
    pub(super) count: usize,
    pub(super) focus: usize,
    pub(super) seed: u64,
    /// Construction-time parameter overrides, already resolved against the environment's
    /// published schema, applied identically to every tile or lane.
    pub(super) params: BTreeMap<String, InfoValue>,
    pub(super) render: Option<ViewRender>,
    pub(super) pixels: Option<ViewPixels>,
    pub(super) color: Option<ViewColor>,
    pub(super) runtime: ViewRuntime,
}

impl ViewState {
    fn try_new(
        env_id: impl Into<String>,
        env_options: BTreeMap<String, String>,
        count: usize,
        focus: Option<usize>,
        seed: u64,
        params: BTreeMap<String, InfoValue>,
        options: ViewOptions,
    ) -> CliResult<Self> {
        if count == 0 {
            return Err(CliError::unsupported(
                "view --count must be greater than zero",
            ));
        }
        if count > MAX_VIEW_EXTENT {
            return Err(CliError::unsupported(format!(
                "view --count must be at most {MAX_VIEW_EXTENT}, got {count}"
            )));
        }

        let focus = focus.unwrap_or(0);
        if focus >= count {
            return Err(CliError::unsupported(format!(
                "view --focus {focus} is outside the rendered grid of {count} tile(s)"
            )));
        }

        Ok(Self {
            env_id: env_id.into(),
            options: env_options,
            count,
            focus,
            seed,
            params,
            render: options.render,
            pixels: options.pixels,
            color: options.color,
            runtime: options.runtime,
        })
    }

    #[must_use]
    pub(super) fn preview_config(&self) -> NativeTextPreviewConfig {
        NativeTextPreviewConfig::new(&self.env_id)
            .with_options(self.options.clone())
            .with_count(self.count)
            .with_seed(self.seed)
            .with_focus(Some(self.focus))
            .with_params_map(self.params.clone())
    }

    #[cfg(any(feature = "cubecl-wgpu", feature = "cubecl-cpu"))]
    pub(super) const fn options(&self) -> ViewOptions {
        ViewOptions {
            render: self.render,
            pixels: self.pixels,
            color: self.color,
            runtime: self.runtime,
        }
    }
}

/// The descriptor a view builds and the full row options selecting it: a resident view resolves
/// through discovery (resident-only rows are absent from the registry) and carries no host
/// options; a host view resolves the row's variant.
fn view_target<'catalog>(
    catalog: &'catalog NativeEnvCatalog,
    env_id: &str,
    options: &OptionArgs,
    resident: bool,
) -> CliResult<(NativeEnvDescriptor<'catalog>, BTreeMap<String, String>)> {
    if resident {
        let descriptor = native_env::discovered_descriptor(catalog, env_id, options)?;
        return Ok((descriptor, descriptor.options().clone()));
    }
    let variant = native_env::resolve_env(catalog, env_id, options)?;
    let descriptor = native_env::variant_descriptor(catalog, &variant)?;
    Ok((descriptor, variant.options().clone()))
}

pub(crate) fn view(request: crate::ViewRequest<'_>) -> CliResult<()> {
    let crate::ViewRequest {
        env_id,
        interactive,
        vector,
        count,
        focus,
        width,
        height,
        seed,
        fallback_fps,
        params,
        resident,
        render,
        pixels,
        color,
        runtime,
    } = request;
    if width == 0 || height == 0 {
        return Err(CliError::unsupported(
            "view --width and --height must both be greater than zero",
        ));
    }
    if usize::from(width.max(height)) > MAX_VIEW_EXTENT {
        return Err(CliError::unsupported(format!(
            "view --width and --height must each be at most {MAX_VIEW_EXTENT}, got {width}x{height}"
        )));
    }
    if vector && !interactive {
        return Err(CliError::unsupported(
            "view --vec requires --interactive; headless vector viewing is not supported",
        ));
    }
    // Refused rather than ignored: a resident view is already one fixed-width device environment
    // of N lanes, so `--vec` asks for something it is, and accepting the flag silently would
    // leave the operator believing it selected a different model.
    if vector && resident {
        return Err(CliError::unsupported(
            "view --resident is already a fixed-width device environment; --vec does not apply",
        ));
    }
    if !resident && runtime != ViewRuntime::Auto {
        return Err(CliError::unsupported("view --runtime requires --resident"));
    }

    let catalog = native_env::catalog()?;
    // A resident view resolves through discovery rather than through the registry: the
    // resident-only rows are deliberately absent from the registry, and refusing to VIEW the one
    // environment that exists only on the device would defeat the point of the flag.
    let (descriptor, env_options) = view_target(&catalog, env_id, &params.option, resident)?;
    let param_overrides = native_env::resolve_overrides(&descriptor, &params.param)?;
    let state = ViewState::try_new(
        descriptor.id(),
        env_options,
        count,
        focus,
        seed,
        param_overrides,
        ViewOptions {
            render,
            pixels,
            color,
            runtime,
        },
    )?;

    if resident {
        return view_resident(&state, interactive, width, height, fallback_fps);
    }

    if interactive {
        return dispatch::run_interactive_view(&catalog, &state, vector, fallback_fps);
    }

    out!(
        "{}",
        dispatch::render_headless_view(&catalog, &state, width, height)?
    );
    Ok(())
}

/// Dispatch the device-resident view, or explain why this build cannot.
///
/// A parameter override is refused here rather than ignored: the resident construction door takes
/// its own override map (the resident `Static` rule is stricter than the host one), and silently
/// dropping a `--param` would show a world the operator did not ask for.
#[cfg(any(feature = "cubecl-wgpu", feature = "cubecl-cpu"))]
fn view_resident(
    state: &ViewState,
    interactive: bool,
    width: u16,
    height: u16,
    fallback_fps: NonZeroU32,
) -> CliResult<()> {
    let use_cpu = match state.runtime {
        ViewRuntime::Auto => !cfg!(feature = "cubecl-wgpu"),
        ViewRuntime::Cpu => true,
        ViewRuntime::Wgpu => false,
    };
    if use_cpu {
        #[cfg(feature = "cubecl-cpu")]
        return view_resident_with_runtime::<CpuRuntime>(
            state,
            interactive,
            width,
            height,
            fallback_fps,
        );
        #[cfg(not(feature = "cubecl-cpu"))]
        return Err(CliError::unsupported(
            "view --runtime cpu requires rebuilding the CLI with the cubecl-cpu feature",
        ));
    }
    #[cfg(feature = "cubecl-wgpu")]
    return view_resident_with_runtime::<WgpuRuntime>(
        state,
        interactive,
        width,
        height,
        fallback_fps,
    );
    #[cfg(not(feature = "cubecl-wgpu"))]
    Err(CliError::unsupported(
        "view --runtime wgpu requires rebuilding the CLI with the cubecl-wgpu feature",
    ))
}

#[cfg(any(feature = "cubecl-wgpu", feature = "cubecl-cpu"))]
fn view_resident_with_runtime<R: CubeClBackend>(
    state: &ViewState,
    interactive: bool,
    width: u16,
    height: u16,
    fallback_fps: NonZeroU32,
) -> CliResult<()> {
    if !state.params.is_empty() {
        return Err(CliError::unsupported(
            "view --resident does not accept --param yet; construct the resident environment \
             directly to retarget it",
        ));
    }
    if interactive {
        let app = resident::ResidentLiveApp::<R>::try_new(
            &state.env_id,
            &state.options,
            state.count,
            state.seed,
            fallback_fps,
            state.options(),
        )?;
        return dispatch::run_resident_view(app, state.focus);
    }
    out!(
        "{}",
        resident::render_headless_resident_view::<R>(
            &gymnasium::EnvIdentity::new(state.env_id.clone(), state.options.clone()),
            state.count,
            state.focus,
            state.seed,
            width,
            height,
            state.options(),
        )?
    );
    Ok(())
}

#[cfg(not(any(feature = "cubecl-wgpu", feature = "cubecl-cpu")))]
fn view_resident(
    state: &ViewState,
    _interactive: bool,
    _width: u16,
    _height: u16,
    _fallback_fps: NonZeroU32,
) -> CliResult<()> {
    let feature = match state.runtime {
        ViewRuntime::Auto => "cubecl-wgpu or cubecl-cpu",
        ViewRuntime::Wgpu => "cubecl-wgpu",
        ViewRuntime::Cpu => "cubecl-cpu",
    };
    Err(CliError::unsupported(format!(
        "device-resident viewing of '{}' requires rebuilding the CLI with {feature}",
        state.env_id
    )))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn view_state_validates_initial_count_and_focus() {
        let state = ViewState::try_new(
            "rs/classic_control/cart_pole",
            BTreeMap::new(),
            3,
            Some(2),
            7,
            BTreeMap::new(),
            ViewOptions::default(),
        )
        .unwrap();
        assert_eq!(state.count, 3);
        assert_eq!(state.focus, 2);

        assert!(
            ViewState::try_new(
                "rs/classic_control/cart_pole",
                BTreeMap::new(),
                0,
                None,
                7,
                BTreeMap::new(),
                ViewOptions::default()
            )
            .is_err()
        );
        assert!(
            ViewState::try_new(
                "rs/classic_control/cart_pole",
                BTreeMap::new(),
                MAX_VIEW_EXTENT,
                None,
                7,
                BTreeMap::new(),
                ViewOptions::default()
            )
            .is_ok()
        );
        assert!(
            ViewState::try_new(
                "rs/classic_control/cart_pole",
                BTreeMap::new(),
                MAX_VIEW_EXTENT + 1,
                None,
                7,
                BTreeMap::new(),
                ViewOptions::default()
            )
            .is_err()
        );
        assert!(
            ViewState::try_new(
                "rs/classic_control/cart_pole",
                BTreeMap::new(),
                3,
                Some(3),
                7,
                BTreeMap::new(),
                ViewOptions::default()
            )
            .is_err()
        );
    }
}
