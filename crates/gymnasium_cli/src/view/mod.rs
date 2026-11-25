//! Headless and interactive viewing for native environments.

mod command;
mod dispatch;
#[cfg(any(feature = "cubecl-wgpu", feature = "cubecl-cpu"))]
mod resident;
mod scalar;
mod support;
mod vector;

#[cfg(any(feature = "cubecl-wgpu", feature = "cubecl-cpu"))]
use command::ViewOptions;
use command::ViewState;
pub(super) use command::view;
