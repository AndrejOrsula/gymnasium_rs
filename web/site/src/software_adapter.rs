//! The one test for whether a WebGPU adapter is a software implementation.
//!
//! Browsers expose the fallback flag inconsistently (`GPUAdapterInfo.isFallbackAdapter`, the older
//! `GPUAdapter.isFallbackAdapter`, or neither), so an adapter also counts as software when its
//! vendor, architecture, device or description names a known software rasterizer. The resident
//! simulator applies this test before it creates a device, and the page applies the same test,
//! exported as `isSoftwareAdapter`, when it labels and offers the simulators.

/// Lowercase name fragments of software WebGPU implementations.
const SOFTWARE_NAMES: [&str; 6] = [
    "swiftshader",
    "llvmpipe",
    "lavapipe",
    "softpipe",
    "software",
    "microsoft basic render",
];

/// Whether an adapter described by `label` (its info fields joined by spaces) with the browser's
/// `fallback` flag is a software implementation.
#[must_use]
pub(crate) fn is_software_adapter(label: &str, fallback: bool) -> bool {
    if fallback {
        return true;
    }
    let label = label.to_lowercase();
    SOFTWARE_NAMES.iter().any(|name| label.contains(name))
}

#[cfg(test)]
mod tests {
    use super::is_software_adapter;

    #[test]
    fn the_fallback_flag_alone_marks_software() {
        assert!(is_software_adapter("", true));
        assert!(is_software_adapter("nvidia ada RTX 4090", true));
    }

    #[test]
    fn software_names_mark_software_without_the_flag() {
        for label in [
            "Google SwiftShader Device",
            "llvmpipe (LLVM 19.1.1, 256 bits)",
            "lavapipe",
            "softpipe",
            "Software Adapter",
            "Microsoft Basic Render Driver",
        ] {
            assert!(is_software_adapter(label, false), "{label}");
        }
    }

    #[test]
    fn hardware_names_without_the_flag_are_not_software() {
        for label in [
            "",
            "nvidia ada RTX 4090",
            "apple metal-3 Apple M2",
            "intel xe",
        ] {
            assert!(!is_software_adapter(label, false), "{label}");
        }
    }
}
