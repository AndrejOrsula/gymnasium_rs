//! Owned policy: release checklist/notes/README boundary wording — publish
//! decision inputs, pre-publish draft boundaries, and documented behavior claims.

use crate::{normalize_whitespace, workspace_root};

#[test]
fn readme_documents_python_backend_selection() {
    let root = workspace_root();
    let readme = std::fs::read_to_string(root.join("README.md")).expect("README.md should exist");
    let readme = normalize_whitespace(&readme);

    for required in [
        "PythonEnv",
        "PythonDiscreteActionEnv",
        "Box action",
        "Discrete action",
        "without the Rust NumPy feature",
        "NumPy array tensors",
    ] {
        assert!(
            readme.contains(required),
            "README backend section should document {required}"
        );
    }
}
