#!/usr/bin/env bash
set -euo pipefail

# Only mutate disposable GitHub-hosted Linux VMs. Default variables are supplied
# by the runner and cannot be overridden through workflow env configuration.
if [[ "${RUNNER_ENVIRONMENT:-}" != "github-hosted" || "${RUNNER_OS:-}" != "Linux" ]]; then
    echo "Hosted build-space cleanup skipped outside GitHub-hosted Linux."
    exit 0
fi

# This repository builds Rust, Python, Docker, and WASM targets only. Keep this
# fixed allowlist limited to unrelated preinstalled SDKs; preserve Rust, Node,
# Docker, and the Actions tool caches used by the workflows.
readonly -a unused_sdks=(
    /usr/local/lib/android
    /usr/share/dotnet
    /usr/local/.ghcup
)

echo "Disk space before removing unused preinstalled SDKs:"
df -h /
sudo rm -rf -- "${unused_sdks[@]}"
echo "Disk space after removing unused preinstalled SDKs:"
df -h /
