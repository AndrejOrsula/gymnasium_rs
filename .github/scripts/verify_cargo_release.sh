#!/usr/bin/env bash
set -euo pipefail

readonly crate_version="${1:?usage: verify_cargo_release.sh VERSION [ATTEMPTS] [DELAY_SECONDS]}"
readonly attempts="${2:-30}"
readonly delay_seconds="${3:-10}"

if ! [[ "${crate_version}" =~ ^[0-9]+\.[0-9]+\.[0-9]+([.-][0-9A-Za-z.-]+)?$ ]]; then
    echo "invalid release version: ${crate_version}" >&2
    exit 2
fi
if ! [[ "${attempts}" =~ ^[1-9][0-9]*$ ]]; then
    echo "attempts must be a positive integer, got: ${attempts}" >&2
    exit 2
fi
if ! [[ "${delay_seconds}" =~ ^[0-9]+$ ]]; then
    echo "delay seconds must be a non-negative integer, got: ${delay_seconds}" >&2
    exit 2
fi

readonly crates=(
    gymnasium_sys
    gymnasium_core
    gymnasium_envs
    gymnasium
    gymnasium_tui
    gymnasium_cli
)

for crate_name in "${crates[@]}"; do
    visible=0
    for ((attempt = 1; attempt <= attempts; attempt++)); do
        if cargo info "${crate_name}@${crate_version}" --registry crates-io --locked >/dev/null 2>&1; then
            echo "${crate_name} ${crate_version} is visible in the crates.io registry"
            visible=1
            break
        fi
        if ((attempt < attempts)); then
            echo "waiting for ${crate_name} ${crate_version}: attempt ${attempt}/${attempts}"
            sleep "${delay_seconds}"
        fi
    done
    if ((visible == 0)); then
        echo "${crate_name} ${crate_version} did not propagate after ${attempts} attempts" >&2
        exit 1
    fi
done
