#!/usr/bin/env bash
set -euo pipefail

readonly crate_name="${1:?usage: wait-for-crate.sh CRATE_NAME [ATTEMPTS] [DELAY_SECONDS]}"
readonly attempts="${2:-30}"
readonly delay_seconds="${3:-10}"

if ! [[ "${attempts}" =~ ^[1-9][0-9]*$ ]]; then
    echo "attempts must be a positive integer, got: ${attempts}" >&2
    exit 2
fi
if ! [[ "${delay_seconds}" =~ ^[0-9]+$ ]]; then
    echo "delay seconds must be a non-negative integer, got: ${delay_seconds}" >&2
    exit 2
fi

crate_version="$(
    cargo metadata --locked --no-deps --format-version 1 |
    jq -er --arg name "${crate_name}" '.packages[] | select(.name == $name) | .version'
)"
readonly crate_version

for ((attempt = 1; attempt <= attempts; attempt++)); do
    if cargo info "${crate_name}@${crate_version}" --registry crates-io --locked >/dev/null 2>&1; then
        echo "${crate_name} ${crate_version} is visible in the crates.io registry"
        exit 0
    fi

    if ((attempt < attempts)); then
        echo "waiting for ${crate_name} ${crate_version}: attempt ${attempt}/${attempts}"
        sleep "${delay_seconds}"
    fi
done

echo "${crate_name} ${crate_version} did not propagate after ${attempts} attempts" >&2
exit 1
