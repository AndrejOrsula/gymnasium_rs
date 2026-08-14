#!/usr/bin/env bash
## Truth-table test for the "local or remote" image-resolution policy in
## .docker/image_resolution.bash (used by .docker/run.bash).
## Run directly: bash .docker/test_image_resolution.bash
set -eu

SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" &>/dev/null && pwd)"
# shellcheck source=image_resolution.bash
source "${SCRIPT_DIR}/image_resolution.bash"

INFERRED="someuser/gymnasium_rs_fork"
DEFAULT="andrejorsula/gymnasium_rs"
FAILURES="0"

assert_resolves() {
    local local_exists="${1}"
    local remote_exists="${2}"
    local expected="${3}"
    local actual
    actual="$(resolve_image_name "${INFERRED}" "${DEFAULT}" "${local_exists}" "${remote_exists}")"
    if [[ "${actual}" == "${expected}" ]]; then
        echo "ok   local=${local_exists} remote=${remote_exists} -> ${actual}"
    else
        echo "FAIL local=${local_exists} remote=${remote_exists} -> ${actual} (expected ${expected})"
        FAILURES="$((FAILURES + 1))"
    fi
}

## Policy truth table: the inferred image is kept when it exists locally OR
## remotely; the default image is used only when it is missing from both.
assert_resolves "true" "true" "${INFERRED}"
assert_resolves "true" "false" "${INFERRED}"
assert_resolves "false" "true" "${INFERRED}"
assert_resolves "false" "false" "${DEFAULT}"

if [[ "${FAILURES}" -gt "0" ]]; then
    echo "image-resolution truth table FAILED (${FAILURES} of 4 rows)"
    exit 1
fi
echo "image-resolution truth table passed (4 rows)"
