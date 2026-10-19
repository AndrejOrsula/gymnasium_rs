#!/usr/bin/env bash
## Tests for the fail-closed "local or remote" image-resolution policy in
## .docker/image_resolution.bash and its use by .docker/run.bash: the image and
## tag truth tables, the tag grammar, the probe classification (a 404 or an
## empty listing is absence; a daemon, transport or other HTTP failure is
## unknown), and launcher runs with stand-in docker and curl commands. No Docker
## daemon or network is used.
## Run directly: bash .docker/test_image_resolution.bash
set -eu

SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" &>/dev/null && pwd)"
# shellcheck source=image_resolution.bash
source "${SCRIPT_DIR}/image_resolution.bash"

INFERRED="someuser/gymnasium_rs_fork"
DEFAULT="andrejorsula/gymnasium_rs"
REGISTRY_URL="https://registry.hub.docker.com/v2/repositories/${INFERRED}"
TAG_URL="${REGISTRY_URL}/tags/v1"
FAILURES="0"
ROWS="0"

pass() {
    ROWS="$((ROWS + 1))"
    echo "ok   ${1}"
}

fail() {
    ROWS="$((ROWS + 1))"
    FAILURES="$((FAILURES + 1))"
    echo "FAIL ${1}"
}

## resolve_image_name: EXPECTED is an image name, or "refuse" for a failure
## that prints nothing on stdout.
assert_resolves() {
    local local_exists="${1}"
    local remote_exists="${2}"
    local expected="${3}"
    local actual
    local status="0"
    local row="local=${local_exists} remote=${remote_exists}"
    actual="$(resolve_image_name "${INFERRED}" "${DEFAULT}" "${local_exists}" "${remote_exists}" 2>/dev/null)" || status="$?"
    if [[ "${expected}" == "refuse" ]]; then
        if [[ "${status}" != "0" && -z "${actual}" ]]; then
            pass "${row} -> refused"
        else
            fail "${row} -> '${actual}' (status ${status}, expected a refusal)"
        fi
    elif [[ "${status}" == "0" && "${actual}" == "${expected}" ]]; then
        pass "${row} -> ${actual}"
    else
        fail "${row} -> '${actual}' (status ${status}, expected ${expected})"
    fi
}

assert_equals() {
    local description="${1}"
    local actual="${2}"
    local expected="${3}"
    if [[ "${actual}" == "${expected}" ]]; then
        pass "${description} -> ${actual}"
    else
        fail "${description} -> ${actual} (expected ${expected})"
    fi
}

## Policy truth table: the inferred image is kept when it exists locally OR
## remotely; the default image is used only when it is known to be missing from
## both; an unknown probe that would decide the outcome is a refusal.
assert_resolves "true" "true" "${INFERRED}"
assert_resolves "true" "false" "${INFERRED}"
assert_resolves "false" "true" "${INFERRED}"
assert_resolves "false" "false" "${DEFAULT}"
assert_resolves "true" "unknown" "${INFERRED}"
assert_resolves "unknown" "true" "${INFERRED}"
assert_resolves "false" "unknown" "refuse"
assert_resolves "unknown" "false" "refuse"
assert_resolves "unknown" "unknown" "refuse"
assert_resolves "" "false" "refuse"
assert_resolves "false" "yes" "refuse"

## resolve_tag_argument: EXPECTED is "tag", "command", or "refuse" for a failure
## that prints nothing on stdout.
assert_tag_resolves() {
    local local_exists="${1}"
    local remote_exists="${2}"
    local expected="${3}"
    local actual
    local status="0"
    local row="tag local=${local_exists} remote=${remote_exists}"
    actual="$(resolve_tag_argument "${INFERRED}" "v1" "${local_exists}" "${remote_exists}" 2>/dev/null)" || status="$?"
    if [[ "${expected}" == "refuse" ]]; then
        if [[ "${status}" != "0" && -z "${actual}" ]]; then
            pass "${row} -> refused"
        else
            fail "${row} -> '${actual}' (status ${status}, expected a refusal)"
        fi
    elif [[ "${status}" == "0" && "${actual}" == "${expected}" ]]; then
        pass "${row} -> ${actual}"
    else
        fail "${row} -> '${actual}' (status ${status}, expected ${expected})"
    fi
}

## Tag truth table: the first argument is a tag when IMAGE:TAG exists locally OR
## remotely, starts the command only when the tag is known to be missing from
## both, and an unknown probe that would decide this is a refusal.
assert_tag_resolves "true" "true" "tag"
assert_tag_resolves "true" "false" "tag"
assert_tag_resolves "false" "true" "tag"
assert_tag_resolves "false" "false" "command"
assert_tag_resolves "true" "unknown" "tag"
assert_tag_resolves "unknown" "true" "tag"
assert_tag_resolves "false" "unknown" "refuse"
assert_tag_resolves "unknown" "false" "refuse"
assert_tag_resolves "unknown" "unknown" "refuse"
assert_tag_resolves "" "false" "refuse"
assert_tag_resolves "false" "yes" "refuse"

## Tag grammar: only an argument that can be a Docker tag is probed.
assert_tag_grammar() {
    local argument="${1}"
    local expected="${2}"
    local actual="no"
    if is_docker_tag "${argument}"; then
        actual="yes"
    fi
    assert_equals "is_docker_tag '${argument}'" "${actual}" "${expected}"
}
LONGEST_TAG="$(printf 'a%.0s' {1..128})"
assert_tag_grammar "latest" "yes"
assert_tag_grammar "v1.2.3-rc_1" "yes"
assert_tag_grammar "_private" "yes"
assert_tag_grammar "bash" "yes"
assert_tag_grammar "${LONGEST_TAG}" "yes"
assert_tag_grammar "${LONGEST_TAG}a" "no"
assert_tag_grammar "" "no"
assert_tag_grammar "-v" "no"
assert_tag_grammar ".hidden" "no"
assert_tag_grammar "/bin/sh" "no"
assert_tag_grammar "../v1" "no"
assert_tag_grammar "v1?page=2" "no"
assert_tag_grammar "name:tag" "no"
assert_tag_grammar "two words" "no"

## Probe classification.
assert_equals "local exit=0 output=id" "$(classify_local_probe 0 "0123456789ab")" "true"
assert_equals "local exit=0 output=empty" "$(classify_local_probe 0 "")" "false"
assert_equals "local exit=1 output=empty" "$(classify_local_probe 1 "")" "unknown"
assert_equals "local exit=1 output=id" "$(classify_local_probe 1 "0123456789ab")" "unknown"
assert_equals "remote exit=0 http=200" "$(classify_remote_probe 0 200)" "true"
assert_equals "remote exit=0 http=404" "$(classify_remote_probe 0 404)" "false"
assert_equals "remote exit=0 http=429" "$(classify_remote_probe 0 429)" "unknown"
assert_equals "remote exit=0 http=503" "$(classify_remote_probe 0 503)" "unknown"
assert_equals "remote exit=0 http=empty" "$(classify_remote_probe 0 "")" "unknown"
assert_equals "remote exit=6 http=000" "$(classify_remote_probe 6 000)" "unknown"
assert_equals "remote exit=28 http=200" "$(classify_remote_probe 28 200)" "unknown"

## Probe functions with stand-in commands (shell functions shadow the binaries).
## Each stand-in answers only the exact query the probe must make.
STUB_DOCKER_REFERENCE="${INFERRED}"
STUB_DOCKER_STATUS="0"
STUB_DOCKER_OUTPUT=""
# Invoked through probe_local_image's command arguments.
# shellcheck disable=SC2329
stub_docker() {
    if [[ "${*}" != "images -q ${STUB_DOCKER_REFERENCE}" ]]; then
        return 2
    fi
    printf '%s' "${STUB_DOCKER_OUTPUT}"
    return "${STUB_DOCKER_STATUS}"
}
STUB_CURL_URL="${REGISTRY_URL}"
STUB_CURL_STATUS="0"
STUB_CURL_HTTP=""
# Invoked by probe_remote_image and probe_remote_tag in place of the curl binary.
# shellcheck disable=SC2329
curl() {
    if [[ "${*: -1}" != "${STUB_CURL_URL}" ]]; then
        return 2
    fi
    printf '%s' "${STUB_CURL_HTTP}"
    return "${STUB_CURL_STATUS}"
}
STUB_DOCKER_STATUS="0" STUB_DOCKER_OUTPUT="0123456789ab"
assert_equals "probe_local_image present" "$(probe_local_image "${INFERRED}" stub_docker)" "true"
STUB_DOCKER_STATUS="0" STUB_DOCKER_OUTPUT=""
assert_equals "probe_local_image absent" "$(probe_local_image "${INFERRED}" stub_docker)" "false"
STUB_DOCKER_STATUS="1" STUB_DOCKER_OUTPUT=""
assert_equals "probe_local_image daemon failure" "$(probe_local_image "${INFERRED}" stub_docker)" "unknown"
STUB_CURL_STATUS="0" STUB_CURL_HTTP="200"
assert_equals "probe_remote_image 200" "$(probe_remote_image "${INFERRED}")" "true"
STUB_CURL_STATUS="0" STUB_CURL_HTTP="404"
assert_equals "probe_remote_image 404" "$(probe_remote_image "${INFERRED}")" "false"
STUB_CURL_STATUS="0" STUB_CURL_HTTP="500"
assert_equals "probe_remote_image 500" "$(probe_remote_image "${INFERRED}")" "unknown"
STUB_CURL_STATUS="7" STUB_CURL_HTTP="000"
assert_equals "probe_remote_image connection failure" "$(probe_remote_image "${INFERRED}")" "unknown"
STUB_DOCKER_REFERENCE="${INFERRED}:v1" STUB_DOCKER_STATUS="0" STUB_DOCKER_OUTPUT="0123456789ab"
assert_equals "probe_local_image tag present" "$(probe_local_image "${INFERRED}:v1" stub_docker)" "true"
STUB_DOCKER_STATUS="0" STUB_DOCKER_OUTPUT=""
assert_equals "probe_local_image tag absent" "$(probe_local_image "${INFERRED}:v1" stub_docker)" "false"
STUB_DOCKER_STATUS="1" STUB_DOCKER_OUTPUT=""
assert_equals "probe_local_image tag daemon failure" "$(probe_local_image "${INFERRED}:v1" stub_docker)" "unknown"
STUB_CURL_URL="${TAG_URL}" STUB_CURL_STATUS="0" STUB_CURL_HTTP="200"
assert_equals "probe_remote_tag 200" "$(probe_remote_tag "${INFERRED}" v1)" "true"
STUB_CURL_STATUS="0" STUB_CURL_HTTP="404"
assert_equals "probe_remote_tag 404" "$(probe_remote_tag "${INFERRED}" v1)" "false"
STUB_CURL_STATUS="0" STUB_CURL_HTTP="429"
assert_equals "probe_remote_tag 429" "$(probe_remote_tag "${INFERRED}" v1)" "unknown"
STUB_CURL_STATUS="28" STUB_CURL_HTTP="000"
assert_equals "probe_remote_tag timeout" "$(probe_remote_tag "${INFERRED}" v1)" "unknown"
unset -f curl stub_docker

## Launcher runs: .docker/run.bash with stand-in docker and curl executables.
## EXPECTED is the image passed to `docker run`, or "refuse" when the launcher
## must exit non-zero before running anything.
STUB_DIR="$(mktemp -d "${TMPDIR:-/tmp}/gymnasium-image-resolution.XXXXXX")"
trap 'rm -rf -- "${STUB_DIR}"' EXIT
mkdir "${STUB_DIR}/bin"
# `images -q IMAGE` answers STUB_IMAGES_*, `images -q IMAGE:TAG` answers
# STUB_TAG_IMAGES_*, and `run` records the image and the command, one word per
# line, after skipping the launcher's own options.
cat > "${STUB_DIR}/bin/docker" <<'STUB'
#!/usr/bin/env bash
case "${1:-}" in
    info | container) exit 0 ;;
    images)
        if [[ "${3:-}" == *:* ]]; then
            printf '%s' "${STUB_TAG_IMAGES_OUTPUT}"
            exit "${STUB_TAG_IMAGES_STATUS}"
        fi
        printf '%s' "${STUB_IMAGES_OUTPUT}"
        exit "${STUB_IMAGES_STATUS}"
        ;;
    run)
        shift
        while [[ "${1:-}" == --* ]]; do
            case "${1}" in
                --env | --name | --volume) shift 2 ;;
                *) shift ;;
            esac
        done
        printf '%s\n' "$@" > "${STUB_DIR}/run.log"
        exit 0
        ;;
    *) exit 2 ;;
esac
STUB
# Every requested URL is appended to curl.log; tag URLs answer STUB_TAG_CURL_*.
cat > "${STUB_DIR}/bin/curl" <<'STUB'
#!/usr/bin/env bash
url="${*: -1}"
printf '%s\n' "${url}" >> "${STUB_DIR}/curl.log"
if [[ "${url}" == */tags/* ]]; then
    printf '%s' "${STUB_TAG_CURL_HTTP}"
    exit "${STUB_TAG_CURL_STATUS}"
fi
printf '%s' "${STUB_CURL_HTTP}"
exit "${STUB_CURL_STATUS}"
STUB
chmod +x "${STUB_DIR}/bin/docker" "${STUB_DIR}/bin/curl"

STUB_IMAGES_STATUS="0"
STUB_IMAGES_OUTPUT=""
STUB_CURL_STATUS="0"
STUB_CURL_HTTP=""
STUB_TAG_IMAGES_STATUS="0"
STUB_TAG_IMAGES_OUTPUT=""
STUB_TAG_CURL_STATUS="0"
STUB_TAG_CURL_HTTP="404"

# run_launcher ARG...
# Runs .docker/run.bash with ARG... and the stand-ins configured by the STUB_*
# variables; sets LAUNCH_STATUS, LAUNCH_RAN (the image and command passed to
# `docker run`, joined by spaces, or "none") and LAUNCH_URLS (the requested
# URLs, one per line).
run_launcher() {
    LAUNCH_STATUS="0"
    rm -f -- "${STUB_DIR}/run.log" "${STUB_DIR}/curl.log" "${STUB_DIR}/stderr.log"
    env -i PATH="${STUB_DIR}/bin:/usr/bin:/bin" HOME="${STUB_DIR}" STUB_DIR="${STUB_DIR}" \
        STUB_IMAGES_STATUS="${STUB_IMAGES_STATUS}" STUB_IMAGES_OUTPUT="${STUB_IMAGES_OUTPUT}" \
        STUB_CURL_STATUS="${STUB_CURL_STATUS}" STUB_CURL_HTTP="${STUB_CURL_HTTP}" \
        STUB_TAG_IMAGES_STATUS="${STUB_TAG_IMAGES_STATUS}" STUB_TAG_IMAGES_OUTPUT="${STUB_TAG_IMAGES_OUTPUT}" \
        STUB_TAG_CURL_STATUS="${STUB_TAG_CURL_STATUS}" STUB_TAG_CURL_HTTP="${STUB_TAG_CURL_HTTP}" \
        IMAGE_NAME="${INFERRED}" CONTAINER_NAME="gymnasium-image-resolution-test" DOCKER_RUN_OPTS="--rm" \
        DOCKER_USE_SUDO="false" ENABLE_GPU="false" ENABLE_GUI="false" \
        bash "${SCRIPT_DIR}/run.bash" "$@" >/dev/null 2>"${STUB_DIR}/stderr.log" || LAUNCH_STATUS="$?"
    LAUNCH_RAN="none"
    if [[ -f "${STUB_DIR}/run.log" ]]; then
        LAUNCH_RAN="$(paste -sd ' ' "${STUB_DIR}/run.log")"
    fi
    LAUNCH_URLS=""
    if [[ -f "${STUB_DIR}/curl.log" ]]; then
        LAUNCH_URLS="$(cat "${STUB_DIR}/curl.log")"
    fi
}

## Image launcher runs without arguments. EXPECTED is the image passed to
## `docker run`, or "refuse" when the launcher must exit non-zero before running
## anything.
assert_launches() {
    STUB_IMAGES_STATUS="${1}"
    STUB_IMAGES_OUTPUT="${2}"
    STUB_CURL_STATUS="${3}"
    STUB_CURL_HTTP="${4}"
    local expected="${5}"
    local row="run.bash images=${STUB_IMAGES_STATUS}:'${STUB_IMAGES_OUTPUT}' curl=${STUB_CURL_STATUS}:${STUB_CURL_HTTP}"
    run_launcher
    if [[ "${LAUNCH_URLS}" != "${REGISTRY_URL}" ]]; then
        fail "${row} -> registry probe URLs '${LAUNCH_URLS}' (expected ${REGISTRY_URL})"
    elif [[ "${expected}" == "refuse" ]]; then
        if [[ "${LAUNCH_STATUS}" != "0" && "${LAUNCH_RAN}" == "none" ]] \
            && grep -Fq "refusing to fall back to ${DEFAULT}" "${STUB_DIR}/stderr.log"; then
            pass "${row} -> refused (status ${LAUNCH_STATUS})"
        else
            fail "${row} -> status ${LAUNCH_STATUS}, ran '${LAUNCH_RAN}' (expected a refusal)"
        fi
    elif [[ "${LAUNCH_STATUS}" == "0" && "${LAUNCH_RAN}" == "${expected}" ]]; then
        pass "${row} -> docker run ${expected}"
    else
        fail "${row} -> status ${LAUNCH_STATUS}, ran '${LAUNCH_RAN}' (expected ${expected})"
    fi
}

assert_launches 0 "" 0 404 "${DEFAULT}"
assert_launches 0 "" 0 200 "${INFERRED}"
assert_launches 0 "0123456789ab" 7 000 "${INFERRED}"
assert_launches 1 "" 0 200 "${INFERRED}"
assert_launches 1 "" 0 404 "refuse"
assert_launches 0 "" 6 000 "refuse"
assert_launches 0 "" 0 503 "refuse"

## Tag launcher runs on an inferred image that exists both locally and remotely.
## Arguments: TAG_IMAGES_STATUS TAG_IMAGES_OUTPUT TAG_CURL_STATUS TAG_CURL_HTTP
## EXPECTED TAG_PROBED ARG..., where EXPECTED is the image and command passed to
## `docker run` (joined by spaces) or "refuse", and TAG_PROBED is "yes" when the
## registry must be asked for exactly ${TAG_URL} and "no" when it must not be
## asked about any tag.
assert_tag_launches() {
    STUB_IMAGES_STATUS="0" STUB_IMAGES_OUTPUT="0123456789ab" STUB_CURL_STATUS="0" STUB_CURL_HTTP="200"
    STUB_TAG_IMAGES_STATUS="${1}"
    STUB_TAG_IMAGES_OUTPUT="${2}"
    STUB_TAG_CURL_STATUS="${3}"
    STUB_TAG_CURL_HTTP="${4}"
    local expected="${5}"
    local tag_probed="${6}"
    shift 6
    local row="run.bash ${*} tag-images=${STUB_TAG_IMAGES_STATUS}:'${STUB_TAG_IMAGES_OUTPUT}' tag-curl=${STUB_TAG_CURL_STATUS}:${STUB_TAG_CURL_HTTP}"
    local expected_urls="${REGISTRY_URL}"
    if [[ "${tag_probed}" == "yes" ]]; then
        expected_urls="$(printf '%s\n%s' "${REGISTRY_URL}" "${TAG_URL}")"
    fi
    run_launcher "$@"
    if [[ "${LAUNCH_URLS}" != "${expected_urls}" ]]; then
        fail "${row} -> registry probe URLs '${LAUNCH_URLS//$'\n'/ }' (expected '${expected_urls//$'\n'/ }')"
    elif [[ "${expected}" == "refuse" ]]; then
        if [[ "${LAUNCH_STATUS}" != "0" && "${LAUNCH_RAN}" == "none" ]] \
            && grep -Fq "Cannot tell whether v1 is a tag of image ${INFERRED}" "${STUB_DIR}/stderr.log"; then
            pass "${row} -> refused (status ${LAUNCH_STATUS})"
        else
            fail "${row} -> status ${LAUNCH_STATUS}, ran '${LAUNCH_RAN}' (expected a refusal)"
        fi
    elif [[ "${LAUNCH_STATUS}" == "0" && "${LAUNCH_RAN}" == "${expected}" ]]; then
        pass "${row} -> docker run ${expected}"
    else
        fail "${row} -> status ${LAUNCH_STATUS}, ran '${LAUNCH_RAN}' (expected ${expected})"
    fi
}

# A tag that only Docker Hub has, which the paginated listing could miss.
assert_tag_launches 0 "" 0 200 "${INFERRED}:v1" yes v1
assert_tag_launches 0 "0123456789ab" 0 404 "${INFERRED}:v1 echo hi" yes v1 echo hi
assert_tag_launches 0 "0123456789ab" 6 000 "${INFERRED}:v1" yes v1
# A known-absent tag is the command.
assert_tag_launches 0 "" 0 404 "${INFERRED} v1 -c true" yes v1 -c true
# Failed probes that leave the tag undecided stop the launch.
assert_tag_launches 0 "" 6 000 "refuse" yes v1
assert_tag_launches 0 "" 0 503 "refuse" yes v1 echo hi
assert_tag_launches 1 "" 0 404 "refuse" yes v1
# `--` makes every following argument the command, with no tag probe.
assert_tag_launches 0 "" 6 000 "${INFERRED} v1 echo hi" no -- v1 echo hi
assert_tag_launches 0 "" 6 000 "${INFERRED} v1" no -e A=1 -- v1
# A `--` given as an option's value does not end the options.
assert_tag_launches 0 "" 0 200 "${INFERRED}:v1" yes -e -- v1
# An argument outside the tag grammar is the command, with no tag probe.
assert_tag_launches 1 "" 6 000 "${INFERRED} /bin/sh -c true" no /bin/sh -c true

if [[ "${FAILURES}" -gt "0" ]]; then
    echo "image-resolution tests FAILED (${FAILURES} of ${ROWS} rows)"
    exit 1
fi
echo "image-resolution tests passed (${ROWS} rows)"
