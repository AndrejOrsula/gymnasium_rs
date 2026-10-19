# Image-resolution policy for the gymnasium_rs Docker helper scripts.
#
# Policy ("local or remote"): keep the inferred image name when the image
# exists locally OR remotely; use the default image only when the inferred
# image is known to be missing from both. The policy fails closed: when a probe
# could not answer (the Docker daemon or the registry failed) and its answer
# would decide the outcome, no image is chosen. The truth table and the probe
# classification are exercised by .docker/test_image_resolution.bash, which CI
# runs on every push.
#
# The same rule decides whether the launcher's first positional argument is an
# image tag: it is a tag when IMAGE:TAG exists locally OR remotely, it starts the
# container command when it cannot be a tag or is known to be missing from both,
# and an unknown probe that would decide this stops the launcher.
#
# Probe results are "true" (present), "false" (absent: an empty local listing
# or an HTTP 404 from the registry) or "unknown" (a failing Docker command, a
# curl transport error, or any other HTTP status).
#
# This file is a sourceable library (no shebang); .docker/run.bash sources it.

# classify_local_probe EXIT_STATUS OUTPUT
# Prints the probe result of `docker images -q IMAGE`.
classify_local_probe() {
    local status="${1}"
    local output="${2}"
    if [[ "${status}" != "0" ]]; then
        echo "unknown"
    elif [[ -n "${output}" ]]; then
        echo "true"
    else
        echo "false"
    fi
}

# classify_remote_probe CURL_EXIT_STATUS HTTP_STATUS
# Prints the probe result of a registry request: only 200 means present and only
# 404 means absent; transport errors and every other status are unknown.
classify_remote_probe() {
    local status="${1}"
    local http_status="${2}"
    if [[ "${status}" != "0" ]]; then
        echo "unknown"
    elif [[ "${http_status}" == "200" ]]; then
        echo "true"
    elif [[ "${http_status}" == "404" ]]; then
        echo "false"
    else
        echo "unknown"
    fi
}

# probe_local_image IMAGE DOCKER_COMMAND...
# Prints whether IMAGE exists in the local Docker image store.
probe_local_image() {
    local image="${1}"
    shift
    local output
    local status="0"
    output="$("$@" images -q "${image}" 2>/dev/null)" || status="$?"
    classify_local_probe "${status}" "${output}"
}

# probe_registry URL
# Prints whether the Docker Hub resource at URL exists.
probe_registry() {
    local url="${1}"
    local http_status
    local status="0"
    http_status="$(curl -sSL --max-time 30 -o /dev/null -w '%{http_code}' "${url}" 2>/dev/null)" || status="$?"
    classify_remote_probe "${status}" "${http_status}"
}

# probe_remote_image IMAGE
# Prints whether IMAGE exists on Docker Hub.
probe_remote_image() {
    probe_registry "https://registry.hub.docker.com/v2/repositories/${1}"
}

# probe_remote_tag IMAGE TAG
# Prints whether IMAGE:TAG exists on Docker Hub. The single-tag endpoint answers
# 404 for a missing tag, so no paginated tag listing is read.
probe_remote_tag() {
    probe_registry "https://registry.hub.docker.com/v2/repositories/${1}/tags/${2}"
}

# is_docker_tag ARGUMENT
# Succeeds when ARGUMENT matches Docker's tag grammar: up to 128 letters, digits,
# underscores, periods and dashes, not starting with a period or a dash. Only
# such an argument is probed, so a command such as `/bin/sh` never reaches the
# registry and no argument is spliced into a probe URL unchecked.
is_docker_tag() {
    [[ "${1}" =~ ^[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}$ ]]
}

# resolve_image_name INFERRED_IMAGE DEFAULT_IMAGE LOCAL_EXISTS REMOTE_EXISTS
# Prints the image name to use. LOCAL_EXISTS/REMOTE_EXISTS are the
# "true"/"false"/"unknown" probe results for the inferred image; any other
# value counts as "unknown". When the result depends on an unknown probe, prints
# an error to stderr, prints nothing to stdout and returns 1.
resolve_image_name() {
    local inferred="${1}"
    local default="${2}"
    local local_exists="${3}"
    local remote_exists="${4}"
    if [[ "${local_exists}" == "true" || "${remote_exists}" == "true" ]]; then
        echo "${inferred}"
    elif [[ "${local_exists}" == "false" && "${remote_exists}" == "false" ]]; then
        echo "${default}"
    else
        echo >&2 "ERROR: Cannot tell whether image ${inferred} exists (local probe: ${local_exists}, registry probe: ${remote_exists}); refusing to fall back to ${default}. Check the Docker daemon and registry access, then retry."
        return 1
    fi
}

# resolve_tag_argument IMAGE ARGUMENT LOCAL_EXISTS REMOTE_EXISTS
# Prints "tag" when ARGUMENT names a tag of IMAGE and "command" when it starts
# the container command. LOCAL_EXISTS/REMOTE_EXISTS are the "true"/"false"/
# "unknown" probe results for IMAGE:ARGUMENT; any other value counts as
# "unknown". When the result depends on an unknown probe, prints an error to
# stderr, prints nothing to stdout and returns 1.
resolve_tag_argument() {
    local image="${1}"
    local argument="${2}"
    local local_exists="${3}"
    local remote_exists="${4}"
    if [[ "${local_exists}" == "true" || "${remote_exists}" == "true" ]]; then
        echo "tag"
    elif [[ "${local_exists}" == "false" && "${remote_exists}" == "false" ]]; then
        echo "command"
    else
        echo >&2 "ERROR: Cannot tell whether ${argument} is a tag of image ${image} (local probe: ${local_exists}, registry probe: ${remote_exists}); refusing to guess between ${image}:${argument} and running ${argument} as the command. Check the Docker daemon and registry access and retry, or put -- before a command."
        return 1
    fi
}
