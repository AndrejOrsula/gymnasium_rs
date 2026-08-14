# Image-resolution policy for the gymnasium_rs Docker helper scripts.
#
# Policy ("local or remote"): keep the inferred image name when the image
# exists locally OR remotely; use the default image only when the inferred
# image is missing from both. The truth table is exercised by
# .docker/test_image_resolution.bash, which CI runs on every push.
#
# This file is a sourceable library (no shebang); .docker/run.bash sources it.

# resolve_image_name INFERRED_IMAGE DEFAULT_IMAGE LOCAL_EXISTS REMOTE_EXISTS
# Prints the image name to use. LOCAL_EXISTS/REMOTE_EXISTS are "true"/"false"
# probe results for the inferred image.
resolve_image_name() {
    local inferred="${1}"
    local default="${2}"
    local local_exists="${3}"
    local remote_exists="${4}"
    if [[ "${local_exists}" == "true" || "${remote_exists}" == "true" ]]; then
        echo "${inferred}"
    else
        echo "${default}"
    fi
}
