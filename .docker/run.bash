#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" &>/dev/null && pwd)"
REPOSITORY_DIR="$(dirname "${SCRIPT_DIR}")"

## Configuration
# Default Docker Hub user and repository name (used if inferred image is not available)
DEFAULT_DOCKERHUB_USER="andrejorsula"
DEFAULT_REPOSITORY_NAME="gymnasium_rs"
# Flags for running the container. Host network/IPC are opt-in because this is
# a trusted-development helper, not a release runner.
if [[ -v DOCKER_RUN_OPTS ]]; then
    read -r -a DOCKER_RUN_OPTIONS <<< "${DOCKER_RUN_OPTS}"
else
    DOCKER_RUN_OPTIONS=(--interactive --tty --rm)
fi
if [[ "${ENABLE_HOST_NETWORK:-false}" == true ]]; then
    DOCKER_RUN_OPTIONS+=(--network host)
fi
if [[ "${ENABLE_HOST_IPC:-false}" == true ]]; then
    DOCKER_RUN_OPTIONS+=(--ipc host)
fi
# Flags for enabling GPU and GUI (X11) inside the container. Both are opt-in.
ENABLE_GPU="${ENABLE_GPU:-false}"
ENABLE_GUI="${ENABLE_GUI:-false}"
# List of volumes to mount (can be updated by passing -v HOST_DIR:DOCKER_DIR:OPTIONS)
CUSTOM_VOLUMES=(
    "/etc/localtime:/etc/localtime:ro"
)
# List of environment variables to set (can be updated by passing -e ENV=VALUE)
CUSTOM_ENVS=(
)

## Docker runs as the invoking user by default. Root access is an explicit opt-in.
DOCKER_USE_SUDO="${DOCKER_USE_SUDO:-false}"
case "${DOCKER_USE_SUDO,,}" in
    true) DOCKER_COMMAND=(sudo docker) ;;
    false) DOCKER_COMMAND=(docker) ;;
    *)
        echo >&2 "ERROR: DOCKER_USE_SUDO must be true or false"
        exit 2
        ;;
esac

## Determine the name of the image to run (automatically inferred from the current user and repository, or using the default if not available)
# Get the current Docker Hub user or use the default
DOCKERHUB_USER="$("${DOCKER_COMMAND[@]}" info 2>/dev/null | sed '/Username:/!d;s/.* //')"
DOCKERHUB_USER="${DOCKERHUB_USER:-${DEFAULT_DOCKERHUB_USER}}"
# Get the name of the repository (directory) or use the default
if [[ -f "${REPOSITORY_DIR}/Dockerfile" ]]; then
    REPOSITORY_NAME="$(basename "${REPOSITORY_DIR}")"
else
    REPOSITORY_NAME="${REPOSITORY_NAME:-${DEFAULT_REPOSITORY_NAME}}"
fi
# Combine the user and repository name to form the image name
IMAGE_NAME="${IMAGE_NAME:-"${DOCKERHUB_USER}/${REPOSITORY_NAME}"}"
# Keep the inferred image if it exists either locally or on Docker Hub; use the
# default image only when it is missing from both (policy and truth-table test:
# .docker/image_resolution.bash and .docker/test_image_resolution.bash)
# shellcheck source=image_resolution.bash
source "${SCRIPT_DIR}/image_resolution.bash"
LOCAL_IMAGE_EXISTS="false"
if [[ -n $("${DOCKER_COMMAND[@]}" images -q "${IMAGE_NAME}" 2>/dev/null) ]]; then
    LOCAL_IMAGE_EXISTS="true"
fi
REMOTE_IMAGE_EXISTS="false"
if [[ -n "$(curl -fsSL "https://registry.hub.docker.com/v2/repositories/${IMAGE_NAME}" 2>/dev/null)" ]]; then
    REMOTE_IMAGE_EXISTS="true"
fi
IMAGE_NAME="$(resolve_image_name "${IMAGE_NAME}" "${DOCKERHUB_USER}/${DEFAULT_REPOSITORY_NAME}" "${LOCAL_IMAGE_EXISTS}" "${REMOTE_IMAGE_EXISTS}")"

## Use the provided container name or generate a unique one
if [[ -z "${CONTAINER_NAME:-}" ]]; then
    # Select the container name based on the image name
    CONTAINER_NAME="${IMAGE_NAME##*/}"
    # If the container name is already in use, append a unique (incremental) numerical suffix
    if "${DOCKER_COMMAND[@]}" container list --all --format '{{.Names}}' | grep -Fqi -- "${CONTAINER_NAME}"; then
        CONTAINER_NAME="${CONTAINER_NAME}1"
        while "${DOCKER_COMMAND[@]}" container list --all --format '{{.Names}}' | grep -Fqi -- "${CONTAINER_NAME}"; do
            CONTAINER_NAME="${CONTAINER_NAME%?}$((${CONTAINER_NAME: -1} + 1))"
        done
    fi
fi
DOCKER_RUN_OPTIONS=(--name "${CONTAINER_NAME}" "${DOCKER_RUN_OPTIONS[@]}")

## Parse volumes and environment variables
while getopts ":v:e:" opt; do
    case "${opt}" in
        v) CUSTOM_VOLUMES+=("${OPTARG}") ;;
        e) CUSTOM_ENVS+=("${OPTARG}") ;;
        *)
            echo >&2 "Usage: ${0} [-v HOST_DIR:DOCKER_DIR:OPTIONS] [-e ENV=VALUE] [TAG] [CMD]"
            exit 2
            ;;
    esac
done
shift "$((OPTIND - 1))"

## Parse TAG and CMD positional arguments
CMD=()
if (( $# > 0 )); then
    if [[ $("${DOCKER_COMMAND[@]}" images --format '{{.Tag}}' "${IMAGE_NAME}") =~ (^|[[:space:]])${1}($|[[:space:]]) || $(curl -fsSL "https://registry.hub.docker.com/v2/repositories/${IMAGE_NAME}/tags" 2>/dev/null | grep -Poe '(?<=(\"name\":\")).*?(?=\")') =~ (^|[[:space:]])${1}($|[[:space:]]) ]]; then
        # Use the first argument as a tag is such tag exists either locally or on the remote registry
        IMAGE_NAME="${IMAGE_NAME}:${1}"
        CMD=("${@:2}")
    else
        CMD=("$@")
    fi
fi

## GPU
GPU_ARGS=()
GPU_ENVS=()
if [[ "${ENABLE_GPU,,}" = true ]]; then
    check_nvidia_gpu() {
        if [[ -n "${ENABLE_GPU_FORCE_NVIDIA:-}" ]]; then
            if [[ "${ENABLE_GPU_FORCE_NVIDIA,,}" = true ]]; then
                echo "INFO: NVIDIA GPU is force-enabled via \`ENABLE_GPU_FORCE_NVIDIA=true\`."
                return 0 # NVIDIA GPU is force-enabled
            else
                echo "INFO: NVIDIA GPU is force-disabled via \`ENABLE_GPU_FORCE_NVIDIA=false\`."
                return 1 # NVIDIA GPU is force-disabled
            fi
        elif ! lshw -C display 2>/dev/null | grep -qi "vendor.*nvidia"; then
            return 1 # NVIDIA GPU is not present
        elif ! command -v nvidia-smi >/dev/null 2>&1; then
            echo >&2 -e "\e[33mWARNING: NVIDIA GPU is detected, but its functionality cannot be verified. This container will not be able to use the GPU. Please install nvidia-utils on the host system or force-enable NVIDIA GPU via \`ENABLE_GPU_FORCE_NVIDIA=true\` environment variable.\e[0m"
            return 1 # NVIDIA GPU is present but nvidia-utils not installed
        elif ! nvidia-smi -L &>/dev/null; then
            echo >&2 -e "\e[33mWARNING: NVIDIA GPU is detected, but it does not seem to be working properly. This container will not be able to use the GPU. Please ensure the NVIDIA drivers are properly installed on the host system.\e[0m"
            return 1 # NVIDIA GPU is present but is not working properly
        else
            return 0 # NVIDIA GPU is present and appears to be working
        fi
    }
    if check_nvidia_gpu; then
        # Enable GPU either via NVIDIA Container Toolkit or NVIDIA Docker (depending on Docker version)
        DOCKER_VERSION="$("${DOCKER_COMMAND[@]}" version --format '{{.Server.Version}}')"
        MIN_VERSION_FOR_TOOLKIT="19.3"
        if [ "$(printf '%s\n' "${MIN_VERSION_FOR_TOOLKIT}" "${DOCKER_VERSION}" | sort -V | head -n1)" = "$MIN_VERSION_FOR_TOOLKIT" ]; then
            GPU_ARGS=(--gpus all)
        else
            GPU_ARGS=(--runtime nvidia)
        fi
        GPU_ENVS=(
            NVIDIA_VISIBLE_DEVICES="all"
            NVIDIA_DRIVER_CAPABILITIES="all"
        )
    elif [[ $(getent group video) ]]; then
        GPU_ARGS=(--device=/dev/dri:/dev/dri --group-add video)
    else
        GPU_ARGS=(--device=/dev/dri:/dev/dri)
    fi
fi

## GUI
GUI_VOLUMES=()
GUI_ENVS=()
if [[ "${ENABLE_GUI,,}" = true ]]; then
    # To enable GUI, make sure processes in the container can connect to the x server
    XAUTH="${TMPDIR:-"/tmp"}/xauth_docker_${REPOSITORY_NAME}"
    touch "${XAUTH}"
    chmod a+r "${XAUTH}"
    XAUTH_LIST=$(xauth nlist "${DISPLAY:?DISPLAY is required when ENABLE_GUI=true}")
    if [ -n "${XAUTH_LIST}" ]; then
        echo "${XAUTH_LIST}" | sed -e 's/^..../ffff/' | xauth -f "${XAUTH}" nmerge -
    fi
    # GUI-enabling volumes
    GUI_VOLUMES=(
        "${XAUTH}:${XAUTH}"
        "/tmp/.X11-unix:/tmp/.X11-unix"
        "/dev/input:/dev/input"
    )
    # GUI-enabling environment variables
    GUI_ENVS=(
        DISPLAY="${DISPLAY}"
        XAUTHORITY="${XAUTH}"
    )
fi

## Run the container
DOCKER_RUN_CMD=(
    "${DOCKER_COMMAND[@]}" run
    "${DOCKER_RUN_OPTIONS[@]}"
    "${GPU_ARGS[@]}"
)
for env_value in "${GPU_ENVS[@]}" "${GUI_ENVS[@]}" "${CUSTOM_ENVS[@]}"; do
    DOCKER_RUN_CMD+=(--env "${env_value}")
done
for volume in "${GUI_VOLUMES[@]}" "${CUSTOM_VOLUMES[@]}"; do
    DOCKER_RUN_CMD+=(--volume "${volume}")
done
DOCKER_RUN_CMD+=(
    "${IMAGE_NAME}"
    "${CMD[@]}"
)
printf '\033[1;90m'
printf '%q ' "${DOCKER_RUN_CMD[@]}"
printf '\033[0m\n'
exec "${DOCKER_RUN_CMD[@]}"
