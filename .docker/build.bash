#!/usr/bin/env bash
set -euo pipefail

## Configuration
# Default Docker Hub user (used if user is not logged in)
DEFAULT_DOCKERHUB_USER="andrejorsula"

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
DOCKERHUB_USER="$("${DOCKER_COMMAND[@]}" info | sed '/Username:/!d;s/.* //')"
DOCKERHUB_USER="${DOCKERHUB_USER:-${DEFAULT_DOCKERHUB_USER}}"
# Get the name of the repository (directory)
SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" &>/dev/null && pwd)"
REPOSITORY_DIR="$(dirname "${SCRIPT_DIR}")"
if [[ -f "${REPOSITORY_DIR}/Dockerfile" ]]; then
    REPOSITORY_NAME="$(basename "${REPOSITORY_DIR}")"
else
    echo >&2 -e "\033[1;31mERROR: Cannot build Docker image because \"${REPOSITORY_DIR}/Dockerfile\" does not exist.\033[0m"
    exit 1
fi
# Combine the user and repository name to form the image name
IMAGE_NAME="${DOCKERHUB_USER}/${REPOSITORY_NAME}"

## Parse TAG and forward additional build arguments
BUILD_ARGS=()
if (( $# > 0 )); then
    if [[ "${1}" != "-"* ]]; then
        IMAGE_NAME="${IMAGE_NAME}:${1}"
        BUILD_ARGS=("${@:2}")
    else
        BUILD_ARGS=("$@")
    fi
fi

## Build the image
DOCKER_BUILD_CMD=(
    "${DOCKER_COMMAND[@]}" build
    "${REPOSITORY_DIR}"
    --tag "${IMAGE_NAME}"
    "${BUILD_ARGS[@]}"
)
printf '\033[1;90m'
printf '%q ' "${DOCKER_BUILD_CMD[@]}"
printf '\033[0m\n'
exec "${DOCKER_BUILD_CMD[@]}"
