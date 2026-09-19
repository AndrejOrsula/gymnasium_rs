#!/usr/bin/env bash
set -euo pipefail

# This helper changes the host and therefore never elevates implicitly. The
# Docker convenience script is fetched at an audited upstream commit and
# checked before it is run; do not replace the commit with a moving tag.
if [[ "${DOCKER_INSTALL_ALLOW_SUDO:-false}" != true ]]; then
    echo >&2 "ERROR: set DOCKER_INSTALL_ALLOW_SUDO=true to authorize host package and service changes"
    exit 2
fi

readonly DOCKER_INSTALL_COMMIT="2b32480025b223ebfddae9a3a8bef09027680f53"
readonly DOCKER_INSTALL_SHA256="fefa50ccd50efb42f438b506fc3a88574118f314aaf2a7cd5b6e1ffb1bffcf26"
readonly DOCKER_INSTALL_URL="https://raw.githubusercontent.com/docker/docker-install/${DOCKER_INSTALL_COMMIT}/install.sh"
readonly NVIDIA_REPO_COMMIT="69f4ab797b0c6df3892f9136f7c734dac72d67fe"
readonly NVIDIA_GPG_SHA256="c880576d6cf75a48e5027a871bac70fd0421ab07d2b55f30877b21f1c87959c9"
readonly NVIDIA_DEB_REPO_SHA256="bc6cb10d15243cfcf5c1506c46d7fed4037ce16f84a3f592482cb4ac874c528f"
readonly NVIDIA_RPM_REPO_SHA256="586fe78bf404b11e32268e4b5f619a60f1ee5f3275d29532c49e30b2a4cca6fc"
readonly SUDO=(sudo)

INSTALLER_FILE="$(mktemp)"
NVIDIA_GPG_FILE="$(mktemp)"
NVIDIA_DEB_REPO_FILE="$(mktemp)"
NVIDIA_RPM_REPO_FILE="$(mktemp)"
cleanup() {
    rm -f "${INSTALLER_FILE}" "${NVIDIA_GPG_FILE}" "${NVIDIA_DEB_REPO_FILE}" "${NVIDIA_RPM_REPO_FILE}"
}
trap cleanup EXIT

## Install curl if missing
if ! command -v curl >/dev/null 2>&1; then
    if command -v apt-get >/dev/null 2>&1; then
        "${SUDO[@]}" apt-get install -y curl
    elif command -v dnf >/dev/null 2>&1; then
        "${SUDO[@]}" dnf install -y curl
    elif command -v yum >/dev/null 2>&1; then
        "${SUDO[@]}" yum install -y curl
    else
        echo >&2 "ERROR: curl is missing and no supported package manager is available"
        exit 1
    fi
fi

## Install Docker via the reviewed, content-pinned convenience script.
curl --fail --silent --show-error --location --output "${INSTALLER_FILE}" "${DOCKER_INSTALL_URL}"
printf '%s  %s\n' "${DOCKER_INSTALL_SHA256}" "${INSTALLER_FILE}" | sha256sum --check --status -
"${SUDO[@]}" bash "${INSTALLER_FILE}"
"${SUDO[@]}" systemctl enable --now docker

## (Optional) Install support for NVIDIA if an NVIDIA GPU is detected and the installation is requested
check_nvidia_gpu() {
    if ! lshw -C display 2>/dev/null | grep -qi "vendor.*nvidia"; then
        return 1 # NVIDIA GPU is not present
    elif ! command -v nvidia-smi >/dev/null 2>&1; then
        return 1 # NVIDIA GPU is present but nvidia-utils not installed
    elif ! nvidia-smi -L &>/dev/null; then
        return 1 # NVIDIA GPU is present but is not working properly
    else
        return 0 # NVIDIA GPU is present and appears to be working
    fi
}
configure_nvidia_apt_repository() {
    fetch_verified "https://raw.githubusercontent.com/NVIDIA/libnvidia-container/${NVIDIA_REPO_COMMIT}/gpgkey" \
        "${NVIDIA_GPG_SHA256}" "${NVIDIA_GPG_FILE}"
    "${SUDO[@]}" gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg < "${NVIDIA_GPG_FILE}"
    fetch_verified \
        "https://raw.githubusercontent.com/NVIDIA/libnvidia-container/${NVIDIA_REPO_COMMIT}/stable/deb/nvidia-container-toolkit.list" \
        "${NVIDIA_DEB_REPO_SHA256}" "${NVIDIA_DEB_REPO_FILE}"
    sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
        < "${NVIDIA_DEB_REPO_FILE}" |
    "${SUDO[@]}" tee /etc/apt/sources.list.d/nvidia-container-toolkit.list >/dev/null
    "${SUDO[@]}" apt-get update
}
fetch_verified() {
    local url="${1:?URL required}"
    local expected_sha256="${2:?SHA-256 required}"
    local output="${3:?output path required}"
    curl --fail --silent --show-error --location --output "${output}" "${url}"
    printf '%s  %s\n' "${expected_sha256}" "${output}" | sha256sum --check --status -
}
if check_nvidia_gpu; then
    echo -e "INFO: NVIDIA GPU detected."
    DOCKER_VERSION="$("${SUDO[@]}" docker version --format '{{.Server.Version}}' 2>/dev/null)"
    MIN_VERSION_FOR_TOOLKIT="19.3"
    if [ "$(printf '%s\n' "${MIN_VERSION_FOR_TOOLKIT}" "${DOCKER_VERSION}" | sort -V | head -n1)" = "$MIN_VERSION_FOR_TOOLKIT" ]; then
        if ! command -v nvidia-container-toolkit >/dev/null 2>&1; then
            while true; do
                read -erp "Do you want to install NVIDIA Container Toolkit? [Y/n]: " INSTALL_NVIDIA_CONTAINER_TOOLKIT
                case "${INSTALL_NVIDIA_CONTAINER_TOOLKIT,,}" in
                    "" | y | yes)
                        INSTALL_NVIDIA_CONTAINER_TOOLKIT=true
                        break
                        ;;
                    n | no)
                        INSTALL_NVIDIA_CONTAINER_TOOLKIT=false
                        break
                        ;;
                esac
            done
            if [[ "${INSTALL_NVIDIA_CONTAINER_TOOLKIT}" = true ]]; then
                if command -v apt-get >/dev/null 2>&1; then
                    configure_nvidia_apt_repository
                    "${SUDO[@]}" apt-get install -y nvidia-container-toolkit
                elif command -v yum >/dev/null 2>&1; then
                    fetch_verified \
                        "https://raw.githubusercontent.com/NVIDIA/libnvidia-container/${NVIDIA_REPO_COMMIT}/stable/rpm/nvidia-container-toolkit.repo" \
                        "${NVIDIA_RPM_REPO_SHA256}" "${NVIDIA_RPM_REPO_FILE}"
                    "${SUDO[@]}" tee /etc/yum.repos.d/nvidia-container-toolkit.repo < "${NVIDIA_RPM_REPO_FILE}" >/dev/null
                    "${SUDO[@]}" yum install -y nvidia-container-toolkit
                else
                    echo >&2 -e "\033[1;31mERROR: Supported package manager not found. Please install nvidia-container-toolkit manually.\033[0m"
                fi
                "${SUDO[@]}" systemctl restart --now docker
            fi
        else
            echo -e "INFO: NVIDIA Container Toolkit is already installed."
        fi
    else
        if ! command -v nvidia-docker >/dev/null 2>&1; then
            while true; do
                read -erp "Do you want to install NVIDIA Docker [Y/n]: " INSTALL_NVIDIA_DOCKER
                case "${INSTALL_NVIDIA_DOCKER,,}" in
                    "" | y | yes)
                        INSTALL_NVIDIA_DOCKER=true
                        break
                        ;;
                    n | no)
                        INSTALL_NVIDIA_DOCKER=false
                        break
                        ;;
                esac
            done
            if [[ "${INSTALL_NVIDIA_DOCKER}" = true ]]; then
                if command -v apt-get >/dev/null 2>&1; then
                    configure_nvidia_apt_repository
                    "${SUDO[@]}" apt-get install -y nvidia-docker2
                else
                    echo >&2 -e "\033[1;31mERROR: Supported package manager not found. Please install nvidia-docker2 manually.\033[0m"
                fi
                "${SUDO[@]}" systemctl restart --now docker
            fi
        else
            echo -e "INFO: NVIDIA Docker is already installed."
        fi
    fi
fi

CURRENT_USER="${USER:?USER must be set}"
if [[ $(grep /etc/group -e "docker") != *"${CURRENT_USER}"* ]]; then
    [ -z "${PS1:-}" ]
    ## (Optional) Add user to docker group
    while true; do
        read -erp "Do you want to add the current user ${CURRENT_USER} to the docker group? [Y/n]: " ADD_USER_TO_DOCKER_GROUP
        case "${ADD_USER_TO_DOCKER_GROUP,,}" in
            "" | y | yes)
                ADD_USER_TO_DOCKER_GROUP=true
                break
                ;;
            n | no)
                ADD_USER_TO_DOCKER_GROUP=false
                break
                ;;
        esac
    done
    if [[ "${ADD_USER_TO_DOCKER_GROUP}" = true ]]; then
        "${SUDO[@]}" groupadd -f docker
        "${SUDO[@]}" usermod -aG docker "${CURRENT_USER}"
        echo -e "INFO: The current user ${CURRENT_USER} was added to the docker group. Please log out and log back in to apply the changes. Alternatively, run the following command to apply the changes in each new shell until you log out:\n\n\tnewgrp docker\n"
    fi
else
    echo -e "INFO: The current user ${CURRENT_USER} is already in the docker group."
fi
