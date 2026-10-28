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
# default image only when it is known to be missing from both, and stop when a
# failed daemon or registry probe leaves that undecided (policy and test:
# .docker/image_resolution.bash and .docker/test_image_resolution.bash)
# shellcheck source=image_resolution.bash
source "${SCRIPT_DIR}/image_resolution.bash"
LOCAL_IMAGE_EXISTS="$(probe_local_image "${IMAGE_NAME}" "${DOCKER_COMMAND[@]}")"
REMOTE_IMAGE_EXISTS="$(probe_remote_image "${IMAGE_NAME}")"
if ! RESOLVED_IMAGE_NAME="$(resolve_image_name "${IMAGE_NAME}" "${DOCKERHUB_USER}/${DEFAULT_REPOSITORY_NAME}" "${LOCAL_IMAGE_EXISTS}" "${REMOTE_IMAGE_EXISTS}")"; then
    exit 1
fi
IMAGE_NAME="${RESOLVED_IMAGE_NAME}"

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
OPTIND_AFTER_OPTIONS="${OPTIND}"
while getopts ":v:e:" opt; do
    case "${opt}" in
        v) CUSTOM_VOLUMES+=("${OPTARG}") ;;
        e) CUSTOM_ENVS+=("${OPTARG}") ;;
        *)
            echo >&2 "Usage: ${0} [-v HOST_DIR:DOCKER_DIR:OPTIONS] [-e ENV=VALUE] [TAG] [CMD...]"
            echo >&2 "       ${0} [-v HOST_DIR:DOCKER_DIR:OPTIONS] [-e ENV=VALUE] -- CMD...  (no TAG lookup)"
            exit 2
            ;;
    esac
    OPTIND_AFTER_OPTIONS="${OPTIND}"
done
# getopts consumes an end-of-options `--` silently; it is then the one word
# between the last option and OPTIND (a `--` given as an option's value is not)
END_OF_OPTIONS=false
if (( OPTIND == OPTIND_AFTER_OPTIONS + 1 )) && [[ "${*:OPTIND-1:1}" == "--" ]]; then
    END_OF_OPTIONS=true
fi
shift "$((OPTIND - 1))"

## Parse TAG and CMD positional arguments
# After `--` every argument is the command. Otherwise the first argument is a
# tag when IMAGE:TAG exists locally or on Docker Hub, starts the command when it
# cannot be a tag or is known to be missing from both, and a failed daemon or
# registry probe that leaves this undecided stops the launch (policy and test:
# .docker/image_resolution.bash and .docker/test_image_resolution.bash)
if (( $# > 0 )) && [[ "${END_OF_OPTIONS}" == false ]] && is_docker_tag "${1}"; then
    LOCAL_TAG_EXISTS="$(probe_local_image "${IMAGE_NAME}:${1}" "${DOCKER_COMMAND[@]}")"
    REMOTE_TAG_EXISTS="$(probe_remote_tag "${IMAGE_NAME}" "${1}")"
    if ! TAG_ARGUMENT="$(resolve_tag_argument "${IMAGE_NAME}" "${1}" "${LOCAL_TAG_EXISTS}" "${REMOTE_TAG_EXISTS}")"; then
        exit 1
    fi
    if [[ "${TAG_ARGUMENT}" == "tag" ]]; then
        IMAGE_NAME="${IMAGE_NAME}:${1}"
        shift
    fi
fi
CMD=("$@")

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
    if ! command -v python3 >/dev/null 2>&1 || ! python3 -c 'import sys; sys.exit(sys.version_info < (3, 10))'; then
        echo >&2 "ERROR: GUI credential supervision requires Python 3.10 or newer"
        exit 2
    fi
    # A detached container retains its file bind after host cleanup, but restart
    # needs the removed source. Reject automatic restart rather than leave a
    # long-lived host credential or silently override the caller's policy.
    for ((option_index = 0; option_index < ${#DOCKER_RUN_OPTIONS[@]}; option_index++)); do
        case "${DOCKER_RUN_OPTIONS[option_index]}" in
            --restart)
                GUI_RESTART_POLICY="${DOCKER_RUN_OPTIONS[option_index + 1]:-}"
                option_index=$((option_index + 1))
                ;;
            --restart=*)
                GUI_RESTART_POLICY="${DOCKER_RUN_OPTIONS[option_index]#--restart=}"
                ;;
                # An attached value is unambiguous, including for future options.
            --*=*) continue ;;
                --detach|--disable-content-trust|--help|--init|--interactive|--no-healthcheck|\
                    --oom-kill-disable|--privileged|--publish-all|--quiet|--read-only|--rm|\
                --sig-proxy|--tty|--use-api-socket)
                continue
                ;;
                # Docker run's value-taking options. Keep legacy aliases here too;
                # Docker remains responsible for admitting the values themselves.
                --add-host|--annotation|--attach|--blkio-weight|--blkio-weight-device|\
                    --cap-add|--cap-drop|--cgroup-parent|--cgroupns|--cidfile|--cpu-count|\
                    --cpu-percent|--cpu-period|--cpu-quota|--cpu-rt-period|--cpu-rt-runtime|\
                    --cpu-shares|--cpus|--cpuset-cpus|--cpuset-mems|--detach-keys|--device|\
                    --device-cgroup-rule|--device-read-bps|--device-read-iops|--device-write-bps|\
                    --device-write-iops|--dns|--dns-option|--dns-search|--domainname|--entrypoint|\
                    --env|--env-file|--expose|--gpus|--group-add|--health-cmd|--health-interval|\
                    --health-retries|--health-start-interval|--health-start-period|--health-timeout|\
                    --hostname|--io-maxbandwidth|--io-maxiops|--ip|--ip6|--ipc|--isolation|\
                    --kernel-memory|--label|--label-file|--link|--link-local-ip|--log-driver|\
                    --log-opt|--mac-address|--memory|--memory-reservation|--memory-swap|\
                    --memory-swappiness|--mount|--name|--net|--network|--network-alias|\
                    --oom-score-adj|--pid|--pids-limit|--platform|--publish|--pull|--runtime|\
                    --security-opt|--shm-size|--stop-signal|--stop-timeout|--storage-opt|\
                    --sysctl|--tmpfs|--ulimit|--umask|--user|--userns|--uts|--volume|\
                --volume-driver|--volumes-from|--workdir)
                option_index=$((option_index + 1))
                continue
                ;;
            --) break ;;
            --*)
                echo >&2 "ERROR: Unknown GUI option ${DOCKER_RUN_OPTIONS[option_index]}; use --option=value (or --switch=true) for new Docker options."
                exit 2
                ;;
            -?*)
                GUI_SHORT_OPTIONS="${DOCKER_RUN_OPTIONS[option_index]#-}"
                while [[ -n "${GUI_SHORT_OPTIONS}" ]]; do
                    GUI_SHORT_OPTION="${GUI_SHORT_OPTIONS:0:1}"
                    GUI_SHORT_OPTIONS="${GUI_SHORT_OPTIONS:1}"
                    case "${GUI_SHORT_OPTION}" in
                        d|i|P|q|t)
                            if [[ "${GUI_SHORT_OPTIONS}" == =* ]]; then
                                break
                            fi
                            ;;
                        a|c|e|h|l|m|p|u|v|w)
                            if [[ -z "${GUI_SHORT_OPTIONS}" ]]; then
                                option_index=$((option_index + 1))
                            fi
                            break
                            ;;
                        *)
                            echo >&2 "ERROR: Unknown GUI short option -${GUI_SHORT_OPTION}; use its long --option=value form."
                            exit 2
                            ;;
                    esac
                done
                continue
                ;;
            *) break ;; # Docker stops parsing options at the image argument.
        esac
        if [[ "${GUI_RESTART_POLICY}" != no ]]; then
            echo >&2 "ERROR: GUI credentials belong to one launch; --restart must be no. Recreate GUI containers through this launcher."
            exit 2
        fi
    done
    : "${DISPLAY:?DISPLAY is required when ENABLE_GUI=true}"

    # The supervisor creates credentials only after installing signal handlers;
    # no credential exists during the Bash-to-Python startup handoff.
    # GUI-enabling volumes
    GUI_VOLUMES=(
        "/tmp/.X11-unix:/tmp/.X11-unix"
        "/dev/input:/dev/input:ro"
    )
    # GUI-enabling environment variables
    GUI_ENVS=(
        DISPLAY="${DISPLAY}"
        XAUTHORITY="/tmp/.gymnasium.xauth"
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
# Echo the command with environment values redacted (NAME=***): they may be
# secrets, and terminals and CI logs keep this line. Only Docker options before
# the image are inspected; the container command prints unchanged.
print_redacted_env() {
    if [[ "${1}" == *=* ]]; then
        printf '%q=*** ' "${1%%=*}"
    else
        printf '%q ' "${1}" # NAME alone forwards the host value without showing it
    fi
}
IMAGE_INDEX=$(( ${#DOCKER_RUN_CMD[@]} - ${#CMD[@]} - 1 ))
REDACT_NEXT=false
printf '\033[1;90m'
for index in "${!DOCKER_RUN_CMD[@]}"; do
    word="${DOCKER_RUN_CMD[index]}"
    if (( index >= IMAGE_INDEX )); then
        printf '%q ' "${word}"
    elif [[ "${REDACT_NEXT}" == true ]]; then
        print_redacted_env "${word}"
        REDACT_NEXT=false
    elif [[ "${word}" == -e || "${word}" == --env ]]; then
        printf '%q ' "${word}"
        REDACT_NEXT=true
    elif [[ "${word}" == --env=* ]]; then
        printf -- '--env='
        print_redacted_env "${word#--env=}"
    elif [[ "${word}" == -e?* ]]; then
        printf -- '-e'
        print_redacted_env "${word#-e}"
    else
        printf '%q ' "${word}"
    fi
done
printf '\033[0m\n'
if [[ "${ENABLE_GUI,,}" != true ]]; then
    exec "${DOCKER_RUN_CMD[@]}"
fi

exec python3 "${SCRIPT_DIR}/gui_supervisor.py" "${#DOCKER_COMMAND[@]}" "${DOCKER_RUN_CMD[@]}"
