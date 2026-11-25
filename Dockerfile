# Keep the human-readable tags beside immutable multi-architecture index
# digests. Updating either image is a reviewed supply-chain change.
ARG PYTHON_IMAGE="python:3.10.22-bookworm@sha256:f72a86806f92fe13a49f49aeca1db0b19ea5cf4a0470b842a01b0e14314945b8"
ARG RUST_IMAGE="rust:1.95.0-bookworm@sha256:6258907abe69656e41cd992e0b705cdcfabcbbe3db374f92ed2d47121282d4a1"

FROM ${PYTHON_IMAGE} AS python_runtime

ARG GYMNASIUM_VERSION="1.4.0"
ARG NUMPY_VERSION="2.2.6"
ARG MATURIN_VERSION="1.16.0"
ARG CLOUDPICKLE_VERSION="3.1.3"
ARG FARAMA_NOTIFICATIONS_VERSION="0.0.6"
ARG TYPING_EXTENSIONS_VERSION="4.16.0"
RUN python3 -m pip install --no-cache-dir "cloudpickle==${CLOUDPICKLE_VERSION}" \
    "farama-notifications==${FARAMA_NOTIFICATIONS_VERSION}" "typing-extensions==${TYPING_EXTENSIONS_VERSION}" \
    "numpy==${NUMPY_VERSION}" "gymnasium==${GYMNASIUM_VERSION}" "maturin==${MATURIN_VERSION}"

FROM ${RUST_IMAGE}

### Use bash as the default shell
SHELL ["/bin/bash", "-c"]

### Copy the pinned Python runtime and packages without mutable apt inputs
COPY --from=python_runtime /usr/local/ /usr/local/
RUN ldconfig

### Create the non-root development user. The image's default user stays root
### so CI and the `.docker` helpers keep their behaviour; the Dev Container runs
### as this user and remaps its UID/GID to the host user's.
ARG DEV_USER="gymnasium"
ARG USER_UID="1000"
ARG USER_GID="${USER_UID}"
RUN groupadd --gid "${USER_GID}" "${DEV_USER}" && \
    useradd --uid "${USER_UID}" --gid "${USER_GID}" --create-home --shell /bin/bash "${DEV_USER}"

### Configure the workspace, owned by the development user
ARG WORKSPACE="/workspace"
ENV WORKSPACE="${WORKSPACE}"
ENV PATH="${WORKSPACE}/target/release:${PATH}"
ENV PIP_DISABLE_PIP_VERSION_CHECK="1"
ENV PYTHONDONTWRITEBYTECODE="1"
RUN install --directory --owner="${USER_UID}" --group="${USER_GID}" "${WORKSPACE}"
WORKDIR ${WORKSPACE}

### Copy the source
COPY --chown=${USER_UID}:${USER_GID} . "${WORKSPACE}"

### Compile as the development user so the workspace and the Cargo registry
### under the world-writable CARGO_HOME stay writable for it
USER ${USER_UID}:${USER_GID}

### Bound concurrent rustc and fat-LTO link jobs, which set the build's peak
### memory. "default" keeps Cargo's one job per CPU; CI passes a lower bound.
ARG CARGO_BUILD_JOBS="default"

### Build every Rust target from the lockfile with every workspace feature
### except `cubecl-cpu`, whose build script downloads an LLVM bundle that
### neither Cargo.lock nor the image digests pin. One `--features` flag per
### member; the release_config suite keeps this list equal to the manifests.
### Then build this checkout's Python wheel, still as the development user.
RUN cargo build --release --workspace --all-targets --locked \
    --features gymnasium/arrow,gymnasium/burn,gymnasium/cubecl-wgpu,gymnasium/dataset,gymnasium/envs,gymnasium/ndarray,gymnasium/numpy,gymnasium/python,gymnasium/rapier,gymnasium/rapier3d,gymnasium/serde \
    --features gymnasium_cli/arrow,gymnasium_cli/cubecl-wgpu,gymnasium_cli/dataset,gymnasium_cli/envs,gymnasium_cli/python,gymnasium_cli/rapier,gymnasium_cli/rapier3d,gymnasium_cli/ratatui \
    --features gymnasium_core/arrow,gymnasium_core/burn,gymnasium_core/cubecl-wgpu,gymnasium_core/dataset,gymnasium_core/ndarray,gymnasium_core/numpy,gymnasium_core/python,gymnasium_core/serde \
    --features gymnasium_envs/cubecl-wgpu,gymnasium_envs/dataset,gymnasium_envs/ndarray,gymnasium_envs/rapier,gymnasium_envs/rapier3d \
    --features gymnasium_py/envs,gymnasium_py/ndarray,gymnasium_py/numpy,gymnasium_py/python,gymnasium_py/rapier,gymnasium_py/rapier3d \
    --features gymnasium_sys/python \
    --features gymnasium_tui/envs,gymnasium_tui/graphics,gymnasium_tui/runner && \
    python3 -m maturin build --release --locked --out /tmp/gymnasium_rs_wheels

### Install this checkout's Python wheel system-wide as root, which stays the
### image's default user (see above)
# hadolint ignore=DL3002
USER 0
RUN python3 -m pip install --no-cache-dir --no-deps /tmp/gymnasium_rs_wheels/gymnasium_rs-*.whl && \
    rm -rf /tmp/gymnasium_rs_wheels
