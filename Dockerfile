# Keep the human-readable tags beside immutable multi-architecture index
# digests. Updating either image is a reviewed supply-chain change.
ARG PYTHON_IMAGE="python:3.10.21-bookworm@sha256:94c362db08c5b38857943d31b10558ff1856e918605c474d205d72a534929d4e"
ARG RUST_IMAGE="rust:1.92.0-bookworm@sha256:e90e846de4124376164ddfbaab4b0774c7bdeef5e738866295e5a90a34a307a2"

FROM ${PYTHON_IMAGE} AS python_runtime

ARG GYMNASIUM_VERSION="1.3.0"
ARG NUMPY_VERSION="2.2.6"
ARG MATURIN_VERSION="1.13.1"
ARG CLOUDPICKLE_VERSION="3.1.2"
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

### Configure the workspace
ARG WORKSPACE="/root/ws"
ENV WORKSPACE="${WORKSPACE}"
ENV PATH="${WORKSPACE}/target/release:${PATH}"
ENV PIP_DISABLE_PIP_VERSION_CHECK="1"
ENV PYTHONDONTWRITEBYTECODE="1"
WORKDIR ${WORKSPACE}

### Copy the source
COPY . "${WORKSPACE}"

### Build every Rust target from the lockfile with every workspace feature
### except `cubecl-cpu`, whose build script downloads an LLVM bundle that
### neither Cargo.lock nor the image digests pin. One `--features` flag per
### member; the release_config suite keeps this list equal to the manifests.
RUN cargo build --release --workspace --all-targets --locked \
    --features gymnasium/arrow,gymnasium/burn,gymnasium/cubecl-wgpu,gymnasium/dataset,gymnasium/envs,gymnasium/ndarray,gymnasium/numpy,gymnasium/python,gymnasium/rapier,gymnasium/serde \
    --features gymnasium_cli/arrow,gymnasium_cli/cubecl-wgpu,gymnasium_cli/dataset,gymnasium_cli/envs,gymnasium_cli/python,gymnasium_cli/rapier,gymnasium_cli/ratatui \
    --features gymnasium_core/arrow,gymnasium_core/burn,gymnasium_core/cubecl-wgpu,gymnasium_core/dataset,gymnasium_core/ndarray,gymnasium_core/numpy,gymnasium_core/python,gymnasium_core/serde \
    --features gymnasium_envs/cubecl-wgpu,gymnasium_envs/dataset,gymnasium_envs/ndarray,gymnasium_envs/rapier \
    --features gymnasium_py/envs,gymnasium_py/ndarray,gymnasium_py/numpy,gymnasium_py/python,gymnasium_py/rapier \
    --features gymnasium_sys/python \
    --features gymnasium_tui/envs,gymnasium_tui/graphics,gymnasium_tui/runner

### Build and install this checkout's Python wheel
RUN python3 -m maturin build --release --locked --out /tmp/gymnasium_rs_wheels && \
    python3 -m pip install --no-cache-dir --no-deps /tmp/gymnasium_rs_wheels/gymnasium_rs-*.whl && \
    rm -rf /tmp/gymnasium_rs_wheels
