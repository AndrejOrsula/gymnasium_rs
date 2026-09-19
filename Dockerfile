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

### Build every Rust target from the lockfile
RUN cargo build --release --workspace --all-targets --all-features --locked

### Build and install this checkout's Python wheel
RUN python3 -m maturin build --release --locked --out /tmp/gymnasium_rs_wheels && \
    python3 -m pip install --no-cache-dir --no-deps /tmp/gymnasium_rs_wheels/gymnasium_rs-*.whl && \
    rm -rf /tmp/gymnasium_rs_wheels
