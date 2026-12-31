# syntax=docker/dockerfile:1
# Plain Dockerfile syntax (no RUN --mount): builds with BuildKit, the legacy builder and podman alike.
# Kyojin V2 server image for AMD Strix Halo (gfx1151). Works with docker and podman. The models are NOT in the image: mount them.
#   docker build -f docker/Dockerfile -t kyojin .
#   docker run --device /dev/kfd --device /dev/dri --group-add video -v ./glm-pack:/models -p 127.0.0.1:8080:8080 kyojin -c 131072
# With the disk KV tier (prefix checkpoints that survive a restart), give the stop time to write them (docker's default kills after 10 s):
#   docker run --stop-timeout 120 --device /dev/kfd --device /dev/dri --group-add video -v ./glm-pack:/models -v ./kv:/kv -p 127.0.0.1:8080:8080 kyojin --kv-disk /kv
# Arguments after the image name are appended to `python -m kyojin_core.server --model /models --device cuda --host 0.0.0.0 --port 8080`
# (torch-ROCm reports itself as "cuda": --device rocm would silently take the generic loader; a later flag wins, so `--port 9000` or `--slots 4` work as is).
#
# Layers, heaviest first so upgrades stay small:
#   A: OS + venv + pinned ROCm torch / rocm-sdk-devel + the Python dependencies. Python-source edits never touch it.
#   B: the native extension (kyojin_core/ext only). Rebuilds only when the extension sources change.
#   C: the rest of the tree. Python-only releases change only this layer.

FROM ubuntu:24.04
SHELL ["/bin/bash", "-c"]
ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1
# Pinned nightly versions (the tested 1.x set): bump deliberately, then re-verify `docker run --rm --entrypoint python IMG -c "import torch"`.
ARG TORCH_VERSION=2.12.0a0+rocm7.13.0a20260411
ARG ROCM_SDK_VERSION=7.14.0a20260612
ARG ROCM_INDEX_URL=https://rocm.nightlies.amd.com/v2/gfx1151/
ARG GPU_ARCH=gfx1151
# Offload targets of the native extension (";"-separated, one fat binary). The torch wheel above is built for GPU_ARCH only: an RDNA4 image
# takes the gfx120X index (ROCM_INDEX_URL=https://rocm.nightlies.amd.com/v2/gfx120X-all/, GPU_ARCH=gfx1201) and its matching TORCH_VERSION.
ARG EXT_ARCHS=${GPU_ARCH}
# g++, libc6-dev, python3-dev stay: the ROCm kernels are JIT-compiled (clang++) on first use and Triton compiles at start.
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-venv python3-dev gcc g++ libc6-dev make git ca-certificates \
        libnuma1 libatomic1 libgomp1 libdrm2 libdrm-amdgpu1 libelf1 curl \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /opt/kyojin
RUN python3 -m venv .venv
ENV PATH=/opt/kyojin/.venv/bin:$PATH
# --- Layer A: heavy dependencies. Only the version ARGs invalidate it. ---
RUN pip install --no-cache-dir --pre "torch==${TORCH_VERSION}" "rocm-sdk-devel==${ROCM_SDK_VERSION}" --index-url "${ROCM_INDEX_URL}" \
    && pip install --no-cache-dir numpy pillow jinja2 "tokenizers>=0.20,<1" pyyaml safetensors huggingface_hub ninja setuptools \
    && rocm-sdk init \
    && rm -rf /tmp/*
# --- Layer A2: CK FMHA latent attention (libckmla.so, MLA). Pinned composable_kernel, built for gfx1151 with the SDK's amdclang++; only kyojin_core/ext/ck_fmha invalidates it. ---
# Needs network at build time (git fetch of the pinned commit); the CK sources are removed afterwards. Other GPU_ARCH values skip it: the kernel falls back to Triton.
ARG CK_PIN=6f44fdf90f69adee742ec3660b95d32963b9bd2d
ARG CK_JOBS=8
COPY kyojin_core/ext/ck_fmha/build_mla.sh kyojin_core/ext/ck_fmha/ckmla_shim.cpp ./kyojin_core/ext/ck_fmha/
RUN if [ "${GPU_ARCH}" = "gfx1151" ]; then \
        mkdir -p /opt/ck-src && git -C /opt/ck-src init -q \
        && git -C /opt/ck-src fetch -q --depth 1 https://github.com/ROCm/composable_kernel.git "${CK_PIN}" \
        && git -C /opt/ck-src checkout -q FETCH_HEAD \
        && mkdir -p /opt/kyojin/ck-fmha \
        && CK_SRC=/opt/ck-src CK_JOBS="${CK_JOBS}" EXL3_ROCM_SDK="$(rocm-sdk path --root)" EXL3_CKMLA_OUT=/opt/kyojin/ck-fmha/libckmla.so bash kyojin_core/ext/ck_fmha/build_mla.sh \
        && test -s /opt/kyojin/ck-fmha/libckmla.so && rm -rf /opt/ck-src /tmp/*; \
    else echo "GPU_ARCH=${GPU_ARCH}: libckmla.so not built (Triton attention path)"; fi
ENV EXL3_CKMLA_SO=/opt/kyojin/ck-fmha/libckmla.so
# --- Layer B: native extension. Only the extension sources invalidate it. ---
COPY kyojin_core/__init__.py ./kyojin_core/__init__.py
# Only what the extension build reads (not ext/mlx or the Python kernels): an edit there must not recompile the native extension.
COPY kyojin_core/ext/__init__.py kyojin_core/ext/build.py kyojin_core/ext/jit.py kyojin_core/ext/objcache.py ./kyojin_core/ext/
COPY kyojin_core/ext/csrc/ ./kyojin_core/ext/csrc/
RUN PYTORCH_ROCM_ARCH="${EXT_ARCHS}" python -m kyojin_core.ext.build --arch "${EXT_ARCHS}" \
    && rm -rf kyojin_core/ext/_build/tmp_* /tmp/*
# --- Layer C: everything else. ---
COPY . ./
RUN pip install --no-deps --no-build-isolation -e . && python -c "import torch, kyojin_core.server"
ENV KYOJIN_ROCM_ARCH=${GPU_ARCH} HOME=/root
EXPOSE 8080
VOLUME ["/models"]
HEALTHCHECK --start-period=900s --interval=30s --timeout=5s --retries=3 \
    CMD curl -sf http://127.0.0.1:8080/health >/dev/null || exit 1
STOPSIGNAL SIGTERM
ENTRYPOINT ["python", "-m", "kyojin_core.server", "--model", "/models", "--device", "cuda", "--host", "0.0.0.0", "--port", "8080"]
CMD []
