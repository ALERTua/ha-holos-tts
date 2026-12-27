# syntax=docker/dockerfile:1
# Two images from one file:
#   docker build -t holos-tts .                    CPU image (the default, the last stage)
#   docker build -t holos-tts:cuda --target cuda . NVIDIA GPU image
# DF020 matches the whole file, so only a global ignore covers it.
# droast global ignore=DF020 reason="no USER: the start script needs root to prepare /data, then changes to PUID:PGID"
ARG PYTHON_VERSION=3.12
# empty: the newest uv; a version such as 0.12.20: that uv
ARG UV_VERSION=
ARG UV_IMAGE=ghcr.io/astral-sh/uv:${UV_VERSION:+${UV_VERSION}-}python${PYTHON_VERSION}-trixie-slim
ARG APP_DIR=/app
ARG UV_CACHE_DIR=/uv-cache
ARG PUID=1000
ARG PGID=1000


# -----------------------------------------------------------------
FROM ${UV_IMAGE} AS builder

ARG APP_DIR
ARG UV_CACHE_DIR

ENV \
    UV_PYTHON_DOWNLOADS=0 \
    UV_NO_INSTALLER_METADATA=1 \
    UV_LINK_MODE=copy \
    UV_FROZEN=1 \
    UV_NO_PROGRESS=true \
    UV_NO_DEV=true \
    UV_CACHE_DIR=$UV_CACHE_DIR \
    UV_PROJECT_ENVIRONMENT=$APP_DIR/.venv

WORKDIR $APP_DIR

# the stress model and the phonemizer install from git
RUN apt-get update \
    && apt-get install --no-install-recommends -y git \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*


# -----------------------------------------------------------------
FROM builder AS deps-cpu

# Only the dependencies: the image copies this venv as its biggest layer, which a change of the code must not touch.
# A new run of this step, for example after a new uv image, must give the same bytes, so the image keeps the pushed layer.
# For that, uv writes no installer metadata, and one compileall process writes the bytecode with source hashes, not times.
# -f also rewrites the bytecode that Python itself writes at its start for the modules of the .pth files.
RUN --mount=type=cache,target=$UV_CACHE_DIR \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --no-install-project --extra cpu \
    && $APP_DIR/.venv/bin/python -W ignore::SyntaxWarning -m compileall -q -f --invalidation-mode unchecked-hash $APP_DIR/.venv/lib


# -----------------------------------------------------------------
FROM builder AS builder-cpu

COPY pyproject.toml uv.lock README.md ./
COPY src src

# The locked requirements for docker-entrypoint.sh, which installs them into $DATA_DIR/venv when UV_OVERRIDE is set.
# The runtime image has no git, so the git dependencies and the project go there as wheels.
# A wheel from git can require another git package by its URL, so wheels.txt also overrides these URLs.
RUN --mount=type=cache,target=$UV_CACHE_DIR \
    uv export --quiet --extra cpu --no-emit-project --no-hashes --no-header --no-annotate --emit-index-url --output-file /tmp/locked.txt \
    && { grep ' @ git+' /tmp/locked.txt || true; } > /tmp/git.txt \
    && if [ -s /tmp/git.txt ]; then python -m pip wheel --quiet --disable-pip-version-check --no-deps --wheel-dir locked -r /tmp/git.txt; fi \
    && uv build --wheel --out-dir locked \
    && for wheel in locked/*.whl; do name="${wheel##*/}"; echo "${name%%-*} @ file://$PWD/$wheel"; done > locked/wheels.txt \
    && { grep -v ' @ git+' /tmp/locked.txt; cat locked/wheels.txt; } > locked/requirements.txt


# -----------------------------------------------------------------
FROM builder AS deps-cuda

# The same venv of the dependencies as in deps-cpu, for the cuda extra.
RUN --mount=type=cache,target=$UV_CACHE_DIR \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --no-install-project --extra cuda \
    && $APP_DIR/.venv/bin/python -W ignore::SyntaxWarning -m compileall -q -f --invalidation-mode unchecked-hash $APP_DIR/.venv/lib


# -----------------------------------------------------------------
FROM builder AS builder-cuda

COPY pyproject.toml uv.lock README.md ./
COPY src src

# The same locked requirements as in builder-cpu, for the cuda extra.
RUN --mount=type=cache,target=$UV_CACHE_DIR \
    uv export --quiet --extra cuda --no-emit-project --no-hashes --no-header --no-annotate --emit-index-url --output-file /tmp/locked.txt \
    && { grep ' @ git+' /tmp/locked.txt || true; } > /tmp/git.txt \
    && if [ -s /tmp/git.txt ]; then python -m pip wheel --quiet --disable-pip-version-check --no-deps --wheel-dir locked -r /tmp/git.txt; fi \
    && uv build --wheel --out-dir locked \
    && for wheel in locked/*.whl; do name="${wheel##*/}"; echo "${name%%-*} @ file://$PWD/$wheel"; done > locked/wheels.txt \
    && { grep -v ' @ git+' /tmp/locked.txt; cat locked/wheels.txt; } > locked/requirements.txt


# -----------------------------------------------------------------
FROM python:${PYTHON_VERSION}-slim-trixie AS runtime

ARG APP_DIR
ARG PUID
ARG PGID

LABEL maintainer="ALERT <alexey.rubasheff@gmail.com>"
LABEL org.opencontainers.image.description="Ukrainian HolosTTS speech server for Home Assistant: Wyoming and OpenAI-compatible APIs"

ENV \
    PATH=$APP_DIR/.venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONIOENCODING=utf-8 \
    LANG=C.UTF-8 \
    HOME=/tmp \
    PUID=$PUID \
    PGID=$PGID \
    APP_DIR=$APP_DIR \
    DATA_DIR=/data \
    HF_HOME=/data/huggingface \
    STANZA_RESOURCES_DIR=/data/stanza \
    HF_HUB_DISABLE_TELEMETRY=1 \
    GRADIO_ANALYTICS_ENABLED=False \
    HTTP_PORT=8000 \
    WYOMING_PORT=10200 \
    UV_CACHE_DIR=/data/uv_cache \
    UV_PYTHON_DOWNLOADS=never \
    UV_NO_PROGRESS=1

# The voice sources: 1 adds the voices, 0 removes them, and the server then does not download their file.
# VOICES_PATRIOTYK: the 27 voices of the HolosTTS model. Their speakers did not agree to the synthesis.
# VOICES_MORKON: the 29 CC0 voices of the dataset Morkon/holos-voices-uk-cc0.
ENV \
    VOICES_PATRIOTYK=1 \
    VOICES_MORKON=1

RUN groupadd --gid ${PGID} appuser \
    && useradd --uid ${PUID} --gid ${PGID} --no-log-init --no-create-home appuser \
    && mkdir -p /data \
    && chown ${PUID}:${PGID} /data

# uv installs the packages of UV_OVERRIDE at start
COPY --from=builder /usr/local/bin/uv /usr/local/bin/uv
COPY --chmod=755 docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh

WORKDIR $APP_DIR

EXPOSE 8000 10200

VOLUME /data

HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD ["python", "-m", "holos_tts.healthcheck"]

ENTRYPOINT ["docker-entrypoint.sh"]

CMD ["holos-tts"]


# -----------------------------------------------------------------
FROM runtime AS cuda

ARG APP_DIR
ARG PYTHON_VERSION

# CTranslate2 of the verbalizer finds the CUDA 12 cuBLAS of the pip packages through this path.
# ONNX Runtime loads its own CUDA libraries by itself.
# docker-entrypoint.sh moves these paths to $DATA_DIR/venv when it runs the server from there.
ENV \
    DEVICE=cuda \
    LD_LIBRARY_PATH=$APP_DIR/.venv/lib/python${PYTHON_VERSION}/site-packages/nvidia/cublas/lib:$APP_DIR/.venv/lib/python${PYTHON_VERSION}/site-packages/nvidia/cuda_runtime/lib \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

# --link keeps the layer of the packages when the python image changes.
# pyvenv.cfg names the uv version, so it goes with the rest of the venv into a small separate layer.
COPY --link --from=deps-cuda $APP_DIR/.venv/lib $APP_DIR/.venv/lib
COPY --link --from=deps-cuda --exclude=lib $APP_DIR/.venv $APP_DIR/.venv
COPY --from=builder-cuda $APP_DIR/locked $APP_DIR/locked

# The project goes into its own small layer, so a change of the code does not push the dependencies again.
RUN uv pip install --python $APP_DIR/.venv --no-deps --no-cache --offline --compile-bytecode $APP_DIR/locked/ha_holos_tts-*.whl


# -----------------------------------------------------------------
FROM runtime AS cpu

ARG APP_DIR

ENV DEVICE=cpu

# The same layers as in the cuda stage.
COPY --link --from=deps-cpu $APP_DIR/.venv/lib $APP_DIR/.venv/lib
COPY --link --from=deps-cpu --exclude=lib $APP_DIR/.venv $APP_DIR/.venv
COPY --from=builder-cpu $APP_DIR/locked $APP_DIR/locked

RUN uv pip install --python $APP_DIR/.venv --no-deps --no-cache --offline --compile-bytecode $APP_DIR/locked/ha_holos_tts-*.whl
