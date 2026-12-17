# syntax=docker/dockerfile:1
# Cleanplex image (#194): app + ffmpeg + the nginx front door. See README "Docker".

FROM node:22-slim AS frontend
WORKDIR /build/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
# vite writes to ../cleanplex/web/static
RUN npm run build

FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends \
      ffmpeg nginx libnginx-mod-stream nftables tini curl \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml LICENSE ./
# Dependencies in their own layer: rebuilding after a code change does not reinstall them.
RUN python -c "import tomllib; print('\n'.join(tomllib.load(open('pyproject.toml','rb'))['project']['dependencies']))" > /tmp/deps.txt \
    && pip install --no-cache-dir -r /tmp/deps.txt
# Sex-scene detector: scenedetect without its opencv-python dependency (the headless OpenCV above
# provides cv2; installing both breaks it), plus its small pure-Python dependencies.
RUN pip install --no-cache-dir --no-deps "scenedetect>=0.6.4" \
    && pip install --no-cache-dir "click>=8,!=8.3.0" platformdirs tqdm
# Optional audio signal (PANNs on torch, several GB): docker build --build-arg SEXSCENE_AUDIO=1
ARG SEXSCENE_AUDIO=0
RUN if [ "$SEXSCENE_AUDIO" = "1" ]; then \
      pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cu121 \
      && pip install --no-cache-dir "panns-inference>=0.1.1"; \
    fi
# NVIDIA GPU for Whisper (word timing) and detection, on one CUDA 12 stack. CTranslate2 needs cuBLAS
# and cuDNN 9 for CUDA 12, which its wheel does not include (it failed every line on libcublas.so.12
# without them, 2026-12-15). onnxruntime-gpu replaces the CPU onnxruntime so NudeNet and SigLIP can
# use CUDAExecutionProvider (CLEANPLEX_ORT_DEVICE=cuda|auto, ort_runtime.providers); 1.23.2 is the
# newest onnxruntime-gpu built for CUDA 12 (1.24 and later want CUDA 13, a second ~2 GB of libraries).
# The CPU onnxruntime is removed first: both install the same package directory. Without a GPU in the
# container everything runs on the CPU. CLEANPLEX_GPU=0: about 2.7 GB smaller.
ARG CLEANPLEX_GPU=1
RUN if [ "$CLEANPLEX_GPU" = "1" ]; then \
      pip uninstall -y onnxruntime \
      && pip install --no-cache-dir --default-timeout=180 --retries 10 "onnxruntime-gpu==1.23.2" \
           nvidia-cublas-cu12 "nvidia-cudnn-cu12>=9,<10" nvidia-cuda-runtime-cu12 nvidia-curand-cu12 nvidia-cufft-cu12; \
    fi
COPY cleanplex ./cleanplex
COPY --from=frontend /build/cleanplex/web/static ./cleanplex/web/static
RUN pip install --no-cache-dir --no-deps .
COPY docker/entrypoint.sh /entrypoint.sh

# CLEANPLEX_MODEL_PROCESS: models load only in child processes (ml_process), so running out of
# memory kills a model child, never the web server and front door. MALLOC_ARENA_MAX: glibc otherwise
# keeps up to 8 arenas per core, one per thread that ever allocated, and never shrinks them; the
# app held about 1 GB in 37 such arenas on a 12-thread server (2026-12-15).
ENV CLEANPLEX_DATA=/data \
    CLEANPLEX_HOST=0.0.0.0 \
    CLEANPLEX_PROXY_HOST=127.0.0.1 \
    CLEANPLEX_MODEL_PROCESS=1 \
    MALLOC_ARENA_MAX=2 \
    LD_LIBRARY_PATH=/usr/local/lib/python3.12/site-packages/nvidia/cublas/lib:/usr/local/lib/python3.12/site-packages/nvidia/cudnn/lib:/usr/local/lib/python3.12/site-packages/nvidia/cuda_runtime/lib:/usr/local/lib/python3.12/site-packages/nvidia/curand/lib:/usr/local/lib/python3.12/site-packages/nvidia/cufft/lib \
    PYTHONUNBUFFERED=1
VOLUME /data
# 7979: web UI. 32480: the front door (publish it as Plex's public port, 32400).
EXPOSE 7979 32480
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD curl -fsS http://127.0.0.1:7979/api/settings >/dev/null || exit 1
ENTRYPOINT ["/usr/bin/tini", "--", "/entrypoint.sh"]
