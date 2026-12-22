#!/usr/bin/env bash
# Build llama.cpp-muse, the engine serve-muse.sh runs Muse Glimmer 1.5 on. From the repository root:
#   ./muse/build.sh
# clones ggml-org/llama.cpp at the pinned commit into build/llama.cpp-muse, applies llama.cpp-muse.patch, compiles
# it for gfx1151 (HIP) in the Super ROC build container (ROCm 7.2.4, podman) and installs llama-server and its
# libraries into $MUSE_ENGINE/bin.
#   JOBS=8                 parallel compile jobs (default: all cores)
#   MUSE_SRC=/path         use an existing clone: clean at the pinned commit, or already patched
#   MUSE_ENGINE=/path      install folder (default ~/.local/opt/llama.cpp-muse, serve-muse.sh's default)
set -euo pipefail
HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
ROOT=$(dirname "$HERE")
UPSTREAM=https://github.com/ggml-org/llama.cpp
COMMIT=e922afc6e  # mtmd : write the video buffer to ffmpeg in chunks (#34199)
PATCH="$HERE/llama.cpp-muse.patch"
SRC=${MUSE_SRC:-$ROOT/build/llama.cpp-muse}
JOBS=${JOBS:-$(nproc)}
ENGINE=${MUSE_ENGINE:-$HOME/.local/opt/llama.cpp-muse}
BUILD_IMAGE=localhost/facthhorium-superroc-build:rocm7.2.4
RUNTIME_IMAGE=${G0LDEN_MUSE_IMAGE:-localhost/facthhorium-superroc:rocm7.2.4}

podman build -t "$BUILD_IMAGE" -f "$ROOT/superroc/Containerfile.build" "$ROOT/superroc"
podman build -t "$RUNTIME_IMAGE" -f "$ROOT/superroc/Containerfile.runtime" "$ROOT/superroc"

if [ ! -e "$SRC/.git" ]; then
  git clone --no-checkout "$UPSTREAM" "$SRC"
  git -C "$SRC" checkout -q --detach "$COMMIT"
fi
if git -C "$SRC" apply --reverse --check "$PATCH" 2>/dev/null; then
  echo "muse: $SRC already carries the patch"
else
  [ "$(git -C "$SRC" rev-parse --short=9 HEAD)" = "$COMMIT" ] || { echo "muse: $SRC is not at $COMMIT" >&2; exit 1; }
  git -C "$SRC" diff --quiet || { echo "muse: $SRC has local changes" >&2; exit 1; }
  git -C "$SRC" apply "$PATCH"
fi

# q4_1 is the global-layer KV type (Muse's INT4 g32 KV); the stock FA kernels need it compiled in for prefill.
podman run --rm --security-opt label=disable -v "$SRC":/src -w /src "$BUILD_IMAGE" bash -c "
  cmake -S . -B build-hip -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1151 -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF \
    -DGGML_HIP_NO_VMM=ON '-DGGML_CUDA_FA_QUANTS=q4_0-q4_0;q8_0-q8_0;f16-f16;bf16-bf16;f8_e4m3-f8_e4m3;q4_1-q4_1;q8_0-q4_1' &&
  cmake --build build-hip --parallel $JOBS --target llama-server"

mkdir -p "$ENGINE/bin"
# frees the CPU core ROCr 7.2 keeps busy during generation; serve-muse.sh preloads it
podman run --rm --security-opt label=disable -v "$HERE":/s:ro -v "$ENGINE/bin":/o "$BUILD_IMAGE" \
  cc -O2 -Wall -shared -fPIC -o /o/libg0-hsawait.so /s/hsa-wait-fix.c
cp -a "$SRC"/build-hip/bin/llama-server "$SRC"/build-hip/bin/*.so* "$ENGINE/bin/"
echo "muse: installed into $ENGINE/bin"
